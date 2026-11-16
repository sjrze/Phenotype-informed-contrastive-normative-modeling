"""Optimizer, learning-rate schedule and training loops for CNM (Model A) and DNM (Model B)."""

from typing import List

import numpy as np

import torch
import torch.nn as nn

from cnm.config import cfg, device
from cnm.losses import clip_loss_standard, clip_loss_tabnn, masked_recon_loss, mse, variance_regularizer


def make_cosine_warmup_scheduler(optimizer, total_epochs: int, warmup_epochs: int):
    def lr_lambda(epoch: int):
        if warmup_epochs > 0 and epoch < warmup_epochs:
            return float(epoch + 1) / float(warmup_epochs)
        t = (epoch - warmup_epochs) / max(1, (total_epochs - warmup_epochs))
        return 0.5 * (1.0 + np.cos(np.pi * np.clip(t, 0.0, 1.0)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def _split_decay_params(modules: List[nn.Module]):
    decay, no_decay = [], []
    for m in modules:
        for n, p in m.named_parameters():
            if not p.requires_grad:
                continue
            if n.endswith("bias") or ("bn" in n.lower()) or ("norm" in n.lower()) or ("layernorm" in n.lower()):
                no_decay.append(p)
            else:
                decay.append(p)
    return decay, no_decay


def make_adamw_two_lr(
    encoder_modules: List[nn.Module],
    head_modules: List[nn.Module],
    encoder_lr: float,
    head_lr: float,
    weight_decay: float,
):
    enc_decay, enc_no_decay = _split_decay_params(encoder_modules)
    head_decay, head_no_decay = _split_decay_params(head_modules)
    groups = []
    if enc_decay:
        groups.append({"params": enc_decay, "lr": encoder_lr, "weight_decay": weight_decay})
    if enc_no_decay:
        groups.append({"params": enc_no_decay, "lr": encoder_lr, "weight_decay": 0.0})
    if head_decay:
        groups.append({"params": head_decay, "lr": head_lr, "weight_decay": weight_decay})
    if head_no_decay:
        groups.append({"params": head_no_decay, "lr": head_lr, "weight_decay": 0.0})
    return torch.optim.AdamW(groups)


def _cpu_state(module: nn.Module):
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def train_modelA_clip(
    mri_enc, tab_enc, tab_dec, mri_proj, tab_proj, age_head,
    loader_tr, loader_val,
    epochs: int,
    encoder_lr: float,
    head_lr: float,
    wd: float,
):
    models = [mri_enc, tab_enc, tab_dec, mri_proj, tab_proj, age_head]
    opt = make_adamw_two_lr(
        encoder_modules=[mri_enc],
        head_modules=[tab_enc, tab_dec, mri_proj, tab_proj, age_head],
        encoder_lr=encoder_lr,
        head_lr=head_lr,
        weight_decay=wd,
    )
    sched = make_cosine_warmup_scheduler(
        opt, total_epochs=epochs, warmup_epochs=cfg.WARMUP_EPOCHS
    ) if cfg.USE_COSINE_SCHED else None

    scaler = torch.cuda.amp.GradScaler(enabled=(cfg.USE_AMP and device.type == "cuda"))

    best_val = float("inf")
    best_state = None
    bad_epochs = 0

    for ep in range(1, epochs + 1):
        for m in models:
            m.train()

        tr_total, tr_tabnn, tr_pair, tr_age, tr_recon, tr_var = [], [], [], [], [], []

        for mri, tab, age, _ in loader_tr:
            mri = mri.to(device, non_blocking=True)
            tab = tab.to(device, non_blocking=True)
            age = age.to(device, non_blocking=True)

            mask = (torch.rand_like(tab) < float(cfg.TAB_MASK_PROB))
            tab_in = tab.clone()
            tab_in[mask] = 0.0

            opt.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=(cfg.USE_AMP and device.type == "cuda")):
                z_mri_lat = mri_enc(mri)
                z_tab_lat = tab_enc(tab_in)

                tab_rec = tab_dec(z_tab_lat)
                loss_recon = masked_recon_loss(tab_rec, tab, mask)

                z_mri_proj = mri_proj(z_mri_lat)
                z_tab_proj = tab_proj(z_tab_lat)

                loss_tabnn = clip_loss_tabnn(
                    z_mri_proj, z_tab_proj, age,
                    temperature=cfg.TEMPERATURE,
                    max_pos_age_diff=cfg.TABNN_MAX_POS_AGE_DIFF,
                    topk_pos=cfg.TABNN_TOPK_POS,
                    min_pos=cfg.TABNN_MIN_POS,
                    age_gate=cfg.TABNN_AGE_GATE,
                    sim_weighted=cfg.TABNN_SIM_WEIGHTED,
                    tau_tab=cfg.TABNN_TAU_TAB,
                )
                loss_pair = clip_loss_standard(z_mri_proj, z_tab_proj, cfg.TEMPERATURE)
                loss_age = mse(age_head(z_mri_proj), age)

                # Variance regularization is applied to the unnormalized projections.
                loss_var = (
                    variance_regularizer(z_mri_proj, cfg.VAR_TARGET_STD)
                    + variance_regularizer(z_tab_proj, cfg.VAR_TARGET_STD)
                )

                loss = (
                    loss_tabnn
                    + cfg.CLIP_STD_WEIGHT * loss_pair
                    + cfg.AGE_WEIGHT_PHASE1 * loss_age
                    + cfg.TAB_RECON_WEIGHT * loss_recon
                    + cfg.VAR_WEIGHT * loss_var
                )

            scaler.scale(loss).backward()
            if cfg.GRAD_CLIP_NORM is not None and cfg.GRAD_CLIP_NORM > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(
                    [p for g in opt.param_groups for p in g["params"]],
                    cfg.GRAD_CLIP_NORM,
                )
            scaler.step(opt)
            scaler.update()

            tr_total.append(float(loss.detach().cpu()))
            tr_tabnn.append(float(loss_tabnn.detach().cpu()))
            tr_pair.append(float(loss_pair.detach().cpu()))
            tr_age.append(float(loss_age.detach().cpu()))
            tr_recon.append(float(loss_recon.detach().cpu()))
            tr_var.append(float(loss_var.detach().cpu()))

        for m in models:
            m.eval()

        val_total = []
        val_age_true, val_age_pred = [], []

        with torch.no_grad():
            for mri, tab, age, _ in loader_val:
                mri = mri.to(device, non_blocking=True)
                tab = tab.to(device, non_blocking=True)
                age = age.to(device, non_blocking=True)

                mask = (torch.rand_like(tab) < float(cfg.TAB_MASK_PROB))
                tab_in = tab.clone()
                tab_in[mask] = 0.0

                with torch.cuda.amp.autocast(enabled=(cfg.USE_AMP and device.type == "cuda")):
                    z_mri_lat = mri_enc(mri)
                    z_tab_lat = tab_enc(tab_in)
                    tab_rec = tab_dec(z_tab_lat)

                    z_mri_proj = mri_proj(z_mri_lat)
                    z_tab_proj = tab_proj(z_tab_lat)

                    loss_tabnn = clip_loss_tabnn(
                        z_mri_proj, z_tab_proj, age,
                        temperature=cfg.TEMPERATURE,
                        max_pos_age_diff=cfg.TABNN_MAX_POS_AGE_DIFF,
                        topk_pos=cfg.TABNN_TOPK_POS,
                        min_pos=cfg.TABNN_MIN_POS,
                        age_gate=cfg.TABNN_AGE_GATE,
                        sim_weighted=cfg.TABNN_SIM_WEIGHTED,
                        tau_tab=cfg.TABNN_TAU_TAB,
                    )
                    loss_pair = clip_loss_standard(z_mri_proj, z_tab_proj, cfg.TEMPERATURE)
                    age_hat = age_head(z_mri_proj)
                    loss_age = mse(age_hat, age)
                    loss_recon = masked_recon_loss(tab_rec, tab, mask)
                    loss_var = (
                        variance_regularizer(z_mri_proj, cfg.VAR_TARGET_STD)
                        + variance_regularizer(z_tab_proj, cfg.VAR_TARGET_STD)
                    )
                    loss = (
                        loss_tabnn
                        + cfg.CLIP_STD_WEIGHT * loss_pair
                        + cfg.AGE_WEIGHT_PHASE1 * loss_age
                        + cfg.TAB_RECON_WEIGHT * loss_recon
                        + cfg.VAR_WEIGHT * loss_var
                    )

                val_total.append(float(loss.detach().cpu()))
                val_age_true.append(age.cpu().numpy())
                val_age_pred.append(age_hat.cpu().numpy())

        if sched is not None:
            sched.step()

        tr_mean = float(np.mean(tr_total)) if tr_total else np.nan
        val_mean = float(np.mean(val_total)) if val_total else np.nan
        y_true = np.concatenate(val_age_true) if val_age_true else np.array([])
        y_pred = np.concatenate(val_age_pred) if val_age_pred else np.array([])
        val_mae = float(np.mean(np.abs(y_true - y_pred))) if len(y_true) else np.nan

        print(
            f"[Model A] Ep {ep:03d}/{epochs} "
            f"train={tr_mean:.5f} val={val_mean:.5f} "
            f"tabNN={np.mean(tr_tabnn):.5f} pair={np.mean(tr_pair):.5f} "
            f"ageMSE={np.mean(tr_age):.5f} recon={np.mean(tr_recon):.5f} "
            f"var={np.mean(tr_var):.5f} valAuxAgeMAE={val_mae:.3f}"
        )

        if val_mean < best_val:
            best_val = val_mean
            bad_epochs = 0
            best_state = {
                "mri_enc": _cpu_state(mri_enc),
                "tab_enc": _cpu_state(tab_enc),
                "tab_dec": _cpu_state(tab_dec),
                "mri_proj": _cpu_state(mri_proj),
                "tab_proj": _cpu_state(tab_proj),
                "age_head": _cpu_state(age_head),
            }
        else:
            bad_epochs += 1
            if cfg.USE_EARLY_STOP and bad_epochs >= cfg.EARLY_STOP_PATIENCE:
                print(f"[Model A] Early stopping at epoch {ep}.")
                break

    if best_state is None:
        raise RuntimeError("Model A training produced no valid checkpoint.")

    mri_enc.load_state_dict(best_state["mri_enc"])
    tab_enc.load_state_dict(best_state["tab_enc"])
    tab_dec.load_state_dict(best_state["tab_dec"])
    mri_proj.load_state_dict(best_state["mri_proj"])
    tab_proj.load_state_dict(best_state["tab_proj"])
    age_head.load_state_dict(best_state["age_head"])
    print(f"[Model A] Loaded best checkpoint: val loss={best_val:.6f}")


def train_modelB_mri_age(
    mri_enc, age_head,
    loader_tr, loader_val,
    epochs: int,
    encoder_lr: float,
    head_lr: float,
    wd: float,
):
    opt = make_adamw_two_lr(
        encoder_modules=[mri_enc],
        head_modules=[age_head],
        encoder_lr=encoder_lr,
        head_lr=head_lr,
        weight_decay=wd,
    )
    sched = make_cosine_warmup_scheduler(
        opt, total_epochs=epochs, warmup_epochs=cfg.WARMUP_EPOCHS
    ) if cfg.USE_COSINE_SCHED else None
    scaler = torch.cuda.amp.GradScaler(enabled=(cfg.USE_AMP and device.type == "cuda"))

    best_val = float("inf")
    best_state = None
    bad_epochs = 0

    for ep in range(1, epochs + 1):
        mri_enc.train()
        age_head.train()
        tr_losses = []

        for mri, age, _, _ in loader_tr:
            mri = mri.to(device, non_blocking=True)
            age = age.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=(cfg.USE_AMP and device.type == "cuda")):
                z = mri_enc(mri)
                pred = age_head(z)
                loss = mse(pred, age)

            scaler.scale(loss).backward()
            if cfg.GRAD_CLIP_NORM is not None and cfg.GRAD_CLIP_NORM > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(
                    [p for g in opt.param_groups for p in g["params"]],
                    cfg.GRAD_CLIP_NORM,
                )
            scaler.step(opt)
            scaler.update()
            tr_losses.append(float(loss.detach().cpu()))

        mri_enc.eval()
        age_head.eval()
        val_losses, y_true, y_pred = [], [], []

        with torch.no_grad():
            for mri, age, _, _ in loader_val:
                mri = mri.to(device, non_blocking=True)
                age = age.to(device, non_blocking=True)
                with torch.cuda.amp.autocast(enabled=(cfg.USE_AMP and device.type == "cuda")):
                    z = mri_enc(mri)
                    pred = age_head(z)
                    loss = mse(pred, age)
                val_losses.append(float(loss.detach().cpu()))
                y_true.append(age.cpu().numpy())
                y_pred.append(pred.cpu().numpy())

        if sched is not None:
            sched.step()

        tr_mean = float(np.mean(tr_losses)) if tr_losses else np.nan
        val_mean = float(np.mean(val_losses)) if val_losses else np.nan
        y_true = np.concatenate(y_true) if y_true else np.array([])
        y_pred = np.concatenate(y_pred) if y_pred else np.array([])
        val_mae = float(np.mean(np.abs(y_true - y_pred))) if len(y_true) else np.nan

        print(
            f"[Model B] Ep {ep:03d}/{epochs} "
            f"trainMSE={tr_mean:.5f} valMSE={val_mean:.5f} valAgeMAE={val_mae:.3f}"
        )

        if val_mean < best_val:
            best_val = val_mean
            bad_epochs = 0
            best_state = {
                "mri_enc": _cpu_state(mri_enc),
                "age_head": _cpu_state(age_head),
            }
        else:
            bad_epochs += 1
            if cfg.USE_EARLY_STOP and bad_epochs >= cfg.EARLY_STOP_PATIENCE:
                print(f"[Model B] Early stopping at epoch {ep}.")
                break

    if best_state is None:
        raise RuntimeError("Model B training produced no valid checkpoint.")

    mri_enc.load_state_dict(best_state["mri_enc"])
    age_head.load_state_dict(best_state["age_head"])
    print(f"[Model B] Loaded best checkpoint: val loss={best_val:.6f}")
