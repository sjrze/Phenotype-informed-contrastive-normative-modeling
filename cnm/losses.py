"""CNM losses: tabular-neighbour and participant-paired contrastive losses, variance
regularization and masked tabular reconstruction."""



import torch
import torch.nn as nn
import torch.nn.functional as F


mse = nn.MSELoss()


def clip_loss_standard(z_mri: torch.Tensor, z_tab: torch.Tensor, temperature: float) -> torch.Tensor:
    z_mri = F.normalize(z_mri, dim=1)
    z_tab = F.normalize(z_tab, dim=1)
    logits = (z_mri @ z_tab.T) / temperature
    labels = torch.arange(len(z_mri), device=z_mri.device)
    return F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)


def clip_loss_tabnn(
    z_mri: torch.Tensor,
    z_tab: torch.Tensor,
    age: torch.Tensor,
    temperature: float,
    max_pos_age_diff: float = 5.0,
    topk_pos: int = 10,
    min_pos: int = 2,
    age_gate: bool = False,
    sim_weighted: bool = True,
    tau_tab: float = 0.15,
    eps: float = 1e-8,
    neutralize_age_near: bool = True,
) -> torch.Tensor:
    z_mri = F.normalize(z_mri, dim=1)
    z_tab = F.normalize(z_tab, dim=1)

    B = z_mri.size(0)
    device = z_mri.device
    eye = torch.eye(B, device=device, dtype=torch.bool)

    temp = max(float(temperature), eps)
    logits = (z_mri @ z_tab.T) / temp  # (B,B)

    sim_tab = z_tab @ z_tab.T
    sim_tab = sim_tab.masked_fill(eye, float("-inf"))

    if age_gate:
        a = age.view(-1).float()
        age_diff = torch.abs(a[:, None] - a[None, :])
        age_ok = (age_diff <= float(max_pos_age_diff))
        sim_tab = sim_tab.masked_fill(~age_ok, float("-inf"))
    else:
        age_ok = torch.ones((B, B), device=device, dtype=torch.bool)

    k = int(max(1, min(topk_pos, B - 1)))
    topk_vals, topk_idx = torch.topk(sim_tab, k=k, dim=1)

    pos = torch.zeros((B, B), device=device, dtype=torch.bool)
    rows = torch.arange(B, device=device).unsqueeze(1).expand_as(topk_idx)
    finite = torch.isfinite(topk_vals)
    pos[rows[finite], topk_idx[finite]] = True

    pos_count = pos.sum(dim=1)
    need_fb = pos_count < int(min_pos)

    if sim_weighted:
        tau = max(float(tau_tab), eps)
        w = torch.zeros((B, B), device=device, dtype=logits.dtype)
        w[pos] = (sim_tab[pos] / tau).clamp(min=-50.0, max=50.0)
        w = w.masked_fill(~pos, float("-inf"))
        w = torch.softmax(w, dim=1)
        w_pos = w
    else:
        w_pos = pos.float()
        w_pos = w_pos / (w_pos.sum(dim=1, keepdim=True) + eps)

    w_diag = torch.zeros((B, B), device=device, dtype=logits.dtype)
    w_diag[torch.arange(B, device=device), torch.arange(B, device=device)] = 1.0

    if neutralize_age_near and age_gate:
        neutral = age_ok & (~pos) & (~eye)
    else:
        neutral = torch.zeros((B, B), device=device, dtype=torch.bool)

    def _row_loss(sim: torch.Tensor, wpos: torch.Tensor, neutral_mask: torch.Tensor) -> torch.Tensor:
        denom_mask = eye | neutral_mask
        sim_den = sim.masked_fill(denom_mask, float("-inf"))
        log_den = torch.logsumexp(sim_den, dim=1)

        wpos_safe = wpos.clamp_min(eps)
        num_terms = sim + torch.log(wpos_safe)
        num_terms = num_terms.masked_fill(wpos <= 0.0, float("-inf"))
        log_num = torch.logsumexp(num_terms, dim=1)

        return -(log_num - log_den)

    loss_rows = _row_loss(logits, w_pos, neutral)
    loss_rows_fb = _row_loss(logits, w_diag, torch.zeros_like(neutral))
    loss_i2t = torch.where(need_fb, loss_rows_fb, loss_rows).mean()

    loss_rows_t = _row_loss(logits.T, w_pos.T, neutral.T)
    loss_rows_fb_t = _row_loss(logits.T, w_diag, torch.zeros_like(neutral.T))
    loss_t2i = torch.where(need_fb, loss_rows_fb_t, loss_rows_t).mean()

    loss = loss_i2t + loss_t2i
    if not torch.isfinite(loss):
        labels = torch.arange(B, device=device)
        loss = F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)
    return loss


def variance_regularizer(z: torch.Tensor, target_std: float = 1.0) -> torch.Tensor:
    """
    VICReg-style variance penalty: encourage per-dimension std >= target_std.

    Applied to the unnormalized projection outputs.
    """
    if z.ndim != 2 or z.size(0) < 2:
        return torch.tensor(0.0, device=z.device)
    std = torch.sqrt(z.var(dim=0) + 1e-4)
    return torch.mean(F.relu(target_std - std))


def masked_recon_loss(tab_pred: torch.Tensor, tab_true: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if mask is None or mask.sum() == 0:
        return torch.tensor(0.0, device=tab_true.device)
    diff = (tab_pred - tab_true)[mask]
    return torch.mean(diff * diff)
