"""Seeding and the in-memory MRI cache."""

import random
from typing import Dict

import numpy as np

import torch


def set_seed(seed: int, deterministic: bool = False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True)
        except Exception:
            pass


def _cache_put(cache: Dict[str, torch.Tensor], key: str, val: torch.Tensor, max_items: int):
    if max_items is None or max_items <= 0:
        return
    if key in cache:
        return
    if len(cache) >= max_items:
        cache.pop(next(iter(cache)))  # FIFO eviction
    cache[key] = val
