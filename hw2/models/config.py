from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random
import numpy as np
import torch


@dataclass(frozen=True)
class ExperimentConfig:
    seed: int = 42
    data_dir: Path = Path("data/zen_dataset")
    cache_dir: Path = Path("cache")

    # Reproducible subsampling (strictly from trainRatings)
    n_users: int = 15_000
    min_train_pos: int = 15

    # Internal split ratios inside trainRatings per user
    history_ratio: float = 0.60
    attr_train_ratio: float = 0.25
    val_ratio: float = 0.15

    # Available catalog rule (strictly from history)
    min_hist_pos: int = 5

    # Content encoder (MPS-accelerated Russian sentence transformer)
    text_encoder_name: str = "cointegrated/rubert-tiny2"
    text_max_length: int = 128
    text_batch_size: int = 256
    tfidf_max_features: int = 60_000
    svd_components: int = 32

    # Base i2i models
    als_factors: int = 64
    als_regularization: float = 0.05
    als_alpha: float = 15.0
    als_iterations: int = 20

    lgcn_dim: int = 64
    lgcn_layers: int = 3
    lgcn_epochs: int = 25
    lgcn_batch_size: int = 8192
    lgcn_lr: float = 5e-3
    lgcn_weight_decay: float = 1e-4

    # i2i candidate pool sizes
    per_source_k: int = 25
    raw_i2i_k: int = 60

    # User candidate pool budget M
    user_cand_m: int = 150
    top_k: int = 10


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
