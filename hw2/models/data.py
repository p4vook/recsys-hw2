from __future__ import annotations

import csv
import gzip
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import sparse

from .config import ExperimentConfig


@dataclass
class ZenDataset:
    """Processed, leakage-free Zen dataset splits mapped to contiguous integer IDs."""

    # Contiguous mappings
    user_ids: np.ndarray          # raw userId strings, len = n_users
    item_ids: np.ndarray          # raw itemId strings for available catalog, len = n_items
    item_to_idx: Dict[str, int]
    meta_df: pd.DataFrame         # indexed 0..n_items-1 aligned with item_ids

    # Full-dataset summary stats (before filtering) for EDA reporting
    raw_stats: Dict[str, int]
    raw_train_lens: np.ndarray
    raw_train_pos_lens: np.ndarray
    raw_test_lens: np.ndarray
    raw_test_pos_lens: np.ndarray
    raw_item_pos_counts: np.ndarray

    # Sparse CSR interaction matrices (n_users x n_items), restricted to available catalog:
    # *_pos has 1 for positive interactions; *_all has 1 for positive and -1 for negative (0-rated)
    hist_pos: sparse.csr_matrix
    hist_neg: sparse.csr_matrix
    attr_pos: sparse.csr_matrix
    attr_neg: sparse.csr_matrix
    val_pos: sparse.csr_matrix
    val_neg: sparse.csr_matrix
    test_pos: sparse.csr_matrix
    test_neg: sparse.csr_matrix

    # Per-user lists for fast indexing (item indices in 0..n_items-1)
    hist_pos_lists: List[np.ndarray]
    hist_neg_lists: List[np.ndarray]
    hist_seen_sets: List[set]     # items seen in history (inside catalog)
    train_seen_sets: List[set]    # all items seen in trainRatings (inside catalog)
    hist_attr_seen_sets: List[set]  # items seen in history + attr_train (inside catalog)
    attr_pos_sets: List[set]
    attr_neg_sets: List[set]
    val_pos_sets: List[set]
    val_neg_sets: List[set]
    test_pos_sets: List[set]
    test_neg_sets: List[set]

    # Protocol & exclusion accounting
    split_stats: Dict[str, int]
    val_eval_users: np.ndarray
    test_eval_users: np.ndarray


def _build_csr(
    rows: List[int], cols: List[int], n_users: int, n_items: int
) -> sparse.csr_matrix:
    if not rows:
        return sparse.csr_matrix((n_users, n_items), dtype=np.float32)
    data = np.ones(len(rows), dtype=np.float32)
    mat = sparse.csr_matrix(
        (data, (np.asarray(rows, dtype=np.int32), np.asarray(cols, dtype=np.int32))),
        shape=(n_users, n_items),
        dtype=np.float32,
    )
    mat.sum_duplicates()
    mat.data[:] = 1.0
    return mat


def load_and_split_zen(cfg: ExperimentConfig) -> ZenDataset:
    """Load Zen dataset, collect raw EDA stats, create reproducible subsample & splits.

    Guarantees zero leakage:
    - Subsample user selection uses ONLY trainRatings.
    - Available catalog is defined ONLY by positive frequency in `history`.
    - `testRatings` is preserved untouched for final evaluation.
    """
    data_dir = Path(cfg.data_dir)
    meta_path = data_dir / "item_meta.gz"
    ratings_path = data_dir / "user_ratings.gz"
    if not meta_path.exists() or not ratings_path.exists():
        raise FileNotFoundError(
            f"Zen dataset files not found in {data_dir}. "
            "See hw2/DATA.md for download instructions."
        )

    csv.field_size_limit(sys.maxsize)

    raw_users: List[Tuple[str, Dict[str, int], Dict[str, int]]] = []
    raw_train_lens: List[int] = []
    raw_train_pos_lens: List[int] = []
    raw_test_lens: List[int] = []
    raw_test_pos_lens: List[int] = []
    raw_train_pos_items: Counter = Counter()

    raw_train_pos_total = 0
    raw_train_neg_total = 0
    raw_test_pos_total = 0
    raw_test_neg_total = 0
    raw_all_items: set = set()

    with gzip.open(ratings_path, "rt", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            tr = json.loads(row["trainRatings"].replace("'", '"'))
            te = json.loads(row["testRatings"].replace("'", '"'))
            raw_users.append((row["userId"], tr, te))

            tr_pos = 0
            for k, v in tr.items():
                raw_all_items.add(k)
                if v == 1:
                    tr_pos += 1
                    raw_train_pos_items[k] += 1
            tr_neg = len(tr) - tr_pos
            raw_train_pos_total += tr_pos
            raw_train_neg_total += tr_neg
            raw_train_lens.append(len(tr))
            raw_train_pos_lens.append(tr_pos)

            te_pos = sum(1 for v in te.values() if v == 1)
            te_neg = len(te) - te_pos
            raw_test_pos_total += te_pos
            raw_test_neg_total += te_neg
            raw_test_lens.append(len(te))
            raw_test_pos_lens.append(te_pos)
            raw_all_items.update(te.keys())

    raw_stats = {
        "raw_users": len(raw_users),
        "raw_items": len(raw_all_items),
        "raw_train_interactions": raw_train_pos_total + raw_train_neg_total,
        "raw_train_pos": raw_train_pos_total,
        "raw_train_neg": raw_train_neg_total,
        "raw_test_interactions": raw_test_pos_total + raw_test_neg_total,
        "raw_test_pos": raw_test_pos_total,
        "raw_test_neg": raw_test_neg_total,
    }

    # 1. Reproducible user subsampling strictly by trainRatings
    eligible_idx = [
        i for i, (_, tr, _) in enumerate(raw_users) if sum(tr.values()) >= cfg.min_train_pos
    ]
    rng = np.random.default_rng(cfg.seed)
    n_sample = min(cfg.n_users, len(eligible_idx))
    sampled_idx = np.sort(rng.choice(eligible_idx, size=n_sample, replace=False))
    sub_users = [raw_users[i] for i in sampled_idx]
    del raw_users

    # 2. Per-user reproducible stratified split of trainRatings -> history / attr_train / val
    split_rng = np.random.default_rng(cfg.seed)
    user_splits = []
    hist_pos_counter: Counter = Counter()

    sub_train_inter = 0
    sub_train_pos = 0
    sub_test_inter = 0
    sub_test_pos = 0
    sub_val_pos_all = 0

    for uid, tr, te in sub_users:
        pos_keys = sorted(k for k, v in tr.items() if v == 1)
        neg_keys = sorted(k for k, v in tr.items() if v == 0)
        split_rng.shuffle(pos_keys)
        split_rng.shuffle(neg_keys)

        n_hp = max(1, int(round(cfg.history_ratio * len(pos_keys))))
        n_ap = max(1, int(round(cfg.attr_train_ratio * len(pos_keys))))
        if n_hp + n_ap >= len(pos_keys):
            n_ap = max(1, len(pos_keys) - n_hp - 1)
            n_hp = max(1, len(pos_keys) - n_ap - 1)

        h_pos = pos_keys[:n_hp]
        a_pos = pos_keys[n_hp : n_hp + n_ap]
        v_pos = pos_keys[n_hp + n_ap :]

        n_hn = int(round(cfg.history_ratio * len(neg_keys)))
        n_an = int(round(cfg.attr_train_ratio * len(neg_keys)))
        h_neg = neg_keys[:n_hn]
        a_neg = neg_keys[n_hn : n_hn + n_an]
        v_neg = neg_keys[n_hn + n_an :]

        for k in h_pos:
            hist_pos_counter[k] += 1

        t_pos = [k for k, v in te.items() if v == 1]
        t_neg = [k for k, v in te.items() if v == 0]

        sub_train_inter += len(tr)
        sub_train_pos += len(pos_keys)
        sub_test_inter += len(te)
        sub_test_pos += len(t_pos)
        sub_val_pos_all += len(v_pos)

        user_splits.append((uid, h_pos, h_neg, a_pos, a_neg, v_pos, v_neg, t_pos, t_neg))

    # 3. Load item metadata and define available catalog strictly from history
    meta_raw = pd.read_csv(
        meta_path, compression="gzip", dtype={"itemId": str}, usecols=["itemId", "title", "content"]
    )
    meta_raw["title"] = meta_raw["title"].fillna("").astype(str)
    meta_raw["content"] = meta_raw["content"].fillna("").astype(str)
    meta_raw = meta_raw.drop_duplicates(subset=["itemId"]).set_index("itemId")
    meta_set = set(meta_raw.index)

    catalog_ids = sorted(
        k for k, c in hist_pos_counter.items() if c >= cfg.min_hist_pos and k in meta_set
    )
    item_to_idx = {k: i for i, k in enumerate(catalog_ids)}
    n_users = len(user_splits)
    n_items = len(catalog_ids)

    meta_df = meta_raw.loc[catalog_ids].reset_index()

    # 4. Build contiguous sparse matrices & per-user sets restricted to available catalog
    hp_r, hp_c, hn_r, hn_c = [], [], [], []
    ap_r, ap_c, an_r, an_c = [], [], [], []
    vp_r, vp_c, vn_r, vn_c = [], [], [], []
    tp_r, tp_c, tn_r, tn_c = [], [], [], []

    hist_pos_lists: List[np.ndarray] = []
    hist_neg_lists: List[np.ndarray] = []
    hist_seen_sets: List[set] = []
    train_seen_sets: List[set] = []
    hist_attr_seen_sets: List[set] = []
    attr_pos_sets: List[set] = []
    attr_neg_sets: List[set] = []
    val_pos_sets: List[set] = []
    val_neg_sets: List[set] = []
    test_pos_sets: List[set] = []
    test_neg_sets: List[set] = []

    user_ids_arr = np.empty(n_users, dtype=object)

    for u, (uid, h_pos, h_neg, a_pos, a_neg, v_pos, v_neg, t_pos, t_neg) in enumerate(user_splits):
        user_ids_arr[u] = uid

        hp_idx = [item_to_idx[k] for k in h_pos if k in item_to_idx]
        hn_idx = [item_to_idx[k] for k in h_neg if k in item_to_idx]
        ap_idx = [item_to_idx[k] for k in a_pos if k in item_to_idx]
        an_idx = [item_to_idx[k] for k in a_neg if k in item_to_idx]
        vp_idx = [item_to_idx[k] for k in v_pos if k in item_to_idx]
        vn_idx = [item_to_idx[k] for k in v_neg if k in item_to_idx]
        tp_idx = [item_to_idx[k] for k in t_pos if k in item_to_idx]
        tn_idx = [item_to_idx[k] for k in t_neg if k in item_to_idx]

        hp_r.extend([u] * len(hp_idx)); hp_c.extend(hp_idx)
        hn_r.extend([u] * len(hn_idx)); hn_c.extend(hn_idx)
        ap_r.extend([u] * len(ap_idx)); ap_c.extend(ap_idx)
        an_r.extend([u] * len(an_idx)); an_c.extend(an_idx)
        vp_r.extend([u] * len(vp_idx)); vp_c.extend(vp_idx)
        vn_r.extend([u] * len(vn_idx)); vn_c.extend(vn_idx)
        tp_r.extend([u] * len(tp_idx)); tp_c.extend(tp_idx)
        tn_r.extend([u] * len(tn_idx)); tn_c.extend(tn_idx)

        hist_pos_lists.append(np.asarray(hp_idx, dtype=np.int32))
        hist_neg_lists.append(np.asarray(hn_idx, dtype=np.int32))

        h_seen = set(hp_idx) | set(hn_idx)
        ap_set = set(ap_idx)
        an_set = set(an_idx)
        ha_seen = h_seen | ap_set | an_set
        hist_seen_sets.append(h_seen)
        hist_attr_seen_sets.append(ha_seen)
        train_seen_sets.append(ha_seen | set(vp_idx) | set(vn_idx))

        attr_pos_sets.append(ap_set)
        attr_neg_sets.append(an_set)
        val_pos_sets.append(set(vp_idx))
        val_neg_sets.append(set(vn_idx))
        test_pos_sets.append(set(tp_idx))
        test_neg_sets.append(set(tn_idx))

    hist_pos = _build_csr(hp_r, hp_c, n_users, n_items)
    hist_neg = _build_csr(hn_r, hn_c, n_users, n_items)
    attr_pos = _build_csr(ap_r, ap_c, n_users, n_items)
    attr_neg = _build_csr(an_r, an_c, n_users, n_items)
    val_pos = _build_csr(vp_r, vp_c, n_users, n_items)
    val_neg = _build_csr(vn_r, vn_c, n_users, n_items)
    test_pos = _build_csr(tp_r, tp_c, n_users, n_items)
    test_neg = _build_csr(tn_r, tn_c, n_users, n_items)

    # Evaluation users: must have >= 1 positive anchor in history AND >= 1 eligible positive target
    val_eval_users = np.asarray(
        [u for u in range(n_users) if len(hist_pos_lists[u]) > 0 and len(val_pos_sets[u]) > 0],
        dtype=np.int32,
    )
    test_eval_users = np.asarray(
        [u for u in range(n_users) if len(hist_pos_lists[u]) > 0 and len(test_pos_sets[u]) > 0],
        dtype=np.int32,
    )

    test_targets_on_eval = sum(len(test_pos_sets[u]) for u in test_eval_users)
    val_targets_on_eval = sum(len(val_pos_sets[u]) for u in val_eval_users)
    users_no_hist_pos = sum(1 for u in range(n_users) if len(hist_pos_lists[u]) == 0)
    users_no_raw_test_pos = sum(1 for row in user_splits if len(row[7]) == 0)
    users_no_cat_test_pos = sum(1 for u in range(n_users) if len(test_pos_sets[u]) == 0)

    split_stats = {
        "eligible_users_train": len(eligible_idx),
        "sampled_users": n_users,
        "catalog_items": n_items,
        "sub_train_interactions_before_cat": sub_train_inter,
        "sub_train_pos_before_cat": sub_train_pos,
        "sub_test_interactions_before_cat": sub_test_inter,
        "sub_test_pos_before_cat": sub_test_pos,
        "sub_val_pos_before_cat": sub_val_pos_all,
        "hist_pos_interactions": int(hist_pos.nnz),
        "hist_neg_interactions": int(hist_neg.nnz),
        "attr_pos_interactions": int(attr_pos.nnz),
        "attr_neg_interactions": int(attr_neg.nnz),
        "val_pos_interactions": int(val_pos.nnz),
        "val_neg_interactions": int(val_neg.nnz),
        "test_pos_interactions": int(test_pos.nnz),
        "test_neg_interactions": int(test_neg.nnz),
        "val_eval_users": int(len(val_eval_users)),
        "val_excluded_users": int(n_users - len(val_eval_users)),
        "val_eval_targets": int(val_targets_on_eval),
        "val_excluded_targets": int(sub_val_pos_all - val_targets_on_eval),
        "test_eval_users": int(len(test_eval_users)),
        "test_excluded_users": int(n_users - len(test_eval_users)),
        "test_users_no_hist_pos": int(users_no_hist_pos),
        "test_users_no_raw_test_pos": int(users_no_raw_test_pos),
        "test_users_no_cat_test_pos": int(users_no_cat_test_pos),
        "test_eval_targets": int(test_targets_on_eval),
        "test_excluded_targets": int(sub_test_pos - test_targets_on_eval),
    }

    return ZenDataset(
        user_ids=user_ids_arr,
        item_ids=np.asarray(catalog_ids, dtype=object),
        item_to_idx=item_to_idx,
        meta_df=meta_df,
        raw_stats=raw_stats,
        raw_train_lens=np.asarray(raw_train_lens, dtype=np.int32),
        raw_train_pos_lens=np.asarray(raw_train_pos_lens, dtype=np.int32),
        raw_test_lens=np.asarray(raw_test_lens, dtype=np.int32),
        raw_test_pos_lens=np.asarray(raw_test_pos_lens, dtype=np.int32),
        raw_item_pos_counts=np.asarray(list(raw_train_pos_items.values()), dtype=np.int32),
        hist_pos=hist_pos,
        hist_neg=hist_neg,
        attr_pos=attr_pos,
        attr_neg=attr_neg,
        val_pos=val_pos,
        val_neg=val_neg,
        test_pos=test_pos,
        test_neg=test_neg,
        hist_pos_lists=hist_pos_lists,
        hist_neg_lists=hist_neg_lists,
        hist_seen_sets=hist_seen_sets,
        train_seen_sets=train_seen_sets,
        hist_attr_seen_sets=hist_attr_seen_sets,
        attr_pos_sets=attr_pos_sets,
        attr_neg_sets=attr_neg_sets,
        val_pos_sets=val_pos_sets,
        val_neg_sets=val_neg_sets,
        test_pos_sets=test_pos_sets,
        test_neg_sets=test_neg_sets,
        split_stats=split_stats,
        val_eval_users=val_eval_users,
        test_eval_users=test_eval_users,
    )
