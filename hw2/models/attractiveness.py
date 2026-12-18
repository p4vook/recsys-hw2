from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, CatBoostRanker, Pool

from .config import ExperimentConfig
from .data import ZenDataset
from .i2i_models import I2ICandidates
from .metrics import evaluate_group_ndcg


# Pair-level (anchor, candidate) features computed strictly from `history` + `item_meta` + predicted p_rel.
# No user-specific features here so the attractiveness model can pre-rank static i2i lists offline.
ATTR_FEATURE_COLS: List[str] = [
    "p_rel",
    "teacher_emb_sim",
    "teacher_lex_sim",
    "als_sim",
    "als_dot",
    "lgcn_sim",
    "lgcn_dot",
    "cooc_count",
    "cooc_cos",
    "cooc_jaccard",
    "cooc_cond",
    "cooc_pmi",
    "in_als",
    "in_lgcn",
    "in_cooc",
    "in_cont",
    "n_all_sources",
    "rrf_score",
    "rank_als",
    "rank_lgcn",
    "rank_cooc",
    "rank_cont",
    "svd_sim",
    "title_tfidf_sim",
    "title_jaccard",
    "title_overlap",
    "pair_shown_log",
    "hist_pair_ctr",
    "hist_pair_lift",
    "cand_hist_pos",
    "cand_hist_shown",
    "cand_hist_ctr",
    "cand_hist_wilson",
    "anch_hist_pos",
    "anch_hist_ctr",
    "ctr_ratio",
    "pop_ratio",
    "cand_title_len",
    "cand_content_len",
    "cand_has_question",
    "cand_has_exclam",
    "cand_has_digits",
]


@dataclass
class FilteredI2I:
    """Filtered i2i lists after relevance threshold with both relevance and attractiveness scores."""

    kept_orig_idx: np.ndarray    # indices into original I2ICandidates
    anchors: np.ndarray          # (N_filt,) int32
    cands: np.ndarray            # (N_filt,) int32
    indptr: np.ndarray           # (n_items + 1,) int64
    features_df: pd.DataFrame    # (N_filt, F_attr) float32
    p_rel: np.ndarray            # (N_filt,) float32
    s_attr: np.ndarray           # (N_filt,) float32 raw attractiveness score
    s_attr_prob: np.ndarray      # (N_filt,) float32 monotonic positive score in (0, 1)


@dataclass
class AttractivenessArtifacts:
    """Trained attractiveness model and (user, anchor) group NDCG@10 comparison."""

    filtered_i2i: FilteredI2I
    model_name: str
    model: object
    val_rel_metrics: Dict[str, float]
    val_attr_metrics: Dict[str, float]
    val_logloss_metrics: Dict[str, float]
    val_yetirank_metrics: Dict[str, float]
    test_rel_metrics: Dict[str, float]
    test_attr_metrics: Dict[str, float]
    n_train_groups: int
    n_train_rows: int
    feature_importance: pd.DataFrame


def build_filtered_features(
    i2i: I2ICandidates,
    p_rel: np.ndarray,
    kept_idx: np.ndarray,
    anchors_f: np.ndarray,
    cands_f: np.ndarray,
    indptr_f: np.ndarray,
) -> pd.DataFrame:
    """Assemble pair-level feature table for filtered i2i pairs."""
    df = i2i.features_df.iloc[kept_idx].copy().reset_index(drop=True)
    df["p_rel"] = p_rel[kept_idx].astype(np.float32)
    df["teacher_emb_sim"] = i2i.teacher_emb_sim[kept_idx].astype(np.float32)
    df["teacher_lex_sim"] = i2i.teacher_lex_sim[kept_idx].astype(np.float32)
    return df[ATTR_FEATURE_COLS]


def build_user_anchor_groups(
    hist_pos_lists: Sequence[np.ndarray],
    pos_sets: Sequence[Set[int]],
    neg_sets: Sequence[Set[int]],
    indptr_f: np.ndarray,
    cands_f: np.ndarray,
    users: Sequence[int],
    max_groups: int | None = None,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build (user, anchor_item) groups by intersecting filtered i2i lists with held-out user ratings.

    Keeps mixed groups with >= 1 positive and >= 1 negative observation, ensuring exact apples-to-apples
    NDCG@10 comparison between Relevance ordering and Attractiveness ordering on the exact same pairs.

    Returns:
        group_ids: (N_rows,) int64 contiguous group IDs
        pair_indices: (N_rows,) int32 indices into FilteredI2I
        labels: (N_rows,) int8 binary ratings (0 or 1)
    """
    user_list = list(users)
    if max_groups is not None:
        rng = np.random.default_rng(seed)
        rng.shuffle(user_list)

    group_ids_l: List[int] = []
    pair_idx_l: List[int] = []
    labels_l: List[int] = []
    gid = 0

    for u in user_list:
        p_set = pos_sets[u]
        n_set = neg_sets[u]
        if not p_set or not n_set:
            continue
        for a in hist_pos_lists[u]:
            st, en = indptr_f[a], indptr_f[a + 1]
            if en - st < 2:
                continue
            row_cands = cands_f[st:en]
            g_pairs: List[int] = []
            g_labels: List[int] = []
            has_pos = False
            has_neg = False
            for offset in range(en - st):
                ci = int(row_cands[offset])
                if ci in p_set:
                    g_pairs.append(st + offset)
                    g_labels.append(1)
                    has_pos = True
                elif ci in n_set:
                    g_pairs.append(st + offset)
                    g_labels.append(0)
                    has_neg = True
            if has_pos and has_neg:
                group_ids_l.extend([gid] * len(g_pairs))
                pair_idx_l.extend(g_pairs)
                labels_l.extend(g_labels)
                gid += 1
                if max_groups is not None and gid >= max_groups:
                    return (
                        np.asarray(group_ids_l, dtype=np.int64),
                        np.asarray(pair_idx_l, dtype=np.int32),
                        np.asarray(labels_l, dtype=np.int8),
                    )

    return (
        np.asarray(group_ids_l, dtype=np.int64),
        np.asarray(pair_idx_l, dtype=np.int32),
        np.asarray(labels_l, dtype=np.int8),
    )


def _extract_attr_sets(ds: ZenDataset) -> Tuple[List[Set[int]], List[Set[int]]]:
    """Convert attr_pos and attr_neg CSR matrices to per-user Python sets for fast lookup."""
    n_users = ds.attr_pos.shape[0]
    ap_sets = [set(ds.attr_pos.indices[ds.attr_pos.indptr[u] : ds.attr_pos.indptr[u + 1]].tolist()) for u in range(n_users)]
    an_sets = [set(ds.attr_neg.indices[ds.attr_neg.indptr[u] : ds.attr_neg.indptr[u + 1]].tolist()) for u in range(n_users)]
    return ap_sets, an_sets


def train_attractiveness_model(
    ds: ZenDataset,
    i2i: I2ICandidates,
    p_rel: np.ndarray,
    kept_idx: np.ndarray,
    anchors_f: np.ndarray,
    cands_f: np.ndarray,
    indptr_f: np.ndarray,
    cfg: ExperimentConfig,
    max_train_groups: int = 80_000,
) -> AttractivenessArtifacts:
    """Train and compare pointwise (Logloss) vs listwise (YetiRank) Attractiveness models."""
    X_filt = build_filtered_features(i2i, p_rel, kept_idx, anchors_f, cands_f, indptr_f)
    p_rel_f = p_rel[kept_idx].astype(np.float32)

    all_users = np.arange(len(ds.user_ids), dtype=np.int32)
    attr_pos_sets, attr_neg_sets = ds.attr_pos_sets, ds.attr_neg_sets

    tr_g, tr_idx, tr_y = build_user_anchor_groups(
        ds.hist_pos_lists,
        attr_pos_sets,
        attr_neg_sets,
        indptr_f,
        cands_f,
        users=all_users,
        max_groups=max_train_groups,
        seed=cfg.seed,
    )
    va_g, va_idx, va_y = build_user_anchor_groups(
        ds.hist_pos_lists,
        ds.val_pos_sets,
        ds.val_neg_sets,
        indptr_f,
        cands_f,
        users=ds.val_eval_users,
        max_groups=None,
        seed=cfg.seed,
    )
    te_g, te_idx, te_y = build_user_anchor_groups(
        ds.hist_pos_lists,
        ds.test_pos_sets,
        ds.test_neg_sets,
        indptr_f,
        cands_f,
        users=ds.test_eval_users,
        max_groups=None,
        seed=cfg.seed,
    )

    X_tr = X_filt.iloc[tr_idx]
    X_va = X_filt.iloc[va_idx]

    # Baseline on held-out groups: ordering by Relevance p_rel
    val_rel_metrics = evaluate_group_ndcg(va_g, va_y, p_rel_f[va_idx], k=cfg.top_k)
    test_rel_metrics = evaluate_group_ndcg(te_g, te_y, p_rel_f[te_idx], k=cfg.top_k)

    # Candidate A: CatBoostClassifier (Logloss on (u, a, c) interactions)
    clf = CatBoostClassifier(
        iterations=600,
        learning_rate=0.06,
        depth=6,
        loss_function="Logloss",
        eval_metric="AUC",
        random_seed=cfg.seed,
        thread_count=-1,
        verbose=False,
    )
    clf.fit(
        X_tr,
        tr_y,
        eval_set=(X_va, va_y),
        early_stopping_rounds=50,
        verbose=False,
    )
    s_clf_all = clf.predict_proba(X_filt)[:, 1].astype(np.float32)
    val_logloss_metrics = evaluate_group_ndcg(va_g, va_y, s_clf_all[va_idx], k=cfg.top_k)

    # Candidate B: CatBoostRanker (YetiRank directly optimizing NDCG inside (user, anchor) groups)
    train_pool = Pool(data=X_tr, label=tr_y.astype(np.float32), group_id=tr_g)
    val_pool = Pool(data=X_va, label=va_y.astype(np.float32), group_id=va_g)
    ranker = CatBoostRanker(
        iterations=600,
        learning_rate=0.06,
        depth=6,
        loss_function="YetiRank",
        eval_metric="NDCG:top=10",
        random_seed=cfg.seed,
        thread_count=-1,
        verbose=False,
    )
    ranker.fit(
        train_pool,
        eval_set=val_pool,
        early_stopping_rounds=50,
        verbose=False,
    )
    s_rank_all = ranker.predict(X_filt).astype(np.float32)
    val_yetirank_metrics = evaluate_group_ndcg(va_g, va_y, s_rank_all[va_idx], k=cfg.top_k)

    # Select winner strictly on validation Group NDCG@10 (never peeking at test)
    if val_yetirank_metrics[f"Group_NDCG@{cfg.top_k}"] >= val_logloss_metrics[f"Group_NDCG@{cfg.top_k}"]:
        best_name = "CatBoostRanker (YetiRank)"
        best_model = ranker
        s_attr = s_rank_all
        val_attr_metrics = val_yetirank_metrics
        # Monotonic positive transformation for multi-anchor aggregation
        z = (s_attr - float(s_attr.mean())) / max(float(s_attr.std()), 1e-6)
        s_attr_prob = (1.0 / (1.0 + np.exp(-np.clip(z, -10.0, 10.0)))).astype(np.float32)
        fi_vals = ranker.get_feature_importance(data=val_pool, type="PredictionValuesChange")
    else:
        best_name = "CatBoostClassifier (Logloss)"
        best_model = clf
        s_attr = s_clf_all
        val_attr_metrics = val_logloss_metrics
        s_attr_prob = s_clf_all
        fi_vals = clf.get_feature_importance()

    test_attr_metrics = evaluate_group_ndcg(te_g, te_y, s_attr[te_idx], k=cfg.top_k)

    fi = pd.DataFrame(
        {
            "feature": ATTR_FEATURE_COLS,
            "importance": np.asarray(fi_vals, dtype=np.float64),
        }
    ).sort_values("importance", ascending=False).reset_index(drop=True)

    filtered = FilteredI2I(
        kept_orig_idx=kept_idx,
        anchors=anchors_f,
        cands=cands_f,
        indptr=indptr_f,
        features_df=X_filt,
        p_rel=p_rel_f,
        s_attr=s_attr,
        s_attr_prob=s_attr_prob,
    )

    return AttractivenessArtifacts(
        filtered_i2i=filtered,
        model_name=best_name,
        model=best_model,
        val_rel_metrics=val_rel_metrics,
        val_attr_metrics=val_attr_metrics,
        val_logloss_metrics=val_logloss_metrics,
        val_yetirank_metrics=val_yetirank_metrics,
        test_rel_metrics=test_rel_metrics,
        test_attr_metrics=test_attr_metrics,
        n_train_groups=int(tr_g[-1] + 1) if len(tr_g) > 0 else 0,
        n_train_rows=int(len(tr_y)),
        feature_importance=fi,
    )
