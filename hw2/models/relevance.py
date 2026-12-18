from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

from .config import ExperimentConfig
from .content import ContentArtifacts, pair_dense_dot, pair_sparse_cosine
from .i2i_models import I2ICandidates
from .metrics import evaluate_candidate_recall_at_m


# Pure symmetric collaborative + compact lexical/SVD features (NO teacher scores and NO source-membership flags).
REL_FEATURE_COLS: List[str] = [
    "als_sim",
    "als_dot",
    "lgcn_sim",
    "lgcn_dot",
    "cooc_count",
    "cooc_cos",
    "cooc_jaccard",
    "cooc_cond",
    "cooc_pmi",
    "svd_sim",
    "title_tfidf_sim",
    "title_jaccard",
    "title_overlap",
    "title_len_ratio",
    "content_len_ratio",
]


@dataclass
class RelevanceArtifacts:
    """Automatic silver relevance labels, trained relevance classifier, and predictions."""

    silver_labels: np.ndarray            # (N_pairs,) int8
    label_thresholds: Dict[str, float]   # numeric emb/lex thresholds calibrated vs random pairs
    train_mask: np.ndarray               # (N_pairs,) bool (disjoint anchor split)
    val_mask: np.ndarray                 # (N_pairs,) bool
    eval_mask: np.ndarray                # (N_pairs,) bool (held-out anchors for evaluation)
    model: CatBoostClassifier
    p_rel: np.ndarray                    # (N_pairs,) float32 predicted relevance probability
    eval_metrics: Dict[str, float]       # ROC-AUC, PR-AUC, F1 on held-out labeled pairs
    feature_importance: pd.DataFrame


def build_silver_relevance_labels(
    i2i: I2ICandidates,
    content: ContentArtifacts,
    seed: int = 42,
    n_random_pairs: int = 200_000,
    q_med: float = 0.90,
    q_high: float = 0.98,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Construct automatic silver relevance labels calibrated against random catalog pairs.

    A pair (anchor, candidate) is labeled relevant (1) when its semantic (text encoder cosine)
    and lexical (full-article TF-IDF cosine) similarities significantly exceed the random
    background distribution:
      (emb >= rand_p90 AND lex >= rand_p90) OR (emb >= rand_p98) OR (lex >= rand_p98).
    """
    n_items = content.emb_text.shape[0]
    rng = np.random.default_rng(seed)
    ra = rng.integers(0, n_items, size=n_random_pairs, dtype=np.int32)
    rb = rng.integers(0, n_items, size=n_random_pairs, dtype=np.int32)
    valid = ra != rb
    ra, rb = ra[valid], rb[valid]

    rand_emb = pair_dense_dot(content.emb_text, ra, rb)
    rand_lex = pair_sparse_cosine(content.tfidf_full, ra, rb)

    emb_med = float(np.quantile(rand_emb, q_med))
    emb_high = float(np.quantile(rand_emb, q_high))
    lex_med = float(np.quantile(rand_lex, q_med))
    lex_high = float(np.quantile(rand_lex, q_high))

    emb = i2i.teacher_emb_sim
    lex = i2i.teacher_lex_sim
    y = (
        ((emb >= emb_med) & (lex >= lex_med))
        | (emb >= emb_high)
        | (lex >= lex_high)
    ).astype(np.int8)

    thresholds = {
        "rand_emb_p50": float(np.quantile(rand_emb, 0.50)),
        "rand_lex_p50": float(np.quantile(rand_lex, 0.50)),
        "emb_med_p90": emb_med,
        "emb_high_p98": emb_high,
        "lex_med_p90": lex_med,
        "lex_high_p98": lex_high,
        "positive_rate": float(y.mean()),
    }
    return y, thresholds


def train_relevance_model(
    i2i: I2ICandidates,
    content: ContentArtifacts,
    cfg: ExperimentConfig,
    max_train_pairs: int = 500_000,
) -> RelevanceArtifacts:
    """Train CatBoostClassifier to predict pair relevance on anchor-disjoint splits."""
    y, label_thresholds = build_silver_relevance_labels(i2i, content, seed=cfg.seed)
    n_items = len(i2i.indptr) - 1

    # Anchor-disjoint split (70% train / 15% val / 15% held-out eval)
    rng = np.random.default_rng(cfg.seed)
    perm_items = rng.permutation(n_items)
    n_tr = int(0.70 * n_items)
    n_va = int(0.15 * n_items)

    anchor_split = np.zeros(n_items, dtype=np.int8)
    anchor_split[perm_items[n_tr : n_tr + n_va]] = 1
    anchor_split[perm_items[n_tr + n_va :]] = 2

    pair_split = anchor_split[i2i.anchors]
    train_mask = pair_split == 0
    val_mask = pair_split == 1
    eval_mask = pair_split == 2

    X_all = i2i.features_df[REL_FEATURE_COLS]
    train_idx = np.flatnonzero(train_mask)
    if len(train_idx) > max_train_pairs:
        train_idx = np.sort(rng.choice(train_idx, size=max_train_pairs, replace=False))
    val_idx = np.flatnonzero(val_mask)
    eval_idx = np.flatnonzero(eval_mask)

    model = CatBoostClassifier(
        iterations=600,
        learning_rate=0.07,
        depth=6,
        loss_function="Logloss",
        eval_metric="AUC",
        random_seed=cfg.seed,
        thread_count=-1,
        verbose=False,
    )
    model.fit(
        X_all.iloc[train_idx],
        y[train_idx],
        eval_set=(X_all.iloc[val_idx], y[val_idx]),
        early_stopping_rounds=50,
        verbose=False,
    )

    p_rel = model.predict_proba(X_all)[:, 1].astype(np.float32)

    y_eval = y[eval_idx]
    p_eval = p_rel[eval_idx]
    pred_05 = (p_eval >= 0.5).astype(np.int8)
    eval_metrics = {
        "ROC_AUC": float(roc_auc_score(y_eval, p_eval)),
        "PR_AUC": float(average_precision_score(y_eval, p_eval)),
        "F1@0.5": float(f1_score(y_eval, pred_05)),
        "Precision@0.5": float(precision_score(y_eval, pred_05)),
        "Recall@0.5": float(recall_score(y_eval, pred_05)),
        "Base_Relevant_Share": float(y_eval.mean()),
        "n_eval_pairs": int(len(eval_idx)),
    }

    fi = pd.DataFrame(
        {
            "feature": REL_FEATURE_COLS,
            "importance": model.get_feature_importance(),
        }
    ).sort_values("importance", ascending=False).reset_index(drop=True)

    return RelevanceArtifacts(
        silver_labels=y,
        label_thresholds=label_thresholds,
        train_mask=train_mask,
        val_mask=val_mask,
        eval_mask=eval_mask,
        model=model,
        p_rel=p_rel,
        eval_metrics=eval_metrics,
        feature_importance=fi,
    )


def filter_i2i_by_threshold(
    i2i: I2ICandidates,
    p_rel: np.ndarray,
    threshold: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply relevance threshold filter `p_rel >= threshold` and rebuild CSR indptr per anchor."""
    n_items = len(i2i.indptr) - 1
    keep_mask = p_rel >= threshold
    kept_idx = np.flatnonzero(keep_mask)
    anchors_f = i2i.anchors[kept_idx]
    cands_f = i2i.cands[kept_idx]
    counts = np.bincount(anchors_f, minlength=n_items)
    indptr_f = np.zeros(n_items + 1, dtype=np.int64)
    np.cumsum(counts, out=indptr_f[1:])
    return kept_idx, anchors_f, cands_f, indptr_f


def assemble_user_candidates_from_scores(
    hist_pos_lists: Sequence[np.ndarray],
    seen_sets: Sequence[Set[int]],
    indptr: np.ndarray,
    cands: np.ndarray,
    pair_scores: np.ndarray,
    users: Sequence[int],
    max_m: int,
) -> Dict[int, List[int]]:
    """Assemble top-M personal candidates per user from pre-sorted i2i lists using rank-weighted sum."""
    n_items = len(indptr) - 1
    sorted_cands = np.empty_like(cands)
    sorted_weights = np.empty(len(cands), dtype=np.float32)

    for a in range(n_items):
        st, en = indptr[a], indptr[a + 1]
        if st == en:
            continue
        s = pair_scores[st:en]
        order = np.argsort(-s, kind="mergesort")
        c_ord = cands[st:en][order]
        s_ord = s[order]
        ranks = np.arange(len(order), dtype=np.float32)
        w = np.maximum(s_ord, 1e-4) / np.log2(ranks + 2.0)
        sorted_cands[st:en] = c_ord
        sorted_weights[st:en] = w

    sc_list = sorted_cands.tolist()
    sw_list = sorted_weights.tolist()
    indptr_l = indptr.tolist()

    out: Dict[int, List[int]] = {}
    for u in users:
        ui = int(u)
        seen = seen_sets[ui]
        scores_acc: Dict[int, float] = {}
        for a in hist_pos_lists[ui]:
            st = indptr_l[a]
            en = indptr_l[a + 1]
            for j in range(st, en):
                ci = sc_list[j]
                if ci not in seen:
                    scores_acc[ci] = scores_acc.get(ci, 0.0) + sw_list[j]
        if scores_acc:
            top_items = sorted(scores_acc.items(), key=lambda kv: (-kv[1], kv[0]))[:max_m]
            out[ui] = [it for it, _ in top_items]
        else:
            out[ui] = []
    return out


def evaluate_relevance_threshold_sweep(
    i2i: I2ICandidates,
    rel: RelevanceArtifacts,
    hist_pos_lists: Sequence[np.ndarray],
    seen_sets: Sequence[Set[int]],
    val_eval_users: np.ndarray,
    val_pos_sets: Sequence[Set[int]],
    thresholds: Sequence[float] = (0.0, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75),
    m_budget: int = 150,
    eval_user_sample: int = 5000,
    seed: int = 42,
) -> pd.DataFrame:
    """Measure relevant-object share, mean list length, and user Recall@M under uniform scoring."""
    rng = np.random.default_rng(seed)
    if len(val_eval_users) > eval_user_sample:
        sample_users = np.sort(rng.choice(val_eval_users, size=eval_user_sample, replace=False))
    else:
        sample_users = val_eval_users

    eval_mask = rel.eval_mask
    y_eval = rel.silver_labels[eval_mask]
    p_eval = rel.p_rel[eval_mask]
    base_rrf = i2i.features_df["rrf_score"].values

    rows = []
    for thr in thresholds:
        kept_idx, _, cands_f, indptr_f = filter_i2i_by_threshold(i2i, rel.p_rel, thr)
        list_lens = np.diff(indptr_f)
        mean_len = float(list_lens.mean())
        empty_frac = float((list_lens == 0).mean())

        eval_keep = p_eval >= thr
        if np.any(eval_keep):
            rel_share = float(y_eval[eval_keep].mean())
            pair_recall = float(y_eval[eval_keep].sum() / max(1, y_eval.sum()))
        else:
            rel_share = 0.0
            pair_recall = 0.0

        # Uniform scoring rule (base RRF score) before and after filtering isolates the pure filter effect
        cands_rrf = assemble_user_candidates_from_scores(
            hist_pos_lists=hist_pos_lists,
            seen_sets=seen_sets,
            indptr=indptr_f,
            cands=cands_f,
            pair_scores=base_rrf[kept_idx],
            users=sample_users,
            max_m=m_budget,
        )
        rec_rrf = evaluate_candidate_recall_at_m(cands_rrf, sample_users, val_pos_sets, m=m_budget)

        # Also check Recall@M when aggregating strictly by predicted relevance p_rel
        cands_prel = assemble_user_candidates_from_scores(
            hist_pos_lists=hist_pos_lists,
            seen_sets=seen_sets,
            indptr=indptr_f,
            cands=cands_f,
            pair_scores=rel.p_rel[kept_idx],
            users=sample_users,
            max_m=m_budget,
        )
        rec_prel = evaluate_candidate_recall_at_m(cands_prel, sample_users, val_pos_sets, m=m_budget)

        rows.append(
            {
                "threshold": thr,
                "mean_list_len": mean_len,
                "empty_anchors_pct": 100.0 * empty_frac,
                "relevant_share_eval": rel_share,
                "relevant_pair_recall": pair_recall,
                f"Recall@{m_budget}_RRF": rec_rrf[f"Recall@{m_budget}"],
                f"HitRate@{m_budget}_RRF": rec_rrf[f"HitRate@{m_budget}"],
                f"Recall@{m_budget}_pRel": rec_prel[f"Recall@{m_budget}"],
                "mean_user_cands": rec_rrf["mean_user_cands"],
            }
        )

    return pd.DataFrame(rows)
