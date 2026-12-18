from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Set

import numpy as np


def _discounts(k: int) -> np.ndarray:
    return 1.0 / np.log2(np.arange(2, k + 2, dtype=np.float64))


def ndcg_at_k_single(recs: Sequence[int], targets: Set[int], k: int = 10) -> float:
    """Compute binary NDCG@K against ALL eligible targets (including missed ones)."""
    n_rel = len(targets)
    if n_rel == 0:
        return 0.0
    disc = _discounts(k)
    dcg = 0.0
    for pos, item in enumerate(recs[:k]):
        if item in targets:
            dcg += disc[pos]
    idcg = float(disc[: min(n_rel, k)].sum())
    return dcg / idcg if idcg > 0.0 else 0.0


def recall_at_k_single(recs: Sequence[int], targets: Set[int], k: int = 10) -> float:
    """Compute Recall@K against ALL eligible targets."""
    n_rel = len(targets)
    if n_rel == 0:
        return 0.0
    hits = sum(1 for item in recs[:k] if item in targets)
    return hits / n_rel


def ap_at_k_single(recs: Sequence[int], targets: Set[int], k: int = 10) -> float:
    """Compute Average Precision@K against ALL eligible targets."""
    n_rel = len(targets)
    if n_rel == 0:
        return 0.0
    hits = 0
    score = 0.0
    for pos, item in enumerate(recs[:k], start=1):
        if item in targets:
            hits += 1
            score += hits / pos
    return score / min(n_rel, k)


def evaluate_recommendations(
    recs_by_user: Dict[int, Sequence[int]],
    eval_users: Iterable[int],
    target_sets: Sequence[Set[int]],
    n_catalog_items: int,
    k: int = 10,
) -> Dict[str, float]:
    """Evaluate personal top-K recommendations on the exact set of eval_users & all eligible targets."""
    ndcgs: List[float] = []
    recalls: List[float] = []
    hits_list: List[float] = []
    aps: List[float] = []
    unique_recommended: Set[int] = set()

    for u in eval_users:
        targets = target_sets[u]
        if not targets:
            continue
        recs = recs_by_user.get(u, ())[:k]
        unique_recommended.update(recs)
        ndcgs.append(ndcg_at_k_single(recs, targets, k=k))
        recalls.append(recall_at_k_single(recs, targets, k=k))
        hits_list.append(1.0 if any(it in targets for it in recs) else 0.0)
        aps.append(ap_at_k_single(recs, targets, k=k))

    return {
        f"NDCG@{k}": float(np.mean(ndcgs)) if ndcgs else 0.0,
        f"Recall@{k}": float(np.mean(recalls)) if recalls else 0.0,
        f"HitRate@{k}": float(np.mean(hits_list)) if hits_list else 0.0,
        f"MAP@{k}": float(np.mean(aps)) if aps else 0.0,
        f"Coverage@{k}": float(len(unique_recommended) / max(1, n_catalog_items)),
        "n_eval_users": int(len(ndcgs)),
    }


def evaluate_group_ndcg(
    group_ids: np.ndarray,
    labels: np.ndarray,
    scores: np.ndarray,
    k: int = 10,
) -> Dict[str, float]:
    """Compute mean NDCG@K, MRR@K, HitRate@K over (user, anchor_item) groups.

    Only groups with >= 1 positive and >= 2 total items are included (standard ranking protocol),
    and both compared rankers are evaluated on the exact same groups.
    """
    order = np.argsort(group_ids, kind="mergesort")
    g_sorted = group_ids[order]
    y_sorted = labels[order]
    s_sorted = scores[order]

    disc = _discounts(k)
    boundaries = np.flatnonzero(np.diff(g_sorted)) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [len(g_sorted)]))

    ndcgs: List[float] = []
    mrrs: List[float] = []
    hits: List[float] = []
    n_mixed_groups = 0

    for st, en in zip(starts, ends):
        if en - st < 2:
            continue
        y_g = y_sorted[st:en]
        n_pos = int(y_g.sum())
        if n_pos == 0 or n_pos == (en - st):
            continue
        n_mixed_groups += 1
        s_g = s_sorted[st:en]
        # Deterministic tie-breaking via mergesort on negated scores
        idx = np.argsort(-s_g, kind="mergesort")[:k]
        y_top = y_g[idx]

        dcg = float(np.sum(y_top * disc[: len(y_top)]))
        idcg = float(disc[: min(n_pos, k)].sum())
        ndcgs.append(dcg / idcg)

        pos_locs = np.flatnonzero(y_top)
        if len(pos_locs) > 0:
            mrrs.append(1.0 / (pos_locs[0] + 1))
            hits.append(1.0)
        else:
            mrrs.append(0.0)
            hits.append(0.0)

    return {
        f"Group_NDCG@{k}": float(np.mean(ndcgs)) if ndcgs else 0.0,
        f"Group_MRR@{k}": float(np.mean(mrrs)) if mrrs else 0.0,
        f"Group_HitRate@{k}": float(np.mean(hits)) if hits else 0.0,
        "n_groups": int(n_mixed_groups),
    }


def evaluate_candidate_recall_at_m(
    cands_by_user: Dict[int, Sequence[int]],
    eval_users: Iterable[int],
    target_sets: Sequence[Set[int]],
    m: int,
) -> Dict[str, float]:
    """Compute Recall@M and HitRate@M of user candidate pools at budget M."""
    recalls: List[float] = []
    hits: List[float] = []
    lens: List[int] = []
    for u in eval_users:
        targets = target_sets[u]
        if not targets:
            continue
        cands = cands_by_user.get(u, ())[:m]
        lens.append(len(cands))
        cset = set(cands)
        h = len(cset & targets)
        recalls.append(h / len(targets))
        hits.append(1.0 if h > 0 else 0.0)
    return {
        f"Recall@{m}": float(np.mean(recalls)) if recalls else 0.0,
        f"HitRate@{m}": float(np.mean(hits)) if hits else 0.0,
        "mean_user_cands": float(np.mean(lens)) if lens else 0.0,
    }
