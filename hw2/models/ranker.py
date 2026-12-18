from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Set, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from catboost import CatBoostRanker, Pool

from .attractiveness import FilteredI2I
from .config import ExperimentConfig, get_device
from .content import ContentArtifacts
from .data import ZenDataset
from .i2i_models import BaseModelsArtifacts


@dataclass
class UserCandidateDataset:
    """Assembled user-level candidate pools with rich (user, candidate) features."""

    user_ids: np.ndarray         # (N_rows,) int32
    cand_ids: np.ndarray         # (N_rows,) int32
    indptr: np.ndarray           # (n_users + 1,) int64 offsets per user index in `users_order`
    users_order: np.ndarray      # (n_eval_users,) int32
    features_df: pd.DataFrame    # (N_rows, F_rank) float32
    labels: np.ndarray | None    # (N_rows,) int8 binary target (1 if positive target, else 0)


def recommend_popularity(
    ds: ZenDataset,
    base: BaseModelsArtifacts,
    users: Sequence[int],
    seen_sets: Sequence[Set[int]],
    k: int = 10,
) -> Dict[int, List[int]]:
    """Non-personalized Popularity baseline ranked by `history` positive count, excluding seen items."""
    pop_order = np.argsort(-base.item_hist_stats["hist_pos"].values, kind="mergesort")
    recs: Dict[int, List[int]] = {}
    for u in users:
        seen = seen_sets[u]
        u_recs: List[int] = []
        for it in pop_order:
            ii = int(it)
            if ii not in seen:
                u_recs.append(ii)
                if len(u_recs) == k:
                    break
        recs[int(u)] = u_recs
    return recs


def _compute_user_profiles(
    ds: ZenDataset,
    base: BaseModelsArtifacts,
    content: ContentArtifacts,
) -> Dict[str, np.ndarray]:
    """Compute normalized user preference profiles strictly from `history`."""
    n_users = len(ds.user_ids)

    # Normalized ALS & LightGCN user factors
    als_u = base.als_user_factors
    als_u_norm = als_u / np.maximum(np.linalg.norm(als_u, axis=1, keepdims=True), 1e-8)

    lgcn_u = base.lgcn_user_emb
    lgcn_u_norm = lgcn_u / np.maximum(np.linalg.norm(lgcn_u, axis=1, keepdims=True), 1e-8)

    # User positive & negative text centroids from `history`
    pos_counts = np.maximum(np.asarray(ds.hist_pos.sum(axis=1)).ravel(), 1.0).astype(np.float32)
    neg_counts = np.maximum(np.asarray(ds.hist_neg.sum(axis=1)).ravel(), 1.0).astype(np.float32)

    u_pos_text = (ds.hist_pos @ content.emb_text) / pos_counts[:, None]
    u_pos_text = u_pos_text / np.maximum(np.linalg.norm(u_pos_text, axis=1, keepdims=True), 1e-8)

    u_neg_text = (ds.hist_neg @ content.emb_text) / neg_counts[:, None]
    u_neg_text = u_neg_text / np.maximum(np.linalg.norm(u_neg_text, axis=1, keepdims=True), 1e-8)

    # User negative ALS centroid (captures topics/items the user explicitly rejected in `history`)
    u_neg_als = (ds.hist_neg @ base.als_item_norm) / neg_counts[:, None]
    u_neg_als = u_neg_als / np.maximum(np.linalg.norm(u_neg_als, axis=1, keepdims=True), 1e-8)

    u_hist_pos = np.asarray(ds.hist_pos.sum(axis=1)).ravel().astype(np.float32)
    u_hist_neg = np.asarray(ds.hist_neg.sum(axis=1)).ravel().astype(np.float32)
    u_hist_shown = u_hist_pos + u_hist_neg
    u_hist_ctr = (u_hist_pos + 5.0 * base.global_hist_ctr) / (u_hist_shown + 5.0)

    return {
        "als_u": als_u.astype(np.float32),
        "als_u_norm": als_u_norm.astype(np.float32),
        "lgcn_u": lgcn_u.astype(np.float32),
        "lgcn_u_norm": lgcn_u_norm.astype(np.float32),
        "u_pos_text": u_pos_text.astype(np.float32),
        "u_neg_text": u_neg_text.astype(np.float32),
        "u_neg_als": u_neg_als.astype(np.float32),
        "u_hist_pos": u_hist_pos,
        "u_hist_shown": u_hist_shown,
        "u_hist_ctr": u_hist_ctr.astype(np.float32),
    }


def _precompute_sorted_i2i_arrays(filtered: FilteredI2I) -> Dict[str, np.ndarray]:
    """Pre-sort each anchor's filtered i2i list by attractiveness and record both attr & rel ranks."""
    n_items = len(filtered.indptr) - 1
    n_pairs = len(filtered.cands)

    out_cands = np.empty(n_pairs, dtype=np.int32)
    out_attr_prob = np.empty(n_pairs, dtype=np.float32)
    out_attr_raw = np.empty(n_pairs, dtype=np.float32)
    out_rel = np.empty(n_pairs, dtype=np.float32)
    out_attr_rank = np.empty(n_pairs, dtype=np.float32)
    out_rel_rank = np.empty(n_pairs, dtype=np.float32)

    f_df = filtered.features_df
    cooc_cos_in = f_df["cooc_cos"].values
    als_sim_in = f_df["als_sim"].values
    lgcn_sim_in = f_df["lgcn_sim"].values
    emb_sim_in = f_df["teacher_emb_sim"].values
    pair_ctr_in = f_df["hist_pair_ctr"].values

    out_cooc_cos = np.empty(n_pairs, dtype=np.float32)
    out_als_sim = np.empty(n_pairs, dtype=np.float32)
    out_lgcn_sim = np.empty(n_pairs, dtype=np.float32)
    out_emb_sim = np.empty(n_pairs, dtype=np.float32)
    out_pair_ctr = np.empty(n_pairs, dtype=np.float32)

    indptr = filtered.indptr
    for a in range(n_items):
        st, en = indptr[a], indptr[a + 1]
        if st == en:
            continue
        k = en - st
        s_a = filtered.s_attr[st:en]
        s_r = filtered.p_rel[st:en]

        order_a = np.argsort(-s_a, kind="mergesort")
        # Compute relevance rank inside this anchor's filtered list
        order_r = np.argsort(-s_r, kind="mergesort")
        rel_rank_local = np.empty(k, dtype=np.float32)
        rel_rank_local[order_r] = np.arange(1, k + 1, dtype=np.float32)

        idx = st + order_a
        out_cands[st:en] = filtered.cands[idx]
        out_attr_prob[st:en] = filtered.s_attr_prob[idx]
        out_attr_raw[st:en] = filtered.s_attr[idx]
        out_rel[st:en] = filtered.p_rel[idx]
        out_attr_rank[st:en] = np.arange(1, k + 1, dtype=np.float32)
        out_rel_rank[st:en] = rel_rank_local[order_a]

        out_cooc_cos[st:en] = cooc_cos_in[idx]
        out_als_sim[st:en] = als_sim_in[idx]
        out_lgcn_sim[st:en] = lgcn_sim_in[idx]
        out_emb_sim[st:en] = emb_sim_in[idx]
        out_pair_ctr[st:en] = pair_ctr_in[idx]

    out_attr_w = (out_attr_prob / np.log2(out_attr_rank + 1.0)).astype(np.float32)
    out_attr_rrf = (1.0 / (15.0 + out_attr_rank)).astype(np.float32)
    out_rel_rrf = (1.0 / (15.0 + out_rel_rank)).astype(np.float32)

    return {
        "indptr": indptr.tolist(),
        "cands": out_cands.tolist(),
        "attr_w": out_attr_w.tolist(),
        "attr_prob": out_attr_prob.tolist(),
        "attr_raw": out_attr_raw.tolist(),
        "attr_rrf": out_attr_rrf.tolist(),
        "p_rel": out_rel.tolist(),
        "rel_rrf": out_rel_rrf.tolist(),
        "attr_rank": out_attr_rank.tolist(),
        "rel_rank": out_rel_rank.tolist(),
        "cooc_cos": out_cooc_cos.tolist(),
        "als_sim": out_als_sim.tolist(),
        "lgcn_sim": out_lgcn_sim.tolist(),
        "emb_sim": out_emb_sim.tolist(),
        "pair_ctr": out_pair_ctr.tolist(),
    }


def build_user_candidate_dataset(
    ds: ZenDataset,
    base: BaseModelsArtifacts,
    content: ContentArtifacts,
    filtered: FilteredI2I,
    users: np.ndarray,
    seen_sets: Sequence[Set[int]],
    target_pos_sets: Sequence[Set[int]] | None,
    max_m: int = 150,
    sorted_i2i: Dict[str, np.ndarray] | None = None,
    user_profiles: Dict[str, np.ndarray] | None = None,
    keep_only_users_with_hit: bool = False,
) -> UserCandidateDataset:
    """Assemble top-M personal candidates per user from filtered i2i lists + rich (u, c) features."""
    if sorted_i2i is None:
        sorted_i2i = _precompute_sorted_i2i_arrays(filtered)
    if user_profiles is None:
        user_profiles = _compute_user_profiles(ds, base, content)

    indptr = sorted_i2i["indptr"]
    cands_arr = sorted_i2i["cands"]
    attr_w_arr = sorted_i2i["attr_w"]
    attr_prob_arr = sorted_i2i["attr_prob"]
    attr_raw_arr = sorted_i2i["attr_raw"]
    attr_rrf_arr = sorted_i2i["attr_rrf"]
    rel_arr = sorted_i2i["p_rel"]
    rel_rrf_arr = sorted_i2i["rel_rrf"]
    attr_rank_arr = sorted_i2i["attr_rank"]
    rel_rank_arr = sorted_i2i["rel_rank"]
    cooc_cos_arr = sorted_i2i["cooc_cos"]
    als_sim_arr = sorted_i2i["als_sim"]
    lgcn_sim_arr = sorted_i2i["lgcn_sim"]
    emb_sim_arr = sorted_i2i["emb_sim"]
    pair_ctr_arr = sorted_i2i["pair_ctr"]

    u_ids_l: List[int] = []
    c_ids_l: List[int] = []
    y_l: List[int] = []
    kept_users_l: List[int] = []
    user_indptr_l: List[int] = [0]

    # Aggregated i2i feature columns (21 features)
    agg_cols: List[List[float]] = [[] for _ in range(21)]

    for u in users:
        ui = int(u)
        anchors = ds.hist_pos_lists[ui]
        n_anch = float(max(1, len(anchors)))
        seen = seen_sets[ui]

        # dict: cand -> [cnt, attr_wsum, attr_prob_sum, attr_prob_max, attr_raw_max, attr_rrf,
        #                rel_sum, rel_max, rel_rrf, best_ar, sum_ar, best_rr,
        #                cooc_sum, cooc_max, als_max, lgcn_max, emb_max, pctr_max]
        acc: Dict[int, List[float]] = {}

        for a in anchors:
            st = indptr[a]
            en = indptr[a + 1]
            for idx in range(st, en):
                ci = cands_arr[idx]
                if ci in seen:
                    continue
                aw = attr_w_arr[idx]
                ap = attr_prob_arr[idx]
                araw = attr_raw_arr[idx]
                arrf = attr_rrf_arr[idx]
                pr = rel_arr[idx]
                rrrf = rel_rrf_arr[idx]
                ar = attr_rank_arr[idx]
                rr = rel_rank_arr[idx]
                cc = cooc_cos_arr[idx]
                as_ = als_sim_arr[idx]
                ls_ = lgcn_sim_arr[idx]
                es_ = emb_sim_arr[idx]
                pc_ = pair_ctr_arr[idx]

                rec = acc.get(ci)
                if rec is None:
                    acc[ci] = [
                        1.0, aw, ap, ap, araw, arrf,
                        pr, pr, rrrf, ar, ar, rr,
                        cc, cc, as_, ls_, es_, pc_,
                    ]
                else:
                    rec[0] += 1.0
                    rec[1] += aw
                    rec[2] += ap
                    if ap > rec[3]:
                        rec[3] = ap
                    if araw > rec[4]:
                        rec[4] = araw
                    rec[5] += arrf
                    rec[6] += pr
                    if pr > rec[7]:
                        rec[7] = pr
                    rec[8] += rrrf
                    if ar < rec[9]:
                        rec[9] = ar
                    rec[10] += ar
                    if rr < rec[11]:
                        rec[11] = rr
                    rec[12] += cc
                    if cc > rec[13]:
                        rec[13] = cc
                    if as_ > rec[14]:
                        rec[14] = as_
                    if ls_ > rec[15]:
                        rec[15] = ls_
                    if es_ > rec[16]:
                        rec[16] = es_
                    if pc_ > rec[17]:
                        rec[17] = pc_

        if not acc:
            if not keep_only_users_with_hit:
                kept_users_l.append(ui)
                user_indptr_l.append(len(u_ids_l))
            continue

        # Select top-M candidates per user by attractiveness rank-weighted aggregation
        top_cands = sorted(acc.items(), key=lambda kv: (-kv[1][1], kv[0]))[:max_m]

        if target_pos_sets is not None:
            tpos = target_pos_sets[ui]
            has_hit = any(ci in tpos for ci, _ in top_cands)
            if keep_only_users_with_hit and not has_hit:
                continue
        else:
            tpos = None

        kept_users_l.append(ui)
        for ci, rec in top_cands:
            u_ids_l.append(ui)
            c_ids_l.append(ci)
            if tpos is not None:
                y_l.append(1 if ci in tpos else 0)
            cnt = rec[0]
            agg_cols[0].append(cnt)
            agg_cols[1].append(cnt / n_anch)
            agg_cols[2].append(rec[1])           # attr_wsum
            agg_cols[3].append(rec[2])           # attr_prob_sum
            agg_cols[4].append(rec[3])           # attr_prob_max
            agg_cols[5].append(rec[2] / cnt)     # attr_prob_mean
            agg_cols[6].append(rec[4])           # attr_raw_max
            agg_cols[7].append(rec[5])           # attr_rrf
            agg_cols[8].append(rec[6])           # rel_sum
            agg_cols[9].append(rec[7])           # rel_max
            agg_cols[10].append(rec[6] / cnt)    # rel_mean
            agg_cols[11].append(rec[8])          # rel_rrf
            agg_cols[12].append(rec[9])          # best_attr_rank
            agg_cols[13].append(rec[10] / cnt)   # mean_attr_rank
            agg_cols[14].append(rec[11])         # best_rel_rank
            agg_cols[15].append(rec[12])         # cooc_cos_sum
            agg_cols[16].append(rec[13])         # cooc_cos_max
            agg_cols[17].append(rec[14])         # als_sim_max
            agg_cols[18].append(rec[15])         # lgcn_sim_max
            agg_cols[19].append(rec[16])         # emb_sim_max
            agg_cols[20].append(rec[17])         # pair_ctr_max
        user_indptr_l.append(len(u_ids_l))

    u_arr = np.asarray(u_ids_l, dtype=np.int32)
    c_arr = np.asarray(c_ids_l, dtype=np.int32)

    # Vectorized direct user-item collaborative & content affinity features (chunked to stay light on RAM)
    def _chunk_dot(mat_u: np.ndarray, mat_i: np.ndarray, chunk: int = 300_000) -> np.ndarray:
        out = np.empty(len(u_arr), dtype=np.float32)
        for s in range(0, len(u_arr), chunk):
            e = min(len(u_arr), s + chunk)
            out[s:e] = np.einsum("ij,ij->i", mat_u[u_arr[s:e]], mat_i[c_arr[s:e]], optimize=True)
        return out

    user_als_dot = _chunk_dot(user_profiles["als_u"], base.als_item_factors)
    user_als_cos = _chunk_dot(user_profiles["als_u_norm"], base.als_item_norm)
    user_lgcn_dot = _chunk_dot(user_profiles["lgcn_u"], base.lgcn_item_emb)
    user_lgcn_cos = _chunk_dot(user_profiles["lgcn_u_norm"], base.lgcn_item_norm)
    user_pos_text_cos = _chunk_dot(user_profiles["u_pos_text"], content.emb_text)
    user_neg_text_cos = _chunk_dot(user_profiles["u_neg_text"], content.emb_text)
    user_neg_als_cos = _chunk_dot(user_profiles["u_neg_als"], base.als_item_norm)

    ih = base.item_hist_stats
    ts = content.item_text_stats

    features_df = pd.DataFrame(
        {
            "n_anchors_hit": np.asarray(agg_cols[0], dtype=np.float32),
            "frac_anchors_hit": np.asarray(agg_cols[1], dtype=np.float32),
            "attr_wsum": np.asarray(agg_cols[2], dtype=np.float32),
            "attr_prob_sum": np.asarray(agg_cols[3], dtype=np.float32),
            "attr_prob_max": np.asarray(agg_cols[4], dtype=np.float32),
            "attr_prob_mean": np.asarray(agg_cols[5], dtype=np.float32),
            "attr_raw_max": np.asarray(agg_cols[6], dtype=np.float32),
            "attr_rrf": np.asarray(agg_cols[7], dtype=np.float32),
            "rel_sum": np.asarray(agg_cols[8], dtype=np.float32),
            "rel_max": np.asarray(agg_cols[9], dtype=np.float32),
            "rel_mean": np.asarray(agg_cols[10], dtype=np.float32),
            "rel_rrf": np.asarray(agg_cols[11], dtype=np.float32),
            "best_attr_rank": np.asarray(agg_cols[12], dtype=np.float32),
            "mean_attr_rank": np.asarray(agg_cols[13], dtype=np.float32),
            "best_rel_rank": np.asarray(agg_cols[14], dtype=np.float32),
            "cooc_cos_sum": np.asarray(agg_cols[15], dtype=np.float32),
            "cooc_cos_max": np.asarray(agg_cols[16], dtype=np.float32),
            "als_sim_max": np.asarray(agg_cols[17], dtype=np.float32),
            "lgcn_sim_max": np.asarray(agg_cols[18], dtype=np.float32),
            "emb_sim_max": np.asarray(agg_cols[19], dtype=np.float32),
            "pair_ctr_max": np.asarray(agg_cols[20], dtype=np.float32),
            # Direct user-item signals from `history`
            "user_als_dot": user_als_dot,
            "user_als_cos": user_als_cos,
            "user_lgcn_dot": user_lgcn_dot,
            "user_lgcn_cos": user_lgcn_cos,
            "user_pos_text_cos": user_pos_text_cos,
            "user_neg_text_cos": user_neg_text_cos,
            "user_text_contrast": (user_pos_text_cos - user_neg_text_cos).astype(np.float32),
            "user_neg_als_cos": user_neg_als_cos,
            "user_als_contrast": (user_als_cos - user_neg_als_cos).astype(np.float32),
            # Candidate & user global history stats
            "cand_hist_pos": ih["hist_log_pos"].values[c_arr],
            "cand_hist_shown": ih["hist_log_shown"].values[c_arr],
            "cand_hist_ctr": ih["hist_ctr"].values[c_arr],
            "cand_hist_wilson": ih["hist_wilson"].values[c_arr],
            "cand_title_len": ts["title_len"].values[c_arr],
            "cand_content_len": np.log1p(ts["content_len"].values[c_arr]).astype(np.float32),
            "cand_has_question": ts["has_question"].values[c_arr],
            "cand_has_exclam": ts["has_exclam"].values[c_arr],
            "cand_has_digits": ts["has_digits"].values[c_arr],
            "user_hist_pos": np.log1p(user_profiles["u_hist_pos"][u_arr]).astype(np.float32),
            "user_hist_shown": np.log1p(user_profiles["u_hist_shown"][u_arr]).astype(np.float32),
            "user_hist_ctr": user_profiles["u_hist_ctr"][u_arr],
        }
    )

    labels = np.asarray(y_l, dtype=np.int8) if target_pos_sets is not None else None
    return UserCandidateDataset(
        user_ids=u_arr,
        cand_ids=c_arr,
        indptr=np.asarray(user_indptr_l, dtype=np.int64),
        users_order=np.asarray(kept_users_l, dtype=np.int32),
        features_df=features_df,
        labels=labels,
    )


def scores_to_topk_recs(
    uc_ds: UserCandidateDataset,
    scores: np.ndarray,
    k: int = 10,
) -> Dict[int, List[int]]:
    """Convert flat candidate scores into top-K personal recommendation lists per user."""
    recs: Dict[int, List[int]] = {}
    indptr = uc_ds.indptr
    cands = uc_ds.cand_ids
    for i, u in enumerate(uc_ds.users_order):
        st, en = indptr[i], indptr[i + 1]
        if st == en:
            recs[int(u)] = []
            continue
        s = scores[st:en]
        c = cands[st:en]
        if len(s) > k:
            part = np.argpartition(-s, k)[:k]
            order = part[np.argsort(-s[part], kind="mergesort")]
        else:
            order = np.argsort(-s, kind="mergesort")
        recs[int(u)] = c[order].tolist()
    return recs


def train_catboost_final_ranker(
    train_uc: UserCandidateDataset,
    val_uc: UserCandidateDataset,
    cfg: ExperimentConfig,
) -> Tuple[CatBoostRanker, pd.DataFrame]:
    """Train final Gradient Boosting ranker (CatBoostRanker YetiRank) on user candidate pools."""
    train_pool = Pool(
        data=train_uc.features_df,
        label=train_uc.labels.astype(np.float32),
        group_id=train_uc.user_ids,
    )
    val_pool = Pool(
        data=val_uc.features_df,
        label=val_uc.labels.astype(np.float32),
        group_id=val_uc.user_ids,
    )
    ranker = CatBoostRanker(
        iterations=600,
        learning_rate=0.07,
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
        early_stopping_rounds=60,
        verbose=False,
    )
    fi = pd.DataFrame(
        {
            "feature": list(train_uc.features_df.columns),
            "importance": ranker.get_feature_importance(data=val_pool, type="PredictionValuesChange"),
        }
    ).sort_values("importance", ascending=False).reset_index(drop=True)
    return ranker, fi


class CrossLayerV2(nn.Module):
    """DCN-v2 Cross Layer: x_{l+1} = x_0 * (W x_l + b) + x_l."""

    def __init__(self, dim: int):
        super().__init__()
        self.linear = nn.Linear(dim, dim)
        nn.init.xavier_uniform_(self.linear.weight, gain=0.1)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x0: torch.Tensor, xl: torch.Tensor) -> torch.Tensor:
        return x0 * self.linear(xl) + xl


class DCNv2Ranker(nn.Module):
    """Parallel Deep & Cross Network v2 (Wang et al., WWW 2021) for candidate ranking."""

    def __init__(
        self,
        in_dim: int,
        n_cross_layers: int = 3,
        deep_dims: Tuple[int, ...] = (128, 64),
        dropout: float = 0.15,
    ):
        super().__init__()
        self.in_norm = nn.LayerNorm(in_dim)
        self.cross_layers = nn.ModuleList([CrossLayerV2(in_dim) for _ in range(n_cross_layers)])
        deep_modules: List[nn.Module] = []
        prev = in_dim
        for h in deep_dims:
            deep_modules.extend([nn.Linear(prev, h), nn.LayerNorm(h), nn.SiLU(), nn.Dropout(dropout)])
            prev = h
        self.deep = nn.Sequential(*deep_modules)
        self.head = nn.Linear(in_dim + prev, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0 = self.in_norm(x)
        xc = x0
        for layer in self.cross_layers:
            xc = layer(x0, xc)
        xd = self.deep(x0)
        out = self.head(torch.cat([xc, xd], dim=-1)).squeeze(-1)
        return out


def _pack_padded_groups(
    X_std: np.ndarray, indptr: np.ndarray, labels: np.ndarray | None, max_m: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Pack ragged user groups into padded (n_groups, max_m, F) tensor for fast listwise MPS training."""
    n_g = len(indptr) - 1
    n_f = X_std.shape[1]
    X_pad = np.zeros((n_g, max_m, n_f), dtype=np.float32)
    mask = np.zeros((n_g, max_m), dtype=np.bool_)
    y_pad = np.zeros((n_g, max_m), dtype=np.float32) if labels is not None else None

    for g in range(n_g):
        st, en = indptr[g], indptr[g + 1]
        L = min(en - st, max_m)
        if L == 0:
            continue
        X_pad[g, :L] = X_std[st : st + L]
        mask[g, :L] = True
        if y_pad is not None and labels is not None:
            y_pad[g, :L] = labels[st : st + L]
    return X_pad, mask, y_pad


def train_dcnv2_final_ranker(
    train_uc: UserCandidateDataset,
    val_uc: UserCandidateDataset,
    cfg: ExperimentConfig,
    epochs: int = 18,
    batch_users: int = 256,
    lr: float = 1.5e-3,
) -> Tuple[DCNv2Ranker, np.ndarray, np.ndarray, List[float]]:
    """Train DCN-v2 ranker on MPS/CUDA/CPU using listwise Softmax Cross-Entropy + BCE loss."""
    device = get_device()
    X_tr_raw = train_uc.features_df.values.astype(np.float32)
    mean = X_tr_raw.mean(axis=0)
    std = np.maximum(X_tr_raw.std(axis=0), 1e-6)

    X_tr = np.clip((X_tr_raw - mean) / std, -8.0, 8.0)
    X_va = np.clip((val_uc.features_df.values.astype(np.float32) - mean) / std, -8.0, 8.0)

    max_m = cfg.user_cand_m
    tr_X_pad, tr_mask, tr_y_pad = _pack_padded_groups(X_tr, train_uc.indptr, train_uc.labels, max_m)
    va_X_pad, va_mask, va_y_pad = _pack_padded_groups(X_va, val_uc.indptr, val_uc.labels, max_m)

    # Keep validation users with >= 1 positive in pool for fast listwise val monitoring
    va_has_pos = va_y_pad.sum(axis=1) > 0
    va_X_eval = va_X_pad[va_has_pos]
    va_mask_eval = va_mask[va_has_pos]
    va_y_eval = va_y_pad[va_has_pos]

    model = DCNv2Ranker(in_dim=X_tr.shape[1], n_cross_layers=3, deep_dims=(128, 64), dropout=0.15).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    rng = np.random.default_rng(cfg.seed)
    n_tr_g = tr_X_pad.shape[0]
    best_val_loss = float("inf")
    best_state = None
    val_losses: List[float] = []

    def _listwise_loss(logits: torch.Tensor, y: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        masked_logits = logits.masked_fill(~m, -1e9)
        log_probs = torch.log_softmax(masked_logits, dim=1)
        y_norm = y / torch.clamp(y.sum(dim=1, keepdim=True), min=1.0)
        list_ce = -(y_norm * log_probs).sum(dim=1).mean()
        # Auxiliary masked BCE stabilizes score calibration
        bce_all = nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="none")
        bce = (bce_all * m.float()).sum() / torch.clamp(m.float().sum(), min=1.0)
        return list_ce + 0.5 * bce

    for _ep in range(epochs):
        model.train()
        perm = rng.permutation(n_tr_g)
        for s in range(0, n_tr_g, batch_users):
            idx = perm[s : s + batch_users]
            bx = torch.from_numpy(tr_X_pad[idx]).to(device)
            bm = torch.from_numpy(tr_mask[idx]).to(device)
            by = torch.from_numpy(tr_y_pad[idx]).to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(bx)
            loss = _listwise_loss(logits, by, bm)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        v_loss_sum = 0.0
        v_cnt = 0
        with torch.inference_mode():
            for s in range(0, len(va_X_eval), batch_users * 2):
                bx = torch.from_numpy(va_X_eval[s : s + batch_users * 2]).to(device)
                bm = torch.from_numpy(va_mask_eval[s : s + batch_users * 2]).to(device)
                by = torch.from_numpy(va_y_eval[s : s + batch_users * 2]).to(device)
                logits = model(bx)
                l_val = float(_listwise_loss(logits, by, bm).item())
                v_loss_sum += l_val * len(bx)
                v_cnt += len(bx)
        v_loss = v_loss_sum / max(1, v_cnt)
        val_losses.append(v_loss)
        if v_loss < best_val_loss:
            best_val_loss = v_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, mean, std, val_losses


def predict_dcnv2(
    model: DCNv2Ranker,
    uc_ds: UserCandidateDataset,
    mean: np.ndarray,
    std: np.ndarray,
    batch_rows: int = 32_768,
) -> np.ndarray:
    """Predict flat candidate scores with trained DCN-v2 model."""
    device = get_device()
    X = np.clip((uc_ds.features_df.values.astype(np.float32) - mean) / std, -8.0, 8.0)
    preds = np.empty(len(X), dtype=np.float32)
    model.eval()
    with torch.inference_mode():
        for s in range(0, len(X), batch_rows):
            e = min(len(X), s + batch_rows)
            bx = torch.from_numpy(X[s:e]).to(device)
            preds[s:e] = model(bx).cpu().numpy().astype(np.float32)
    return preds
