from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import implicit
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import sparse

from .config import ExperimentConfig, get_device
from .content import (
    ContentArtifacts,
    pair_dense_dot,
    pair_sparse_cosine,
    pair_title_lexical_features,
)
from .data import ZenDataset


@dataclass
class BaseModelsArtifacts:
    """Trained base models on `history` split for i2i candidate generation and user scoring."""

    als_user_factors: np.ndarray      # (n_users, d) float32
    als_item_factors: np.ndarray      # (n_items, d) float32
    als_item_norm: np.ndarray         # (n_items, d) float32 L2-normalized

    lgcn_user_emb: np.ndarray         # (n_users, d) float32
    lgcn_item_emb: np.ndarray         # (n_items, d) float32
    lgcn_item_norm: np.ndarray        # (n_items, d) float32 L2-normalized
    lgcn_loss_history: List[float]

    item_hist_stats: pd.DataFrame     # per-item history stats (pos, neg, shown, ctr, wilson)
    global_hist_ctr: float


@dataclass
class I2ICandidates:
    """Flat table of (anchor, candidate) pairs with rich features + CSR index offsets per anchor."""

    anchors: np.ndarray               # (N_pairs,) int32, sorted by anchor
    cands: np.ndarray                 # (N_pairs,) int32
    indptr: np.ndarray                # (n_items + 1,) int64, slices [indptr[a]:indptr[a+1]]
    features_df: pd.DataFrame         # (N_pairs, F) float32 pair features
    teacher_emb_sim: np.ndarray       # (N_pairs,) float32 rubert-tiny2 cosine (teacher signal)
    teacher_lex_sim: np.ndarray       # (N_pairs,) float32 full TF-IDF cosine (teacher signal)


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(norms, 1e-8)).astype(np.float32)


def _wilson_lower_bound(pos: np.ndarray, total: np.ndarray, z: float = 1.96) -> np.ndarray:
    n = np.maximum(total, 1.0)
    p = pos / n
    denom = 1.0 + z * z / n
    center = p + z * z / (2.0 * n)
    margin = z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return np.where(total > 0, (center - margin) / denom, 0.0).astype(np.float32)


def compute_item_hist_stats(ds: ZenDataset, prior_weight: float = 20.0) -> Tuple[pd.DataFrame, float]:
    """Compute per-item popularity, CTR, and Wilson lower bound strictly from `history`."""
    pos = np.asarray(ds.hist_pos.sum(axis=0)).ravel().astype(np.float32)
    neg = np.asarray(ds.hist_neg.sum(axis=0)).ravel().astype(np.float32)
    shown = pos + neg
    global_ctr = float(pos.sum() / max(1.0, shown.sum()))
    smoothed_ctr = (pos + prior_weight * global_ctr) / (shown + prior_weight)
    wilson = _wilson_lower_bound(pos, shown)

    df = pd.DataFrame(
        {
            "hist_pos": pos,
            "hist_neg": neg,
            "hist_shown": shown,
            "hist_log_pos": np.log1p(pos).astype(np.float32),
            "hist_log_shown": np.log1p(shown).astype(np.float32),
            "hist_ctr": smoothed_ctr.astype(np.float32),
            "hist_wilson": wilson,
        }
    )
    return df, global_ctr


def train_als(ds: ZenDataset, cfg: ExperimentConfig) -> Tuple[np.ndarray, np.ndarray]:
    """Train implicit ALS on `history` positive interactions."""
    model = implicit.als.AlternatingLeastSquares(
        factors=cfg.als_factors,
        regularization=cfg.als_regularization,
        alpha=cfg.als_alpha,
        iterations=cfg.als_iterations,
        random_state=cfg.seed,
        calculate_training_loss=False,
    )
    model.fit(ds.hist_pos, show_progress=False)
    user_factors = np.asarray(model.user_factors, dtype=np.float32)
    item_factors = np.asarray(model.item_factors, dtype=np.float32)
    return user_factors, item_factors


class LightGCN(nn.Module):
    """LightGCN (He et al., SIGIR 2020) using scatter `index_add_` compatible with MPS/CUDA/CPU."""

    def __init__(self, n_users: int, n_items: int, emb_dim: int, n_layers: int):
        super().__init__()
        self.n_users = n_users
        self.n_items = n_items
        self.n_layers = n_layers
        self.user_emb = nn.Embedding(n_users, emb_dim)
        self.item_emb = nn.Embedding(n_items, emb_dim)
        nn.init.normal_(self.user_emb.weight, std=0.05)
        nn.init.normal_(self.item_emb.weight, std=0.05)

    def propagate(
        self, edge_u: torch.Tensor, edge_i: torch.Tensor, edge_w: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        eu = self.user_emb.weight
        ei = self.item_emb.weight
        u_all = [eu]
        i_all = [ei]
        w = edge_w.unsqueeze(1)
        for _ in range(self.n_layers):
            next_u = torch.zeros_like(eu)
            next_u.index_add_(0, edge_u, ei[edge_i] * w)
            next_i = torch.zeros_like(ei)
            next_i.index_add_(0, edge_i, eu[edge_u] * w)
            eu, ei = next_u, next_i
            u_all.append(eu)
            i_all.append(ei)
        out_u = torch.stack(u_all, dim=0).mean(dim=0)
        out_i = torch.stack(i_all, dim=0).mean(dim=0)
        return out_u, out_i


def train_lightgcn(
    ds: ZenDataset, cfg: ExperimentConfig
) -> Tuple[np.ndarray, np.ndarray, List[float]]:
    """Train LightGCN graph neural network with BPR loss on `history` positive graph."""
    device = get_device()
    coo = ds.hist_pos.tocoo()
    n_users, n_items = ds.hist_pos.shape

    u_np = coo.row.astype(np.int64)
    i_np = coo.col.astype(np.int64)
    deg_u = np.bincount(u_np, minlength=n_users).astype(np.float32)
    deg_i = np.bincount(i_np, minlength=n_items).astype(np.float32)
    w_np = 1.0 / np.sqrt(np.maximum(deg_u[u_np] * deg_i[i_np], 1.0))

    edge_u = torch.from_numpy(u_np).to(device)
    edge_i = torch.from_numpy(i_np).to(device)
    edge_w = torch.from_numpy(w_np).to(device)

    # Also build popularity-smoothed negative sampling distribution for harder negatives
    item_probs = np.power(np.maximum(deg_i, 1.0), 0.75)
    item_probs = item_probs / item_probs.sum()

    model = LightGCN(n_users, n_items, cfg.lgcn_dim, cfg.lgcn_layers).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lgcn_lr)

    rng = np.random.default_rng(cfg.seed)
    n_edges = len(u_np)
    # Use large batch size (32768) so full-graph propagation happens ~22 times/epoch -> very fast on MPS
    batch_size = max(cfg.lgcn_batch_size, 32_768)
    loss_history: List[float] = []

    model.train()
    for _epoch in range(cfg.lgcn_epochs):
        perm = rng.permutation(n_edges)
        neg_items = rng.choice(n_items, size=n_edges, p=item_probs).astype(np.int64)
        epoch_loss = 0.0
        n_batches = 0

        for start in range(0, n_edges, batch_size):
            end = min(n_edges, start + batch_size)
            idx = perm[start:end]
            b_u = torch.from_numpy(u_np[idx]).to(device)
            b_pos = torch.from_numpy(i_np[idx]).to(device)
            b_neg = torch.from_numpy(neg_items[start:end]).to(device)

            optimizer.zero_grad(set_to_none=True)
            all_u, all_i = model.propagate(edge_u, edge_i, edge_w)

            u_vec = all_u[b_u]
            pos_vec = all_i[b_pos]
            neg_vec = all_i[b_neg]

            pos_scores = (u_vec * pos_vec).sum(dim=1)
            neg_scores = (u_vec * neg_vec).sum(dim=1)
            bpr_loss = -torch.nn.functional.logsigmoid(pos_scores - neg_scores).mean()

            reg_loss = (
                model.user_emb.weight[b_u].pow(2).sum(dim=1).mean()
                + model.item_emb.weight[b_pos].pow(2).sum(dim=1).mean()
                + model.item_emb.weight[b_neg].pow(2).sum(dim=1).mean()
            ) * cfg.lgcn_weight_decay

            loss = bpr_loss + reg_loss
            loss.backward()
            optimizer.step()

            epoch_loss += float(loss.item())
            n_batches += 1

        loss_history.append(epoch_loss / max(1, n_batches))

    model.eval()
    with torch.inference_mode():
        final_u, final_i = model.propagate(edge_u, edge_i, edge_w)
        user_emb = final_u.cpu().numpy().astype(np.float32)
        item_emb = final_i.cpu().numpy().astype(np.float32)

    return user_emb, item_emb, loss_history


def train_base_models(ds: ZenDataset, cfg: ExperimentConfig) -> BaseModelsArtifacts:
    """Train iALS + LightGCN (graph model) and compute item history stats on `history`."""
    item_hist_stats, global_ctr = compute_item_hist_stats(ds)
    als_u, als_i = train_als(ds, cfg)
    lgcn_u, lgcn_i, lgcn_losses = train_lightgcn(ds, cfg)

    return BaseModelsArtifacts(
        als_user_factors=als_u,
        als_item_factors=als_i,
        als_item_norm=_l2_normalize(als_i),
        lgcn_user_emb=lgcn_u,
        lgcn_item_emb=lgcn_i,
        lgcn_item_norm=_l2_normalize(lgcn_i),
        lgcn_loss_history=lgcn_losses,
        item_hist_stats=item_hist_stats,
        global_hist_ctr=global_ctr,
    )


def _topk_dense_cosine(
    emb_norm: np.ndarray, top_k: int, batch_size: int = 1024
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact top-K cosine neighbors (excluding self) using accelerated torch matmul on MPS/CPU."""
    device = get_device()
    n_items = emb_norm.shape[0]
    mat = torch.from_numpy(emb_norm).to(device)
    indices = np.empty((n_items, top_k), dtype=np.int32)
    scores = np.empty((n_items, top_k), dtype=np.float32)

    with torch.inference_mode():
        for start in range(0, n_items, batch_size):
            end = min(n_items, start + batch_size)
            sim = mat[start:end] @ mat.T
            # Mask self-similarity
            row_idx = torch.arange(end - start, device=device)
            col_idx = torch.arange(start, end, device=device)
            sim[row_idx, col_idx] = -1e9
            vals, idx = torch.topk(sim, k=top_k, dim=1)
            indices[start:end] = idx.cpu().numpy().astype(np.int32)
            scores[start:end] = vals.cpu().numpy().astype(np.float32)
    return indices, scores


def _topk_itemknn_cosine(
    hist_pos: sparse.csr_matrix, top_k: int
) -> Tuple[np.ndarray, np.ndarray, sparse.csr_matrix]:
    """Compute exact positive co-occurrence matrix and top-K cosine ItemKNN neighbors."""
    pos_counts = np.asarray(hist_pos.sum(axis=0)).ravel().astype(np.float32)
    inv_sqrt = 1.0 / np.sqrt(np.maximum(pos_counts, 1.0))
    # Row-normalized item-user matrix -> item-item cosine similarity
    item_user = hist_pos.T.tocsr()
    cooc = (item_user @ hist_pos).tocsr()
    cooc.setdiag(0.0)
    cooc.eliminate_zeros()

    n_items = hist_pos.shape[1]
    indices = np.full((n_items, top_k), -1, dtype=np.int32)
    scores = np.zeros((n_items, top_k), dtype=np.float32)

    indptr = cooc.indptr
    cols = cooc.indices
    vals = cooc.data

    for i in range(n_items):
        st, en = indptr[i], indptr[i + 1]
        if st == en:
            continue
        c = cols[st:en]
        s = vals[st:en] * inv_sqrt[i] * inv_sqrt[c]
        if len(s) > top_k:
            part = np.argpartition(-s, top_k)[:top_k]
            order = part[np.argsort(-s[part])]
        else:
            order = np.argsort(-s)
        k_eff = len(order)
        indices[i, :k_eff] = c[order]
        scores[i, :k_eff] = s[order]

    return indices, scores, cooc


def _extract_pair_neg_cooc(
    hist_pos: sparse.csr_matrix,
    hist_neg: sparse.csr_matrix,
    indptr: np.ndarray,
    cands: np.ndarray,
    chunk_size: int = 512,
) -> np.ndarray:
    """Compute exact negative co-occurrence #(u liked anchor AND disliked candidate) in `history`."""
    n_items = hist_pos.shape[1]
    item_pos_user = hist_pos.T.tocsr()
    neg_cooc_out = np.zeros(len(cands), dtype=np.float32)

    for start in range(0, n_items, chunk_size):
        end = min(n_items, start + chunk_size)
        block = (item_pos_user[start:end] @ hist_neg).tocsr()
        for local_i, a in enumerate(range(start, end)):
            st, en = indptr[a], indptr[a + 1]
            if st == en:
                continue
            row_st, row_en = block.indptr[local_i], block.indptr[local_i + 1]
            if row_st == row_en:
                continue
            b_cols = block.indices[row_st:row_en]
            b_vals = block.data[row_st:row_en]
            row_cands = cands[st:en]
            # b_cols is sorted in CSR
            pos = np.searchsorted(b_cols, row_cands)
            valid = (pos < len(b_cols)) & (b_cols[np.minimum(pos, len(b_cols) - 1)] == row_cands)
            if np.any(valid):
                neg_cooc_out[st:en][valid] = b_vals[pos[valid]]

    return neg_cooc_out


def _extract_pair_pos_cooc(
    cooc: sparse.csr_matrix, indptr: np.ndarray, cands: np.ndarray
) -> np.ndarray:
    """Lookup exact positive co-occurrence counts from CSR `cooc` for all (anchor, cand) pairs."""
    n_items = cooc.shape[0]
    out = np.zeros(len(cands), dtype=np.float32)
    c_indptr = cooc.indptr
    c_cols = cooc.indices
    c_vals = cooc.data

    for a in range(n_items):
        st, en = indptr[a], indptr[a + 1]
        if st == en:
            continue
        rst, ren = c_indptr[a], c_indptr[a + 1]
        if rst == ren:
            continue
        b_cols = c_cols[rst:ren]
        b_vals = c_vals[rst:ren]
        row_cands = cands[st:en]
        pos = np.searchsorted(b_cols, row_cands)
        valid = (pos < len(b_cols)) & (b_cols[np.minimum(pos, len(b_cols) - 1)] == row_cands)
        if np.any(valid):
            out[st:en][valid] = b_vals[pos[valid]]
    return out


def build_i2i_candidates(
    ds: ZenDataset,
    base: BaseModelsArtifacts,
    content: ContentArtifacts,
    cfg: ExperimentConfig,
) -> I2ICandidates:
    """Build multi-source i2i lists (iALS + LightGCN + ItemKNN + Content) and compute pair features."""
    n_items = len(ds.item_ids)
    n_users = float(len(ds.user_ids))
    k_src = cfg.per_source_k
    k_raw = cfg.raw_i2i_k

    # 1. Retrieve top-K neighbors from each of the 4 diverse base models
    als_idx, _ = _topk_dense_cosine(base.als_item_norm, top_k=k_src)
    lgcn_idx, _ = _topk_dense_cosine(base.lgcn_item_norm, top_k=k_src)
    cooc_idx, _, cooc_mat = _topk_itemknn_cosine(ds.hist_pos, top_k=k_src)
    cont_idx, _ = _topk_dense_cosine(content.emb_text, top_k=k_src)

    # 2. Merge candidates per anchor via Reciprocal Rank Fusion (RRF), keeping top `k_raw`
    rrf_k = 20.0
    anchors_list: List[int] = []
    cands_list: List[int] = []
    in_als_l: List[float] = []
    in_lgcn_l: List[float] = []
    in_cooc_l: List[float] = []
    in_cont_l: List[float] = []
    rrf_l: List[float] = []
    rank_als_l: List[float] = []
    rank_lgcn_l: List[float] = []
    rank_cooc_l: List[float] = []
    rank_cont_l: List[float] = []
    indptr = np.zeros(n_items + 1, dtype=np.int64)

    miss_rank = float(k_src + 10)
    for a in range(n_items):
        pool: Dict[int, List[float]] = {}
        # entry = [rrf, in_als, in_lgcn, in_cooc, in_cont, r_als, r_lgcn, r_cooc, r_cont]
        for s_pos, (src_arr, flag_idx, rank_idx) in enumerate(
            [
                (als_idx[a], 1, 5),
                (lgcn_idx[a], 2, 6),
                (cooc_idx[a], 3, 7),
                (cont_idx[a], 4, 8),
            ]
        ):
            for r, c in enumerate(src_arr):
                ci = int(c)
                if ci < 0 or ci == a:
                    continue
                rec = pool.get(ci)
                if rec is None:
                    rec = [0.0, 0.0, 0.0, 0.0, 0.0, miss_rank, miss_rank, miss_rank, miss_rank]
                    pool[ci] = rec
                rec[0] += 1.0 / (rrf_k + r + 1.0)
                rec[flag_idx] = 1.0
                rec[rank_idx] = float(r + 1)

        items_sorted = sorted(pool.items(), key=lambda kv: (-kv[1][0], kv[0]))[:k_raw]
        indptr[a + 1] = indptr[a] + len(items_sorted)
        for ci, rec in items_sorted:
            anchors_list.append(a)
            cands_list.append(ci)
            rrf_l.append(rec[0])
            in_als_l.append(rec[1])
            in_lgcn_l.append(rec[2])
            in_cooc_l.append(rec[3])
            in_cont_l.append(rec[4])
            rank_als_l.append(rec[5])
            rank_lgcn_l.append(rec[6])
            rank_cooc_l.append(rec[7])
            rank_cont_l.append(rec[8])

    anchors = np.asarray(anchors_list, dtype=np.int32)
    cands = np.asarray(cands_list, dtype=np.int32)

    # 3. Vectorized pair feature computation (strictly from `history` + `item_meta`)
    als_sim = pair_dense_dot(base.als_item_norm, anchors, cands)
    als_dot = pair_dense_dot(base.als_item_factors, anchors, cands)
    lgcn_sim = pair_dense_dot(base.lgcn_item_norm, anchors, cands)
    lgcn_dot = pair_dense_dot(base.lgcn_item_emb, anchors, cands)
    svd_sim = pair_dense_dot(content.svd_content, anchors, cands)

    # Teacher content similarities (used for automatic relevance labeling & final ranking features)
    teacher_emb_sim = pair_dense_dot(content.emb_text, anchors, cands)
    teacher_lex_sim = pair_sparse_cosine(content.tfidf_full, anchors, cands)
    title_tfidf_sim = pair_sparse_cosine(content.tfidf_title, anchors, cands)
    title_jaccard, title_overlap = pair_title_lexical_features(content.title_tokens, anchors, cands)

    # Positive & negative co-occurrence features strictly in `history`
    pos_cooc = _extract_pair_pos_cooc(cooc_mat, indptr, cands)
    neg_cooc = _extract_pair_neg_cooc(ds.hist_pos, ds.hist_neg, indptr, cands)

    ih = base.item_hist_stats
    a_pos = ih["hist_pos"].values[anchors]
    c_pos = ih["hist_pos"].values[cands]
    a_shown = ih["hist_shown"].values[anchors]
    c_shown = ih["hist_shown"].values[cands]
    a_ctr = ih["hist_ctr"].values[anchors]
    c_ctr = ih["hist_ctr"].values[cands]
    c_wilson = ih["hist_wilson"].values[cands]

    cooc_cos = pos_cooc / np.sqrt(np.maximum(a_pos * c_pos, 1.0))
    cooc_jaccard = pos_cooc / np.maximum(a_pos + c_pos - pos_cooc, 1.0)
    cooc_cond = pos_cooc / np.maximum(a_pos, 1.0)
    cooc_pmi = np.log(((pos_cooc + 0.5) * n_users) / ((a_pos + 1.0) * (c_pos + 1.0))).astype(np.float32)

    pair_shown_cooc = pos_cooc + neg_cooc
    pair_ctr_prior = 10.0
    hist_pair_ctr = (pos_cooc + pair_ctr_prior * c_ctr) / (pair_shown_cooc + pair_ctr_prior)
    hist_pair_lift = hist_pair_ctr / np.maximum(c_ctr, 1e-4)

    ts = content.item_text_stats
    a_tlen = ts["title_len"].values[anchors]
    c_tlen = ts["title_len"].values[cands]
    a_clen = ts["content_len"].values[anchors]
    c_clen = ts["content_len"].values[cands]

    in_als = np.asarray(in_als_l, dtype=np.float32)
    in_lgcn = np.asarray(in_lgcn_l, dtype=np.float32)
    in_cooc = np.asarray(in_cooc_l, dtype=np.float32)
    in_cont = np.asarray(in_cont_l, dtype=np.float32)
    n_collab_sources = in_als + in_lgcn + in_cooc
    n_all_sources = n_collab_sources + in_cont
    rank_als_arr = np.asarray(rank_als_l, dtype=np.float32)
    rank_lgcn_arr = np.asarray(rank_lgcn_l, dtype=np.float32)
    rank_cooc_arr = np.asarray(rank_cooc_l, dtype=np.float32)
    rank_cont_arr = np.asarray(rank_cont_l, dtype=np.float32)
    collab_rrf = (
        in_als / (rrf_k + rank_als_arr)
        + in_lgcn / (rrf_k + rank_lgcn_arr)
        + in_cooc / (rrf_k + rank_cooc_arr)
    ).astype(np.float32)

    features_df = pd.DataFrame(
        {
            # Collaborative i2i features (ALS, LightGCN, ItemKNN/co-occurrence)
            "als_sim": als_sim,
            "als_dot": als_dot,
            "lgcn_sim": lgcn_sim,
            "lgcn_dot": lgcn_dot,
            "cooc_count": np.log1p(pos_cooc).astype(np.float32),
            "cooc_cos": cooc_cos.astype(np.float32),
            "cooc_jaccard": cooc_jaccard.astype(np.float32),
            "cooc_cond": cooc_cond.astype(np.float32),
            "cooc_pmi": cooc_pmi,
            "in_als": in_als,
            "in_lgcn": in_lgcn,
            "in_cooc": in_cooc,
            "in_cont": in_cont,
            "n_collab_sources": n_collab_sources,
            "n_all_sources": n_all_sources,
            "rrf_score": np.asarray(rrf_l, dtype=np.float32),
            "collab_rrf_score": collab_rrf,
            "rank_als": rank_als_arr,
            "rank_lgcn": rank_lgcn_arr,
            "rank_cooc": rank_cooc_arr,
            "rank_cont": rank_cont_arr,
            # Compact/student lexical & structural content features
            "svd_sim": svd_sim,
            "title_tfidf_sim": title_tfidf_sim,
            "title_jaccard": title_jaccard,
            "title_overlap": title_overlap,
            "title_len_ratio": (c_tlen / np.maximum(a_tlen, 1.0)).astype(np.float32),
            "content_len_ratio": ((c_clen + 1.0) / (a_clen + 1.0)).astype(np.float32),
            # Conditional pair attractiveness & candidate/anchor history stats
            "pair_shown_log": np.log1p(pair_shown_cooc).astype(np.float32),
            "hist_pair_ctr": hist_pair_ctr.astype(np.float32),
            "hist_pair_lift": hist_pair_lift.astype(np.float32),
            "cand_hist_pos": np.log1p(c_pos).astype(np.float32),
            "cand_hist_shown": np.log1p(c_shown).astype(np.float32),
            "cand_hist_ctr": c_ctr.astype(np.float32),
            "cand_hist_wilson": c_wilson.astype(np.float32),
            "anch_hist_pos": np.log1p(a_pos).astype(np.float32),
            "anch_hist_ctr": a_ctr.astype(np.float32),
            "ctr_ratio": (c_ctr / np.maximum(a_ctr, 1e-4)).astype(np.float32),
            "pop_ratio": ((c_pos + 1.0) / (a_pos + 1.0)).astype(np.float32),
            "cand_title_len": c_tlen,
            "cand_content_len": np.log1p(c_clen).astype(np.float32),
            "cand_has_question": ts["has_question"].values[cands],
            "cand_has_exclam": ts["has_exclam"].values[cands],
            "cand_has_digits": ts["has_digits"].values[cands],
        }
    )

    return I2ICandidates(
        anchors=anchors,
        cands=cands,
        indptr=indptr,
        features_df=features_df,
        teacher_emb_sim=teacher_emb_sim,
        teacher_lex_sim=teacher_lex_sim,
    )
