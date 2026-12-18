from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .config import ExperimentConfig, get_device

_WORD_RE = re.compile(r"[а-яёa-z0-9]{2,}", re.IGNORECASE)


@dataclass
class ContentArtifacts:
    """Content representations and structural metadata for catalog items."""

    emb_text: np.ndarray            # (n_items, D_emb) float32 L2-normalized rubert-tiny2
    tfidf_full: sparse.csr_matrix   # (n_items, V_full) float32 L2-normalized word TF-IDF (teacher)
    tfidf_title: sparse.csr_matrix  # (n_items, V_title) float32 L2-normalized char/word title TF-IDF
    svd_content: np.ndarray         # (n_items, D_svd) float32 L2-normalized compact SVD
    title_tokens: List[frozenset]   # tokenized titles for exact Jaccard / overlap
    item_text_stats: pd.DataFrame   # title_len, content_len, title_words, has_q, has_ex, has_digit


def _clean_snippet(title: str, content: str, max_chars: int = 450) -> str:
    t = title.strip()
    c = " ".join(content[:max_chars].split())
    return f"{t}. {c}" if c else t


def _tokenize(text: str) -> frozenset:
    return frozenset(_WORD_RE.findall(text.lower()))


def compute_content_artifacts(
    meta_df: pd.DataFrame,
    cfg: ExperimentConfig,
    use_cache: bool = True,
) -> ContentArtifacts:
    """Compute Russian neural text embeddings (on MPS/CUDA/CPU) + lexical TF-IDF/SVD features."""
    cache_dir = Path(cfg.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    emb_cache_path = cache_dir / f"emb_{len(meta_df)}_{cfg.seed}.npy"

    titles = meta_df["title"].fillna("").astype(str).tolist()
    contents = meta_df["content"].fillna("").astype(str).tolist()

    # 1. Pretrained Russian text encoder embeddings (accelerated on MPS if available)
    if use_cache and emb_cache_path.exists():
        emb_text = np.load(emb_cache_path).astype(np.float32)
        if emb_text.shape[0] != len(meta_df):
            emb_text = None
    else:
        emb_text = None

    if emb_text is None:
        from sentence_transformers import SentenceTransformer

        device = str(get_device())
        model = SentenceTransformer(cfg.text_encoder_name, device=device)
        model.max_seq_length = cfg.text_max_length
        texts_for_encoder = [_clean_snippet(t, c, max_chars=400) for t, c in zip(titles, contents)]
        with torch.inference_mode():
            emb_text = model.encode(
                texts_for_encoder,
                batch_size=cfg.text_batch_size,
                show_progress_bar=False,
                normalize_embeddings=True,
                convert_to_numpy=True,
            ).astype(np.float32)
        if use_cache:
            np.save(emb_cache_path, emb_text)

    # 2. Full-article lexical TF-IDF (used as teacher signal for automatic relevance labeling)
    full_texts = [_clean_snippet(t, c, max_chars=1200) for t, c in zip(titles, contents)]
    vec_full = TfidfVectorizer(
        max_features=cfg.tfidf_max_features,
        ngram_range=(1, 2),
        min_df=3,
        max_df=0.6,
        sublinear_tf=True,
        dtype=np.float32,
        token_pattern=r"(?u)\b[а-яёa-z0-9]{2,}\b",
    )
    tfidf_full = vec_full.fit_transform(full_texts).tocsr()

    # 3. Title-only character n-gram TF-IDF (student feature capturing Russian morphological overlap)
    vec_title = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        max_features=40_000,
        min_df=3,
        sublinear_tf=True,
        dtype=np.float32,
    )
    tfidf_title = vec_title.fit_transform(titles).tocsr()

    # 4. Compact 32-dim SVD of full TF-IDF (lightweight student semantic feature)
    svd = TruncatedSVD(n_components=cfg.svd_components, random_state=cfg.seed)
    svd_raw = svd.fit_transform(tfidf_full).astype(np.float32)
    svd_content = normalize(svd_raw, norm="l2", axis=1).astype(np.float32)

    # 5. Title tokens and clickbait/structural text features
    title_tokens = [_tokenize(t) for t in titles]
    item_text_stats = pd.DataFrame(
        {
            "title_len": np.asarray([len(t) for t in titles], dtype=np.float32),
            "content_len": np.asarray([len(c) for c in contents], dtype=np.float32),
            "title_words": np.asarray([len(tok) for tok in title_tokens], dtype=np.float32),
            "has_question": np.asarray([1.0 if "?" in t else 0.0 for t in titles], dtype=np.float32),
            "has_exclam": np.asarray([1.0 if "!" in t else 0.0 for t in titles], dtype=np.float32),
            "has_digits": np.asarray(
                [1.0 if any(ch.isdigit() for ch in t) else 0.0 for t in titles], dtype=np.float32
            ),
        }
    )

    return ContentArtifacts(
        emb_text=emb_text,
        tfidf_full=tfidf_full,
        tfidf_title=tfidf_title,
        svd_content=svd_content,
        title_tokens=title_tokens,
        item_text_stats=item_text_stats,
    )


def pair_sparse_cosine(
    mat: sparse.csr_matrix, anchors: np.ndarray, cands: np.ndarray, chunk_size: int = 250_000
) -> np.ndarray:
    """Fast element-wise dot product (cosine for L2-normalized rows) for sparse CSR matrix."""
    n = len(anchors)
    out = np.empty(n, dtype=np.float32)
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        a_slice = mat[anchors[start:end]]
        c_slice = mat[cands[start:end]]
        out[start:end] = np.asarray(a_slice.multiply(c_slice).sum(axis=1)).ravel()
    return out


def pair_dense_dot(
    mat: np.ndarray, anchors: np.ndarray, cands: np.ndarray, chunk_size: int = 300_000
) -> np.ndarray:
    """Fast chunked element-wise dot product for dense embedding matrix."""
    n = len(anchors)
    out = np.empty(n, dtype=np.float32)
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        out[start:end] = np.einsum(
            "ij,ij->i", mat[anchors[start:end]], mat[cands[start:end]], optimize=True
        )
    return out


def pair_title_lexical_features(
    title_tokens: List[frozenset], anchors: np.ndarray, cands: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact title Jaccard and word overlap count for all (anchor, candidate) pairs."""
    n = len(anchors)
    jaccard = np.empty(n, dtype=np.float32)
    overlap = np.empty(n, dtype=np.float32)
    for idx in range(n):
        ta = title_tokens[anchors[idx]]
        tc = title_tokens[cands[idx]]
        if not ta or not tc:
            jaccard[idx] = 0.0
            overlap[idx] = 0.0
        else:
            inter = len(ta & tc)
            overlap[idx] = float(inter)
            jaccard[idx] = inter / float(len(ta) + len(tc) - inter)
    return jaccard, overlap
