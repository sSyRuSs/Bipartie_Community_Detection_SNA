"""Unified bipartite community detection evaluation metrics."""

from __future__ import annotations

import itertools
import math
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, f1_score, normalized_mutual_info_score

from src.data.features import format_repo_texts


def _to_numpy_array(arr: Any, dtype: Any | None = None) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        out = arr.detach().cpu().numpy()
    else:
        out = np.asarray(arr)
    if dtype is not None:
        out = out.astype(dtype, copy=False)
    return out


def _validate_partition_inputs(
    edge_index_uv: Any,
    pred_u: Any,
    pred_v: Any,
    num_u: int | None = None,
    num_v: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int, int]:
    """Validate shapes, edge bounds, and remap combined labels to contiguous [0..K-1]."""
    edges = _to_numpy_array(edge_index_uv, dtype=np.int64)
    if edges.ndim != 2 or edges.shape[0] != 2:
        raise ValueError(f"edge_index_uv must have shape (2, M), got {edges.shape}")
    m = int(edges.shape[1])
    if m <= 0:
        raise ValueError("edge_index_uv must be non-empty (M > 0)")

    pu = _to_numpy_array(pred_u, dtype=np.int64)
    pv = _to_numpy_array(pred_v, dtype=np.int64)
    if pu.ndim != 1 or pv.ndim != 1:
        raise ValueError(f"pred_u and pred_v must be 1D, got {pu.shape} and {pv.shape}")

    n_u = int(len(pu)) if num_u is None else int(num_u)
    n_v = int(len(pv)) if num_v is None else int(num_v)
    if n_u <= 0 or n_v <= 0:
        raise ValueError(f"num_u and num_v must be positive, got ({n_u}, {n_v})")
    if len(pu) != n_u or len(pv) != n_v:
        raise ValueError(
            f"Assignment length mismatch: len(pred_u)={len(pu)} vs num_u={n_u}, "
            f"len(pred_v)={len(pv)} vs num_v={n_v}"
        )

    u_idx = edges[0]
    v_idx = edges[1]
    if int(u_idx.min()) < 0 or int(u_idx.max()) >= n_u:
        raise ValueError(
            f"edge_index_uv[0] out of bounds [0, {n_u}): min={int(u_idx.min())}, max={int(u_idx.max())}"
        )
    if int(v_idx.min()) < 0 or int(v_idx.max()) >= n_v:
        raise ValueError(
            f"edge_index_uv[1] out of bounds [0, {n_v}): min={int(v_idx.min())}, max={int(v_idx.max())}"
        )

    unique_labels = np.unique(np.concatenate([pu, pv]))
    pu_mapped = np.searchsorted(unique_labels, pu).astype(np.int64, copy=False)
    pv_mapped = np.searchsorted(unique_labels, pv).astype(np.int64, copy=False)
    k = int(len(unique_labels))
    return u_idx, v_idx, pu_mapped, pv_mapped, n_u, n_v, k


def compute_q_bip(
    edge_index_uv: Any,
    pred_u: Any,
    pred_v: Any,
    num_u: int | None = None,
    num_v: int | None = None,
) -> float:
    """Compute Barber's bipartite modularity Q_bip in O(|E| + n + m + K) float64."""
    u_idx, v_idx, pu_m, pv_m, n_u, n_v, k = _validate_partition_inputs(
        edge_index_uv, pred_u, pred_v, num_u=num_u, num_v=num_v
    )
    m_f = float(len(u_idx))
    intra = float(np.count_nonzero(pu_m[u_idx] == pv_m[v_idx]))
    d_u = np.bincount(u_idx, minlength=n_u).astype(np.float64)
    d_v = np.bincount(v_idx, minlength=n_v).astype(np.float64)
    s_u = np.bincount(pu_m, weights=d_u, minlength=k)
    s_v = np.bincount(pv_m, weights=d_v, minlength=k)
    return float((intra / m_f) - float(np.dot(s_u / m_f, s_v / m_f)))


q_bip = compute_q_bip
bipartite_modularity = compute_q_bip


def compute_q_bip_soft(
    edge_index_uv: Any,
    c_u: Any,
    c_v: Any,
    num_u: int | None = None,
    num_v: int | None = None,
) -> float:
    """Compute soft Barber's Q_bip in O(|E| * K) using float64 without M^2 int32 overflow."""
    edges = _to_numpy_array(edge_index_uv, dtype=np.int64)
    if edges.ndim != 2 or edges.shape[0] != 2 or edges.shape[1] <= 0:
        raise ValueError("edge_index_uv must have shape (2, M) with M > 0")
    cu = _to_numpy_array(c_u, dtype=np.float64)
    cv = _to_numpy_array(c_v, dtype=np.float64)
    if cu.ndim != 2 or cv.ndim != 2 or cu.shape[1] != cv.shape[1] or cu.shape[1] <= 0:
        raise ValueError(f"c_u and c_v must be 2D with equal K > 0, got {cu.shape} and {cv.shape}")
    if not (np.all(np.isfinite(cu)) and np.all(np.isfinite(cv))):
        raise ValueError("c_u and c_v must be finite")

    n_u = int(cu.shape[0]) if num_u is None else int(num_u)
    n_v = int(cv.shape[0]) if num_v is None else int(num_v)
    if cu.shape[0] != n_u or cv.shape[0] != n_v:
        raise ValueError("c_u / c_v row count mismatch with num_u / num_v")

    u_idx = edges[0]
    v_idx = edges[1]
    if int(u_idx.min()) < 0 or int(u_idx.max()) >= n_u or int(v_idx.min()) < 0 or int(v_idx.max()) >= n_v:
        raise ValueError("edge_index_uv out of bounds")

    m_f = float(edges.shape[1])
    a_csr = sparse.csr_matrix(
        (np.ones(edges.shape[1], dtype=np.float64), (u_idx, v_idx)),
        shape=(n_u, n_v),
    )
    a_cv = a_csr @ cv
    intra = float(np.sum(cu * a_cv))
    d_u = np.bincount(u_idx, minlength=n_u).astype(np.float64)
    d_v = np.bincount(v_idx, minlength=n_v).astype(np.float64)
    s_u = cu.T @ d_u
    s_v = cv.T @ d_v
    return float((intra / m_f) - float(np.dot(s_u / m_f, s_v / m_f)))


def compute_intra_edge_ratio(
    edge_index_uv: Any,
    pred_u: Any,
    pred_v: Any,
    num_u: int | None = None,
    num_v: int | None = None,
) -> float:
    """Compute fraction of bipartite edges whose endpoints share the same cluster ID."""
    u_idx, v_idx, pu_m, pv_m, _, _, _ = _validate_partition_inputs(
        edge_index_uv, pred_u, pred_v, num_u=num_u, num_v=num_v
    )
    return float(np.count_nonzero(pu_m[u_idx] == pv_m[v_idx])) / float(len(u_idx))


def compute_bipartite_conductance(
    edge_index_uv: Any,
    pred_u: Any,
    pred_v: Any,
    num_u: int | None = None,
    num_v: int | None = None,
) -> float:
    """Compute average bipartite conductance across active clusters."""
    u_idx, v_idx, pu_m, pv_m, n_u, n_v, k = _validate_partition_inputs(
        edge_index_uv, pred_u, pred_v, num_u=num_u, num_v=num_v
    )
    if k <= 1:
        return 0.0
    m_f = float(len(u_idx))
    d_u = np.bincount(u_idx, minlength=n_u).astype(np.float64)
    d_v = np.bincount(v_idx, minlength=n_v).astype(np.float64)
    vol_c = np.bincount(pu_m, weights=d_u, minlength=k) + np.bincount(pv_m, weights=d_v, minlength=k)
    same = pu_m[u_idx] == pv_m[v_idx]
    intra_c = np.bincount(pu_m[u_idx[same]], minlength=k).astype(np.float64)
    cut_c = vol_c - 2.0 * intra_c
    denom = np.minimum(vol_c, 2.0 * m_f - vol_c)
    valid = denom > 0.0
    if not np.any(valid):
        return 0.0
    return float(np.mean(cut_c[valid] / denom[valid]))


def compute_intra_edge_and_conductance(
    edge_index_uv: Any,
    pred_u: Any,
    pred_v: Any,
    num_u: int | None = None,
    num_v: int | None = None,
) -> tuple[float, float]:
    """Compute (intra_edge_ratio, conductance) in one pass."""
    struct = compute_structural_metrics(edge_index_uv, pred_u, pred_v, num_u=num_u, num_v=num_v)
    return struct["intra_edge_ratio"], struct["conductance"]


def compute_structural_metrics(
    edge_index_uv: Any,
    pred_u: Any,
    pred_v: Any,
    num_u: int | None = None,
    num_v: int | None = None,
) -> dict[str, float]:
    """Compute Q_bip, intra_edge_ratio, and average bipartite conductance in O(|E| + n + m + K)."""
    u_idx, v_idx, pu_m, pv_m, n_u, n_v, k = _validate_partition_inputs(
        edge_index_uv, pred_u, pred_v, num_u=num_u, num_v=num_v
    )
    m_f = float(len(u_idx))
    same = pu_m[u_idx] == pv_m[v_idx]
    intra = float(np.count_nonzero(same))
    intra_ratio = intra / m_f

    d_u = np.bincount(u_idx, minlength=n_u).astype(np.float64)
    d_v = np.bincount(v_idx, minlength=n_v).astype(np.float64)
    s_u = np.bincount(pu_m, weights=d_u, minlength=k)
    s_v = np.bincount(pv_m, weights=d_v, minlength=k)
    qb = float(intra_ratio - float(np.dot(s_u / m_f, s_v / m_f)))

    if k <= 1:
        cond = 0.0
    else:
        vol_c = s_u + s_v
        intra_c = np.bincount(pu_m[u_idx[same]], minlength=k).astype(np.float64)
        cut_c = vol_c - 2.0 * intra_c
        denom = np.minimum(vol_c, 2.0 * m_f - vol_c)
        valid = denom > 0.0
        cond = float(np.mean(cut_c[valid] / denom[valid])) if np.any(valid) else 0.0

    return {
        "q_bip": qb,
        "intra_edge_ratio": float(intra_ratio),
        "conductance": float(cond),
    }


def _row_normalize_float64(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    return np.where(norms > 1e-12, x / safe_norms, 0.0)


def compute_semantic_coherence(
    coherence_u: Any,
    coherence_v: Any,
    pred_u: Any,
    pred_v: Any,
    *,
    coherence_encoder: str | None = None,
) -> dict[str, float]:
    """Compute size-weighted independent semantic coherence in O((n + m) * d)."""
    if coherence_encoder is not None and "all-minilm-l6-v2" in str(coherence_encoder).lower():
        raise ValueError(
            f"Circular coherence encoder {coherence_encoder!r} is forbidden; use an independent encoder."
        )

    cu = _to_numpy_array(coherence_u, dtype=np.float64)
    cv = _to_numpy_array(coherence_v, dtype=np.float64)
    if cu.ndim != 2 or cv.ndim != 2 or cu.shape[1] <= 0 or cu.shape[1] != cv.shape[1]:
        raise ValueError(
            f"coherence_u and coherence_v must be 2D with matching feature dim > 0, got {cu.shape} and {cv.shape}"
        )
    if not (np.all(np.isfinite(cu)) and np.all(np.isfinite(cv))):
        raise ValueError("coherence_u and coherence_v must contain only finite values")

    pu = _to_numpy_array(pred_u, dtype=np.int64)
    pv = _to_numpy_array(pred_v, dtype=np.int64)
    if pu.ndim != 1 or pv.ndim != 1 or len(pu) != cu.shape[0] or len(pv) != cv.shape[0]:
        raise ValueError(
            f"Assignment length mismatch in compute_semantic_coherence: "
            f"len(pred_u)={len(pu)} vs {cu.shape[0]}, len(pred_v)={len(pv)} vs {cv.shape[0]}"
        )

    unique_labels = np.unique(np.concatenate([pu, pv]))
    pu_m = np.searchsorted(unique_labels, pu).astype(np.int64, copy=False)
    pv_m = np.searchsorted(unique_labels, pv).astype(np.int64, copy=False)
    k = int(len(unique_labels))
    dim = int(cu.shape[1])

    cu_n = _row_normalize_float64(cu)
    cv_n = _row_normalize_float64(cv)

    cnt_u = np.bincount(pu_m, minlength=k).astype(np.int64)
    cnt_v = np.bincount(pv_m, minlength=k).astype(np.int64)

    sum_u = np.zeros((k, dim), dtype=np.float64)
    np.add.at(sum_u, pu_m, cu_n)
    sum_v = np.zeros((k, dim), dtype=np.float64)
    np.add.at(sum_v, pv_m, cv_n)

    sq_u = np.bincount(pu_m, weights=np.sum(cu_n * cu_n, axis=1), minlength=k)
    sq_v = np.bincount(pv_m, weights=np.sum(cv_n * cv_n, axis=1), minlength=k)

    valid_u = cnt_u >= 2
    if np.any(valid_u):
        s_u_sq = np.sum(sum_u[valid_u] ** 2, axis=1)
        nu = cnt_u[valid_u].astype(np.float64)
        uu_cos = (s_u_sq - sq_u[valid_u]) / (nu * (nu - 1.0))
        coh_u = float(np.sum(nu * uu_cos) / np.sum(nu))
    else:
        coh_u = 0.0

    valid_v = cnt_v >= 2
    if np.any(valid_v):
        s_v_sq = np.sum(sum_v[valid_v] ** 2, axis=1)
        nv = cnt_v[valid_v].astype(np.float64)
        vv_cos = (s_v_sq - sq_v[valid_v]) / (nv * (nv - 1.0))
        coh_v = float(np.sum(nv * vv_cos) / np.sum(nv))
    else:
        coh_v = 0.0

    valid_uv = (cnt_u >= 1) & (cnt_v >= 1)
    if np.any(valid_uv):
        mean_u = sum_u[valid_uv] / cnt_u[valid_uv, None].astype(np.float64)
        mean_v = sum_v[valid_uv] / cnt_v[valid_uv, None].astype(np.float64)
        uv_cos = np.sum(mean_u * mean_v, axis=1)
        weights_uv = (cnt_u[valid_uv] + cnt_v[valid_uv]).astype(np.float64)
        coh_uv = float(np.sum(weights_uv * uv_cos) / np.sum(weights_uv))
    else:
        coh_uv = 0.0

    sem = float(0.5 * (coh_u + coh_uv))
    return {
        "semantic_coherence": sem,
        "coh_u": float(coh_u),
        "coh_v": float(coh_v),
        "coh_uv": float(coh_uv),
    }


semantic_coherence = compute_semantic_coherence
evaluate_semantic_coherence = compute_semantic_coherence


def build_tfidf_matrix(texts: Sequence[str], max_features: int = 20000) -> sparse.csr_matrix:
    """Build L2-normalized sparse TF-IDF CSR matrix for fast multi-seed coherence evaluation."""
    clean_texts = [str(t) if t is not None else "" for t in texts]
    min_df = 2 if len(clean_texts) >= 20 else 1
    try:
        vec = TfidfVectorizer(
            max_features=max_features,
            stop_words="english",
            norm="l2",
            min_df=min_df,
        )
        return vec.fit_transform(clean_texts).tocsr()
    except ValueError:
        vec = TfidfVectorizer(max_features=max_features, norm="l2", min_df=1)
        return vec.fit_transform(clean_texts).tocsr()


def resolve_repo_texts_from_graph(graph: Any) -> Optional[list[str]]:
    """Lazily load read-only repository texts aligned to graph.metadata['repo_ids']."""
    if graph is None:
        return None
    meta = graph.get("metadata") if isinstance(graph, dict) else getattr(graph, "metadata", None)
    if not isinstance(meta, dict):
        return None
    if meta.get("u_texts") is not None:
        return [str(t) for t in meta["u_texts"]]

    source_dir = meta.get("source_dir")
    repo_ids = meta.get("repo_ids")
    if source_dir and repo_ids is not None:
        csv_path = Path(str(source_dir)) / "repositories.csv"
        if csv_path.exists():
            repos_df = pd.read_csv(csv_path, keep_default_na=False)
            repos_df = repos_df.set_index("repo_id").loc[list(repo_ids)].reset_index()
            return format_repo_texts(repos_df)

    name = graph.get("name") if isinstance(graph, dict) else getattr(graph, "name", "")
    if str(name).startswith("github_") and meta.get("u_names") is not None:
        return [str(t) for t in meta["u_names"]]
    return None


def compute_tfidf_coherence(
    pred_u: Any,
    repo_texts: Sequence[str] | None = None,
    graph: Any = None,
    tfidf_matrix: sparse.spmatrix | None = None,
) -> Optional[float]:
    """Compute size-weighted intra-cluster TF-IDF cosine coherence, or None if no texts."""
    pu = _to_numpy_array(pred_u, dtype=np.int64)
    if pu.ndim != 1 or len(pu) == 0:
        raise ValueError(f"pred_u must be non-empty 1D array, got {pu.shape}")

    t_mat = tfidf_matrix
    if t_mat is None:
        texts = list(repo_texts) if repo_texts is not None else resolve_repo_texts_from_graph(graph)
        if texts is None:
            return None
        if len(texts) != len(pu):
            raise ValueError(f"repo_texts length {len(texts)} != len(pred_u) {len(pu)}")
        t_mat = build_tfidf_matrix(texts)
    else:
        if t_mat.shape[0] != len(pu):
            raise ValueError(f"tfidf_matrix rows {t_mat.shape[0]} != len(pred_u) {len(pu)}")
        t_mat = t_mat.tocsr()

    unique_labels = np.unique(pu)
    pu_m = np.searchsorted(unique_labels, pu).astype(np.int64, copy=False)
    k = int(len(unique_labels))
    n_u = len(pu_m)
    cnt_u = np.bincount(pu_m, minlength=k).astype(np.int64)
    valid = cnt_u >= 2
    if not np.any(valid):
        return 0.0

    p_mat = sparse.csr_matrix(
        (np.ones(n_u, dtype=np.float64), (np.arange(n_u, dtype=np.int64), pu_m)),
        shape=(n_u, k),
    )
    sum_mat = p_mat.T @ t_mat.astype(np.float64, copy=False)
    s_norm_sq = np.asarray(sum_mat.power(2).sum(axis=1)).ravel()
    row_sq = np.asarray(t_mat.power(2).sum(axis=1)).ravel().astype(np.float64)
    sq_k = np.bincount(pu_m, weights=row_sq, minlength=k)

    nu = cnt_u[valid].astype(np.float64)
    coh_k = (s_norm_sq[valid] - sq_k[valid]) / (nu * (nu - 1.0))
    return float(np.sum(nu * coh_k) / np.sum(nu))


def compute_topic_npmi(
    edge_index_uv: Any,
    pred_v: Any,
    num_u: int | None = None,
    num_v: int | None = None,
    top_m: int | None = 20,
    eps: float = 1e-12,
    coocc_csr: sparse.csr_matrix | None = None,
) -> float:
    """Compute size-weighted intra-cluster topic NPMI using top-M highest-degree topics per cluster."""
    edges = _to_numpy_array(edge_index_uv, dtype=np.int64)
    if edges.ndim != 2 or edges.shape[0] != 2 or edges.shape[1] <= 0:
        raise ValueError("edge_index_uv must have shape (2, M) with M > 0")
    pv = _to_numpy_array(pred_v, dtype=np.int64)
    if pv.ndim != 1:
        raise ValueError(f"pred_v must be 1D, got {pv.shape}")

    n_v = len(pv) if num_v is None else int(num_v)
    if len(pv) != n_v or n_v <= 0:
        raise ValueError(f"pred_v length {len(pv)} mismatch with num_v={n_v}")
    n_u = int(edges[0].max()) + 1 if num_u is None else int(num_u)
    if n_u <= 0:
        raise ValueError("num_u must be positive")

    u_idx = edges[0]
    v_idx = edges[1]
    d_v = np.bincount(v_idx, minlength=n_v).astype(np.float64)
    p_v = d_v / float(n_u)

    if coocc_csr is None:
        a_csr = sparse.csr_matrix(
            (np.ones(len(u_idx), dtype=np.float64), (u_idx, v_idx)),
            shape=(n_u, n_v),
        )
        coocc_csr = (a_csr.T @ a_csr).tocsr()

    unique_v = np.unique(pv)
    pv_m = np.searchsorted(unique_v, pv).astype(np.int64, copy=False)
    k = int(len(unique_v))

    # Group node indices by cluster in O(n_v log n_v)
    order = np.argsort(pv_m, kind="mergesort")
    sorted_labels = pv_m[order]
    split_idx = np.flatnonzero(np.diff(sorted_labels)) + 1
    groups = np.split(order, split_idx) if len(order) > 0 else []

    npmi_num = 0.0
    npmi_den = 0.0
    inv_nu = 1.0 / float(n_u)

    for grp in groups:
        m_k = len(grp)
        if m_k < 2:
            continue
        if top_m is not None and m_k > int(top_m):
            # Deterministic top-M by highest degree (tie-break by lowest index)
            sub_order = np.argsort(-d_v[grp], kind="mergesort")[: int(top_m)]
            nodes = np.sort(grp[sub_order])
        else:
            nodes = grp

        sub = coocc_csr[nodes][:, nodes].toarray()
        r_idx, c_idx = np.triu_indices(len(nodes), k=1)
        if len(r_idx) == 0:
            continue
        p_ij = sub[r_idx, c_idx] * inv_nu
        p_i = p_v[nodes[r_idx]]
        p_j = p_v[nodes[c_idx]]

        pmi = np.log((p_ij + eps) / (p_i * p_j + eps))
        denom = -np.log(np.clip(p_ij + eps, eps, 1.0 - 1e-12))
        pair_npmi = np.where(p_ij >= 1.0 - 1e-12, 0.0, pmi / denom)
        pair_npmi = np.clip(pair_npmi, -1.0, 1.0)

        npmi_num += float(m_k) * float(np.mean(pair_npmi))
        npmi_den += float(m_k)

    return float(npmi_num / npmi_den) if npmi_den > 0.0 else 0.0


def compute_labeled_metrics(
    y_true: Any,
    pred_u: Any = None,
    *,
    y_pred: Any = None,
) -> dict[str, float]:
    """Compute NMI (arithmetic), ARI, and rectangular Hungarian Macro-F1."""
    pred_raw = pred_u if pred_u is not None else y_pred
    if pred_raw is None:
        raise ValueError("Either pred_u or y_pred must be provided")

    yt = _to_numpy_array(y_true, dtype=np.int64)
    yp = _to_numpy_array(pred_raw, dtype=np.int64)
    if yt.ndim != 1 or yp.ndim != 1 or yt.shape != yp.shape or len(yt) == 0:
        raise ValueError(f"y_true and pred_u must be non-empty 1D arrays of equal length, got {yt.shape} vs {yp.shape}")

    nmi = float(normalized_mutual_info_score(yt, yp, average_method="arithmetic"))
    ari = float(adjusted_rand_score(yt, yp))

    true_labels, t_idx = np.unique(yt, return_inverse=True)
    pred_labels, p_idx = np.unique(yp, return_inverse=True)
    n_true = len(true_labels)
    n_pred = len(pred_labels)

    cm = np.bincount(t_idx * n_pred + p_idx, minlength=n_true * n_pred).reshape(n_true, n_pred)
    row_ind, col_ind = linear_sum_assignment(-cm)

    next_sentinel = int(true_labels.max()) + 1
    pred_to_mapped = np.empty(n_pred, dtype=np.int64)
    matched_cols = set(col_ind.tolist())
    for r, c in zip(row_ind, col_ind):
        pred_to_mapped[c] = int(true_labels[r])
    for c in range(n_pred):
        if c not in matched_cols:
            pred_to_mapped[c] = next_sentinel
            next_sentinel += 1

    mapped_pred = pred_to_mapped[p_idx]
    macro_f1 = float(f1_score(yt, mapped_pred, labels=true_labels, average="macro", zero_division=0))
    return {"nmi": nmi, "ari": ari, "macro_f1": macro_f1}


evaluate_labeled_metrics = compute_labeled_metrics
labeled_clustering_metrics = compute_labeled_metrics


def compute_stability(
    preds: Sequence[Any] | None = None,
    *,
    partitions: Sequence[Any] | None = None,
) -> dict[str, float]:
    """Compute mean pairwise ARI and NMI across all (N choose 2) seed partitions."""
    seq = preds if preds is not None else partitions
    if seq is None:
        raise ValueError("Either preds or partitions must be provided")
    arrs = [_to_numpy_array(p, dtype=np.int64) for p in seq]
    if len(arrs) < 2:
        raise ValueError(f"At least 2 partitions required for stability, got {len(arrs)}")
    first_shape = arrs[0].shape
    if arrs[0].ndim != 1 or first_shape[0] == 0:
        raise ValueError(f"Partitions must be non-empty 1D arrays, got {first_shape}")
    for idx, arr in enumerate(arrs[1:], start=1):
        if arr.shape != first_shape:
            raise ValueError(f"Partition {idx} shape {arr.shape} != expected {first_shape}")

    aris: list[float] = []
    nmis: list[float] = []
    for a, b in itertools.combinations(arrs, 2):
        aris.append(float(adjusted_rand_score(a, b)))
        nmis.append(float(normalized_mutual_info_score(a, b, average_method="arithmetic")))
    return {
        "stability_ari": float(np.mean(aris)),
        "stability_nmi": float(np.mean(nmis)),
    }


compute_pairwise_stability = compute_stability
pairwise_stability = compute_stability


def evaluate_partition(
    edge_index_uv: Any,
    pred_u: Any,
    pred_v: Any,
    num_u: int | None = None,
    num_v: int | None = None,
    *,
    coherence_u: Any = None,
    coherence_v: Any = None,
    y_true: Any = None,
    coherence_encoder: str | None = None,
    repo_texts: Sequence[str] | None = None,
    graph: Any = None,
    tfidf_matrix: sparse.spmatrix | None = None,
    coocc_csr: sparse.csr_matrix | None = None,
    include_topic_npmi: bool = True,
    include_tfidf: bool = True,
) -> dict[str, float]:
    """Unified evaluation wrapper combining structural, coherence, NPMI, and labeled metrics."""
    if graph is not None:
        if coherence_u is None:
            coherence_u = graph.get("coherence_u") if isinstance(graph, dict) else getattr(graph, "coherence_u", None)
        if coherence_v is None:
            coherence_v = graph.get("coherence_v") if isinstance(graph, dict) else getattr(graph, "coherence_v", None)
        if y_true is None:
            y_true = graph.get("y_u") if isinstance(graph, dict) else getattr(graph, "y_u", None)
        if coherence_encoder is None:
            meta = graph.get("metadata") if isinstance(graph, dict) else getattr(graph, "metadata", None)
            if isinstance(meta, dict):
                coherence_encoder = meta.get("coherence_encoder")

    metrics: dict[str, float] = compute_structural_metrics(
        edge_index_uv, pred_u, pred_v, num_u=num_u, num_v=num_v
    )

    if coherence_u is not None and coherence_v is not None:
        coh = compute_semantic_coherence(
            coherence_u,
            coherence_v,
            pred_u,
            pred_v,
            coherence_encoder=coherence_encoder,
        )
        metrics.update(coh)

    if include_tfidf:
        tfidf_val = compute_tfidf_coherence(
            pred_u,
            repo_texts=repo_texts,
            graph=graph,
            tfidf_matrix=tfidf_matrix,
        )
        if tfidf_val is not None:
            metrics["tfidf_coh_u"] = float(tfidf_val)

    if include_topic_npmi:
        n_u = len(pred_u) if num_u is None else int(num_u)
        n_v = len(pred_v) if num_v is None else int(num_v)
        metrics["topic_npmi"] = compute_topic_npmi(
            edge_index_uv,
            pred_v,
            num_u=n_u,
            num_v=n_v,
            coocc_csr=coocc_csr,
        )

    if y_true is not None:
        metrics.update(compute_labeled_metrics(y_true, pred_u=pred_u))

    for key, val in metrics.items():
        if val is None or not math.isfinite(float(val)):
            raise ValueError(f"Non-finite or None metric {key}={val!r}")
        metrics[key] = float(val)
    return metrics


evaluate_bipartite_metrics = evaluate_partition
compute_all_metrics = evaluate_partition


__all__ = [
    "bipartite_modularity",
    "build_tfidf_matrix",
    "compute_all_metrics",
    "compute_bipartite_conductance",
    "compute_intra_edge_and_conductance",
    "compute_intra_edge_ratio",
    "compute_labeled_metrics",
    "compute_pairwise_stability",
    "compute_q_bip",
    "compute_q_bip_soft",
    "compute_semantic_coherence",
    "compute_stability",
    "compute_structural_metrics",
    "compute_tfidf_coherence",
    "compute_topic_npmi",
    "evaluate_bipartite_metrics",
    "evaluate_labeled_metrics",
    "evaluate_partition",
    "evaluate_semantic_coherence",
    "labeled_clustering_metrics",
    "pairwise_stability",
    "q_bip",
    "resolve_repo_texts_from_graph",
    "semantic_coherence",
]
