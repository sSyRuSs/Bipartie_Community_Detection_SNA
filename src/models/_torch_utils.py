"""Shared sparse bipartite tensor, KMeans alignment, and evaluation helpers for PyTorch models."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import torch
from scipy import sparse
from sklearn.cluster import KMeans

from src.data import BipartiteGraphData, validate_bipartite_graph
from src.eval.metrics import evaluate_partition
from src.models.classical import align_v_to_u


def resolve_default_k(graph: BipartiteGraphData, k: Optional[int] = None) -> int:
    if k is not None:
        k_int = int(k)
    elif graph.num_classes is not None:
        k_int = int(graph.num_classes)
    else:
        k_int = 16
    if k_int < 2:
        raise ValueError(f"k must be >= 2, got {k_int}")
    return k_int


def build_bipartite_sparse_tensors(
    edge_index_uv: torch.Tensor,
    num_u: int,
    num_v: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Build coalesced sparse A, A_sym, A_row_uv, A_row_vu and raw float32 degree vectors."""
    edges = edge_index_uv.to(device=device, dtype=torch.long)
    u_idx = edges[0]
    v_idx = edges[1]
    m = int(edges.shape[1])
    ones = torch.ones(m, dtype=torch.float32, device=device)

    a_raw = torch.sparse_coo_tensor(edges, ones, size=(num_u, num_v), device=device).coalesce()
    u_c, v_c = a_raw.indices()[0], a_raw.indices()[1]
    # Ensure binary weights (1.0 per unique edge)
    w_bin = torch.ones_like(a_raw.values())
    a_bin = torch.sparse_coo_tensor(a_raw.indices(), w_bin, size=(num_u, num_v), device=device).coalesce()
    a_bin_t = torch.sparse_coo_tensor(
        torch.stack([v_c, u_c], dim=0), w_bin, size=(num_v, num_u), device=device
    ).coalesce()

    d_u = torch.zeros(num_u, dtype=torch.float32, device=device).scatter_add_(0, u_c, w_bin)
    d_v = torch.zeros(num_v, dtype=torch.float32, device=device).scatter_add_(0, v_c, w_bin)

    # Guard zero-degree nodes before negative powers
    d_u_safe = d_u.clamp_min(1.0)
    d_v_safe = d_v.clamp_min(1.0)

    sym_vals = d_u_safe[u_c].pow(-0.5) * d_v_safe[v_c].pow(-0.5)
    a_sym = torch.sparse_coo_tensor(a_raw.indices(), sym_vals, size=(num_u, num_v), device=device).coalesce()
    a_sym_t = torch.sparse_coo_tensor(
        torch.stack([v_c, u_c], dim=0), sym_vals, size=(num_v, num_u), device=device
    ).coalesce()

    row_uv_vals = d_u_safe[u_c].pow(-1.0)
    row_vu_vals = d_v_safe[v_c].pow(-1.0)
    a_row_uv = torch.sparse_coo_tensor(
        a_raw.indices(), row_uv_vals, size=(num_u, num_v), device=device
    ).coalesce()
    a_row_vu = torch.sparse_coo_tensor(
        torch.stack([v_c, u_c], dim=0), row_vu_vals, size=(num_v, num_u), device=device
    ).coalesce()

    return {
        "a_bin": a_bin,
        "a_bin_t": a_bin_t,
        "a_sym": a_sym,
        "a_sym_t": a_sym_t,
        "a_row_uv": a_row_uv,
        "a_row_vu": a_row_vu,
        "d_u": d_u,
        "d_v": d_v,
        "u_idx": u_c,
        "v_idx": v_c,
        "num_edges": torch.tensor(int(a_bin._nnz()), dtype=torch.long, device=device),
    }


def build_scipy_adj(graph: BipartiteGraphData) -> sparse.csr_matrix:
    edges = graph.edge_index_uv.detach().cpu().numpy().astype(np.int64, copy=False)
    adj = sparse.csr_matrix(
        (np.ones(edges.shape[1], dtype=np.float64), (edges[0], edges[1])),
        shape=(int(graph.num_u), int(graph.num_v)),
    )
    adj.sum_duplicates()
    adj.data.fill(1.0)
    return adj


def l2_normalize_np(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, eps)


def kmeans_cluster_and_align(
    z_u: np.ndarray,
    z_v: np.ndarray,
    adj: sparse.csr_matrix,
    k: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, str]:
    """L2-normalize embeddings, cluster U and V via KMeans, and align V IDs to U via Hungarian."""
    zu = l2_normalize_np(z_u)
    zv = l2_normalize_np(z_v)
    ku_eff = min(int(k), len(zu))
    kv_eff = min(int(k), len(zv))
    pred_u = KMeans(n_clusters=ku_eff, n_init=10, random_state=int(seed)).fit_predict(zu)
    pred_v = KMeans(n_clusters=kv_eff, n_init=10, random_state=int(seed)).fit_predict(zv)
    pu_aligned, pv_aligned, _, mode, _, _ = align_v_to_u(adj, pred_u, pred_v)
    return pu_aligned, pv_aligned, mode


def evaluate_graph_partition(
    graph: BipartiteGraphData,
    pred_u: np.ndarray,
    pred_v: np.ndarray,
    eval_cache: dict[str, Any] | None = None,
) -> dict[str, float]:
    validate_bipartite_graph(graph)
    cache = eval_cache or {}
    return evaluate_partition(
        graph.edge_index_uv,
        pred_u,
        pred_v,
        num_u=int(graph.num_u),
        num_v=int(graph.num_v),
        graph=graph,
        repo_texts=cache.get("repo_texts"),
        tfidf_matrix=cache.get("tfidf_matrix"),
        coocc_csr=cache.get("coocc_csr"),
        include_topic_npmi=True,
        include_tfidf=True,
    )
