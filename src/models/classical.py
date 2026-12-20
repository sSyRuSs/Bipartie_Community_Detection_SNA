"""Classical bipartite and projection-based community detection baselines."""

from __future__ import annotations

import random
from typing import Any, Optional

import igraph as ig
import leidenalg as la
import numpy as np
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import SpectralCoclustering

from src.data import BipartiteGraphData, validate_bipartite_graph
from src.eval.metrics import evaluate_partition
from src.models.base import RunResult, compute_cluster_diagnostics
from src.utils.env import Timer, set_seed


def _build_binary_adj(graph: BipartiteGraphData) -> tuple[sparse.csr_matrix, np.ndarray, np.ndarray]:
    edges = graph.edge_index_uv.detach().cpu().numpy().astype(np.int64, copy=False)
    u_idx = edges[0]
    v_idx = edges[1]
    data = np.ones(len(u_idx), dtype=np.float64)
    adj = sparse.csr_matrix((data, (u_idx, v_idx)), shape=(int(graph.num_u), int(graph.num_v)))
    adj.sum_duplicates()
    adj.data.fill(1.0)
    return adj, u_idx, v_idx


def build_projection_igraphs(graph: BipartiteGraphData) -> tuple[ig.Graph, ig.Graph]:
    """Build deterministic weighted co-occurrence U-U and V-V igraph projections."""
    validate_bipartite_graph(graph)
    adj, _, _ = _build_binary_adj(graph)

    uu = sparse.triu(adj @ adj.T, k=1, format="coo")
    uu.eliminate_zeros()
    g_u = ig.Graph(
        n=int(graph.num_u),
        edges=np.column_stack([uu.row, uu.col]) if uu.nnz > 0 else [],
        directed=False,
    )
    if uu.nnz > 0:
        g_u.es["weight"] = uu.data.astype(np.float64, copy=False)
    else:
        g_u.es["weight"] = []

    vv = sparse.triu(adj.T @ adj, k=1, format="coo")
    vv.eliminate_zeros()
    g_v = ig.Graph(
        n=int(graph.num_v),
        edges=np.column_stack([vv.row, vv.col]) if vv.nnz > 0 else [],
        directed=False,
    )
    if vv.nnz > 0:
        g_v.es["weight"] = vv.data.astype(np.float64, copy=False)
    else:
        g_v.es["weight"] = []

    return g_u, g_v


def align_v_to_u(
    adj: sparse.csr_matrix,
    pred_u: np.ndarray,
    pred_v: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, int, int]:
    """Align V-cluster IDs to U-cluster IDs via Hungarian matching or argmax merge."""
    u_labels, pu_m = np.unique(np.asarray(pred_u, dtype=np.int64), return_inverse=True)
    v_labels, pv_m = np.unique(np.asarray(pred_v, dtype=np.int64), return_inverse=True)
    raw_k_u = int(len(u_labels))
    raw_k_v = int(len(v_labels))
    n_u = len(pu_m)
    n_v = len(pv_m)

    p_u = sparse.csr_matrix(
        (np.ones(n_u, dtype=np.float64), (np.arange(n_u, dtype=np.int64), pu_m)),
        shape=(n_u, raw_k_u),
    )
    p_v = sparse.csr_matrix(
        (np.ones(n_v, dtype=np.float64), (np.arange(n_v, dtype=np.int64), pv_m)),
        shape=(n_v, raw_k_v),
    )
    cross = (p_u.T @ adj @ p_v).toarray()

    v_to_u = np.empty(raw_k_v, dtype=np.int64)
    if raw_k_u == raw_k_v:
        row_ind, col_ind = linear_sum_assignment(-cross)
        for r, c in zip(row_ind, col_ind):
            v_to_u[c] = int(r)
        mode = "hungarian"
    else:
        row_ind, col_ind = linear_sum_assignment(-cross)
        matched_v = set()
        for r, c in zip(row_ind, col_ind):
            v_to_u[c] = int(r)
            matched_v.add(int(c))
        for c in range(raw_k_v):
            if c not in matched_v:
                v_to_u[c] = int(np.argmax(cross[:, c]))
        mode = "argmax_merge"

    aligned_pv = v_to_u[pv_m]
    return pu_m.astype(np.int64), aligned_pv.astype(np.int64), cross, mode, raw_k_u, raw_k_v


def _evaluate_classical_result(
    graph: BipartiteGraphData,
    pred_u: np.ndarray,
    pred_v: np.ndarray,
    eval_cache: dict[str, Any] | None = None,
) -> dict[str, float]:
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


def run_proj_louvain(
    graph: BipartiteGraphData,
    k: int | None = None,
    seed: int = 42,
    resolution: float = 1.0,
    precomputed_proj: tuple[ig.Graph, ig.Graph] | None = None,
    precomputed_projections: tuple[ig.Graph, ig.Graph] | None = None,
    eval_cache: dict[str, Any] | None = None,
) -> RunResult:
    """Run Louvain on weighted co-occurrence U-U and V-V projections and align V->U."""
    validate_bipartite_graph(graph)
    if k is not None and int(k) < 2:
        raise ValueError(f"k must be >= 2 when specified, got {k}")

    set_seed(seed)
    proj = precomputed_proj if precomputed_proj is not None else precomputed_projections
    adj, _, _ = _build_binary_adj(graph)

    with Timer("cpu") as timer:
        g_u, g_v = proj if proj is not None else build_projection_igraphs(graph)
        ig.set_random_number_generator(random.Random(int(seed)))
        part_u = g_u.community_multilevel(weights="weight" if g_u.ecount() > 0 else None, resolution=float(resolution))
        ig.set_random_number_generator(random.Random(int(seed) + 10007))
        part_v = g_v.community_multilevel(weights="weight" if g_v.ecount() > 0 else None, resolution=float(resolution))

        pu_raw = np.asarray(part_u.membership, dtype=np.int64)
        pv_raw = np.asarray(part_v.membership, dtype=np.int64)
        pred_u, pred_v, _, align_mode, raw_k_u, raw_k_v = align_v_to_u(adj, pu_raw, pv_raw)

    metrics = _evaluate_classical_result(graph, pred_u, pred_v, eval_cache=eval_cache)
    diag = compute_cluster_diagnostics(pred_u, pred_v)
    meta_enc = graph.metadata.get("coherence_encoder") if isinstance(graph.metadata, dict) else None

    return RunResult(
        method="proj_louvain",
        dataset=graph.name,
        seed=int(seed),
        k_u=diag["active_clusters_u"],
        k_v=diag["active_clusters_v"],
        pred_u=pred_u,
        pred_v=pred_v,
        metrics=metrics,
        sec_per_epoch=None,
        total_train_sec=float(timer.elapsed_sec),
        peak_vram_mb=0.0,
        device="cpu",
        active_clusters_u=diag["active_clusters_u"],
        active_clusters_v=diag["active_clusters_v"],
        max_cluster_share=diag["max_cluster_share"],
        config={
            "projection_weighting": "cooccurrence",
            "resolution": float(resolution),
            "k_requested": int(k) if k is not None else None,
            "alignment_mode": align_mode,
            "raw_k_u": raw_k_u,
            "raw_k_v": raw_k_v,
            "non_empty_u": diag["active_clusters_u"],
            "non_empty_v": diag["active_clusters_v"],
            "cluster_entropy_u": diag["cluster_entropy_u"],
            "cluster_entropy_v": diag["cluster_entropy_v"],
            "coherence_encoder": meta_enc,
        },
    )


def run_proj_leiden(
    graph: BipartiteGraphData,
    k: int | None = None,
    seed: int = 42,
    resolution: float = 1.0,
    precomputed_proj: tuple[ig.Graph, ig.Graph] | None = None,
    precomputed_projections: tuple[ig.Graph, ig.Graph] | None = None,
    eval_cache: dict[str, Any] | None = None,
) -> RunResult:
    """Run Leiden on weighted co-occurrence U-U and V-V projections and align V->U."""
    validate_bipartite_graph(graph)
    if k is not None and int(k) < 2:
        raise ValueError(f"k must be >= 2 when specified, got {k}")

    set_seed(seed)
    proj = precomputed_proj if precomputed_proj is not None else precomputed_projections
    adj, _, _ = _build_binary_adj(graph)

    with Timer("cpu") as timer:
        g_u, g_v = proj if proj is not None else build_projection_igraphs(graph)
        if abs(float(resolution) - 1.0) <= 1e-12:
            part_u = la.find_partition(
                g_u,
                la.ModularityVertexPartition,
                weights="weight" if g_u.ecount() > 0 else None,
                seed=int(seed),
            )
            part_v = la.find_partition(
                g_v,
                la.ModularityVertexPartition,
                weights="weight" if g_v.ecount() > 0 else None,
                seed=int(seed) + 10007,
            )
        else:
            part_u = la.find_partition(
                g_u,
                la.RBConfigurationVertexPartition,
                weights="weight" if g_u.ecount() > 0 else None,
                resolution_parameter=float(resolution),
                seed=int(seed),
            )
            part_v = la.find_partition(
                g_v,
                la.RBConfigurationVertexPartition,
                weights="weight" if g_v.ecount() > 0 else None,
                resolution_parameter=float(resolution),
                seed=int(seed) + 10007,
            )

        pu_raw = np.asarray(part_u.membership, dtype=np.int64)
        pv_raw = np.asarray(part_v.membership, dtype=np.int64)
        pred_u, pred_v, _, align_mode, raw_k_u, raw_k_v = align_v_to_u(adj, pu_raw, pv_raw)

    metrics = _evaluate_classical_result(graph, pred_u, pred_v, eval_cache=eval_cache)
    diag = compute_cluster_diagnostics(pred_u, pred_v)
    meta_enc = graph.metadata.get("coherence_encoder") if isinstance(graph.metadata, dict) else None

    return RunResult(
        method="proj_leiden",
        dataset=graph.name,
        seed=int(seed),
        k_u=diag["active_clusters_u"],
        k_v=diag["active_clusters_v"],
        pred_u=pred_u,
        pred_v=pred_v,
        metrics=metrics,
        sec_per_epoch=None,
        total_train_sec=float(timer.elapsed_sec),
        peak_vram_mb=0.0,
        device="cpu",
        active_clusters_u=diag["active_clusters_u"],
        active_clusters_v=diag["active_clusters_v"],
        max_cluster_share=diag["max_cluster_share"],
        config={
            "projection_weighting": "cooccurrence",
            "resolution": float(resolution),
            "k_requested": int(k) if k is not None else None,
            "alignment_mode": align_mode,
            "raw_k_u": raw_k_u,
            "raw_k_v": raw_k_v,
            "non_empty_u": diag["active_clusters_u"],
            "non_empty_v": diag["active_clusters_v"],
            "cluster_entropy_u": diag["cluster_entropy_u"],
            "cluster_entropy_v": diag["cluster_entropy_v"],
            "coherence_encoder": meta_enc,
        },
    )


def run_spectral_coclus(
    graph: BipartiteGraphData,
    k: int | None = None,
    seed: int = 42,
    eval_cache: dict[str, Any] | None = None,
) -> RunResult:
    """Run Dhillon's SpectralCoclustering on active nonzero-degree bipartite subgraph."""
    validate_bipartite_graph(graph)
    target_k = int(k) if k is not None else (int(graph.num_classes) if graph.num_classes is not None else 16)
    if target_k < 2:
        raise ValueError(f"k must be >= 2 for spectral_coclus, got {target_k}")

    set_seed(seed)
    adj, _, _ = _build_binary_adj(graph)
    deg_u = np.asarray(adj.sum(axis=1)).ravel()
    deg_v = np.asarray(adj.sum(axis=0)).ravel()
    act_u = deg_u > 0.0
    act_v = deg_v > 0.0
    n_act_u = int(np.count_nonzero(act_u))
    n_act_v = int(np.count_nonzero(act_v))
    k_eff = min(target_k, n_act_u, n_act_v)
    if k_eff < 2:
        raise ValueError(f"Active bipartite subgraph too small for k>=2: ({n_act_u}, {n_act_v})")

    with Timer("cpu") as timer:
        adj_act = adj[act_u][:, act_v]
        model = SpectralCoclustering(n_clusters=k_eff, random_state=int(seed), n_init=10)
        model.fit(adj_act)

        pred_u = np.zeros(int(graph.num_u), dtype=np.int64)
        pred_v = np.zeros(int(graph.num_v), dtype=np.int64)
        pred_u[act_u] = np.asarray(model.row_labels_, dtype=np.int64)
        pred_v[act_v] = np.asarray(model.column_labels_, dtype=np.int64)

    metrics = _evaluate_classical_result(graph, pred_u, pred_v, eval_cache=eval_cache)
    diag = compute_cluster_diagnostics(pred_u, pred_v)
    meta_enc = graph.metadata.get("coherence_encoder") if isinstance(graph.metadata, dict) else None

    return RunResult(
        method="spectral_coclus",
        dataset=graph.name,
        seed=int(seed),
        k_u=diag["active_clusters_u"],
        k_v=diag["active_clusters_v"],
        pred_u=pred_u,
        pred_v=pred_v,
        metrics=metrics,
        sec_per_epoch=None,
        total_train_sec=float(timer.elapsed_sec),
        peak_vram_mb=0.0,
        device="cpu",
        active_clusters_u=diag["active_clusters_u"],
        active_clusters_v=diag["active_clusters_v"],
        max_cluster_share=diag["max_cluster_share"],
        config={
            "k_requested": target_k,
            "k_effective": k_eff,
            "zero_degree_u": int(graph.num_u) - n_act_u,
            "zero_degree_v": int(graph.num_v) - n_act_v,
            "non_empty_u": diag["active_clusters_u"],
            "non_empty_v": diag["active_clusters_v"],
            "cluster_entropy_u": diag["cluster_entropy_u"],
            "cluster_entropy_v": diag["cluster_entropy_v"],
            "coherence_encoder": meta_enc,
        },
    )


def _compute_coarse_q_bip(
    u_edges: np.ndarray,
    v_edges: np.ndarray,
    w_edges: np.ndarray,
    comm_u: np.ndarray,
    comm_v: np.ndarray,
    d_u: np.ndarray,
    d_v: np.ndarray,
    m_total: float,
    resolution: float,
) -> float:
    same = comm_u[u_edges] == comm_v[v_edges]
    intra = float(np.sum(w_edges[same]))
    k_max = int(max(comm_u.max(initial=0), comm_v.max(initial=0))) + 1
    s_u = np.bincount(comm_u, weights=d_u, minlength=k_max)
    s_v = np.bincount(comm_v, weights=d_v, minlength=k_max)
    return float((intra / m_total) - float(resolution) * float(np.dot(s_u / m_total, s_v / m_total)))


def _bipartite_louvain_level(
    n_u: int,
    n_v: int,
    u_edges: np.ndarray,
    v_edges: np.ndarray,
    w_edges: np.ndarray,
    comm_u_init: np.ndarray,
    comm_v_init: np.ndarray,
    d_u: np.ndarray,
    d_v: np.ndarray,
    m_total: float,
    resolution: float,
    rng: np.random.Generator,
    max_sweeps: int = 20,
) -> tuple[np.ndarray, np.ndarray, float, bool]:
    """Dict-accelerated local-moving phase optimizing exact Barber Q_bip."""
    comm_u = comm_u_init.copy()
    comm_v = comm_v_init.copy()
    k_cap = int(max(comm_u.max(initial=0), comm_v.max(initial=0))) + 1
    s_u = np.bincount(comm_u, weights=d_u, minlength=k_cap).astype(np.float64)
    s_v = np.bincount(comm_v, weights=d_v, minlength=k_cap).astype(np.float64)

    # Build CSR-style adjacency lists for O(deg) neighbor scans
    u_order = np.argsort(u_edges, kind="mergesort")
    u_sorted_u = u_edges[u_order]
    u_nbrs = v_edges[u_order]
    u_wts = w_edges[u_order]
    u_ptr = np.searchsorted(u_sorted_u, np.arange(n_u + 1))

    v_order = np.argsort(v_edges, kind="mergesort")
    v_sorted_v = v_edges[v_order]
    v_nbrs = u_edges[v_order]
    v_wts = w_edges[v_order]
    v_ptr = np.searchsorted(v_sorted_v, np.arange(n_v + 1))

    inv_m = 1.0 / m_total
    res_inv_m2 = float(resolution) * inv_m * inv_m

    total_nodes = n_u + n_v
    moved_any_overall = False
    cur_q = _compute_coarse_q_bip(u_edges, v_edges, w_edges, comm_u, comm_v, d_u, d_v, m_total, resolution)

    for _ in range(max_sweeps):
        moved_count = 0
        perm = rng.permutation(total_nodes)
        for node_idx in perm:
            idx = int(node_idx)
            if idx < n_u:
                u = idx
                start, end = int(u_ptr[u]), int(u_ptr[u + 1])
                if start == end:
                    continue
                old_c = int(comm_u[u])
                du_val = float(d_u[u])
                e_to_c: dict[int, float] = {}
                for pos in range(start, end):
                    c = int(comm_v[int(u_nbrs[pos])])
                    e_to_c[c] = e_to_c.get(c, 0.0) + float(u_wts[pos])

                e_old = e_to_c.get(old_c, 0.0)
                sv_old = float(s_v[old_c])
                best_c = old_c
                best_gain = 1e-12
                for cand_c, e_cand in e_to_c.items():
                    if cand_c == old_c:
                        continue
                    gain = (e_cand - e_old) * inv_m - res_inv_m2 * du_val * (float(s_v[cand_c]) - sv_old)
                    if gain > best_gain or (abs(gain - best_gain) <= 1e-14 and cand_c < best_c and best_c != old_c):
                        best_gain = gain
                        best_c = cand_c
                if best_c != old_c:
                    comm_u[u] = best_c
                    s_u[old_c] -= du_val
                    s_u[best_c] += du_val
                    moved_count += 1
            else:
                v = idx - n_u
                start, end = int(v_ptr[v]), int(v_ptr[v + 1])
                if start == end:
                    continue
                old_c = int(comm_v[v])
                dv_val = float(d_v[v])
                e_to_c = {}
                for pos in range(start, end):
                    c = int(comm_u[int(v_nbrs[pos])])
                    e_to_c[c] = e_to_c.get(c, 0.0) + float(v_wts[pos])

                e_old = e_to_c.get(old_c, 0.0)
                su_old = float(s_u[old_c])
                best_c = old_c
                best_gain = 1e-12
                for cand_c, e_cand in e_to_c.items():
                    if cand_c == old_c:
                        continue
                    gain = (e_cand - e_old) * inv_m - res_inv_m2 * dv_val * (float(s_u[cand_c]) - su_old)
                    if gain > best_gain or (abs(gain - best_gain) <= 1e-14 and cand_c < best_c and best_c != old_c):
                        best_gain = gain
                        best_c = cand_c
                if best_c != old_c:
                    comm_v[v] = best_c
                    s_v[old_c] -= dv_val
                    s_v[best_c] += dv_val
                    moved_count += 1

        if moved_count == 0:
            break
        moved_any_overall = True
        new_q = _compute_coarse_q_bip(u_edges, v_edges, w_edges, comm_u, comm_v, d_u, d_v, m_total, resolution)
        if new_q - cur_q <= 1e-7:
            cur_q = new_q
            break
        cur_q = new_q

    return comm_u, comm_v, cur_q, moved_any_overall


def _brim_polish(
    adj: sparse.csr_matrix,
    pred_u: np.ndarray,
    pred_v: np.ndarray,
    d_u: np.ndarray,
    d_v: np.ndarray,
    m_total: float,
    resolution: float = 1.0,
    max_iters: int = 10,
    batch_size: int = 2048,
) -> tuple[np.ndarray, np.ndarray]:
    """Chunked Barber BRIM polish in O(|E|*K) without dense (n, K) explosion."""
    labels = np.unique(np.concatenate([pred_u, pred_v]))
    pu = np.searchsorted(labels, pred_u).astype(np.int64)
    pv = np.searchsorted(labels, pred_v).astype(np.int64)
    k = int(len(labels))
    if k <= 1:
        return pu, pv

    n_u, n_v = adj.shape
    adj_t = adj.T.tocsr()
    inv_m = 1.0 / m_total
    res_inv_m2 = float(resolution) * inv_m * inv_m

    for _ in range(max_iters):
        changed = False
        # Update U given V
        p_v = sparse.csr_matrix(
            (np.ones(n_v, dtype=np.float64), (np.arange(n_v, dtype=np.int64), pv)),
            shape=(n_v, k),
        )
        s_v = np.bincount(pv, weights=d_v, minlength=k).astype(np.float64)
        new_pu = np.empty_like(pu)
        for start in range(0, n_u, batch_size):
            end = min(start + batch_size, n_u)
            scores = (adj[start:end] @ p_v).toarray() * inv_m - res_inv_m2 * (
                d_u[start:end, None] * s_v[None, :]
            )
            new_pu[start:end] = np.argmax(scores, axis=1)
        # Keep zero-degree U nodes in cluster 0
        new_pu[d_u == 0] = 0
        if not np.array_equal(new_pu, pu):
            pu = new_pu
            changed = True

        # Update V given U
        p_u = sparse.csr_matrix(
            (np.ones(n_u, dtype=np.float64), (np.arange(n_u, dtype=np.int64), pu)),
            shape=(n_u, k),
        )
        s_u = np.bincount(pu, weights=d_u, minlength=k).astype(np.float64)
        new_pv = np.empty_like(pv)
        for start in range(0, n_v, batch_size):
            end = min(start + batch_size, n_v)
            scores = (adj_t[start:end] @ p_u).toarray() * inv_m - res_inv_m2 * (
                d_v[start:end, None] * s_u[None, :]
            )
            new_pv[start:end] = np.argmax(scores, axis=1)
        new_pv[d_v == 0] = 0
        if not np.array_equal(new_pv, pv):
            pv = new_pv
            changed = True

        if not changed:
            break

    return pu, pv


def _greedy_merge_to_k(
    adj: sparse.csr_matrix,
    pred_u: np.ndarray,
    pred_v: np.ndarray,
    d_u: np.ndarray,
    d_v: np.ndarray,
    m_total: float,
    target_k: int,
    resolution: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Reduce clusters to target_k via delta-Q_bip-maximizing greedy merges."""
    labels = np.unique(np.concatenate([pred_u, pred_v]))
    pu = np.searchsorted(labels, pred_u).astype(np.int64)
    pv = np.searchsorted(labels, pred_v).astype(np.int64)
    cur_k = int(len(labels))
    if cur_k <= target_k:
        return pu, pv

    n_u, n_v = adj.shape
    p_u = sparse.csr_matrix(
        (np.ones(n_u, dtype=np.float64), (np.arange(n_u, dtype=np.int64), pu)),
        shape=(n_u, cur_k),
    )
    p_v = sparse.csr_matrix(
        (np.ones(n_v, dtype=np.float64), (np.arange(n_v, dtype=np.int64), pv)),
        shape=(n_v, cur_k),
    )
    w_mat = (p_u.T @ adj @ p_v).toarray()
    s_u = np.bincount(pu, weights=d_u, minlength=cur_k).astype(np.float64)
    s_v = np.bincount(pv, weights=d_v, minlength=cur_k).astype(np.float64)

    # If cur_k is very large (> 512), first batch-merge smallest clusters by volume into top-512
    # or merge disconnected/smallest clusters sequentially using vectorized score matrix when <= 512
    active = list(range(cur_k))
    parent = np.arange(cur_k, dtype=np.int64)

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    inv_m = 1.0 / m_total
    res_inv_m2 = float(resolution) * inv_m * inv_m

    if cur_k > 512:
        # Fast pre-reduction: repeatedly pair smallest-volume clusters with their strongest cross-edge neighbor
        # (or smallest total volume cluster) down to 512
        vol = s_u + s_v
        order_small = np.argsort(vol, kind="mergesort")
        n_pre = cur_k - 512
        # Keep top 512 largest-volume clusters as anchors
        anchors = set(order_small[n_pre:].tolist())
        anchor_list = sorted(anchors)
        for small_c in order_small[:n_pre]:
            sc = int(small_c)
            # Find anchor with maximum cross-edges w_mat[sc, a] + w_mat[a, sc]
            best_a = anchor_list[0]
            best_score = -1e30
            for a in anchor_list:
                gain = (w_mat[sc, a] + w_mat[a, sc]) * inv_m - res_inv_m2 * (
                    s_u[sc] * s_v[a] + s_u[a] * s_v[sc]
                )
                if gain > best_score:
                    best_score = gain
                    best_a = a
            parent[sc] = best_a
            s_u[best_a] += s_u[sc]
            s_v[best_a] += s_v[sc]
            s_u[sc] = 0.0
            s_v[sc] = 0.0
            w_mat[best_a, :] += w_mat[sc, :]
            w_mat[:, best_a] += w_mat[:, sc]
            w_mat[sc, :] = 0.0
            w_mat[:, sc] = 0.0
        active = anchor_list

    # Exact vectorized greedy merge from <= 512 down to target_k
    act_idx = np.array(active, dtype=np.int64)
    w_sub = w_mat[np.ix_(act_idx, act_idx)].copy()
    su_sub = s_u[act_idx].copy()
    sv_sub = s_v[act_idx].copy()
    alive = np.ones(len(act_idx), dtype=bool)
    n_alive = len(act_idx)

    while n_alive > target_k:
        gain_mat = (w_sub + w_sub.T) * inv_m - res_inv_m2 * (
            np.outer(su_sub, sv_sub) + np.outer(sv_sub, su_sub)
        )
        np.fill_diagonal(gain_mat, -1e30)
        gain_mat[~alive, :] = -1e30
        gain_mat[:, ~alive] = -1e30
        flat_idx = int(np.argmax(gain_mat))
        i, j = divmod(flat_idx, len(act_idx))
        if i > j:
            i, j = j, i
        # Merge j into i
        parent[int(act_idx[j])] = int(act_idx[i])
        su_sub[i] += su_sub[j]
        sv_sub[i] += sv_sub[j]
        w_sub[i, :] += w_sub[j, :]
        w_sub[:, i] += w_sub[:, j]
        su_sub[j] = 0.0
        sv_sub[j] = 0.0
        w_sub[j, :] = 0.0
        w_sub[:, j] = 0.0
        alive[j] = False
        n_alive -= 1

    # Flatten parent pointers
    final_map = np.array([_find(c) for c in range(cur_k)], dtype=np.int64)
    pu_merged = final_map[pu]
    pv_merged = final_map[pv]
    uniq = np.unique(np.concatenate([pu_merged, pv_merged]))
    pu_final = np.searchsorted(uniq, pu_merged).astype(np.int64)
    pv_final = np.searchsorted(uniq, pv_merged).astype(np.int64)
    return pu_final, pv_final


def _solve_bimod_partition(
    adj: sparse.csr_matrix,
    u_edges: np.ndarray,
    v_edges: np.ndarray,
    seed: int,
    resolution: float,
    max_passes: int,
    target_k: int | None,
) -> tuple[np.ndarray, np.ndarray, int]:
    n_u, n_v = adj.shape
    d_u = np.asarray(adj.sum(axis=1)).ravel().astype(np.float64)
    d_v = np.asarray(adj.sum(axis=0)).ravel().astype(np.float64)
    m_total = float(len(u_edges))
    rng = np.random.default_rng(int(seed))

    # Maintain node -> current coarse super-node mapping
    u_map = np.arange(n_u, dtype=np.int64)
    v_map = np.arange(n_v, dtype=np.int64)

    cur_nu, cur_nv = n_u, n_v
    cur_u_e = u_edges.copy()
    cur_v_e = v_edges.copy()
    cur_w_e = np.ones(len(u_edges), dtype=np.float64)
    cur_du = d_u.copy()
    cur_dv = d_v.copy()
    cur_comm_u = np.arange(cur_nu, dtype=np.int64)
    cur_comm_v = np.arange(cur_nu, cur_nu + cur_nv, dtype=np.int64)

    prev_q = -1e9
    final_u = u_map.copy()
    final_v = v_map.copy()
    for _ in range(max_passes):
        cu, cv, new_q, moved = _bipartite_louvain_level(
            cur_nu,
            cur_nv,
            cur_u_e,
            cur_v_e,
            cur_w_e,
            cur_comm_u,
            cur_comm_v,
            cur_du,
            cur_dv,
            m_total,
            resolution,
            rng,
        )
        final_u = cu[u_map]
        final_v = cv[v_map]

        if not moved or (new_q - prev_q <= 1e-7 and prev_q > -1e8):
            break
        prev_q = new_q

        # Coarsen preserving shared community IDs for U and V supernodes
        active_comms = np.unique(np.concatenate([cu, cv]))
        cu_norm = np.searchsorted(active_comms, cu).astype(np.int64)
        cv_norm = np.searchsorted(active_comms, cv).astype(np.int64)

        u_surv, u_inv = np.unique(cu_norm, return_inverse=True)
        v_surv, v_inv = np.unique(cv_norm, return_inverse=True)
        next_nu = int(len(u_surv))
        next_nv = int(len(v_surv))
        if next_nu == cur_nu and next_nv == cur_nv:
            break

        # Remap original node -> next-level supernode index [0..next_nu-1] / [0..next_nv-1]
        u_map = u_inv[u_map].astype(np.int64)
        v_map = v_inv[v_map].astype(np.int64)

        # Remap edges to supernode indices [0..next_nu-1], [0..next_nv-1]
        su_idx = u_inv[cur_u_e]
        sv_idx = v_inv[cur_v_e]
        coarse_mat = sparse.coo_matrix(
            (cur_w_e, (su_idx, sv_idx)),
            shape=(next_nu, next_nv),
            dtype=np.float64,
        )
        coarse_mat.sum_duplicates()

        cur_du = np.bincount(u_inv, weights=cur_du, minlength=next_nu).astype(np.float64)
        cur_dv = np.bincount(v_inv, weights=cur_dv, minlength=next_nv).astype(np.float64)
        cur_u_e = coarse_mat.row.astype(np.int64)
        cur_v_e = coarse_mat.col.astype(np.int64)
        cur_w_e = coarse_mat.data.astype(np.float64)
        cur_nu, cur_nv = next_nu, next_nv
        cur_comm_u = u_surv.astype(np.int64)
        cur_comm_v = v_surv.astype(np.int64)

    # Normalize auto-K labels to contiguous 0..K-1
    uniq_auto = np.unique(np.concatenate([final_u, final_v]))
    pu_auto = np.searchsorted(uniq_auto, final_u).astype(np.int64)
    pv_auto = np.searchsorted(uniq_auto, final_v).astype(np.int64)
    auto_k = int(len(uniq_auto))

    if auto_k <= 512:
        pu_auto, pv_auto = _brim_polish(adj, pu_auto, pv_auto, d_u, d_v, m_total, resolution=resolution)

    if target_k is not None:
        pu_k, pv_k = _greedy_merge_to_k(
            adj, pu_auto, pv_auto, d_u, d_v, m_total, target_k=int(target_k), resolution=resolution
        )
        pu_k, pv_k = _brim_polish(adj, pu_k, pv_k, d_u, d_v, m_total, resolution=resolution)
        return pu_k, pv_k, auto_k

    return pu_auto, pv_auto, auto_k


def run_bimod(
    graph: BipartiteGraphData,
    k: int | None = None,
    seed: int = 42,
    resolution: float = 1.0,
    max_passes: int = 30,
    log_fixed_k_comparison: bool = False,
    eval_cache: dict[str, Any] | None = None,
) -> RunResult:
    """Run direct Bipartite-Louvain / BiMod optimizing exact Barber Q_bip."""
    validate_bipartite_graph(graph)
    if k is not None and int(k) < 2:
        raise ValueError(f"k must be >= 2 when specified, got {k}")

    set_seed(seed)
    adj, u_edges, v_edges = _build_binary_adj(graph)
    d_u = np.asarray(adj.sum(axis=1)).ravel().astype(np.float64)
    d_v = np.asarray(adj.sum(axis=0)).ravel().astype(np.float64)
    m_total = float(len(u_edges))

    with Timer("cpu") as timer:
        pred_u, pred_v, auto_k = _solve_bimod_partition(
            adj=adj,
            u_edges=u_edges,
            v_edges=v_edges,
            seed=int(seed),
            resolution=float(resolution),
            max_passes=int(max_passes),
            target_k=int(k) if k is not None else None,
        )

    metrics = _evaluate_classical_result(graph, pred_u, pred_v, eval_cache=eval_cache)
    diag = compute_cluster_diagnostics(pred_u, pred_v)
    meta_enc = graph.metadata.get("coherence_encoder") if isinstance(graph.metadata, dict) else None

    config: dict[str, Any] = {
        "resolution": float(resolution),
        "k_requested": int(k) if k is not None else None,
        "auto_k": int(auto_k),
        "brim_polished": bool(auto_k <= 512 or k is not None),
        "non_empty_u": diag["active_clusters_u"],
        "non_empty_v": diag["active_clusters_v"],
        "cluster_entropy_u": diag["cluster_entropy_u"],
        "cluster_entropy_v": diag["cluster_entropy_v"],
        "coherence_encoder": meta_enc,
    }

    if log_fixed_k_comparison and k is None:
        k_cmp = int(graph.num_classes) if graph.num_classes is not None else 16
        pu_fix, pv_fix = _greedy_merge_to_k(
            adj, pred_u, pred_v, d_u, d_v, m_total, target_k=k_cmp, resolution=float(resolution)
        )
        pu_fix, pv_fix = _brim_polish(adj, pu_fix, pv_fix, d_u, d_v, m_total, resolution=float(resolution))
        fix_metrics = _evaluate_classical_result(graph, pu_fix, pv_fix, eval_cache=eval_cache)
        fix_diag = compute_cluster_diagnostics(pu_fix, pv_fix)
        config["fixed_k_comparison"] = {
            "k_target": k_cmp,
            "k_u": fix_diag["active_clusters_u"],
            "k_v": fix_diag["active_clusters_v"],
            "metrics": fix_metrics,
        }

    return RunResult(
        method="bimod",
        dataset=graph.name,
        seed=int(seed),
        k_u=diag["active_clusters_u"],
        k_v=diag["active_clusters_v"],
        pred_u=pred_u,
        pred_v=pred_v,
        metrics=metrics,
        sec_per_epoch=None,
        total_train_sec=float(timer.elapsed_sec),
        peak_vram_mb=0.0,
        device="cpu",
        active_clusters_u=diag["active_clusters_u"],
        active_clusters_v=diag["active_clusters_v"],
        max_cluster_share=diag["max_cluster_share"],
        config=config,
    )


def run_classical_baseline(
    graph: BipartiteGraphData,
    method: str,
    k: int | None = None,
    seed: int = 42,
    **kwargs: Any,
) -> RunResult:
    """Unified dispatcher for all 4 classical baselines."""
    if k is not None and int(k) < 2:
        raise ValueError(f"k must be >= 2 when specified, got {k}")

    norm = method.strip().lower().replace("-", "_")
    if norm in ("proj_louvain", "louvain"):
        return run_proj_louvain(graph, k=k, seed=seed, **kwargs)
    if norm in ("proj_leiden", "leiden"):
        return run_proj_leiden(graph, k=k, seed=seed, **kwargs)
    if norm in ("spectral_coclus", "spectral"):
        return run_spectral_coclus(graph, k=k, seed=seed, **kwargs)
    if norm in ("bimod", "bipartite_louvain"):
        return run_bimod(graph, k=k, seed=seed, **kwargs)
    raise ValueError(f"Unknown classical baseline method: {method!r}")


__all__ = [
    "align_v_to_u",
    "build_projection_igraphs",
    "run_bimod",
    "run_classical_baseline",
    "run_proj_leiden",
    "run_proj_louvain",
    "run_spectral_coclus",
]
