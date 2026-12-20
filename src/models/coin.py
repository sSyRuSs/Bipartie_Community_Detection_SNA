"""COIN: Co-Cluster Infomax for Bipartite Graphs (Jing et al., NeurIPS 2022 GLFrontiers Workshop)."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data import BipartiteGraphData, validate_bipartite_graph
from src.models._torch_utils import (
    build_bipartite_sparse_tensors,
    build_scipy_adj,
    evaluate_graph_partition,
    resolve_default_k,
)
from src.models.base import RunResult
from src.models.classical import align_v_to_u
from src.utils.env import Timer, get_peak_vram_mb, reset_peak_vram, resolve_device, set_seed


class COIN(nn.Module):
    """2-layer Bipartite Graph Encoder + Soft Co-Clustering Heads + MLP InfoNCE Scorer."""

    def __init__(
        self,
        num_u: int,
        num_v: int,
        k: int,
        hidden_dim: int = 128,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.num_u = int(num_u)
        self.num_v = int(num_v)
        self.k = int(k)
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)

        # Random learnable initial embeddings per COIN paper §4.1 (no external text attributes)
        self.u0 = nn.Parameter(torch.empty(num_u, hidden_dim))
        self.v0 = nn.Parameter(torch.empty(num_v, hidden_dim))
        nn.init.xavier_uniform_(self.u0)
        nn.init.xavier_uniform_(self.v0)

        # Layer 1 & Layer 2 bipartite message passing weights (Eqs. 10-11)
        self.w_u_to_v_1 = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.w_v_cat_1 = nn.Linear(2 * hidden_dim, hidden_dim)
        self.w_v_to_u_1 = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.w_u_cat_1 = nn.Linear(2 * hidden_dim, hidden_dim)

        self.w_u_to_v_2 = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.w_v_cat_2 = nn.Linear(2 * hidden_dim, hidden_dim)
        self.w_v_to_u_2 = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.w_u_cat_2 = nn.Linear(2 * hidden_dim, hidden_dim)

        # Separate cluster probability networks C_U, C_V
        self.cluster_u = nn.Linear(hidden_dim, k)
        self.cluster_v = nn.Linear(hidden_dim, k)

        # 2-layer MLP similarity function S(u, v) -> scalar
        self.sim_fc1 = nn.Linear(2 * hidden_dim, hidden_dim)
        self.sim_fc2 = nn.Linear(hidden_dim, 1)

    def encode(
        self,
        a_row_uv: torch.Tensor,
        a_row_vu: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        u = F.dropout(self.u0, p=self.dropout, training=self.training)
        v = F.dropout(self.v0, p=self.dropout, training=self.training)

        # Layer 1
        v_hat_1 = torch.tanh(
            self.w_v_cat_1(torch.cat([F.leaky_relu(torch.sparse.mm(a_row_vu, self.w_u_to_v_1(u)), 0.1), v], dim=-1))
        )
        u_1 = torch.tanh(
            self.w_u_cat_1(torch.cat([F.leaky_relu(torch.sparse.mm(a_row_uv, self.w_v_to_u_1(v_hat_1)), 0.1), u], dim=-1))
        )
        u_1_d = F.dropout(u_1, p=self.dropout, training=self.training)
        v_1_d = F.dropout(v_hat_1, p=self.dropout, training=self.training)

        # Layer 2
        v_2 = torch.tanh(
            self.w_v_cat_2(torch.cat([F.leaky_relu(torch.sparse.mm(a_row_vu, self.w_u_to_v_2(u_1_d)), 0.1), v_1_d], dim=-1))
        )
        u_2 = torch.tanh(
            self.w_u_cat_2(torch.cat([F.leaky_relu(torch.sparse.mm(a_row_uv, self.w_v_to_u_2(v_2)), 0.1), u_1_d], dim=-1))
        )
        return u_2, v_2

    def forward(
        self,
        a_row_uv: torch.Tensor,
        a_row_vu: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        u_emb, v_emb = self.encode(a_row_uv, a_row_vu)
        c_u = F.softmax(self.cluster_u(u_emb), dim=-1)
        c_v = F.softmax(self.cluster_v(v_emb), dim=-1)
        return u_emb, v_emb, c_u, c_v

    def score_pairs(self, u_vec: torch.Tensor, v_vec: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.sim_fc1(torch.cat([u_vec, v_vec], dim=-1)))
        return self.sim_fc2(h).squeeze(-1)


def compute_co_cluster_mi(
    a_bin: torch.Tensor,
    c_u: torch.Tensor,
    c_v: torch.Tensor,
    num_edges: float,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Exact differentiable I(K; L) in O(|E| * K) without [|E|, K, K] materialization."""
    m = max(float(num_edges), 1.0)
    a_cv = torch.sparse.mm(a_bin, c_v)  # [n_u, K]
    p_kl = (c_u.T @ a_cv) / m  # [K, K]
    p_kl_safe = p_kl.clamp_min(0.0) + eps
    p_kl_safe = p_kl_safe / p_kl_safe.sum()
    p_u = p_kl_safe.sum(dim=1, keepdim=True)
    p_v = p_kl_safe.sum(dim=0, keepdim=True)
    denom = (p_u * p_v).clamp_min(eps)
    return torch.sum(p_kl_safe * torch.log(p_kl_safe / denom))


def run_coin(
    graph: BipartiteGraphData,
    *,
    k: Optional[int] = None,
    seed: int = 42,
    epochs: int = 100,
    lr: float = 0.005,
    hidden_dim: int = 128,
    lam: float = 1.0,
    batch_edges: int = 4096,
    device: str | torch.device | None = "auto",
    eval_cache: dict[str, Any] | None = None,
) -> RunResult:
    """Train COIN end-to-end on a BipartiteGraphData and return a unified RunResult."""
    validate_bipartite_graph(graph)
    k_int = resolve_default_k(graph, k)
    set_seed(seed)
    dev = resolve_device(device)

    sp = build_bipartite_sparse_tensors(graph.edge_index_uv, int(graph.num_u), int(graph.num_v), dev)
    a_bin = sp["a_bin"]
    a_row_uv = sp["a_row_uv"]
    a_row_vu = sp["a_row_vu"]
    u_idx_all = sp["u_idx"]
    v_idx_all = sp["v_idx"]
    m_edges = int(sp["num_edges"].item())

    reset_peak_vram(dev)
    model = COIN(int(graph.num_u), int(graph.num_v), k_int, hidden_dim=hidden_dim, dropout=0.5).to(dev)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(lr), weight_decay=1e-4)

    n_epochs = max(int(epochs), 1)
    sample_size = min(int(batch_edges), m_edges)

    with Timer(dev) as timer:
        model.train()
        for _ in range(n_epochs):
            optimizer.zero_grad(set_to_none=True)
            u_emb, v_emb, c_u, c_v = model(a_row_uv, a_row_vu)

            mi_val = compute_co_cluster_mi(a_bin, c_u, c_v, float(m_edges))

            # Mini-batch InfoNCE instance-wise loss
            if sample_size < m_edges:
                perm = torch.randint(0, m_edges, (sample_size,), device=dev)
                bu = u_idx_all[perm]
                bv = v_idx_all[perm]
            else:
                bu = u_idx_all
                bv = v_idx_all
            bv_neg = torch.randint(0, int(graph.num_v), (bu.shape[0],), device=dev)

            pos_s = model.score_pairs(u_emb[bu], v_emb[bv])
            neg_s = model.score_pairs(u_emb[bu], v_emb[bv_neg])
            logits = torch.stack([pos_s, neg_s], dim=-1)
            labels = torch.zeros(bu.shape[0], dtype=torch.long, device=dev)
            loss_i = F.cross_entropy(logits, labels)

            loss = loss_i - float(lam) * mi_val
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

    peak_vram = get_peak_vram_mb(dev)
    total_sec = float(timer.elapsed_sec)
    sec_per_epoch = float(total_sec / n_epochs)

    model.eval()
    with torch.no_grad():
        _, _, c_u_t, c_v_t = model(a_row_uv, a_row_vu)
        c_u_np = c_u_t.detach().cpu().numpy().astype(np.float32)
        c_v_np = c_v_t.detach().cpu().numpy().astype(np.float32)

    raw_pu = np.argmax(c_u_np, axis=1).astype(np.int64)
    raw_pv = np.argmax(c_v_np, axis=1).astype(np.int64)

    # Guard against rare degenerate collapse to < 2 clusters
    if len(np.unique(raw_pu)) < 2:
        order = np.argsort(c_u_np[:, 0])
        raw_pu = np.zeros_like(raw_pu)
        raw_pu[order[len(order) // 2 :]] = 1
    if len(np.unique(raw_pv)) < 2:
        order = np.argsort(c_v_np[:, 0])
        raw_pv = np.zeros_like(raw_pv)
        raw_pv[order[len(order) // 2 :]] = 1

    adj = build_scipy_adj(graph)
    pred_u, pred_v, _, align_mode, _, _ = align_v_to_u(adj, raw_pu, raw_pv)
    metrics = evaluate_graph_partition(graph, pred_u, pred_v, eval_cache=eval_cache)

    return RunResult(
        method="coin",
        dataset=str(graph.name),
        seed=int(seed),
        k_u=k_int,
        k_v=k_int,
        pred_u=pred_u,
        pred_v=pred_v,
        c_u=c_u_np,
        c_v=c_v_np,
        metrics=metrics,
        sec_per_epoch=sec_per_epoch,
        total_train_sec=total_sec,
        peak_vram_mb=peak_vram,
        device=str(dev),
        config={
            "k": k_int,
            "epochs": n_epochs,
            "lr": float(lr),
            "hidden_dim": int(hidden_dim),
            "lambda_mi": float(lam),
            "batch_edges": int(sample_size),
            "align_mode": align_mode,
        },
    )


train_coin = run_coin
