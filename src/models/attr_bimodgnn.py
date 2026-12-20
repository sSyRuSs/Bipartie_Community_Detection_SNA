"""Attr-BiModGNN: End-to-End Attributed Bipartite GNN with Differentiable Bipartite Modularity."""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler

from src.data import BipartiteGraphData, validate_bipartite_graph
from src.models._torch_utils import (
    build_bipartite_sparse_tensors,
    build_scipy_adj,
    evaluate_graph_partition,
    resolve_default_k,
)
from src.models.base import RunResult
from src.utils.env import Timer, get_peak_vram_mb, reset_peak_vram, resolve_device, set_seed


def compute_structural_svd_features(
    graph: BipartiteGraphData,
    n_components: int = 128,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute structural TruncatedSVD + StandardScaler features on A and A^T (for w/o Attr)."""
    adj = build_scipy_adj(graph)
    max_comp = max(1, min(int(n_components), min(adj.shape) - 1))
    svd_u = TruncatedSVD(n_components=max_comp, random_state=int(seed)).fit_transform(adj)
    svd_v = TruncatedSVD(n_components=max_comp, random_state=int(seed)).fit_transform(adj.T)
    xu = StandardScaler().fit_transform(svd_u).astype(np.float32)
    xv = StandardScaler().fit_transform(svd_v).astype(np.float32)
    return torch.from_numpy(xu), torch.from_numpy(xv)


class BipartiteResidualLayer(nn.Module):
    """Post-LN residual bidirectional bipartite message passing layer."""

    def __init__(self, hidden_dim: int, dropout: float = 0.3) -> None:
        super().__init__()
        self.lin_u = nn.Linear(2 * hidden_dim, hidden_dim)
        self.lin_v = nn.Linear(2 * hidden_dim, hidden_dim)
        self.ln_u = nn.LayerNorm(hidden_dim)
        self.ln_v = nn.LayerNorm(hidden_dim)
        self.dropout = float(dropout)

    def forward(
        self,
        h_u: torch.Tensor,
        h_v: torch.Tensor,
        a_sym: torch.Tensor,
        a_sym_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        msg_u = torch.sparse.mm(a_sym, h_v)
        msg_v = torch.sparse.mm(a_sym_t, h_u)

        upd_u = F.dropout(F.relu(self.lin_u(torch.cat([h_u, msg_u], dim=-1))), p=self.dropout, training=self.training)
        upd_v = F.dropout(F.relu(self.lin_v(torch.cat([h_v, msg_v], dim=-1))), p=self.dropout, training=self.training)

        out_u = self.ln_u(h_u + upd_u)
        out_v = self.ln_v(h_v + upd_v)
        return out_u, out_v


class AttrBiModGNN(nn.Module):
    """2-layer Attributed Bipartite GNN with Soft Co-Clustering Heads."""

    def __init__(
        self,
        in_u: int,
        in_v: int,
        k: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
        tau: float = 1.0,
    ) -> None:
        super().__init__()
        if int(k) < 2:
            raise ValueError(f"k must be >= 2, got {k}")
        if float(tau) <= 0.0:
            raise ValueError(f"tau must be > 0, got {tau}")

        self.k = int(k)
        self.hidden_dim = int(hidden_dim)
        self.tau = float(tau)

        self.in_proj_u = nn.Linear(in_u, hidden_dim)
        self.in_proj_v = nn.Linear(in_v, hidden_dim)
        self.in_ln_u = nn.LayerNorm(hidden_dim)
        self.in_ln_v = nn.LayerNorm(hidden_dim)

        self.layers = nn.ModuleList(
            [BipartiteResidualLayer(hidden_dim, dropout=dropout) for _ in range(int(num_layers))]
        )

        self.head_u = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, k),
        )
        self.head_v = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, k),
        )

    def forward(
        self,
        x_u: torch.Tensor,
        x_v: torch.Tensor,
        a_sym: torch.Tensor,
        a_sym_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h_u = self.in_ln_u(F.relu(self.in_proj_u(x_u)))
        h_v = self.in_ln_v(F.relu(self.in_proj_v(x_v)))
        for layer in self.layers:
            h_u, h_v = layer(h_u, h_v, a_sym, a_sym_t)
        c_u = F.softmax(self.head_u(h_u) / self.tau, dim=-1)
        c_v = F.softmax(self.head_v(h_v) / self.tau, dim=-1)
        return c_u, c_v, h_u, h_v


def compute_attr_bimod_loss(
    a_bin: torch.Tensor,
    d_u: torch.Tensor,
    d_v: torch.Tensor,
    c_u: torch.Tensor,
    c_v: torch.Tensor,
    num_edges: float,
    *,
    alpha: float = 1.0,
    beta: float = 0.1,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute sparse O(|E|*K) Differentiable Barber's Bipartite Modularity + Collapse + Co-Cluster MI."""
    m_f = max(float(num_edges), 1.0)
    n_u, k = c_u.shape
    n_v = c_v.shape[0]

    # Guard 1: Sparse A @ C_V [n_u, K] (never materialize [|E|, K, K])
    a_cv = torch.sparse.mm(a_bin, c_v)
    intra = torch.sum(c_u * a_cv) / m_f

    # Guard 2: float32/64 normalized null-model term (prevents M^2 int32 overflow)
    s_u = c_u.T @ d_u
    s_v = c_v.T @ d_v
    null_term = torch.dot(s_u / m_f, s_v / m_f)
    q_bip_soft = intra - null_term
    loss_bmod = -q_bip_soft

    # Bipartite Collapse Regularization
    sqrt_k = math.sqrt(float(k))
    col_u = (sqrt_k / float(n_u)) * torch.norm(c_u.sum(dim=0), p=2) - 1.0
    col_v = (sqrt_k / float(n_v)) * torch.norm(c_v.sum(dim=0), p=2) - 1.0
    loss_col = 0.5 * (col_u + col_v)

    # Guard 4: Log-domain clamp for Co-Cluster Mutual Information I(K; L)
    if float(beta) > 0.0:
        p_kl = (c_u.T @ a_cv) / m_f
        p_kl_safe = p_kl.clamp_min(0.0) + eps
        p_u = p_kl_safe.sum(dim=1, keepdim=True)
        p_v = p_kl_safe.sum(dim=0, keepdim=True)
        denom = (p_u * p_v).clamp_min(eps)
        mi_val = torch.sum(p_kl_safe * torch.log(p_kl_safe / denom))
        loss_mi = -mi_val
    else:
        loss_mi = torch.tensor(0.0, device=c_u.device)

    total_loss = loss_bmod + float(alpha) * loss_col + float(beta) * loss_mi
    parts = {
        "loss_total": float(total_loss.detach().item()),
        "q_bip_soft": float(q_bip_soft.detach().item()),
        "loss_col": float(loss_col.detach().item()),
        "loss_mi": float(loss_mi.detach().item()),
    }
    return total_loss, parts


def run_attr_bimodgnn(
    graph: BipartiteGraphData,
    *,
    k: Optional[int] = None,
    seed: int = 42,
    epochs: int = 200,
    lr: float = 0.005,
    weight_decay: float = 1e-4,
    hidden_dim: int = 128,
    num_layers: int = 2,
    dropout: float = 0.3,
    tau: float = 1.0,
    alpha: float = 1.0,
    beta: float = 0.1,
    use_attr: bool = True,
    method_name: str = "attr_bimodgnn",
    device: str | torch.device | None = "auto",
    eval_cache: dict[str, Any] | None = None,
    svd_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> RunResult:
    """Train Attr-BiModGNN (or an ablation variant) end-to-end and return RunResult."""
    validate_bipartite_graph(graph)
    k_int = resolve_default_k(graph, k)
    if float(tau) <= 0.0:
        raise ValueError(f"tau must be > 0, got {tau}")
    set_seed(seed)
    dev = resolve_device(device)

    sp = build_bipartite_sparse_tensors(graph.edge_index_uv, int(graph.num_u), int(graph.num_v), dev)
    a_bin = sp["a_bin"]
    a_sym = sp["a_sym"]
    a_sym_t = sp["a_sym_t"]
    d_u = sp["d_u"]
    d_v = sp["d_v"]
    m_edges = int(sp["num_edges"].item())

    if use_attr:
        x_u = graph.x_u.to(device=dev, dtype=torch.float32)
        x_v = graph.x_v.to(device=dev, dtype=torch.float32)
    else:
        if svd_cache is not None:
            xu_cpu, xv_cpu = svd_cache
        else:
            xu_cpu, xv_cpu = compute_structural_svd_features(graph, n_components=128, seed=42)
        x_u = xu_cpu.to(device=dev, dtype=torch.float32)
        x_v = xv_cpu.to(device=dev, dtype=torch.float32)

    reset_peak_vram(dev)
    model = AttrBiModGNN(
        in_u=int(x_u.shape[1]),
        in_v=int(x_v.shape[1]),
        k=k_int,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
        tau=tau,
    ).to(dev)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))

    n_epochs = max(int(epochs), 1)
    loss_history: list[dict[str, float]] = []

    with Timer(dev) as timer:
        model.train()
        for ep in range(n_epochs):
            optimizer.zero_grad(set_to_none=True)
            c_u, c_v, _, _ = model(x_u, x_v, a_sym, a_sym_t)
            loss, parts = compute_attr_bimod_loss(
                a_bin,
                d_u,
                d_v,
                c_u,
                c_v,
                float(m_edges),
                alpha=alpha,
                beta=beta,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            if ep == 0 or (ep + 1) % 20 == 0 or ep == n_epochs - 1:
                parts["epoch"] = float(ep + 1)
                loss_history.append(parts)

    peak_vram = get_peak_vram_mb(dev)
    total_sec = float(timer.elapsed_sec)
    sec_per_epoch = float(total_sec / n_epochs)

    model.eval()
    with torch.no_grad():
        c_u_t, c_v_t, _, _ = model(x_u, x_v, a_sym, a_sym_t)
        c_u_np = c_u_t.detach().cpu().numpy().astype(np.float32)
        c_v_np = c_v_t.detach().cpu().numpy().astype(np.float32)

    pred_u = np.argmax(c_u_np, axis=1).astype(np.int64)
    pred_v = np.argmax(c_v_np, axis=1).astype(np.int64)
    metrics = evaluate_graph_partition(graph, pred_u, pred_v, eval_cache=eval_cache)

    return RunResult(
        method=str(method_name),
        dataset=str(graph.name),
        seed=int(seed),
        k_u=int(len(np.unique(pred_u))),
        k_v=int(len(np.unique(pred_v))),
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
            "weight_decay": float(weight_decay),
            "hidden_dim": int(hidden_dim),
            "num_layers": int(num_layers),
            "dropout": float(dropout),
            "tau": float(tau),
            "alpha": float(alpha),
            "beta": float(beta),
            "use_attr": bool(use_attr),
            "loss_history": loss_history,
        },
    )


train_attr_bimodgnn = run_attr_bimodgnn
