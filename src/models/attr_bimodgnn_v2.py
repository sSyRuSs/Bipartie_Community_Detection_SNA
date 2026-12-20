"""Attr-BiModGNN-v2: Gated Spectral-Semantic Fusion, Isotropic Text Centering,
Scale-Invariant Collapse Regularization, and Inductive Cold-Start Support.
"""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data import BipartiteGraphData, validate_bipartite_graph
from src.models._torch_utils import (
    build_bipartite_sparse_tensors,
    evaluate_graph_partition,
    resolve_default_k,
)
from src.models.attr_bimodgnn import BipartiteResidualLayer, compute_structural_svd_features
from src.models.base import RunResult
from src.utils.env import Timer, get_peak_vram_mb, reset_peak_vram, resolve_device, set_seed


def center_and_normalize_text_block(
    x: torch.Tensor,
    text_dim: int = 384,
    mean_vec: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Remove anisotropy cone from the leading `text_dim` embedding block via mean-centering + L2 norm."""
    if x.shape[1] < text_dim:
        return x, None
    out = x.clone()
    txt = out[:, :text_dim]
    mu = txt.mean(dim=0, keepdim=True) if mean_vec is None else mean_vec.to(device=x.device, dtype=x.dtype)
    txt_c = F.normalize(txt - mu, p=2, dim=-1, eps=1e-8)
    out[:, :text_dim] = txt_c
    return out, mu.detach()


class GatedFusionInput(nn.Module):
    """Per-node sigmoid gate fusing structural SVD and isotropic attribute projections."""

    def __init__(self, svd_dim: int, attr_dim: int, hidden_dim: int, svd_drop_prob: float = 0.2) -> None:
        super().__init__()
        self.proj_svd = nn.Linear(svd_dim, hidden_dim)
        self.proj_attr = nn.Linear(attr_dim, hidden_dim)
        self.ln_svd = nn.LayerNorm(hidden_dim)
        self.ln_attr = nn.LayerNorm(hidden_dim)
        self.gate = nn.Linear(2 * hidden_dim, hidden_dim)
        self.out_ln = nn.LayerNorm(hidden_dim)
        self.svd_drop_prob = float(svd_drop_prob)

    def forward(
        self,
        x_svd: Optional[torch.Tensor],
        x_attr: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h_attr = self.ln_attr(F.relu(self.proj_attr(x_attr)))
        if x_svd is None:
            # Cold-start mode: attribute-only representation
            zeros_g = torch.zeros_like(h_attr)
            return self.out_ln(h_attr), zeros_g

        h_svd = self.ln_svd(F.relu(self.proj_svd(x_svd)))
        if self.training and self.svd_drop_prob > 0.0:
            # Modality dropout trains the attribute branch to align with structural clusters
            keep = (torch.rand((h_svd.shape[0], 1), device=h_svd.device) >= self.svd_drop_prob).to(h_svd.dtype)
            h_svd_eff = h_svd * keep
        else:
            h_svd_eff = h_svd

        g = torch.sigmoid(self.gate(torch.cat([h_svd_eff, h_attr], dim=-1)))
        fused = g * h_svd_eff + (1.0 - g) * h_attr
        return self.out_ln(fused), g


class AttrBiModGNNv2(nn.Module):
    """2-layer Bipartite GNN with Gated Spectral-Semantic Fusion & Inductive Support."""

    def __init__(
        self,
        svd_u_dim: int,
        svd_v_dim: int,
        attr_u_dim: int,
        attr_v_dim: int,
        k: int,
        *,
        use_gated_fusion: bool = True,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
        tau: float = 1.0,
        svd_drop_prob: float = 0.2,
    ) -> None:
        super().__init__()
        self.k = int(k)
        self.hidden_dim = int(hidden_dim)
        self.tau = float(tau)
        self.use_gated_fusion = bool(use_gated_fusion)

        if self.use_gated_fusion:
            self.in_u = GatedFusionInput(svd_u_dim, attr_u_dim, hidden_dim, svd_drop_prob=svd_drop_prob)
            self.in_v = GatedFusionInput(svd_v_dim, attr_v_dim, hidden_dim, svd_drop_prob=svd_drop_prob)
        else:
            self.in_proj_u = nn.Linear(attr_u_dim, hidden_dim)
            self.in_proj_v = nn.Linear(attr_v_dim, hidden_dim)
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
        x_attr_u: torch.Tensor,
        x_attr_v: torch.Tensor,
        a_sym: torch.Tensor,
        a_sym_t: torch.Tensor,
        x_svd_u: Optional[torch.Tensor] = None,
        x_svd_v: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
        gate_stats: dict[str, float] = {}
        if self.use_gated_fusion:
            h_u, g_u = self.in_u(x_svd_u, x_attr_u)
            h_v, g_v = self.in_v(x_svd_v, x_attr_v)
            gate_stats["mean_gate_u"] = float(g_u.detach().mean().item())
            gate_stats["mean_gate_v"] = float(g_v.detach().mean().item())
        else:
            h_u = self.in_ln_u(F.relu(self.in_proj_u(x_attr_u)))
            h_v = self.in_ln_v(F.relu(self.in_proj_v(x_attr_v)))

        for layer in self.layers:
            h_u, h_v = layer(h_u, h_v, a_sym, a_sym_t)

        c_u = F.softmax(self.head_u(h_u) / self.tau, dim=-1)
        c_v = F.softmax(self.head_v(h_v) / self.tau, dim=-1)
        return c_u, c_v, gate_stats

    @torch.no_grad()
    def predict_cold_start_u(self, x_attr_u: torch.Tensor) -> torch.Tensor:
        """Zero-edge inductive prediction for unseen U nodes from attributes alone."""
        self.eval()
        if self.use_gated_fusion:
            h_u, _ = self.in_u(None, x_attr_u)
        else:
            h_u = self.in_ln_u(F.relu(self.in_proj_u(x_attr_u)))
        # Pass through residual self-loop (zero neighbor messages)
        zeros_msg = torch.zeros_like(h_u)
        for layer in self.layers:
            upd_u = F.relu(layer.lin_u(torch.cat([h_u, zeros_msg], dim=-1)))
            h_u = layer.ln_u(h_u + upd_u)
        return F.softmax(self.head_u(h_u) / self.tau, dim=-1)


def compute_attr_bimod_loss_v2(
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
    """Scale-invariant sparse O(|E|*K) Bipartite Modularity + Normalized Collapse + Co-Cluster MI."""
    m_f = max(float(num_edges), 1.0)
    n_u, k = c_u.shape
    n_v = c_v.shape[0]

    a_cv = torch.sparse.mm(a_bin, c_v)
    intra = torch.sum(c_u * a_cv) / m_f
    s_u = c_u.T @ d_u
    s_v = c_v.T @ d_v
    q_bip_soft = intra - torch.dot(s_u / m_f, s_v / m_f)
    loss_bmod = -q_bip_soft

    # Scale-invariant collapse regularization normalized by (sqrt(K) - 1) -> [0, 1]
    sqrt_k = math.sqrt(float(k))
    norm_denom = max(sqrt_k - 1.0, 1e-6)
    col_u = ((sqrt_k / float(n_u)) * torch.norm(c_u.sum(dim=0), p=2) - 1.0) / norm_denom
    col_v = ((sqrt_k / float(n_v)) * torch.norm(c_v.sum(dim=0), p=2) - 1.0) / norm_denom
    loss_col_norm = 0.5 * (col_u + col_v)

    if float(beta) > 0.0:
        p_kl = (c_u.T @ a_cv) / m_f
        p_kl_safe = p_kl.clamp_min(0.0) + eps
        p_u = p_kl_safe.sum(dim=1, keepdim=True)
        p_v = p_kl_safe.sum(dim=0, keepdim=True)
        mi_val = torch.sum(p_kl_safe * torch.log(p_kl_safe / (p_u * p_v).clamp_min(eps)))
        loss_mi = -mi_val
    else:
        loss_mi = torch.tensor(0.0, device=c_u.device)

    total_loss = loss_bmod + float(alpha) * loss_col_norm + float(beta) * loss_mi
    parts = {
        "loss_total": float(total_loss.detach().item()),
        "q_bip_soft": float(q_bip_soft.detach().item()),
        "loss_col_norm": float(loss_col_norm.detach().item()),
        "loss_mi": float(loss_mi.detach().item()),
    }
    return total_loss, parts


def run_attr_bimodgnn_v2(
    graph: BipartiteGraphData,
    *,
    k: Optional[int] = None,
    seed: int = 42,
    epochs: int = 200,
    warmup_mi_epochs: int = 40,
    lr: float = 0.005,
    weight_decay: float = 1e-4,
    hidden_dim: int = 128,
    num_layers: int = 2,
    dropout: float = 0.3,
    tau: float = 1.0,
    alpha: float = 1.0,
    beta: float = 0.1,
    svd_drop_prob: float = 0.2,
    method_name: str = "attr_bimodgnn_v2",
    device: str | torch.device | None = "auto",
    eval_cache: dict[str, Any] | None = None,
    svd_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    return_model: bool = False,
) -> RunResult | tuple[RunResult, AttrBiModGNNv2, dict[str, Any]]:
    """Train Attr-BiModGNN-v2 end-to-end and return RunResult (optionally with trained model)."""
    validate_bipartite_graph(graph)
    k_int = resolve_default_k(graph, k)
    set_seed(seed)
    dev = resolve_device(device)

    sp = build_bipartite_sparse_tensors(graph.edge_index_uv, int(graph.num_u), int(graph.num_v), dev)
    a_bin, a_sym, a_sym_t = sp["a_bin"], sp["a_sym"], sp["a_sym_t"]
    d_u, d_v = sp["d_u"], sp["d_v"]
    m_edges = int(sp["num_edges"].item())

    raw_xu = graph.x_u.to(device=dev, dtype=torch.float32)
    raw_xv = graph.x_v.to(device=dev, dtype=torch.float32)
    has_text_attr = raw_xu.shape[1] >= 384 and raw_xv.shape[1] >= 384

    if has_text_attr:
        x_attr_u, mu_u = center_and_normalize_text_block(raw_xu, text_dim=384)
        x_attr_v, mu_v = center_and_normalize_text_block(raw_xv, text_dim=384)
        if svd_cache is not None:
            xu_svd_cpu, xv_svd_cpu = svd_cache
        else:
            xu_svd_cpu, xv_svd_cpu = compute_structural_svd_features(graph, n_components=128, seed=42)
        x_svd_u = xu_svd_cpu.to(device=dev, dtype=torch.float32)
        x_svd_v = xv_svd_cpu.to(device=dev, dtype=torch.float32)
    else:
        x_attr_u, x_attr_v = raw_xu, raw_xv
        mu_u, mu_v = None, None
        x_svd_u, x_svd_v = None, None

    reset_peak_vram(dev)
    model = AttrBiModGNNv2(
        svd_u_dim=int(x_svd_u.shape[1]) if x_svd_u is not None else 0,
        svd_v_dim=int(x_svd_v.shape[1]) if x_svd_v is not None else 0,
        attr_u_dim=int(x_attr_u.shape[1]),
        attr_v_dim=int(x_attr_v.shape[1]),
        k=k_int,
        use_gated_fusion=has_text_attr,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
        tau=tau,
        svd_drop_prob=svd_drop_prob,
    ).to(dev)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))

    n_epochs = max(int(epochs), 1)
    loss_history: list[dict[str, float]] = []
    last_gate_stats: dict[str, float] = {}

    with Timer(dev) as timer:
        model.train()
        for ep in range(n_epochs):
            optimizer.zero_grad(set_to_none=True)
            c_u, c_v, gstats = model(x_attr_u, x_attr_v, a_sym, a_sym_t, x_svd_u, x_svd_v)
            beta_eff = float(beta) if ep >= int(warmup_mi_epochs) else 0.0
            loss, parts = compute_attr_bimod_loss_v2(
                a_bin, d_u, d_v, c_u, c_v, float(m_edges), alpha=alpha, beta=beta_eff
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            last_gate_stats = gstats
            if ep == 0 or (ep + 1) % 20 == 0 or ep == n_epochs - 1:
                parts["epoch"] = float(ep + 1)
                loss_history.append(parts)

    peak_vram = get_peak_vram_mb(dev)
    total_sec = float(timer.elapsed_sec)

    model.eval()
    with torch.no_grad():
        c_u_t, c_v_t, eval_gate = model(x_attr_u, x_attr_v, a_sym, a_sym_t, x_svd_u, x_svd_v)
        c_u_np = c_u_t.detach().cpu().numpy().astype(np.float32)
        c_v_np = c_v_t.detach().cpu().numpy().astype(np.float32)

    pred_u = np.argmax(c_u_np, axis=1).astype(np.int64)
    pred_v = np.argmax(c_v_np, axis=1).astype(np.int64)
    metrics = evaluate_graph_partition(graph, pred_u, pred_v, eval_cache=eval_cache)
    metrics.update(eval_gate)

    res = RunResult(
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
        sec_per_epoch=float(total_sec / n_epochs),
        total_train_sec=total_sec,
        peak_vram_mb=peak_vram,
        device=str(dev),
        config={
            "k": k_int,
            "epochs": n_epochs,
            "warmup_mi_epochs": int(warmup_mi_epochs),
            "alpha": float(alpha),
            "beta": float(beta),
            "use_gated_fusion": has_text_attr,
            "svd_drop_prob": float(svd_drop_prob),
            "scale_invariant_col": True,
            "gate_stats": last_gate_stats,
            "loss_history": loss_history,
        },
    )
    if return_model:
        return res, model, {"mu_u": mu_u, "mu_v": mu_v, "x_attr_v": x_attr_v, "x_svd_v": x_svd_v}
    return res
