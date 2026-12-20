"""SHGP: Self-supervised Heterogeneous Graph Pre-training Based on Structural Clustering (Yang et al., NeurIPS 2022)."""

from __future__ import annotations

from typing import Any, Optional

import igraph as ig
import leidenalg as la
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data import BipartiteGraphData, validate_bipartite_graph
from src.models._torch_utils import (
    build_bipartite_sparse_tensors,
    build_scipy_adj,
    evaluate_graph_partition,
    kmeans_cluster_and_align,
    resolve_default_k,
)
from src.models.base import RunResult
from src.utils.env import Timer, get_peak_vram_mb, reset_peak_vram, resolve_device, set_seed


def _initial_structural_pseudo_labels(
    graph: BipartiteGraphData,
    k_target: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, int, str]:
    """Run bipartite LPA with power-law collapse guard (fallback to bounded Leiden if LPA collapses)."""
    n_u = int(graph.num_u)
    n_v = int(graph.num_v)
    edges = graph.edge_index_uv.detach().cpu().numpy().astype(np.int64, copy=False)
    bip_edges = np.column_stack([edges[0], edges[1] + n_u])
    g = ig.Graph(n=n_u + n_v, edges=bip_edges.tolist(), directed=False)

    # Attempt vanilla LPA first
    rng = np.random.default_rng(int(seed))
    init_labels = rng.permutation(n_u + n_v).tolist()
    # Use igraph community_label_propagation
    part = g.community_label_propagation()
    memb = np.asarray(part.membership, dtype=np.int64)
    uniq, counts = np.unique(memb, return_counts=True)
    max_share = float(counts.max() / len(memb)) if len(memb) > 0 else 1.0

    # Guard against power-law hub collapse (1 giant cluster > 90% or < 2 clusters or extreme fragmentation)
    if len(uniq) < 2 or max_share > 0.90 or len(uniq) > max(4 * k_target, 64):
        leiden_part = la.find_partition(
            g,
            la.RBConfigurationVertexPartition,
            resolution_parameter=1.0,
            seed=int(seed),
        )
        memb = np.asarray(leiden_part.membership, dtype=np.int64)
        uniq, counts = np.unique(memb, return_counts=True)
        # Keep top max_k clusters, map tiny tail clusters to nearest top cluster via modulo/bucket
        max_k = min(max(k_target * 2, 16), 48)
        if len(uniq) > max_k:
            top_ids = uniq[np.argsort(-counts)[:max_k]]
            remap = {int(cid): idx for idx, cid in enumerate(top_ids)}
            memb = np.array([remap.get(int(c), int(c) % max_k) for c in memb], dtype=np.int64)
        else:
            _, memb = np.unique(memb, return_inverse=True)
        init_mode = "leiden_collapse_guard"
    else:
        _, memb = np.unique(memb, return_inverse=True)
        init_mode = "lpa"

    k_pseudo = int(len(np.unique(memb)))
    return memb[:n_u].astype(np.int64), memb[n_u:].astype(np.int64), k_pseudo, init_mode


class AttHGNNLayer(nn.Module):
    """ie-HGCN-style attention-weighted heterogeneous aggregation layer for bipartite graphs."""

    def __init__(self, in_u: int, in_v: int, out_dim: int) -> None:
        super().__init__()
        self.proj_u_self = nn.Linear(in_u, out_dim)
        self.proj_v_to_u = nn.Linear(in_v, out_dim)
        self.proj_v_self = nn.Linear(in_v, out_dim)
        self.proj_u_to_v = nn.Linear(in_u, out_dim)

        # Learnable relation-level attention parameters (self vs cross-type)
        self.att_u_logits = nn.Parameter(torch.zeros(2))
        self.att_v_logits = nn.Parameter(torch.zeros(2))

    def get_attention_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        return F.softmax(self.att_u_logits, dim=0), F.softmax(self.att_v_logits, dim=0)

    def forward(
        self,
        h_u: torch.Tensor,
        h_v: torch.Tensor,
        a_row_uv: torch.Tensor,
        a_row_vu: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        beta_u, beta_v = self.get_attention_weights()
        u_self = self.proj_u_self(h_u)
        u_cross = torch.sparse.mm(a_row_uv, self.proj_v_to_u(h_v))
        out_u = F.elu(beta_u[0] * u_self + beta_u[1] * u_cross)

        v_self = self.proj_v_self(h_v)
        v_cross = torch.sparse.mm(a_row_vu, self.proj_u_to_v(h_u))
        out_v = F.elu(beta_v[0] * v_self + beta_v[1] * v_cross)
        return out_u, out_v


class SHGP(nn.Module):
    """2-layer Att-HGNN + shared Att-LPA pseudo-label propagation module."""

    def __init__(self, in_u: int, in_v: int, hidden_dim: int, k_pseudo: int) -> None:
        super().__init__()
        self.layer1 = AttHGNNLayer(in_u, in_v, hidden_dim)
        self.layer2 = AttHGNNLayer(hidden_dim, hidden_dim, hidden_dim)
        self.classifier = nn.Linear(hidden_dim, k_pseudo)

    def encode(
        self,
        x_u: torch.Tensor,
        x_v: torch.Tensor,
        a_row_uv: torch.Tensor,
        a_row_vu: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h_u, h_v = self.layer1(x_u, x_v, a_row_uv, a_row_vu)
        h_u = F.dropout(h_u, p=0.3, training=self.training)
        h_v = F.dropout(h_v, p=0.3, training=self.training)
        h_u, h_v = self.layer2(h_u, h_v, a_row_uv, a_row_vu)
        return h_u, h_v

    @torch.no_grad()
    def att_lpa_step(
        self,
        y_u_oh: torch.Tensor,
        y_v_oh: torch.Tensor,
        a_row_uv: torch.Tensor,
        a_row_vu: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One forward pass of Att-LPA sharing exact relation attention weights (Eq. 6)."""
        yu, yv = y_u_oh, y_v_oh
        k_p = yu.shape[1]
        for layer in (self.layer1, self.layer2):
            beta_u, beta_v = layer.get_attention_weights()
            yu_next = beta_u[0] * yu + beta_u[1] * torch.sparse.mm(a_row_uv, yv)
            yv_next = beta_v[0] * yv + beta_v[1] * torch.sparse.mm(a_row_vu, yu)
            yu = F.one_hot(yu_next.argmax(dim=-1), num_classes=k_p).to(dtype=torch.float32)
            yv = F.one_hot(yv_next.argmax(dim=-1), num_classes=k_p).to(dtype=torch.float32)
        return yu, yv


def run_shgp(
    graph: BipartiteGraphData,
    *,
    k: Optional[int] = None,
    seed: int = 42,
    epochs: int = 80,
    warmup_epochs: int = 15,
    lr: float = 0.005,
    hidden_dim: int = 128,
    device: str | torch.device | None = "auto",
    eval_cache: dict[str, Any] | None = None,
) -> RunResult:
    """Train SHGP (Att-HGNN + Att-LPA) and cluster learned embeddings via KMeans + Hungarian."""
    validate_bipartite_graph(graph)
    k_int = resolve_default_k(graph, k)
    set_seed(seed)
    dev = resolve_device(device)

    y_u0_np, y_v0_np, k_pseudo, init_mode = _initial_structural_pseudo_labels(graph, k_int, seed)
    sp = build_bipartite_sparse_tensors(graph.edge_index_uv, int(graph.num_u), int(graph.num_v), dev)
    a_row_uv = sp["a_row_uv"]
    a_row_vu = sp["a_row_vu"]

    x_u = graph.x_u.to(device=dev, dtype=torch.float32)
    x_v = graph.x_v.to(device=dev, dtype=torch.float32)
    y_u_oh = F.one_hot(torch.from_numpy(y_u0_np).to(dev), num_classes=k_pseudo).to(dtype=torch.float32)
    y_v_oh = F.one_hot(torch.from_numpy(y_v0_np).to(dev), num_classes=k_pseudo).to(dtype=torch.float32)

    reset_peak_vram(dev)
    model = SHGP(int(x_u.shape[1]), int(x_v.shape[1]), hidden_dim=hidden_dim, k_pseudo=k_pseudo).to(dev)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(lr), weight_decay=1e-4)

    n_epochs = max(int(epochs), 1)
    n_warmup = min(int(warmup_epochs), n_epochs)

    with Timer(dev) as timer:
        model.train()
        for ep in range(n_epochs):
            optimizer.zero_grad(set_to_none=True)
            h_u, h_v = model.encode(x_u, x_v, a_row_uv, a_row_vu)
            if ep >= n_warmup:
                y_u_oh, y_v_oh = model.att_lpa_step(y_u_oh, y_v_oh, a_row_uv, a_row_vu)
            logits_u = model.classifier(h_u)
            logits_v = model.classifier(h_v)
            loss = F.cross_entropy(logits_u, y_u_oh.argmax(dim=-1)) + F.cross_entropy(
                logits_v, y_v_oh.argmax(dim=-1)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

    peak_vram = get_peak_vram_mb(dev)
    total_sec = float(timer.elapsed_sec)
    sec_per_epoch = float(total_sec / n_epochs)

    model.eval()
    with torch.no_grad():
        h_u_f, h_v_f = model.encode(x_u, x_v, a_row_uv, a_row_vu)
        z_u_np = h_u_f.detach().cpu().numpy()
        z_v_np = h_v_f.detach().cpu().numpy()

    adj = build_scipy_adj(graph)
    pred_u, pred_v, align_mode = kmeans_cluster_and_align(z_u_np, z_v_np, adj, k=k_int, seed=seed)
    metrics = evaluate_graph_partition(graph, pred_u, pred_v, eval_cache=eval_cache)

    return RunResult(
        method="shgp",
        dataset=str(graph.name),
        seed=int(seed),
        k_u=int(len(np.unique(pred_u))),
        k_v=int(len(np.unique(pred_v))),
        pred_u=pred_u,
        pred_v=pred_v,
        metrics=metrics,
        sec_per_epoch=sec_per_epoch,
        total_train_sec=total_sec,
        peak_vram_mb=peak_vram,
        device=str(dev),
        config={
            "k": k_int,
            "k_pseudo_init": k_pseudo,
            "lpa_init_mode": init_mode,
            "epochs": n_epochs,
            "warmup_epochs": n_warmup,
            "lr": float(lr),
            "hidden_dim": int(hidden_dim),
            "align_mode": align_mode,
        },
    )


train_shgp = run_shgp
