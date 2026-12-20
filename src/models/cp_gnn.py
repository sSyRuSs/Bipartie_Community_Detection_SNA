"""CP-GNN: Context Path-based Graph Neural Network in pure PyTorch (Luo et al., CIKM 2021)."""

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
    kmeans_cluster_and_align,
    resolve_default_k,
)
from src.models.base import RunResult
from src.utils.env import Timer, get_peak_vram_mb, reset_peak_vram, resolve_device, set_seed


class CPGNN(nn.Module):
    """Pure-PyTorch CP-GNN for bipartite graphs (U = primary, V = auxiliary)."""

    def __init__(
        self,
        num_u: int,
        hidden_dim: int = 128,
        num_heads: int = 4,
        max_k_path: int = 2,
        node_dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.num_u = int(num_u)
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.max_k_path = int(max_k_path)
        self.node_dropout = float(node_dropout)

        # Primary node embeddings Z_U (learned end-to-end, random init per CP-GNN §4.2.1)
        self.z_u = nn.Parameter(torch.empty(num_u, hidden_dim))
        nn.init.xavier_uniform_(self.z_u)

        # Eq. (6): Non-linear Embedding Transformation Z_V = ReLU(A_VU Z_U W + B)
        self.trans_uv = nn.Linear(hidden_dim, hidden_dim)

        # Relation Attention Q/K projections over graph summary vectors (Eq. 8)
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)

        # Context Path Aggregation + GRU to alleviate over-smoothing (Eqs. 9-10)
        self.agg_u = nn.Linear(hidden_dim, hidden_dim)
        self.agg_v = nn.Linear(hidden_dim, hidden_dim)
        self.gru_u = nn.GRUCell(hidden_dim, hidden_dim)

        # Context Path Length Attention weights alpha_k in (0, 1] (Eq. 5)
        self.length_logits = nn.Parameter(torch.zeros(max_k_path))

    def transform_auxiliary(self, a_row_vu: torch.Tensor) -> torch.Tensor:
        """Compute Z_V = ReLU(A_VU Z_U W + B) per Eq. (6)."""
        return F.relu(self.trans_uv(torch.sparse.mm(a_row_vu, self.z_u)))

    def _relation_attention(self, c_u: torch.Tensor, c_v: torch.Tensor) -> torch.Tensor:
        if self.training and self.node_dropout > 0.0:
            mask_u = (torch.rand(c_u.shape[0], device=c_u.device) > self.node_dropout).float().unsqueeze(-1)
            mask_v = (torch.rand(c_v.shape[0], device=c_v.device) > self.node_dropout).float().unsqueeze(-1)
            h_u = (c_u * mask_u).sum(dim=0) / mask_u.sum().clamp_min(1.0)
            h_v = (c_v * mask_v).sum(dim=0) / mask_v.sum().clamp_min(1.0)
        else:
            h_u = c_u.mean(dim=0)
            h_v = c_v.mean(dim=0)
        q_u = self.q_proj(h_u)
        k_v = self.k_proj(h_v)
        scale = float(self.hidden_dim) ** -0.5
        score = torch.dot(q_u, k_v) * scale
        return torch.sigmoid(score)

    def forward_context_vectors(
        self,
        a_row_uv: torch.Tensor,
        a_row_vu: torch.Tensor,
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        """Compute k-length context information vectors C_U^(1..K) and Z_V."""
        c_u = self.z_u
        c_v = self.transform_auxiliary(a_row_vu)
        contexts: list[torch.Tensor] = []

        for _ in range(self.max_k_path):
            att = self._relation_attention(c_u, c_v)
            # 1-hop U -> V -> U context step
            msg_v = F.relu(self.agg_v(att * torch.sparse.mm(a_row_vu, c_u)))
            msg_u = F.relu(self.agg_u(att * torch.sparse.mm(a_row_uv, msg_v)))
            c_u = self.gru_u(msg_u, c_u)
            c_v = msg_v
            contexts.append(c_u)

        return contexts, self.transform_auxiliary(a_row_vu)


def _sample_two_hop_u_pairs(
    adj_csr: Any,
    n_samples: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast 2-hop random walk u -> v -> u' sampling for bipartite context neighbors."""
    n_u, n_v = adj_csr.shape
    adj_csc = adj_csr.tocsc()
    indptr_u, indices_u = adj_csr.indptr, adj_csr.indices
    indptr_v, indices_v = adj_csc.indptr, adj_csc.indices

    deg_u = np.diff(indptr_u)
    valid_u = np.nonzero(deg_u > 0)[0]
    if len(valid_u) == 0:
        u = np.arange(min(n_samples, n_u), dtype=np.int64)
        return u, u

    u_src = rng.choice(valid_u, size=n_samples, replace=True)
    # Pick random v neighbor for each u
    u_starts = indptr_u[u_src]
    u_lens = deg_u[u_src]
    v_mid = indices_u[u_starts + (rng.random(n_samples) * u_lens).astype(np.int64)]

    # Pick random u' neighbor for each v
    v_starts = indptr_v[v_mid]
    v_lens = np.diff(indptr_v)[v_mid]
    u_dst = indices_v[v_starts + (rng.random(n_samples) * v_lens).astype(np.int64)]
    return u_src.astype(np.int64), u_dst.astype(np.int64)


def run_cp_gnn(
    graph: BipartiteGraphData,
    *,
    k: Optional[int] = None,
    seed: int = 42,
    epochs: int = 80,
    lr: float = 0.01,
    hidden_dim: int = 128,
    batch_pairs: int = 4096,
    neg_samples: int = 3,
    device: str | torch.device | None = "auto",
    eval_cache: dict[str, Any] | None = None,
) -> RunResult:
    """Train pure-PyTorch CP-GNN and assign U & V clusters via KMeans + Hungarian matching."""
    validate_bipartite_graph(graph)
    k_int = resolve_default_k(graph, k)
    set_seed(seed)
    dev = resolve_device(device)

    sp = build_bipartite_sparse_tensors(graph.edge_index_uv, int(graph.num_u), int(graph.num_v), dev)
    a_row_uv = sp["a_row_uv"]
    a_row_vu = sp["a_row_vu"]
    adj = build_scipy_adj(graph)
    rng = np.random.default_rng(int(seed))

    reset_peak_vram(dev)
    model = CPGNN(int(graph.num_u), hidden_dim=hidden_dim, num_heads=4, max_k_path=2, node_dropout=0.3).to(dev)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(lr), weight_decay=1e-4)

    n_epochs = max(int(epochs), 1)
    n_pairs = min(int(batch_pairs), max(int(graph.num_u) * 2, 256))

    with Timer(dev) as timer:
        model.train()
        for _ in range(n_epochs):
            optimizer.zero_grad(set_to_none=True)
            contexts, _ = model.forward_context_vectors(a_row_uv, a_row_vu)
            alphas = torch.sigmoid(model.length_logits).clamp_min(1e-4)

            u_pos_np, v_pos_np = _sample_two_hop_u_pairs(adj, n_pairs, rng)
            u_pos = torch.from_numpy(u_pos_np).to(dev)
            u_nbr = torch.from_numpy(v_pos_np).to(dev)
            u_neg = torch.randint(0, int(graph.num_u), (n_pairs, int(neg_samples)), device=dev)

            total_loss = torch.tensor(0.0, device=dev)
            z = model.z_u
            for idx_k, c_k in enumerate(contexts):
                # Eq. (3): phi(z_i, c_i, c_j, z_j) = sigmoid((z_i * c_i)^T (z_j * c_j))
                zc = z * c_k
                pos_dot = (zc[u_pos] * zc[u_nbr]).sum(dim=-1)
                neg_dot = (zc[u_pos].unsqueeze(1) * zc[u_neg]).sum(dim=-1)
                loss_k = F.softplus(-pos_dot).mean() + F.softplus(neg_dot).mean()
                total_loss = total_loss + alphas[idx_k] * loss_k - 0.1 * torch.log(alphas[idx_k])

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

    peak_vram = get_peak_vram_mb(dev)
    total_sec = float(timer.elapsed_sec)
    sec_per_epoch = float(total_sec / n_epochs)

    model.eval()
    with torch.no_grad():
        z_u_np = model.z_u.detach().cpu().numpy()
        z_v_np = model.transform_auxiliary(a_row_vu).detach().cpu().numpy()

    # Guard against ReLU zero-rows in z_v before L2-norm KMeans
    zero_mask = np.linalg.norm(z_v_np, axis=1) < 1e-8
    if np.any(zero_mask):
        z_v_np = z_v_np.copy()
        z_v_np[zero_mask] = 1e-4

    pred_u, pred_v, align_mode = kmeans_cluster_and_align(z_u_np, z_v_np, adj, k=k_int, seed=seed)
    metrics = evaluate_graph_partition(graph, pred_u, pred_v, eval_cache=eval_cache)

    return RunResult(
        method="cp_gnn",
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
            "epochs": n_epochs,
            "lr": float(lr),
            "hidden_dim": int(hidden_dim),
            "max_k_path": 2,
            "batch_pairs": int(n_pairs),
            "neg_samples": int(neg_samples),
            "align_mode": align_mode,
        },
    )


train_cp_gnn = run_cp_gnn
