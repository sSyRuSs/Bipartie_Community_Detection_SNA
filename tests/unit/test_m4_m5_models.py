"""Unit tests for M4/M5 models: sparse Q_bip exactness, gradients, guards."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.data import BipartiteGraphData
from src.eval.metrics import compute_q_bip_soft
from src.models._torch_utils import build_bipartite_sparse_tensors
from src.models.attr_bimodgnn import AttrBiModGNN, compute_attr_bimod_loss, run_attr_bimodgnn


def _make_toy_graph() -> BipartiteGraphData:
    edges = torch.tensor(
        [
            [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5],
            [0, 1, 0, 1, 1, 2, 3, 4, 3, 4, 4, 5],
        ],
        dtype=torch.long,
    )
    return BipartiteGraphData(
        name="toy_unit",
        num_u=6,
        num_v=6,
        edge_index_uv=edges,
        x_u=torch.randn((6, 12), dtype=torch.float32),
        x_v=torch.randn((6, 10), dtype=torch.float32),
        y_u=None,
        num_classes=None,
        coherence_u=None,
        coherence_v=None,
        metadata={},
    )


def test_sparse_q_bip_loss_matches_dense_formula_and_flows_gradients() -> None:
    g = _make_toy_graph()
    sp = build_bipartite_sparse_tensors(g.edge_index_uv, g.num_u, g.num_v, torch.device("cpu"))
    logits_u = torch.randn((g.num_u, 3), requires_grad=True)
    logits_v = torch.randn((g.num_v, 3), requires_grad=True)
    c_u = torch.softmax(logits_u, dim=-1)
    c_v = torch.softmax(logits_v, dim=-1)

    loss, parts = compute_attr_bimod_loss(
        sp["a_bin"], sp["d_u"], sp["d_v"], c_u, c_v, float(sp["num_edges"].item()), alpha=1.0, beta=0.1
    )
    ref_q = compute_q_bip_soft(g.edge_index_uv, c_u.detach().numpy(), c_v.detach().numpy(), g.num_u, g.num_v)
    assert np.isclose(parts["q_bip_soft"], ref_q, atol=1e-5)

    loss.backward()
    assert logits_u.grad is not None and torch.all(torch.isfinite(logits_u.grad))
    assert logits_v.grad is not None and torch.all(torch.isfinite(logits_v.grad))
    assert float(logits_u.grad.abs().sum()) > 0.0


def test_attr_bimodgnn_guards_k_and_tau() -> None:
    g = _make_toy_graph()
    with pytest.raises(ValueError):
        run_attr_bimodgnn(g, k=1, epochs=2, device="cpu")
    with pytest.raises(ValueError):
        run_attr_bimodgnn(g, k=2, tau=0.0, epochs=2, device="cpu")
    with pytest.raises(ValueError):
        AttrBiModGNN(12, 10, k=2, tau=-0.5)
