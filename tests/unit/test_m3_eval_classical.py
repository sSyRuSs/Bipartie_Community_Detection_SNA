"""Unit tests for Milestone M3 evaluation metrics, stats, and classical baselines."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from src.data import BipartiteGraphData, load_bipartite_graph
from src.eval import (
    compute_labeled_metrics,
    compute_q_bip,
    compute_q_bip_soft,
    compute_semantic_coherence,
    compute_stability,
    compute_structural_metrics,
    compute_tfidf_coherence,
    compute_topic_npmi,
    evaluate_partition,
    paired_significance_test,
    summarize_method_runs,
)
from src.models import RunResult, run_classical_baseline, save_run_outputs
from src.utils.io import load_json, save_json


def test_q_bip_and_soft_parity_and_overflow_guard() -> None:
    edges = np.array([[0, 0, 1, 1, 2, 2, 3, 3, 0], [0, 1, 0, 1, 2, 3, 2, 3, 2]], dtype=np.int64)
    pu = np.array([0, 0, 1, 1], dtype=np.int64)
    pv = np.array([0, 0, 1, 1], dtype=np.int64)
    q_hard = compute_q_bip(edges, pu, pv, num_u=4, num_v=4)

    c_u = np.eye(2, dtype=np.float64)[pu]
    c_v = np.eye(2, dtype=np.float64)[pv]
    q_soft = compute_q_bip_soft(edges, c_u, c_v, num_u=4, num_v=4)
    assert math.isclose(q_hard, q_soft, abs_tol=1e-12)

    # Large M=186200 (> sqrt(2^31 - 1)) overflow guard check
    m_large = 186_200
    rng = np.random.default_rng(7)
    u_large = rng.integers(0, 21555, size=m_large, dtype=np.int64)
    v_large = rng.integers(0, 36762, size=m_large, dtype=np.int64)
    edges_large = np.vstack([u_large, v_large])
    pu_large = rng.integers(0, 16, size=21555, dtype=np.int64)
    pv_large = rng.integers(0, 16, size=36762, dtype=np.int64)
    q_large = compute_q_bip(edges_large, pu_large, pv_large, num_u=21555, num_v=36762)
    assert math.isfinite(q_large)
    assert -1.0 <= q_large <= 1.0


def test_structural_metrics_edge_cases() -> None:
    with pytest.raises(ValueError):
        compute_q_bip(np.zeros((2, 0), dtype=np.int64), np.array([0, 1]), np.array([0, 1]), 2, 2)

    edges = np.array([[0, 0, 1, 2, 3], [0, 1, 1, 2, 3]], dtype=np.int64)
    with pytest.raises(ValueError):
        compute_structural_metrics(edges, np.array([0, 1, 0]), np.array([0, 1, 0, 1]), num_u=4, num_v=4)

    s_k1 = compute_structural_metrics(edges, np.zeros(4, dtype=np.int64), np.zeros(4, dtype=np.int64), 4, 4)
    assert math.isclose(s_k1["q_bip"], 0.0, abs_tol=1e-12)
    assert math.isclose(s_k1["intra_edge_ratio"], 1.0, abs_tol=1e-12)
    assert math.isclose(s_k1["conductance"], 0.0, abs_tol=1e-12)


def test_semantic_coherence_guards_and_disjoint_uv_collapse() -> None:
    cu = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]], dtype=np.float32)
    cv = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

    # Disjoint cluster IDs between U and V -> coh_uv must cleanly return 0.0
    res_disjoint = compute_semantic_coherence(
        cu, cv, np.array([0, 0, 1, 1]), np.array([2, 3])
    )
    assert math.isclose(res_disjoint["coh_uv"], 0.0, abs_tol=1e-12)
    assert math.isfinite(res_disjoint["semantic_coherence"])

    with pytest.raises(ValueError):
        compute_semantic_coherence(
            cu, cv, np.array([0, 0, 1, 1]), np.array([0, 1]), coherence_encoder="all-MiniLM-L6-v2"
        )

    cu_nan = cu.copy()
    cu_nan[0, 0] = np.nan
    with pytest.raises(ValueError):
        compute_semantic_coherence(cu_nan, cv, np.array([0, 0, 1, 1]), np.array([0, 1]))


def test_tfidf_and_topic_npmi_on_real_cached_graphs() -> None:
    wis = load_bipartite_graph("wisconsin")
    assert compute_tfidf_coherence(np.zeros(wis.num_u, dtype=np.int64), graph=wis) is None
    rng = np.random.default_rng(42)
    pv_wis = rng.integers(0, 5, size=wis.num_v, dtype=np.int64)
    npmi_wis = compute_topic_npmi(wis.edge_index_uv, pv_wis, num_u=wis.num_u, num_v=wis.num_v)
    assert math.isfinite(npmi_wis) and -1.0 <= npmi_wis <= 1.0

    core = load_bipartite_graph("github_core")
    pu_core = rng.integers(0, 16, size=core.num_u, dtype=np.int64)
    tfidf_core = compute_tfidf_coherence(pu_core, graph=core)
    assert tfidf_core is not None and math.isfinite(tfidf_core)


def test_labeled_metrics_stability_and_stats_json_safe(tmp_path: Path) -> None:
    y_17 = np.repeat(np.arange(17), 3)
    for k_pred in (1, 17, 40):
        pred = np.arange(len(y_17)) % k_pred
        res = compute_labeled_metrics(y_17, pred)
        assert 0.0 <= res["nmi"] <= 1.0
        assert -1.0 <= res["ari"] <= 1.0
        assert 0.0 <= res["macro_f1"] <= 1.0

    stab = compute_stability([y_17, y_17, (y_17 + 1) % 17])
    assert 0.0 <= stab["stability_nmi"] <= 1.0

    identical = np.array([0.5, 0.5, 0.5, 0.5, 0.5])
    const_diff_a = np.array([0.6, 0.6, 0.6, 0.6, 0.6])
    normal_a = np.array([0.51, 0.53, 0.52, 0.54, 0.55])
    normal_b = np.array([0.41, 0.42, 0.40, 0.43, 0.41])

    p_same = paired_significance_test(identical, identical)
    assert p_same["p_ttest"] == 1.0 and p_same["p_wilcoxon"] == 1.0

    p_const = paired_significance_test(const_diff_a, identical)
    assert p_const["p_ttest"] == 0.0 and math.isfinite(p_const["p_wilcoxon"])

    p_norm = paired_significance_test(normal_a, normal_b)
    assert 0.0 <= p_norm["p_ttest"] <= 1.0 and 0.0 <= p_norm["p_wilcoxon"] <= 1.0

    out_json = save_json({"same": p_same, "const": p_const, "norm": p_norm}, tmp_path / "stats.json")
    loaded = load_json(out_json)
    assert loaded["same"]["p_wilcoxon"] == 1.0


def test_classical_baselines_contract_disconnected_and_wisconsin(tmp_path: Path) -> None:
    two_comp = BipartiteGraphData(
        name="two_comp",
        num_u=6,
        num_v=6,
        edge_index_uv=torch.tensor(
            [[0, 0, 1, 1, 2, 3, 3, 4, 4, 5], [0, 1, 0, 1, 2, 3, 4, 3, 4, 5]],
            dtype=torch.long,
        ),
        x_u=torch.ones((6, 4), dtype=torch.float32),
        x_v=torch.ones((6, 4), dtype=torch.float32),
    )
    for method in ("proj_louvain", "proj_leiden", "spectral_coclus", "bimod"):
        with pytest.raises(ValueError):
            run_classical_baseline(two_comp, method=method, k=1, seed=42)
        res = run_classical_baseline(two_comp, method=method, k=2, seed=42)
        assert res.pred_u.shape == (6,) and res.pred_v.shape == (6,)
        assert res.peak_vram_mb == 0.0
        assert res.sec_per_epoch is None
        assert len(set(res.pred_u.tolist()) & set(res.pred_v.tolist())) >= 1
        assert "tfidf_coh_u" not in res.metrics

    # Wisconsin 77 zero-degree columns guard on spectral_coclus + save_run_outputs + summary
    wis = load_bipartite_graph("wisconsin")
    runs = []
    for seed in (42, 43):
        r = run_classical_baseline(wis, method="spectral_coclus", seed=seed)
        assert 2 <= r.k_u <= 5
        assert math.isfinite(r.metrics["q_bip"])
        assert math.isfinite(r.metrics["nmi"])
        assert "tfidf_coh_u" not in r.metrics
        save_run_outputs(r, tmp_path)
        runs.append(r)

    summary = summarize_method_runs(runs, group="classical")
    assert summary["n_seeds"] == 2
    assert summary["sec_per_epoch_mean"] is None
    assert summary["peak_vram_mb_max"] == 0.0
