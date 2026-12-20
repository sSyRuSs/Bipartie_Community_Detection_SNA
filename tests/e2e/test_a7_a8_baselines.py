"""E2E tests for Area A7 (Classical Baselines) and Area A8 (Deep Baselines: COIN, SHGP, CP-GNN)."""

from __future__ import annotations

import builtins
import math
import sys

import numpy as np
import pytest
import torch

from tests.e2e.conftest import (
    BENCHMARK_DATASETS,
    BENCHMARK_SPECS,
    DATASETS,
    GITHUB_DATASETS,
    METHOD_GROUPS,
    SEEDS,
    assert_all_finite_json,
    call_public_fn_flex,
    import_first_public_symbol,
    load_assignments_from_run_json,
    load_json_or_fail,
    require_path,
    run_seed_json_path,
    run_summary_json_path,
    to_numpy,
    verify_summary_matches_raw_seeds,
)


def _check_run_result_schema(data: dict, expected_method: str, expected_ds: str, expected_seed: int) -> None:
    for req_key in (
        "method",
        "dataset",
        "seed",
        "k_u",
        "k_v",
        "metrics",
        "total_train_sec",
        "peak_vram_mb",
        "device",
        "config",
    ):
        assert req_key in data, f"Missing {req_key!r} in {expected_method}/{expected_ds}/seed{expected_seed}"
    assert data["seed"] == expected_seed
    assert data["dataset"] == expected_ds
    assert float(data["total_train_sec"]) >= 0.0
    assert float(data["peak_vram_mb"]) >= 0.0
    assert_all_finite_json(data, f"{expected_method}/{expected_ds}/seed{expected_seed}")

    metrics = data["metrics"]
    for mk in ("q_bip", "intra_edge_ratio", "conductance"):
        assert mk in metrics and math.isfinite(float(metrics[mk]))
    assert -1.0 <= float(metrics["q_bip"]) <= 1.0
    assert 0.0 <= float(metrics["intra_edge_ratio"]) <= 1.0
    assert 0.0 <= float(metrics["conductance"]) <= 1.0
    if expected_ds in GITHUB_DATASETS:
        assert "semantic_coherence" in metrics and -1.0 <= float(metrics["semantic_coherence"]) <= 1.0
    else:
        for mk in ("nmi", "ari", "macro_f1"):
            assert mk in metrics and math.isfinite(float(metrics[mk]))
        assert 0.0 <= float(metrics["nmi"]) <= 1.0
        assert -1.0 <= float(metrics["ari"]) <= 1.0
        assert 0.0 <= float(metrics["macro_f1"]) <= 1.0


def _verify_summary_matches_raw_seeds(group: str, dataset: str, method: str, milestone: str) -> dict:
    return verify_summary_matches_raw_seeds(group, dataset, method, milestone)


# =============================================================================
# Area A7 — Classical Baselines (Tier 1: 5, Tier 2: 5)
# =============================================================================


@pytest.mark.milestone_m3
@pytest.mark.tier1
@pytest.mark.area_a7
def test_classical_outputs_exist_all_datasets_5seeds() -> None:
    """T1-A7-01: All 4 classical methods x 5 datasets x 5 seeds (100 JSONs + 20 summaries) exist."""
    for ds in DATASETS:
        for method in METHOD_GROUPS["classical"]:
            require_path(run_summary_json_path("classical", ds, method), "M3")
            for seed in SEEDS:
                require_path(run_seed_json_path("classical", ds, method, seed), "M3")


@pytest.mark.milestone_m3
@pytest.mark.tier1
@pytest.mark.area_a7
def test_classical_run_result_schema_valid() -> None:
    """T1-A7-02: Every classical RunResult JSON passes schema, metric bounds, and finiteness checks."""
    for ds in DATASETS:
        for method in METHOD_GROUPS["classical"]:
            for seed in SEEDS:
                data = load_json_or_fail(run_seed_json_path("classical", ds, method, seed), "M3")
                _check_run_result_schema(data, method, ds, seed)


@pytest.mark.milestone_m3
@pytest.mark.tier1
@pytest.mark.area_a7
@pytest.mark.anti_cheat
def test_classical_summary_jsons_match_seeds() -> None:
    """T1-A7-03: All 20 classical summary JSONs match exact recomputed mean/std from 5 seed JSONs."""
    for ds in DATASETS:
        for method in METHOD_GROUPS["classical"]:
            _verify_summary_matches_raw_seeds("classical", ds, method, "M3")


@pytest.mark.milestone_m3
@pytest.mark.tier1
@pytest.mark.area_a7
def test_classical_bimod_positive_modularity_github() -> None:
    """T1-A7-04: Bipartite-Louvain / BiMod achieves positive Q_bip > 0.1 and >= 2 clusters on GitHub."""
    for ds in GITHUB_DATASETS:
        for seed in SEEDS:
            data = load_json_or_fail(run_seed_json_path("classical", ds, "bimod", seed), "M3")
            assert float(data["metrics"]["q_bip"]) > 0.1
            assert int(data["k_u"]) >= 2 and int(data["k_v"]) >= 2
            assert 0.0 < float(data["metrics"]["intra_edge_ratio"]) <= 1.0


@pytest.mark.milestone_m3
@pytest.mark.tier1
@pytest.mark.area_a7
def test_classical_labeled_benchmarks_have_nmi_ari_f1() -> None:
    """T1-A7-05: Classical baselines log NMI, ARI, Macro-F1 on WebKB/Wisconsin/IMDB."""
    for ds in BENCHMARK_DATASETS:
        exp_c = BENCHMARK_SPECS[ds][3]
        for method in METHOD_GROUPS["classical"]:
            for seed in SEEDS:
                data = load_json_or_fail(run_seed_json_path("classical", ds, method, seed), "M3")
                for mk in ("nmi", "ari", "macro_f1"):
                    assert mk in data["metrics"] and math.isfinite(float(data["metrics"][mk]))
                if method == "spectral_coclus":
                    assert int(data["k_u"]) <= exp_c and int(data["k_u"]) >= 2


@pytest.mark.milestone_m3
@pytest.mark.tier2
@pytest.mark.area_a7
def test_classical_k_lt_2_raises_value_error() -> None:
    """T2-A7-01: Classical co-clustering entrypoint rejects k < 2 with ValueError."""
    bdata_cls = import_first_public_symbol(
        ("src.data", "src.data.github_loader", "src.data.benchmarks", "src.data.schema"),
        ("BipartiteGraphData",),
        "M3",
    )
    fn = import_first_public_symbol(
        ("src.models.classical", "src.models"),
        ("run_spectral_coclus", "run_classical_baseline", "run_bimod"),
        "M3",
    )
    g = bdata_cls(
        name="toy_k1",
        num_u=4,
        num_v=4,
        edge_index_uv=torch.tensor([[0, 0, 1, 2, 3], [0, 1, 1, 2, 3]], dtype=torch.long),
        x_u=torch.ones((4, 4), dtype=torch.float32),
        x_v=torch.ones((4, 4), dtype=torch.float32),
        y_u=None,
        num_classes=None,
        coherence_u=None,
        coherence_v=None,
        metadata={},
    )
    with pytest.raises(ValueError):
        call_public_fn_flex(
            fn,
            required_arg_groups=[("k", "n_clusters", "num_clusters")],
            graph=g,
            data=g,
            method="spectral_coclus",
            k=1,
            n_clusters=1,
            num_clusters=1,
            seed=42,
        )


@pytest.mark.milestone_m3
@pytest.mark.tier2
@pytest.mark.area_a7
def test_classical_disconnected_two_component_graph() -> None:
    """T2-A7-02: Classical baselines handle a disconnected 2-component bipartite graph without crashing."""
    bdata_cls = import_first_public_symbol(
        ("src.data", "src.data.github_loader", "src.data.benchmarks", "src.data.schema"),
        ("BipartiteGraphData",),
        "M3",
    )
    runner = import_first_public_symbol(
        ("src.models.classical", "src.models"),
        ("run_classical_baseline", "run_bimod", "run_spectral_coclus"),
        "M3",
    )
    g = bdata_cls(
        name="two_comp",
        num_u=6,
        num_v=6,
        edge_index_uv=torch.tensor(
            [[0, 0, 1, 1, 2, 3, 3, 4, 4, 5], [0, 1, 0, 1, 2, 3, 4, 3, 4, 5]],
            dtype=torch.long,
        ),
        x_u=torch.randn((6, 4), dtype=torch.float32),
        x_v=torch.randn((6, 4), dtype=torch.float32),
        y_u=None,
        num_classes=None,
        coherence_u=None,
        coherence_v=None,
        metadata={},
    )
    res = call_public_fn_flex(runner, graph=g, data=g, method="bimod", k=2, n_clusters=2, num_clusters=2, seed=42)
    pu = to_numpy(res.pred_u if hasattr(res, "pred_u") else res["pred_u"])
    pv = to_numpy(res.pred_v if hasattr(res, "pred_v") else res["pred_v"])
    assert pu.shape == (6,) and pv.shape == (6,)


@pytest.mark.milestone_m3
@pytest.mark.tier2
@pytest.mark.area_a7
def test_classical_projection_hub_topic_no_nan_weights() -> None:
    """T2-A7-03: Star-like hub topic graph in projection baselines produces finite metrics and zero NaN."""
    for ds in GITHUB_DATASETS:
        for method in ("proj_louvain", "proj_leiden"):
            data = load_json_or_fail(run_seed_json_path("classical", ds, method, 42), "M3")
            assert_all_finite_json(data, f"{method}/{ds}")
            assert int(data["k_u"]) >= 2 and int(data["k_v"]) >= 2


@pytest.mark.milestone_m3
@pytest.mark.tier2
@pytest.mark.area_a7
def test_classical_hard_pred_dtypes_and_bounds() -> None:
    """T2-A7-04: Classical predictions have exact node lengths, integer dtypes, shared IDs, and 0.0 VRAM."""
    expected_shapes = {
        "github_core": (21555, 4584),
        "github_full": (21555, 36762),
        "webkb": (4199, 1000),
        "wisconsin": (265, 1703),
        "imdb": (617, 1878),
    }
    for ds, (exp_u, exp_v) in expected_shapes.items():
        for method in METHOD_GROUPS["classical"]:
            jpath = run_seed_json_path("classical", ds, method, 42)
            data = load_json_or_fail(jpath, "M3")
            assert float(data["peak_vram_mb"]) == 0.0
            pu, pv = load_assignments_from_run_json(data, jpath, "M3")
            assert pu.shape == (exp_u,) and pv.shape == (exp_v,)
            assert np.issubdtype(pu.dtype, np.integer) and np.issubdtype(pv.dtype, np.integer)
            assert len(set(pu.tolist()) & set(pv.tolist())) >= 1


@pytest.mark.milestone_m3
@pytest.mark.tier2
@pytest.mark.area_a7
def test_classical_summary_std_and_5seed_completeness() -> None:
    """T2-A7-05: Classical summaries report 5 seeds, non-negative std, and pairwise stability."""
    for ds in DATASETS:
        for method in METHOD_GROUPS["classical"]:
            summary = load_json_or_fail(run_summary_json_path("classical", ds, method), "M3")
            assert summary["n_seeds"] == 5 and list(summary["seeds"]) == list(SEEDS)
            for val in summary["metrics_std"].values():
                assert float(val) >= 0.0
            assert 0.0 <= float(summary["stability_nmi"]) <= 1.0
            assert -1.0 <= float(summary["stability_ari"]) <= 1.0


# =============================================================================
# Area A8 — Deep Baselines: COIN, SHGP, CP-GNN (Tier 1: 5, Tier 2: 5)
# =============================================================================


@pytest.mark.milestone_m4
@pytest.mark.tier1
@pytest.mark.area_a8
def test_deep_baselines_outputs_exist_all_datasets_5seeds() -> None:
    """T1-A8-01: COIN, SHGP, CP-GNN x 5 datasets x 5 seeds (75 seed JSONs + 15 summaries) exist."""
    for ds in DATASETS:
        for method in METHOD_GROUPS["deep_baselines"]:
            require_path(run_summary_json_path("deep_baselines", ds, method), "M4")
            for seed in SEEDS:
                jpath = run_seed_json_path("deep_baselines", ds, method, seed)
                data = load_json_or_fail(jpath, "M4")
                _check_run_result_schema(data, method, ds, seed)


@pytest.mark.milestone_m4
@pytest.mark.tier1
@pytest.mark.area_a8
def test_coin_soft_coclustering_contract() -> None:
    """T1-A8-02: COIN produces k_u >= 2, k_v >= 2, sec_per_epoch > 0, and valid NMI on benchmarks."""
    for ds in DATASETS:
        for seed in SEEDS:
            data = load_json_or_fail(run_seed_json_path("deep_baselines", ds, "coin", seed), "M4")
            assert int(data["k_u"]) >= 2 and int(data["k_v"]) >= 2
            assert float(data["sec_per_epoch"]) > 0.0
            assert float(data["total_train_sec"]) > 0.0
            if ds in BENCHMARK_DATASETS:
                assert float(data["metrics"]["nmi"]) > 0.0


@pytest.mark.milestone_m4
@pytest.mark.tier1
@pytest.mark.area_a8
def test_shgp_outputs_and_telemetry_valid() -> None:
    """T1-A8-03: SHGP produces finite metrics, sec_per_epoch > 0, and bounded Peak VRAM across all 5 datasets."""
    for ds in DATASETS:
        for seed in SEEDS:
            data = load_json_or_fail(run_seed_json_path("deep_baselines", ds, "shgp", seed), "M4")
            assert float(data["sec_per_epoch"]) > 0.0
            assert 0.0 <= float(data["peak_vram_mb"]) < 16384.0
            assert_all_finite_json(data, f"shgp/{ds}/seed{seed}")


@pytest.mark.milestone_m4
@pytest.mark.tier1
@pytest.mark.area_a8
def test_cpgnn_outputs_with_v_assignment() -> None:
    """T1-A8-04: CP-GNN assigns both U and V clusters in shared space for full bipartite Q_bip evaluation."""
    for ds in DATASETS:
        jpath = run_seed_json_path("deep_baselines", ds, "cp_gnn", 42)
        data = load_json_or_fail(jpath, "M4")
        pu, pv = load_assignments_from_run_json(data, jpath, "M4")
        assert int(data["k_u"]) >= 2 and int(data["k_v"]) >= 2
        assert len(set(pu.tolist()) & set(pv.tolist())) >= 1
        assert math.isfinite(float(data["metrics"]["q_bip"]))
        assert math.isfinite(float(data["metrics"]["conductance"]))


@pytest.mark.milestone_m4
@pytest.mark.tier1
@pytest.mark.area_a8
@pytest.mark.anti_cheat
def test_deep_baselines_summary_stats_valid() -> None:
    """T1-A8-05: All 15 deep baseline summaries match exact recomputed mean/std and record 5-seed stability."""
    for ds in DATASETS:
        for method in METHOD_GROUPS["deep_baselines"]:
            summary = _verify_summary_matches_raw_seeds("deep_baselines", ds, method, "M4")
            assert "stability_ari" in summary and "stability_nmi" in summary


@pytest.mark.milestone_m4
@pytest.mark.tier2
@pytest.mark.area_a8
def test_cpgnn_v_assignment_not_missing_or_constant() -> None:
    """T2-A8-01: CP-GNN V-side assignment is never unpopulated or collapsed to 1 cluster across 5 seeds."""
    for ds in DATASETS:
        for seed in SEEDS:
            jpath = run_seed_json_path("deep_baselines", ds, "cp_gnn", seed)
            data = load_json_or_fail(jpath, "M4")
            _, pv = load_assignments_from_run_json(data, jpath, "M4")
            assert len(np.unique(pv)) >= 2, f"CP-GNN collapsed V-side to 1 cluster on {ds} seed {seed}"


@pytest.mark.milestone_m4
@pytest.mark.tier2
@pytest.mark.area_a8
def test_shgp_power_law_lpa_collapse_guarded() -> None:
    """T2-A8-02: SHGP handles power-law GitHub Core/Full LPA initialization without NaN or K=1 collapse."""
    for ds in GITHUB_DATASETS:
        for seed in SEEDS:
            data = load_json_or_fail(run_seed_json_path("deep_baselines", ds, "shgp", seed), "M4")
            assert int(data["k_u"]) >= 2
            assert math.isfinite(float(data["metrics"]["q_bip"]))
            assert math.isfinite(float(data["metrics"]["semantic_coherence"]))


@pytest.mark.milestone_m4
@pytest.mark.tier2
@pytest.mark.area_a8
def test_coin_mi_infonce_epsilon_clamp_no_nan() -> None:
    """T2-A8-03: COIN runs on wisconsin (77 zero-degree cols) with finite probabilities and zero NaN."""
    for seed in SEEDS:
        data = load_json_or_fail(run_seed_json_path("deep_baselines", "wisconsin", "coin", seed), "M4")
        assert_all_finite_json(data, f"coin/wisconsin/seed{seed}")
    runner = import_first_public_symbol(
        ("src.models.coin", "src.models"),
        ("run_coin", "train_coin"),
        "M4",
    )
    bdata_cls = import_first_public_symbol(
        ("src.data", "src.data.github_loader", "src.data.benchmarks", "src.data.schema"),
        ("BipartiteGraphData",),
        "M4",
    )
    g = bdata_cls(
        name="coin_eps_toy",
        num_u=4,
        num_v=4,
        edge_index_uv=torch.tensor([[0, 0, 1, 2, 3], [0, 1, 1, 2, 2]], dtype=torch.long),
        x_u=torch.randn((4, 8), dtype=torch.float32),
        x_v=torch.randn((4, 8), dtype=torch.float32),
        y_u=None,
        num_classes=None,
        coherence_u=None,
        coherence_v=None,
        metadata={},
    )
    res = call_public_fn_flex(runner, graph=g, data=g, k=2, num_clusters=2, seed=42, epochs=3, device="cpu")
    c_u = to_numpy(res.c_u if hasattr(res, "c_u") else res["c_u"])
    assert np.all(np.isfinite(c_u))
    assert np.allclose(c_u.sum(axis=1), 1.0, atol=1e-4)


@pytest.mark.milestone_m4
@pytest.mark.tier2
@pytest.mark.area_a8
def test_cpgnn_pure_pytorch_no_legacy_dgl_crash(monkeypatch: pytest.MonkeyPatch) -> None:
    """T2-A8-04: src.models.cp_gnn imports cleanly in pure PyTorch without legacy DGL."""
    orig_import = builtins.__import__

    def _block_dgl(name: str, *args, **kwargs):
        if name == "dgl" or name.startswith("dgl."):
            raise ModuleNotFoundError("Blocked legacy dgl import in pure-PyTorch test")
        return orig_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_dgl)
    sys.modules.pop("src.models.cp_gnn", None)
    sym = import_first_public_symbol(("src.models.cp_gnn",), ("run_cp_gnn", "train_cp_gnn", "CPGNN"), "M4")
    assert sym is not None


@pytest.mark.milestone_m4
@pytest.mark.tier2
@pytest.mark.area_a8
@pytest.mark.anti_cheat
def test_deep_baselines_cross_seed_variance_anti_cheat() -> None:
    """T2-A8-05: Deep stochastic baselines emit non-identical metrics across seeds [42..46]."""
    for ds in DATASETS:
        for method in METHOD_GROUPS["deep_baselines"]:
            q_vals = [
                float(load_json_or_fail(run_seed_json_path("deep_baselines", ds, method, s), "M4")["metrics"]["q_bip"])
                for s in SEEDS
            ]
            assert len(set(round(v, 10) for v in q_vals)) > 1, (
                f"Anti-cheat failure: {method}/{ds} emitted identical Q_bip across all 5 seeds: {q_vals}"
            )
