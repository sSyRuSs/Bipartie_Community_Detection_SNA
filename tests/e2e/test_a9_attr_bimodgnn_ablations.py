"""E2E tests for Area A9 (Attr-BiModGNN, Ablations, Sensitivity, and Figures)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from tests.e2e.conftest import (
    BENCHMARK_DATASETS,
    DATASETS,
    GITHUB_DATASETS,
    METHOD_GROUPS,
    REPO_ROOT,
    SEEDS,
    assert_all_finite_json,
    call_public_fn_flex,
    import_first_public_symbol,
    load_json_or_fail,
    require_path,
    run_seed_json_path,
    run_summary_json_path,
    to_numpy,
    verify_summary_matches_raw_seeds,
)


def _check_attr_run_schema(data: dict, method: str, ds: str, seed: int) -> None:
    for key in (
        "method",
        "dataset",
        "seed",
        "k_u",
        "k_v",
        "metrics",
        "sec_per_epoch",
        "total_train_sec",
        "peak_vram_mb",
        "device",
        "config",
    ):
        assert key in data, f"Missing {key!r} in {method}/{ds}/seed{seed}"
    assert data["seed"] == seed and data["dataset"] == ds
    assert float(data["sec_per_epoch"]) > 0.0
    assert float(data["total_train_sec"]) > 0.0
    assert float(data["peak_vram_mb"]) >= 0.0
    assert_all_finite_json(data, f"{method}/{ds}/seed{seed}")
    if ds in GITHUB_DATASETS:
        assert "semantic_coherence" in data["metrics"]
    else:
        for mk in ("nmi", "ari", "macro_f1"):
            assert mk in data["metrics"]


# =============================================================================
# Area A9 — Attr-BiModGNN & Ablations (Tier 1: 6, Tier 2: 6)
# =============================================================================


def _extract_sensitivity_params(
    obj: object,
    found_alpha: list[float],
    found_beta: list[float],
    found_k: list[int],
    *,
    section_param: str | None = None,
) -> bool:
    """Walk structured sensitivity JSON objects to extract explicit alpha/beta/k sweep values and verify metrics."""
    has_metric_data = False
    if isinstance(obj, dict):
        # Record explicit {"param": "alpha", "value": 0.5} records
        p_name = obj.get("param") or obj.get("parameter") or obj.get("hyperparameter")
        if isinstance(p_name, str) and "value" in obj and isinstance(obj["value"], (int, float)):
            p_low = p_name.strip().lower()
            if p_low == "alpha":
                found_alpha.append(float(obj["value"]))
            elif p_low == "beta":
                found_beta.append(float(obj["value"]))
            elif p_low in ("k", "k_u", "n_clusters", "num_clusters"):
                found_k.append(int(round(float(obj["value"]))))

        for key, val in obj.items():
            k_low = str(key).strip().lower()
            if k_low in ("q_bip", "metrics_mean", "metrics", "results", "nmi", "semantic_coherence", "q_bip_mean"):
                has_metric_data = True

            if k_low in ("alpha", "alpha_sweep", "alpha_values"):
                target_param = "alpha"
            elif k_low in ("beta", "beta_sweep", "beta_values"):
                target_param = "beta"
            elif k_low in ("k", "k_u", "k_sweep", "k_values", "n_clusters", "num_clusters"):
                target_param = "k"
            else:
                target_param = None

            if target_param is not None:
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    if target_param == "alpha":
                        found_alpha.append(float(val))
                    elif target_param == "beta":
                        found_beta.append(float(val))
                    elif target_param == "k":
                        found_k.append(int(round(float(val))))
                elif isinstance(val, list):
                    for item in val:
                        if isinstance(item, (int, float)) and not isinstance(item, bool):
                            if target_param == "alpha":
                                found_alpha.append(float(item))
                            elif target_param == "beta":
                                found_beta.append(float(item))
                            elif target_param == "k":
                                found_k.append(int(round(float(item))))
                        else:
                            if _extract_sensitivity_params(item, found_alpha, found_beta, found_k, section_param=target_param):
                                has_metric_data = True
                    continue
                elif isinstance(val, dict):
                    for sub_k, sub_v in val.items():
                        try:
                            num_k = float(sub_k)
                        except (TypeError, ValueError):
                            num_k = None
                        if num_k is not None:
                            if target_param == "alpha":
                                found_alpha.append(num_k)
                            elif target_param == "beta":
                                found_beta.append(num_k)
                            elif target_param == "k":
                                found_k.append(int(round(num_k)))
                        if _extract_sensitivity_params(sub_v, found_alpha, found_beta, found_k, section_param=target_param):
                            has_metric_data = True
                    continue

            # Walk nested containers (without misinterpreting metric keys as parameter values)
            if isinstance(val, (dict, list)):
                sub_sec = target_param if target_param is not None else (
                    section_param if k_low in ("runs", "entries", "records", "sweep", "sweeps", "values", "config") else None
                )
                if _extract_sensitivity_params(val, found_alpha, found_beta, found_k, section_param=sub_sec):
                    has_metric_data = True
    elif isinstance(obj, list):
        for item in obj:
            if _extract_sensitivity_params(item, found_alpha, found_beta, found_k, section_param=section_param):
                has_metric_data = True
    return has_metric_data


@pytest.mark.milestone_m5
@pytest.mark.tier1
@pytest.mark.area_a9
@pytest.mark.anti_cheat
def test_attr_bimodgnn_full_outputs_5seeds_all_datasets() -> None:
    """T1-A9-01: Attr-BiModGNN (Full) has 25 seed JSONs and 5 summaries matching raw seeds within 1e-5."""
    for ds in DATASETS:
        summary = verify_summary_matches_raw_seeds("attr_bimodgnn", ds, "attr_bimodgnn", "M5")
        assert summary["n_seeds"] == 5 and list(summary["seeds"]) == list(SEEDS)
        for seed in SEEDS:
            data = load_json_or_fail(run_seed_json_path("attr_bimodgnn", ds, "attr_bimodgnn", seed), "M5")
            _check_attr_run_schema(data, "attr_bimodgnn", ds, seed)


@pytest.mark.milestone_m5
@pytest.mark.tier1
@pytest.mark.area_a9
def test_attr_bimodgnn_public_forward_and_soft_probs() -> None:
    """T1-A9-02: Public Attr-BiModGNN runner outputs row-stochastic c_u, c_v with argmax == pred."""
    bdata_cls = import_first_public_symbol(
        ("src.data", "src.data.github_loader", "src.data.benchmarks", "src.data.schema"),
        ("BipartiteGraphData",),
        "M5",
    )
    runner = import_first_public_symbol(
        ("src.models.attr_bimodgnn", "src.models"),
        ("run_attr_bimodgnn", "train_attr_bimodgnn"),
        "M5",
    )
    g = bdata_cls(
        name="toy_attr",
        num_u=8,
        num_v=6,
        edge_index_uv=torch.tensor(
            [[0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7],
             [0, 1, 0, 1, 1, 2, 2, 0, 3, 4, 3, 4, 4, 5, 5, 3]],
            dtype=torch.long,
        ),
        x_u=torch.randn((8, 16), dtype=torch.float32),
        x_v=torch.randn((6, 16), dtype=torch.float32),
        y_u=None,
        num_classes=None,
        coherence_u=None,
        coherence_v=None,
        metadata={},
    )
    res = call_public_fn_flex(runner, graph=g, data=g, k=3, num_clusters=3, seed=42, epochs=5, device="cpu")
    c_u = to_numpy(res.c_u if hasattr(res, "c_u") else res["c_u"])
    c_v = to_numpy(res.c_v if hasattr(res, "c_v") else res["c_v"])
    pred_u = to_numpy(res.pred_u if hasattr(res, "pred_u") else res["pred_u"])
    pred_v = to_numpy(res.pred_v if hasattr(res, "pred_v") else res["pred_v"])

    assert c_u.shape == (8, 3) and c_v.shape == (6, 3)
    assert np.all(c_u >= 0.0) and np.all(c_v >= 0.0)
    assert np.allclose(c_u.sum(axis=1), 1.0, atol=1e-5)
    assert np.allclose(c_v.sum(axis=1), 1.0, atol=1e-5)
    assert np.array_equal(pred_u, np.argmax(c_u, axis=1))
    assert np.array_equal(pred_v, np.argmax(c_v, axis=1))


@pytest.mark.milestone_m5
@pytest.mark.tier1
@pytest.mark.area_a9
@pytest.mark.anti_cheat
def test_ablations_outputs_exist_all_datasets_5seeds() -> None:
    """T1-A9-03: All 3 ablations (wo_attr, wo_mi, wo_col) x 5 datasets x 5 seeds & summaries match raw seeds."""
    for ds in DATASETS:
        for variant in METHOD_GROUPS["ablations"]:
            summary = verify_summary_matches_raw_seeds("ablations", ds, variant, "M5")
            assert summary["n_seeds"] == 5 and list(summary["seeds"]) == list(SEEDS)
            for seed in SEEDS:
                data = load_json_or_fail(run_seed_json_path("ablations", ds, variant, seed), "M5")
                _check_attr_run_schema(data, variant, ds, seed)


@pytest.mark.milestone_m5
@pytest.mark.tier1
@pytest.mark.area_a9
def test_hyperparameter_sensitivity_alpha_beta_k_logged() -> None:
    """T1-A9-04: Structured sensitivity JSONs cover alpha in {0.5,1,2}, beta in {0,0.1,0.5}, and K sweep."""
    abl_dir = require_path(REPO_ROOT / "experiments" / "outputs" / "ablations", "M5")
    sum_dir = require_path(REPO_ROOT / "experiments" / "outputs" / "summary", "M5")

    sens_files = sorted(
        list(abl_dir.rglob("*sensitivity*.json"))
        + list(abl_dir.rglob("*sweep*.json"))
        + list(sum_dir.rglob("*sensitivity*.json"))
        + list(sum_dir.rglob("*sweep*.json"))
    )
    assert sens_files, "No hyperparameter sensitivity JSON artifacts found in ablations/ or summary/"
    found_alpha: list[float] = []
    found_beta: list[float] = []
    found_k: list[int] = []
    any_metrics = False
    for p in sens_files:
        data = load_json_or_fail(p, "M5")
        assert_all_finite_json(data, str(p))
        if _extract_sensitivity_params(data, found_alpha, found_beta, found_k):
            any_metrics = True

    assert any_metrics, f"Sensitivity JSON files lack structured metric fields: {sens_files}"
    for req_a in (0.5, 1.0, 2.0):
        assert any(math.isclose(a, req_a, abs_tol=1e-6) for a in found_alpha), (
            f"Missing structured alpha={req_a} in sensitivity JSONs (found {sorted(set(found_alpha))})"
        )
    for req_b in (0.0, 0.1, 0.5):
        assert any(math.isclose(b, req_b, abs_tol=1e-6) for b in found_beta), (
            f"Missing structured beta={req_b} in sensitivity JSONs (found {sorted(set(found_beta))})"
        )
    for req_k in (8, 12, 16, 20):
        assert req_k in found_k, (
            f"Missing structured K={req_k} in GitHub K sensitivity sweep JSONs (found {sorted(set(found_k))})"
        )


@pytest.mark.milestone_m5
@pytest.mark.tier1
@pytest.mark.area_a9
def test_consolidated_summary_and_stat_tests() -> None:
    """T1-A9-05: Consolidated summary table & paired statistical significance tests exist and are finite."""
    sum_dir = require_path(REPO_ROOT / "experiments" / "outputs" / "summary", "M5")
    files = list(sum_dir.glob("*.json")) + list(sum_dir.glob("*.csv"))
    assert files, f"No consolidated summary files found in {sum_dir}"

    json_files = sorted(sum_dir.glob("*.json"))
    assert json_files, "Expected consolidated JSON summary with paired statistical tests"
    joined = ""
    for jf in json_files:
        data = load_json_or_fail(jf, "M5")
        assert_all_finite_json(data, str(jf))
        joined += jf.read_text(encoding="utf-8").lower()
    assert any(tok in joined for tok in ("ttest", "t_test", "wilcoxon", "p_value"))


@pytest.mark.milestone_m5
@pytest.mark.tier1
@pytest.mark.area_a9
def test_publication_figures_generated_valid() -> None:
    """T1-A9-06: Publication figures exist in experiments/outputs/figures/ with valid PNG/PDF headers."""
    fig_dir = require_path(REPO_ROOT / "experiments" / "outputs" / "figures", "M5")
    figs = sorted(list(fig_dir.glob("*.png")) + list(fig_dir.glob("*.pdf")))
    assert len(figs) >= 3, f"Expected >= 3 figures in {fig_dir}, found {len(figs)}"
    for fig in figs:
        raw = fig.read_bytes()
        assert len(raw) > 5000, f"Figure too small / empty: {fig} ({len(raw)} B)"
        if fig.suffix == ".png":
            assert raw.startswith(b"\x89PNG\r\n\x1a\n"), f"Invalid PNG header: {fig}"
        else:
            assert raw.startswith(b"%PDF"), f"Invalid PDF header: {fig}"


@pytest.mark.milestone_m5
@pytest.mark.tier2
@pytest.mark.area_a9
@pytest.mark.anti_cheat
def test_wo_col_collapse_diagnostic_vs_full() -> None:
    """T2-A9-01: Collapse diagnostics (active_clusters, max_cluster_share) are logged; Full avoids collapse."""
    for ds in GITHUB_DATASETS:
        full_shares = []
        col_shares = []
        for seed in SEEDS:
            full_d = load_json_or_fail(run_seed_json_path("attr_bimodgnn", ds, "attr_bimodgnn", seed), "M5")
            wocol_d = load_json_or_fail(run_seed_json_path("ablations", ds, "wo_col", seed), "M5")
            for tag, d in (("full", full_d), ("wo_col", wocol_d)):
                assert "active_clusters_u" in d and "active_clusters_v" in d and "max_cluster_share" in d, (
                    f"Missing collapse diagnostic fields in {tag}/{ds}/seed{seed}"
                )
            assert int(full_d["active_clusters_u"]) >= 2 and int(full_d["active_clusters_v"]) >= 2
            assert float(full_d["max_cluster_share"]) < 0.95, (
                f"Full Attr-BiModGNN collapsed on {ds} seed {seed}: share={full_d['max_cluster_share']}"
            )
            full_shares.append(float(full_d["max_cluster_share"]))
            col_shares.append(float(wocol_d["max_cluster_share"]))
        # w/o Col should exhibit equal or worse imbalance/collapse or fewer active clusters
        assert np.mean(col_shares) >= np.mean(full_shares) - 0.05


@pytest.mark.milestone_m5
@pytest.mark.tier2
@pytest.mark.area_a9
def test_wo_attr_contribution_delta_logged() -> None:
    """T2-A9-02: wo_attr config & summary quantify attribute contribution vs Full across datasets."""
    for ds in DATASETS:
        full_sum = load_json_or_fail(run_summary_json_path("attr_bimodgnn", ds, "attr_bimodgnn"), "M5")
        wo_attr_sum = load_json_or_fail(run_summary_json_path("ablations", ds, "wo_attr"), "M5")
        wo_attr_seed = load_json_or_fail(run_seed_json_path("ablations", ds, "wo_attr", 42), "M5")
        cfg_str = str(wo_attr_seed.get("config", {})).lower()
        assert "use_attr" in cfg_str or "wo_attr" in cfg_str or "attr" in cfg_str
        assert "metrics_mean" in full_sum and "metrics_mean" in wo_attr_sum


@pytest.mark.milestone_m5
@pytest.mark.tier2
@pytest.mark.area_a9
def test_attr_bimodgnn_extreme_temperature_and_eps_guards() -> None:
    """T2-A9-03: Attr-BiModGNN rejects invalid tau <= 0 or k < 2 with ValueError."""
    bdata_cls = import_first_public_symbol(
        ("src.data", "src.data.github_loader", "src.data.benchmarks", "src.data.schema"),
        ("BipartiteGraphData",),
        "M5",
    )
    runner = import_first_public_symbol(
        ("src.models.attr_bimodgnn", "src.models"),
        ("run_attr_bimodgnn", "train_attr_bimodgnn"),
        "M5",
    )
    g = bdata_cls(
        name="guard_toy",
        num_u=4,
        num_v=4,
        edge_index_uv=torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]], dtype=torch.long),
        x_u=torch.randn((4, 8), dtype=torch.float32),
        x_v=torch.randn((4, 8), dtype=torch.float32),
        y_u=None,
        num_classes=None,
        coherence_u=None,
        coherence_v=None,
        metadata={},
    )
    with pytest.raises(ValueError):
        call_public_fn_flex(
            runner,
            required_arg_groups=[("k", "n_clusters", "num_clusters")],
            graph=g,
            data=g,
            k=1,
            num_clusters=1,
            seed=42,
            epochs=2,
            device="cpu",
        )
    with pytest.raises(ValueError):
        call_public_fn_flex(
            runner,
            required_arg_groups=[("tau", "temperature")],
            graph=g,
            data=g,
            k=2,
            num_clusters=2,
            tau=0.0,
            temperature=0.0,
            seed=42,
            epochs=2,
            device="cpu",
        )


@pytest.mark.milestone_m5
@pytest.mark.tier2
@pytest.mark.area_a9
def test_attr_bimodgnn_zero_nan_inf_across_all_outputs() -> None:
    """T2-A9-04: All 25 Full + 75 Ablation JSONs contain zero NaN, Inf, or null metric fields."""
    for group, method in (
        ("attr_bimodgnn", "attr_bimodgnn"),
        ("ablations", "wo_attr"),
        ("ablations", "wo_mi"),
        ("ablations", "wo_col"),
    ):
        for ds in DATASETS:
            for seed in SEEDS:
                data = load_json_or_fail(run_seed_json_path(group, ds, method, seed), "M5")
                assert_all_finite_json(data, f"{group}/{method}/{ds}/seed{seed}")
                for k, v in data["metrics"].items():
                    assert v is not None and math.isfinite(float(v)), f"Null/non-finite {k}"


@pytest.mark.milestone_m5
@pytest.mark.tier2
@pytest.mark.area_a9
@pytest.mark.anti_cheat
def test_attr_bimodgnn_cross_seed_variance_anti_cheat() -> None:
    """T2-A9-05: Attr-BiModGNN & ablations emit non-identical metrics across seeds [42..46]."""
    for group, method in (
        ("attr_bimodgnn", "attr_bimodgnn"),
        ("ablations", "wo_attr"),
        ("ablations", "wo_mi"),
        ("ablations", "wo_col"),
    ):
        for ds in DATASETS:
            q_vals = [
                float(load_json_or_fail(run_seed_json_path(group, ds, method, s), "M5")["metrics"]["q_bip"])
                for s in SEEDS
            ]
            assert len(set(round(v, 10) for v in q_vals)) > 1, (
                f"Anti-cheat failure: {method}/{ds} identical across seeds {SEEDS}: {q_vals}"
            )


@pytest.mark.milestone_m5
@pytest.mark.tier2
@pytest.mark.area_a9
def test_attr_bimodgnn_vram_within_colab_kaggle_budget() -> None:
    """T2-A9-06: GitHub Core & Full Peak VRAM stay strictly within Colab/Kaggle GPU budget (< 15360 MB)."""
    for ds in GITHUB_DATASETS:
        for seed in SEEDS:
            data = load_json_or_fail(run_seed_json_path("attr_bimodgnn", ds, "attr_bimodgnn", seed), "M5")
            vram = float(data["peak_vram_mb"])
            dev = str(data["device"]).lower()
            assert "cuda" in dev, f"Expected GPU execution for {ds}, got device={dev!r}"
            assert 0.0 < vram < 15360.0, f"VRAM {vram} MB out of (0, 15360) budget on {ds}"
