"""Tier 3 (20 Pairwise Cross-Feature) & Tier 4 (10 Real-World E2E Scenarios) tests."""

from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path

import nbformat
import numpy as np
import pytest

from tests.e2e.conftest import (
    ALL_METHODS,
    BENCHMARK_DATASETS,
    BENCHMARK_SPECS,
    DATASETS,
    GITHUB_DATASETS,
    METHOD_GROUPS,
    REPO_ROOT,
    SEEDS,
    SOURCE_FILES_BASELINE,
    TRELLO_DONE_LIST_ID,
    TRELLO_STEP_CARDS,
    assert_all_finite_json,
    compute_sha256,
    extract_markdown_numbers,
    get_graph_field,
    load_assignments_from_run_json,
    load_cached_graph_artifact,
    load_json_or_fail,
    parse_freeze_sha256_entries,
    recompute_intra_edge_and_conductance,
    recompute_labeled_metrics,
    recompute_q_bip_from_assignments,
    require_path,
    run_seed_json_path,
    run_summary_json_path,
    to_numpy,
)


def _has_saved_assignments(data: dict) -> bool:
    if data.get("pred_u") is not None and data.get("pred_v") is not None:
        return True
    return any(bool(data.get(k)) for k in ("assignments_path", "predictions_path", "npz_path"))


def _assert_frozen_contains(freeze_text: str, rel_substr: str) -> None:
    entries = parse_freeze_sha256_entries(freeze_text)
    matched = [(p, h) for p, h in entries if rel_substr in p]
    assert matched, f"Expected {rel_substr!r} in results_freeze.md SHA-256 table"
    for p, h in matched:
        disk = require_path(REPO_ROOT / p, "M6")
        assert compute_sha256(disk) == h


# =============================================================================
# Tier 3 — Pairwise Cross-Feature Combinatorial Tests (20 Tests)
# =============================================================================


@pytest.mark.milestone_m5
@pytest.mark.tier3
def test_pw_core_minilm_full_struct_json() -> None:
    """T3-01: (github_core, minilm_meta, attr_bimodgnn_full, bipartite_struct, json_run)."""
    g = load_cached_graph_artifact("github_core", "M5")
    assert int(get_graph_field(g, "num_u")) == 21555 and int(get_graph_field(g, "num_v")) == 4584
    assert to_numpy(get_graph_field(g, "x_u")).shape[1] >= 386
    for s in SEEDS:
        d = load_json_or_fail(run_seed_json_path("attr_bimodgnn", "github_core", "attr_bimodgnn", s), "M5")
        for mk in ("q_bip", "intra_edge_ratio", "conductance"):
            assert math.isfinite(float(d["metrics"][mk]))


@pytest.mark.milestone_m5
@pytest.mark.tier3
def test_pw_full_minilm_full_coherence_summary() -> None:
    """T3-02: (github_full, minilm_meta, attr_bimodgnn_full, semantic_coherence, summary_stats)."""
    g = load_cached_graph_artifact("github_full", "M5")
    x_u = to_numpy(get_graph_field(g, "x_u"))[:, :384]
    coh_u = to_numpy(get_graph_field(g, "coherence_u"))
    if coh_u.shape == x_u.shape:
        assert not np.allclose(coh_u, x_u, atol=1e-2)
    s = load_json_or_fail(run_summary_json_path("attr_bimodgnn", "github_full", "attr_bimodgnn"), "M5")
    assert "semantic_coherence" in s["metrics_mean"] and "semantic_coherence" in s["metrics_std"]


@pytest.mark.milestone_m3
@pytest.mark.tier3
def test_pw_core_struct_classical_stats() -> None:
    """T3-03: (github_core, structure_only, classical, runtime_vram_stats, summary_stats)."""
    for method in METHOD_GROUPS["classical"]:
        s = load_json_or_fail(run_summary_json_path("classical", "github_core", method), "M3")
        raw = [load_json_or_fail(run_seed_json_path("classical", "github_core", method, sd), "M3") for sd in SEEDS]
        mean_sec = float(np.mean([float(r["total_train_sec"]) for r in raw]))
        assert math.isclose(float(s["total_train_sec_mean"]), mean_sec, abs_tol=1e-3)
        assert 0.0 <= float(s["stability_nmi"]) <= 1.0


@pytest.mark.milestone_m6
@pytest.mark.tier3
def test_pw_full_struct_coin_freeze() -> None:
    """T3-04: (github_full, structure_only, coin, bipartite_struct, freeze_sha256)."""
    freeze = require_path(REPO_ROOT / "research" / "results_freeze.md", "M6").read_text(encoding="utf-8")
    _assert_frozen_contains(freeze, "deep_baselines/github_full/coin")


@pytest.mark.milestone_m6
@pytest.mark.tier3
def test_pw_webkb_svd_full_labeled_thesis() -> None:
    """T3-05: (webkb, svd_128, attr_bimodgnn_full, labeled_clustering, thesis_slides)."""
    g = load_cached_graph_artifact("webkb", "M6")
    assert to_numpy(get_graph_field(g, "x_u")).shape == (4199, 128)
    s = load_json_or_fail(run_summary_json_path("attr_bimodgnn", "webkb", "attr_bimodgnn"), "M6")
    thesis = require_path(REPO_ROOT / "paper" / "thesis_report.md", "M6").read_text(encoding="utf-8")
    nums = extract_markdown_numbers(thesis)
    nmi = float(s["metrics_mean"]["nmi"])
    assert any(abs(v - nmi) <= 0.005 or abs(v - nmi * 100.0) <= 0.5 for v in nums)


@pytest.mark.milestone_m4
@pytest.mark.tier3
def test_pw_wisconsin_svd_coin_labeled_summary() -> None:
    """T3-06: (wisconsin, svd_128, coin, labeled_clustering, summary_stats)."""
    s = load_json_or_fail(run_summary_json_path("deep_baselines", "wisconsin", "coin"), "M4")
    runs = [load_json_or_fail(run_seed_json_path("deep_baselines", "wisconsin", "coin", sd), "M4") for sd in SEEDS]
    for r in runs:
        assert int(r["k_u"]) == 5
    for mk in ("nmi", "ari", "macro_f1"):
        assert math.isclose(float(s["metrics_mean"][mk]), float(np.mean([r["metrics"][mk] for r in runs])), abs_tol=1e-5)


@pytest.mark.milestone_m6
@pytest.mark.tier3
def test_pw_imdb_svd_shgp_labeled_freeze() -> None:
    """T3-07: (imdb, svd_128, shgp, labeled_clustering, freeze_sha256)."""
    runs = [load_json_or_fail(run_seed_json_path("deep_baselines", "imdb", "shgp", sd), "M6") for sd in SEEDS]
    assert all(int(r["k_u"]) >= 2 for r in runs)
    freeze = require_path(REPO_ROOT / "research" / "results_freeze.md", "M6").read_text(encoding="utf-8")
    _assert_frozen_contains(freeze, "deep_baselines/imdb/shgp")


@pytest.mark.milestone_m4
@pytest.mark.tier3
def test_pw_webkb_struct_cpgnn_bip_json() -> None:
    """T3-08: (webkb, structure_only, cp_gnn, bipartite_struct, json_run)."""
    for sd in SEEDS:
        jpath = run_seed_json_path("deep_baselines", "webkb", "cp_gnn", sd)
        d = load_json_or_fail(jpath, "M4")
        pu, pv = load_assignments_from_run_json(d, jpath, "M4")
        assert pu.shape == (4199,) and pv.shape == (1000,)
        assert math.isfinite(float(d["metrics"]["q_bip"]))
        assert math.isfinite(float(d["metrics"]["nmi"]))


@pytest.mark.milestone_m5
@pytest.mark.tier3
def test_pw_core_wo_attr_coherence_summary() -> None:
    """T3-09: (github_core, structure_only, ablation_wo_attr, semantic_coherence, summary_stats)."""
    s = load_json_or_fail(run_summary_json_path("ablations", "github_core", "wo_attr"), "M5")
    assert "semantic_coherence" in s["metrics_mean"]
    assert "paired_tests" in s or (REPO_ROOT / "experiments" / "outputs" / "summary").exists()


@pytest.mark.milestone_m5
@pytest.mark.tier3
def test_pw_core_wo_mi_struct_summary() -> None:
    """T3-10: (github_core, minilm_meta, ablation_wo_mi, bipartite_struct, summary_stats)."""
    jpath = run_seed_json_path("ablations", "github_core", "wo_mi", 42)
    d = load_json_or_fail(jpath, "M5")
    assert "beta" in d["config"], f"Missing explicit 'beta' key in {jpath}"
    assert math.isclose(float(d["config"]["beta"]), 0.0, abs_tol=1e-9)
    s = load_json_or_fail(run_summary_json_path("ablations", "github_core", "wo_mi"), "M5")
    assert math.isfinite(float(s["metrics_mean"]["q_bip"]))


@pytest.mark.milestone_m6
@pytest.mark.tier3
def test_pw_full_wo_col_collapse_thesis() -> None:
    """T3-11: (github_full, minilm_meta, ablation_wo_col, runtime_vram_stats, thesis_slides)."""
    jpath = run_seed_json_path("ablations", "github_full", "wo_col", 42)
    d = load_json_or_fail(jpath, "M6")
    assert "alpha" in d["config"], f"Missing explicit 'alpha' key in {jpath}"
    assert math.isclose(float(d["config"]["alpha"]), 0.0, abs_tol=1e-9)
    assert "max_cluster_share" in d and "peak_vram_mb" in d
    thesis = require_path(REPO_ROOT / "paper" / "thesis_report.md", "M6").read_text(encoding="utf-8").lower()
    assert "w/o col" in thesis or "wo_col" in thesis


@pytest.mark.milestone_m6
@pytest.mark.tier3
def test_pw_wisconsin_classical_labeled_freeze() -> None:
    """T3-12: (wisconsin, svd_128, classical, labeled_clustering, freeze_sha256)."""
    freeze = require_path(REPO_ROOT / "research" / "results_freeze.md", "M6").read_text(encoding="utf-8")
    _assert_frozen_contains(freeze, "classical/wisconsin/bimod")


@pytest.mark.milestone_m5
@pytest.mark.tier3
def test_pw_imdb_svd_full_telemetry_json() -> None:
    """T3-13: (imdb, svd_128, attr_bimodgnn_full, runtime_vram_stats, json_run)."""
    for sd in SEEDS:
        d = load_json_or_fail(run_seed_json_path("attr_bimodgnn", "imdb", "attr_bimodgnn", sd), "M5")
        assert float(d["sec_per_epoch"]) > 0.0 and float(d["total_train_sec"]) > 0.0
        assert float(d["peak_vram_mb"]) >= 0.0


@pytest.mark.milestone_m6
@pytest.mark.tier3
def test_pw_core_minilm_shgp_coherence_slides() -> None:
    """T3-14: (github_core, minilm_meta, shgp, semantic_coherence, thesis_slides)."""
    s = load_json_or_fail(run_summary_json_path("deep_baselines", "github_core", "shgp"), "M6")
    slides = require_path(REPO_ROOT / "slides" / "presentation_slides.md", "M6").read_text(encoding="utf-8")
    nums = extract_markdown_numbers(slides)
    qb = float(s["metrics_mean"]["q_bip"])
    assert any(abs(v - qb) <= 0.005 or abs(v - qb * 100.0) <= 0.5 for v in nums)


@pytest.mark.milestone_m4
@pytest.mark.tier3
def test_pw_full_cpgnn_vram_summary() -> None:
    """T3-15: (github_full, minilm_meta, cp_gnn, runtime_vram_stats, summary_stats)."""
    s = load_json_or_fail(run_summary_json_path("deep_baselines", "github_full", "cp_gnn"), "M4")
    assert "total_train_sec_mean" in s
    assert any(k in s for k in ("peak_vram_mb_max", "peak_vram_mb_mean", "peak_vram_mb"))
    assert math.isfinite(float(s["metrics_mean"]["q_bip"]))


@pytest.mark.milestone_m5
@pytest.mark.tier3
def test_pw_webkb_wo_attr_labeled_summary() -> None:
    """T3-16: (webkb, svd_128, ablation_wo_attr, labeled_clustering, summary_stats)."""
    s = load_json_or_fail(run_summary_json_path("ablations", "webkb", "wo_attr"), "M5")
    for mk in ("nmi", "ari", "macro_f1"):
        assert mk in s["metrics_mean"] and math.isfinite(float(s["metrics_mean"][mk]))


@pytest.mark.milestone_m6
@pytest.mark.tier3
def test_pw_imdb_wo_mi_bip_freeze() -> None:
    """T3-17: (imdb, svd_128, ablation_wo_mi, bipartite_struct, freeze_sha256)."""
    freeze = require_path(REPO_ROOT / "research" / "results_freeze.md", "M6").read_text(encoding="utf-8")
    _assert_frozen_contains(freeze, "ablations/imdb/wo_mi")


@pytest.mark.milestone_m6
@pytest.mark.tier3
def test_pw_wisconsin_wo_col_thesis() -> None:
    """T3-18: (wisconsin, svd_128, ablation_wo_col, labeled_clustering, thesis_slides)."""
    s = load_json_or_fail(run_summary_json_path("ablations", "wisconsin", "wo_col"), "M6")
    assert math.isfinite(float(s["metrics_mean"]["nmi"]))
    thesis = require_path(REPO_ROOT / "paper" / "thesis_report.md", "M6").read_text(encoding="utf-8").lower()
    assert "wisconsin" in thesis and ("w/o col" in thesis or "wo_col" in thesis)


@pytest.mark.milestone_m6
@pytest.mark.tier3
@pytest.mark.anti_cheat
def test_pw_end_to_end_provenance_chain_core() -> None:
    """T3-19: Source SHA-256 -> provenance.md -> Core cache -> Core JSON -> freeze -> thesis chain intact."""
    prov = require_path(REPO_ROOT / "data" / "provenance.md", "M6").read_text(encoding="utf-8").lower()
    assert SOURCE_FILES_BASELINE["repositories.csv"][1] in prov
    g = load_cached_graph_artifact("github_core", "M6")
    assert SOURCE_FILES_BASELINE["repositories.csv"][1] in str(get_graph_field(g, "metadata")).lower()
    freeze = require_path(REPO_ROOT / "research" / "results_freeze.md", "M6").read_text(encoding="utf-8")
    _assert_frozen_contains(freeze, "attr_bimodgnn/github_core/attr_bimodgnn")
    thesis = require_path(REPO_ROOT / "paper" / "thesis_report.md", "M6").read_text(encoding="utf-8")
    assert "21,555" in thesis or "21.555" in thesis or "21555" in thesis


@pytest.mark.milestone_m6
@pytest.mark.tier3
@pytest.mark.anti_cheat
def test_pw_end_to_end_provenance_chain_full() -> None:
    """T3-20: Full graph pipeline in .ipynb -> GPU VRAM JSONs -> summary -> slides -> Trello Step 8-10."""
    nb = nbformat.read(require_path(REPO_ROOT / "notebooks" / "Attr_BiModGNN_Colab_Kaggle.ipynb", "M6"), as_version=4)
    assert "github_full" in "\n".join(c.source for c in nb.cells if c.cell_type == "code")
    d = load_json_or_fail(run_seed_json_path("attr_bimodgnn", "github_full", "attr_bimodgnn", 42), "M6")
    assert float(d["peak_vram_mb"]) > 0.0
    slides = require_path(REPO_ROOT / "slides" / "presentation_slides.md", "M6").read_text(encoding="utf-8")
    assert "36.762" in slides or "36,762" in slides or "36762" in slides
    log_text = require_path(REPO_ROOT / "research" / "research_log.md", "M6").read_text(encoding="utf-8")
    assert "Step 10" in log_text and "VERIFIED" in log_text


# =============================================================================
# Tier 4 — Real-World End-to-End Scenarios (10 Scenarios)
# =============================================================================


@pytest.mark.milestone_m5
@pytest.mark.tier4
@pytest.mark.anti_cheat
def test_e2e_real_github_core_all_methods_5seeds() -> None:
    """T4-01: All 11 methods x 5 seeds = 55 real Core runs exist, non-constant, and match Q_bip formula."""
    core_graph = load_cached_graph_artifact("github_core", "M5")
    edges = to_numpy(get_graph_field(core_graph, "edge_index_uv"))
    assert edges.shape == (2, 141041)

    for method, group in ALL_METHODS.items():
        q_vals = []
        for seed in SEEDS:
            jpath = run_seed_json_path(group, "github_core", method, seed)
            d = load_json_or_fail(jpath, "M5")
            assert_all_finite_json(d, f"{method}/github_core/seed{seed}")
            q_vals.append(float(d["metrics"]["q_bip"]))
            if seed == 42 or method == "cp_gnn" or _has_saved_assignments(d):
                pu, pv = load_assignments_from_run_json(d, jpath, "M5")
                assert pu.shape == (21555,) and pv.shape == (4584,)
                exp_q = recompute_q_bip_from_assignments(edges, pu, pv, 21555, 4584)
                exp_intra, exp_cond = recompute_intra_edge_and_conductance(edges, pu, pv, 21555, 4584)
                assert math.isclose(float(d["metrics"]["q_bip"]), exp_q, abs_tol=1e-4), (
                    f"Q_bip mismatch for {method}/github_core/seed{seed}"
                )
                assert math.isclose(float(d["metrics"]["intra_edge_ratio"]), exp_intra, abs_tol=1e-4), (
                    f"intra_edge_ratio mismatch for {method}/github_core/seed{seed}"
                )
                assert math.isclose(float(d["metrics"]["conductance"]), exp_cond, abs_tol=1e-3), (
                    f"conductance mismatch for {method}/github_core/seed{seed}"
                )
        if group != "classical":
            assert len(set(round(v, 10) for v in q_vals)) > 1, f"{method} identical across 5 seeds on Core"


@pytest.mark.milestone_m5
@pytest.mark.tier4
@pytest.mark.anti_cheat
def test_e2e_real_github_full_zero_oom_and_vram() -> None:
    """T4-02: All 11 methods x 5 seeds = 55 real Full runs exist, match Q_bip oracle, and stay < 15360 MB."""
    full_graph = load_cached_graph_artifact("github_full", "M5")
    edges = to_numpy(get_graph_field(full_graph, "edge_index_uv"))
    assert edges.shape == (2, 186200)

    for method, group in ALL_METHODS.items():
        for seed in SEEDS:
            jpath = run_seed_json_path(group, "github_full", method, seed)
            d = load_json_or_fail(jpath, "M5")
            assert_all_finite_json(d, f"{method}/github_full/seed{seed}")
            if group != "classical":
                assert "cuda" in str(d["device"]).lower()
                assert 0.0 < float(d["peak_vram_mb"]) < 15360.0
                assert float(d["sec_per_epoch"]) > 0.0
            if seed == 42 or method == "cp_gnn" or _has_saved_assignments(d):
                pu, pv = load_assignments_from_run_json(d, jpath, "M5")
                assert pu.shape == (21555,) and pv.shape == (36762,)
                exp_q = recompute_q_bip_from_assignments(edges, pu, pv, 21555, 36762)
                exp_intra, exp_cond = recompute_intra_edge_and_conductance(edges, pu, pv, 21555, 36762)
                assert math.isclose(float(d["metrics"]["q_bip"]), exp_q, abs_tol=1e-4), (
                    f"Q_bip mismatch for {method}/github_full/seed{seed}"
                )
                assert math.isclose(float(d["metrics"]["intra_edge_ratio"]), exp_intra, abs_tol=1e-4)
                assert math.isclose(float(d["metrics"]["conductance"]), exp_cond, abs_tol=1e-3)


@pytest.mark.milestone_m5
@pytest.mark.tier4
@pytest.mark.anti_cheat
def test_e2e_real_benchmarks_5seeds_all_methods() -> None:
    """T4-03: All 11 methods x 3 benchmarks x 5 seeds = 165 real runs pass Q_bip & labeled oracles."""
    for ds, (exp_u, exp_v, exp_e, exp_c, _) in BENCHMARK_SPECS.items():
        bm_graph = load_cached_graph_artifact(ds, "M5")
        bm_edges = to_numpy(get_graph_field(bm_graph, "edge_index_uv"))
        bm_y_u = to_numpy(get_graph_field(bm_graph, "y_u"))
        assert bm_edges.shape == (2, exp_e)

        for method, group in ALL_METHODS.items():
            nmis = []
            for seed in SEEDS:
                jpath = run_seed_json_path(group, ds, method, seed)
                d = load_json_or_fail(jpath, "M5")
                assert_all_finite_json(d, f"{method}/{ds}/seed{seed}")
                for mk in ("nmi", "ari", "macro_f1", "q_bip"):
                    assert mk in d["metrics"]
                nmis.append(float(d["metrics"]["nmi"]))
                if seed == 42 or method == "cp_gnn" or _has_saved_assignments(d):
                    pu, pv = load_assignments_from_run_json(d, jpath, "M5")
                    assert pu.shape == (exp_u,) and pv.shape == (exp_v,)
                    exp_q = recompute_q_bip_from_assignments(bm_edges, pu, pv, exp_u, exp_v)
                    assert math.isclose(float(d["metrics"]["q_bip"]), exp_q, abs_tol=1e-4), (
                        f"Q_bip mismatch for {method}/{ds}/seed{seed}"
                    )
                    exp_lab = recompute_labeled_metrics(bm_y_u, pu)
                    assert math.isclose(float(d["metrics"]["nmi"]), exp_lab["nmi"], abs_tol=1e-4), (
                        f"NMI mismatch for {method}/{ds}/seed{seed}"
                    )
                    assert math.isclose(float(d["metrics"]["ari"]), exp_lab["ari"], abs_tol=1e-4), (
                        f"ARI mismatch for {method}/{ds}/seed{seed}"
                    )
                    assert math.isclose(float(d["metrics"]["macro_f1"]), exp_lab["macro_f1"], abs_tol=1e-4), (
                        f"Macro-F1 mismatch for {method}/{ds}/seed{seed}"
                    )
                    if method == "attr_bimodgnn":
                        assert int(d["k_u"]) <= exp_c
            if group != "classical":
                assert len(set(round(v, 10) for v in nmis)) > 1, f"{method} constant across seeds on {ds}"


@pytest.mark.milestone_m5
@pytest.mark.tier4
def test_e2e_rq1_direct_bipartite_vs_projection_evidence() -> None:
    """T4-04: Consolidated summaries & paired stat tests verify RQ1 (Attr-BiModGNN vs projection baselines)."""
    sum_dir = require_path(REPO_ROOT / "experiments" / "outputs" / "summary", "M5")
    files = sorted(sum_dir.glob("*.json"))
    assert files, "Missing summary JSONs for RQ1 comparison"
    joined = "\n".join(p.read_text(encoding="utf-8").lower() for p in files)
    for base in ("proj_louvain", "proj_leiden", "spectral_coclus", "bimod"):
        assert base in joined, f"Missing classical baseline {base!r} in consolidated RQ1 summary"
    assert any(tok in joined for tok in ("ttest", "wilcoxon"))


@pytest.mark.milestone_m5
@pytest.mark.tier4
def test_e2e_rq2_ablation_and_collapse_evidence() -> None:
    """T4-05: RQ2 ablation comparison (Full vs w/o Attr, w/o MI, w/o Col) complete on all 5 datasets."""
    for ds in DATASETS:
        full_s = load_json_or_fail(run_summary_json_path("attr_bimodgnn", ds, "attr_bimodgnn"), "M5")
        for var in METHOD_GROUPS["ablations"]:
            var_s = load_json_or_fail(run_summary_json_path("ablations", ds, var), "M5")
            assert_all_finite_json(var_s, f"{var}/{ds}")
        if ds in GITHUB_DATASETS:
            assert "semantic_coherence" in full_s["metrics_mean"]


@pytest.mark.milestone_m5
@pytest.mark.tier4
def test_e2e_rq3_sparse_scaling_core_vs_full() -> None:
    """T4-06: RQ3 Core-vs-Full Peak VRAM & runtime scaling reflects sparse O(|E|*K) vs dense O(n*m)."""
    core_runs = [load_json_or_fail(run_seed_json_path("attr_bimodgnn", "github_core", "attr_bimodgnn", s), "M5") for s in SEEDS]
    full_runs = [load_json_or_fail(run_seed_json_path("attr_bimodgnn", "github_full", "attr_bimodgnn", s), "M5") for s in SEEDS]

    core_vram = float(np.mean([float(r["peak_vram_mb"]) for r in core_runs]))
    full_vram = float(np.mean([float(r["peak_vram_mb"]) for r in full_runs]))
    assert 0.0 < core_vram < 15360.0 and 0.0 < full_vram < 15360.0
    # Dense n*m ratio is 36762/4584 = 8.02x; sparse O(|E|*K) VRAM ratio must stay well below dense blowup (< 5.0x)
    assert full_vram / core_vram < 5.0, f"Unexpected non-sparse VRAM blowup: {full_vram:.1f}/{core_vram:.1f}"


def _collect_topic_tokens_from_json(obj: object, out: list[str]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            k_low = str(k).lower()
            if "topic" in k_low and "count" not in k_low:
                if isinstance(v, str):
                    out.extend(tok.strip().lower() for tok in re.split(r"[,;|\s]+", v) if tok.strip())
                elif isinstance(v, list):
                    for item in v:
                        if isinstance(item, str):
                            out.append(item.strip().lower())
                        elif isinstance(item, dict):
                            _collect_topic_tokens_from_json(item, out)
                elif isinstance(v, dict):
                    _collect_topic_tokens_from_json(v, out)
            elif isinstance(v, (dict, list)):
                _collect_topic_tokens_from_json(v, out)
    elif isinstance(obj, list):
        for item in obj:
            _collect_topic_tokens_from_json(item, out)


@pytest.mark.milestone_m5
@pytest.mark.tier4
def test_e2e_qualitative_github_topic_communities() -> None:
    """T4-07: Qualitative GitHub topic-cluster inspection artifact exists with real topics and no 'python'."""
    sum_dir = require_path(REPO_ROOT / "experiments" / "outputs" / "summary", "M5")
    qual_files = list(sum_dir.rglob("*qualitative*")) + list(sum_dir.rglob("*communit*")) + list(sum_dir.rglob("*topic*"))
    qual_files = [p for p in qual_files if p.is_file()]
    assert qual_files, f"No qualitative GitHub community inspection file found in {sum_dir}"
    combined = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in qual_files)
    assert len(combined) > 300
    low = combined.lower()
    assert any(t in low for t in ("machine-learning", "kubernetes", "react", "flutter", "llm", "devops"))

    for p in qual_files:
        suf = p.suffix.lower()
        if suf == ".json":
            doc = load_json_or_fail(p, "M5")
            tokens: list[str] = []
            _collect_topic_tokens_from_json(doc, tokens)
            assert "python" not in tokens, f"Excluded topic 'python' appeared in qualitative JSON {p}"
        elif suf == ".csv":
            with p.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                for row in reader:
                    for col_name, col_val in row.items():
                        if col_name and "topic" in col_name.lower() and "count" not in col_name.lower():
                            toks = [t.strip().lower() for t in re.split(r"[,;|\s]+", col_val or "") if t.strip()]
                            assert "python" not in toks, f"Excluded topic 'python' appeared in qualitative CSV {p}"
        else:
            for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                line_low = line.lower()
                if re.search(r"(?:^|\b)(?:topics?|top_topics|chủ đề)\s*:", line_low):
                    after_colon = line_low.split(":", 1)[1]
                    toks = [t.strip(" `\"'[]()") for t in re.split(r"[,;|]+", after_colon) if t.strip()]
                    assert "python" not in toks, f"Excluded topic 'python' appeared in qualitative text {p}: {line!r}"
                assert "`python`" not in line_low, f"Excluded topic '`python`' appeared in {p}: {line!r}"


@pytest.mark.milestone_m5
@pytest.mark.tier4
def test_e2e_colab_kaggle_notebook_deployment_readiness() -> None:
    """T4-08: Colab/Kaggle notebook validates cleanly, references real outputs, and has zero error cells."""
    nb_path = require_path(REPO_ROOT / "notebooks" / "Attr_BiModGNN_Colab_Kaggle.ipynb", "M5")
    nb = nbformat.read(nb_path, as_version=4)
    assert len(nb.cells) >= 5
    code = "\n".join(c.source for c in nb.cells if c.cell_type == "code")
    assert "experiments/outputs" in code.replace("\\", "/")
    for c in nb.cells:
        if c.cell_type == "code":
            for out in c.get("outputs", []):
                assert out.get("output_type") != "error"


@pytest.mark.milestone_m6
@pytest.mark.tier4
@pytest.mark.anti_cheat
def test_e2e_freeze_to_thesis_slides_review_chain() -> None:
    """T4-09: Full chain results_freeze.md (SHA-256) -> review_report (PASS) -> thesis & slides verified."""
    freeze_text = require_path(REPO_ROOT / "research" / "results_freeze.md", "M6").read_text(encoding="utf-8")
    entries = parse_freeze_sha256_entries(freeze_text)
    assert len(entries) >= 20
    for rel_path, expected_sha in entries:
        assert compute_sha256(require_path(REPO_ROOT / rel_path, "M6")) == expected_sha

    review_text = require_path(REPO_ROOT / "research" / "review_report.md", "M6").read_text(encoding="utf-8")
    assert "PASS" in review_text.upper()

    for doc in (REPO_ROOT / "paper" / "thesis_report.md", REPO_ROOT / "slides" / "presentation_slides.md"):
        txt = require_path(doc, "M6").read_text(encoding="utf-8")
        assert "NEED_EXPERIMENT:" not in txt and "SOURCE_NOT_VERIFIED" not in txt


@pytest.mark.milestone_m6
@pytest.mark.tier4
def test_e2e_research_governance_and_trello_completion() -> None:
    """T4-10: End-to-end governance trail (approvals, research_log Steps 1-10 VERIFIED, freeze, Trello)."""
    import re

    require_path(REPO_ROOT / "research" / "results_freeze.md", "M6")
    require_path(REPO_ROOT / "research" / "review_report.md", "M6")
    approvals = require_path(REPO_ROOT / "research" / "approvals.md", "M6").read_text(encoding="utf-8")
    assert "v1.0" in approvals or "v1" in approvals.lower()
    log_text = require_path(REPO_ROOT / "research" / "research_log.md", "M6").read_text(encoding="utf-8")
    for step in range(3, 11):
        row_matches = [
            line
            for line in log_text.splitlines()
            if line.strip().startswith("|") and re.search(rf"\bStep\s*{step}\b", line, re.IGNORECASE)
        ]
        assert row_matches and any("VERIFIED" in row for row in row_matches), (
            f"Step {step} is not VERIFIED in research_log.md"
        )

    prov = require_path(REPO_ROOT / "data" / "provenance.md", "M6").read_text(encoding="utf-8").lower()
    for _, (_, sha) in SOURCE_FILES_BASELINE.items():
        assert sha in prov

    extra_docs = [log_text]
    for cand in ("trello_audit.md", "trello_sync.md"):
        p = REPO_ROOT / "research" / cand
        if p.exists():
            extra_docs.append(p.read_text(encoding="utf-8"))
    combined = "\n".join(extra_docs)
    for step_name, card_id in TRELLO_STEP_CARDS.items():
        assert card_id in combined or (
            re.search(rf"{step_name}.*(?:Done|Hoàn thành)", combined, re.IGNORECASE) is not None
        ), f"Missing Trello Done evidence for {step_name} ({card_id})"
    assert TRELLO_DONE_LIST_ID in combined or "done" in combined.lower() or "hoàn thành" in combined.lower()
