"""E2E tests for Area A5 (Academic Benchmarks) and Area A6 (Evaluation Metrics & Statistical Tests)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import io as sio
from scipy import stats as sp_stats

from tests.e2e.conftest import (
    BENCHMARK_SPECS,
    REPO_ROOT,
    SEEDS,
    assert_all_finite_json,
    call_public_fn_flex,
    get_graph_field,
    import_first_public_symbol,
    load_cached_graph_artifact,
    load_json_or_fail,
    recompute_intra_edge_and_conductance,
    recompute_labeled_metrics,
    recompute_pairwise_stability,
    recompute_q_bip_from_assignments,
    recompute_semantic_coherence,
    require_path,
    run_summary_json_path,
    to_numpy,
)


def _extract_metric_value(result: object, keys: tuple[str, ...]) -> float:
    if isinstance(result, (int, float, np.floating)):
        return float(result)
    if isinstance(result, dict):
        for k in keys:
            if k in result and result[k] is not None:
                return float(result[k])
    for k in keys:
        if hasattr(result, k) and getattr(result, k) is not None:
            return float(getattr(result, k))
    raise AssertionError(f"Expected one of {keys} in evaluator result {result!r}")


# =============================================================================
# Area A5 — Academic Benchmarks (Tier 1: 5, Tier 2: 5)
# =============================================================================


@pytest.mark.milestone_m2
@pytest.mark.tier1
@pytest.mark.area_a5
def test_webkb_mat_and_loaded_contract() -> None:
    """T1-A5-01: WebKB4.mat exists and loads as (4199, 1000, 342882 E, 4 classes)."""
    exp_u, exp_v, exp_e, exp_c, mat_name = BENCHMARK_SPECS["webkb"]
    mat_path = require_path(REPO_ROOT / "data" / "benchmarks" / mat_name, "M2")
    mat = sio.loadmat(mat_path)
    assert mat["fea"].shape == (exp_u, exp_v)

    graph = load_cached_graph_artifact("webkb", "M2")
    assert int(get_graph_field(graph, "num_u")) == exp_u
    assert int(get_graph_field(graph, "num_v")) == exp_v
    assert int(get_graph_field(graph, "num_classes")) == exp_c
    edges = to_numpy(get_graph_field(graph, "edge_index_uv"))
    assert edges.shape == (2, exp_e)
    y_u = to_numpy(get_graph_field(graph, "y_u"))
    assert y_u.shape == (exp_u,)


@pytest.mark.milestone_m2
@pytest.mark.tier1
@pytest.mark.area_a5
def test_wisconsin_mat_and_loaded_contract() -> None:
    """T1-A5-02: WebKB_wisconsin.mat exists and loads as (265, 1703, 25479 E, 5 classes)."""
    exp_u, exp_v, exp_e, exp_c, mat_name = BENCHMARK_SPECS["wisconsin"]
    mat_path = require_path(REPO_ROOT / "data" / "benchmarks" / mat_name, "M2")
    mat = sio.loadmat(mat_path)
    assert mat["fea"].shape == (exp_u, exp_v)

    graph = load_cached_graph_artifact("wisconsin", "M2")
    assert int(get_graph_field(graph, "num_u")) == exp_u
    assert int(get_graph_field(graph, "num_v")) == exp_v
    assert int(get_graph_field(graph, "num_classes")) == exp_c
    edges = to_numpy(get_graph_field(graph, "edge_index_uv"))
    assert edges.shape == (2, exp_e)
    y_u = to_numpy(get_graph_field(graph, "y_u"))
    assert y_u.shape == (exp_u,)


@pytest.mark.milestone_m2
@pytest.mark.tier1
@pytest.mark.area_a5
def test_imdb_coin_mat_and_loaded_contract() -> None:
    """T1-A5-03: IMDb_movies_keywords.mat exists and loads as (617, 1878, 20156 E, 17 classes)."""
    exp_u, exp_v, exp_e, exp_c, mat_name = BENCHMARK_SPECS["imdb"]
    mat_path = require_path(REPO_ROOT / "data" / "benchmarks" / mat_name, "M2")
    mat = sio.loadmat(mat_path)
    assert mat["fea"].shape == (exp_u, exp_v)

    graph = load_cached_graph_artifact("imdb", "M2")
    assert int(get_graph_field(graph, "num_u")) == exp_u
    assert int(get_graph_field(graph, "num_v")) == exp_v
    assert int(get_graph_field(graph, "num_classes")) == exp_c
    edges = to_numpy(get_graph_field(graph, "edge_index_uv"))
    assert edges.shape == (2, exp_e)
    y_u = to_numpy(get_graph_field(graph, "y_u"))
    assert y_u.shape == (exp_u,)


@pytest.mark.milestone_m2
@pytest.mark.tier1
@pytest.mark.area_a5
def test_benchmark_label_distribution_non_empty() -> None:
    """T1-A5-04: All benchmark classes are non-empty, int64, and match .mat ground-truth counts."""
    for ds, (exp_u, _, _, exp_c, mat_name) in BENCHMARK_SPECS.items():
        mat_path = require_path(REPO_ROOT / "data" / "benchmarks" / mat_name, "M2")
        mat = sio.loadmat(mat_path)
        raw_gnd = np.asarray(mat["gnd"]).ravel().astype(np.int64)

        graph = load_cached_graph_artifact(ds, "M2")
        y_u = to_numpy(get_graph_field(graph, "y_u"))
        assert np.issubdtype(y_u.dtype, np.integer)
        assert y_u.shape == (exp_u,)
        assert set(y_u.tolist()) == set(range(exp_c))
        _, raw_counts = np.unique(raw_gnd, return_counts=True)
        _, y_counts = np.unique(y_u, return_counts=True)
        assert sorted(raw_counts.tolist()) == sorted(y_counts.tolist())


@pytest.mark.milestone_m2
@pytest.mark.tier1
@pytest.mark.area_a5
def test_benchmark_graph_bipartite_degrees() -> None:
    """T1-A5-05: Benchmark edge_index_uv matches unweighted nonzero counts of .mat fea matrix."""
    for ds, (exp_u, exp_v, exp_e, _, mat_name) in BENCHMARK_SPECS.items():
        mat_path = require_path(REPO_ROOT / "data" / "benchmarks" / mat_name, "M2")
        mat = sio.loadmat(mat_path)
        fea = mat["fea"]
        nnz = int(fea.nnz) if hasattr(fea, "nnz") else int(np.count_nonzero(fea))
        assert nnz == exp_e

        graph = load_cached_graph_artifact(ds, "M2")
        edges = to_numpy(get_graph_field(graph, "edge_index_uv")).astype(np.int64)
        assert edges.shape == (2, exp_e)
        assert int(edges[0].min()) >= 0 and int(edges[0].max()) < exp_u
        assert int(edges[1].min()) >= 0 and int(edges[1].max()) < exp_v
        encoded = edges[0] * exp_v + edges[1]
        assert np.unique(encoded).size == exp_e


@pytest.mark.milestone_m2
@pytest.mark.tier2
@pytest.mark.area_a5
def test_imdb_not_confused_with_hin_3cls_or_4cls() -> None:
    """T2-A5-01: Loaded IMDB benchmark is COIN bipartite 617x1878 (17 classes), not 3/4-cls HIN."""
    graph = load_cached_graph_artifact("imdb", "M2")
    num_u = int(get_graph_field(graph, "num_u"))
    num_v = int(get_graph_field(graph, "num_v"))
    num_classes = int(get_graph_field(graph, "num_classes"))
    assert num_u == 617 and num_v == 1878
    assert num_classes == 17 and num_classes not in (3, 4)


@pytest.mark.milestone_m2
@pytest.mark.tier2
@pytest.mark.area_a5
def test_wisconsin_5_classes_not_coin_p6_typo() -> None:
    """T2-A5-02: Wisconsin benchmark has 5 classes (rejecting COIN p.6 typo of 3 classes)."""
    graph = load_cached_graph_artifact("wisconsin", "M2")
    y_u = to_numpy(get_graph_field(graph, "y_u"))
    assert int(get_graph_field(graph, "num_classes")) == 5
    assert len(np.unique(y_u)) == 5


@pytest.mark.milestone_m2
@pytest.mark.tier2
@pytest.mark.area_a5
def test_benchmark_labels_contiguous_zero_based() -> None:
    """T2-A5-03: All 3 benchmarks convert 1-based .mat gnd labels to contiguous [0..K-1]."""
    for ds, (_, _, _, exp_c, _) in BENCHMARK_SPECS.items():
        graph = load_cached_graph_artifact(ds, "M2")
        y_u = to_numpy(get_graph_field(graph, "y_u"))
        assert int(y_u.min()) == 0
        assert int(y_u.max()) == exp_c - 1
        assert set(y_u.tolist()) == set(range(exp_c))


@pytest.mark.milestone_m2
@pytest.mark.tier2
@pytest.mark.area_a5
def test_benchmark_sparse_edge_weights_valid() -> None:
    """T2-A5-04: Wisconsin 77 zero-degree cols and non-binary WebKB/IMDB entries binarize cleanly."""
    # Verify Wisconsin raw .mat indeed has 77 zero-degree columns and loaded edge_index handles it
    w_mat = sio.loadmat(require_path(REPO_ROOT / "data" / "benchmarks" / "WebKB_wisconsin.mat", "M2"))
    col_deg = np.asarray((w_mat["fea"] != 0).sum(axis=0)).ravel()
    assert int((col_deg == 0).sum()) == 77

    for ds, (exp_u, exp_v, exp_e, _, _) in BENCHMARK_SPECS.items():
        graph = load_cached_graph_artifact(ds, "M2")
        edges = to_numpy(get_graph_field(graph, "edge_index_uv"))
        assert edges.shape == (2, exp_e)
        assert int(get_graph_field(graph, "num_u")) == exp_u
        assert int(get_graph_field(graph, "num_v")) == exp_v


@pytest.mark.milestone_m2
@pytest.mark.tier2
@pytest.mark.area_a5
def test_missing_benchmark_file_raises_explicit_error() -> None:
    """T2-A5-05: Requesting an unknown benchmark name raises ValueError or FileNotFoundError."""
    loader = import_first_public_symbol(
        ("src.data.benchmarks", "src.data"),
        ("load_benchmark", "load_bipartite_graph", "load_dataset"),
        "M2",
    )
    with pytest.raises((ValueError, FileNotFoundError)):
        loader("nonexistent_benchmark_xyz")


# =============================================================================
# Area A6 — Evaluation Metrics & Statistical Tests (Tier 1: 6, Tier 2: 6)
# =============================================================================


@pytest.mark.milestone_m3
@pytest.mark.tier1
@pytest.mark.area_a6
def test_q_bip_exact_analytical_match() -> None:
    """T1-A6-01: Public q_bip evaluator matches independent scipy.sparse Barber formula within 1e-6."""
    fn = import_first_public_symbol(
        ("src.eval.metrics", "src.eval"),
        ("compute_q_bip", "q_bip", "bipartite_modularity", "evaluate_partition", "evaluate_bipartite_metrics"),
        "M3",
    )
    # 4x4 bipartite graph with two disjoint 2x2 cliques + 1 cross edge
    edges = np.array([[0, 0, 1, 1, 2, 2, 3, 3, 0], [0, 1, 0, 1, 2, 3, 2, 3, 2]], dtype=np.int64)
    pred_u = np.array([0, 0, 1, 1], dtype=np.int64)
    pred_v = np.array([0, 0, 1, 1], dtype=np.int64)

    expected = recompute_q_bip_from_assignments(edges, pred_u, pred_v, 4, 4)
    res = call_public_fn_flex(
        fn,
        edge_index_uv=edges,
        pred_u=pred_u,
        pred_v=pred_v,
        num_u=4,
        num_v=4,
    )
    actual = _extract_metric_value(res, ("q_bip", "Q_bip", "modularity"))
    assert math.isclose(actual, expected, abs_tol=1e-6), f"{actual} != {expected}"


@pytest.mark.milestone_m3
@pytest.mark.tier1
@pytest.mark.area_a6
def test_intra_edge_and_conductance_bounds() -> None:
    """T1-A6-02: Public intra_edge_ratio & conductance match exact [0, 1] values on block graph."""
    eval_fn = import_first_public_symbol(
        ("src.eval.metrics", "src.eval"),
        ("evaluate_partition", "evaluate_bipartite_metrics", "compute_structural_metrics", "compute_all_metrics"),
        "M3",
    )
    # Purely disjoint 2x2 + 2x2 blocks -> intra_edge == 1.0, conductance == 0.0
    edges = np.array([[0, 0, 1, 1, 2, 2, 3, 3], [0, 1, 0, 1, 2, 3, 2, 3]], dtype=np.int64)
    pred_u = np.array([0, 0, 1, 1], dtype=np.int64)
    pred_v = np.array([0, 0, 1, 1], dtype=np.int64)

    exp_intra, exp_cond = recompute_intra_edge_and_conductance(edges, pred_u, pred_v, 4, 4)
    res = call_public_fn_flex(
        eval_fn,
        edge_index_uv=edges,
        pred_u=pred_u,
        pred_v=pred_v,
        num_u=4,
        num_v=4,
    )
    act_intra = _extract_metric_value(res, ("intra_edge_ratio", "intra_edge"))
    act_cond = _extract_metric_value(res, ("conductance", "avg_conductance"))
    assert math.isclose(act_intra, exp_intra, abs_tol=1e-6)
    assert math.isclose(act_cond, exp_cond, abs_tol=1e-6)
    assert 0.0 <= act_intra <= 1.0 and 0.0 <= act_cond <= 1.0


@pytest.mark.milestone_m3
@pytest.mark.tier1
@pytest.mark.area_a6
def test_independent_semantic_coherence_metric() -> None:
    """T1-A6-03: Tight semantic clusters score strictly higher coherence than mixed random clusters."""
    coh_fn = import_first_public_symbol(
        ("src.eval.metrics", "src.eval"),
        ("compute_semantic_coherence", "semantic_coherence", "evaluate_semantic_coherence"),
        "M3",
    )
    # 2 orthogonal clusters of 3 U and 2 V nodes each
    coh_u = np.array(
        [[1, 0, 0], [1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 1, 0], [0, 1, 0]],
        dtype=np.float32,
    )
    coh_v = np.array([[1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 1, 0]], dtype=np.float32)

    tight_u = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
    tight_v = np.array([0, 0, 1, 1], dtype=np.int64)
    mixed_u = np.array([0, 1, 0, 1, 0, 1], dtype=np.int64)
    mixed_v = np.array([1, 0, 0, 1], dtype=np.int64)

    s_tight = _extract_metric_value(
        call_public_fn_flex(coh_fn, coherence_u=coh_u, coherence_v=coh_v, pred_u=tight_u, pred_v=tight_v),
        ("semantic_coherence", "coherence"),
    ) if isinstance(
        call_public_fn_flex(coh_fn, coherence_u=coh_u, coherence_v=coh_v, pred_u=tight_u, pred_v=tight_v),
        dict,
    ) else float(call_public_fn_flex(coh_fn, coherence_u=coh_u, coherence_v=coh_v, pred_u=tight_u, pred_v=tight_v))

    s_mixed_raw = call_public_fn_flex(coh_fn, coherence_u=coh_u, coherence_v=coh_v, pred_u=mixed_u, pred_v=mixed_v)
    s_mixed = _extract_metric_value(s_mixed_raw, ("semantic_coherence", "coherence")) if isinstance(s_mixed_raw, dict) else float(s_mixed_raw)

    assert -1.0 <= s_mixed <= 1.0 and -1.0 <= s_tight <= 1.0
    assert s_tight > s_mixed + 0.5
    assert math.isclose(
        s_tight,
        recompute_semantic_coherence(coh_u, coh_v, tight_u, tight_v),
        abs_tol=0.15,
    )


@pytest.mark.milestone_m3
@pytest.mark.tier1
@pytest.mark.area_a6
def test_labeled_metrics_nmi_ari_hungarian_f1() -> None:
    """T1-A6-04: Permuted ground-truth labels yield NMI=1.0, ARI=1.0, Hungarian Macro-F1=1.0."""
    fn = import_first_public_symbol(
        ("src.eval.metrics", "src.eval"),
        ("compute_labeled_metrics", "evaluate_labeled_metrics", "labeled_clustering_metrics"),
        "M3",
    )
    y_true = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2], dtype=np.int64)
    y_perm = (y_true + 1) % 3
    res = call_public_fn_flex(fn, y_true=y_true, pred_u=y_perm, y_pred=y_perm)
    assert math.isclose(_extract_metric_value(res, ("nmi", "NMI")), 1.0, abs_tol=1e-6)
    assert math.isclose(_extract_metric_value(res, ("ari", "ARI")), 1.0, abs_tol=1e-6)
    assert math.isclose(_extract_metric_value(res, ("macro_f1", "f1", "Macro-F1")), 1.0, abs_tol=1e-6)


@pytest.mark.milestone_m3
@pytest.mark.tier1
@pytest.mark.area_a6
def test_five_seed_pairwise_stability_metric() -> None:
    """T1-A6-05: 5-seed pairwise stability averages 10 pairs and equals 1.0 for identical partitions."""
    fn = import_first_public_symbol(
        ("src.eval.metrics", "src.eval.stats", "src.eval"),
        ("compute_stability", "compute_pairwise_stability", "pairwise_stability"),
        "M3",
    )
    base = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)
    same_5 = [base.copy() for _ in SEEDS]
    res_same = call_public_fn_flex(fn, preds=same_5, partitions=same_5)
    assert math.isclose(_extract_metric_value(res_same, ("stability_ari", "ari")), 1.0, abs_tol=1e-6)
    assert math.isclose(_extract_metric_value(res_same, ("stability_nmi", "nmi")), 1.0, abs_tol=1e-6)

    varied = [
        base,
        np.array([0, 0, 1, 2, 2, 2], dtype=np.int64),
        np.array([0, 1, 1, 1, 2, 2], dtype=np.int64),
        base,
        np.array([0, 0, 1, 1, 2, 1], dtype=np.int64),
    ]
    exp_ari, exp_nmi = recompute_pairwise_stability(varied)
    res_var = call_public_fn_flex(fn, preds=varied, partitions=varied)
    assert math.isclose(_extract_metric_value(res_var, ("stability_ari", "ari")), exp_ari, abs_tol=1e-5)
    assert math.isclose(_extract_metric_value(res_var, ("stability_nmi", "nmi")), exp_nmi, abs_tol=1e-5)


@pytest.mark.milestone_m3
@pytest.mark.tier1
@pytest.mark.area_a6
def test_statistical_aggregation_and_tests() -> None:
    """T1-A6-06: src.eval.stats computes exact mean, std, paired t-test, and Wilcoxon p-values."""
    fn = import_first_public_symbol(
        ("src.eval.stats", "src.eval"),
        ("paired_significance_test", "compare_metric_vectors", "compute_paired_tests", "summarize_paired"),
        "M3",
    )
    a = np.array([0.55, 0.56, 0.54, 0.57, 0.55], dtype=np.float64)
    b = np.array([0.45, 0.44, 0.46, 0.45, 0.43], dtype=np.float64)
    exp_t = float(sp_stats.ttest_rel(a, b).pvalue)
    exp_w = float(sp_stats.wilcoxon(a, b).pvalue)

    res = call_public_fn_flex(fn, a=a, b=b, x=a, y=b, values_a=a, values_b=b)
    p_t = _extract_metric_value(res, ("p_ttest", "paired_ttest_p", "ttest_p"))
    p_w = _extract_metric_value(res, ("p_wilcoxon", "wilcoxon_p"))
    assert math.isclose(p_t, exp_t, abs_tol=1e-6)
    assert math.isclose(p_w, exp_w, abs_tol=1e-6)
    assert p_w >= 0.0625 - 1e-9  # mathematical lower bound for two-sided Wilcoxon at n=5


@pytest.mark.milestone_m3
@pytest.mark.tier2
@pytest.mark.area_a6
def test_evaluator_m0_empty_graph_raises_value_error() -> None:
    """T2-A6-01: Evaluating partition on empty edge set (M=0) raises ValueError."""
    fn = import_first_public_symbol(
        ("src.eval.metrics", "src.eval"),
        ("compute_q_bip", "q_bip", "evaluate_partition", "evaluate_bipartite_metrics"),
        "M3",
    )
    with pytest.raises(ValueError):
        call_public_fn_flex(
            fn,
            edge_index_uv=np.zeros((2, 0), dtype=np.int64),
            pred_u=np.array([0, 1], dtype=np.int64),
            pred_v=np.array([0, 1], dtype=np.int64),
            num_u=2,
            num_v=2,
        )


@pytest.mark.milestone_m3
@pytest.mark.tier2
@pytest.mark.area_a6
def test_evaluator_k1_trivial_collapse_yields_zero_qbip() -> None:
    """T2-A6-02: Single-cluster collapse yields Q_bip == 0.0, intra_edge == 1.0, NMI/ARI == 0.0."""
    eval_fn = import_first_public_symbol(
        ("src.eval.metrics", "src.eval"),
        ("evaluate_partition", "evaluate_bipartite_metrics", "compute_all_metrics"),
        "M3",
    )
    edges = np.array([[0, 0, 1, 2, 3], [0, 1, 1, 2, 3]], dtype=np.int64)
    pred_u = np.zeros(4, dtype=np.int64)
    pred_v = np.zeros(4, dtype=np.int64)
    y_true = np.array([0, 0, 1, 1], dtype=np.int64)

    res = call_public_fn_flex(
        eval_fn,
        edge_index_uv=edges,
        pred_u=pred_u,
        pred_v=pred_v,
        num_u=4,
        num_v=4,
        y_true=y_true,
    )
    assert math.isclose(_extract_metric_value(res, ("q_bip", "Q_bip")), 0.0, abs_tol=1e-7)
    assert math.isclose(_extract_metric_value(res, ("intra_edge_ratio", "intra_edge")), 1.0, abs_tol=1e-7)
    assert math.isfinite(_extract_metric_value(res, ("conductance", "avg_conductance")))

    lab_fn = import_first_public_symbol(
        ("src.eval.metrics", "src.eval"),
        ("compute_labeled_metrics", "evaluate_labeled_metrics"),
        "M3",
    )
    lab = call_public_fn_flex(lab_fn, y_true=y_true, pred_u=pred_u, y_pred=pred_u)
    assert math.isclose(_extract_metric_value(lab, ("nmi", "NMI")), 0.0, abs_tol=1e-7)
    assert math.isclose(_extract_metric_value(lab, ("ari", "ARI")), 0.0, abs_tol=1e-7)


@pytest.mark.milestone_m3
@pytest.mark.tier2
@pytest.mark.area_a6
def test_metrics_invariant_to_cluster_id_permutation() -> None:
    """T2-A6-03: Simultaneous label bijection on pred_u/pred_v leaves all metrics unchanged."""
    eval_fn = import_first_public_symbol(
        ("src.eval.metrics", "src.eval"),
        ("evaluate_partition", "evaluate_bipartite_metrics", "compute_all_metrics"),
        "M3",
    )
    edges = np.array([[0, 0, 1, 2, 2, 3, 4, 5], [0, 1, 1, 2, 3, 3, 0, 2]], dtype=np.int64)
    pu = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)
    pv = np.array([0, 1, 1, 2], dtype=np.int64)
    perm = np.array([7, 3, 11], dtype=np.int64)

    r1 = call_public_fn_flex(eval_fn, edge_index_uv=edges, pred_u=pu, pred_v=pv, num_u=6, num_v=4)
    r2 = call_public_fn_flex(eval_fn, edge_index_uv=edges, pred_u=perm[pu], pred_v=perm[pv], num_u=6, num_v=4)
    for keys in (("q_bip",), ("intra_edge_ratio",), ("conductance",)):
        assert math.isclose(_extract_metric_value(r1, keys), _extract_metric_value(r2, keys), abs_tol=1e-6)

    # Also verify rectangular Hungarian Macro-F1 with K_pred=1 and K_pred=40 on 17 classes
    lab_fn = import_first_public_symbol(
        ("src.eval.metrics", "src.eval"),
        ("compute_labeled_metrics", "evaluate_labeled_metrics"),
        "M3",
    )
    y_17 = np.repeat(np.arange(17), 3)
    for k_pred in (1, 40):
        pred_rect = np.arange(len(y_17)) % k_pred
        lab = call_public_fn_flex(lab_fn, y_true=y_17, pred_u=pred_rect, y_pred=pred_rect)
        f1_val = _extract_metric_value(lab, ("macro_f1", "f1"))
        assert 0.0 <= f1_val <= 1.0


@pytest.mark.milestone_m3
@pytest.mark.tier2
@pytest.mark.area_a6
def test_evaluator_rejects_mismatched_lengths_or_nan() -> None:
    """T2-A6-04: Length mismatch in pred_u/num_u or NaN coherence embeddings raises ValueError."""
    eval_fn = import_first_public_symbol(
        ("src.eval.metrics", "src.eval"),
        ("evaluate_partition", "evaluate_bipartite_metrics", "compute_q_bip"),
        "M3",
    )
    edges = np.array([[0, 1], [0, 1]], dtype=np.int64)
    with pytest.raises(ValueError):
        call_public_fn_flex(
            eval_fn,
            edge_index_uv=edges,
            pred_u=np.array([0, 1, 0], dtype=np.int64),
            pred_v=np.array([0, 1], dtype=np.int64),
            num_u=2,
            num_v=2,
        )

    coh_fn = import_first_public_symbol(
        ("src.eval.metrics", "src.eval"),
        ("compute_semantic_coherence", "semantic_coherence", "evaluate_semantic_coherence"),
        "M3",
    )
    bad_u = np.array([[1.0, np.nan], [0.0, 1.0]], dtype=np.float32)
    good_v = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    with pytest.raises(ValueError):
        call_public_fn_flex(
            coh_fn,
            coherence_u=bad_u,
            coherence_v=good_v,
            pred_u=np.array([0, 1]),
            pred_v=np.array([0, 1]),
        )


@pytest.mark.milestone_m3
@pytest.mark.tier2
@pytest.mark.area_a6
def test_stats_handles_zero_variance_ties_in_wilcoxon() -> None:
    """T2-A6-05: Identical 5-seed vectors produce finite JSON-safe stats (p=1.0, no NaN)."""
    fn = import_first_public_symbol(
        ("src.eval.stats", "src.eval"),
        ("paired_significance_test", "compare_metric_vectors", "compute_paired_tests", "summarize_paired"),
        "M3",
    )
    a = np.array([0.50, 0.50, 0.50, 0.50, 0.50], dtype=np.float64)
    res = call_public_fn_flex(fn, a=a, b=a, x=a, y=a, values_a=a, values_b=a)
    p_t = _extract_metric_value(res, ("p_ttest", "paired_ttest_p", "ttest_p"))
    p_w = _extract_metric_value(res, ("p_wilcoxon", "wilcoxon_p"))
    assert math.isfinite(p_t) and math.isfinite(p_w)
    assert math.isclose(p_t, 1.0, abs_tol=1e-6)
    assert math.isclose(p_w, 1.0, abs_tol=1e-6)


@pytest.mark.milestone_m3
@pytest.mark.tier2
@pytest.mark.area_a6
@pytest.mark.anti_cheat
def test_evaluator_semantic_coherence_rejects_circular_encoder() -> None:
    """T2-A6-06: Semantic coherence configuration & cached embeddings are non-circular (not MiniLM)."""
    # Check GitHub summary JSONs if M3+ has run, plus cached coherence metadata from M2
    graph = load_cached_graph_artifact("github_core", "M3")
    meta = get_graph_field(graph, "metadata") or {}
    enc = str(meta.get("coherence_encoder", meta.get("coherence_method", ""))).lower()
    assert enc != "" and "all-minilm-l6-v2" not in enc, f"Circular coherence encoder: {enc!r}"

    summary_path = run_summary_json_path("classical", "github_core", "bimod")
    require_path(summary_path, "M3", "Classical summary for semantic coherence config verification")
    summary = load_json_or_fail(summary_path, "M3")
    assert_all_finite_json(summary, str(summary_path))
    assert "all-minilm-l6-v2" not in str(summary.get("coherence_encoder", "")).lower()
