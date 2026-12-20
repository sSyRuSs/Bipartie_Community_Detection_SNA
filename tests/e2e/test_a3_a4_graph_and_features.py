"""E2E tests for Area A3 (GitHub Core/Full Graph Schemas) and Area A4 (Offline Feature Caches)."""

from __future__ import annotations

import importlib

import numpy as np
import pytest
import torch

from tests.e2e.conftest import (
    BENCHMARK_SPECS,
    REPO_ROOT,
    SOURCE_FILES_BASELINE,
    build_bipartite_edges_from_source,
    call_public_fn_flex,
    get_graph_field,
    import_first_public_symbol,
    load_cached_graph_artifact,
    read_source_csv,
    require_path,
    to_numpy,
)


def _get_m2_graph_validator():
    for mod_name in ("src.data", "src.data.github_loader", "src.data.benchmarks", "src.data.schema"):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        if hasattr(mod, "validate_bipartite_graph"):
            return getattr(mod, "validate_bipartite_graph")
    return None


def _extract_xu_lang_and_numeric(graph: object) -> tuple[np.ndarray, np.ndarray]:
    """Slice 409-d X_U into 22-d language one-hot ([:-3]) and 3-d standardized numeric (-3, -2, -1)."""
    x_u = to_numpy(get_graph_field(graph, "x_u"))
    meta = get_graph_field(graph, "metadata") or {}
    fdims = meta.get("feature_dims") if isinstance(meta, dict) else None

    num_numeric: int | None = None
    if isinstance(fdims, dict):
        for k in ("numeric_u", "numeric", "numeric_dim", "continuous", "scalar"):
            val = fdims.get(k)
            if isinstance(val, int) and not isinstance(val, bool) and val >= 2:
                num_numeric = int(val)
                break
        if num_numeric is None:
            for k in ("lang_onehot", "language", "lang", "lang_dim", "language_onehot"):
                val = fdims.get(k)
                if isinstance(val, int) and not isinstance(val, bool) and val >= 2:
                    num_numeric = int(x_u.shape[1]) - 384 - int(val)
                    break

    if num_numeric is None:
        num_numeric = 3 if x_u.shape[1] == 409 else (2 if x_u.shape[1] == 408 else 3)

    assert num_numeric >= 2, f"Expected >= 2 trailing numeric metadata columns, got {num_numeric}"
    meta_block = x_u[:, 384:]
    assert meta_block.shape[1] >= 2 + num_numeric, (
        f"Unexpected x_u metadata block width {meta_block.shape[1]} for {num_numeric} numeric columns"
    )
    return meta_block[:, :-num_numeric], meta_block[:, -num_numeric:]


def _validate_graph_contract(graph: object, expected_u: int, expected_v: int, expected_e: int) -> None:
    num_u = int(get_graph_field(graph, "num_u"))
    num_v = int(get_graph_field(graph, "num_v"))
    edge_index = to_numpy(get_graph_field(graph, "edge_index_uv"))
    x_u = to_numpy(get_graph_field(graph, "x_u"))
    x_v = to_numpy(get_graph_field(graph, "x_v"))
    y_u = get_graph_field(graph, "y_u")
    num_classes = get_graph_field(graph, "num_classes")
    metadata = get_graph_field(graph, "metadata")

    assert num_u == expected_u
    assert num_v == expected_v
    assert edge_index.shape == (2, expected_e)
    assert np.issubdtype(edge_index.dtype, np.integer)
    assert x_u.shape[0] == expected_u and np.issubdtype(x_u.dtype, np.floating)
    assert x_v.shape[0] == expected_v and np.issubdtype(x_v.dtype, np.floating)
    assert np.all(np.isfinite(x_u)) and np.all(np.isfinite(x_v))
    assert y_u is None
    assert num_classes is None
    assert isinstance(metadata, dict) and len(metadata) > 0


# =============================================================================
# Area A3 — GitHub Core & Full Graph Schemas (Tier 1: 5, Tier 2: 5)
# =============================================================================


@pytest.mark.source_invariant
@pytest.mark.tier1
@pytest.mark.area_a3
def test_source_core_and_full_lcc_topology() -> None:
    """T1-A3-01: Independent graph check verifies Full (21555x36762, 186200 E) & Core (21555x4584, 141041 E) LCC=1."""
    full_u, full_v, full_e, full_comp = build_bipartite_edges_from_source(core=False)
    assert (full_u, full_v, full_e, full_comp) == (21555, 36762, 186200, 1)

    core_u, core_v, core_e, core_comp = build_bipartite_edges_from_source(core=True)
    assert (core_u, core_v, core_e, core_comp) == (21555, 4584, 141041, 1)


@pytest.mark.milestone_m2
@pytest.mark.tier1
@pytest.mark.area_a3
def test_cached_github_core_graph_contract() -> None:
    """T1-A3-02: Cached github_core artifact matches 21555 x 4584 x 141041 and BipartiteGraphData."""
    graph = load_cached_graph_artifact("github_core", "M2")
    _validate_graph_contract(graph, 21555, 4584, 141041)


@pytest.mark.milestone_m2
@pytest.mark.tier1
@pytest.mark.area_a3
def test_cached_github_full_graph_contract() -> None:
    """T1-A3-03: Cached github_full artifact matches 21555 x 36762 x 186200 and BipartiteGraphData."""
    graph = load_cached_graph_artifact("github_full", "M2")
    _validate_graph_contract(graph, 21555, 36762, 186200)


@pytest.mark.milestone_m2
@pytest.mark.tier1
@pytest.mark.area_a3
def test_bipartite_graph_data_public_contract() -> None:
    """T1-A3-04: BipartiteGraphData dataclass exposes exact required fields per PROJECT.md."""
    cls = import_first_public_symbol(
        ("src.data", "src.data.github_loader", "src.data.benchmarks", "src.data.schema"),
        ("BipartiteGraphData",),
        "M2",
    )
    fields = getattr(cls, "__dataclass_fields__", {})
    expected_fields = {
        "name",
        "num_u",
        "num_v",
        "edge_index_uv",
        "x_u",
        "x_v",
        "y_u",
        "num_classes",
        "coherence_u",
        "coherence_v",
        "metadata",
    }
    assert expected_fields.issubset(set(fields.keys())), (
        f"BipartiteGraphData missing fields: {expected_fields - set(fields.keys())}"
    )

    graph = load_cached_graph_artifact("github_core", "M2")
    edge_t = get_graph_field(graph, "edge_index_uv")
    xu_t = get_graph_field(graph, "x_u")
    xv_t = get_graph_field(graph, "x_v")
    if isinstance(edge_t, torch.Tensor):
        assert edge_t.dtype == torch.int64
    if isinstance(xu_t, torch.Tensor):
        assert xu_t.dtype == torch.float32
    if isinstance(xv_t, torch.Tensor):
        assert xv_t.dtype == torch.float32


@pytest.mark.milestone_m2
@pytest.mark.tier1
@pytest.mark.area_a3
def test_graph_cache_node_index_bijection_and_provenance() -> None:
    """T1-A3-05: Cached metadata preserves source SHA-256 provenance and unique node mappings."""
    graph = load_cached_graph_artifact("github_core", "M2")
    meta = get_graph_field(graph, "metadata")
    assert isinstance(meta, dict)
    meta_str = str(meta).lower()
    expected_repo_sha = SOURCE_FILES_BASELINE["repositories.csv"][1]
    expected_edge_sha = SOURCE_FILES_BASELINE["repo_topics.csv"][1]
    assert "sha256" in meta_str or expected_repo_sha in meta_str or expected_edge_sha in meta_str
    assert "feature_dims" in meta or "d_u" in meta_str or "x_u" in meta_str

    # Verify node names/IDs when provided
    for key in ("u_names", "repo_ids", "u_ids", "node_names"):
        if key in meta:
            val = meta[key]
            if isinstance(val, dict) and "u" in val:
                assert len(val["u"]) == 21555 and len(set(val["u"])) == 21555
                assert len(val["v"]) == 4584 and len(set(val["v"])) == 4584
            elif isinstance(val, (list, tuple)):
                assert len(val) == 21555 and len(set(val)) == 21555


@pytest.mark.milestone_m2
@pytest.mark.tier2
@pytest.mark.area_a3
def test_core_graph_degree_threshold_boundary_ge5() -> None:
    """T2-A3-01: Core graph satisfies min(deg_v) == 5, min(deg_u) >= 1, and excludes deg<5 topics."""
    graph = load_cached_graph_artifact("github_core", "M2")
    edges = to_numpy(get_graph_field(graph, "edge_index_uv"))
    num_u = int(get_graph_field(graph, "num_u"))
    num_v = int(get_graph_field(graph, "num_v"))
    d_u = np.bincount(edges[0], minlength=num_u)
    d_v = np.bincount(edges[1], minlength=num_v)
    assert int(d_u.min()) >= 1
    assert int(d_v.min()) == 5
    assert num_u == 21555 and num_v == 4584


@pytest.mark.milestone_m2
@pytest.mark.tier2
@pytest.mark.area_a3
def test_edge_index_bounds_and_no_duplicates() -> None:
    """T2-A3-02: Both Core and Full edge_index_uv have valid bounds and zero duplicate edges."""
    for ds, exp_u, exp_v, exp_e in (("github_core", 21555, 4584, 141041), ("github_full", 21555, 36762, 186200)):
        graph = load_cached_graph_artifact(ds, "M2")
        edges = to_numpy(get_graph_field(graph, "edge_index_uv")).astype(np.int64)
        assert edges.shape == (2, exp_e)
        assert int(edges[0].min()) >= 0 and int(edges[0].max()) < exp_u
        assert int(edges[1].min()) >= 0 and int(edges[1].max()) < exp_v
        encoded = edges[0] * exp_v + edges[1]
        assert np.unique(encoded).size == exp_e, f"Duplicate edges detected in {ds}"


@pytest.mark.milestone_m2
@pytest.mark.tier2
@pytest.mark.area_a3
def test_empty_edges_m0_raises_value_error() -> None:
    """T2-A3-03: Empty graph (|E| == 0) raises ValueError at M2 BipartiteGraphData boundary."""
    cls = import_first_public_symbol(
        ("src.data", "src.data.github_loader", "src.data.benchmarks", "src.data.schema"),
        ("BipartiteGraphData",),
        "M2",
    )
    validator = _get_m2_graph_validator()

    with pytest.raises(ValueError):
        g = cls(
            name="empty_test",
            num_u=3,
            num_v=3,
            edge_index_uv=torch.zeros((2, 0), dtype=torch.long),
            x_u=torch.ones((3, 4), dtype=torch.float32),
            x_v=torch.ones((3, 4), dtype=torch.float32),
            y_u=None,
            num_classes=None,
            coherence_u=None,
            coherence_v=None,
            metadata={},
        )
        if validator is not None:
            validator(g)
        elif hasattr(g, "validate"):
            g.validate()


@pytest.mark.milestone_m2
@pytest.mark.tier2
@pytest.mark.area_a3
def test_out_of_range_edge_index_raises_value_error() -> None:
    """T2-A3-04: Out-of-range edge_index_uv (u >= num_u or < 0) raises ValueError at M2 boundary."""
    cls = import_first_public_symbol(
        ("src.data", "src.data.github_loader", "src.data.benchmarks", "src.data.schema"),
        ("BipartiteGraphData",),
        "M2",
    )
    validator = _get_m2_graph_validator()

    for bad_edge in (torch.tensor([[3], [0]], dtype=torch.long), torch.tensor([[-1], [0]], dtype=torch.long)):
        with pytest.raises(ValueError):
            g = cls(
                name="oob_test",
                num_u=3,
                num_v=3,
                edge_index_uv=bad_edge,
                x_u=torch.ones((3, 4), dtype=torch.float32),
                x_v=torch.ones((3, 4), dtype=torch.float32),
                y_u=None,
                num_classes=None,
                coherence_u=None,
                coherence_v=None,
                metadata={},
            )
            if validator is not None:
                validator(g)
            elif hasattr(g, "validate"):
                g.validate()


@pytest.mark.milestone_m5
@pytest.mark.tier2
@pytest.mark.area_a3
def test_zero_degree_node_d_inv_sqrt_no_nan() -> None:
    """T2-A3-05: Isolated zero-degree node in bipartite graph yields zero NaN/Inf in model propagation."""
    cls = import_first_public_symbol(
        ("src.data", "src.data.github_loader", "src.data.benchmarks", "src.data.schema"),
        ("BipartiteGraphData",),
        "M2",
    )
    runner = import_first_public_symbol(
        ("src.models.attr_bimodgnn", "src.models"),
        ("run_attr_bimodgnn", "train_attr_bimodgnn", "AttrBiModGNNRunner"),
        "M5",
    )
    # 4 U nodes, 4 V nodes where V node #3 has degree 0
    g = cls(
        name="zero_deg_toy",
        num_u=4,
        num_v=4,
        edge_index_uv=torch.tensor([[0, 0, 1, 2, 3], [0, 1, 0, 2, 2]], dtype=torch.long),
        x_u=torch.randn(4, 8, dtype=torch.float32),
        x_v=torch.randn(4, 8, dtype=torch.float32),
        y_u=None,
        num_classes=None,
        coherence_u=None,
        coherence_v=None,
        metadata={},
    )
    res = call_public_fn_flex(runner, graph=g, data=g, k=2, num_clusters=2, seed=42, epochs=5, device="cpu")
    c_v = to_numpy(res.c_v if hasattr(res, "c_v") else res["c_v"])
    assert np.all(np.isfinite(c_v)), "Zero-degree V node caused NaN/Inf in c_v"


# =============================================================================
# Area A4 — Offline Feature Caches (Tier 1: 5, Tier 2: 5)
# =============================================================================


@pytest.mark.milestone_m2
@pytest.mark.tier1
@pytest.mark.area_a4
def test_github_xu_feature_cache_schema() -> None:
    """T1-A4-01: GitHub x_u has shape (21555, >=386), float32, finite, non-zero semantic block."""
    for ds in ("github_core", "github_full"):
        graph = load_cached_graph_artifact(ds, "M2")
        x_u = to_numpy(get_graph_field(graph, "x_u"))
        assert x_u.dtype == np.float32
        assert x_u.shape[0] == 21555 and x_u.shape[1] >= 386
        assert np.all(np.isfinite(x_u))
        sem_norms = np.linalg.norm(x_u[:, :384], axis=1)
        assert np.all(sem_norms > 0.0), f"Zero-norm MiniLM vectors found in {ds} x_u"
        assert float(x_u.std()) > 0.0


@pytest.mark.milestone_m2
@pytest.mark.tier1
@pytest.mark.area_a4
def test_github_xv_feature_cache_schema() -> None:
    """T1-A4-02: GitHub x_v has shape (4584, 385) for Core and (36762, 385) for Full, float32 finite."""
    core_xv = to_numpy(get_graph_field(load_cached_graph_artifact("github_core", "M2"), "x_v"))
    full_xv = to_numpy(get_graph_field(load_cached_graph_artifact("github_full", "M2"), "x_v"))
    assert core_xv.shape == (4584, 385) and core_xv.dtype == np.float32
    assert full_xv.shape == (36762, 385) and full_xv.dtype == np.float32
    assert np.all(np.isfinite(core_xv)) and np.all(np.isfinite(full_xv))
    assert float(core_xv[:, -1].std()) > 0.0
    assert float(full_xv[:, -1].std()) > 0.0


@pytest.mark.milestone_m2
@pytest.mark.tier1
@pytest.mark.area_a4
def test_github_metadata_standardization_and_onehot() -> None:
    """T1-A4-03: 409-d x_u has 22-d sum-1 language one-hot ([:-3]) and 3 standardized numeric cols (-3,-2,-1)."""
    graph = load_cached_graph_artifact("github_core", "M2")
    x_u = to_numpy(get_graph_field(graph, "x_u"))
    assert x_u.shape == (21555, 409), f"Expected pinned 409-d X_U (384+22+3), got {x_u.shape}"
    lang_onehot, numeric_cols = _extract_xu_lang_and_numeric(graph)
    assert lang_onehot.shape == (21555, 22)
    assert numeric_cols.shape == (21555, 3)

    row_sums = lang_onehot.sum(axis=1)
    assert np.allclose(row_sums, 1.0, atol=1e-4), "Language one-hot rows must sum to 1.0"
    assert np.all((lang_onehot == 0.0) | (lang_onehot == 1.0))

    # [log1p(stars), log1p(forks), log1p(topic_count)] at indices (-3, -2, -1)
    for col_idx, col_name in enumerate(("log1p(stars)", "log1p(forks)", "log1p(topic_count)")):
        col = numeric_cols[:, col_idx]
        assert abs(float(col.mean())) < 1e-2, f"{col_name} mean not ~0: {col.mean()}"
        assert abs(float(col.std()) - 1.0) < 5e-2, f"{col_name} std not ~1: {col.std()}"


@pytest.mark.milestone_m2
@pytest.mark.tier1
@pytest.mark.area_a4
def test_benchmark_svd128_feature_cache() -> None:
    """T1-A4-04: WebKB, Wisconsin, IMDB have TruncatedSVD(128) features [num_u, 128] & [num_v, 128]."""
    for ds, (exp_u, exp_v, _, _, _) in BENCHMARK_SPECS.items():
        graph = load_cached_graph_artifact(ds, "M2")
        x_u = to_numpy(get_graph_field(graph, "x_u"))
        x_v = to_numpy(get_graph_field(graph, "x_v"))
        assert x_u.shape == (exp_u, 128) and x_u.dtype == np.float32
        assert x_v.shape == (exp_v, 128) and x_v.dtype == np.float32
        assert np.all(np.isfinite(x_u)) and np.all(np.isfinite(x_v))
        assert float(x_u.std()) > 0.0 and float(x_v.std()) > 0.0


@pytest.mark.milestone_m2
@pytest.mark.tier1
@pytest.mark.area_a4
def test_independent_coherence_embeddings_cached() -> None:
    """T1-A4-05: coherence_u and coherence_v cached for Core & Full with independent encoder metadata."""
    for ds, exp_v in (("github_core", 4584), ("github_full", 36762)):
        graph = load_cached_graph_artifact(ds, "M2")
        coh_u = get_graph_field(graph, "coherence_u")
        coh_v = get_graph_field(graph, "coherence_v")
        assert coh_u is not None and coh_v is not None, f"Missing coherence embeddings on {ds}"
        cu = to_numpy(coh_u)
        cv = to_numpy(coh_v)
        assert cu.shape[0] == 21555 and cv.shape[0] == exp_v
        assert cu.shape[1] == cv.shape[1] and cu.shape[1] > 0
        assert cu.dtype == np.float32 and cv.dtype == np.float32
        assert np.all(np.isfinite(cu)) and np.all(np.isfinite(cv))
        assert np.all(np.linalg.norm(cu, axis=1) > 0.0)


@pytest.mark.milestone_m2
@pytest.mark.tier2
@pytest.mark.area_a4
def test_nan_and_inf_features_rejected() -> None:
    """T2-A4-01: NaN or Inf values in x_u or x_v raise ValueError at M2 BipartiteGraphData boundary."""
    cls = import_first_public_symbol(
        ("src.data", "src.data.github_loader", "src.data.benchmarks", "src.data.schema"),
        ("BipartiteGraphData",),
        "M2",
    )
    validator = _get_m2_graph_validator()

    for bad_val in (float("nan"), float("inf")):
        bad_xu = torch.ones((3, 4), dtype=torch.float32)
        bad_xu[1, 2] = bad_val
        with pytest.raises(ValueError):
            g = cls(
                name="nan_feat_test",
                num_u=3,
                num_v=3,
                edge_index_uv=torch.tensor([[0, 1, 2], [0, 1, 2]], dtype=torch.long),
                x_u=bad_xu,
                x_v=torch.ones((3, 4), dtype=torch.float32),
                y_u=None,
                num_classes=None,
                coherence_u=None,
                coherence_v=None,
                metadata={},
            )
            if validator is not None:
                validator(g)
            elif hasattr(g, "validate"):
                g.validate()


@pytest.mark.milestone_m2
@pytest.mark.tier2
@pytest.mark.area_a4
def test_161_empty_description_repos_produce_finite_embeddings() -> None:
    """T2-A4-02: All 161 repositories with empty description have finite, non-zero cached embeddings."""
    repos = read_source_csv("repositories.csv", keep_default_na=False)
    empty_mask = (repos["description"] == "").to_numpy()
    assert int(empty_mask.sum()) == 161

    graph = load_cached_graph_artifact("github_core", "M2")
    x_u = to_numpy(get_graph_field(graph, "x_u"))
    coh_u = to_numpy(get_graph_field(graph, "coherence_u"))
    empty_xu = x_u[empty_mask, :384]
    empty_coh = coh_u[empty_mask]
    assert np.all(np.isfinite(empty_xu)) and np.all(np.linalg.norm(empty_xu, axis=1) > 0.0)
    assert np.all(np.isfinite(empty_coh)) and np.all(np.linalg.norm(empty_coh, axis=1) > 0.0)


@pytest.mark.milestone_m2
@pytest.mark.tier2
@pytest.mark.area_a4
def test_unknown_language_1881_repos_encoded_explicitly() -> None:
    """T2-A4-03: All 1,881 'Unknown' language repos receive valid sum-1 one-hot metadata in 22-d slice."""
    repos = read_source_csv("repositories.csv", keep_default_na=False)
    unknown_mask = (repos["language"] == "Unknown").to_numpy()
    assert int(unknown_mask.sum()) == 1881

    graph = load_cached_graph_artifact("github_core", "M2")
    lang_slice, _ = _extract_xu_lang_and_numeric(graph)
    unk_rows = lang_slice[unknown_mask]
    assert np.all(np.isfinite(unk_rows))
    assert np.all((unk_rows == 0.0) | (unk_rows == 1.0))
    assert np.allclose(unk_rows.sum(axis=1), 1.0, atol=1e-4)
    # Identical language category must map to the exact same one-hot column
    assert np.all(unk_rows == unk_rows[0:1])
    py_mask = (repos["language"] == "Python").to_numpy()
    assert not np.array_equal(unk_rows[0], lang_slice[py_mask][0])


@pytest.mark.milestone_m2
@pytest.mark.tier2
@pytest.mark.area_a4
def test_full_graph_nan_topic_and_hyphen_topics_finite() -> None:
    """T2-A4-04: Literal 'nan' topic and hyphenated topics in Full graph have finite x_v & coherence_v."""
    graph = load_cached_graph_artifact("github_full", "M2")
    x_v = to_numpy(get_graph_field(graph, "x_v"))
    coh_v = to_numpy(get_graph_field(graph, "coherence_v"))
    assert x_v.shape == (36762, 385)
    assert coh_v.shape[0] == 36762
    assert np.all(np.isfinite(x_v)) and np.all(np.isfinite(coh_v))
    assert np.all(np.linalg.norm(x_v[:, :384], axis=1) > 0.0)


@pytest.mark.milestone_m2
@pytest.mark.tier2
@pytest.mark.area_a4
@pytest.mark.anti_cheat
def test_coherence_embeddings_non_circular_distinct_from_xu() -> None:
    """T2-A4-05: Independent coherence embeddings must NOT equal/reuse all-MiniLM-L6-v2 input slice."""
    for ds in ("github_core", "github_full"):
        graph = load_cached_graph_artifact(ds, "M2")
        x_u = to_numpy(get_graph_field(graph, "x_u"))[:, :384]
        coh_u = to_numpy(get_graph_field(graph, "coherence_u"))
        meta = get_graph_field(graph, "metadata") or {}
        coh_encoder = str(meta.get("coherence_encoder", meta.get("coherence_method", ""))).lower()
        assert coh_encoder != "", f"Missing coherence_encoder metadata on {ds}"
        assert "all-minilm-l6-v2" not in coh_encoder, (
            f"Circular coherence encoder detected in {ds}: {coh_encoder}"
        )
        if coh_u.shape == x_u.shape:
            assert not np.allclose(coh_u, x_u, atol=1e-2)
            # Check row-wise cosine similarity is not ~1.0 across samples
            u_norm = x_u[:200] / np.maximum(np.linalg.norm(x_u[:200], axis=1, keepdims=True), 1e-12)
            c_norm = coh_u[:200] / np.maximum(np.linalg.norm(coh_u[:200], axis=1, keepdims=True), 1e-12)
            mean_cos = float(np.mean(np.sum(u_norm * c_norm, axis=1)))
            assert mean_cos < 0.98, f"Suspicious circularity (cos={mean_cos:.4f}) in {ds}"
