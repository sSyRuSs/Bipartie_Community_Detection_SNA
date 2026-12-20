"""Milestone M2 unit tests: CUDA env, IO/env utils, sparse VRAM smoke, GitHub & .mat loaders."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from src.data import (
    BipartiteGraphData,
    load_benchmark,
    load_bipartite_graph,
    load_github_graph,
    validate_bipartite_graph,
)
from src.data.github_loader import DEFAULT_GITHUB_PROCESSED_DIR, SOURCE_SHA256_BASELINE
from src.utils.env import get_peak_vram_mb, run_sparse_vram_smoke, set_seed
from src.utils.io import compute_sha256, load_json, save_json

pytestmark = pytest.mark.milestone_m2


def test_set_seed_reproducible() -> None:
    set_seed(42)
    t1 = torch.randn(5)
    n1 = np.random.randn(5)
    set_seed(42)
    t2 = torch.randn(5)
    n2 = np.random.randn(5)
    assert torch.allclose(t1, t2)
    assert np.allclose(n1, n2)


def test_peak_vram_cpu_returns_zero() -> None:
    assert get_peak_vram_mb("cpu") == 0.0


def test_io_sha256_and_strict_json(tmp_path: Path) -> None:
    blob = tmp_path / "sample.bin"
    payload = b"attr-bimodgnn-m2-test-bytes"
    blob.write_bytes(payload)
    expected = hashlib.sha256(payload).hexdigest().lower()
    assert compute_sha256(blob) == expected

    json_path = tmp_path / "strict.json"
    save_json({"ok": 1, "val": np.float32(1.5), "arr": np.array([1, 2])}, json_path)
    loaded = load_json(json_path)
    assert loaded["ok"] == 1 and math.isclose(loaded["val"], 1.5, rel_tol=1e-6)

    with pytest.raises(ValueError):
        save_json({"bad": float("nan")}, tmp_path / "bad.json")
    with pytest.raises(ValueError):
        save_json({"bad": float("inf")}, tmp_path / "bad_inf.json")

    raw_nan = tmp_path / "raw_nan.json"
    raw_nan.write_text('{"bad": NaN}', encoding="utf-8")
    with pytest.raises(ValueError):
        load_json(raw_nan)


def test_cuda_available_and_sparse_vram_smoke_cpu_and_cuda() -> None:
    # CPU fallback check on Core & Full (K=16, 20)
    for n_u, n_v, m_e in ((21555, 4584, 141041), (21555, 36762, 186200)):
        for k_val in (16, 20):
            res_cpu = run_sparse_vram_smoke(n_u, n_v, m_e, k=k_val, device="cpu", seed=42)
            assert res_cpu["peak_vram_mb"] == 0.0
            assert res_cpu["grad_finite"] is True
            assert math.isfinite(res_cpu["loss"])
            assert math.isfinite(res_cpu["q_bip"])

    assert torch.cuda.is_available(), "CUDA must be available in local .venv on RTX 3050"
    for n_u, n_v, m_e in ((21555, 4584, 141041), (21555, 36762, 186200)):
        for k_val in (16, 20):
            res_gpu = run_sparse_vram_smoke(n_u, n_v, m_e, k=k_val, device="cuda", seed=42)
            assert 0.0 < res_gpu["peak_vram_mb"] < 2048.0
            assert res_gpu["grad_finite"] is True
            assert math.isfinite(res_gpu["loss"])
            assert math.isfinite(res_gpu["q_bip"])


def test_validate_bipartite_graph_rejects_invalid_inputs() -> None:
    valid_edges = torch.tensor([[0, 1], [0, 1]], dtype=torch.long)
    valid_xu = torch.ones((2, 4), dtype=torch.float32)
    valid_xv = torch.ones((2, 4), dtype=torch.float32)

    # Empty edges
    with pytest.raises(ValueError):
        BipartiteGraphData(
            name="empty",
            num_u=2,
            num_v=2,
            edge_index_uv=torch.zeros((2, 0), dtype=torch.long),
            x_u=valid_xu,
            x_v=valid_xv,
        )

    # Out-of-range indices
    for bad_edges in (
        torch.tensor([[2], [0]], dtype=torch.long),
        torch.tensor([[-1], [0]], dtype=torch.long),
        torch.tensor([[0], [2]], dtype=torch.long),
    ):
        with pytest.raises(ValueError):
            BipartiteGraphData(
                name="oob",
                num_u=2,
                num_v=2,
                edge_index_uv=bad_edges,
                x_u=valid_xu,
                x_v=valid_xv,
            )

    # NaN / Inf features
    for bad_val in (float("nan"), float("inf")):
        bad_xu = valid_xu.clone()
        bad_xu[0, 0] = bad_val
        with pytest.raises(ValueError):
            BipartiteGraphData(
                name="bad_feat",
                num_u=2,
                num_v=2,
                edge_index_uv=valid_edges,
                x_u=bad_xu,
                x_v=valid_xv,
            )

    g = BipartiteGraphData(
        name="ok",
        num_u=2,
        num_v=2,
        edge_index_uv=valid_edges,
        x_u=valid_xu,
        x_v=valid_xv,
    )
    validate_bipartite_graph(g)


def test_github_core_and_full_cached_graphs_and_nan_topic() -> None:
    core = load_github_graph("github_core")
    full = load_github_graph("github_full")

    assert (core.num_u, core.num_v, int(core.edge_index_uv.shape[1])) == (21555, 4584, 141041)
    assert (full.num_u, full.num_v, int(full.edge_index_uv.shape[1])) == (21555, 36762, 186200)

    # Literal 'nan' topic preserved in Full (deg=1) and excluded from Core (deg<5)
    assert "nan" in full.metadata["v_names"]
    assert "nan" not in core.metadata["v_names"]

    # Degree bounds
    core_u_deg = torch.bincount(core.edge_index_uv[0], minlength=core.num_u)
    core_v_deg = torch.bincount(core.edge_index_uv[1], minlength=core.num_v)
    assert int(core_u_deg.min().item()) >= 1
    assert int(core_v_deg.min().item()) == 5

    # Feature dimensions, finiteness, and U consistency
    assert core.x_u.shape == (21555, 409) and core.x_u.dtype == torch.float32
    assert full.x_u.shape == (21555, 409) and full.x_u.dtype == torch.float32
    assert torch.allclose(core.x_u, full.x_u)
    assert core.x_v.shape == (4584, 385) and core.x_v.dtype == torch.float32
    assert full.x_v.shape == (36762, 385) and full.x_v.dtype == torch.float32

    # 22-d language one-hot sums to 1.0, 3-d numeric scaled finite
    lang_block = core.x_u[:, 384:406].numpy()
    assert np.allclose(lang_block.sum(axis=1), 1.0, atol=1e-5)
    num_block = core.x_u[:, 406:409].numpy()
    assert np.allclose(num_block.mean(axis=0), 0.0, atol=1e-4)
    assert np.allclose(num_block.std(axis=0), 1.0, atol=1e-3)

    # Independent coherence encoder check
    assert core.coherence_u is not None and core.coherence_v is not None
    assert full.coherence_u is not None and full.coherence_v is not None
    assert core.coherence_u.shape == (21555, 384)
    assert core.coherence_v.shape == (4584, 384)
    assert full.coherence_v.shape == (36762, 384)
    assert core.metadata["coherence_encoder"] == "BAAI/bge-small-en-v1.5"
    assert "all-minilm-l6-v2" not in core.metadata["coherence_encoder"].lower()


def test_benchmarks_cached_shapes_classes_and_errors() -> None:
    expected = {
        "webkb": (4199, 1000, 342882, 4),
        "wisconsin": (265, 1703, 25479, 5),
        "imdb": (617, 1878, 20156, 17),
    }
    for name, (exp_u, exp_v, exp_e, exp_k) in expected.items():
        g = load_benchmark(name)
        assert (g.num_u, g.num_v, int(g.edge_index_uv.shape[1]), g.num_classes) == (
            exp_u,
            exp_v,
            exp_e,
            exp_k,
        )
        assert g.x_u.shape == (exp_u, 128) and g.x_u.dtype == torch.float32
        assert g.x_v.shape == (exp_v, 128) and g.x_v.dtype == torch.float32
        assert g.y_u is not None and g.y_u.shape == (exp_u,)
        assert set(g.y_u.tolist()) == set(range(exp_k))
        assert float(g.x_u.std().item()) > 0.0 and float(g.x_v.std().item()) > 0.0
        assert "sha256" in g.metadata and "mat_keys" in g.metadata

        # Zero duplicate edges
        edges = g.edge_index_uv.numpy()
        encoded = edges[0] * exp_v + edges[1]
        assert np.unique(encoded).size == exp_e

    with pytest.raises(ValueError):
        load_benchmark("invalid_ds")
    with pytest.raises(ValueError):
        load_bipartite_graph("nonexistent_graph")


def test_readonly_github_source_sha256_preserved() -> None:
    expected_all = dict(SOURCE_SHA256_BASELINE)
    expected_all["raw_repositories.csv"] = (
        "c6bf0af63e5f7226c8be73f81aa683172454380458249a0305ad5d0829117856"
    )
    for fname, exp_sha in expected_all.items():
        fpath = Path(DEFAULT_GITHUB_PROCESSED_DIR) / fname
        assert fpath.exists(), f"Missing read-only source file {fpath}"
        assert compute_sha256(fpath) == exp_sha
