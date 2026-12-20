"""Downloader and loader for COIN / DeepCC bipartite .mat benchmarks."""

from __future__ import annotations

import logging
import os
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from scipy import io as sio
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler

from src.data import BipartiteGraphData
from src.utils.io import compute_sha256

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BENCHMARKS_DIR = REPO_ROOT / "data" / "benchmarks"
DEFAULT_CACHE_DIR = REPO_ROOT / "data" / "cache"


@dataclass(frozen=True)
class BenchmarkSpec:
    name: str
    filename: str
    url: str
    expected_bytes: int
    num_u: int
    num_v: int
    num_edges: int
    num_classes: int


BENCHMARK_SPECS: dict[str, BenchmarkSpec] = {
    "webkb": BenchmarkSpec(
        name="webkb",
        filename="WebKB4.mat",
        url="https://raw.githubusercontent.com/dongkuanx27/Deep-Co-Clustering/master/DeepCC/Data/WebKB4.mat",
        expected_bytes=609528,
        num_u=4199,
        num_v=1000,
        num_edges=342882,
        num_classes=4,
    ),
    "wisconsin": BenchmarkSpec(
        name="wisconsin",
        filename="WebKB_wisconsin.mat",
        url="https://raw.githubusercontent.com/dongkuanx27/Deep-Co-Clustering/master/DeepCC/Data/WebKB_wisconsin.mat",
        expected_bytes=1807544,
        num_u=265,
        num_v=1703,
        num_edges=25479,
        num_classes=5,
    ),
    "imdb": BenchmarkSpec(
        name="imdb",
        filename="IMDb_movies_keywords.mat",
        url="https://raw.githubusercontent.com/dongkuanx27/Deep-Co-Clustering/master/DeepCC/Data/IMDb_movies_keywords.mat",
        expected_bytes=9274984,
        num_u=617,
        num_v=1878,
        num_edges=20156,
        num_classes=17,
    ),
}


def _resolve_benchmark_spec(name: str) -> BenchmarkSpec:
    key = name.strip().lower()
    if key not in BENCHMARK_SPECS:
        raise ValueError(f"Unknown benchmark dataset {name!r}; expected one of {sorted(BENCHMARK_SPECS)}")
    return BENCHMARK_SPECS[key]


def download_benchmark(
    name: str,
    benchmarks_dir: str | Path = DEFAULT_BENCHMARKS_DIR,
    expected_sha256: Optional[str] = None,
    force: bool = False,
) -> tuple[Path, str]:
    """Download a .mat benchmark atomically and verify byte size and optional SHA-256."""
    spec = _resolve_benchmark_spec(name)
    out_dir = Path(benchmarks_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mat_path = out_dir / spec.filename

    if mat_path.exists() and not force:
        actual_bytes = mat_path.stat().st_size
        if actual_bytes == spec.expected_bytes:
            sha = compute_sha256(mat_path)
            if expected_sha256 is not None and sha != expected_sha256.lower():
                raise ValueError(
                    f"SHA-256 mismatch for {mat_path}: expected {expected_sha256}, got {sha}"
                )
            return mat_path, sha

    req = urllib.request.Request(
        spec.url,
        headers={"User-Agent": "Attr-BiModGNN/0.1 (academic-research)"},
    )
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{mat_path.stem}_", suffix=".tmp", dir=str(out_dir)
    )
    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            payload = resp.read()
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
        if len(payload) != spec.expected_bytes:
            raise ValueError(
                f"Downloaded {spec.filename} size {len(payload)} != expected {spec.expected_bytes}"
            )
        os.replace(tmp_name, mat_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise

    sha = compute_sha256(mat_path)
    if expected_sha256 is not None and sha != expected_sha256.lower():
        raise ValueError(f"SHA-256 mismatch for {mat_path}: expected {expected_sha256}, got {sha}")
    return mat_path, sha


def load_benchmark(
    name: str,
    benchmarks_dir: str | Path = DEFAULT_BENCHMARKS_DIR,
    cache_dir: Optional[str | Path] = DEFAULT_CACHE_DIR,
    download_if_missing: bool = True,
    force_rebuild: bool = False,
) -> BipartiteGraphData:
    """Load a labeled bipartite benchmark as BipartiteGraphData with TruncatedSVD(128) features."""
    spec = _resolve_benchmark_spec(name)
    cache_path = Path(cache_dir) / f"{spec.name}.pt" if cache_dir is not None else None

    if cache_path is not None and cache_path.exists() and not force_rebuild:
        payload = torch.load(cache_path, map_location="cpu", weights_only=False)
        if isinstance(payload, BipartiteGraphData):
            payload.validate()
            return payload
        return BipartiteGraphData.from_dict(payload)

    bdir = Path(benchmarks_dir)
    mat_path = bdir / spec.filename
    if not mat_path.exists():
        if not download_if_missing:
            raise FileNotFoundError(
                f"Benchmark .mat file not found at {mat_path} and download_if_missing=False"
            )
        mat_path, sha256_hex = download_benchmark(spec.name, benchmarks_dir=bdir)
    else:
        actual_bytes = mat_path.stat().st_size
        if actual_bytes != spec.expected_bytes:
            raise ValueError(
                f"Corrupt .mat size for {mat_path}: {actual_bytes} != {spec.expected_bytes}"
            )
        sha256_hex = compute_sha256(mat_path)

    mat = sio.loadmat(mat_path)
    mat_keys = sorted(k for k in mat.keys() if not k.startswith("__"))
    if "fea" not in mat or "gnd" not in mat:
        raise ValueError(f"{mat_path} missing required 'fea'/'gnd' keys; found {mat_keys}")

    fea_raw_obj = mat["fea"]
    raw_dtype = str(fea_raw_obj.dtype)
    fea_raw = sparse.csr_matrix(fea_raw_obj)
    raw_nnz = int(fea_raw.nnz)
    raw_min = float(fea_raw.data.min()) if raw_nnz > 0 else 0.0
    raw_max = float(fea_raw.data.max()) if raw_nnz > 0 else 0.0
    is_binary = bool(np.all(fea_raw.data == 1.0)) if raw_nnz > 0 else True
    logger.info(
        "Benchmark %s (.mat keys=%s): raw_dtype=%s, nnz=%d, min=%.4f, max=%.4f, is_binary=%s",
        spec.name,
        mat_keys,
        raw_dtype,
        raw_nnz,
        raw_min,
        raw_max,
        is_binary,
    )

    fea_bin = (fea_raw > 0).astype(np.float32)
    fea_bin.eliminate_zeros()
    if fea_bin.shape != (spec.num_u, spec.num_v):
        raise ValueError(
            f"{spec.name} shape {fea_bin.shape} != expected {(spec.num_u, spec.num_v)}"
        )
    if int(fea_bin.nnz) != spec.num_edges:
        raise ValueError(
            f"{spec.name} binarized edge count {fea_bin.nnz} != expected {spec.num_edges}"
        )

    coo = fea_bin.tocoo()
    order = np.lexsort((coo.col, coo.row))
    rows = coo.row[order].astype(np.int64)
    cols = coo.col[order].astype(np.int64)
    edge_index_uv = torch.from_numpy(np.vstack([rows, cols]))

    gnd_raw = np.asarray(mat["gnd"]).ravel().astype(np.int64)
    if gnd_raw.shape != (spec.num_u,):
        raise ValueError(f"{spec.name} gnd shape {gnd_raw.shape} != expected {(spec.num_u,)}")
    unique_labels, y_mapped = np.unique(gnd_raw, return_inverse=True)
    if len(unique_labels) != spec.num_classes:
        raise ValueError(
            f"{spec.name} class count {len(unique_labels)} != expected {spec.num_classes}"
        )
    y_u = torch.from_numpy(y_mapped.astype(np.int64))

    svd_u = TruncatedSVD(n_components=128, random_state=42)
    xu_np = StandardScaler().fit_transform(svd_u.fit_transform(fea_bin)).astype(np.float32)
    svd_v = TruncatedSVD(n_components=128, random_state=42)
    xv_np = StandardScaler().fit_transform(svd_v.fit_transform(fea_bin.T.tocsr())).astype(np.float32)

    zero_deg_u = int((np.asarray(fea_bin.sum(axis=1)).ravel() == 0).sum())
    zero_deg_v = int((np.asarray(fea_bin.sum(axis=0)).ravel() == 0).sum())

    graph = BipartiteGraphData(
        name=spec.name,
        num_u=spec.num_u,
        num_v=spec.num_v,
        edge_index_uv=edge_index_uv,
        x_u=torch.from_numpy(xu_np),
        x_v=torch.from_numpy(xv_np),
        y_u=y_u,
        num_classes=spec.num_classes,
        coherence_u=None,
        coherence_v=None,
        metadata={
            "source_repo": "dongkuanx27/Deep-Co-Clustering",
            "download_url": spec.url,
            "license": "Unspecified (no LICENSE file in repo; license=null via GitHub API; public academic reference Xu et al., SDM 2019)",
            "mat_filename": spec.filename,
            "byte_size": int(mat_path.stat().st_size),
            "sha256": sha256_hex,
            "mat_keys": mat_keys,
            "raw_dtype": raw_dtype,
            "raw_nnz": raw_nnz,
            "raw_min": raw_min,
            "raw_max": raw_max,
            "is_binary": is_binary,
            "binarized": True,
            "zero_degree_u": zero_deg_u,
            "zero_degree_v": zero_deg_v,
            "raw_labels": [int(x) for x in unique_labels.tolist()],
            "feature_method": "TruncatedSVD(128, random_state=42) + StandardScaler",
            "feature_dims": {"u": 128, "v": 128},
            "num_edges": spec.num_edges,
        },
    )

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(graph.to_dict(), cache_path)

    return graph


def load_all_benchmarks(
    benchmarks_dir: str | Path = DEFAULT_BENCHMARKS_DIR,
    cache_dir: Optional[str | Path] = DEFAULT_CACHE_DIR,
    download_if_missing: bool = True,
    force_rebuild: bool = False,
) -> dict[str, BipartiteGraphData]:
    """Load all 3 public bipartite benchmarks (webkb, wisconsin, imdb)."""
    return {
        name: load_benchmark(
            name=name,
            benchmarks_dir=benchmarks_dir,
            cache_dir=cache_dir,
            download_if_missing=download_if_missing,
            force_rebuild=force_rebuild,
        )
        for name in BENCHMARK_SPECS
    }
