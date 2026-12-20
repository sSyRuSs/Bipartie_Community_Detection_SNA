"""Prepare and cache all offline datasets (GitHub Core/Full + WebKB/Wisconsin/IMDB)."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import BipartiteGraphData, load_bipartite_graph
from src.data.benchmarks import BENCHMARK_SPECS, DEFAULT_BENCHMARKS_DIR, load_benchmark
from src.data.features import build_and_cache_github_graphs
from src.data.github_loader import (
    DEFAULT_CACHE_DIR,
    DEFAULT_GITHUB_PROCESSED_DIR,
    normalize_github_variant,
    verify_source_provenance,
)
from src.utils.env import get_env_info, resolve_device
from src.utils.io import compute_sha256, save_json

DEFAULT_DATASETS = ["github_core", "github_full", "webkb", "wisconsin", "imdb"]


def _artifact_record(name: str, graph: BipartiteGraphData, cache_path: Path, build_sec: float) -> dict[str, Any]:
    return {
        "dataset": name,
        "cache_path": str(cache_path.relative_to(REPO_ROOT)).replace("\\", "/"),
        "byte_size": int(cache_path.stat().st_size),
        "sha256": compute_sha256(cache_path),
        "num_u": int(graph.num_u),
        "num_v": int(graph.num_v),
        "num_edges": int(graph.edge_index_uv.shape[1]),
        "num_classes": int(graph.num_classes) if graph.num_classes is not None else None,
        "d_u": int(graph.x_u.shape[1]),
        "d_v": int(graph.x_v.shape[1]),
        "coherence_dim": int(graph.coherence_u.shape[1]) if graph.coherence_u is not None else None,
        "text_encoder": graph.metadata.get("text_encoder"),
        "coherence_encoder": graph.metadata.get("coherence_encoder"),
        "feature_method": graph.metadata.get("feature_method"),
        "source_sha256": graph.metadata.get("source_sha256") or graph.metadata.get("sha256"),
        "build_sec": round(float(build_sec), 3),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare and cache Attr-BiModGNN datasets.")
    parser.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    parser.add_argument("--github-dir", type=Path, default=DEFAULT_GITHUB_PROCESSED_DIR)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--benchmarks-dir", type=Path, default=DEFAULT_BENCHMARKS_DIR)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--use-cache-only", action="store_true")
    parser.add_argument("--force-rebuild", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    dev = resolve_device(args.device)
    logging.info("Preparing datasets=%s on device=%s", args.datasets, dev)

    github_targets: list[str] = []
    bench_targets: list[str] = []
    for ds in args.datasets:
        norm = ds.strip().lower()
        if norm in ("github_core", "core", "github_full", "full"):
            github_targets.append(normalize_github_variant(norm))
        elif norm in BENCHMARK_SPECS:
            bench_targets.append(norm)
        else:
            raise ValueError(f"Unknown dataset {ds!r}")

    records: dict[str, dict[str, Any]] = {}

    if args.use_cache_only:
        for ds in github_targets + bench_targets:
            t0 = time.perf_counter()
            graph = load_bipartite_graph(ds, cache_dir=args.cache_dir)
            cpath = args.cache_dir / f"{ds}.pt"
            records[ds] = _artifact_record(ds, graph, cpath, time.perf_counter() - t0)
    else:
        if github_targets:
            t0 = time.perf_counter()
            gh_graphs = build_and_cache_github_graphs(
                variants=github_targets,
                source_dir=args.github_dir,
                cache_dir=args.cache_dir,
                device=dev,
                batch_size=args.batch_size,
                local_files_only=args.skip_download,
                force_rebuild=args.force_rebuild,
            )
            gh_elapsed = time.perf_counter() - t0
            for var, graph in gh_graphs.items():
                records[var] = _artifact_record(var, graph, args.cache_dir / f"{var}.pt", gh_elapsed)

        for bname in bench_targets:
            t0 = time.perf_counter()
            graph = load_benchmark(
                name=bname,
                benchmarks_dir=args.benchmarks_dir,
                cache_dir=args.cache_dir,
                download_if_missing=not args.skip_download,
                force_rebuild=args.force_rebuild,
            )
            records[bname] = _artifact_record(bname, graph, args.cache_dir / f"{bname}.pt", time.perf_counter() - t0)

    # Verify read-only GitHub source directory remains untouched if present
    source_hashes = verify_source_provenance(args.github_dir, strict=True) if args.github_dir.exists() else {}

    manifest_payload = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "env": get_env_info(),
        "github_source_sha256": source_hashes,
        "datasets": records,
    }
    manifest_path = args.cache_dir / "manifest.json"
    save_json(manifest_payload, manifest_path)
    logging.info("Wrote cache manifest: %s (%d datasets)", manifest_path, len(records))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
