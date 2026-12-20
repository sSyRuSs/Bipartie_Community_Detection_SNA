"""Run all 4 classical baselines across cached real datasets and 5 seeds."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import load_bipartite_graph
from src.eval.metrics import build_tfidf_matrix, resolve_repo_texts_from_graph
from src.eval.stats import summarize_method_runs
from src.models.base import save_run_outputs, save_summary_outputs
from src.models.classical import build_projection_igraphs, run_classical_baseline
from src.utils.io import load_json

DEFAULT_DATASETS = ["webkb", "wisconsin", "imdb", "github_core", "github_full"]
DEFAULT_METHODS = ["proj_louvain", "proj_leiden", "spectral_coclus", "bimod"]
DEFAULT_SEEDS = [42, 43, 44, 45, 46]
DEFAULT_CACHE_DIR = REPO_ROOT / "data" / "cache"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "experiments" / "outputs" / "classical"


def _build_eval_cache(graph: Any) -> dict[str, Any]:
    edges = graph.edge_index_uv.detach().cpu().numpy().astype(np.int64, copy=False)
    adj = sparse.csr_matrix(
        (np.ones(edges.shape[1], dtype=np.float64), (edges[0], edges[1])),
        shape=(int(graph.num_u), int(graph.num_v)),
    )
    coocc_csr = (adj.T @ adj).tocsr()
    repo_texts = resolve_repo_texts_from_graph(graph)
    tfidf_matrix = build_tfidf_matrix(repo_texts) if repo_texts is not None else None
    return {
        "coocc_csr": coocc_csr,
        "repo_texts": repo_texts,
        "tfidf_matrix": tfidf_matrix,
    }


def _load_existing_result_stub(json_path: Path) -> dict[str, Any]:
    data = load_json(json_path)
    npz_rel = data.get("assignments_path")
    if npz_rel:
        npz_path = Path(npz_rel)
        if not npz_path.is_absolute():
            npz_path = REPO_ROOT / npz_path
        if npz_path.exists():
            npz = np.load(npz_path, allow_pickle=False)
            data["pred_u"] = np.asarray(npz["pred_u"], dtype=np.int64)
            data["pred_v"] = np.asarray(npz["pred_v"], dtype=np.int64)
    return data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run M3 classical baselines across 5 datasets x 5 seeds.")
    parser.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    parser.add_argument("--methods", nargs="+", default=DEFAULT_METHODS)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--output-dir", "--out-dir", dest="output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--skip-existing", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for ds in args.datasets:
        print(f"=== Dataset: {ds} ===", flush=True)
        graph = load_bipartite_graph(ds, cache_dir=args.cache_dir)
        eval_cache = _build_eval_cache(graph)
        ds_out_dir = args.output_dir / ds
        ds_out_dir.mkdir(parents=True, exist_ok=True)

        need_proj = any(m in ("proj_louvain", "proj_leiden") for m in args.methods)
        proj = build_projection_igraphs(graph) if need_proj else None
        if proj is not None:
            print(
                f"  Built co-occurrence projections: U edges={proj[0].ecount()}, V edges={proj[1].ecount()}",
                flush=True,
            )

        meta_enc = graph.metadata.get("coherence_encoder") if isinstance(graph.metadata, dict) else None

        for method in args.methods:
            runs = []
            for seed in args.seeds:
                seed_json = ds_out_dir / f"{method}_seed{seed}.json"
                seed_npz = ds_out_dir / f"{method}_seed{seed}_assignments.npz"
                if args.skip_existing and seed_json.exists() and seed_npz.exists():
                    print(f"  [SKIP] {ds}/{method}/seed{seed}", flush=True)
                    runs.append(_load_existing_result_stub(seed_json))
                    continue

                kwargs: dict[str, Any] = {"eval_cache": eval_cache}
                if method in ("proj_louvain", "proj_leiden"):
                    kwargs["precomputed_proj"] = proj
                elif method == "bimod" and seed == args.seeds[0]:
                    kwargs["log_fixed_k_comparison"] = True

                res = run_classical_baseline(graph, method=method, seed=seed, **kwargs)
                save_run_outputs(res, ds_out_dir, save_assignments=True)
                runs.append(res)
                qb = res.metrics.get("q_bip", 0.0)
                extra = (
                    f"NMI={res.metrics['nmi']:.4f}"
                    if "nmi" in res.metrics
                    else f"coh={res.metrics.get('semantic_coherence', 0.0):.4f}"
                )
                print(
                    f"  {method:15s} seed={seed} | k_u={res.k_u:4d} k_v={res.k_v:4d} | "
                    f"Q_bip={qb:.4f} | {extra} | {res.total_train_sec:.2f}s",
                    flush=True,
                )

            summary = summarize_method_runs(runs, group="classical", coherence_encoder=meta_enc)
            save_summary_outputs(summary, ds_out_dir, method=method)
            print(
                f"  -> Summary {ds}/{method}: Q_bip={summary['metrics_mean']['q_bip']:.4f}±"
                f"{summary['metrics_std']['q_bip']:.4f}, stab_NMI={summary['stability_nmi']:.4f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
