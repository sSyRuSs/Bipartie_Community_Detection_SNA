"""Run Attr-BiModGNN (Full), 3 Ablations (wo_attr, wo_mi, wo_col), and Sensitivity Sweeps."""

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
from src.models.attr_bimodgnn import compute_structural_svd_features, run_attr_bimodgnn
from src.models.base import save_run_outputs, save_summary_outputs
from src.utils.io import load_json, save_json

DEFAULT_DATASETS = ["webkb", "wisconsin", "imdb", "github_core", "github_full"]
DEFAULT_SEEDS = [42, 43, 44, 45, 46]
DEFAULT_CACHE_DIR = REPO_ROOT / "data" / "cache"
DEFAULT_OUT_ROOT = REPO_ROOT / "experiments" / "outputs"

VARIANT_SPECS: dict[str, dict[str, Any]] = {
    "attr_bimodgnn": {"group": "attr_bimodgnn", "use_attr": True, "alpha": 1.0, "beta": 0.1},
    "wo_attr": {"group": "ablations", "use_attr": False, "alpha": 1.0, "beta": 0.1},
    "wo_mi": {"group": "ablations", "use_attr": True, "alpha": 1.0, "beta": 0.0},
    "wo_col": {"group": "ablations", "use_attr": True, "alpha": 0.0, "beta": 0.1},
}


def _build_eval_cache(graph: Any) -> dict[str, Any]:
    edges = graph.edge_index_uv.detach().cpu().numpy().astype(np.int64, copy=False)
    adj = sparse.csr_matrix(
        (np.ones(edges.shape[1], dtype=np.float64), (edges[0], edges[1])),
        shape=(int(graph.num_u), int(graph.num_v)),
    )
    coocc_csr = (adj.T @ adj).tocsr()
    repo_texts = resolve_repo_texts_from_graph(graph)
    tfidf_matrix = build_tfidf_matrix(repo_texts) if repo_texts is not None else None
    return {"coocc_csr": coocc_csr, "repo_texts": repo_texts, "tfidf_matrix": tfidf_matrix}


def _load_existing_stub(json_path: Path) -> dict[str, Any]:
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


def run_sensitivity_sweeps(
    graph: Any,
    eval_cache: dict[str, Any],
    seeds: list[int],
    device: str,
    out_path: Path,
) -> None:
    """Run alpha in {0.5, 1.0, 2.0}, beta in {0.0, 0.1, 0.5}, and K in {8, 12, 16, 20} on github_core."""
    print(f"=== Hyperparameter Sensitivity Sweeps on {graph.name} ===", flush=True)
    alpha_sweep: dict[str, Any] = {}
    for a in (0.5, 1.0, 2.0):
        runs = [
            run_attr_bimodgnn(graph, k=16, seed=s, alpha=a, beta=0.1, use_attr=True, device=device, eval_cache=eval_cache)
            for s in seeds
        ]
        s_doc = summarize_method_runs(runs, group="ablations")
        alpha_sweep[str(a)] = {
            "param": "alpha",
            "value": float(a),
            "alpha": float(a),
            "beta": 0.1,
            "k": 16,
            "metrics_mean": s_doc["metrics_mean"],
            "metrics_std": s_doc["metrics_std"],
            "stability_nmi": s_doc["stability_nmi"],
            "stability_ari": s_doc["stability_ari"],
        }
        print(f"  alpha={a}: Q_bip={s_doc['metrics_mean']['q_bip']:.4f}±{s_doc['metrics_std']['q_bip']:.4f}", flush=True)

    beta_sweep: dict[str, Any] = {}
    for b in (0.0, 0.1, 0.5):
        runs = [
            run_attr_bimodgnn(graph, k=16, seed=s, alpha=1.0, beta=b, use_attr=True, device=device, eval_cache=eval_cache)
            for s in seeds
        ]
        s_doc = summarize_method_runs(runs, group="ablations")
        beta_sweep[str(b)] = {
            "param": "beta",
            "value": float(b),
            "alpha": 1.0,
            "beta": float(b),
            "k": 16,
            "metrics_mean": s_doc["metrics_mean"],
            "metrics_std": s_doc["metrics_std"],
            "stability_nmi": s_doc["stability_nmi"],
            "stability_ari": s_doc["stability_ari"],
        }
        print(f"  beta={b}: Q_bip={s_doc['metrics_mean']['q_bip']:.4f}±{s_doc['metrics_std']['q_bip']:.4f}", flush=True)

    k_sweep: dict[str, Any] = {}
    for kv in (8, 12, 16, 20):
        runs = [
            run_attr_bimodgnn(graph, k=kv, seed=s, alpha=1.0, beta=0.1, use_attr=True, device=device, eval_cache=eval_cache)
            for s in seeds
        ]
        s_doc = summarize_method_runs(runs, group="ablations")
        k_sweep[str(kv)] = {
            "param": "k",
            "value": int(kv),
            "alpha": 1.0,
            "beta": 0.1,
            "k": int(kv),
            "metrics_mean": s_doc["metrics_mean"],
            "metrics_std": s_doc["metrics_std"],
            "stability_nmi": s_doc["stability_nmi"],
            "stability_ari": s_doc["stability_ari"],
        }
        print(f"  K={kv}: Q_bip={s_doc['metrics_mean']['q_bip']:.4f}±{s_doc['metrics_std']['q_bip']:.4f}", flush=True)

    payload = {
        "dataset": str(graph.name),
        "seeds": list(seeds),
        "alpha_sweep": alpha_sweep,
        "beta_sweep": beta_sweep,
        "k_sweep": k_sweep,
    }
    save_json(payload, out_path)
    print(f"Saved sensitivity sweep to {out_path}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Attr-BiModGNN, ablations, and sensitivity sweeps.")
    parser.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    parser.add_argument("--variants", nargs="+", default=list(VARIANT_SPECS.keys()))
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--run-sensitivity", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    for ds in args.datasets:
        print(f"=== Dataset: {ds} ===", flush=True)
        graph = load_bipartite_graph(ds, cache_dir=DEFAULT_CACHE_DIR)
        eval_cache = _build_eval_cache(graph)
        meta_enc = graph.metadata.get("coherence_encoder") if isinstance(graph.metadata, dict) else None
        svd_cache = compute_structural_svd_features(graph, n_components=128, seed=42) if "wo_attr" in args.variants else None

        for variant in args.variants:
            spec = VARIANT_SPECS[variant]
            group = spec["group"]
            ds_out_dir = DEFAULT_OUT_ROOT / group / ds
            ds_out_dir.mkdir(parents=True, exist_ok=True)
            runs = []
            for seed in args.seeds:
                seed_json = ds_out_dir / f"{variant}_seed{seed}.json"
                seed_npz = ds_out_dir / f"{variant}_seed{seed}_assignments.npz"
                if args.skip_existing and seed_json.exists() and seed_npz.exists():
                    print(f"  [SKIP] {ds}/{variant}/seed{seed}", flush=True)
                    runs.append(_load_existing_stub(seed_json))
                    continue

                res = run_attr_bimodgnn(
                    graph,
                    seed=seed,
                    alpha=spec["alpha"],
                    beta=spec["beta"],
                    use_attr=spec["use_attr"],
                    method_name=variant,
                    device=args.device,
                    eval_cache=eval_cache,
                    svd_cache=svd_cache if not spec["use_attr"] else None,
                )
                save_run_outputs(res, ds_out_dir, save_assignments=True)
                runs.append(res)
                qb = res.metrics.get("q_bip", 0.0)
                extra = (
                    f"NMI={res.metrics['nmi']:.4f}"
                    if "nmi" in res.metrics
                    else f"coh={res.metrics.get('semantic_coherence', 0.0):.4f}"
                )
                print(
                    f"  {variant:13s} seed={seed} | act_u={res.active_clusters_u:2d} act_v={res.active_clusters_v:2d} "
                    f"max_sh={res.max_cluster_share:.2f} | Q_bip={qb:.4f} | {extra} | VRAM={res.peak_vram_mb:.1f}MB | {res.total_train_sec:.2f}s",
                    flush=True,
                )

            summary = summarize_method_runs(runs, group=group, coherence_encoder=meta_enc)
            save_summary_outputs(summary, ds_out_dir, method=variant)
            print(
                f"  -> Summary {ds}/{variant}: Q_bip={summary['metrics_mean']['q_bip']:.4f}±"
                f"{summary['metrics_std']['q_bip']:.4f}, stab_NMI={summary['stability_nmi']:.4f}",
                flush=True,
            )

        if args.run_sensitivity and ds == "github_core":
            sens_out = DEFAULT_OUT_ROOT / "ablations" / "github_core_sensitivity.json"
            if not (args.skip_existing and sens_out.exists()):
                run_sensitivity_sweeps(graph, eval_cache, args.seeds, args.device, sens_out)


if __name__ == "__main__":
    main()
