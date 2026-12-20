"""Step 9: Consolidated Summary Tables, Paired Statistical Tests, and Publication Figures."""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import load_bipartite_graph
from src.eval.stats import paired_significance_test
from src.utils.io import load_json, save_json

OUT_ROOT = REPO_ROOT / "experiments" / "outputs"
SUM_DIR = OUT_ROOT / "summary"
FIG_DIR = OUT_ROOT / "figures"
CACHE_DIR = REPO_ROOT / "data" / "cache"

DATASETS = ["webkb", "wisconsin", "imdb", "github_core", "github_full"]
BENCHMARKS = ["webkb", "wisconsin", "imdb"]
GITHUB_DS = ["github_core", "github_full"]
SEEDS = [42, 43, 44, 45, 46]

METHOD_GROUPS: list[tuple[str, str]] = [
    ("proj_louvain", "classical"),
    ("proj_leiden", "classical"),
    ("spectral_coclus", "classical"),
    ("bimod", "classical"),
    ("coin", "deep_baselines"),
    ("shgp", "deep_baselines"),
    ("cp_gnn", "deep_baselines"),
    ("attr_bimodgnn", "attr_bimodgnn"),
    ("wo_attr", "ablations"),
    ("wo_mi", "ablations"),
    ("wo_col", "ablations"),
]

DISPLAY_NAMES = {
    "proj_louvain": "Proj-Louvain",
    "proj_leiden": "Proj-Leiden",
    "spectral_coclus": "Spectral-CoClus",
    "bimod": "BiMod",
    "coin": "COIN",
    "shgp": "SHGP",
    "cp_gnn": "CP-GNN",
    "attr_bimodgnn": "Attr-BiModGNN",
    "wo_attr": "w/o Attr",
    "wo_mi": "w/o MI",
    "wo_col": "w/o Col",
}


def _load_seed_metrics(group: str, ds: str, method: str, metric: str) -> list[float]:
    vals = []
    for s in SEEDS:
        p = OUT_ROOT / group / ds / f"{method}_seed{s}.json"
        d = load_json(p)
        vals.append(float(d["metrics"][metric]))
    return vals


def build_consolidated_and_stats() -> tuple[dict[str, Any], dict[str, Any]]:
    SUM_DIR.mkdir(parents=True, exist_ok=True)
    consolidated: dict[str, Any] = {"datasets": {}}
    csv_rows: list[dict[str, Any]] = []

    for ds in DATASETS:
        ds_block: dict[str, Any] = {}
        for method, group in METHOD_GROUPS:
            sp = OUT_ROOT / group / ds / f"{method}_summary.json"
            if not sp.exists():
                continue
            s_doc = load_json(sp)
            ds_block[method] = s_doc
            mm = s_doc["metrics_mean"]
            ms = s_doc["metrics_std"]
            row = {
                "dataset": ds,
                "group": group,
                "method": method,
                "q_bip_mean": mm.get("q_bip", 0.0),
                "q_bip_std": ms.get("q_bip", 0.0),
                "intra_edge_ratio_mean": mm.get("intra_edge_ratio", 0.0),
                "conductance_mean": mm.get("conductance", 0.0),
                "nmi_mean": mm.get("nmi", ""),
                "nmi_std": ms.get("nmi", ""),
                "ari_mean": mm.get("ari", ""),
                "ari_std": ms.get("ari", ""),
                "macro_f1_mean": mm.get("macro_f1", ""),
                "semantic_coherence_mean": mm.get("semantic_coherence", ""),
                "semantic_coherence_std": ms.get("semantic_coherence", ""),
                "topic_npmi_mean": mm.get("topic_npmi", ""),
                "stability_nmi": s_doc.get("stability_nmi", 0.0),
                "stability_ari": s_doc.get("stability_ari", 0.0),
                "peak_vram_mb_max": s_doc.get("peak_vram_mb_max", 0.0),
                "total_train_sec_mean": s_doc.get("total_train_sec_mean", 0.0),
            }
            csv_rows.append(row)
        consolidated["datasets"][ds] = ds_block

    save_json(consolidated, SUM_DIR / "consolidated_results.json")
    if csv_rows:
        with (SUM_DIR / "consolidated_table.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)

    # Paired statistical significance tests: Attr-BiModGNN vs every other method
    stat_tests: dict[str, Any] = {"reference_method": "attr_bimodgnn", "comparisons": {}}
    for ds in DATASETS:
        stat_tests["comparisons"][ds] = {}
        metrics_to_test = ["q_bip", "nmi", "ari", "macro_f1"] if ds in BENCHMARKS else ["q_bip", "semantic_coherence", "intra_edge_ratio", "conductance"]
        for method, group in METHOD_GROUPS:
            if method == "attr_bimodgnn":
                continue
            stat_tests["comparisons"][ds][method] = {}
            for mk in metrics_to_test:
                a_vals = _load_seed_metrics("attr_bimodgnn", ds, "attr_bimodgnn", mk)
                b_vals = _load_seed_metrics(group, ds, method, mk)
                stat_tests["comparisons"][ds][method][mk] = paired_significance_test(a_vals, b_vals)

    save_json(stat_tests, SUM_DIR / "statistical_tests.json")
    return consolidated, stat_tests


def generate_figures(consolidated: dict[str, Any]) -> list[Path]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})

    # Figure 1: Labeled Benchmarks NMI & Q_bip comparison
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    main_methods = ["proj_louvain", "proj_leiden", "spectral_coclus", "bimod", "coin", "shgp", "cp_gnn", "attr_bimodgnn"]
    x = np.arange(len(BENCHMARKS))
    w = 0.10
    for ax_idx, metric in enumerate(["nmi", "q_bip"]):
        ax = axes[ax_idx]
        for i, m in enumerate(main_methods):
            means = [consolidated["datasets"][ds][m]["metrics_mean"][metric] for ds in BENCHMARKS]
            stds = [consolidated["datasets"][ds][m]["metrics_std"][metric] for ds in BENCHMARKS]
            offset = (i - (len(main_methods) - 1) / 2.0) * w
            color = "#d62728" if m == "attr_bimodgnn" else None
            ax.bar(x + offset, means, width=w, yerr=stds, capsize=2, label=DISPLAY_NAMES[m], color=color)
        ax.set_xticks(x)
        ax.set_xticklabels([d.upper() for d in BENCHMARKS])
        ax.set_ylabel("NMI" if metric == "nmi" else "Barber's Q_bip")
        ax.set_title(f"Benchmark Comparison: {metric.upper()} (5 seeds)")
    axes[1].legend(loc="upper right", fontsize=8, ncol=2)
    fig.tight_layout()
    p1 = FIG_DIR / "fig1_benchmark_comparison.png"
    fig.savefig(p1, dpi=180)
    plt.close(fig)
    saved.append(p1)

    # Figure 2: GitHub Core & Full Q_bip and Semantic Coherence
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax_idx, metric in enumerate(["q_bip", "semantic_coherence"]):
        ax = axes[ax_idx]
        x_g = np.arange(len(GITHUB_DS))
        for i, m in enumerate(main_methods):
            means = [consolidated["datasets"][ds][m]["metrics_mean"][metric] for ds in GITHUB_DS]
            stds = [consolidated["datasets"][ds][m]["metrics_std"][metric] for ds in GITHUB_DS]
            offset = (i - (len(main_methods) - 1) / 2.0) * w
            color = "#d62728" if m == "attr_bimodgnn" else None
            ax.bar(x_g + offset, means, width=w, yerr=stds, capsize=2, label=DISPLAY_NAMES[m], color=color)
        ax.set_xticks(x_g)
        ax.set_xticklabels(["GitHub Core\n(21.5k U, 4.6k V)", "GitHub Full\n(21.5k U, 36.8k V)"])
        ax.set_ylabel("Barber's Q_bip" if metric == "q_bip" else "Independent Semantic Coherence")
        ax.set_title(f"GitHub Repo–Topic: {metric}")
    axes[1].legend(loc="lower right", fontsize=8, ncol=2)
    fig.tight_layout()
    p2 = FIG_DIR / "fig2_github_comparison.png"
    fig.savefig(p2, dpi=180)
    plt.close(fig)
    saved.append(p2)

    # Figure 3: Ablation Study + Hyperparameter Sensitivity (alpha, beta, K)
    sens_path = OUT_ROOT / "ablations" / "github_core_sensitivity.json"
    sens = load_json(sens_path) if sens_path.exists() else None
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    # Panel (a): Ablation on GitHub Core & Full
    ax = axes[0, 0]
    abl_methods = ["attr_bimodgnn", "wo_attr", "wo_mi", "wo_col"]
    xa = np.arange(len(abl_methods))
    core_q = [consolidated["datasets"]["github_core"][m]["metrics_mean"]["q_bip"] for m in abl_methods]
    core_e = [consolidated["datasets"]["github_core"][m]["metrics_std"]["q_bip"] for m in abl_methods]
    full_q = [consolidated["datasets"]["github_full"][m]["metrics_mean"]["q_bip"] for m in abl_methods]
    full_e = [consolidated["datasets"]["github_full"][m]["metrics_std"]["q_bip"] for m in abl_methods]
    ax.bar(xa - 0.18, core_q, width=0.35, yerr=core_e, capsize=3, label="GitHub Core")
    ax.bar(xa + 0.18, full_q, width=0.35, yerr=full_e, capsize=3, label="GitHub Full")
    ax.set_xticks(xa)
    ax.set_xticklabels([DISPLAY_NAMES[m] for m in abl_methods])
    ax.set_ylabel("Barber's Q_bip")
    ax.set_title("(a) Ablation Study (GitHub)")
    ax.legend()

    if sens is not None:
        # Panel (b): Alpha sweep
        ax = axes[0, 1]
        alphas = [0.5, 1.0, 2.0]
        aq = [sens["alpha_sweep"][str(a)]["metrics_mean"]["q_bip"] for a in alphas]
        ae = [sens["alpha_sweep"][str(a)]["metrics_std"]["q_bip"] for a in alphas]
        ax.errorbar(alphas, aq, yerr=ae, marker="o", capsize=4, linewidth=2)
        ax.set_xlabel("Collapse Reg. Weight (alpha)")
        ax.set_ylabel("Barber's Q_bip")
        ax.set_title("(b) Sensitivity to alpha (beta=0.1, K=16)")

        # Panel (c): Beta sweep
        ax = axes[1, 0]
        betas = [0.0, 0.1, 0.5]
        bq = [sens["beta_sweep"][str(b)]["metrics_mean"]["q_bip"] for b in betas]
        be = [sens["beta_sweep"][str(b)]["metrics_std"]["q_bip"] for b in betas]
        ax.errorbar(betas, bq, yerr=be, marker="s", capsize=4, linewidth=2, color="#2ca02c")
        ax.set_xlabel("Co-Cluster MI Weight (beta)")
        ax.set_ylabel("Barber's Q_bip")
        ax.set_title("(c) Sensitivity to beta (alpha=1.0, K=16)")

        # Panel (d): K sweep
        ax = axes[1, 1]
        ks = [8, 12, 16, 20]
        kq = [sens["k_sweep"][str(k)]["metrics_mean"]["q_bip"] for k in ks]
        ke = [sens["k_sweep"][str(k)]["metrics_std"]["q_bip"] for k in ks]
        ax.errorbar(ks, kq, yerr=ke, marker="^", capsize=4, linewidth=2, color="#9467bd")
        ax.set_xticks(ks)
        ax.set_xlabel("Number of Communities (K)")
        ax.set_ylabel("Barber's Q_bip")
        ax.set_title("(d) Sensitivity to K (GitHub Core)")

    fig.tight_layout()
    p3 = FIG_DIR / "fig3_ablation_and_sensitivity.png"
    fig.savefig(p3, dpi=180)
    plt.close(fig)
    saved.append(p3)

    # Figure 4: GitHub Core Community Visualization (2D PCA of Repo Embeddings colored by Attr-BiModGNN)
    graph = load_bipartite_graph("github_core", cache_dir=CACHE_DIR)
    npz_path = OUT_ROOT / "attr_bimodgnn" / "github_core" / "attr_bimodgnn_seed42_assignments.npz"
    if npz_path.exists():
        npz = np.load(npz_path, allow_pickle=False)
        pred_u = npz["pred_u"]
        rng = np.random.default_rng(42)
        idx = rng.choice(len(pred_u), size=min(4000, len(pred_u)), replace=False)
        xu_sub = graph.x_u[idx].detach().cpu().numpy()
        coords = PCA(n_components=2, random_state=42).fit_transform(xu_sub)
        fig, ax = plt.subplots(figsize=(9, 7))
        sc = ax.scatter(coords[:, 0], coords[:, 1], c=pred_u[idx], cmap="tab20", s=6, alpha=0.65)
        ax.set_xlabel("PCA Component 1")
        ax.set_ylabel("PCA Component 2")
        ax.set_title("GitHub Core Repositories Colored by Attr-BiModGNN Communities (K=16, seed=42)")
        fig.colorbar(sc, ax=ax, label="Community ID")
        fig.tight_layout()
        p4 = FIG_DIR / "fig4_github_core_communities_pca.png"
        fig.savefig(p4, dpi=180)
        plt.close(fig)
        saved.append(p4)

    # Figure 5: Training Convergence & Peak VRAM on GitHub Core / Full
    seed42_core = load_json(OUT_ROOT / "attr_bimodgnn" / "github_core" / "attr_bimodgnn_seed42.json")
    seed42_full = load_json(OUT_ROOT / "attr_bimodgnn" / "github_full" / "attr_bimodgnn_seed42.json")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    ax = axes[0]
    hist_c = seed42_core["config"].get("loss_history", [])
    hist_f = seed42_full["config"].get("loss_history", [])
    if hist_c:
        ax.plot([h["epoch"] for h in hist_c], [h["q_bip_soft"] for h in hist_c], marker="o", label="GitHub Core (soft Q_bip)")
    if hist_f:
        ax.plot([h["epoch"] for h in hist_f], [h["q_bip_soft"] for h in hist_f], marker="s", label="GitHub Full (soft Q_bip)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Differentiable Soft Q_bip")
    ax.set_title("Attr-BiModGNN Training Convergence (seed=42)")
    ax.legend()

    ax = axes[1]
    gpu_methods = ["coin", "shgp", "cp_gnn", "attr_bimodgnn"]
    xg = np.arange(len(gpu_methods))
    v_core = [consolidated["datasets"]["github_core"][m]["peak_vram_mb_max"] for m in gpu_methods]
    v_full = [consolidated["datasets"]["github_full"][m]["peak_vram_mb_max"] for m in gpu_methods]
    ax.bar(xg - 0.18, v_core, width=0.35, label="GitHub Core")
    ax.bar(xg + 0.18, v_full, width=0.35, label="GitHub Full")
    ax.set_xticks(xg)
    ax.set_xticklabels([DISPLAY_NAMES[m] for m in gpu_methods])
    ax.set_ylabel("Peak CUDA VRAM (MiB)")
    ax.set_title("GPU Memory Footprint (RTX 3050 / Colab-Ready)")
    ax.legend()
    fig.tight_layout()
    p5 = FIG_DIR / "fig5_convergence_and_vram.png"
    fig.savefig(p5, dpi=180)
    plt.close(fig)
    saved.append(p5)

    return saved


def build_qualitative_github_communities() -> Path:
    """Export qualitative top-topic summary for Attr-BiModGNN communities on github_core."""
    graph = load_bipartite_graph("github_core", cache_dir=CACHE_DIR)
    npz_path = OUT_ROOT / "attr_bimodgnn" / "github_core" / "attr_bimodgnn_seed42_assignments.npz"
    npz = np.load(npz_path, allow_pickle=False)
    pred_u = npz["pred_u"]
    pred_v = npz["pred_v"]
    edges = graph.edge_index_uv.detach().cpu().numpy()
    deg_v = np.bincount(edges[1], minlength=int(graph.num_v))
    topic_names = graph.metadata.get("v_names") or graph.metadata.get("topic_names") or [f"topic_{i}" for i in range(int(graph.num_v))]

    communities: list[dict[str, Any]] = []
    for cid in sorted(int(c) for c in np.unique(np.concatenate([pred_u, pred_v]))):
        u_cnt = int(np.sum(pred_u == cid))
        v_idx = np.nonzero(pred_v == cid)[0]
        v_sorted = v_idx[np.argsort(-deg_v[v_idx])]
        top_topics = [
            {"topic": str(topic_names[i]), "degree": int(deg_v[i])}
            for i in v_sorted[:10]
            if str(topic_names[i]).lower() != "python"
        ]
        communities.append(
            {
                "community_id": cid,
                "num_repos": u_cnt,
                "num_topics": int(len(v_idx)),
                "top_topics": top_topics,
            }
        )
    out_path = SUM_DIR / "github_core_qualitative_communities.json"
    save_json({"dataset": "github_core", "method": "attr_bimodgnn", "seed": 42, "communities": communities}, out_path)
    return out_path


def main() -> None:
    consolidated, _ = build_consolidated_and_stats()
    qual_path = build_qualitative_github_communities()
    figs = generate_figures(consolidated)
    print(f"Generated consolidated summary, statistical tests, {qual_path.name}, and {len(figs)} figures:", flush=True)
    for f in figs:
        print(f"  - {f}", flush=True)


if __name__ == "__main__":
    main()
