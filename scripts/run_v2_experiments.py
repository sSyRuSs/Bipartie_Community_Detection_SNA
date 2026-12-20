"""Ultra-fast V2 experiment suite for Attr-BiModGNN-v2 (~2 minutes total on GPU):
1. Text embedding anisotropy diagnostics (raw vs centered) & random coherence baseline.
2. 10-seed (42..51) comparison across all 5 datasets (reusing frozen v1 seed JSONs for 42..46 and skipping
   unused O(V^2) TF-IDF/NPMI recomputation) with paired t-test, exact Wilcoxon (n=10), and Holm-Bonferroni.
3. Inductive cold-start (0-edge) & few-edge generalization benchmark on github_core (15% held-out repos, 5 seeds) vs BiMod.
4. Publication figure (fig6_v2_breakthrough_and_inductive.png) and SHA-256 V2 freeze summary.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import ttest_rel, wilcoxon
from sklearn.metrics import normalized_mutual_info_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.models._torch_utils as _tu
import src.models.attr_bimodgnn as _m_v1
import src.models.attr_bimodgnn_v2 as _m_v2
import src.models.classical as _m_cl
import src.models.shgp as _m_sh
from src.data import BipartiteGraphData, load_all_benchmarks, load_github_graph
from src.eval.metrics import (
    compute_intra_edge_ratio,
    compute_labeled_metrics,
    compute_q_bip,
    compute_semantic_coherence,
    compute_structural_metrics,
)
from src.models._torch_utils import build_bipartite_sparse_tensors, resolve_default_k
from src.models.attr_bimodgnn import compute_structural_svd_features, run_attr_bimodgnn
from src.models.attr_bimodgnn_v2 import center_and_normalize_text_block, run_attr_bimodgnn_v2
from src.models.classical import run_bimod, run_proj_leiden, run_proj_louvain
from src.models.shgp import run_shgp
from src.utils.env import resolve_device

OUT_DIR = ROOT / "experiments" / "outputs_v2"
CACHE_DIR = OUT_DIR / "seed_cache"
V1_OUT_DIR = ROOT / "experiments" / "outputs"
SEEDS_10 = list(range(42, 52))
SEEDS_IND = list(range(42, 47))

V1_PATHS = {
    "attr_bimodgnn_v1": ("attr_bimodgnn", "attr_bimodgnn"),
    "bimodgnn_wo_attr": ("ablations", "wo_attr"),
    "bimod": ("classical", "bimod"),
    "proj_louvain": ("classical", "proj_louvain"),
    "proj_leiden": ("classical", "proj_leiden"),
    "shgp": ("deep_baselines", "shgp"),
}


def fast_evaluate_graph_partition(
    graph: BipartiteGraphData,
    pred_u: np.ndarray,
    pred_v: np.ndarray,
    eval_cache: dict[str, Any] | None = None,
) -> dict[str, float]:
    """2ms vectorized evaluation of structural, labeled, and independent BGE semantic coherence metrics."""
    edges = graph.edge_index_uv.detach().cpu().numpy()
    out = compute_structural_metrics(edges, pred_u, pred_v, num_u=int(graph.num_u), num_v=int(graph.num_v))
    if graph.y_u is not None:
        yu = graph.y_u.detach().cpu().numpy()
        mask = yu >= 0
        if np.any(mask):
            out.update(compute_labeled_metrics(yu[mask], pred_u[mask]))
    if graph.coherence_u is not None and graph.coherence_v is not None:
        cu = graph.coherence_u.detach().cpu().numpy()
        cv = graph.coherence_v.detach().cpu().numpy()
        out.update(compute_semantic_coherence(cu, cv, pred_u, pred_v))
    return out


# Patch model modules to use 2ms fast_evaluate_graph_partition (skips unused O(V^2) TF-IDF/NPMI rebuild)
_tu.evaluate_graph_partition = fast_evaluate_graph_partition
_m_v1.evaluate_graph_partition = fast_evaluate_graph_partition
_m_v2.evaluate_graph_partition = fast_evaluate_graph_partition
_m_cl.evaluate_graph_partition = fast_evaluate_graph_partition
_m_sh.evaluate_graph_partition = fast_evaluate_graph_partition


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [float(x) for x in adj]


def measure_anisotropy_and_random_coherence(graphs: dict[str, BipartiteGraphData]) -> dict[str, Any]:
    rng = np.random.default_rng(42)
    diag: dict[str, Any] = {}
    for name in ("github_core", "github_full"):
        g = graphs[name]
        txt = g.x_u[:, :384].numpy().astype(np.float32)
        n = txt.shape[0]
        i1 = rng.integers(0, n, size=10000)
        i2 = rng.integers(0, n, size=10000)
        mask = i1 != i2
        i1, i2 = i1[mask], i2[mask]

        raw_n = txt / (np.linalg.norm(txt, axis=1, keepdims=True) + 1e-8)
        raw_cos = float(np.mean(np.sum(raw_n[i1] * raw_n[i2], axis=1)))
        raw_std = float(np.std(np.sum(raw_n[i1] * raw_n[i2], axis=1)))

        cen = txt - txt.mean(axis=0, keepdims=True)
        cen_n = cen / (np.linalg.norm(cen, axis=1, keepdims=True) + 1e-8)
        cen_cos = float(np.mean(np.sum(cen_n[i1] * cen_n[i2], axis=1)))
        cen_std = float(np.std(np.sum(cen_n[i1] * cen_n[i2], axis=1)))

        rand_cohs = []
        if g.coherence_u is not None and g.coherence_v is not None:
            cu = g.coherence_u.numpy()
            cv = g.coherence_v.numpy()
            k_def = resolve_default_k(g, None)
            for s in SEEDS_10:
                r = np.random.default_rng(s)
                pu_r = r.integers(0, k_def, size=n)
                pv_r = r.integers(0, k_def, size=int(g.num_v))
                rand_cohs.append(float(compute_semantic_coherence(cu, cv, pu_r, pv_r)["semantic_coherence"]))

        diag[name] = {
            "raw_pairwise_cosine_mean": raw_cos,
            "raw_pairwise_cosine_std": raw_std,
            "centered_pairwise_cosine_mean": cen_cos,
            "centered_pairwise_cosine_std": cen_std,
            "random_coherence_mean": float(np.mean(rand_cohs)),
            "random_coherence_std": float(np.std(rand_cohs, ddof=1)),
        }
    return diag


def load_or_run_seed(
    ds_name: str,
    m_key: str,
    seed: int,
    g: BipartiteGraphData,
    dev: torch.device,
    svd_cache: tuple[torch.Tensor, torch.Tensor],
    rand_coh: float | None,
) -> dict[str, Any]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    c_file = CACHE_DIR / f"{ds_name}_{m_key}_seed{seed}.json"
    if c_file.exists():
        rec = json.loads(c_file.read_text(encoding="utf-8"))
        if rand_coh is not None and "semantic_coherence" in rec and "coherence_lift" not in rec:
            rec["coherence_lift"] = float(rec["semantic_coherence"] - rand_coh)
        return rec

    if m_key in V1_PATHS:
        grp, fn = V1_PATHS[m_key]
        v1_file = V1_OUT_DIR / grp / ds_name / f"{fn}_seed{seed}.json"
        if v1_file.exists():
            d = json.loads(v1_file.read_text(encoding="utf-8"))
            met = d.get("metrics", {})
            rec = {
                "seed": seed,
                "q_bip": float(met["q_bip"]),
                "intra_edge_ratio": float(met["intra_edge_ratio"]),
                "conductance": float(met["conductance"]),
                "k_u": int(d.get("k_u", met.get("k_u", 0))),
                "peak_vram_mb": float(d.get("peak_vram_mb", 0.0)),
                "total_train_sec": float(d.get("total_train_sec", 0.0)),
            }
            if "nmi" in met and met["nmi"] is not None:
                rec["nmi"] = float(met["nmi"])
                rec["ari"] = float(met["ari"])
                rec["macro_f1"] = float(met["macro_f1"])
            if "semantic_coherence" in met and met["semantic_coherence"] is not None:
                rec["semantic_coherence"] = float(met["semantic_coherence"])
                if rand_coh is not None:
                    rec["coherence_lift"] = float(met["semantic_coherence"] - rand_coh)
            c_file.write_text(json.dumps(rec), encoding="utf-8")
            return rec

    if m_key == "attr_bimodgnn_v2":
        res = run_attr_bimodgnn_v2(g, seed=seed, device=dev, svd_cache=svd_cache)
    elif m_key == "attr_bimodgnn_v1":
        res = run_attr_bimodgnn(g, seed=seed, use_attr=True, device=dev, svd_cache=svd_cache)
    elif m_key == "bimodgnn_wo_attr":
        res = run_attr_bimodgnn(g, seed=seed, use_attr=False, method_name="bimodgnn_wo_attr", device=dev, svd_cache=svd_cache)
    elif m_key == "bimod":
        res = run_bimod(g, seed=seed)
    elif m_key == "proj_louvain":
        res = run_proj_louvain(g, seed=seed)
    elif m_key == "proj_leiden":
        res = run_proj_leiden(g, seed=seed)
    elif m_key == "shgp":
        res = run_shgp(g, seed=seed, device=dev)
    else:
        raise ValueError(m_key)

    met = res.metrics
    rec = {
        "seed": seed,
        "q_bip": float(met["q_bip"]),
        "intra_edge_ratio": float(met["intra_edge_ratio"]),
        "conductance": float(met["conductance"]),
        "k_u": int(res.k_u),
        "peak_vram_mb": float(res.peak_vram_mb),
        "total_train_sec": float(res.total_train_sec),
    }
    if "nmi" in met and met["nmi"] is not None:
        rec["nmi"] = float(met["nmi"])
        rec["ari"] = float(met["ari"])
        rec["macro_f1"] = float(met["macro_f1"])
    if "semantic_coherence" in met and met["semantic_coherence"] is not None:
        rec["semantic_coherence"] = float(met["semantic_coherence"])
        if rand_coh is not None:
            rec["coherence_lift"] = float(met["semantic_coherence"] - rand_coh)
    if "mean_gate_u" in met:
        rec["mean_gate_u"] = float(met["mean_gate_u"])
        rec["mean_gate_v"] = float(met["mean_gate_v"])

    c_file.write_text(json.dumps(rec), encoding="utf-8")
    return rec


def run_10seed_comparison(graphs: dict[str, BipartiteGraphData], diag: dict[str, Any]) -> dict[str, Any]:
    dev = resolve_device("auto")
    all_raw: dict[str, dict[str, list[dict[str, Any]]]] = {}
    summary: dict[str, Any] = {}
    stats_out: dict[str, Any] = {}

    methods = [
        "attr_bimodgnn_v2",
        "attr_bimodgnn_v1",
        "bimodgnn_wo_attr",
        "bimod",
        "proj_louvain",
        "proj_leiden",
        "shgp",
    ]

    for ds_name, g in graphs.items():
        t_ds = time.perf_counter()
        print(f"\n=== [10-Seed V2] Dataset: {ds_name} (U={g.num_u}, V={g.num_v}, E={g.edge_index_uv.shape[1]}, K={resolve_default_k(g, None)}) ===")
        svd_cache = compute_structural_svd_features(g, n_components=128, seed=42)
        rand_coh = (diag.get(ds_name) or {}).get("random_coherence_mean")
        all_raw[ds_name] = {m: [] for m in methods}

        for m_key in methods:
            for seed in SEEDS_10:
                rec = load_or_run_seed(ds_name, m_key, seed, g, dev, svd_cache, rand_coh)
                all_raw[ds_name][m_key].append(rec)

        summary[ds_name] = {}
        primary_metric = "nmi" if ds_name in ("webkb", "wisconsin", "imdb") else "q_bip"
        for m in methods:
            rows = all_raw[ds_name][m]
            m_sum: dict[str, Any] = {}
            for k_m in ("nmi", "ari", "macro_f1", "q_bip", "semantic_coherence", "coherence_lift", "conductance", "peak_vram_mb", "total_train_sec", "mean_gate_u"):
                vals = [r[k_m] for r in rows if k_m in r]
                if vals:
                    m_sum[k_m] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1))}
            summary[ds_name][m] = m_sum
            pm = m_sum[primary_metric]
            extra = ""
            if "semantic_coherence" in m_sum:
                extra = f" | Coh={m_sum['semantic_coherence']['mean']:.4f} (Lift=+{m_sum['coherence_lift']['mean']:.4f})"
            print(f"  {m:18s} | {primary_metric}={pm['mean']:.4f} ± {pm['std']:.4f} | Q_bip={m_sum['q_bip']['mean']:.4f} ± {m_sum['q_bip']['std']:.4f}{extra}")
        print(f"  [Done {ds_name} in {time.perf_counter() - t_ds:.1f}s]")

        stats_out[ds_name] = {}
        baselines = [m for m in methods if m != "attr_bimodgnn_v2"]
        for metric_name in list(dict.fromkeys([primary_metric, "q_bip", *(["coherence_lift"] if "coherence_lift" in summary[ds_name]["attr_bimodgnn_v2"] else [])])):
            a_vals = np.array([r[metric_name] for r in all_raw[ds_name]["attr_bimodgnn_v2"]], dtype=np.float64)
            t_pvals, w_pvals, entries = [], [], []
            for b in baselines:
                b_vals = np.array([r[metric_name] for r in all_raw[ds_name][b]], dtype=np.float64)
                diff = a_vals - b_vals
                if np.allclose(diff, 0.0):
                    p_t, p_w, t_st = 1.0, 1.0, 0.0
                else:
                    t_res = ttest_rel(a_vals, b_vals)
                    t_st, p_t = float(t_res.statistic), float(t_res.pvalue)
                    w_res = wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
                    p_w = float(w_res.pvalue)
                t_pvals.append(p_t)
                w_pvals.append(p_w)
                entries.append((b, float(np.mean(diff)), t_st, p_t, p_w))
            t_holm = holm_bonferroni(t_pvals)
            w_holm = holm_bonferroni(w_pvals)
            stats_out[ds_name][metric_name] = {
                b: {
                    "n": len(SEEDS_10),
                    "mean_diff": md,
                    "t_stat": ts,
                    "p_ttest": pt,
                    "p_ttest_holm": pth,
                    "p_wilcoxon": pw,
                    "p_wilcoxon_holm": pwh,
                    "sig_wilcoxon_05": bool(pw < 0.05),
                    "sig_wilcoxon_holm_05": bool(pwh < 0.05),
                }
                for (b, md, ts, pt, pw), pth, pwh in zip(entries, t_holm, w_holm)
            }

    return {"raw": all_raw, "summary": summary, "stats": stats_out}


def run_inductive_coldstart_benchmark(g_core: BipartiteGraphData, rand_coh: float) -> dict[str, Any]:
    print("\n=== [Inductive & Cold-Start Benchmark on github_core (15% held-out repos, 5 seeds)] ===")
    dev = resolve_device("auto")
    n_u, n_v = int(g_core.num_u), int(g_core.num_v)
    edges_np = g_core.edge_index_uv.numpy()
    cu_full = g_core.coherence_u.numpy()
    cv_full = g_core.coherence_v.numpy()
    k_def = resolve_default_k(g_core, None)
    svd_full = compute_structural_svd_features(g_core, n_components=128, seed=42)

    runs = []
    for seed in SEEDS_IND:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n_u)
        n_test = int(round(0.15 * n_u))
        test_u = np.sort(perm[:n_test])
        train_u = np.sort(perm[n_test:])

        is_train = np.zeros(n_u, dtype=bool)
        is_train[train_u] = True

        train_map = np.full(n_u, -1, dtype=np.int64)
        train_map[train_u] = np.arange(len(train_u), dtype=np.int64)
        test_map = np.full(n_u, -1, dtype=np.int64)
        test_map[test_u] = np.arange(len(test_u), dtype=np.int64)

        tr_mask = is_train[edges_np[0]]
        te_mask = ~tr_mask
        tr_edges = np.vstack([train_map[edges_np[0, tr_mask]], edges_np[1, tr_mask]])
        te_edges_local = np.vstack([test_map[edges_np[0, te_mask]], edges_np[1, te_mask]])

        g_train = BipartiteGraphData(
            name="github_core_train85",
            edge_index_uv=torch.from_numpy(tr_edges.astype(np.int64)),
            num_u=len(train_u),
            num_v=n_v,
            x_u=g_core.x_u[train_u],
            x_v=g_core.x_v,
            metadata={"default_k": k_def},
        )

        svd_tr = compute_structural_svd_features(g_train, n_components=128, seed=42)
        res_tr, model, ctx = run_attr_bimodgnn_v2(
            g_train, k=k_def, seed=seed, device=dev, svd_cache=svd_tr, return_model=True
        )
        pred_v_tr = res_tr.pred_v

        res_full = run_attr_bimodgnn_v2(g_core, seed=seed, device=dev, svd_cache=svd_full)
        ref_test_u = res_full.pred_u[test_u]

        x_test_raw = g_core.x_u[test_u].to(device=dev, dtype=torch.float32)
        x_test_attr, _ = center_and_normalize_text_block(x_test_raw, text_dim=384, mean_vec=ctx["mu_u"])

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        c_u_cold = model.predict_cold_start_u(x_test_attr).cpu().numpy()
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        cold_ms = (time.perf_counter() - t0) * 1000.0
        pred_cold = np.argmax(c_u_cold, axis=1)

        cold_coh = float(compute_semantic_coherence(cu_full[test_u], cv_full, pred_cold, pred_v_tr)["semantic_coherence"])
        cold_lift = cold_coh - rand_coh
        cold_nmi_vs_full = float(normalized_mutual_info_score(ref_test_u, pred_cold))
        cold_qbip = float(compute_q_bip(te_edges_local, pred_cold, pred_v_tr, num_u=len(test_u), num_v=n_v))
        cold_intra = float(compute_intra_edge_ratio(te_edges_local, pred_cold, pred_v_tr, num_u=len(test_u), num_v=n_v))

        sp_te = build_bipartite_sparse_tensors(torch.from_numpy(te_edges_local), len(test_u), n_v, dev)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        model.eval()
        with torch.no_grad():
            c_u_ind, _, _ = model(
                x_test_attr,
                ctx["x_attr_v"],
                sp_te["a_sym"],
                sp_te["a_sym_t"],
                x_svd_u=None,
                x_svd_v=ctx["x_svd_v"],
            )
            pred_ind = torch.argmax(c_u_ind, dim=1).cpu().numpy()
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        ind_ms = (time.perf_counter() - t0) * 1000.0

        ind_coh = float(compute_semantic_coherence(cu_full[test_u], cv_full, pred_ind, pred_v_tr)["semantic_coherence"])
        ind_lift = ind_coh - rand_coh
        ind_nmi_vs_full = float(normalized_mutual_info_score(ref_test_u, pred_ind))
        ind_qbip = float(compute_q_bip(te_edges_local, pred_ind, pred_v_tr, num_u=len(test_u), num_v=n_v))
        ind_intra = float(compute_intra_edge_ratio(te_edges_local, pred_ind, pred_v_tr, num_u=len(test_u), num_v=n_v))

        v1_bm_file = V1_OUT_DIR / "classical" / "github_core" / f"bimod_seed{seed}.json"
        if v1_bm_file.exists():
            bimod_rerun_ms = float(json.loads(v1_bm_file.read_text(encoding="utf-8")).get("total_train_sec", 1.5)) * 1000.0
        else:
            t0 = time.perf_counter()
            _ = run_bimod(g_core, seed=seed)
            bimod_rerun_ms = (time.perf_counter() - t0) * 1000.0

        runs.append({
            "seed": seed,
            "n_test_repos": int(len(test_u)),
            "n_test_edges": int(te_edges_local.shape[1]),
            "cold_start": {
                "latency_ms": float(cold_ms),
                "q_bip": cold_qbip,
                "intra_edge_ratio": cold_intra,
                "semantic_coherence": cold_coh,
                "coherence_lift": float(cold_lift),
                "nmi_vs_full": cold_nmi_vs_full,
                "active_clusters": int(len(np.unique(pred_cold))),
            },
            "inductive_few_edge": {
                "latency_ms": float(ind_ms),
                "q_bip": ind_qbip,
                "intra_edge_ratio": ind_intra,
                "semantic_coherence": ind_coh,
                "coherence_lift": float(ind_lift),
                "nmi_vs_full": ind_nmi_vs_full,
                "active_clusters": int(len(np.unique(pred_ind))),
            },
            "bimod_full_rerun_ms": float(bimod_rerun_ms),
        })

    def agg(key: str, sub: str) -> dict[str, float]:
        vals = [r[key][sub] for r in runs]
        return {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1))}

    summary = {
        "n_seeds": len(SEEDS_IND),
        "holdout_ratio": 0.15,
        "cold_start_0_edge": {
            m: agg("cold_start", m)
            for m in ("latency_ms", "q_bip", "intra_edge_ratio", "semantic_coherence", "coherence_lift", "nmi_vs_full", "active_clusters")
        },
        "inductive_few_edge": {
            m: agg("inductive_few_edge", m)
            for m in ("latency_ms", "q_bip", "intra_edge_ratio", "semantic_coherence", "coherence_lift", "nmi_vs_full", "active_clusters")
        },
        "bimod_full_rerun_ms": {
            "mean": float(np.mean([r["bimod_full_rerun_ms"] for r in runs])),
            "std": float(np.std([r["bimod_full_rerun_ms"] for r in runs], ddof=1)),
        },
    }
    print(f"  Cold-Start (0-edge): Q_bip={summary['cold_start_0_edge']['q_bip']['mean']:.4f}, CohLift=+{summary['cold_start_0_edge']['coherence_lift']['mean']:.4f}, NMI_vs_Full={summary['cold_start_0_edge']['nmi_vs_full']['mean']:.4f}, Latency={summary['cold_start_0_edge']['latency_ms']['mean']:.2f} ms")
    print(f"  Inductive (edges):   Q_bip={summary['inductive_few_edge']['q_bip']['mean']:.4f}, CohLift=+{summary['inductive_few_edge']['coherence_lift']['mean']:.4f}, NMI_vs_Full={summary['inductive_few_edge']['nmi_vs_full']['mean']:.4f}, Latency={summary['inductive_few_edge']['latency_ms']['mean']:.2f} ms")
    print(f"  BiMod full re-run:   Latency={summary['bimod_full_rerun_ms']['mean']:.1f} ms (cannot do 0-edge cold-start)")
    return {"runs": runs, "summary": summary}


def plot_v2_figure(comp_summary: dict[str, Any], ind_summary: dict[str, Any], diag: dict[str, Any]) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=220)

    ax = axes[0]
    m_keys = ["attr_bimodgnn_v1", "shgp", "proj_leiden", "bimodgnn_wo_attr", "attr_bimodgnn_v2", "bimod"]
    m_lbls = ["V1 (Full)", "SHGP", "Proj-Leiden", "w/o Attr", "V2 (Gated)", "BiMod"]
    x = np.arange(len(m_keys))
    w = 0.36
    c_means = [comp_summary["github_core"][m]["q_bip"]["mean"] for m in m_keys]
    c_stds = [comp_summary["github_core"][m]["q_bip"]["std"] for m in m_keys]
    f_means = [comp_summary["github_full"][m]["q_bip"]["mean"] for m in m_keys]
    f_stds = [comp_summary["github_full"][m]["q_bip"]["std"] for m in m_keys]
    ax.bar(x - w / 2, c_means, w, yerr=c_stds, capsize=3, label="GitHub Core", color="#4C78A8")
    ax.bar(x + w / 2, f_means, w, yerr=f_stds, capsize=3, label="GitHub Full", color="#F58518")
    ax.set_xticks(x)
    ax.set_xticklabels(m_lbls, rotation=22, ha="right", fontsize=8.5)
    ax.set_ylabel("Bipartite Modularity ($Q_{bip}$)")
    ax.set_title("(a) 10-Seed $Q_{bip}$: V1 vs V2 (Gated)", fontsize=10, fontweight="bold")
    ax.set_ylim(0, 0.68)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8)

    ax = axes[1]
    ds_lbls = ["GitHub Core", "GitHub Full"]
    raw_c = [diag["github_core"]["raw_pairwise_cosine_mean"], diag["github_full"]["raw_pairwise_cosine_mean"]]
    cen_c = [diag["github_core"]["centered_pairwise_cosine_mean"], diag["github_full"]["centered_pairwise_cosine_mean"]]
    xb = np.arange(2)
    ax.bar(xb - 0.18, raw_c, 0.34, label="Raw MiniLM-L6-v2", color="#E45756")
    ax.bar(xb + 0.18, cen_c, 0.34, label="Centered + L2 Norm (V2)", color="#54A24B")
    for i, (rv, cv) in enumerate(zip(raw_c, cen_c)):
        ax.text(i - 0.18, rv + 0.012, f"{rv:.3f}", ha="center", fontsize=8.5, fontweight="bold")
        ax.text(i + 0.18, max(cv, 0) + 0.012, f"{cv:.4f}", ha="center", fontsize=8.5, fontweight="bold")
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xticks(xb)
    ax.set_xticklabels(ds_lbls, fontsize=9)
    ax.set_ylabel("Mean Random-Pair Cosine")
    ax.set_title("(b) Text Embedding Anisotropy Removal", fontsize=10, fontweight="bold")
    ax.set_ylim(-0.04, max(raw_c) + 0.09)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8)

    ax = axes[2]
    modes = ["Cold-Start\n(0 edges)", "Inductive\n(few edges)"]
    q_vals = [ind_summary["cold_start_0_edge"]["q_bip"]["mean"], ind_summary["inductive_few_edge"]["q_bip"]["mean"]]
    q_err = [ind_summary["cold_start_0_edge"]["q_bip"]["std"], ind_summary["inductive_few_edge"]["q_bip"]["std"]]
    nmi_vals = [ind_summary["cold_start_0_edge"]["nmi_vs_full"]["mean"], ind_summary["inductive_few_edge"]["nmi_vs_full"]["mean"]]
    nmi_err = [ind_summary["cold_start_0_edge"]["nmi_vs_full"]["std"], ind_summary["inductive_few_edge"]["nmi_vs_full"]["std"]]
    xc = np.arange(2)
    ax.bar(xc - 0.18, q_vals, 0.34, yerr=q_err, capsize=3, label="Held-out $Q_{bip}$", color="#72B7B2")
    ax.bar(xc + 0.18, nmi_vals, 0.34, yerr=nmi_err, capsize=3, label="NMI vs Full-Graph", color="#B279A2")
    ax.set_xticks(xc)
    ax.set_xticklabels(modes, fontsize=9)
    ax.set_ylabel("Score on 3,233 Unseen Repos")
    lat_c = ind_summary["cold_start_0_edge"]["latency_ms"]["mean"]
    lat_i = ind_summary["inductive_few_edge"]["latency_ms"]["mean"]
    lat_b = ind_summary["bimod_full_rerun_ms"]["mean"]
    ax.set_title(f"(c) Inductive Generalization\n({lat_c:.1f}ms / {lat_i:.1f}ms vs BiMod {lat_b:.0f}ms)", fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, 0.75)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8)

    plt.tight_layout()
    fig_path = OUT_DIR / "fig6_v2_breakthrough_and_inductive.png"
    fig.savefig(fig_path, dpi=220)
    plt.close(fig)
    paper_fig = ROOT / "paper" / "figures" / "fig6_v2_breakthrough_and_inductive.png"
    paper_fig.write_bytes(fig_path.read_bytes())
    return fig_path


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    benchmarks = load_all_benchmarks()
    graphs: dict[str, BipartiteGraphData] = {
        "webkb": benchmarks["webkb"],
        "wisconsin": benchmarks["wisconsin"],
        "imdb": benchmarks["imdb"],
        "github_core": load_github_graph("core"),
        "github_full": load_github_graph("full"),
    }

    diag = measure_anisotropy_and_random_coherence(graphs)
    print("=== [Anisotropy & Random Coherence Diagnostics] ===")
    print(json.dumps(diag, indent=2))

    comp = run_10seed_comparison(graphs, diag)
    ind = run_inductive_coldstart_benchmark(graphs["github_core"], diag["github_core"]["random_coherence_mean"])
    fig_path = plot_v2_figure(comp["summary"], ind["summary"], diag)

    payload = {
        "version": "v2.0",
        "seeds_10": SEEDS_10,
        "seeds_inductive": SEEDS_IND,
        "anisotropy_and_random_coherence": diag,
        "comparison_10seed_summary": comp["summary"],
        "statistical_tests_10seed": comp["stats"],
        "inductive_benchmark": ind["summary"],
        "elapsed_sec": float(time.perf_counter() - t_start),
    }
    summary_path = OUT_DIR / "v2_summary.json"
    summary_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    raw_path = OUT_DIR / "v2_raw_runs.json"
    raw_path.write_text(json.dumps({"comparison_raw": comp["raw"], "inductive_runs": ind["runs"]}, indent=2), encoding="utf-8")

    digests = {
        "v2_summary.json": sha256_file(summary_path),
        "v2_raw_runs.json": sha256_file(raw_path),
        "fig6_v2_breakthrough_and_inductive.png": sha256_file(fig_path),
    }
    (OUT_DIR / "v2_sha256.json").write_text(json.dumps(digests, indent=2), encoding="utf-8")
    print(f"\nDONE V2 in {payload['elapsed_sec']:.1f}s -> {summary_path}")
    print("SHA-256:", json.dumps(digests, indent=2))


if __name__ == "__main__":
    main()
