"""Run the 100K GitHub scale-up experiment suite (github_100k_core & github_100k_full):
- Quantifies one-mode projection clique explosion nnz(A @ A^T) on 100,024 repos.
- Measures 100K text embedding anisotropy & random BGE coherence baseline.
- Compares 6 scalable bipartite methods (Attr-BiModGNN-v2, Attr-BiModGNN-v1, BiModGNN w/o Attr,
  BiMod, Spectral-CoClus, SHGP) across 5 seeds (42..46) with per-seed checkpointing, including
  both unsupervised (Q_bip, Coherence Lift, Conductance) and external 16-seed-topic alignment (NMI, F1).
- Evaluates 15% held-out (~15,000 unseen repos) Inductive & Zero-Edge Cold-Start generalization.
- Exports fig7_github_100k_scalability.png and SHA-256 frozen summary.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import sparse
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
from src.data import BipartiteGraphData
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
from src.models.classical import run_bimod, run_spectral_coclus
from src.models.shgp import run_shgp
from src.utils.env import resolve_device

CACHE_DIR = ROOT / "data" / "cache"
OUT_DIR = ROOT / "experiments" / "outputs_100k"
SEED_CACHE = OUT_DIR / "seed_cache"
SEEDS_5 = [42, 43, 44, 45, 46]


def fast_evaluate_100k(
    graph: BipartiteGraphData,
    pred_u: np.ndarray,
    pred_v: np.ndarray,
    eval_cache: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Vectorized evaluation of structural, BGE semantic coherence, and external 16-seed-topic metrics."""
    edges = graph.edge_index_uv.detach().cpu().numpy()
    out = compute_structural_metrics(edges, pred_u, pred_v, num_u=int(graph.num_u), num_v=int(graph.num_v))
    if graph.coherence_u is not None and graph.coherence_v is not None:
        cu = graph.coherence_u.detach().cpu().numpy()
        cv = graph.coherence_v.detach().cpu().numpy()
        out.update(compute_semantic_coherence(cu, cv, pred_u, pred_v))
    seed_y = (graph.metadata or {}).get("seed_topic_y_u")
    if seed_y is not None:
        yu = seed_y.detach().cpu().numpy() if isinstance(seed_y, torch.Tensor) else np.asarray(seed_y)
        lbl_m = compute_labeled_metrics(yu, pred_u)
        out["seed_topic_nmi"] = float(lbl_m["nmi"])
        out["seed_topic_ari"] = float(lbl_m["ari"])
        out["seed_topic_f1"] = float(lbl_m["macro_f1"])
    return out


_tu.evaluate_graph_partition = fast_evaluate_100k
_m_v1.evaluate_graph_partition = fast_evaluate_100k
_m_v2.evaluate_graph_partition = fast_evaluate_100k
_m_cl._evaluate_classical_result = fast_evaluate_100k
_m_sh.evaluate_graph_partition = fast_evaluate_100k


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_100k_graph(name: str) -> BipartiteGraphData:
    pt_path = CACHE_DIR / f"{name}.pt"
    payload = torch.load(pt_path, map_location="cpu", weights_only=False)
    if isinstance(payload, BipartiteGraphData):
        return payload
    return BipartiteGraphData.from_dict(payload)


def measure_100k_diagnostics(graphs: dict[str, BipartiteGraphData]) -> dict[str, Any]:
    rng = np.random.default_rng(42)
    diag: dict[str, Any] = {}
    for name, g in graphs.items():
        txt = g.x_u[:, :384].numpy().astype(np.float32)
        n = txt.shape[0]
        i1 = rng.integers(0, n, size=10000)
        i2 = rng.integers(0, n, size=10000)
        m = i1 != i2
        i1, i2 = i1[m], i2[m]

        raw_n = txt / (np.linalg.norm(txt, axis=1, keepdims=True) + 1e-8)
        raw_cos = float(np.mean(np.sum(raw_n[i1] * raw_n[i2], axis=1)))
        cen = txt - txt.mean(axis=0, keepdims=True)
        cen_n = cen / (np.linalg.norm(cen, axis=1, keepdims=True) + 1e-8)
        cen_cos = float(np.mean(np.sum(cen_n[i1] * cen_n[i2], axis=1)))

        cu = g.coherence_u.numpy()
        cv = g.coherence_v.numpy()
        k_def = resolve_default_k(g, None)
        rand_cohs = []
        for s in SEEDS_5:
            r = np.random.default_rng(s)
            pu_r = r.integers(0, k_def, size=int(g.num_u))
            pv_r = r.integers(0, k_def, size=int(g.num_v))
            rand_cohs.append(float(compute_semantic_coherence(cu, cv, pu_r, pv_r)["semantic_coherence"]))

        meta = g.metadata or {}
        uu_edges = int(meta.get("projected_uu_undirected_edges", 0))
        bipartite_edges = int(g.edge_index_uv.shape[1])
        diag[name] = {
            "num_u": int(g.num_u),
            "num_v": int(g.num_v),
            "bipartite_edges": bipartite_edges,
            "projected_uu_undirected_edges": uu_edges,
            "projection_edge_blowup_factor": float(meta.get("projection_edge_blowup_factor", round(uu_edges / max(1, bipartite_edges), 2))),
            "raw_pairwise_cosine_mean": raw_cos,
            "centered_pairwise_cosine_mean": cen_cos,
            "random_coherence_mean": float(np.mean(rand_cohs)),
        }
    return diag


def safe_replace(src: Path, dst: Path) -> None:
    for attempt in range(10):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == 9:
                shutil.copy2(src, dst)
                src.unlink(missing_ok=True)
                return
            time.sleep(0.3 * (attempt + 1))


def get_cached_100k_svd(g: BipartiteGraphData) -> tuple[torch.Tensor, torch.Tensor]:
    svd_pt = CACHE_DIR / f"{g.name}_svd128.pt"
    if svd_pt.exists():
        return torch.load(svd_pt, map_location="cpu", weights_only=False)
    print(f"  Computing 1-time TruncatedSVD(128) for {g.name} ...")
    svd_pair = compute_structural_svd_features(g, n_components=128, seed=42)
    tmp = svd_pt.with_suffix(".pt.tmp")
    torch.save(svd_pair, tmp)
    safe_replace(tmp, svd_pt)
    return svd_pair


def run_or_load_100k_seed(
    ds_name: str,
    m_key: str,
    seed: int,
    g: BipartiteGraphData,
    dev: torch.device,
    svd_cache: tuple[torch.Tensor, torch.Tensor],
    rand_coh: float,
) -> dict[str, Any]:
    SEED_CACHE.mkdir(parents=True, exist_ok=True)
    c_file = SEED_CACHE / f"{ds_name}_{m_key}_seed{seed}.json"
    if c_file.exists():
        rec = json.loads(c_file.read_text(encoding="utf-8"))
        if "semantic_coherence" in rec and "coherence_lift" not in rec:
            rec["coherence_lift"] = float(rec["semantic_coherence"] - rand_coh)
        return rec

    if m_key == "attr_bimodgnn_v2":
        res = run_attr_bimodgnn_v2(g, seed=seed, device=dev, svd_cache=svd_cache)
    elif m_key == "attr_bimodgnn_v1":
        res = run_attr_bimodgnn(g, seed=seed, use_attr=True, device=dev, svd_cache=svd_cache)
    elif m_key == "bimodgnn_wo_attr":
        res = run_attr_bimodgnn(g, seed=seed, use_attr=False, method_name="bimodgnn_wo_attr", device=dev, svd_cache=svd_cache)
    elif m_key == "bimod":
        res = run_bimod(g, seed=seed)
    elif m_key == "spectral_coclus":
        res = run_spectral_coclus(g, seed=seed)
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
        "semantic_coherence": float(met["semantic_coherence"]),
        "coherence_lift": float(met["semantic_coherence"] - rand_coh),
        "seed_topic_nmi": float(met.get("seed_topic_nmi", 0.0)),
        "seed_topic_ari": float(met.get("seed_topic_ari", 0.0)),
        "seed_topic_f1": float(met.get("seed_topic_f1", 0.0)),
        "k_u": int(res.k_u),
        "peak_vram_mb": float(res.peak_vram_mb),
        "total_train_sec": float(res.total_train_sec),
    }
    if "mean_gate_u" in met:
        rec["mean_gate_u"] = float(met["mean_gate_u"])
        rec["mean_gate_v"] = float(met["mean_gate_v"])

    c_file.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return rec


def run_100k_comparison(graphs: dict[str, BipartiteGraphData], diag: dict[str, Any]) -> dict[str, Any]:
    dev = resolve_device("auto")
    methods = [
        "attr_bimodgnn_v2",
        "attr_bimodgnn_v1",
        "bimodgnn_wo_attr",
        "bimod",
        "spectral_coclus",
        "shgp",
    ]
    all_raw: dict[str, dict[str, list[dict[str, Any]]]] = {}
    summary: dict[str, Any] = {}
    stats_out: dict[str, Any] = {}

    for ds_name, g in graphs.items():
        t_ds = time.perf_counter()
        print(
            f"\n=== [100K Scale-Up] {ds_name} (U={g.num_u:,}, V={g.num_v:,}, E={g.edge_index_uv.shape[1]:,}, "
            f"Proj U-U Edges={diag[ds_name]['projected_uu_undirected_edges']:,}) ==="
        )
        svd_cache = get_cached_100k_svd(g)
        rand_coh = diag[ds_name]["random_coherence_mean"]
        all_raw[ds_name] = {m: [] for m in methods}

        for m_key in methods:
            for seed in SEEDS_5:
                rec = run_or_load_100k_seed(ds_name, m_key, seed, g, dev, svd_cache, rand_coh)
                all_raw[ds_name][m_key].append(rec)

        summary[ds_name] = {}
        for m in methods:
            rows = all_raw[ds_name][m]
            msum: dict[str, Any] = {}
            for km in ("q_bip", "intra_edge_ratio", "conductance", "semantic_coherence", "coherence_lift", "seed_topic_nmi", "seed_topic_f1", "peak_vram_mb", "total_train_sec", "mean_gate_u"):
                vals = [r[km] for r in rows if km in r]
                if vals:
                    msum[km] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1))}
            summary[ds_name][m] = msum
            print(
                f"  {m:18s} | Q_bip={msum['q_bip']['mean']:.4f} ± {msum['q_bip']['std']:.4f} | "
                f"Coh={msum['semantic_coherence']['mean']:.4f} (Lift=+{msum['coherence_lift']['mean']:.4f}) | "
                f"SeedNMI={msum['seed_topic_nmi']['mean']:.4f} | VRAM={msum['peak_vram_mb']['mean']:.1f}MB | "
                f"Time={msum['total_train_sec']['mean']:.1f}s"
            )
        print(f"  [Done {ds_name} in {time.perf_counter() - t_ds:.1f}s]")

        stats_out[ds_name] = {}
        baselines = [m for m in methods if m != "attr_bimodgnn_v2"]
        a_vals = np.array([r["q_bip"] for r in all_raw[ds_name]["attr_bimodgnn_v2"]], dtype=np.float64)
        for b in baselines:
            b_vals = np.array([r["q_bip"] for r in all_raw[ds_name][b]], dtype=np.float64)
            diff = a_vals - b_vals
            tr = ttest_rel(a_vals, b_vals)
            stats_out[ds_name][b] = {
                "mean_diff": float(np.mean(diff)),
                "t_stat": float(tr.statistic),
                "p_ttest": float(tr.pvalue),
            }

    return {"raw": all_raw, "summary": summary, "stats": stats_out}


def run_100k_inductive_benchmark(g_core: BipartiteGraphData, rand_coh: float) -> dict[str, Any]:
    print("\n=== [100K Inductive & Cold-Start Benchmark on github_100k_core (15% held-out = ~15,000 unseen repos, 5 seeds)] ===")
    dev = resolve_device("auto")
    n_u, n_v = int(g_core.num_u), int(g_core.num_v)
    edges_np = g_core.edge_index_uv.numpy()
    cu_full = g_core.coherence_u.numpy()
    cv_full = g_core.coherence_v.numpy()
    k_def = resolve_default_k(g_core, None)
    svd_full = get_cached_100k_svd(g_core)

    runs = []
    for seed in SEEDS_5:
        ind_cache_file = SEED_CACHE / f"inductive_100k_seed{seed}.json"
        if ind_cache_file.exists():
            runs.append(json.loads(ind_cache_file.read_text(encoding="utf-8")))
            continue

        rng = np.random.default_rng(seed)
        perm = rng.permutation(n_u)
        n_test = int(round(0.15 * n_u))
        test_u = np.sort(perm[:n_test])
        train_u = np.sort(perm[n_test:])

        is_train = np.zeros(n_u, dtype=bool)
        is_train[train_u] = True
        tr_map = np.full(n_u, -1, dtype=np.int64)
        tr_map[train_u] = np.arange(len(train_u), dtype=np.int64)
        te_map = np.full(n_u, -1, dtype=np.int64)
        te_map[test_u] = np.arange(len(test_u), dtype=np.int64)

        tr_mask = is_train[edges_np[0]]
        tr_edges = np.vstack([tr_map[edges_np[0, tr_mask]], edges_np[1, tr_mask]])
        te_edges_local = np.vstack([te_map[edges_np[0, ~tr_mask]], edges_np[1, ~tr_mask]])

        g_train = BipartiteGraphData(
            name="github_100k_core_train85",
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

        bm_cache = SEED_CACHE / f"github_100k_core_bimod_seed{seed}.json"
        bimod_ms = float(json.loads(bm_cache.read_text(encoding="utf-8"))["total_train_sec"]) * 1000.0 if bm_cache.exists() else 12000.0

        rec_run = {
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
            },
            "inductive_few_edge": {
                "latency_ms": float(ind_ms),
                "q_bip": ind_qbip,
                "intra_edge_ratio": ind_intra,
                "semantic_coherence": ind_coh,
                "coherence_lift": float(ind_lift),
                "nmi_vs_full": ind_nmi_vs_full,
            },
            "bimod_full_rerun_ms": float(bimod_ms),
        }
        ind_cache_file.write_text(json.dumps(rec_run, indent=2), encoding="utf-8")
        runs.append(rec_run)

    def agg(k1: str, k2: str) -> dict[str, float]:
        vals = [r[k1][k2] for r in runs]
        return {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1))}

    summary = {
        "n_test_repos": runs[0]["n_test_repos"],
        "cold_start_0_edge": {m: agg("cold_start", m) for m in ("latency_ms", "q_bip", "intra_edge_ratio", "coherence_lift", "nmi_vs_full")},
        "inductive_few_edge": {m: agg("inductive_few_edge", m) for m in ("latency_ms", "q_bip", "intra_edge_ratio", "coherence_lift", "nmi_vs_full")},
        "bimod_full_rerun_ms": {"mean": float(np.mean([r["bimod_full_rerun_ms"] for r in runs]))},
    }
    print(f"  100K Cold-Start (0-edge, {summary['n_test_repos']:,} repos): Q_bip={summary['cold_start_0_edge']['q_bip']['mean']:.4f}, NMI_vs_Full={summary['cold_start_0_edge']['nmi_vs_full']['mean']:.4f}, Latency={summary['cold_start_0_edge']['latency_ms']['mean']:.2f} ms")
    print(f"  100K Inductive (edges,   {summary['n_test_repos']:,} repos): Q_bip={summary['inductive_few_edge']['q_bip']['mean']:.4f}, NMI_vs_Full={summary['inductive_few_edge']['nmi_vs_full']['mean']:.4f}, Latency={summary['inductive_few_edge']['latency_ms']['mean']:.2f} ms")
    return {"runs": runs, "summary": summary}


def plot_100k_figure(comp_sum: dict[str, Any], ind_sum: dict[str, Any], diag: dict[str, Any]) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.7), dpi=220)

    # Panel A: 100K Q_bip comparison
    ax = axes[0]
    m_keys = ["attr_bimodgnn_v1", "shgp", "spectral_coclus", "bimodgnn_wo_attr", "attr_bimodgnn_v2", "bimod"]
    m_lbls = ["V1 (Full)", "SHGP", "Spectral", "w/o Attr", "V2 (Gated)", "BiMod"]
    x = np.arange(len(m_keys))
    w = 0.36
    c_m = [comp_sum["github_100k_core"][m]["q_bip"]["mean"] for m in m_keys]
    c_s = [comp_sum["github_100k_core"][m]["q_bip"]["std"] for m in m_keys]
    f_m = [comp_sum["github_100k_full"][m]["q_bip"]["mean"] for m in m_keys]
    f_s = [comp_sum["github_100k_full"][m]["q_bip"]["std"] for m in m_keys]
    ax.bar(x - w / 2, c_m, w, yerr=c_s, capsize=3, label="100K Core (679K edges)", color="#4C78A8")
    ax.bar(x + w / 2, f_m, w, yerr=f_s, capsize=3, label="100K Full (798K edges)", color="#F58518")
    ax.set_xticks(x)
    ax.set_xticklabels(m_lbls, rotation=20, ha="right", fontsize=8.5)
    ax.set_ylabel("Bipartite Modularity ($Q_{bip}$)")
    ax.set_title("(a) 100K GitHub $Q_{bip}$ (100,024 Repos)", fontsize=10, fontweight="bold")
    ax.set_ylim(0, 0.65)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8)

    # Panel B: Bipartite Edges vs Projected U-U Clique Explosion (Log Scale)
    ax = axes[1]
    ds_lbls = ["100K Core\n(14.4K topics)", "100K Full\n(97.9K topics)"]
    bip_e = [diag["github_100k_core"]["bipartite_edges"] / 1e6, diag["github_100k_full"]["bipartite_edges"] / 1e6]
    prj_e = [diag["github_100k_core"]["projected_uu_undirected_edges"] / 1e6, diag["github_100k_full"]["projected_uu_undirected_edges"] / 1e6]
    xb = np.arange(2)
    ax.bar(xb - 0.18, bip_e, 0.34, label="Bipartite Edges |E| (M)", color="#54A24B")
    ax.bar(xb + 0.18, prj_e, 0.34, label="1-Mode Projected U-U Edges (M)", color="#E45756")
    for i, (be, pe) in enumerate(zip(bip_e, prj_e)):
        ax.text(i - 0.18, be * 1.15, f"{be:.2f}M", ha="center", fontsize=8, fontweight="bold")
        ax.text(i + 0.18, pe * 1.12, f"{pe:.1f}M\n({pe/be:.0f}x)", ha="center", fontsize=8, fontweight="bold")
    ax.set_yscale("log")
    ax.set_xticks(xb)
    ax.set_xticklabels(ds_lbls, fontsize=9)
    ax.set_ylabel("Number of Edges (Millions, Log Scale)")
    ax.set_title("(b) 1-Mode Projection Clique Explosion", fontsize=10, fontweight="bold")
    ax.set_ylim(0.1, max(prj_e) * 4.0)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8)

    # Panel C: 15,000-Repo Inductive Generalization
    ax = axes[2]
    n_te = ind_sum["n_test_repos"]
    modes = [f"Cold-Start\n(0 edges, {n_te:,} repos)", f"Inductive\n(edges, {n_te:,} repos)"]
    qv = [ind_sum["cold_start_0_edge"]["q_bip"]["mean"], ind_sum["inductive_few_edge"]["q_bip"]["mean"]]
    qe = [ind_sum["cold_start_0_edge"]["q_bip"]["std"], ind_sum["inductive_few_edge"]["q_bip"]["std"]]
    nv = [ind_sum["cold_start_0_edge"]["nmi_vs_full"]["mean"], ind_sum["inductive_few_edge"]["nmi_vs_full"]["mean"]]
    ne = [ind_sum["cold_start_0_edge"]["nmi_vs_full"]["std"], ind_sum["inductive_few_edge"]["nmi_vs_full"]["std"]]
    xc = np.arange(2)
    ax.bar(xc - 0.18, qv, 0.34, yerr=qe, capsize=3, label="Held-out $Q_{bip}$", color="#72B7B2")
    ax.bar(xc + 0.18, nv, 0.34, yerr=ne, capsize=3, label="NMI vs Full-Graph", color="#B279A2")
    ax.set_xticks(xc)
    ax.set_xticklabels(modes, fontsize=8.5)
    ax.set_ylabel(f"Score on {n_te:,} Unseen Repos")
    lc = ind_sum["cold_start_0_edge"]["latency_ms"]["mean"]
    li = ind_sum["inductive_few_edge"]["latency_ms"]["mean"]
    lb = ind_sum["bimod_full_rerun_ms"]["mean"]
    ax.set_title(f"(c) 15K-Repo Inductive Inference\n({lc:.1f}ms / {li:.1f}ms vs BiMod {lb:.0f}ms)", fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, 0.72)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8)

    plt.tight_layout()
    fig_path = OUT_DIR / "fig7_github_100k_scalability.png"
    fig.savefig(fig_path, dpi=220)
    plt.close(fig)
    (ROOT / "paper" / "figures" / "fig7_github_100k_scalability.png").write_bytes(fig_path.read_bytes())
    return fig_path


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    graphs = {
        "github_100k_core": load_100k_graph("github_100k_core"),
        "github_100k_full": load_100k_graph("github_100k_full"),
    }
    diag = measure_100k_diagnostics(graphs)
    print("=== [100K Diagnostics & Clique Explosion] ===")
    print(json.dumps(diag, indent=2))

    comp = run_100k_comparison(graphs, diag)
    ind = run_100k_inductive_benchmark(graphs["github_100k_core"], diag["github_100k_core"]["random_coherence_mean"])
    fig_path = plot_100k_figure(comp["summary"], ind["summary"], diag)

    summary_path = OUT_DIR / "v2_100k_summary.json"
    payload = {
        "seeds": SEEDS_5,
        "diagnostics_100k": diag,
        "comparison_100k_summary": comp["summary"],
        "statistical_tests_100k": comp["stats"],
        "inductive_100k_benchmark": ind["summary"],
        "elapsed_sec": float(time.perf_counter() - t0),
    }
    summary_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    digests = {
        "v2_100k_summary.json": sha256_file(summary_path),
        "fig7_github_100k_scalability.png": sha256_file(fig_path),
        "github_100k_core.pt": sha256_file(CACHE_DIR / "github_100k_core.pt"),
        "github_100k_full.pt": sha256_file(CACHE_DIR / "github_100k_full.pt"),
    }
    (OUT_DIR / "v2_100k_sha256.json").write_text(json.dumps(digests, indent=2), encoding="utf-8")
    print(f"\nDONE 100K Suite in {payload['elapsed_sec']:.1f}s -> {summary_path}")
    print("SHA-256:", json.dumps(digests, indent=2))


if __name__ == "__main__":
    main()
