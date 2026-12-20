"""Run fast CPU-only missing classical baselines (10 seeds 42..51) to resolve Round 2 peer review:
1. Spectral-CoClus (10 seeds) on WebKB, Wisconsin, IMDB.
2. BiMod-Louvain (unrestricted K, 10 seeds) on WebKB, Wisconsin, IMDB, github_core, github_full, github_100k_core, github_100k_full.
3. BiMod-BRIM (fixed K=16, 10 seeds) on github_core, github_full, github_100k_core, github_100k_full.
All evaluated with ONE unified Coherence formula (size-weighted U+V with size-matched random baseline).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
from scipy import sparse
from sklearn.cluster import KMeans

ROOT = Path(r"d:\Long\SNA\bipartite_gnn_community_detection")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import BipartiteGraphData, load_benchmark, load_github_graph
from src.eval.metrics import compute_labeled_metrics, compute_q_bip
from src.models.classical import run_bimod, run_spectral_coclus

CACHE = ROOT / "data" / "cache"
OUT_PATH = ROOT / "experiments" / "outputs_v2" / "rebuttal" / "round2_classical_10seeds.json"
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
SEEDS = list(range(42, 52))


def coh_uv_unified(cu: np.ndarray, cv: np.ndarray, pu: np.ndarray, pv: np.ndarray) -> float:
    km = int(max(pu.max(), pv.max()) + 1)
    cun = cu / np.maximum(np.linalg.norm(cu, axis=1, keepdims=True), 1e-12)
    cvn = cv / np.maximum(np.linalg.norm(cv, axis=1, keepdims=True), 1e-12)
    tw, ts = 0.0, 0.0
    for c in range(km):
        mu_m, mv_m = (pu == c), (pv == c)
        nu_c, nv_c = int(mu_m.sum()), int(mv_m.sum())
        cnt = nu_c + nv_c
        if cnt < 2:
            continue
        parts = []
        for arr, ns in ((cun[mu_m], nu_c), (cvn[mv_m], nv_c)):
            if ns >= 2:
                sv_c = arr.sum(0)
                parts.append((ns, float((np.dot(sv_c, sv_c) - ns) / (ns * (ns - 1)))))
        if parts:
            wc = sum(w for w, _ in parts)
            vc = sum(w * v for w, v in parts) / wc
            ts += cnt * vc
            tw += cnt
    return float(ts / tw) if tw > 0 else 0.0


def run_bimod_brim_fixed_k(g: BipartiteGraphData, svd_u: np.ndarray, svd_v: np.ndarray, seed: int, k: int = 16):
    t0 = time.perf_counter()
    e = g.edge_index_uv.numpy()
    nu, nv = int(g.num_u), int(g.num_v)
    adj = sparse.csr_matrix((np.ones(e.shape[1], dtype=np.float64), (e[0], e[1])), shape=(nu, nv))
    adj.sum_duplicates()
    adj.data.fill(1.0)
    mf = float(adj.nnz)
    du = np.asarray(adj.sum(1)).ravel()
    dv = np.asarray(adj.sum(0)).ravel()
    pu = KMeans(k, n_init=5, random_state=seed).fit_predict(svd_u[:, :min(k, svd_u.shape[1])]).astype(np.int64)
    pv = KMeans(k, n_init=5, random_state=seed + 101).fit_predict(svd_v[:, :min(k, svd_v.shape[1])]).astype(np.int64)
    for _ in range(25):
        cv_oh = sparse.csr_matrix((np.ones(nv), (np.arange(nv), pv)), shape=(nv, k))
        pu_n = np.argmax((adj @ cv_oh).toarray() - np.outer(du, np.bincount(pv, weights=dv, minlength=k) / mf), axis=1).astype(np.int64)
        cu_oh = sparse.csr_matrix((np.ones(nu), (np.arange(nu), pu_n)), shape=(nu, k))
        pv_n = np.argmax((adj.T @ cu_oh).toarray() - np.outer(dv, np.bincount(pu_n, weights=du, minlength=k) / mf), axis=1).astype(np.int64)
        if np.array_equal(pu, pu_n) and np.array_equal(pv, pv_n):
            break
        pu, pv = pu_n, pv_n
    return pu, pv, time.perf_counter() - t0


def load_pt_graph(name: str) -> BipartiteGraphData:
    raw = torch.load(CACHE / f"{name}.pt", map_location="cpu", weights_only=False)
    return raw if isinstance(raw, BipartiteGraphData) else BipartiteGraphData.from_dict(raw)


def agg(rows: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    out = {}
    for k in rows[0]:
        vals = [r[k] for r in rows]
        out[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1))}
    return out


def main():
    results: dict[str, dict] = {}

    # 1. Benchmarks: Spectral-CoClus (10 seeds) + BiMod-Louvain (10 seeds)
    for bname in ("webkb", "wisconsin", "imdb"):
        g = load_benchmark(bname)
        yu = g.y_u.numpy()
        edges = g.edge_index_uv.numpy()
        sc_rows, bl_rows = [], []
        for s in SEEDS:
            r_sc = run_spectral_coclus(g, seed=s)
            m_sc = compute_labeled_metrics(yu, r_sc.pred_u)
            sc_rows.append(dict(nmi=m_sc["nmi"], ari=m_sc["ari"], macro_f1=m_sc["macro_f1"],
                                q_bip=compute_q_bip(edges, r_sc.pred_u, r_sc.pred_v, g.num_u, g.num_v),
                                k_u=float(len(np.unique(r_sc.pred_u)))))
            r_bl = run_bimod(g, seed=s)
            m_bl = compute_labeled_metrics(yu, r_bl.pred_u)
            bl_rows.append(dict(nmi=m_bl["nmi"], ari=m_bl["ari"], macro_f1=m_bl["macro_f1"],
                                q_bip=compute_q_bip(edges, r_bl.pred_u, r_bl.pred_v, g.num_u, g.num_v),
                                k_u=float(len(np.unique(r_bl.pred_u)))))
        results[bname] = {"spectral_coclus_10s": agg(sc_rows), "bimod_louvain_10s": agg(bl_rows)}
        print(f"[{bname}] Spectral-CoClus 10s NMI={results[bname]['spectral_coclus_10s']['nmi']['mean']:.4f} | "
              f"BiMod-Louvain 10s NMI={results[bname]['bimod_louvain_10s']['nmi']['mean']:.4f} (k_u={results[bname]['bimod_louvain_10s']['k_u']['mean']:.1f})")

    # 2. All 4 GitHub graphs: BOTH BiMod-BRIM (K=16) and BiMod-Louvain (unrestricted K) over 10 seeds!
    for gname in ("github_core", "github_full", "github_100k_core", "github_100k_full"):
        g = load_pt_graph(gname) if "100k" in gname else load_github_graph("core" if gname == "github_core" else "full")
        edges = g.edge_index_uv.numpy()
        cu, cv = g.coherence_u.numpy(), g.coherence_v.numpy()
        seed_y = (g.metadata or {}).get("seed_topic_y_u")
        sy_np = seed_y.numpy() if isinstance(seed_y, torch.Tensor) else (np.asarray(seed_y) if seed_y is not None else None)

        svd_pt = CACHE / f"{gname}_svd128.pt"
        if svd_pt.exists():
            su_t, sv_t = torch.load(svd_pt, map_location="cpu", weights_only=False)
        else:
            from src.models.attr_bimodgnn import compute_structural_svd_features
            su_t, sv_t = compute_structural_svd_features(g, n_components=128, seed=42)
        su_np, sv_np = su_t.numpy(), sv_t.numpy()

        brim_rows, louv_rows = [], []
        for s in SEEDS:
            pu_b, pv_b, tb = run_bimod_brim_fixed_k(g, su_np, sv_np, s, k=16)
            coh_b = coh_uv_unified(cu, cv, pu_b, pv_b)
            rng = np.random.default_rng(s)
            rcoh_b = coh_uv_unified(cu, cv, rng.permutation(pu_b), rng.permutation(pv_b))
            row_b = dict(q_bip=compute_q_bip(edges, pu_b, pv_b, g.num_u, g.num_v),
                         coh=coh_b, lift=coh_b - rcoh_b, k_u=float(len(np.unique(pu_b))), sec=tb)
            if sy_np is not None:
                row_b["seed_topic_nmi"] = float(compute_labeled_metrics(sy_np, pu_b)["nmi"])
            brim_rows.append(row_b)

            r_l = run_bimod(g, seed=s)
            coh_l = coh_uv_unified(cu, cv, r_l.pred_u, r_l.pred_v)
            rng2 = np.random.default_rng(s)
            rcoh_l = coh_uv_unified(cu, cv, rng2.permutation(r_l.pred_u), rng2.permutation(r_l.pred_v))
            row_l = dict(q_bip=compute_q_bip(edges, r_l.pred_u, r_l.pred_v, g.num_u, g.num_v),
                         coh=coh_l, lift=coh_l - rcoh_l, k_u=float(len(np.unique(r_l.pred_u))), sec=float(r_l.total_train_sec))
            if sy_np is not None:
                row_l["seed_topic_nmi"] = float(compute_labeled_metrics(sy_np, r_l.pred_u)["nmi"])
            louv_rows.append(row_l)

        results[gname] = {
            "bimod_brim_k16_10s": agg(brim_rows),
            "bimod_louvain_unrestricted_10s": agg(louv_rows),
            "bimod_brim_k16_q_list": [r["q_bip"] for r in brim_rows],
            "bimod_louvain_q_list": [r["q_bip"] for r in louv_rows],
        }
        b_s = results[gname]["bimod_brim_k16_10s"]
        l_s = results[gname]["bimod_louvain_unrestricted_10s"]
        print(f"[{gname}] BiMod-BRIM(K=16): Q={b_s['q_bip']['mean']:.4f}+/-{b_s['q_bip']['std']:.4f}, Lift=+{b_s['lift']['mean']:.4f}, k_u={b_s['k_u']['mean']:.1f} | "
              f"BiMod-Louvain: Q={l_s['q_bip']['mean']:.4f}+/-{l_s['q_bip']['std']:.4f}, Lift=+{l_s['lift']['mean']:.4f}, k_u={l_s['k_u']['mean']:.1f}")

    OUT_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("Saved:", OUT_PATH)


if __name__ == "__main__":
    main()
