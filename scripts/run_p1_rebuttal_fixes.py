"""P1 Rebuttal Verification Suite (all real measured results, saved to JSON):
1. Connected components (LCC) audit across all 9 graphs + Spectral-CoClus LCC vs Full test on Hugging Face.
2. Exact 10-seed Mann-Whitney U + Holm-Bonferroni (m=7) for ALL Table 2 baselines (incl. Spectral-CoClus & BiMod-Louvain).
3. Cold-Start (0-edge, 5 seeds 42..46 on github_core) for V1_fair + Centering (no SVD) and V2 w/o SVD vs V2 Full,
   under BOTH deg_u=0 masking and strict zero-metadata (stars=forks=deg_u=0) masking.
4. Unified size-matched Coherence (both U+V and U-only) + V2 w/o MiniLM (SVD-only, warmup=40) confounder check on github_core (5 seeds).
"""
from __future__ import annotations

import json
import math
import random
import re
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.stats import mannwhitneyu
from sklearn.cluster import SpectralCoclustering
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import normalized_mutual_info_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(r"d:\Long\SNA\bipartite_gnn_community_detection")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import load_benchmark
from src.eval.metrics import compute_labeled_metrics, compute_q_bip
from src.models.classical import run_bimod, run_spectral_coclus

CACHE = ROOT / "data" / "cache"
OUT_JSON = ROOT / "experiments" / "outputs_v2" / "rebuttal" / "p1_audit_results.json"
OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(s: int) -> None:
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=np.float64)
    rm = 0.0
    for r, idx in enumerate(order):
        rm = max(rm, min(1.0, pvals[idx] * (m - r)))
        adj[idx] = rm
    return [float(x) for x in adj]


def lcc_stats_from_edges(u_idx: np.ndarray, v_idx: np.ndarray, nu: int, nv: int) -> dict:
    n_tot = nu + nv
    u = u_idx.astype(np.int64)
    v = v_idx.astype(np.int64) + nu
    rows = np.concatenate([u, v])
    cols = np.concatenate([v, u])
    adj = sparse.csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n_tot, n_tot))
    n_cc, labels = connected_components(adj, directed=False)
    counts = np.bincount(labels)
    lcc_id = int(np.argmax(counts))
    lcc_u = int(np.sum(labels[:nu] == lcc_id))
    lcc_v = int(np.sum(labels[nu:] == lcc_id))
    lcc_e = int(np.sum((labels[u_idx] == lcc_id) & (labels[v_idx + nu] == lcc_id)))
    iso = int(np.sum(counts == 1))
    deg_v = np.bincount(v_idx, minlength=nv)
    return {
        "num_u": int(nu),
        "num_v": int(nv),
        "num_e": int(len(u_idx)),
        "num_cc": int(n_cc),
        "isolated_nodes": iso,
        "lcc_u": lcc_u,
        "lcc_v": lcc_v,
        "lcc_e": lcc_e,
        "lcc_u_pct": round(100.0 * lcc_u / nu, 2),
        "lcc_v_pct": round(100.0 * lcc_v / nv, 2),
        "lcc_e_pct": round(100.0 * lcc_e / len(u_idx), 2),
        "pendant_v_deg1_pct": round(100.0 * float(np.sum(deg_v == 1)) / nv, 2),
    }, labels, lcc_id


def coh_uv_and_u(cu: np.ndarray, cv: np.ndarray, pu: np.ndarray, pv: np.ndarray) -> tuple[float, float]:
    km = int(max(pu.max(), pv.max()) + 1)
    cun = cu / np.maximum(np.linalg.norm(cu, axis=1, keepdims=True), 1e-12)
    cvn = cv / np.maximum(np.linalg.norm(cv, axis=1, keepdims=True), 1e-12)
    tw_uv, ts_uv = 0.0, 0.0
    tw_u, ts_u = 0.0, 0.0
    for c in range(km):
        mu_m, mv_m = (pu == c), (pv == c)
        nu_c, nv_c = int(mu_m.sum()), int(mv_m.sum())
        if nu_c >= 2:
            su = cun[mu_m].sum(0)
            vu = float((np.dot(su, su) - nu_c) / (nu_c * (nu_c - 1)))
            ts_u += nu_c * vu
            tw_u += nu_c
        else:
            vu = None
        cnt = nu_c + nv_c
        if cnt < 2:
            continue
        parts = []
        if vu is not None:
            parts.append((nu_c, vu))
        if nv_c >= 2:
            sv = cvn[mv_m].sum(0)
            parts.append((nv_c, float((np.dot(sv, sv) - nv_c) / (nv_c * (nv_c - 1)))))
        if parts:
            wc = sum(w for w, _ in parts)
            vc = sum(w * v for w, v in parts) / wc
            ts_uv += cnt * vc
            tw_uv += cnt
    return (float(ts_uv / tw_uv) if tw_uv > 0 else 0.0), (float(ts_u / tw_u) if tw_u > 0 else 0.0)


def eval_partition_full(edges_np, nu, nv, pu, pv, cu, cv, seed_rand=42):
    qb = float(compute_q_bip(edges_np, pu, pv, nu, nv))
    intra = float(np.count_nonzero(pu[edges_np[0]] == pv[edges_np[1]])) / float(edges_np.shape[1])
    coh_uv, coh_u = coh_uv_and_u(cu, cv, pu, pv)
    rng = np.random.default_rng(seed_rand)
    r_uv, r_u = coh_uv_and_u(cu, cv, rng.permutation(pu), rng.permutation(pv))
    return {
        "q_bip": qb,
        "intra_edge_ratio": intra,
        "k_u": int(len(np.unique(pu))),
        "coh_uv": coh_uv,
        "lift_uv": coh_uv - r_uv,
        "coh_u": coh_u,
        "lift_u": coh_u - r_u,
    }


def save_progress(results: dict) -> None:
    OUT_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


# =============================================================================
# PART 1: LCC Stats across all 9 graphs + Spectral-CoClus LCC vs Full on HF
# =============================================================================
def run_part1_lcc(results: dict) -> None:
    print("\n=== PART 1: LCC Audit (9 datasets) + HF Spectral-CoClus LCC test ===")
    lcc_out = {}
    for name in ("webkb", "wisconsin", "imdb", "github_core", "github_full", "github_100k_core", "github_100k_full"):
        raw = torch.load(CACHE / f"{name}.pt", map_location="cpu", weights_only=False)
        e = raw["edge_index_uv"].numpy()
        st, _, _ = lcc_stats_from_edges(e[0], e[1], int(raw["num_u"]), int(raw["num_v"]))
        lcc_out[name] = st
        print(f"  {name:18s}: CCs={st['num_cc']:4d} | LCC_U={st['lcc_u_pct']:6.2f}% | deg1_V={st['pendant_v_deg1_pct']:5.2f}%")

    # GitHub 25K (exact Colab cleaning: stars>=50, forks>=10, non-empty topics, top 25,000 by stars)
    gh_csv = Path(r"d:\Long\SNA\GitHub_Repository_Topic_SNA_Project (1)\github_repo_topic_sna\data\exports\github\github_raw.csv")
    df_gh = pd.read_csv(gh_csv, low_memory=False)
    df_gh = df_gh.drop_duplicates("repo_id")
    df_gh["stars"] = pd.to_numeric(df_gh["stars"], errors="coerce").fillna(0).astype(int)
    df_gh["forks"] = pd.to_numeric(df_gh["forks"], errors="coerce").fillna(0).astype(int)
    topic_re = re.compile(r"^[a-z0-9][a-z0-9-]{0,49}$")

    def parse_gh_topics(val):
        if isinstance(val, str):
            try:
                val = json.loads(val)
            except Exception:
                return []
        if not isinstance(val, list):
            return []
        return sorted({t for x in val if isinstance(x, str) if (t := x.strip().lower()) and topic_re.fullmatch(t)})

    df_gh["topics_list"] = df_gh["topics_json"].map(parse_gh_topics)
    df_gh = df_gh[(df_gh["stars"] >= 50) & (df_gh["forks"] >= 10) & df_gh["topics_list"].map(bool)]
    df_gh = df_gh.sort_values(["stars", "repo_id"], ascending=[False, True]).head(25000).reset_index(drop=True)
    vmap = {}
    u_l, v_l = [], []
    for ui, ts in enumerate(df_gh["topics_list"]):
        for t in ts:
            vi = vmap.setdefault(t, len(vmap))
            u_l.append(ui)
            v_l.append(vi)
    st_gh25, _, _ = lcc_stats_from_edges(np.array(u_l), np.array(v_l), len(df_gh), len(vmap))
    lcc_out["github_25k"] = st_gh25
    print(f"  {'github_25k':18s}: CCs={st_gh25['num_cc']:4d} | LCC_U={st_gh25['lcc_u_pct']:6.2f}% | deg1_V={st_gh25['pendant_v_deg1_pct']:5.2f}%")

    # Hugging Face Hub (exact HF Colab cleaning)
    hf_csv = Path(r"d:\Long\SNA\GitHub_Repository_Topic_SNA_Project (1)\github_repo_topic_sna\data\exports\huggingface\huggingface_raw.csv")
    df_hf = pd.read_csv(hf_csv, low_memory=False).drop_duplicates("repo_id")
    excl = frozenset({
        "safetensors", "eval-results", "model-index", "custom-code",
        "text-generation-inference", "text-embeddings-inference",
        "has-space", "not-for-all-audiences",
    })
    tech2 = frozenset({"ai", "cv", "rl", "qa", "tf", "go", "js", "py", "ui", "ux", "vr"})

    def parse_hf_tags(val):
        if isinstance(val, str):
            try:
                val = json.loads(val)
            except Exception:
                return []
        if not isinstance(val, list):
            return []
        return sorted({
            t for x in val if isinstance(x, str)
            if (t := x.strip().lower())
            and topic_re.fullmatch(t)
            and t not in excl
            and not (len(t) == 2 and t.isalpha() and t not in tech2)
        })

    df_hf["tags_list"] = df_hf["topics_json"].map(parse_hf_tags)
    df_hf["likes"] = pd.to_numeric(df_hf["stars"], errors="coerce").fillna(0).clip(lower=0).astype(int)
    df_hf["downloads"] = pd.to_numeric(df_hf["forks"], errors="coerce").fillna(0).clip(lower=0).astype(int)
    df_hf = df_hf[(df_hf["likes"] >= 2) & (df_hf["downloads"] >= 1000) & df_hf["tags_list"].map(bool)].sort_values("repo_id").reset_index(drop=True)
    vmap_hf = {}
    u_hf, v_hf = [], []
    for ui, ts in enumerate(df_hf["tags_list"]):
        for t in ts:
            vi = vmap_hf.setdefault(t, len(vmap_hf))
            u_hf.append(ui)
            v_hf.append(vi)
    u_hf_np, v_hf_np = np.array(u_hf), np.array(v_hf)
    nu_hf, nv_hf = len(df_hf), len(vmap_hf)
    st_hf, labels_hf, lcc_id_hf = lcc_stats_from_edges(u_hf_np, v_hf_np, nu_hf, nv_hf)
    lcc_out["huggingface"] = st_hf
    print(f"  {'huggingface':18s}: CCs={st_hf['num_cc']:4d} | LCC_U={st_hf['lcc_u_pct']:6.2f}% | deg1_V={st_hf['pendant_v_deg1_pct']:5.2f}%")

    # Test Spectral-CoClus (5 seeds) on LCC-only Hugging Face vs Full Hugging Face
    lcc_u_mask = labels_hf[:nu_hf] == lcc_id_hf
    lcc_v_mask = labels_hf[nu_hf:] == lcc_id_hf
    u_remap = np.full(nu_hf, -1, dtype=np.int64)
    v_remap = np.full(nv_hf, -1, dtype=np.int64)
    u_remap[lcc_u_mask] = np.arange(int(lcc_u_mask.sum()))
    v_remap[lcc_v_mask] = np.arange(int(lcc_v_mask.sum()))
    e_keep = lcc_u_mask[u_hf_np] & lcc_v_mask[v_hf_np]
    u_lcc, v_lcc = u_remap[u_hf_np[e_keep]], v_remap[v_hf_np[e_keep]]
    nu_l, nv_l = int(lcc_u_mask.sum()), int(lcc_v_mask.sum())
    adj_lcc = sparse.csr_matrix((np.ones(len(u_lcc), dtype=np.float64), (u_lcc, v_lcc)), shape=(nu_l, nv_l))
    edges_lcc = np.vstack([u_lcc, v_lcc])

    sc_lcc_qs = []
    for s in range(42, 47):
        sc = SpectralCoclustering(n_clusters=16, random_state=s)
        sc.fit(adj_lcc)
        q = float(compute_q_bip(edges_lcc, sc.row_labels_.astype(np.int64), sc.column_labels_.astype(np.int64), nu_l, nv_l))
        sc_lcc_qs.append(q)
    results["lcc_audit"] = lcc_out
    results["hf_spectral_lcc_5seeds"] = {
        "q_list": sc_lcc_qs,
        "mean": float(np.mean(sc_lcc_qs)),
        "std": float(np.std(sc_lcc_qs, ddof=1)),
        "lcc_u": nu_l,
        "lcc_v": nv_l,
        "lcc_e": int(len(u_lcc)),
    }
    print(f"  HF Spectral-CoClus on LCC-only (5 seeds): Q_bip = {np.mean(sc_lcc_qs):.4f} +/- {np.std(sc_lcc_qs, ddof=1):.4f}")
    save_progress(results)


# =============================================================================
# PART 2: Table 2 exact 10-seed Mann-Whitney U + Holm-Bonferroni (m=7)
# =============================================================================
def run_part2_table2_stats(results: dict) -> None:
    print("\n=== PART 2: Table 2 exact 10-seed Mann-Whitney U + Holm (m=8) ===")
    zip_path = ROOT / "experiments" / "outputs_v2" / "kaggle_t4_full_350seeds_backup.zip"
    seeds = list(range(42, 52))
    out = {}
    with zipfile.ZipFile(zip_path) as zf:
        def load_10(ds: str, mkey: str, metric: str = "nmi") -> list[float]:
            return [float(json.loads(zf.read(f"checkpoints/seed_cache/{ds}_{mkey}_seed{s}.json"))[metric]) for s in seeds]

        for bname in ("webkb", "wisconsin", "imdb"):
            g = load_benchmark(bname)
            yu = g.y_u.numpy()
            edges = g.edge_index_uv.numpy()
            sc_nmi, sc_qb, bl_nmi, bl_qb = [], [], [], []
            for s in seeds:
                r_sc = run_spectral_coclus(g, seed=s)
                sc_nmi.append(float(compute_labeled_metrics(yu, r_sc.pred_u)["nmi"]))
                sc_qb.append(float(compute_q_bip(edges, r_sc.pred_u, r_sc.pred_v, g.num_u, g.num_v)))
                r_bl = run_bimod(g, seed=s)
                bl_nmi.append(float(compute_labeled_metrics(yu, r_bl.pred_u)["nmi"]))
                bl_qb.append(float(compute_q_bip(edges, r_bl.pred_u, r_bl.pred_v, g.num_u, g.num_v)))

            v2_nmi = load_10(bname, "attr_bimodgnn_v2")
            baselines_nmi = {
                "attr_bimodgnn_v1": load_10(bname, "attr_bimodgnn_v1"),
                "bimodgnn_wo_attr": load_10(bname, "bimodgnn_wo_attr"),
                "bimod_brim": load_10(bname, "bimod"),
                "bimod_louvain": bl_nmi,
                "spectral_coclus": sc_nmi,
                "proj_louvain": load_10(bname, "proj_louvain"),
                "proj_leiden": load_10(bname, "proj_leiden"),
                "shgp": load_10(bname, "shgp"),
            }
            names = list(baselines_nmi.keys())
            raw_p = [float(mannwhitneyu(v2_nmi, baselines_nmi[m], alternative="two-sided", method="exact").pvalue) for m in names]
            adj_p = holm(raw_p)
            out[bname] = {
                "m_comparisons": len(names),
                "v2_nmi_mean": float(np.mean(v2_nmi)),
                "v2_nmi_std": float(np.std(v2_nmi, ddof=1)),
                "spectral_coclus_nmi_list": sc_nmi,
                "spectral_coclus_q_list": sc_qb,
                "bimod_louvain_nmi_list": bl_nmi,
                "bimod_louvain_q_list": bl_qb,
                "nmi_vs_v2": {
                    m: {
                        "v2_mean": float(np.mean(v2_nmi)),
                        "base_mean": float(np.mean(baselines_nmi[m])),
                        "base_std": float(np.std(baselines_nmi[m], ddof=1)),
                        "p_mw_raw": raw_p[i],
                        "p_mw_holm": adj_p[i],
                        "direction": "v2_better" if np.mean(v2_nmi) > np.mean(baselines_nmi[m]) else "base_better",
                    }
                    for i, m in enumerate(names)
                },
            }
            print(f"  [{bname}] m={len(names)} (V2 NMI={np.mean(v2_nmi):.4f} +/- {np.std(v2_nmi, ddof=1):.4f}):")
            for m in names:
                d = out[bname]["nmi_vs_v2"][m]
                print(f"    {m:18s}: NMI={d['base_mean']:.4f} +/- {d['base_std']:.4f} | p_raw={d['p_mw_raw']:.4g} | p_holm={d['p_mw_holm']:.4g} ({d['direction']})")
    results["table2_exact_m8"] = out
    save_progress(results)


# =============================================================================
# GNN Architecture (exact match to build_round2_kaggle_notebook.py)
# =============================================================================
def build_sp(edge_uv: torch.Tensor, nu: int, nv: int):
    e = edge_uv.to(DEVICE, dtype=torch.long)
    ones = torch.ones(e.shape[1], dtype=torch.float32, device=DEVICE)
    a_raw = torch.sparse_coo_tensor(e, ones, (nu, nv), device=DEVICE).coalesce()
    u_c, v_c = a_raw.indices()[0], a_raw.indices()[1]
    wb = torch.ones_like(a_raw.values())
    a_bin = torch.sparse_coo_tensor(a_raw.indices(), wb, (nu, nv), device=DEVICE).coalesce()
    du = torch.zeros(nu, device=DEVICE).scatter_add_(0, u_c, wb)
    dv = torch.zeros(nv, device=DEVICE).scatter_add_(0, v_c, wb)
    sv = du.clamp_min(1.0)[u_c].pow(-0.5) * dv.clamp_min(1.0)[v_c].pow(-0.5)
    a_sym = torch.sparse_coo_tensor(a_raw.indices(), sv, (nu, nv), device=DEVICE).coalesce()
    a_sym_t = torch.sparse_coo_tensor(torch.stack([v_c, u_c], 0), sv, (nv, nu), device=DEVICE).coalesce()
    return dict(a_bin=a_bin, a_sym=a_sym, a_sym_t=a_sym_t, d_u=du, d_v=dv, m=float(a_bin._nnz()))


def center_text(x: torch.Tensor, text_dim: int = 384, mu=None):
    out = x.clone()
    txt = out[:, :text_dim]
    m_v = txt.mean(0, keepdim=True) if mu is None else mu.to(x.device, x.dtype)
    out[:, :text_dim] = F.normalize(txt - m_v, p=2, dim=-1, eps=1e-8)
    return out, m_v.detach()


def compute_svd(edge_uv: torch.Tensor, nu: int, nv: int, n_comp: int = 128, seed: int = 42):
    e = edge_uv.numpy()
    adj = sparse.csr_matrix((np.ones(e.shape[1], dtype=np.float64), (e[0], e[1])), shape=(nu, nv))
    adj.sum_duplicates()
    adj.data.fill(1.0)
    mc = max(1, min(n_comp, min(adj.shape) - 1))
    su_raw = TruncatedSVD(mc, random_state=seed).fit_transform(adj)
    sv_raw = TruncatedSVD(mc, random_state=seed).fit_transform(adj.T.tocsr())
    su = StandardScaler().fit_transform(su_raw).astype(np.float32)
    sv = StandardScaler().fit_transform(sv_raw).astype(np.float32)
    return torch.from_numpy(su), torch.from_numpy(sv)


class BipartiteResLayer(nn.Module):
    def __init__(self, d=128, drop=0.3):
        super().__init__()
        self.lu, self.lv = nn.Linear(2 * d, d), nn.Linear(2 * d, d)
        self.nu, self.nv = nn.LayerNorm(d), nn.LayerNorm(d)
        self.drop = drop

    def forward(self, hu, hv, a, at):
        mu, mv = torch.sparse.mm(a, hv), torch.sparse.mm(at, hu)
        uu = F.dropout(F.relu(self.lu(torch.cat([hu, mu], -1))), p=self.drop, training=self.training)
        uv = F.dropout(F.relu(self.lv(torch.cat([hv, mv], -1))), p=self.drop, training=self.training)
        return self.nu(hu + uu), self.nv(hv + uv)


class FusionInput(nn.Module):
    def __init__(self, svd_d, attr_d, d=128, mode="gated", svd_drop=0.2):
        super().__init__()
        self.mode, self.svd_drop = mode, svd_drop
        if mode != "svd_only":
            self.pa, self.la = nn.Linear(attr_d, d), nn.LayerNorm(d)
        if mode in ("gated", "svd_only"):
            self.ps, self.ls = nn.Linear(svd_d, d), nn.LayerNorm(d)
        if mode == "gated":
            self.out_ln = nn.LayerNorm(d)
            self.gate = nn.Linear(2 * d, d)

    def forward(self, xs, xa):
        if self.mode == "svd_only":
            return self.ls(F.relu(self.ps(xs)))
        ha = self.la(F.relu(self.pa(xa)))
        if self.mode == "none" or xs is None:
            return self.out_ln(ha) if hasattr(self, "out_ln") else ha
        hs = self.ls(F.relu(self.ps(xs)))
        if self.training and self.svd_drop > 0:
            hs = hs * (torch.rand((hs.shape[0], 1), device=hs.device) >= self.svd_drop).to(hs.dtype)
        g = torch.sigmoid(self.gate(torch.cat([hs, ha], -1)))
        return self.out_ln(g * hs + (1.0 - g) * ha)


class FlexBiModGNN(nn.Module):
    def __init__(self, svd_u, svd_v, attr_u, attr_v, k=16, mode="gated", svd_drop=0.2, d=128):
        super().__init__()
        self.in_u = FusionInput(svd_u, attr_u, d, mode, svd_drop)
        self.in_v = FusionInput(svd_v, attr_v, d, mode, svd_drop)
        self.layers = nn.ModuleList([BipartiteResLayer(d, 0.3), BipartiteResLayer(d, 0.3)])
        self.hu = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Dropout(0.3), nn.Linear(d, k))
        self.hv = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Dropout(0.3), nn.Linear(d, k))

    def forward(self, xa_u, xa_v, a, at, xs_u=None, xs_v=None):
        hu, hv = self.in_u(xs_u, xa_u), self.in_v(xs_v, xa_v)
        for l in self.layers:
            hu, hv = l(hu, hv, a, at)
        return F.softmax(self.hu(hu), -1), F.softmax(self.hv(hv), -1)

    @torch.no_grad()
    def predict_cold_u(self, xa_u):
        self.eval()
        hu = self.in_u(None, xa_u)
        z = torch.zeros_like(hu)
        for l in self.layers:
            hu = l.nu(hu + F.relu(l.lu(torch.cat([hu, z], -1))))
        return F.softmax(self.hu(hu), -1)


def train_model(edges, nu, nv, xu_raw, xv_raw, svd_u, svd_v, seed, mode="gated", svd_drop=0.2, warmup=40, use_cent=True, k=16):
    set_seed(seed)
    sp = build_sp(edges, nu, nv)
    if use_cent:
        xau, mu_u = center_text(xu_raw.to(DEVICE), 384)
        xav, _ = center_text(xv_raw.to(DEVICE), 384)
    else:
        xau, xav, mu_u = xu_raw.to(DEVICE), xv_raw.to(DEVICE), None
    xsu = svd_u.to(DEVICE) if mode in ("gated", "svd_only") else None
    xsv = svd_v.to(DEVICE) if mode in ("gated", "svd_only") else None
    model = FlexBiModGNN(svd_u.shape[1], svd_v.shape[1], xau.shape[1], xav.shape[1], k, mode, svd_drop).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)
    sk = math.sqrt(float(k))
    den = sk - 1.0
    model.train()
    for ep in range(200):
        opt.zero_grad(set_to_none=True)
        cu, cv = model(xau, xav, sp["a_sym"], sp["a_sym_t"], xsu, xsv)
        acv = torch.sparse.mm(sp["a_bin"], cv)
        qb = (torch.sum(cu * acv) / sp["m"]) - torch.dot((cu.T @ sp["d_u"]) / sp["m"], (cv.T @ sp["d_v"]) / sp["m"])
        lcol = 0.5 * ((((sk / nu) * torch.norm(cu.sum(0), 2) - 1.0) / den) + (((sk / nv) * torch.norm(cv.sum(0), 2) - 1.0) / den))
        if ep >= warmup:
            pkl = ((cu.T @ acv) / sp["m"]).clamp_min(0.0) + 1e-12
            lmi = -torch.sum(pkl * torch.log(pkl / (pkl.sum(1, keepdim=True) * pkl.sum(0, keepdim=True)).clamp_min(1e-12)))
        else:
            lmi = 0.0
        (-qb + 1.0 * lcol + 0.1 * lmi).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    model.eval()
    with torch.no_grad():
        cu, cv = model(xau, xav, sp["a_sym"], sp["a_sym_t"], xsu, xsv)
    return model, dict(pu=cu.argmax(1).cpu().numpy(), pv=cv.argmax(1).cpu().numpy(), mu_u=mu_u)


def agg_rows(rows: list[dict]) -> dict:
    keys = [k for k in rows[0] if isinstance(rows[0][k], (int, float))]
    return {
        k: {
            "mean": float(np.mean([r[k] for r in rows])),
            "std": float(np.std([r[k] for r in rows], ddof=1)),
            "values": [float(r[k]) for r in rows],
        }
        for k in keys
    }


# =============================================================================
# PART 3 & 4: Cold-Start V1_fair+Centering vs V2_wo_SVD vs V2 Full + Static Confounder
# =============================================================================
def run_part3_and_4(results: dict) -> None:
    print("\n=== PART 3: Cold-Start Audit on github_core (5 seeds 42..46) ===")
    raw = torch.load(CACHE / "github_core.pt", map_location="cpu", weights_only=False)
    nu, nv = int(raw["num_u"]), int(raw["num_v"])
    edges = raw["edge_index_uv"].long()
    edges_np = edges.numpy()
    xu_raw = raw["x_u"].float()
    xv_raw = raw["x_v"].float()
    coh_u = raw["coherence_u"].float().numpy()
    coh_v = raw["coherence_v"].float().numpy()

    svd_u_full, svd_v_full = compute_svd(edges, nu, nv, 128, seed=42)

    cold_variants = {
        "v1_fair_cent_deg0": [],
        "v1_fair_cent_nometa": [],
        "v2_wo_svd_deg0": [],
        "v2_wo_svd_nometa": [],
        "v2_full_deg0": [],
        "v2_full_nometa": [],
    }
    static_variants = {
        "v2_full_static": [],
        "v2_svd_only_static": [],
        "v1_fair_cent_static": [],
    }

    for seed in range(42, 47):
        t0 = time.perf_counter()
        # Static runs (independent seed reset inside train_model!)
        _, ctx_s_v2 = train_model(edges, nu, nv, xu_raw, xv_raw, svd_u_full, svd_v_full, seed, mode="gated", svd_drop=0.2, warmup=40)
        static_variants["v2_full_static"].append(eval_partition_full(edges_np, nu, nv, ctx_s_v2["pu"], ctx_s_v2["pv"], coh_u, coh_v, seed))

        _, ctx_s_svd = train_model(edges, nu, nv, xu_raw, xv_raw, svd_u_full, svd_v_full, seed, mode="svd_only", svd_drop=0.0, warmup=40)
        static_variants["v2_svd_only_static"].append(eval_partition_full(edges_np, nu, nv, ctx_s_svd["pu"], ctx_s_svd["pv"], coh_u, coh_v, seed))

        _, ctx_s_v1f = train_model(edges, nu, nv, xu_raw, xv_raw, svd_u_full, svd_v_full, seed, mode="none", svd_drop=0.0, warmup=0)
        static_variants["v1_fair_cent_static"].append(eval_partition_full(edges_np, nu, nv, ctx_s_v1f["pu"], ctx_s_v1f["pv"], coh_u, coh_v, seed))

        # Cold-start split (exact same RNG & split as build_round2_kaggle_notebook.py!)
        rng = np.random.default_rng(seed)
        perm = rng.permutation(nu)
        n_te = int(round(0.15 * nu))
        te_u, tr_u = np.sort(perm[:n_te]), np.sort(perm[n_te:])
        is_tr = np.zeros(nu, dtype=bool)
        is_tr[tr_u] = True
        tr_map = np.full(nu, -1, np.int64)
        tr_map[tr_u] = np.arange(len(tr_u))
        te_map = np.full(nu, -1, np.int64)
        te_map[te_u] = np.arange(len(te_u))
        tr_m = is_tr[edges_np[0]]
        tr_e = np.vstack([tr_map[edges_np[0, tr_m]], edges_np[1, tr_m]])
        te_e = np.vstack([te_map[edges_np[0, ~tr_m]], edges_np[1, ~tr_m]])

        deg_v_tr = np.bincount(tr_e[1], minlength=nv).astype(np.float32)
        xv_tr = xv_raw.clone()
        xv_tr[:, 384:385] = torch.from_numpy(StandardScaler().fit_transform(np.log1p(deg_v_tr).reshape(-1, 1)).astype(np.float32))
        svd_u_tr, svd_v_tr = compute_svd(torch.from_numpy(tr_e), len(tr_u), nv, 128, seed=42)

        # Train 3 cold-start models on 85% train graph
        m_v1f, ctx_v1f = train_model(torch.from_numpy(tr_e), len(tr_u), nv, xu_raw[tr_u], xv_tr, svd_u_tr, svd_v_tr, seed, mode="none", svd_drop=0.0, warmup=0)
        m_wosvd, ctx_wosvd = train_model(torch.from_numpy(tr_e), len(tr_u), nv, xu_raw[tr_u], xv_tr, svd_u_tr, svd_v_tr, seed, mode="none", svd_drop=0.0, warmup=40)
        m_v2, ctx_v2 = train_model(torch.from_numpy(tr_e), len(tr_u), nv, xu_raw[tr_u], xv_tr, svd_u_tr, svd_v_tr, seed, mode="gated", svd_drop=0.2, warmup=40)

        ref_v2 = ctx_s_v2["pu"][te_u]
        ref_v1f = ctx_s_v1f["pu"][te_u]

        # Prepare deg0 and nometa (stars=forks=deg_u=0.0) test features
        x_deg0 = xu_raw[te_u].clone()
        x_deg0[:, 408] = 0.0
        x_nometa = xu_raw[te_u].clone()
        x_nometa[:, 406:409] = 0.0

        for tag, model, ctx, ref in [
            ("v1_fair_cent", m_v1f, ctx_v1f, ref_v1f),
            ("v2_wo_svd", m_wosvd, ctx_wosvd, ref_v2),
            ("v2_full", m_v2, ctx_v2, ref_v2),
        ]:
            xa_deg0, _ = center_text(x_deg0.to(DEVICE), 384, mu=ctx["mu_u"])
            p_deg0 = model.predict_cold_u(xa_deg0).argmax(1).cpu().numpy()
            r_deg0 = eval_partition_full(te_e, len(te_u), nv, p_deg0, ctx["pv"], coh_u[te_u], coh_v, seed)
            r_deg0["nmi_vs_full"] = float(normalized_mutual_info_score(ref, p_deg0))
            cold_variants[f"{tag}_deg0"].append(r_deg0)

            xa_nm, _ = center_text(x_nometa.to(DEVICE), 384, mu=ctx["mu_u"])
            p_nm = model.predict_cold_u(xa_nm).argmax(1).cpu().numpy()
            r_nm = eval_partition_full(te_e, len(te_u), nv, p_nm, ctx["pv"], coh_u[te_u], coh_v, seed)
            r_nm["nmi_vs_full"] = float(normalized_mutual_info_score(ref, p_nm))
            cold_variants[f"{tag}_nometa"].append(r_nm)

        print(
            f"  Seed {seed} done in {time.perf_counter()-t0:.1f}s | "
            f"Cold Q_bip(deg0): V1f={cold_variants['v1_fair_cent_deg0'][-1]['q_bip']:.4f}, "
            f"V2_noSVD={cold_variants['v2_wo_svd_deg0'][-1]['q_bip']:.4f}, "
            f"V2_full={cold_variants['v2_full_deg0'][-1]['q_bip']:.4f}"
        )

    cold_sum = {k: agg_rows(v) for k, v in cold_variants.items()}
    static_sum = {k: agg_rows(v) for k, v in static_variants.items()}

    # Exact Mann-Whitney U comparisons
    p_v1f_vs_v2_deg0 = float(mannwhitneyu(
        cold_sum["v1_fair_cent_deg0"]["q_bip"]["values"],
        cold_sum["v2_full_deg0"]["q_bip"]["values"],
        alternative="two-sided", method="exact",
    ).pvalue)
    p_wosvd_vs_v2_deg0 = float(mannwhitneyu(
        cold_sum["v2_wo_svd_deg0"]["q_bip"]["values"],
        cold_sum["v2_full_deg0"]["q_bip"]["values"],
        alternative="two-sided", method="exact",
    ).pvalue)
    p_v2_deg0_vs_nometa = float(mannwhitneyu(
        cold_sum["v2_full_deg0"]["q_bip"]["values"],
        cold_sum["v2_full_nometa"]["q_bip"]["values"],
        alternative="two-sided", method="exact",
    ).pvalue)
    p_static_v2_vs_svd = float(mannwhitneyu(
        static_sum["v2_full_static"]["q_bip"]["values"],
        static_sum["v2_svd_only_static"]["q_bip"]["values"],
        alternative="two-sided", method="exact",
    ).pvalue)

    results["cold_start_p1_5seeds"] = cold_sum
    results["cold_start_p1_stats"] = {
        "p_mw_v1fair_vs_v2_deg0": p_v1f_vs_v2_deg0,
        "p_mw_v2wosvd_vs_v2_deg0": p_wosvd_vs_v2_deg0,
        "p_mw_v2_deg0_vs_nometa": p_v2_deg0_vs_nometa,
    }
    results["static_confounder_p1_5seeds"] = static_sum
    results["static_confounder_p1_stats"] = {
        "p_mw_v2full_vs_v2svdonly": p_static_v2_vs_svd,
    }
    save_progress(results)

    print("\n=== SUMMARY PART 3 (Cold-Start 5 seeds) ===")
    for k, d in cold_sum.items():
        print(f"  {k:22s} | Q_bip={d['q_bip']['mean']:.4f} +/- {d['q_bip']['std']:.4f} | Lift_UV={d['lift_uv']['mean']:+.4f} | Lift_U={d['lift_u']['mean']:+.4f} | NMI={d['nmi_vs_full']['mean']:.4f}")
    print(f"  p_MW(V1_fair vs V2_full, deg0) = {p_v1f_vs_v2_deg0:.4f}")
    print(f"  p_MW(V2_woSVD vs V2_full, deg0) = {p_wosvd_vs_v2_deg0:.4f}")
    print(f"  p_MW(V2 deg0 vs nometa) = {p_v2_deg0_vs_nometa:.4f}")

    print("\n=== SUMMARY PART 4 (Static Confounder & U-only Coherence, 5 seeds on github_core) ===")
    for k, d in static_sum.items():
        print(f"  {k:22s} | Q_bip={d['q_bip']['mean']:.4f} +/- {d['q_bip']['std']:.4f} | Lift_UV={d['lift_uv']['mean']:+.4f} | Lift_U={d['lift_u']['mean']:+.4f}")
    print(f"  p_MW(V2_full vs V2_SVD_only) = {p_static_v2_vs_svd:.4f}")

    # PART 5: Same static confounder + U-only coherence check on github_full (5 seeds)
    print("\n=== PART 5: Static Confounder & U-only Coherence on github_full (5 seeds) ===")
    raw_f = torch.load(CACHE / "github_full.pt", map_location="cpu", weights_only=False)
    nuf, nvf = int(raw_f["num_u"]), int(raw_f["num_v"])
    ef = raw_f["edge_index_uv"].long()
    ef_np = ef.numpy()
    xuf, xvf = raw_f["x_u"].float(), raw_f["x_v"].float()
    cuf, cvf = raw_f["coherence_u"].float().numpy(), raw_f["coherence_v"].float().numpy()
    suf, svf = compute_svd(ef, nuf, nvf, 128, seed=42)
    full_vars = {"v2_full_static": [], "v2_svd_only_static": [], "v1_fair_cent_static": []}
    for seed in range(42, 47):
        _, c1 = train_model(ef, nuf, nvf, xuf, xvf, suf, svf, seed, mode="gated", svd_drop=0.2, warmup=40)
        full_vars["v2_full_static"].append(eval_partition_full(ef_np, nuf, nvf, c1["pu"], c1["pv"], cuf, cvf, seed))
        _, c2 = train_model(ef, nuf, nvf, xuf, xvf, suf, svf, seed, mode="svd_only", svd_drop=0.0, warmup=40)
        full_vars["v2_svd_only_static"].append(eval_partition_full(ef_np, nuf, nvf, c2["pu"], c2["pv"], cuf, cvf, seed))
        _, c3 = train_model(ef, nuf, nvf, xuf, xvf, suf, svf, seed, mode="none", svd_drop=0.0, warmup=0)
        full_vars["v1_fair_cent_static"].append(eval_partition_full(ef_np, nuf, nvf, c3["pu"], c3["pv"], cuf, cvf, seed))
    full_sum = {k: agg_rows(v) for k, v in full_vars.items()}
    p_full_v2_vs_svd = float(mannwhitneyu(
        full_sum["v2_full_static"]["q_bip"]["values"],
        full_sum["v2_svd_only_static"]["q_bip"]["values"],
        alternative="two-sided", method="exact",
    ).pvalue)
    results["static_confounder_github_full_5seeds"] = full_sum
    results["static_confounder_github_full_stats"] = {"p_mw_v2full_vs_v2svdonly": p_full_v2_vs_svd}
    save_progress(results)
    for k, d in full_sum.items():
        print(f"  {k:22s} | Q_bip={d['q_bip']['mean']:.4f} +/- {d['q_bip']['std']:.4f} | Lift_UV={d['lift_uv']['mean']:+.4f} | Lift_U={d['lift_u']['mean']:+.4f}")
    print(f"  p_MW(V2_full vs V2_SVD_only, github_full) = {p_full_v2_vs_svd:.4f}")


if __name__ == "__main__":
    t_all = time.perf_counter()
    res: dict = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else {}
    if "lcc_audit" not in res:
        run_part1_lcc(res)
    run_part2_table2_stats(res)
    run_part3_and_4(res)
    print(f"\nALL P1 AUDITS DONE in {time.perf_counter() - t_all:.1f}s -> {OUT_JSON}")
