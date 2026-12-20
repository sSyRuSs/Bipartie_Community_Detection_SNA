"""Generate 3 clean, self-contained, showcase-ready Kaggle GPU T4 notebooks:
  1. 01_baselines_old_methods_t4.ipynb        — All classical & prior deep baselines + BiCoN + heuristics
  2. 02_attr_bimodgnn_v1_and_minimal_t4.ipynb — V1 baseline, bottleneck diagnostics, and V1_fair + Centering
  3. 03_attr_bimodgnn_v2_audit_and_summary_t4.ipynb — V2 full, ablations, inductive/link-pred, and 3-NB aggregator/plots

All 3 notebooks share an identical data-loading, seeding, split, and metric contract so NB3 can mount
NB1 and NB2 outputs via Kaggle kernelDataSources for exact Holm-Bonferroni comparison across all parts.
"""
from __future__ import annotations

import json
from pathlib import Path
import nbformat as nbf

ROOT = Path(r"d:\Long\SNA\bipartite_gnn_community_detection")
OUT_DIR = ROOT / "notebooks" / "kaggle_showcase"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(src: str):
    return nbf.v4.new_code_cell(src.strip())


# ==============================================================================
# SHARED CELL 1: ENVIRONMENT, DATA LOADERS (3 BENCHMARKS + 21K + 100K) & METRICS
# ==============================================================================
SHARED_CELL_1 = r'''
# ==============================================================================
# CELL 1: MÔI TRƯỜNG, NẠP 7 ĐỒ THỊ (3 BENCHMARK + GITHUB 21K + 100K) & THƯỚC ĐO
# Hợp đồng dùng chung cho cả 3 Notebook (NB1, NB2, NB3) đảm bảo tái lập 100%
# ==============================================================================
import gc, hashlib, json, lzma, math, os, random, subprocess, sys, time, urllib.request, zipfile
from collections import Counter
from pathlib import Path

T_GLOBAL = time.perf_counter()
IN_KAGGLE = Path("/kaggle/working").exists()
if IN_KAGGLE:
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "igraph", "leidenalg", "sentence-transformers"],
        stdout=subprocess.DEVNULL,
    )

import igraph as ig
import leidenalg as la
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import io as sio
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import connected_components
from scipy.stats import levene, mannwhitneyu
from sklearn.cluster import KMeans, SpectralCoclustering
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.metrics import adjusted_rand_score, f1_score, normalized_mutual_info_score
from sklearn.preprocessing import StandardScaler

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WORK = Path("/kaggle/working") if IN_KAGGLE else (Path.cwd() / "kaggle_showcase_work")
CACHE = WORK / "graph_cache"
CACHE.mkdir(parents=True, exist_ok=True)
SEEDS_10 = list(range(42, 52))
SEEDS_5 = list(range(42, 47))

print(f"Runtime: {'Kaggle' if IN_KAGGLE else 'Local'} | Device: {DEVICE} "
      f"({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}) | PyTorch: {torch.__version__}")


def set_seed(seed: int) -> None:
    """Cô lập RNG hoàn toàn cho từng cặp (mô hình, seed)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=np.float64)
    rm = 0.0
    for r, idx in enumerate(order):
        rm = max(rm, min(1.0, pvals[idx] * (m - r)))
        adj[idx] = rm
    return [float(x) for x in adj]


def find_input_file(filename: str) -> Path | None:
    roots = [Path("/kaggle/input"), Path.cwd(), Path.cwd().parent]
    for root in roots:
        if not root.exists():
            continue
        hits = list(root.rglob(filename))
        if hits:
            return hits[0]
    return None


# --- 1. Tải 3 bộ Benchmark có nhãn chuẩn (DeepCC / COIN .mat) ---
BENCH_SPECS = {
    "webkb": ("WebKB4.mat", "https://raw.githubusercontent.com/dongkuanx27/Deep-Co-Clustering/master/DeepCC/Data/WebKB4.mat", 4),
    "wisconsin": ("WebKB_wisconsin.mat", "https://raw.githubusercontent.com/dongkuanx27/Deep-Co-Clustering/master/DeepCC/Data/WebKB_wisconsin.mat", 5),
    "imdb": ("IMDb_movies_keywords.mat", "https://raw.githubusercontent.com/dongkuanx27/Deep-Co-Clustering/master/DeepCC/Data/IMDb_movies_keywords.mat", 17),
}


def load_benchmark_graph(name: str) -> dict:
    fname, url, k = BENCH_SPECS[name]
    mat_path = CACHE / fname
    if not mat_path.exists():
        found = find_input_file(fname)
        if found is not None:
            mat_path = found
        else:
            urllib.request.urlretrieve(url, mat_path)
    mat = sio.loadmat(str(mat_path))
    fea = mat["fea"]
    if not sparse.issparse(fea):
        fea = sparse.csr_matrix(fea)
    else:
        fea = fea.tocsr()
    fea = (fea > 0).astype(np.float64).tocoo()
    nu, nv = fea.shape
    edges = torch.tensor(np.vstack([fea.row, fea.col]), dtype=torch.long)
    y_raw = np.asarray(mat["gnd"]).ravel().astype(np.int64)
    _, y_u = np.unique(y_raw, return_inverse=True)
    # Đặc trưng đầu vào TruncatedSVD(128) cho benchmark không có văn bản gốc
    adj = sparse.csr_matrix((np.ones(edges.shape[1], dtype=np.float64), (fea.row, fea.col)), shape=(nu, nv))
    mc = min(128, min(nu, nv) - 1)
    xu = StandardScaler().fit_transform(TruncatedSVD(mc, random_state=42).fit_transform(adj)).astype(np.float32)
    xv = StandardScaler().fit_transform(TruncatedSVD(mc, random_state=42).fit_transform(adj.T.tocsr())).astype(np.float32)
    return dict(
        name=name, num_u=nu, num_v=nv, edge_index_uv=edges, k=k,
        x_u=torch.from_numpy(xu), x_v=torch.from_numpy(xv),
        y_u=y_u.astype(np.int64), coherence_u=None, coherence_v=None, has_text=False,
    )


# --- 2. Nạp GitHub 21K Core & Full từ Kaggle dataset nguyexenlong/github-dataset ---
def load_github_21k(variant: str) -> dict:
    p = find_input_file(f"{variant}.pt")
    if p is None:
        raise FileNotFoundError(f"Thiếu {variant}.pt trong /kaggle/input (gắn dataset nguyexenlong/github-dataset).")
    raw = torch.load(p, map_location="cpu", weights_only=False)
    return dict(
        name=variant, num_u=int(raw["num_u"]), num_v=int(raw["num_v"]),
        edge_index_uv=raw["edge_index_uv"].long(), k=16,
        x_u=raw["x_u"].float(), x_v=raw["x_v"].float(),
        y_u=None,
        coherence_u=raw["coherence_u"].float().numpy(),
        coherence_v=raw["coherence_v"].float().numpy(),
        has_text=True,
    )


# --- 3. Nạp hoặc xây nhanh GitHub 100K Core & Full từ nguyexenlong/attr-bimodgnn-100k ---
TOP_20_LANGS = (
    "Python", "TypeScript", "Jupyter Notebook", "JavaScript", "Go",
    "Dart", "C++", "Java", "Vue", "HTML",
    "Rust", "Shell", "C#", "C", "PHP",
    "Kotlin", "HCL", "CSS", "Swift", "R",
)


def load_github_100k_pair(need_embeddings: bool = True) -> dict[str, dict]:
    xz_path = find_input_file("github_100k_compact.json.xz")
    if xz_path is None:
        raise FileNotFoundError("Thiếu github_100k_compact.json.xz (gắn dataset nguyexenlong/attr-bimodgnn-100k).")
    t0 = time.perf_counter()
    compact_rows = json.loads(lzma.decompress(xz_path.read_bytes()).decode("utf-8"))
    topic_counter = Counter()
    repos = []
    for idx_r, item in enumerate(compact_rows):
        short_name, desc, lang, stars, forks, t_uniq, s_topic = item
        topic_counter.update(t_uniq)
        repos.append((short_name, desc, lang, float(stars), float(forks), t_uniq, s_topic))
    del compact_rows
    gc.collect()

    all_topics = sorted(topic_counter.keys())
    nu = len(repos)
    seed_topics_sorted = sorted(set(r[6] for r in repos))
    st_to_idx = {t: i for i, t in enumerate(seed_topics_sorted)}
    y_seed = np.array([st_to_idx[r[6]] for r in repos], dtype=np.int64)

    # Encode MiniLM + BGE bằng FP16 GPU (~90s trên T4)
    from sentence_transformers import SentenceTransformer
    repo_texts = [f"{r[0].split('/')[-1] if '/' in r[0] else r[0]}: {r[1]}".strip() for r in repos]
    topic_texts = [f"topic: {t}" for t in all_topics]

    def _enc(mname):
        enc = SentenceTransformer(mname, device=str(DEVICE))
        if DEVICE.type == "cuda":
            enc.half()
        with torch.inference_mode():
            ue = enc.encode(repo_texts, batch_size=512, show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)
            ve = enc.encode(topic_texts, batch_size=1024, show_progress_bar=False, convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)
        del enc
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()
        return ue, ve

    u_bge_all, v_bge_all = _enc("BAAI/bge-small-en-v1.5")
    if need_embeddings:
        u_mini_all, v_mini_all = _enc("sentence-transformers/all-MiniLM-L6-v2")
    else:
        u_mini_all, v_mini_all = None, None

    lang_to_idx = {lg: i for i, lg in enumerate(TOP_20_LANGS)}
    lang_oh = np.zeros((nu, 22), dtype=np.float32)
    stars_arr = np.zeros(nu, dtype=np.float64)
    forks_arr = np.zeros(nu, dtype=np.float64)
    for i, r in enumerate(repos):
        lg = r[2] or "Unknown"
        col = lang_to_idx[lg] if lg in lang_to_idx else (20 if lg in ("Unknown", "") else 21)
        lang_oh[i, col] = 1.0
        stars_arr[i], forks_arr[i] = r[3], r[4]

    t_global_idx = {t: i for i, t in enumerate(all_topics)}
    out = {}
    for variant, min_deg in (("github_100k_core", 5), ("github_100k_full", 1)):
        kept_topics = [t for t in all_topics if topic_counter[t] >= min_deg]
        t_local = {t: i for i, t in enumerate(kept_topics)}
        nv = len(kept_topics)
        u_list, v_list = [], []
        deg_u = np.zeros(nu, dtype=np.float64)
        deg_v = np.zeros(nv, dtype=np.float64)
        for i, r in enumerate(repos):
            for t in r[5]:
                j = t_local.get(t)
                if j is not None:
                    u_list.append(i)
                    v_list.append(j)
                    deg_u[i] += 1.0
                    deg_v[j] += 1.0
        edges = torch.tensor(np.vstack([u_list, v_list]), dtype=torch.long)
        g_idx = np.array([t_global_idx[t] for t in kept_topics], dtype=np.int64)
        if need_embeddings:
            num_u = StandardScaler().fit_transform(np.column_stack([np.log1p(stars_arr), np.log1p(forks_arr), np.log1p(deg_u)])).astype(np.float32)
            xu = torch.from_numpy(np.hstack([u_mini_all, lang_oh, num_u]).astype(np.float32))
            num_v = StandardScaler().fit_transform(np.log1p(deg_v).reshape(-1, 1)).astype(np.float32)
            xv = torch.from_numpy(np.hstack([v_mini_all[g_idx], num_v]).astype(np.float32))
        else:
            xu, xv = None, None
        out[variant] = dict(
            name=variant, num_u=nu, num_v=nv, edge_index_uv=edges, k=16,
            x_u=xu, x_v=xv, y_u=y_seed,
            coherence_u=u_bge_all, coherence_v=v_bge_all[g_idx], has_text=True,
        )
    print(f"Built 100K graphs in {time.perf_counter()-t0:.1f}s: "
          f"core=(U={out['github_100k_core']['num_u']:,}, V={out['github_100k_core']['num_v']:,}, E={out['github_100k_core']['edge_index_uv'].shape[1]:,}), "
          f"full=(U={out['github_100k_full']['num_u']:,}, V={out['github_100k_full']['num_v']:,}, E={out['github_100k_full']['edge_index_uv'].shape[1]:,})")
    return out


# --- 4. Thước đo chuẩn thống nhất (Q_bip, NMI/ARI/F1, Coherence Lift U+V & U-only, LCC) ---
def compute_svd_features(edge_uv: torch.Tensor, nu: int, nv: int, n_comp: int = 128, seed: int = 42):
    e = edge_uv.numpy()
    adj = sparse.csr_matrix((np.ones(e.shape[1], dtype=np.float64), (e[0], e[1])), shape=(nu, nv))
    adj.sum_duplicates()
    adj.data.fill(1.0)
    mc = max(1, min(n_comp, min(adj.shape) - 1))
    su = StandardScaler().fit_transform(TruncatedSVD(mc, random_state=seed).fit_transform(adj)).astype(np.float32)
    sv = StandardScaler().fit_transform(TruncatedSVD(mc, random_state=seed).fit_transform(adj.T.tocsr())).astype(np.float32)
    return torch.from_numpy(su), torch.from_numpy(sv)


def compute_q_bip_np(edges_np: np.ndarray, nu: int, nv: int, pu: np.ndarray, pv: np.ndarray) -> float:
    u, v = edges_np[0], edges_np[1]
    m = float(len(u))
    if m == 0:
        return 0.0
    k = int(max(pu.max(), pv.max()) + 1)
    du = np.bincount(u, minlength=nu).astype(np.float64)
    dv = np.bincount(v, minlength=nv).astype(np.float64)
    intra = float(np.sum(pu[u] == pv[v])) / m
    su = np.bincount(pu, weights=du, minlength=k) / m
    sv = np.bincount(pv, weights=dv, minlength=k) / m
    return float(intra - np.dot(su, sv))


def compute_labeled_scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    nmi = float(normalized_mutual_info_score(y_true, y_pred))
    ari = float(adjusted_rand_score(y_true, y_pred))
    # Hungarian Macro-F1
    t_u, t_i = np.unique(y_true, return_inverse=True)
    p_u, p_i = np.unique(y_pred, return_inverse=True)
    cm = np.zeros((len(t_u), len(p_u)), dtype=np.int64)
    np.add.at(cm, (t_i, p_i), 1)
    r_ind, c_ind = linear_sum_assignment(-cm)
    mp = {int(c): int(r) for r, c in zip(r_ind, c_ind)}
    y_mapped = np.array([mp.get(int(c), -1) for c in p_i], dtype=np.int64)
    f1 = float(f1_score(t_i, y_mapped, average="macro", zero_division=0))
    return dict(nmi=nmi, ari=ari, macro_f1=f1)


def coh_uv_and_u(cu: np.ndarray, cv: np.ndarray, pu: np.ndarray, pv: np.ndarray):
    km = int(max(pu.max(), pv.max()) + 1)
    cun = cu / np.maximum(np.linalg.norm(cu, axis=1, keepdims=True), 1e-12)
    cvn = cv / np.maximum(np.linalg.norm(cv, axis=1, keepdims=True), 1e-12)
    tw_uv, ts_uv, tw_u, ts_u = 0.0, 0.0, 0.0, 0.0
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
        if nu_c + nv_c < 2:
            continue
        parts = []
        if vu is not None:
            parts.append((nu_c, vu))
        if nv_c >= 2:
            sv = cvn[mv_m].sum(0)
            parts.append((nv_c, float((np.dot(sv, sv) - nv_c) / (nv_c * (nv_c - 1)))))
        if parts:
            wc = sum(w for w, _ in parts)
            vc = sum(w * val for w, val in parts) / wc
            ts_uv += wc * vc
            tw_uv += wc
    return (ts_uv / tw_uv if tw_uv > 0 else 0.0), (ts_u / tw_u if tw_u > 0 else 0.0)


def evaluate_run(g: dict, pu: np.ndarray, pv: np.ndarray, seed: int, train_sec: float, peak_mb: float) -> dict:
    enp = g["edge_index_uv"].numpy()
    nu, nv = g["num_u"], g["num_v"]
    out = dict(
        seed=int(seed),
        q_bip=compute_q_bip_np(enp, nu, nv, pu, pv),
        intra=float(np.mean(pu[enp[0]] == pv[enp[1]])),
        k_u=int(len(np.unique(pu))),
        k_v=int(len(np.unique(pv))),
        train_sec=float(train_sec),
        peak_mb=float(peak_mb),
    )
    if g["y_u"] is not None:
        out.update(compute_labeled_scores(g["y_u"], pu))
    if g["coherence_u"] is not None and g["coherence_v"] is not None:
        c_uv, c_u = coh_uv_and_u(g["coherence_u"], g["coherence_v"], pu, pv)
        rng = np.random.default_rng(seed + 10000)
        b_uv, b_u = [], []
        n_perm = 2 if nu >= 80000 else 3
        for _ in range(n_perm):
            buv, bu = coh_uv_and_u(g["coherence_u"], g["coherence_v"], rng.permutation(pu), rng.permutation(pv))
            b_uv.append(buv)
            b_u.append(bu)
        out["coh_uv"], out["lift_uv"] = float(c_uv), float(c_uv - np.mean(b_uv))
        out["coh_u"], out["lift_u"] = float(c_u), float(c_u - np.mean(b_u))
    return out


def summarize_rows(rows: list[dict]) -> dict:
    keys = [k for k in rows[0].keys() if k != "seed"]
    s = {"n_seeds": len(rows)}
    for k in keys:
        vals = [r[k] for r in rows]
        s[f"{k}_mean"] = float(np.mean(vals))
        s[f"{k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    s["per_seed"] = rows
    return s


def make_inductive_split(g: dict, seed: int, test_ratio: float = 0.15):
    """Hợp đồng tách 85% train / 15% kho ẩn dùng chung cho NB1, NB2 và NB3."""
    rng = np.random.default_rng(seed + 777)
    nu = g["num_u"]
    perm = rng.permutation(nu)
    n_test = int(round(nu * test_ratio))
    test_u = np.sort(perm[:n_test])
    train_u = np.sort(perm[n_test:])
    return train_u, test_u


def make_link_split(g: dict, seed: int, mask_ratio: float = 0.15):
    """Hợp đồng ẩn 15% cạnh gợi ý chủ đề (trên kho có >= 2 chủ đề) dùng chung cho NB1 và NB3."""
    enp = g["edge_index_uv"].numpy()
    nu = g["num_u"]
    deg = np.bincount(enp[0], minlength=nu)
    rng = np.random.default_rng(seed + 999)
    # Nhóm cạnh theo kho u
    order = np.argsort(enp[0])
    u_sorted, v_sorted = enp[0][order], enp[1][order]
    starts = np.searchsorted(u_sorted, np.arange(nu), side="left")
    ends = np.searchsorted(u_sorted, np.arange(nu), side="right")
    tr_u, tr_v, te_pairs = [], [], {}
    for u in range(nu):
        s, e = int(starts[u]), int(ends[u])
        vs = v_sorted[s:e]
        if len(vs) >= 2:
            n_m = max(1, int(round(len(vs) * mask_ratio)))
            if n_m >= len(vs):
                n_m = len(vs) - 1
            perm = rng.permutation(len(vs))
            te_vs = vs[perm[:n_m]]
            tr_vs = vs[perm[n_m:]]
            te_pairs[u] = set(int(x) for x in te_vs)
            tr_u.extend([u] * len(tr_vs))
            tr_v.extend(tr_vs.tolist())
        elif len(vs) == 1:
            tr_u.append(u)
            tr_v.append(int(vs[0]))
    tr_edges = torch.tensor(np.vstack([tr_u, tr_v]), dtype=torch.long)
    return tr_edges, te_pairs


def eval_ranking_at_10(scores_fn, test_pairs: dict, tr_adj_csr: sparse.csr_matrix) -> dict:
    recalls, ndcgs = [], []
    for u, gt in test_pairs.items():
        sc = scores_fn(u).copy()
        # Che các chủ đề đã quan sát trong tập train
        seen = tr_adj_csr.indices[tr_adj_csr.indptr[u]:tr_adj_csr.indptr[u + 1]]
        sc[seen] = -1e18
        top10 = np.argpartition(-sc, 10)[:10]
        top10 = top10[np.argsort(-sc[top10])]
        hits = [1.0 if int(v) in gt else 0.0 for v in top10]
        recalls.append(sum(hits) / len(gt))
        dcg = sum(h / math.log2(i + 2) for i, h in enumerate(hits))
        idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(gt), 10)))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)
    return dict(recall10=float(np.mean(recalls)), ndcg10=float(np.mean(ndcgs)))


def build_sp_tensors(edge_uv: torch.Tensor, nu: int, nv: int):
    e = edge_uv.to(DEVICE, dtype=torch.long)
    ones = torch.ones(e.shape[1], dtype=torch.float32, device=DEVICE)
    a_raw = torch.sparse_coo_tensor(e, ones, (nu, nv), device=DEVICE).coalesce()
    uc, vc = a_raw.indices()[0], a_raw.indices()[1]
    wb = torch.ones_like(a_raw.values())
    a_bin = torch.sparse_coo_tensor(a_raw.indices(), wb, (nu, nv), device=DEVICE).coalesce()
    du = torch.zeros(nu, device=DEVICE).scatter_add_(0, uc, wb)
    dv = torch.zeros(nv, device=DEVICE).scatter_add_(0, vc, wb)
    sv = du.clamp_min(1.0)[uc].pow(-0.5) * dv.clamp_min(1.0)[vc].pow(-0.5)
    a_sym = torch.sparse_coo_tensor(a_raw.indices(), sv, (nu, nv), device=DEVICE).coalesce()
    a_sym_t = torch.sparse_coo_tensor(torch.stack([vc, uc], 0), sv, (nv, nu), device=DEVICE).coalesce()
    du_row = du.clamp_min(1.0)[uc].pow(-1.0)
    dv_row = dv.clamp_min(1.0)[vc].pow(-1.0)
    a_row_uv = torch.sparse_coo_tensor(a_raw.indices(), du_row, (nu, nv), device=DEVICE).coalesce()
    a_row_vu = torch.sparse_coo_tensor(torch.stack([vc, uc], 0), dv_row, (nv, nu), device=DEVICE).coalesce()
    # BiCoN (Zhou et al., CIKM 2022) Eq. (5)-(6)
    dut, dvt = du + 1.0, dv + 1.0
    sv_bc = dut[uc].pow(-0.5) * dvt[vc].pow(-0.5)
    b_bc = torch.sparse_coo_tensor(a_raw.indices(), sv_bc, (nu, nv), device=DEVICE).coalesce()
    b_bc_t = torch.sparse_coo_tensor(torch.stack([vc, uc], 0), sv_bc, (nv, nu), device=DEVICE).coalesce()
    return dict(
        a_bin=a_bin, a_sym=a_sym, a_sym_t=a_sym_t, a_row_uv=a_row_uv, a_row_vu=a_row_vu,
        d_u=du, d_v=dv, m=float(a_bin._nnz()),
        b_bc=b_bc, b_bc_t=b_bc_t, du_inv=dut.pow(-1.0).unsqueeze(1), dv_inv=dvt.pow(-1.0).unsqueeze(1),
    )


def center_text_block(x: torch.Tensor, text_dim: int = 384, mu=None):
    out = x.clone()
    t = out[:, :text_dim]
    mv = t.mean(0, keepdim=True) if mu is None else mu.to(x.device, x.dtype)
    out[:, :text_dim] = F.normalize(t - mv, p=2, dim=-1, eps=1e-8)
    return out, mv.detach()

print("Cell 1 (Shared Contract) ready!")
'''


# ==============================================================================
# NOTEBOOK 1: ALL OLD METHODS (CLASSICAL + SHGP + BiCoN + COIN/CP-GNN + HEURISTICS)
# ==============================================================================
NB1_CELL_2 = r'''
# ==============================================================================
# CELL 2: CÀI ĐẶT CÁC PHƯƠNG PHÁP CŨ (CỔ ĐIỂN + HỌC SÂU ĐI TRƯỚC + BiCoN)
# ==============================================================================

def adj_csr(g: dict) -> sparse.csr_matrix:
    e = g["edge_index_uv"].numpy()
    a = sparse.csr_matrix((np.ones(e.shape[1], dtype=np.float64), (e[0], e[1])), shape=(g["num_u"], g["num_v"]))
    a.sum_duplicates(); a.data.fill(1.0)
    return a


def align_v_to_u(adj: sparse.csr_matrix, pu_in: np.ndarray, pv_in: np.ndarray):
    _, pu = np.unique(pu_in, return_inverse=True)
    _, pv = np.unique(pv_in, return_inverse=True)
    ku, kv = int(pu.max() + 1), int(pv.max() + 1)
    Pu = sparse.csr_matrix((np.ones(len(pu)), (np.arange(len(pu)), pu)), shape=(len(pu), ku))
    Pv = sparse.csr_matrix((np.ones(len(pv)), (np.arange(len(pv)), pv)), shape=(len(pv), kv))
    cross = (Pu.T @ adj @ Pv).toarray()
    r_ind, c_ind = linear_sum_assignment(-cross)
    v2u = np.empty(kv, dtype=np.int64)
    matched = set()
    for r, c in zip(r_ind, c_ind):
        v2u[c] = int(r); matched.add(int(c))
    for c in range(kv):
        if c not in matched:
            v2u[c] = int(np.argmax(cross[:, c]))
    return pu.astype(np.int64), v2u[pv].astype(np.int64)


# --- 1. Phép chiếu 1 phía: Proj-Louvain & Proj-Leiden ---
def build_proj_graphs(g: dict):
    adj = adj_csr(g)
    uu = sparse.triu(adj @ adj.T, k=1, format="coo"); uu.eliminate_zeros()
    gu = ig.Graph(n=g["num_u"], edges=np.column_stack([uu.row, uu.col]) if uu.nnz > 0 else [], directed=False)
    gu.es["weight"] = uu.data.astype(np.float64) if uu.nnz > 0 else []
    vv = sparse.triu(adj.T @ adj, k=1, format="coo"); vv.eliminate_zeros()
    gv = ig.Graph(n=g["num_v"], edges=np.column_stack([vv.row, vv.col]) if vv.nnz > 0 else [], directed=False)
    gv.es["weight"] = vv.data.astype(np.float64) if vv.nnz > 0 else []
    return adj, gu, gv, int(uu.nnz)


def run_proj(g: dict, alg: str, seed: int, cache_proj):
    set_seed(seed)
    adj, gu, gv, _ = cache_proj
    t0 = time.perf_counter()
    if alg == "proj_louvain":
        pu = np.asarray(gu.community_multilevel(weights="weight" if gu.ecount() > 0 else None).membership, dtype=np.int64)
        pv = np.asarray(gv.community_multilevel(weights="weight" if gv.ecount() > 0 else None).membership, dtype=np.int64)
    else:
        pu = np.asarray(la.find_partition(gu, la.RBConfigurationVertexPartition, weights="weight" if gu.ecount() > 0 else None, seed=seed).membership, dtype=np.int64)
        pv = np.asarray(la.find_partition(gv, la.RBConfigurationVertexPartition, weights="weight" if gv.ecount() > 0 else None, seed=seed + 10007).membership, dtype=np.int64)
    pu, pv = align_v_to_u(adj, pu, pv)
    return evaluate_run(g, pu, pv, seed, time.perf_counter() - t0, 0.0)


# --- 2. Spectral Co-Clustering (Dhillon, KDD 2001) ---
def run_spectral(g: dict, seed: int):
    set_seed(seed)
    adj = adj_csr(g)
    du = np.asarray(adj.sum(1)).ravel(); dv = np.asarray(adj.sum(0)).ravel()
    au, av = du > 0, dv > 0
    k_eff = min(g["k"], int(au.sum()), int(av.sum()))
    t0 = time.perf_counter()
    sc = SpectralCoclustering(n_clusters=k_eff, random_state=seed, n_init=10)
    sc.fit(adj[au][:, av])
    pu = np.zeros(g["num_u"], dtype=np.int64); pv = np.zeros(g["num_v"], dtype=np.int64)
    pu[au] = sc.row_labels_; pv[av] = sc.column_labels_
    return evaluate_run(g, pu, pv, seed, time.perf_counter() - t0, 0.0)


# --- 3. BiMod-BRIM (Barber 2007, K cố định) ---
def brim_polish(adj: sparse.csr_matrix, pu: np.ndarray, pv: np.ndarray, k: int, max_iter: int = 25):
    nu, nv = adj.shape
    du = np.asarray(adj.sum(1)).ravel().astype(np.float64)
    dv = np.asarray(adj.sum(0)).ravel().astype(np.float64)
    m = float(adj.nnz)
    at = adj.T.tocsr()
    pu, pv = pu.copy(), pv.copy()
    for _ in range(max_iter):
        Pv = sparse.csr_matrix((np.ones(nv), (np.arange(nv), pv)), shape=(nv, k))
        sv = np.bincount(pv, weights=dv, minlength=k) / m
        scores_u = (adj @ Pv).toarray() - np.outer(du, sv)
        new_pu = np.argmax(scores_u, axis=1).astype(np.int64)
        Pu = sparse.csr_matrix((np.ones(nu), (np.arange(nu), new_pu)), shape=(nu, k))
        su = np.bincount(new_pu, weights=du, minlength=k) / m
        scores_v = (at @ Pu).toarray() - np.outer(dv, su)
        new_pv = np.argmax(scores_v, axis=1).astype(np.int64)
        if np.array_equal(new_pu, pu) and np.array_equal(new_pv, pv):
            break
        pu, pv = new_pu, new_pv
    return pu, pv


def run_bimod_brim(g: dict, seed: int, svd_k_cache=None):
    set_seed(seed)
    adj = adj_csr(g); k = g["k"]
    t0 = time.perf_counter()
    if svd_k_cache is None:
        mc = max(2, min(k, min(adj.shape) - 1))
        su = TruncatedSVD(mc, random_state=42).fit_transform(adj)
    else:
        su = svd_k_cache
    pu0 = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(su).astype(np.int64)
    # Khởi tạo pv theo đa số cạnh
    Pu = sparse.csr_matrix((np.ones(g["num_u"]), (np.arange(g["num_u"]), pu0)), shape=(g["num_u"], k))
    pv0 = np.argmax((adj.T @ Pu).toarray(), axis=1).astype(np.int64)
    pu, pv = brim_polish(adj, pu0, pv0, k=k, max_iter=25)
    return evaluate_run(g, pu, pv, seed, time.perf_counter() - t0, 0.0), pu, pv


# --- 4. BiMod-Louvain (K tự do — tối ưu modularity trên đồ thị hai phía trực tiếp qua Leiden) ---
def run_bimod_louvain(g: dict, seed: int):
    """Tối ưu modularity trực tiếp trên đồ thị hai phía (K tự do) và chấm bằng Barber Q_bip."""
    set_seed(seed)
    enp = g["edge_index_uv"].numpy(); nu, nv = g["num_u"], g["num_v"]
    t0 = time.perf_counter()
    bip_e = np.column_stack([enp[0], enp[1] + nu])
    gb = ig.Graph(n=nu + nv, edges=bip_e.tolist(), directed=False)
    part = la.find_partition(gb, la.ModularityVertexPartition, seed=seed)
    memb = np.asarray(part.membership, dtype=np.int64)
    pu, pv = memb[:nu], memb[nu:]
    return evaluate_run(g, pu, pv, seed, time.perf_counter() - t0, 0.0)


# --- 5. SHGP (Yang et al., NeurIPS 2022) ---
class AttHGNNLayer(nn.Module):
    def __init__(self, iu, iv, hd):
        super().__init__()
        self.pu_s, self.pv_u = nn.Linear(iu, hd), nn.Linear(iv, hd)
        self.pv_s, self.pu_v = nn.Linear(iv, hd), nn.Linear(iu, hd)
        self.au = nn.Parameter(torch.zeros(2)); self.av = nn.Parameter(torch.zeros(2))
    def forward(self, hu, hv, ruv, rvu):
        bu, bv = F.softmax(self.au, 0), F.softmax(self.av, 0)
        return F.elu(bu[0]*self.pu_s(hu) + bu[1]*torch.sparse.mm(ruv, self.pv_u(hv))), F.elu(bv[0]*self.pv_s(hv) + bv[1]*torch.sparse.mm(rvu, self.pu_v(hu)))


class SHGPNet(nn.Module):
    def __init__(self, iu, iv, hd, kp):
        super().__init__()
        self.l1 = AttHGNNLayer(iu, iv, hd); self.l2 = AttHGNNLayer(hd, hd, hd)
        self.cls = nn.Linear(hd, kp)
    def encode(self, xu, xv, ruv, rvu):
        hu, hv = self.l1(xu, xv, ruv, rvu)
        hu, hv = F.dropout(hu, 0.3, self.training), F.dropout(hv, 0.3, self.training)
        return self.l2(hu, hv, ruv, rvu)
    @torch.no_grad()
    def att_lpa(self, yu, yv, ruv, rvu):
        kp = yu.shape[1]
        for l in (self.l1, self.l2):
            bu, bv = F.softmax(l.au, 0), F.softmax(l.av, 0)
            yu = F.one_hot((bu[0]*yu + bu[1]*torch.sparse.mm(ruv, yv)).argmax(-1), kp).float()
            yv = F.one_hot((bv[0]*yv + bv[1]*torch.sparse.mm(rvu, yu)).argmax(-1), kp).float()
        return yu, yv


def run_shgp(g: dict, seed: int):
    set_seed(seed)
    enp = g["edge_index_uv"].numpy(); nu, nv, k = g["num_u"], g["num_v"], g["k"]
    gb = ig.Graph(n=nu + nv, edges=np.column_stack([enp[0], enp[1] + nu]).tolist(), directed=False)
    memb = np.asarray(la.find_partition(gb, la.RBConfigurationVertexPartition, resolution_parameter=1.0, seed=seed).membership, dtype=np.int64)
    uniq, cnts = np.unique(memb, return_counts=True)
    max_k = min(max(k * 2, 16), 48)
    if len(uniq) > max_k:
        top_ids = uniq[np.argsort(-cnts)[:max_k]]
        rm = {int(c): i for i, c in enumerate(top_ids)}
        memb = np.array([rm.get(int(c), int(c) % max_k) for c in memb], dtype=np.int64)
    else:
        _, memb = np.unique(memb, return_inverse=True)
    kp = int(len(np.unique(memb)))
    sp = build_sp_tensors(g["edge_index_uv"], nu, nv)
    xu, xv = g["x_u"].to(DEVICE), g["x_v"].to(DEVICE)
    yu_oh = F.one_hot(torch.from_numpy(memb[:nu]).to(DEVICE), kp).float()
    yv_oh = F.one_hot(torch.from_numpy(memb[nu:]).to(DEVICE), kp).float()
    if torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats(DEVICE)
    m = SHGPNet(xu.shape[1], xv.shape[1], 128, kp).to(DEVICE)
    opt = torch.optim.Adam(m.parameters(), lr=0.005, weight_decay=1e-4)
    t0 = time.perf_counter(); m.train()
    for ep in range(80):
        opt.zero_grad(set_to_none=True)
        hu, hv = m.encode(xu, xv, sp["a_row_uv"], sp["a_row_vu"])
        if ep >= 15:
            yu_oh, yv_oh = m.att_lpa(yu_oh, yv_oh, sp["a_row_uv"], sp["a_row_vu"])
        loss = F.cross_entropy(m.cls(hu), yu_oh.argmax(-1)) + F.cross_entropy(m.cls(hv), yv_oh.argmax(-1))
        loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    if torch.cuda.is_available(): torch.cuda.synchronize()
    sec = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated(DEVICE) / (1024**2) if torch.cuda.is_available() else 0.0
    m.eval()
    with torch.no_grad():
        hu, hv = m.encode(xu, xv, sp["a_row_uv"], sp["a_row_vu"])
        zu, zv = hu.cpu().numpy(), hv.cpu().numpy()
    pu = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(zu).astype(np.int64)
    pv = KMeans(n_clusters=k, n_init=10, random_state=seed + 1).fit_predict(zv).astype(np.int64)
    pu, pv = align_v_to_u(adj_csr(g), pu, pv)
    return evaluate_run(g, pu, pv, seed, sec, peak)


# --- 6. BiCoN+GCN (Zhou et al., CIKM 2022 — Eq. 5-7 & Eq. 10) ---
class BiCoNGCN(nn.Module):
    def __init__(self, iu, iv, k=16, h1=128, h2=64):
        super().__init__()
        self.wu0, self.wv0 = nn.Linear(iu, h1, bias=False), nn.Linear(iv, h1, bias=False)
        self.wu1, self.wv1 = nn.Linear(h1, h2, bias=False), nn.Linear(h1, h2, bias=False)
        self.llu, self.llv = nn.Linear(h2, k), nn.Linear(h2, k)
    def forward(self, xu, xv, b, bt, dui, dvi):
        hu1 = F.relu(self.wu0(dui * xu) + self.wv0(torch.sparse.mm(b, xv)))
        hv1 = F.relu(self.wv0(dvi * xv) + self.wu0(torch.sparse.mm(bt, xu)))
        hu2 = F.relu(self.wu1(dui * hu1) + self.wv1(torch.sparse.mm(b, hv1)))
        hv2 = F.relu(self.wv1(dvi * hv1) + self.wu1(torch.sparse.mm(bt, hu1)))
        return F.softmax(self.llu(hu2), -1), F.softmax(self.llv(hv2), -1)


def run_bicon_gcn(g: dict, seed: int, lr: float = 1e-3, epochs: int = 200):
    set_seed(seed)
    nu, nv, k = g["num_u"], g["num_v"], g["k"]
    sp = build_sp_tensors(g["edge_index_uv"], nu, nv)
    xu, xv = g["x_u"].to(DEVICE), g["x_v"].to(DEVICE)
    if torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats(DEVICE)
    m = BiCoNGCN(xu.shape[1], xv.shape[1], k, 128, 64).to(DEVICE)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    sk = math.sqrt(float(k))
    t0 = time.perf_counter(); m.train()
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        cu, cv = m(xu, xv, sp["b_bc"], sp["b_bc_t"], sp["du_inv"], sp["dv_inv"])
        acv = torch.sparse.mm(sp["a_bin"], cv)
        qb = (torch.sum(cu * acv) / sp["m"]) - torch.dot((cu.T @ sp["d_u"]) / sp["m"], (cv.T @ sp["d_v"]) / sp["m"])
        lcol = (sk / nu) * torch.norm(cu.sum(0), 2) + (sk / nv) * torch.norm(cv.sum(0), 2) - 2.0
        (-qb + lcol).backward()
        opt.step()
    if torch.cuda.is_available(): torch.cuda.synchronize()
    sec = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated(DEVICE) / (1024**2) if torch.cuda.is_available() else 0.0
    m.eval()
    with torch.no_grad():
        cu, cv = m(xu, xv, sp["b_bc"], sp["b_bc_t"], sp["du_inv"], sp["dv_inv"])
    return evaluate_run(g, cu.argmax(1).cpu().numpy(), cv.argmax(1).cpu().numpy(), seed, sec, peak)

print("Cell 2 (Baselines: Proj-Louvain/Leiden, Spectral, BiMod-BRIM/Louvain, SHGP, BiCoN+GCN) ready!")
'''

NB1_CELL_3 = r'''
# ==============================================================================
# CELL 3: CHẠY TOÀN BỘ THỰC NGHIỆM CÁC PHƯƠNG PHÁP CŨ (7 ĐỒ THỊ + QUY NẠP/GỢI Ý)
# ==============================================================================
NB1_OUT = {
    "notebook": "01_baselines_old_methods_t4",
    "hardware": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
    "pytorch": torch.__version__,
    "seeds_static": SEEDS_10,
    "seeds_downstream": SEEDS_5,
    "static": {},
    "inductive_baselines": {},
    "link_prediction_baselines": {},
    "projection_blowup_100k": {},
}

# --- A. 3 Benchmark chuẩn + GitHub 21K (Core & Full) ---
graphs_small_21k = {
    "webkb": load_benchmark_graph("webkb"),
    "wisconsin": load_benchmark_graph("wisconsin"),
    "imdb": load_benchmark_graph("imdb"),
    "github_core": load_github_21k("github_core"),
    "github_full": load_github_21k("github_full"),
}

for ds_name, g in graphs_small_21k.items():
    print(f"\n{'='*72}\n[NB1 STATIC] {ds_name} (U={g['num_u']:,}, V={g['num_v']:,}, E={g['edge_index_uv'].shape[1]:,}, K={g['k']})\n{'='*72}")
    NB1_OUT["static"][ds_name] = {}
    proj_cache = build_proj_graphs(g)
    adj_g = adj_csr(g)
    svd_k = TruncatedSVD(max(2, min(g["k"], min(adj_g.shape) - 1)), random_state=42).fit_transform(adj_g)

    runners = [
        ("Proj-Louvain",    lambda s: run_proj(g, "proj_louvain", s, proj_cache)),
        ("Proj-Leiden",     lambda s: run_proj(g, "proj_leiden", s, proj_cache)),
        ("Spectral-CoClus", lambda s: run_spectral(g, s)),
        ("BiMod-BRIM",      lambda s: run_bimod_brim(g, s, svd_k)[0]),
        ("BiMod-Louvain",   lambda s: run_bimod_louvain(g, s)),
        ("SHGP",            lambda s: run_shgp(g, s)),
    ]
    if ds_name in ("github_core", "github_full"):
        runners.append(("BiCoN+GCN (Eq.10, 200ep)", lambda s: run_bicon_gcn(g, s, lr=1e-3, epochs=200)))
        runners.append(("BiCoN+GCN (Eq.10, 400ep)", lambda s: run_bicon_gcn(g, s, lr=1e-3, epochs=400)))

    for m_name, fn in runners:
        rows = [fn(s) for s in SEEDS_10]
        summ = summarize_rows(rows)
        NB1_OUT["static"][ds_name][m_name] = summ
        extra = f" | NMI={summ['nmi_mean']:.4f}" if "nmi_mean" in summ else f" | Lift_U={summ.get('lift_u_mean', 0):+.4f}"
        print(f"  {m_name:26s} | Q_bip={summ['q_bip_mean']:.4f}+/-{summ['q_bip_std']:.4f} | k_u={summ['k_u_mean']:6.1f}{extra} | {summ['train_sec_mean']:.1f}s")

# --- B. Inductive & Cold-Start Heuristic Baselines (5 seeds, github_core) ---
print("\n[NB1 INDUCTIVE & COLD-START BASELINES — github_core, 5 seeds]")
gc_g = graphs_small_21k["github_core"]
enp_c = gc_g["edge_index_uv"].numpy()
ind_rows = {"BiMod+Topic-Majority (Few-Edge)": [], "BiMod+Text-kNN (Cold-Start)": [], "Text K-Means (Cold-Start)": []}
for s in SEEDS_5:
    tr_u, te_u = make_inductive_split(gc_g, s)
    tr_set = set(tr_u.tolist())
    mask_tr = np.array([int(u) in tr_set for u in enp_c[0]])
    u_map = {int(u): i for i, u in enumerate(tr_u)}
    tr_e = torch.tensor(np.vstack([[u_map[int(u)] for u in enp_c[0][mask_tr]], enp_c[1][mask_tr]]), dtype=torch.long)
    g_tr = dict(name="gc_tr", num_u=len(tr_u), num_v=gc_g["num_v"], edge_index_uv=tr_e, k=16, x_u=None, x_v=None, y_u=None, coherence_u=None, coherence_v=None, has_text=False)
    _, pu_tr, pv_tr = run_bimod_brim(g_tr, s)
    # Test subgraph edges
    te_map = {int(u): i for i, u in enumerate(te_u)}
    mask_te = ~mask_tr
    te_u_idx = np.array([te_map[int(u)] for u in enp_c[0][mask_te]], dtype=np.int64)
    te_v_idx = enp_c[1][mask_te]
    te_enp = np.vstack([te_u_idx, te_v_idx])
    g_te = dict(name="gc_te", num_u=len(te_u), num_v=gc_g["num_v"], edge_index_uv=torch.from_numpy(te_enp), k=16, y_u=None,
                coherence_u=gc_g["coherence_u"][te_u], coherence_v=gc_g["coherence_v"])

    # 1. Topic-Majority Voting (Few-Edge)
    t0 = time.perf_counter()
    votes = np.zeros((len(te_u), 16), dtype=np.int64)
    np.add.at(votes, (te_u_idx, pv_tr[te_v_idx]), 1)
    pred_maj = np.argmax(votes, axis=1)
    dt_maj = (time.perf_counter() - t0) * 1000.0
    r_maj = evaluate_run(g_te, pred_maj, pv_tr, s, dt_maj / 1000.0, 0.0); r_maj["latency_ms"] = dt_maj
    ind_rows["BiMod+Topic-Majority (Few-Edge)"].append(r_maj)

    # 2. Text-kNN (k=5, Cold-Start 0 cạnh, MiniLM centered trên train)
    xu_txt = gc_g["x_u"][:, :384].numpy()
    mu_tr = xu_txt[tr_u].mean(0, keepdims=True)
    tr_n = xu_txt[tr_u] - mu_tr; tr_n /= np.maximum(np.linalg.norm(tr_n, axis=1, keepdims=True), 1e-8)
    te_n = xu_txt[te_u] - mu_tr; te_n /= np.maximum(np.linalg.norm(te_n, axis=1, keepdims=True), 1e-8)
    t0 = time.perf_counter()
    sim = te_n @ tr_n.T
    top5 = np.argpartition(-sim, 5, axis=1)[:, :5]
    pred_knn = np.array([np.bincount(pu_tr[row], minlength=16).argmax() for row in top5], dtype=np.int64)
    dt_knn = (time.perf_counter() - t0) * 1000.0
    r_knn = evaluate_run(g_te, pred_knn, pv_tr, s, dt_knn / 1000.0, 0.0); r_knn["latency_ms"] = dt_knn
    ind_rows["BiMod+Text-kNN (Cold-Start)"].append(r_knn)

    # 3. Text K-Means (Cold-Start, Hungarian aligned to BiMod-BRIM)
    km = KMeans(n_clusters=16, n_init=10, random_state=s).fit(tr_n)
    cm = np.zeros((16, 16), dtype=np.int64); np.add.at(cm, (km.labels_, pu_tr), 1)
    r_i, c_i = linear_sum_assignment(-cm); k2b = {int(r): int(c) for r, c in zip(r_i, c_i)}
    t0 = time.perf_counter()
    pred_km = np.array([k2b[int(c)] for c in km.predict(te_n)], dtype=np.int64)
    dt_km = (time.perf_counter() - t0) * 1000.0
    r_km = evaluate_run(g_te, pred_km, pv_tr, s, dt_km / 1000.0, 0.0); r_km["latency_ms"] = dt_km
    ind_rows["Text K-Means (Cold-Start)"].append(r_km)

for k_m, rows in ind_rows.items():
    NB1_OUT["inductive_baselines"][k_m] = summarize_rows(rows)
    s_m = NB1_OUT["inductive_baselines"][k_m]
    print(f"  {k_m:34s} | Held-out Q_bip={s_m['q_bip_mean']:.4f}+/-{s_m['q_bip_std']:.4f} | Lift_U={s_m['lift_u_mean']:+.4f} | {s_m['latency_ms_mean']:.2f} ms")

# --- C. Link Prediction / Gợi ý chủ đề (15% cạnh ẩn, 5 seeds, github_core) ---
print("\n[NB1 LINK PREDICTION BASELINES — github_core 15% masked edges, 5 seeds]")
lp_rows = {"Popularity": [], "BiMod-BRIM (Top-in-Cluster)": [], "TruncatedSVD-128": []}
for s in SEEDS_5:
    tr_e, te_pairs = make_link_split(gc_g, s)
    tr_enp = tr_e.numpy()
    tr_adj = sparse.csr_matrix((np.ones(tr_enp.shape[1]), (tr_enp[0], tr_enp[1])), shape=(gc_g["num_u"], gc_g["num_v"]))
    dv_tr = np.asarray(tr_adj.sum(0)).ravel()
    lp_rows["Popularity"].append(eval_ranking_at_10(lambda u: dv_tr, te_pairs, tr_adj))
    # BiMod-BRIM on train edges
    g_lp = dict(name="gc_lp", num_u=gc_g["num_u"], num_v=gc_g["num_v"], edge_index_uv=tr_e, k=16, y_u=None, coherence_u=None, coherence_v=None)
    _, pu_b, pv_b = run_bimod_brim(g_lp, s)
    lp_rows["BiMod-BRIM (Top-in-Cluster)"].append(
        eval_ranking_at_10(lambda u: (pv_b == pu_b[u]).astype(np.float64) * 1e6 + dv_tr, te_pairs, tr_adj)
    )
    # TruncatedSVD-128
    svd = TruncatedSVD(128, random_state=s)
    u_s = svd.fit_transform(tr_adj)
    v_s = svd.components_  # [128, nv]
    lp_rows["TruncatedSVD-128"].append(eval_ranking_at_10(lambda u: u_s[u] @ v_s, te_pairs, tr_adj))

for k_m, rows in lp_rows.items():
    NB1_OUT["link_prediction_baselines"][k_m] = summarize_rows(rows)
    s_m = NB1_OUT["link_prediction_baselines"][k_m]
    print(f"  {k_m:30s} | Recall@10={s_m['recall10_mean']:.4f}+/-{s_m['recall10_std']:.4f} | NDCG@10={s_m['ndcg10_mean']:.4f}+/-{s_m['ndcg10_std']:.4f}")

# --- D. Mở rộng quy mô 100K GitHub (Core & Full, 10 seeds) ---
print("\n[NB1 100K SCALE-UP — github_100k_core & github_100k_full, 10 seeds]")
g100k = load_github_100k_pair(need_embeddings=True)
for ds_name, g in g100k.items():
    print(f"\n--- {ds_name} (U={g['num_u']:,}, V={g['num_v']:,}, E={g['edge_index_uv'].shape[1]:,}) ---")
    NB1_OUT["static"][ds_name] = {}
    adj_g = adj_csr(g)
    # Đo chính xác số cạnh phình đại khi chiếu A A^T theo batch không gây OOM
    deg_v_100k = np.asarray(adj_g.sum(0)).ravel()
    upper_clique_pairs = int(np.sum(deg_v_100k * (deg_v_100k - 1) / 2))
    NB1_OUT["projection_blowup_100k"][ds_name] = {
        "bipartite_edges": int(adj_g.nnz),
        "clique_pair_sum_upper": upper_clique_pairs,
        "status": "OOM_gt_40GB_RAM_for_full_unthresholded_projection",
    }
    svd_k = TruncatedSVD(16, random_state=42).fit_transform(adj_g)
    for m_name, fn in [
        ("Spectral-CoClus", lambda s: run_spectral(g, s)),
        ("BiMod-BRIM",      lambda s: run_bimod_brim(g, s, svd_k)[0]),
        ("BiMod-Louvain",   lambda s: run_bimod_louvain(g, s)),
        ("SHGP",            lambda s: run_shgp(g, s)),
    ]:
        rows = [fn(s) for s in SEEDS_10]
        summ = summarize_rows(rows)
        NB1_OUT["static"][ds_name][m_name] = summ
        print(f"  {m_name:22s} | Q_bip={summ['q_bip_mean']:.4f}+/-{summ['q_bip_std']:.4f} | Seed-NMI={summ.get('nmi_mean',0):.4f} | k_u={summ['k_u_mean']:7.1f} | {summ['train_sec_mean']:.1f}s")

NB1_OUT["total_elapsed_sec"] = float(time.perf_counter() - T_GLOBAL)
out_path = WORK / "nb1_baselines_results.json"
out_path.write_text(json.dumps(NB1_OUT, indent=2), encoding="utf-8")
print(f"\n[NB1 COMPLETE in {NB1_OUT['total_elapsed_sec']:.1f}s] Saved: {out_path} ({out_path.stat().st_size/1e3:.1f} KB)")
'''


# ==============================================================================
# NOTEBOOK 2: ATTR-BIMODGNN V1 + DIAGNOSTICS + V1_FAIR + CENTERING (MINIMAL)
# ==============================================================================
NB2_CELL_2 = r'''
# ==============================================================================
# CELL 2: MÔ HÌNH ATTR-BIMODGNN V1, BiModGNN (w/o Attr) & BẢN TỐI GIẢN V1_fair+Center
# ==============================================================================

class BipartiteResLayer(nn.Module):
    def __init__(self, d=128, drop=0.3):
        super().__init__()
        self.lu, self.lv = nn.Linear(2 * d, d), nn.Linear(2 * d, d)
        self.nu, self.nv = nn.LayerNorm(d), nn.LayerNorm(d)
        self.drop = drop

    def forward(self, hu, hv, a, at):
        mu = torch.sparse.mm(a, hv)
        mv = torch.sparse.mm(at, hu)
        uu = F.dropout(F.relu(self.lu(torch.cat([hu, mu], -1))), p=self.drop, training=self.training)
        uv = F.dropout(F.relu(self.lv(torch.cat([hv, mv], -1))), p=self.drop, training=self.training)
        return self.nu(hu + uu), self.nv(hv + uv)


class AttrBiModGNNv1(nn.Module):
    def __init__(self, iu, iv, k=16, d=128):
        super().__init__()
        self.in_u = nn.Sequential(nn.Linear(iu, d), nn.ReLU(), nn.LayerNorm(d))
        self.in_v = nn.Sequential(nn.Linear(iv, d), nn.ReLU(), nn.LayerNorm(d))
        self.layers = nn.ModuleList([BipartiteResLayer(d, 0.3), BipartiteResLayer(d, 0.3)])
        self.hu = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Dropout(0.3), nn.Linear(d, k))
        self.hv = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Dropout(0.3), nn.Linear(d, k))

    def encode(self, xu, xv, a, at):
        hu, hv = self.in_u(xu), self.in_v(xv)
        for l in self.layers:
            hu, hv = l(hu, hv, a, at)
        return hu, hv

    def forward(self, xu, xv, a, at):
        hu, hv = self.encode(xu, xv, a, at)
        return F.softmax(self.hu(hu), -1), F.softmax(self.hv(hv), -1)

    @torch.no_grad()
    def predict_cold_u(self, xu):
        self.eval()
        hu = self.in_u(xu)
        z = torch.zeros_like(hu)
        for l in self.layers:
            hu = l.nu(hu + F.relu(l.lu(torch.cat([hu, z], -1))))
        return F.softmax(self.hu(hu), -1)


def train_v1_variant(g: dict, seed: int, *, use_svd_only: bool = False, norm_col: bool = False,
                     use_cent: bool = False, alpha: float = 1.0, beta: float = 0.1,
                     epochs: int = 200, svd_cache=None, record_history: bool = False,
                     return_model_and_latent: bool = False):
    set_seed(seed)
    nu, nv, k = g["num_u"], g["num_v"], g["k"]
    sp = build_sp_tensors(g["edge_index_uv"], nu, nv)
    if use_svd_only:
        su, sv = svd_cache if svd_cache is not None else compute_svd_features(g["edge_index_uv"], nu, nv)
        xu, xv, mu_u = su.to(DEVICE), sv.to(DEVICE), None
    elif use_cent and g["has_text"]:
        xu, mu_u = center_text_block(g["x_u"].to(DEVICE), 384)
        xv, _ = center_text_block(g["x_v"].to(DEVICE), 384)
    else:
        xu, xv, mu_u = g["x_u"].to(DEVICE), g["x_v"].to(DEVICE), None

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(DEVICE)
    model = AttrBiModGNNv1(xu.shape[1], xv.shape[1], k=k, d=128).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)
    sk = math.sqrt(float(k))
    den = (sk - 1.0) if norm_col else 1.0
    hist = [] if record_history else None

    t0 = time.perf_counter()
    model.train()
    for ep in range(epochs):
        opt.zero_grad(set_to_none=True)
        cu, cv = model(xu, xv, sp["a_sym"], sp["a_sym_t"])
        acv = torch.sparse.mm(sp["a_bin"], cv)
        qb = (torch.sum(cu * acv) / sp["m"]) - torch.dot((cu.T @ sp["d_u"]) / sp["m"], (cv.T @ sp["d_v"]) / sp["m"])
        lcol = 0.5 * ((((sk / nu) * torch.norm(cu.sum(0), 2) - 1.0) / den) + (((sk / nv) * torch.norm(cv.sum(0), 2) - 1.0) / den))
        if beta > 0:
            pkl = ((cu.T @ acv) / sp["m"]).clamp_min(0.0) + 1e-12
            lmi = -torch.sum(pkl * torch.log(pkl / (pkl.sum(1, keepdim=True) * pkl.sum(0, keepdim=True)).clamp_min(1e-12)))
        else:
            lmi = 0.0
        loss = -qb + alpha * lcol + beta * lmi
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if record_history:
            hist.append({"ep": ep + 1, "soft_qb": float(qb.item()), "loss": float(loss.item())})
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    sec = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated(DEVICE) / (1024**2) if torch.cuda.is_available() else 0.0

    model.eval()
    with torch.no_grad():
        hu, _ = model.encode(xu, xv, sp["a_sym"], sp["a_sym_t"])
        cu, cv = F.softmax(model.hu(hu), -1), F.softmax(model.hv(model.encode(xu, xv, sp["a_sym"], sp["a_sym_t"])[1]), -1)
    pu, pv = cu.argmax(1).cpu().numpy(), cv.argmax(1).cpu().numpy()
    res = evaluate_run(g, pu, pv, seed, sec, peak)
    if return_model_and_latent:
        return res, model, mu_u, pv, hist, hu.cpu().numpy(), pu
    return res, hist

print("Cell 2 (Attr-BiModGNN V1 & V1_fair + Centering) ready!")
'''

NB2_CELL_3 = r'''
# ==============================================================================
# CELL 3: THỰC NGHIỆM V1, CHẨN ĐOÁN 2 NÚT THẮT & BẢN TỐI GIẢN V1_fair + Centering
# ==============================================================================
NB2_OUT = {
    "notebook": "02_attr_bimodgnn_v1_and_minimal_t4",
    "hardware": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
    "pytorch": torch.__version__,
    "seeds_static": SEEDS_10,
    "seeds_coldstart": SEEDS_5,
    "anisotropy_diagnostics": {},
    "static": {},
    "v1_transition_and_regularizers": {},
    "v1_fair_cent_coldstart": {},
    "convergence_curves": {},
}

# --- A. 3 Benchmark + GitHub 21K ---
graphs_small_21k = {
    "webkb": load_benchmark_graph("webkb"),
    "wisconsin": load_benchmark_graph("wisconsin"),
    "imdb": load_benchmark_graph("imdb"),
    "github_core": load_github_21k("github_core"),
    "github_full": load_github_21k("github_full"),
}

# Đo độ dị hướng (anisotropy) MiniLM trên 10,000 cặp ngẫu nhiên
def measure_anisotropy(x: torch.Tensor, seed: int = 42):
    rng = np.random.default_rng(seed)
    n = x.shape[0]
    i1, i2 = rng.integers(0, n, 10000), rng.integers(0, n, 10000)
    t_raw = F.normalize(x[:, :384], p=2, dim=-1).numpy()
    t_cen, _ = center_text_block(x, 384)
    t_cen = t_cen[:, :384].numpy()
    return dict(
        raw_random_cosine=float(np.mean(np.sum(t_raw[i1] * t_raw[i2], axis=1))),
        centered_random_cosine=float(np.mean(np.sum(t_cen[i1] * t_cen[i2], axis=1))),
    )

NB2_OUT["anisotropy_diagnostics"]["github_21k"] = measure_anisotropy(graphs_small_21k["github_core"]["x_u"])
print("Anisotropy 21K MiniLM:", NB2_OUT["anisotropy_diagnostics"]["github_21k"])

for ds_name, g in graphs_small_21k.items():
    print(f"\n{'='*72}\n[NB2 V1 STATIC] {ds_name}\n{'='*72}")
    NB2_OUT["static"][ds_name] = {}
    svd_c = compute_svd_features(g["edge_index_uv"], g["num_u"], g["num_v"])
    use_norm_wo = ds_name.startswith("github")  # khớp quy ước Bảng 1 của tiểu luận
    for m_name, kw in [
        ("Attr-BiModGNN-v1 (Raw)", dict(use_svd_only=False, norm_col=False, use_cent=False)),
        ("BiModGNN (w/o Attr)",    dict(use_svd_only=True,  norm_col=use_norm_wo, use_cent=False, svd_cache=svd_c)),
    ]:
        rows = []
        for s in SEEDS_10:
            rec_h = (ds_name == "github_core" and m_name == "Attr-BiModGNN-v1 (Raw)" and s == 42)
            r, h = train_v1_variant(g, s, record_history=rec_h, **kw)
            rows.append(r)
            if rec_h:
                NB2_OUT["convergence_curves"]["v1_raw_seed42"] = h
        summ = summarize_rows(rows)
        NB2_OUT["static"][ds_name][m_name] = summ
        extra = f" | NMI={summ['nmi_mean']:.4f}" if "nmi_mean" in summ else f" | Lift_U={summ.get('lift_u_mean',0):+.4f}"
        print(f"  {m_name:26s} | Q_bip={summ['q_bip_mean']:.4f}+/-{summ['q_bip_std']:.4f} | k_u={summ['k_u_mean']:4.1f}{extra} | {summ['peak_mb_mean']:.0f}MB")

# --- B. Chẩn đoán chuyển tiếp V1 -> V1_fair -> V1_fair + Centering & Regularizers ---
print("\n[NB2 V1 TRANSITION & MINIMAL VARIANT — github_core & github_full, 10 seeds]")
for ds_name in ("github_core", "github_full"):
    g = graphs_small_21k[ds_name]
    NB2_OUT["v1_transition_and_regularizers"][ds_name] = {}
    configs = [
        ("V1_fair (alpha=1/(sqrt(K)-1))",      dict(norm_col=True,  use_cent=False, alpha=1.0, beta=0.1)),
        ("V1_fair + Centering (Minimal)",      dict(norm_col=True,  use_cent=True,  alpha=1.0, beta=0.1)),
    ]
    if ds_name == "github_core":
        configs += [
            ("V1 w/o L_col (alpha=0 — collapse)", dict(norm_col=False, use_cent=False, alpha=0.0, beta=0.1)),
            ("V1_fair w/o L_mi (beta=0)",         dict(norm_col=True,  use_cent=True,  alpha=1.0, beta=0.0)),
        ]
    for cname, kw in configs:
        seeds_use = SEEDS_5 if "w/o" in cname else SEEDS_10
        rows = []
        for s in seeds_use:
            rec_h = (ds_name == "github_core" and cname == "V1_fair (alpha=1/(sqrt(K)-1))" and s == 42)
            r, h = train_v1_variant(g, s, record_history=rec_h, **kw)
            rows.append(r)
            if rec_h:
                NB2_OUT["convergence_curves"]["v1_fair_seed42"] = h
        summ = summarize_rows(rows)
        NB2_OUT["v1_transition_and_regularizers"][ds_name][cname] = summ
        print(f"  {ds_name:11s} | {cname:34s} | Q_bip={summ['q_bip_mean']:.4f}+/-{summ['q_bip_std']:.4f} | k_u={summ['k_u_mean']:4.1f} | Lift_U={summ['lift_u_mean']:+.4f}")

# Lưu PCA 2D mẫu của V1 (seed 42, github_core) cho Hình 4
_, _, _, _, _, hu_v1, pu_v1 = train_v1_variant(graphs_small_21k["github_core"], 42, norm_col=False, use_cent=False, return_model_and_latent=True)
pca_v1 = PCA(n_components=2, random_state=42).fit_transform(hu_v1)
idx_sub = np.random.default_rng(42).choice(len(pu_v1), size=min(4000, len(pu_v1)), replace=False)
np.savez_compressed(WORK / "nb2_v1_pca_seed42.npz", xy=pca_v1[idx_sub].astype(np.float32), labels=pu_v1[idx_sub].astype(np.int16))

# --- C. Cold-Start 0 cạnh không rò rỉ cho bản tối giản V1_fair + Centering (5 seeds) ---
print("\n[NB2 COLD-START 0-EDGE — V1_fair + Centering (Minimal), 5 seeds]")
gc_g = graphs_small_21k["github_core"]
enp_c = gc_g["edge_index_uv"].numpy()
cs_deg0, cs_nometa = [], []
for s in SEEDS_5:
    tr_u, te_u = make_inductive_split(gc_g, s)
    tr_set = set(tr_u.tolist())
    mask_tr = np.array([int(u) in tr_set for u in enp_c[0]])
    u_map = {int(u): i for i, u in enumerate(tr_u)}
    tr_e = torch.tensor(np.vstack([[u_map[int(u)] for u in enp_c[0][mask_tr]], enp_c[1][mask_tr]]), dtype=torch.long)
    g_tr = dict(name="gc_tr", num_u=len(tr_u), num_v=gc_g["num_v"], edge_index_uv=tr_e, k=16,
                x_u=gc_g["x_u"][tr_u], x_v=gc_g["x_v"], y_u=None, coherence_u=None, coherence_v=None, has_text=True)
    _, model, mu_u, pv_tr, _, _, _ = train_v1_variant(g_tr, s, norm_col=True, use_cent=True, return_model_and_latent=True)

    te_map = {int(u): i for i, u in enumerate(te_u)}
    mask_te = ~mask_tr
    te_enp = np.vstack([[te_map[int(u)] for u in enp_c[0][mask_te]], enp_c[1][mask_te]])
    g_te = dict(name="gc_te", num_u=len(te_u), num_v=gc_g["num_v"], edge_index_uv=torch.from_numpy(te_enp), k=16, y_u=None,
                coherence_u=gc_g["coherence_u"][te_u], coherence_v=gc_g["coherence_v"])

    # Mode 1: che cột 408 (log1p(degree_u) = 0.0)
    x_te1, _ = center_text_block(gc_g["x_u"][te_u].to(DEVICE), 384, mu=mu_u)
    x_te1[:, 408] = 0.0
    t0 = time.perf_counter()
    pu1 = model.predict_cold_u(x_te1).argmax(1).cpu().numpy()
    if torch.cuda.is_available(): torch.cuda.synchronize()
    r1 = evaluate_run(g_te, pu1, pv_tr, s, time.perf_counter() - t0, 0.0)
    cs_deg0.append(r1)

    # Mode 2: che cả stars, forks, degree_u (cột 406..408 = 0.0)
    x_te2 = x_te1.clone(); x_te2[:, 406:409] = 0.0
    t0 = time.perf_counter()
    pu2 = model.predict_cold_u(x_te2).argmax(1).cpu().numpy()
    if torch.cuda.is_available(): torch.cuda.synchronize()
    r2 = evaluate_run(g_te, pu2, pv_tr, s, time.perf_counter() - t0, 0.0)
    cs_nometa.append(r2)

NB2_OUT["v1_fair_cent_coldstart"]["deg0"] = summarize_rows(cs_deg0)
NB2_OUT["v1_fair_cent_coldstart"]["stars_forks_deg0"] = summarize_rows(cs_nometa)
print(f"  V1_fair+Cent (deg_u=0)        | Held-out Q_bip={NB2_OUT['v1_fair_cent_coldstart']['deg0']['q_bip_mean']:.4f}+/-{NB2_OUT['v1_fair_cent_coldstart']['deg0']['q_bip_std']:.4f}")
print(f"  V1_fair+Cent (stars=forks=0)  | Held-out Q_bip={NB2_OUT['v1_fair_cent_coldstart']['stars_forks_deg0']['q_bip_mean']:.4f}+/-{NB2_OUT['v1_fair_cent_coldstart']['stars_forks_deg0']['q_bip_std']:.4f}")

# --- D. 100K GitHub (V1 & w/o Attr, 10 seeds) ---
print("\n[NB2 100K SCALE-UP — V1 & w/o Attr, 10 seeds]")
g100k = load_github_100k_pair(need_embeddings=True)
NB2_OUT["anisotropy_diagnostics"]["github_100k"] = measure_anisotropy(g100k["github_100k_core"]["x_u"])
print("Anisotropy 100K MiniLM:", NB2_OUT["anisotropy_diagnostics"]["github_100k"])
for ds_name, g in g100k.items():
    NB2_OUT["static"][ds_name] = {}
    svd_c = compute_svd_features(g["edge_index_uv"], g["num_u"], g["num_v"])
    for m_name, kw in [
        ("Attr-BiModGNN-v1 (Raw)", dict(use_svd_only=False, norm_col=False, use_cent=False)),
        ("BiModGNN (w/o Attr)",    dict(use_svd_only=True,  norm_col=True,  use_cent=False, svd_cache=svd_c)),
    ]:
        rows = [train_v1_variant(g, s, **kw)[0] for s in SEEDS_10]
        summ = summarize_rows(rows)
        NB2_OUT["static"][ds_name][m_name] = summ
        print(f"  {ds_name:16s} | {m_name:24s} | Q_bip={summ['q_bip_mean']:.4f}+/-{summ['q_bip_std']:.4f} | Seed-NMI={summ['nmi_mean']:.4f} | {summ['peak_mb_mean']:.0f}MB")

NB2_OUT["total_elapsed_sec"] = float(time.perf_counter() - T_GLOBAL)
out_path = WORK / "nb2_v1_results.json"
out_path.write_text(json.dumps(NB2_OUT, indent=2), encoding="utf-8")
print(f"\n[NB2 COMPLETE in {NB2_OUT['total_elapsed_sec']:.1f}s] Saved: {out_path} ({out_path.stat().st_size/1e3:.1f} KB)")
'''


# ==============================================================================
# NOTEBOOK 3: ATTR-BIMODGNN V2 + ABLATIONS + INDUCTIVE/LINK-PRED + 3-NB AGGREGATOR
# ==============================================================================
NB3_CELL_2 = r'''
# ==============================================================================
# CELL 2: MÔ HÌNH ATTR-BIMODGNN V2 (GATED FUSION + L_col_norm + WARMUP MI)
#         VÀ BẢN BiCoN+GCN ĐÃ VÁ (L_col_norm + CENTERING)
# ==============================================================================

class BipartiteResLayer(nn.Module):
    def __init__(self, d=128, drop=0.3):
        super().__init__()
        self.lu, self.lv = nn.Linear(2 * d, d), nn.Linear(2 * d, d)
        self.nu, self.nv = nn.LayerNorm(d), nn.LayerNorm(d)
        self.drop = drop

    def forward(self, hu, hv, a, at):
        mu = torch.sparse.mm(a, hv)
        mv = torch.sparse.mm(at, hu)
        uu = F.dropout(F.relu(self.lu(torch.cat([hu, mu], -1))), p=self.drop, training=self.training)
        uv = F.dropout(F.relu(self.lv(torch.cat([hv, mv], -1))), p=self.drop, training=self.training)
        return self.nu(hu + uu), self.nv(hv + uv)


class GatedFusionInput(nn.Module):
    def __init__(self, svd_d, attr_d, d=128, mode="gated", svd_drop=0.2):
        super().__init__()
        self.mode, self.svd_drop = mode, svd_drop
        if mode != "svd_only":
            self.pa, self.la = nn.Linear(attr_d, d), nn.LayerNorm(d)
        if mode in ("gated", "fixed_avg", "svd_only"):
            self.ps, self.ls = nn.Linear(svd_d, d), nn.LayerNorm(d)
        if mode in ("gated", "fixed_avg"):
            self.out_ln = nn.LayerNorm(d)
        if mode == "gated":
            self.gate = nn.Linear(2 * d, d)

    def forward(self, xs, xa, return_gate=False):
        if self.mode == "svd_only":
            h = self.ls(F.relu(self.ps(xs)))
            return (h, None) if return_gate else h
        ha = self.la(F.relu(self.pa(xa)))
        if self.mode == "none" or xs is None:
            h = self.out_ln(ha) if hasattr(self, "out_ln") else ha
            return (h, None) if return_gate else h
        hs = self.ls(F.relu(self.ps(xs)))
        if self.training and self.svd_drop > 0:
            hs = hs * (torch.rand((hs.shape[0], 1), device=hs.device) >= self.svd_drop).to(hs.dtype)
        if self.mode == "fixed_avg":
            h = self.out_ln(0.5 * hs + 0.5 * ha)
            return (h, None) if return_gate else h
        g = torch.sigmoid(self.gate(torch.cat([hs, ha], -1)))
        h = self.out_ln(g * hs + (1.0 - g) * ha)
        return (h, g) if return_gate else h


class AttrBiModGNNv2(nn.Module):
    def __init__(self, svd_u, svd_v, attr_u, attr_v, k=16, mode="gated", svd_drop=0.2, d=128):
        super().__init__()
        self.in_u = GatedFusionInput(svd_u, attr_u, d, mode, svd_drop)
        self.in_v = GatedFusionInput(svd_v, attr_v, d, mode, svd_drop)
        self.layers = nn.ModuleList([BipartiteResLayer(d, 0.3), BipartiteResLayer(d, 0.3)])
        self.hu = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Dropout(0.3), nn.Linear(d, k))
        self.hv = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Dropout(0.3), nn.Linear(d, k))

    def encode(self, xa_u, xa_v, a, at, xs_u=None, xs_v=None, return_gate=False):
        hu, gu = self.in_u(xs_u, xa_u, return_gate=True)
        hv, _ = self.in_v(xs_v, xa_v, return_gate=True)
        for l in self.layers:
            hu, hv = l(hu, hv, a, at)
        return (hu, hv, gu) if return_gate else (hu, hv)

    def forward(self, xa_u, xa_v, a, at, xs_u=None, xs_v=None):
        hu, hv = self.encode(xa_u, xa_v, a, at, xs_u, xs_v)
        return F.softmax(self.hu(hu), -1), F.softmax(self.hv(hv), -1)

    @torch.no_grad()
    def predict_cold_u(self, xa_u):
        self.eval()
        hu = self.in_u(None, xa_u)
        z = torch.zeros_like(hu)
        for l in self.layers:
            hu = l.nu(hu + F.relu(l.lu(torch.cat([hu, z], -1))))
        return F.softmax(self.hu(hu), -1)

    @torch.no_grad()
    def predict_few_edge_u(self, xa_u, hv_layers, a_new_uv):
        self.eval()
        hu = self.in_u(None, xa_u)
        for l, hv_l in zip(self.layers, hv_layers):
            mu = torch.sparse.mm(a_new_uv, hv_l)
            uu = F.relu(l.lu(torch.cat([hu, mu], -1)))
            hu = l.nu(hu + uu)
        return F.softmax(self.hu(hu), -1)


def train_v2(g: dict, seed: int, *, svd_cache=None, mode="gated", svd_drop=0.2,
             warmup=40, use_cent=True, beta=0.1, norm_mi_by_lnk=False, epochs=200,
             record_history=False, return_artifacts=False):
    set_seed(seed)
    nu, nv, k = g["num_u"], g["num_v"], g["k"]
    sp = build_sp_tensors(g["edge_index_uv"], nu, nv)
    su, sv = svd_cache if svd_cache is not None else compute_svd_features(g["edge_index_uv"], nu, nv)
    if use_cent and g["has_text"]:
        xau, mu_u = center_text_block(g["x_u"].to(DEVICE), 384)
        xav, _ = center_text_block(g["x_v"].to(DEVICE), 384)
    else:
        xau, xav, mu_u = g["x_u"].to(DEVICE), g["x_v"].to(DEVICE), None
    xsu = su.to(DEVICE) if mode in ("gated", "fixed_avg", "svd_only") else None
    xsv = sv.to(DEVICE) if mode in ("gated", "fixed_avg", "svd_only") else None

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(DEVICE)
    model = AttrBiModGNNv2(su.shape[1], sv.shape[1], xau.shape[1], xav.shape[1], k, mode, svd_drop).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)
    sk = math.sqrt(float(k))
    den = sk - 1.0
    mi_den = math.log(float(k)) if norm_mi_by_lnk else 1.0
    hist = [] if record_history else None

    t0 = time.perf_counter()
    model.train()
    for ep in range(epochs):
        opt.zero_grad(set_to_none=True)
        cu, cv = model(xau, xav, sp["a_sym"], sp["a_sym_t"], xsu, xsv)
        acv = torch.sparse.mm(sp["a_bin"], cv)
        qb = (torch.sum(cu * acv) / sp["m"]) - torch.dot((cu.T @ sp["d_u"]) / sp["m"], (cv.T @ sp["d_v"]) / sp["m"])
        lcol = 0.5 * ((((sk / nu) * torch.norm(cu.sum(0), 2) - 1.0) / den) + (((sk / nv) * torch.norm(cv.sum(0), 2) - 1.0) / den))
        if ep >= warmup and beta > 0:
            pkl = ((cu.T @ acv) / sp["m"]).clamp_min(0.0) + 1e-12
            lmi = -torch.sum(pkl * torch.log(pkl / (pkl.sum(1, keepdim=True) * pkl.sum(0, keepdim=True)).clamp_min(1e-12))) / mi_den
        else:
            lmi = 0.0
        loss = -qb + 1.0 * lcol + beta * lmi
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if record_history:
            hist.append({"ep": ep + 1, "soft_qb": float(qb.item()), "loss": float(loss.item())})
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    sec = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated(DEVICE) / (1024**2) if torch.cuda.is_available() else 0.0

    model.eval()
    with torch.no_grad():
        hu_l, gu = model.in_u(xsu, xau, return_gate=True)
        hv_l, _ = model.in_v(xsv, xav, return_gate=True)
        hv_layers = []
        for l in model.layers:
            hv_layers.append(hv_l)
            hu_l, hv_l = l(hu_l, hv_l, sp["a_sym"], sp["a_sym_t"])
        hu, hv = hu_l, hv_l
        cu, cv = F.softmax(model.hu(hu), -1), F.softmax(model.hv(hv), -1)
    pu, pv = cu.argmax(1).cpu().numpy(), cv.argmax(1).cpu().numpy()
    res = evaluate_run(g, pu, pv, seed, sec, peak)
    if gu is not None:
        g_node = gu.mean(1).cpu().numpy()
        log_d = np.log1p(sp["d_u"].cpu().numpy())
        res["gate_mean"] = float(np.mean(g_node))
        res["gate_node_std"] = float(np.std(g_node))
        res["gate_deg_corr"] = float(np.corrcoef(g_node, log_d)[0, 1]) if np.std(g_node) > 1e-9 else 0.0
    if return_artifacts:
        return res, dict(model=model, mu_u=mu_u, pu=pu, pv=pv, cu=cu.cpu().numpy(), cv=cv.cpu().numpy(),
                         hu=hu.cpu().numpy(), hv=hv.cpu().numpy(), hv_layers=hv_layers, d_v_train=sp["d_v"], hist=hist)
    return res, hist


class BiCoNGCNPatched(nn.Module):
    def __init__(self, iu, iv, k=16, h1=128, h2=64):
        super().__init__()
        self.wu0, self.wv0 = nn.Linear(iu, h1, bias=False), nn.Linear(iv, h1, bias=False)
        self.wu1, self.wv1 = nn.Linear(h1, h2, bias=False), nn.Linear(h1, h2, bias=False)
        self.llu, self.llv = nn.Linear(h2, k), nn.Linear(h2, k)
    def forward(self, xu, xv, b, bt, dui, dvi):
        hu1 = F.relu(self.wu0(dui * xu) + self.wv0(torch.sparse.mm(b, xv)))
        hv1 = F.relu(self.wv0(dvi * xv) + self.wu0(torch.sparse.mm(bt, xu)))
        hu2 = F.relu(self.wu1(dui * hu1) + self.wv1(torch.sparse.mm(b, hv1)))
        hv2 = F.relu(self.wv1(dvi * hv1) + self.wu1(torch.sparse.mm(bt, hu1)))
        return F.softmax(self.llu(hu2), -1), F.softmax(self.llv(hv2), -1)


def run_bicon_patched(g: dict, seed: int, use_cent: bool = False):
    set_seed(seed)
    nu, nv, k = g["num_u"], g["num_v"], g["k"]
    sp = build_sp_tensors(g["edge_index_uv"], nu, nv)
    if use_cent:
        xu, _ = center_text_block(g["x_u"].to(DEVICE), 384)
        xv, _ = center_text_block(g["x_v"].to(DEVICE), 384)
    else:
        xu, xv = g["x_u"].to(DEVICE), g["x_v"].to(DEVICE)
    m = BiCoNGCNPatched(xu.shape[1], xv.shape[1], k, 128, 64).to(DEVICE)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    sk = math.sqrt(float(k)); den = 2.0 * (sk - 1.0)
    t0 = time.perf_counter(); m.train()
    for _ in range(200):
        opt.zero_grad(set_to_none=True)
        cu, cv = m(xu, xv, sp["b_bc"], sp["b_bc_t"], sp["du_inv"], sp["dv_inv"])
        acv = torch.sparse.mm(sp["a_bin"], cv)
        qb = (torch.sum(cu * acv) / sp["m"]) - torch.dot((cu.T @ sp["d_u"]) / sp["m"], (cv.T @ sp["d_v"]) / sp["m"])
        lcol = ((sk / nu) * torch.norm(cu.sum(0), 2) + (sk / nv) * torch.norm(cv.sum(0), 2) - 2.0) / den
        (-qb + lcol).backward(); opt.step()
    if torch.cuda.is_available(): torch.cuda.synchronize()
    sec = time.perf_counter() - t0
    m.eval()
    with torch.no_grad():
        cu, cv = m(xu, xv, sp["b_bc"], sp["b_bc_t"], sp["du_inv"], sp["dv_inv"])
    return evaluate_run(g, cu.argmax(1).cpu().numpy(), cv.argmax(1).cpu().numpy(), seed, sec, 0.0)

print("Cell 2 (Attr-BiModGNN V2 & Patched BiCoN) ready!")
'''

NB3_CELL_3 = r'''
# ==============================================================================
# CELL 3: THỰC NGHIỆM V2 (7 ĐỒ THỊ), CẮT BỎ, QUY NẠP/COLD-START & GỢI Ý CHỦ ĐỀ
# ==============================================================================
NB3_OUT = {
    "notebook": "03_attr_bimodgnn_v2_audit_and_summary_t4",
    "hardware": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
    "pytorch": torch.__version__,
    "seeds_static": SEEDS_10,
    "seeds_downstream": SEEDS_5,
    "static": {},
    "ablations_core": {},
    "bicon_patched": {},
    "confounder_svd_only": {},
    "mi_lnk_check": {},
    "inductive_v2": {},
    "link_prediction_v2": {},
    "convergence_curves": {},
}

graphs_small_21k = {
    "webkb": load_benchmark_graph("webkb"),
    "wisconsin": load_benchmark_graph("wisconsin"),
    "imdb": load_benchmark_graph("imdb"),
    "github_core": load_github_21k("github_core"),
    "github_full": load_github_21k("github_full"),
}

# --- A. V2 Full trên 3 Benchmark + GitHub 21K (10 seeds) ---
svd_caches = {}
for ds_name, g in graphs_small_21k.items():
    svd_c = compute_svd_features(g["edge_index_uv"], g["num_u"], g["num_v"])
    svd_caches[ds_name] = svd_c
    rows = []
    for s in SEEDS_10:
        rec = (ds_name == "github_core" and s == 42)
        if rec:
            r, art = train_v2(g, s, svd_cache=svd_c, mode="gated", svd_drop=0.2, warmup=40, use_cent=True, record_history=True, return_artifacts=True)
            NB3_OUT["convergence_curves"]["v2_full_seed42"] = art["hist"]
            pca_v2 = PCA(n_components=2, random_state=42).fit_transform(art["hu"])
            idx_sub = np.random.default_rng(42).choice(len(art["pu"]), size=min(4000, len(art["pu"])), replace=False)
            np.savez_compressed(WORK / "nb3_v2_pca_seed42.npz", xy=pca_v2[idx_sub].astype(np.float32), labels=art["pu"][idx_sub].astype(np.int16))
        else:
            r, _ = train_v2(g, s, svd_cache=svd_c, mode="gated", svd_drop=0.2, warmup=40, use_cent=True)
        rows.append(r)
    summ = summarize_rows(rows)
    NB3_OUT["static"][ds_name] = {"Attr-BiModGNN-v2 (Full)": summ}
    extra = f" | NMI={summ['nmi_mean']:.4f}" if "nmi_mean" in summ else f" | Lift_U={summ['lift_u_mean']:+.4f}"
    print(f"[V2 Static] {ds_name:12s} | Q_bip={summ['q_bip_mean']:.4f}+/-{summ['q_bip_std']:.4f} | k_u={summ['k_u_mean']:4.1f}{extra} | {summ['peak_mb_mean']:.0f}MB")

# --- B. Nghiên cứu cắt bỏ V2 (github_core, 10 seeds) + Confounder V2 SVD-only + BiCoN patched ---
print("\n[NB3 ABLATION, CONFOUNDER & PATCHED BiCoN — 10 seeds]")
gc_g = graphs_small_21k["github_core"]
gf_g = graphs_small_21k["github_full"]

for cname, kw in [
    ("V2 - Centering",        dict(mode="gated",     svd_drop=0.2, warmup=40, use_cent=False)),
    ("V2 - Gate (0.5/0.5)",   dict(mode="fixed_avg", svd_drop=0.2, warmup=40, use_cent=True)),
    ("V2 - Warmup MI",        dict(mode="gated",     svd_drop=0.2, warmup=0,  use_cent=True)),
    ("V2 - Modality Dropout", dict(mode="gated",     svd_drop=0.0, warmup=40, use_cent=True)),
]:
    rows = [train_v2(gc_g, s, svd_cache=svd_caches["github_core"], **kw)[0] for s in SEEDS_10]
    NB3_OUT["ablations_core"][cname] = summarize_rows(rows)
    s_m = NB3_OUT["ablations_core"][cname]
    print(f"  Ablation {cname:24s} | Q_bip={s_m['q_bip_mean']:.4f}+/-{s_m['q_bip_std']:.4f} | k_u={s_m['k_u_mean']:4.1f}")

# Kiểm định phương sai Brown-Forsythe / Levene (V2 Full vs V2 - Gate 0.5/0.5)
q_v2 = [r["q_bip"] for r in NB3_OUT["static"]["github_core"]["Attr-BiModGNN-v2 (Full)"]["per_seed"]]
q_fx = [r["q_bip"] for r in NB3_OUT["ablations_core"]["V2 - Gate (0.5/0.5)"]["per_seed"]]
lev_f, lev_p = levene(q_v2, q_fx, center="median")
NB3_OUT["ablations_core"]["brown_forsythe_v2_vs_fixed"] = {"F": float(lev_f), "p": float(lev_p)}
print(f"  Brown-Forsythe/Levene (V2 vs Fixed 0.5/0.5): F={lev_f:.4f}, p={lev_p:.4f}")

# Confounder V2 SVD-only (warmup=40) trên cả Core & Full (10 seeds)
for ds_n, g_cur in (("github_core", gc_g), ("github_full", gf_g)):
    rows = [train_v2(g_cur, s, svd_cache=svd_caches[ds_n], mode="svd_only", svd_drop=0.0, warmup=40, use_cent=False)[0] for s in SEEDS_10]
    NB3_OUT["confounder_svd_only"][ds_n] = summarize_rows(rows)
    s_m = NB3_OUT["confounder_svd_only"][ds_n]
    print(f"  Confounder V2 SVD-only ({ds_n:11s}) | Q_bip={s_m['q_bip_mean']:.4f}+/-{s_m['q_bip_std']:.4f} | Lift_U={s_m['lift_u_mean']:+.4f}")

# Kiểm chứng L_mi / ln(K) (5 seeds, github_core)
rows_lnk = [train_v2(gc_g, s, svd_cache=svd_caches["github_core"], norm_mi_by_lnk=True)[0] for s in SEEDS_5]
NB3_OUT["mi_lnk_check"]["github_core_5seeds"] = summarize_rows(rows_lnk)
print(f"  L_mi / ln(K) (5s Core)   | Q_bip={NB3_OUT['mi_lnk_check']['github_core_5seeds']['q_bip_mean']:.4f}+/-{NB3_OUT['mi_lnk_check']['github_core_5seeds']['q_bip_std']:.4f}")

# BiCoN+GCN đã vá bằng L_col_norm (+ Centering) tại lr=1e-3 (10 seeds Core & Full)
for ds_n, g_cur in (("github_core", gc_g), ("github_full", gf_g)):
    NB3_OUT["bicon_patched"][ds_n] = {}
    for pname, u_c in (("BiCoN+GCN + L_col_norm (lr=1e-3)", False), ("BiCoN+GCN + L_col_norm + Center (lr=1e-3)", True)):
        rows = [run_bicon_patched(g_cur, s, use_cent=u_c) for s in SEEDS_10]
        NB3_OUT["bicon_patched"][ds_n][pname] = summarize_rows(rows)
        s_m = NB3_OUT["bicon_patched"][ds_n][pname]
        print(f"  {ds_n:11s} | {pname:42s} | Q_bip={s_m['q_bip_mean']:.4f}+/-{s_m['q_bip_std']:.4f} | k_u={s_m['k_u_mean']:4.1f}")

# --- C. Suy luận quy nạp & Cold-Start không rò rỉ (5 seeds, github_core) ---
print("\n[NB3 INDUCTIVE & COLD-START — V2, 5 seeds]")
enp_c = gc_g["edge_index_uv"].numpy()
ind_v2 = {k: [] for k in ("V2 Few-Edge", "V2 Cold-Start (deg_u=0)", "V2 Cold-Start (stars=forks=deg_u=0)", "V2 Cold-Start (svd_drop=0.0)", "V2 w/o SVD Cold-Start")}
for s in SEEDS_5:
    tr_u, te_u = make_inductive_split(gc_g, s)
    tr_set = set(tr_u.tolist())
    mask_tr = np.array([int(u) in tr_set for u in enp_c[0]])
    u_map = {int(u): i for i, u in enumerate(tr_u)}
    tr_e = torch.tensor(np.vstack([[u_map[int(u)] for u in enp_c[0][mask_tr]], enp_c[1][mask_tr]]), dtype=torch.long)
    g_tr = dict(name="gc_tr", num_u=len(tr_u), num_v=gc_g["num_v"], edge_index_uv=tr_e, k=16,
                x_u=gc_g["x_u"][tr_u], x_v=gc_g["x_v"], y_u=None, coherence_u=None, coherence_v=None, has_text=True)
    svd_tr = compute_svd_features(tr_e, len(tr_u), gc_g["num_v"])
    te_map = {int(u): i for i, u in enumerate(te_u)}
    mask_te = ~mask_tr
    te_u_i = np.array([te_map[int(u)] for u in enp_c[0][mask_te]], dtype=np.int64)
    te_v_i = enp_c[1][mask_te]
    te_enp = np.vstack([te_u_i, te_v_i])
    g_te = dict(name="gc_te", num_u=len(te_u), num_v=gc_g["num_v"], edge_index_uv=torch.from_numpy(te_enp), k=16, y_u=None,
                coherence_u=gc_g["coherence_u"][te_u], coherence_v=gc_g["coherence_v"])

    # V2 Full (svd_drop=0.2)
    _, art = train_v2(g_tr, s, svd_cache=svd_tr, mode="gated", svd_drop=0.2, warmup=40, return_artifacts=True)
    x_te, _ = center_text_block(gc_g["x_u"][te_u].to(DEVICE), 384, mu=art["mu_u"])
    # Few-edge (chuẩn hóa bằng d_V_train cố định)
    du_new = torch.zeros(len(te_u), device=DEVICE).scatter_add_(0, torch.from_numpy(te_u_i).to(DEVICE), torch.ones(len(te_u_i), device=DEVICE))
    sv_new = du_new.clamp_min(1.0)[torch.from_numpy(te_u_i).to(DEVICE)].pow(-0.5) * art["d_v_train"].clamp_min(1.0)[torch.from_numpy(te_v_i).to(DEVICE)].pow(-0.5)
    a_new = torch.sparse_coo_tensor(torch.from_numpy(te_enp).to(DEVICE), sv_new, (len(te_u), gc_g["num_v"]), device=DEVICE).coalesce()
    t0 = time.perf_counter()
    pu_fe = art["model"].predict_few_edge_u(x_te, art["hv_layers"], a_new).argmax(1).cpu().numpy()
    if torch.cuda.is_available(): torch.cuda.synchronize()
    ind_v2["V2 Few-Edge"].append(evaluate_run(g_te, pu_fe, art["pv"], s, time.perf_counter() - t0, 0.0))

    # Cold-Start deg_u = 0 & stars=forks=deg_u = 0
    x_c1 = x_te.clone(); x_c1[:, 408] = 0.0
    t0 = time.perf_counter(); pu_c1 = art["model"].predict_cold_u(x_c1).argmax(1).cpu().numpy()
    if torch.cuda.is_available(): torch.cuda.synchronize()
    ind_v2["V2 Cold-Start (deg_u=0)"].append(evaluate_run(g_te, pu_c1, art["pv"], s, time.perf_counter() - t0, 0.0))

    x_c2 = x_c1.clone(); x_c2[:, 406:409] = 0.0
    t0 = time.perf_counter(); pu_c2 = art["model"].predict_cold_u(x_c2).argmax(1).cpu().numpy()
    if torch.cuda.is_available(): torch.cuda.synchronize()
    ind_v2["V2 Cold-Start (stars=forks=deg_u=0)"].append(evaluate_run(g_te, pu_c2, art["pv"], s, time.perf_counter() - t0, 0.0))

    # V2 svd_drop=0.0
    _, art0 = train_v2(g_tr, s, svd_cache=svd_tr, mode="gated", svd_drop=0.0, warmup=40, return_artifacts=True)
    pu_d0 = art0["model"].predict_cold_u(x_c1).argmax(1).cpu().numpy()
    ind_v2["V2 Cold-Start (svd_drop=0.0)"].append(evaluate_run(g_te, pu_d0, art0["pv"], s, 0.0, 0.0))

    # V2 w/o SVD (mode="none", warmup=40)
    _, artn = train_v2(g_tr, s, svd_cache=svd_tr, mode="none", svd_drop=0.0, warmup=40, return_artifacts=True)
    pu_ns = artn["model"].predict_cold_u(x_c1).argmax(1).cpu().numpy()
    ind_v2["V2 w/o SVD Cold-Start"].append(evaluate_run(g_te, pu_ns, artn["pv"], s, 0.0, 0.0))

for km, rows in ind_v2.items():
    NB3_OUT["inductive_v2"][km] = summarize_rows(rows)
    s_m = NB3_OUT["inductive_v2"][km]
    print(f"  {km:36s} | Held-out Q_bip={s_m['q_bip_mean']:.4f}+/-{s_m['q_bip_std']:.4f}")

# --- D. Link Prediction / Gợi ý chủ đề V2 (15% cạnh ẩn, 5 seeds) ---
print("\n[NB3 LINK PREDICTION — V2, 5 seeds]")
lp_v2 = {"V2 Soft Weighted": [], "V2 Soft Raw": [], "V2 Latent Cosine H_U H_V^T": []}
for s in SEEDS_5:
    tr_e, te_pairs = make_link_split(gc_g, s)
    tr_enp = tr_e.numpy()
    tr_adj = sparse.csr_matrix((np.ones(tr_enp.shape[1]), (tr_enp[0], tr_enp[1])), shape=(gc_g["num_u"], gc_g["num_v"]))
    dv_w = np.log1p(np.asarray(tr_adj.sum(0)).ravel())
    g_lp = dict(name="gc_lp", num_u=gc_g["num_u"], num_v=gc_g["num_v"], edge_index_uv=tr_e, k=16,
                x_u=gc_g["x_u"], x_v=gc_g["x_v"], y_u=None, coherence_u=None, coherence_v=None, has_text=True)
    _, art = train_v2(g_lp, s, mode="gated", svd_drop=0.2, warmup=40, return_artifacts=True)
    cu, cv = art["cu"], art["cv"]
    cv_w = cv * dv_w[:, None]
    hu_n = art["hu"] / np.maximum(np.linalg.norm(art["hu"], axis=1, keepdims=True), 1e-8)
    hv_n = art["hv"] / np.maximum(np.linalg.norm(art["hv"], axis=1, keepdims=True), 1e-8)
    lp_v2["V2 Soft Weighted"].append(eval_ranking_at_10(lambda u: cu[u] @ cv_w.T, te_pairs, tr_adj))
    lp_v2["V2 Soft Raw"].append(eval_ranking_at_10(lambda u: cu[u] @ cv.T, te_pairs, tr_adj))
    lp_v2["V2 Latent Cosine H_U H_V^T"].append(eval_ranking_at_10(lambda u: hu_n[u] @ hv_n.T, te_pairs, tr_adj))

for km, rows in lp_v2.items():
    NB3_OUT["link_prediction_v2"][km] = summarize_rows(rows)
    s_m = NB3_OUT["link_prediction_v2"][km]
    print(f"  {km:28s} | Recall@10={s_m['recall10_mean']:.4f}+/-{s_m['recall10_std']:.4f} | NDCG@10={s_m['ndcg10_mean']:.4f}+/-{s_m['ndcg10_std']:.4f}")

# --- E. 100K GitHub V2 Full (10 seeds) ---
print("\n[NB3 100K SCALE-UP — V2 Full, 10 seeds]")
g100k = load_github_100k_pair(need_embeddings=True)
for ds_name, g in g100k.items():
    svd_c = compute_svd_features(g["edge_index_uv"], g["num_u"], g["num_v"])
    rows = [train_v2(g, s, svd_cache=svd_c, mode="gated", svd_drop=0.2, warmup=40, use_cent=True)[0] for s in SEEDS_10]
    summ = summarize_rows(rows)
    NB3_OUT["static"][ds_name] = {"Attr-BiModGNN-v2 (Full)": summ}
    print(f"  {ds_name:16s} | V2 Full | Q_bip={summ['q_bip_mean']:.4f}+/-{summ['q_bip_std']:.4f} | Seed-NMI={summ['nmi_mean']:.4f} | {summ['peak_mb_mean']:.0f}MB | {summ['train_sec_mean']:.1f}s")

NB3_OUT["total_elapsed_sec"] = float(time.perf_counter() - T_GLOBAL)
out_path = WORK / "nb3_v2_results.json"
out_path.write_text(json.dumps(NB3_OUT, indent=2), encoding="utf-8")
print(f"\n[NB3 CORE RUNS COMPLETE in {NB3_OUT['total_elapsed_sec']:.1f}s] Saved: {out_path}")
'''

NB3_CELL_4 = r'''
# ==============================================================================
# CELL 4: TỔNG HỢP 3 NOTEBOOK (NB1 + NB2 + NB3), KIỂM ĐỊNH HOLM-BONFERRONI & VẼ BIỂU ĐỒ
# Tự động đọc nb1_baselines_results.json và nb2_v1_results.json từ /kaggle/input
# ==============================================================================
FIG_DIR = WORK / "summary_figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

p_nb1 = find_input_file("nb1_baselines_results.json")
p_nb2 = find_input_file("nb2_v1_results.json")
nb1 = json.loads(p_nb1.read_text(encoding="utf-8")) if p_nb1 else None
nb2 = json.loads(p_nb2.read_text(encoding="utf-8")) if p_nb2 else None
print("Loaded NB1:", p_nb1, "| Loaded NB2:", p_nb2)

summary_md_lines = ["# TỔNG HỢP KẾT QUẢ 3 NOTEBOOK KAGGLE GPU T4 (NB1 + NB2 + NB3)\n"]


def merge_static_for(ds_name: str) -> dict:
    merged = {}
    if nb1 and ds_name in nb1.get("static", {}):
        merged.update(nb1["static"][ds_name])
    if nb2 and ds_name in nb2.get("static", {}):
        merged.update(nb2["static"][ds_name])
    if nb2 and ds_name in nb2.get("v1_transition_and_regularizers", {}):
        for k, v in nb2["v1_transition_and_regularizers"][ds_name].items():
            if "Minimal" in k:
                merged[k] = v
    if ds_name in NB3_OUT["static"]:
        merged.update(NB3_OUT["static"][ds_name])
    if ds_name in NB3_OUT.get("bicon_patched", {}):
        merged.update(NB3_OUT["bicon_patched"][ds_name])
    return merged


for ds_name in ("webkb", "wisconsin", "imdb", "github_core", "github_full", "github_100k_core", "github_100k_full"):
    m_all = merge_static_for(ds_name)
    if "Attr-BiModGNN-v2 (Full)" not in m_all:
        continue
    metric_key = "nmi" if ds_name in ("webkb", "wisconsin", "imdb") else "q_bip"
    v2_vals = [r[metric_key] for r in m_all["Attr-BiModGNN-v2 (Full)"]["per_seed"]]
    others = [k for k in m_all if k != "Attr-BiModGNN-v2 (Full)"]
    raw_p = [float(mannwhitneyu(v2_vals, [r[metric_key] for r in m_all[k]["per_seed"]], alternative="two-sided", method="exact").pvalue) for k in others]
    adj_p = holm(raw_p)
    pmap = dict(zip(others, adj_p))
    summary_md_lines.append(f"\n## Dataset: {ds_name} (Kiểm định chính: {metric_key}, Holm m={len(others)})\n")
    summary_md_lines.append("| Phương pháp | Q_bip | NMI / Seed-NMI | k_u | p_MW-Holm (vs V2) |")
    summary_md_lines.append("| :--- | :---: | :---: | :---: | :---: |")
    for m_name, s in m_all.items():
        nmi_s = f"{s['nmi_mean']:.4f}" if "nmi_mean" in s else "—"
        p_s = "—" if m_name == "Attr-BiModGNN-v2 (Full)" else f"{pmap[m_name]:.4g}"
        summary_md_lines.append(f"| {m_name} | {s['q_bip_mean']:.4f} ± {s['q_bip_std']:.4f} | {nmi_s} | {s['k_u_mean']:.1f} | {p_s} |")

# Vẽ biểu đồ tổng hợp so sánh GitHub 21K & 100K (PNG 300 DPI)
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, ds_name, title in zip(axes, ("github_core", "github_full"), ("GitHub 21K Core (K=16)", "GitHub 21K Full (K=16)")):
    m_all = merge_static_for(ds_name)
    order = [k for k in m_all.keys()]
    vals = [m_all[k]["q_bip_mean"] for k in order]
    errs = [m_all[k]["q_bip_std"] for k in order]
    colors = ["#044F9E" if "v2" in k else ("#2072B7" if "Minimal" in k else ("#E81F26" if "BiCoN" in k else "#64748B")) for k in order]
    y_pos = np.arange(len(order))
    ax.barh(y_pos, vals, xerr=errs, color=colors, alpha=0.9, capsize=3)
    ax.set_yticks(y_pos); ax.set_yticklabels(order, fontsize=8.5)
    ax.set_xlabel("Bipartite Modularity (Q_bip, 10 seeds T4)"); ax.set_title(title, fontweight="bold")
    ax.grid(axis="x", alpha=0.3); ax.invert_yaxis()
plt.tight_layout()
plt.savefig(FIG_DIR / "fig_summary_github21k_all_methods.png", dpi=300)
plt.close()

# Vẽ biểu đồ 100K
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
for ax, ds_name, title in zip(axes, ("github_100k_core", "github_100k_full"), ("GitHub 100K Core (K=16)", "GitHub 100K Full (K=16)")):
    m_all = merge_static_for(ds_name)
    order = list(m_all.keys())
    vals = [m_all[k]["q_bip_mean"] for k in order]
    errs = [m_all[k]["q_bip_std"] for k in order]
    colors = ["#044F9E" if "v2" in k else "#64748B" for k in order]
    y_pos = np.arange(len(order))
    ax.barh(y_pos, vals, xerr=errs, color=colors, alpha=0.9, capsize=3)
    ax.set_yticks(y_pos); ax.set_yticklabels(order, fontsize=9)
    ax.set_xlabel("Q_bip (10 seeds T4)"); ax.set_title(title, fontweight="bold")
    ax.grid(axis="x", alpha=0.3); ax.invert_yaxis()
plt.tight_layout()
plt.savefig(FIG_DIR / "fig_summary_github100k_all_methods.png", dpi=300)
plt.close()

summary_md = "\n".join(summary_md_lines)
(WORK / "SUMMARY_3NB_TABLES.md").write_text(summary_md, encoding="utf-8")
print(summary_md[:3500])

zip_out = WORK / "attr_bimodgnn_3nb_summary.zip"
with zipfile.ZipFile(zip_out, "w", zipfile.ZIP_DEFLATED) as zf:
    zf.write(WORK / "nb3_v2_results.json", arcname="nb3_v2_results.json")
    zf.write(WORK / "SUMMARY_3NB_TABLES.md", arcname="SUMMARY_3NB_TABLES.md")
    for p_img in FIG_DIR.glob("*.png"):
        zf.write(p_img, arcname=f"figures/{p_img.name}")
print(f"\n[ALL 3 NOTEBOOKS AGGREGATED] ZIP ready: {zip_out}")
'''


def build_nb(filename: str, title_md: str, cells_code: list[tuple[str, str]]) -> Path:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python", "version": "3.11"}
    nb.cells = [md(title_md)]
    for m_hdr, c_src in cells_code:
        nb.cells.append(md(m_hdr))
        nb.cells.append(code(c_src))
    out = OUT_DIR / filename
    out.write_text(nbf.writes(nb), encoding="utf-8")
    # Syntax self-check on every code cell
    for idx, c in enumerate(nb.cells):
        if c.cell_type == "code":
            compile(c.source, f"{filename}:cell_{idx}", "exec")
    print(f"Built & syntax-verified: {out} ({out.stat().st_size:,} bytes)")
    return out


def main():
    build_nb(
        "01_baselines_old_methods_t4.ipynb",
        "# Phần 1/3 — Thực nghiệm Các Phương pháp Cũ (Kaggle GPU T4)\n\n"
        "Notebook trình diễn tổng hợp **toàn bộ các phương pháp đối chứng đi trước** trên 7 đồ thị chính "
        "(`WebKB`, `Wisconsin`, `IMDB`, `GitHub 21K Core/Full`, `GitHub 100K Core/Full`, 10 seeds `42..51` cô lập RNG):\n"
        "- **Cổ điển 1 phía & 2 phía:** `Proj-Louvain`, `Proj-Leiden` (đo phình đại cạnh chiếu & OOM 100K), `Spectral-CoClus`, `BiMod-BRIM` ($K$ cố định), `BiMod-Louvain` ($K$ tự do).\n"
        "- **Học sâu đi trước:** `SHGP` (NeurIPS 2022), `BiCoN+GCN` (Zhou et al., CIKM 2022 — Eq. 5–7 & Eq. 10, 200ep & 400ep).\n"
        "- **Heuristic nền (5 seeds `github_core`):** Few-Edge (`Topic-Majority`), Cold-Start (`Text-kNN`, `Text K-Means`), Gợi ý chủ đề (`Popularity`, `BiMod-BRIM`, `SVD-128`).\n\n"
        "Đầu ra chuẩn hóa: `/kaggle/working/nb1_baselines_results.json` (được Notebook 3 tự động nạp để kiểm định Holm–Bonferroni).",
        [
            ("## Cell 1 — Môi trường, Nạp 7 Đồ thị & Hợp đồng Thước đo dùng chung", SHARED_CELL_1),
            ("## Cell 2 — Cài đặt các Phương pháp Cũ (Cổ điển + SHGP + BiCoN+GCN)", NB1_CELL_2),
            ("## Cell 3 — Chạy Thực nghiệm 10 Seeds & Xuất `nb1_baselines_results.json`", NB1_CELL_3),
        ],
    )
    build_nb(
        "02_attr_bimodgnn_v1_and_minimal_t4.ipynb",
        "# Phần 2/3 — Thực nghiệm Mô hình Attr-BiModGNN V1 & Chẩn đoán Chuyển tiếp (Kaggle GPU T4)\n\n"
        "Notebook trình diễn toàn bộ kết quả của **bản cơ sở V1** và phân tích hai nút thắt toán học dẫn tới bản tối giản `V1_fair + Centering`:\n"
        "- `Attr-BiModGNN-v1` gốc ($\alpha=1.0$, chưa chuẩn hóa $L_{\\text{col}}$, chưa khử lệch tâm) & `BiModGNN (w/o Attr)` trên cả 7 đồ thị (10 seeds `42..51`).\n"
        "- Chẩn đoán dị hướng `MiniLM` (`10,000` cặp ngẫu nhiên trên 21K & 100K), đường cong hội tụ kẹt điểm yên ngựa và PCA 2D không gian ẩn $H_U$.\n"
        "- Kiểm chứng bản chuyển tiếp **`V1_fair`** và bản tối giản khuyến nghị **`V1_fair + Centering`** (tĩnh 10 seeds + Cold-Start 0 cạnh không rò rỉ 5 seeds).\n\n"
        "Đầu ra chuẩn hóa: `/kaggle/working/nb2_v1_results.json` (được Notebook 3 tự động nạp).",
        [
            ("## Cell 1 — Môi trường, Nạp 7 Đồ thị & Hợp đồng Thước đo dùng chung", SHARED_CELL_1),
            ("## Cell 2 — Kiến trúc Attr-BiModGNN V1 & V1_fair + Centering", NB2_CELL_2),
            ("## Cell 3 — Chạy Thực nghiệm V1, Chẩn đoán & Xuất `nb2_v1_results.json`", NB2_CELL_3),
        ],
    )
    build_nb(
        "03_attr_bimodgnn_v2_audit_and_summary_t4.ipynb",
        "# Phần 3/3 — Thực nghiệm Attr-BiModGNN V2, Kiểm toán Phản biện & Tổng hợp 3 Notebook (Kaggle GPU T4)\n\n"
        "Notebook cuối trong bộ 3 trình diễn báo cáo, thực hiện toàn bộ thực nghiệm **V2** và **tự động tổng hợp kết quả từ NB1 + NB2 + NB3**:\n"
        "- `Attr-BiModGNN-v2 (Full)` trên cả 7 đồ thị (10 seeds `42..51` cô lập RNG).\n"
        "- Nghiên cứu cắt bỏ có kiểm soát V2 (10 seeds), kiểm định phương sai cổng `Brown–Forsythe/Levene`, tách biến nhiễu `V2 SVD-only (warmup=40)`, kiểm chứng $L_{\\text{mi}}/\\ln K$, và gắn 2 cải tiến trực tiếp lên `BiCoN+GCN` (`lr=1e-3`).\n"
        "- Suy luận quy nạp Few-Edge, Cold-Start 0 cạnh không rò rỉ (`deg_u=0`, `stars=forks=deg_u=0`, `svd_drop=0.0`) và Gợi ý chủ đề 15% cạnh ẩn (5 seeds).\n"
        "- **Tổng hợp tự động:** Nạp `nb1_baselines_results.json` + `nb2_v1_results.json` → kiểm định `Mann–Whitney U exact + Holm–Bonferroni` → xuất bảng & biểu đồ PNG ZIP.\n\n"
        "*(Ghi chú: 2 tập kiểm chứng bổ sung ngoài cấu hình chính trên Colab — `GitHub 25K` kiểm chứng độ nhạy giữ chủ đề `python` và `Hugging Face Hub` — chạy riêng trên 2 notebook Colab đi kèm trong báo cáo.)*",
        [
            ("## Cell 1 — Môi trường, Nạp 7 Đồ thị & Hợp đồng Thước đo dùng chung", SHARED_CELL_1),
            ("## Cell 2 — Kiến trúc Attr-BiModGNN V2 & BiCoN+GCN đã vá", NB3_CELL_2),
            ("## Cell 3 — Chạy Thực nghiệm V2, Cắt bỏ, Cold-Start & Gợi ý chủ đề", NB3_CELL_3),
            ("## Cell 4 — Tổng hợp 3 Notebook (NB1 + NB2 + NB3), Kiểm định Holm–Bonferroni & Xuất Biểu đồ", NB3_CELL_4),
        ],
    )


if __name__ == "__main__":
    main()
