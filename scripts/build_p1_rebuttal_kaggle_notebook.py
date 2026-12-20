"""Build the Kaggle GPU T4 notebook for Gói B (P1 + P2 Rebuttal Verification):
notebooks/Attr_BiModGNN_V2_P1_Rebuttal_T4.ipynb

Mounts Kaggle dataset `nguyexenlong/github-dataset` (contains `github_core.pt` & `github_full.pt`)
and executes all P1/P2 rebuttal experiments with strictly isolated RNG per (model, seed):
  1. Cold-Start (0-edge, 5 seeds 42..46 on github_core):
     V1_fair+Centering (no SVD) vs V2 w/o SVD vs V2 Full (svd_drop=0.2) vs V2 (svd_drop=0.0)
     vs BiMod-BRIM+Text-kNN vs Text K-Means, under BOTH deg_u=0 AND strict zero-metadata (stars=forks=deg_u=0).
  2. Confounder-Free 10-seed Static Evaluation (42..51) on github_core & github_full:
     V2 Full vs V2 SVD-only (w/o MiniLM, warmup=40) vs V1_fair+Centering vs V2 Fixed-Avg vs BiMod-BRIM (K=16),
     reporting unified size-matched Coherence Lift (both U+V and U-only), Exact MW-Holm, and Levene test.
  3. L_mi normalization ablation (5 seeds 42..46 on github_core):
     unnormalized L_mi vs L_mi / ln(K) sensitivity check.
"""
from __future__ import annotations

import ast
from pathlib import Path
import nbformat as nbf

ROOT = Path(r"d:\Long\SNA\bipartite_gnn_community_detection")
OUT_NB = ROOT / "notebooks" / "Attr_BiModGNN_V2_P1_Rebuttal_T4.ipynb"

MD_INTRO = """# Attr-BiModGNN-v2: Bộ Thực Nghiệm Phản Biện Gói B (P1 + P2) trên Kaggle GPU T4

Notebook này chạy toàn bộ các thực nghiệm bổ sung nhằm khóa chặt 5 câu hỏi phản biện học thuật trên cùng môi trường phần cứng **Kaggle GPU Tesla T4**, với **reset RNG độc lập cho từng cặp `(model, seed)`**:

1. **Exp 1 — Cold-Start 0 cạnh (5 seeds `42..46`, `github_core`):** Đối chứng trực tiếp `V1_fair + Centering` (không SVD) và `V2 w/o SVD` với `V2 Full (svd_drop=0.2)`, `V2 (svd_drop=0.0)`, `BiMod-BRIM + Text-kNN` và `Text K-Means` dưới cả hai chế độ che rò rỉ: `deg_u = 0` và `zero-metadata` (`stars = forks = deg_u = 0`).
2. **Exp 2 — Tách biến nhiễu `w/o Attr` & Coherence thống nhất (10 seeds `42..51`, `github_core` & `github_full`):** So sánh `V2 Full` với `V2 SVD-only (w/o MiniLM, cùng warmup=40)`, `V1_fair + Centering`, `V2 Fixed-Avg`, và `BiMod-BRIM (K=16)`; đo đồng thời `Coherence Lift (U+V)` và `Coherence Lift (U-only)` theo một chuẩn nền duy nhất bảo toàn phân bố kích thước cụm, kiểm định chính duy nhất **Exact Mann–Whitney U + Holm–Bonferroni** và **Brown–Forsythe/Levene**.
3. **Exp 3 — Kiểm tra chuẩn hóa $L_{\\text{mi}} / \\ln K$ (5 seeds `42..46`, `github_core`):** Đo ảnh hưởng của việc chia $L_{\\text{mi}}$ cho $\\ln K$ so với bản gốc.
"""

CELL_1 = """# ==============================================================================
# CELL 1: ENVIRONMENT, GPU CHECK, DATA LOADING & UNIFIED METRICS
# ==============================================================================
import json, math, os, random, time, zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from scipy.stats import levene, mannwhitneyu
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import normalized_mutual_info_score
from sklearn.preprocessing import StandardScaler

T_GLOBAL = time.perf_counter()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WORK = Path("/kaggle/working/p1_rebuttal_t4")
WORK.mkdir(parents=True, exist_ok=True)
print("Device:", DEVICE, "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
print("PyTorch:", torch.__version__)

def find_pt(filename: str) -> Path:
    hits = list(Path("/kaggle/input").rglob(filename))
    if not hits:
        raise FileNotFoundError(f"Could not find {filename} under /kaggle/input")
    print(f"Found {filename}: {hits[0]} ({hits[0].stat().st_size / 1e6:.1f} MB)")
    return hits[0]

CORE_PATH = find_pt("github_core.pt")
FULL_PATH = find_pt("github_full.pt")

def set_seed(s: int) -> None:
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(s)
        torch.cuda.manual_seed_all(s)

def holm(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=np.float64)
    rm = 0.0
    for r, idx in enumerate(order):
        rm = max(rm, min(1.0, pvals[idx] * (m - r)))
        adj[idx] = rm
    return [float(x) for x in adj]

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
    return torch.from_numpy(su), torch.from_numpy(sv), adj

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

def coh_uv_and_u(cu: np.ndarray, cv: np.ndarray, pu: np.ndarray, pv: np.ndarray):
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

def eval_all(edges_np, nu, nv, pu, pv, cu, cv, seed_rand=42):
    u_i, v_i = edges_np[0], edges_np[1]
    mf = float(len(u_i))
    km = int(max(pu.max(), pv.max()) + 1)
    intra = float(np.count_nonzero(pu[u_i] == pv[v_i])) / mf
    du = np.bincount(u_i, minlength=nu).astype(np.float64)
    dv = np.bincount(v_i, minlength=nv).astype(np.float64)
    su = np.bincount(pu, weights=du, minlength=km)
    sv = np.bincount(pv, weights=dv, minlength=km)
    qb = float(intra - float(np.dot(su / mf, sv / mf)))
    coh_uv, coh_u = coh_uv_and_u(cu, cv, pu, pv)
    rng = np.random.default_rng(seed_rand)
    r_uv, r_u = coh_uv_and_u(cu, cv, rng.permutation(pu), rng.permutation(pv))
    return dict(
        q_bip=qb,
        intra_edge_ratio=intra,
        k_u=int(len(np.unique(pu))),
        coh_uv=coh_uv,
        rand_coh_uv=r_uv,
        lift_uv=coh_uv - r_uv,
        coh_u=coh_u,
        rand_coh_u=r_u,
        lift_u=coh_u - r_u,
    )

def agg_rows(rows):
    keys = [k for k in rows[0] if isinstance(rows[0][k], (int, float))]
    return {
        k: dict(
            mean=float(np.mean([r[k] for r in rows])),
            std=float(np.std([r[k] for r in rows], ddof=1)),
            values=[float(r[k]) for r in rows],
        )
        for k in keys
    }

def run_bimod_brim_k16(adj: sparse.csr_matrix, svd_u_np: np.ndarray, svd_v_np: np.ndarray, seed: int, k: int = 16):
    nu, nv = adj.shape
    mf = float(adj.nnz)
    du = np.asarray(adj.sum(1)).ravel()
    dv = np.asarray(adj.sum(0)).ravel()
    pu = KMeans(k, n_init=5, random_state=seed).fit_predict(svd_u_np[:, :min(k, svd_u_np.shape[1])]).astype(np.int64)
    pv = KMeans(k, n_init=5, random_state=seed + 101).fit_predict(svd_v_np[:, :min(k, svd_v_np.shape[1])]).astype(np.int64)
    for _ in range(25):
        cv_oh = sparse.csr_matrix((np.ones(nv), (np.arange(nv), pv)), shape=(nv, k))
        pu_n = np.argmax((adj @ cv_oh).toarray() - np.outer(du, np.bincount(pv, weights=dv, minlength=k) / mf), axis=1).astype(np.int64)
        cu_oh = sparse.csr_matrix((np.ones(nu), (np.arange(nu), pu_n)), shape=(nu, k))
        pv_n = np.argmax((adj.T @ cu_oh).toarray() - np.outer(dv, np.bincount(pu_n, weights=du, minlength=k) / mf), axis=1).astype(np.int64)
        if np.array_equal(pu, pu_n) and np.array_equal(pv, pv_n):
            break
        pu, pv = pu_n, pv_n
    return pu, pv

# Architecture (exact match to Attr-BiModGNN V1/V2)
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
        if mode in ("gated", "fixed_avg", "svd_only"):
            self.ps, self.ls = nn.Linear(svd_d, d), nn.LayerNorm(d)
        if mode in ("gated", "fixed_avg"):
            self.out_ln = nn.LayerNorm(d)
        if mode == "gated":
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
        if self.mode == "fixed_avg":
            return self.out_ln(0.5 * hs + 0.5 * ha)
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

def train_model(edges, nu, nv, xu_raw, xv_raw, svd_u, svd_v, seed,
                mode="gated", svd_drop=0.2, warmup=40, use_cent=True,
                k=16, beta=0.1, norm_mi_by_lnk=False):
    # Strictly isolated RNG per (model, seed)
    set_seed(seed)
    sp = build_sp(edges, nu, nv)
    if use_cent:
        xau, mu_u = center_text(xu_raw.to(DEVICE), 384)
        xav, _ = center_text(xv_raw.to(DEVICE), 384)
    else:
        xau, xav, mu_u = xu_raw.to(DEVICE), xv_raw.to(DEVICE), None
    xsu = svd_u.to(DEVICE) if mode in ("gated", "fixed_avg", "svd_only") else None
    xsv = svd_v.to(DEVICE) if mode in ("gated", "fixed_avg", "svd_only") else None
    model = FlexBiModGNN(svd_u.shape[1], svd_v.shape[1], xau.shape[1], xav.shape[1], k, mode, svd_drop).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)
    sk = math.sqrt(float(k))
    den = sk - 1.0
    mi_den = math.log(float(k)) if norm_mi_by_lnk else 1.0
    t0 = time.perf_counter()
    model.train()
    for ep in range(200):
        opt.zero_grad(set_to_none=True)
        cu, cv = model(xau, xav, sp["a_sym"], sp["a_sym_t"], xsu, xsv)
        acv = torch.sparse.mm(sp["a_bin"], cv)
        qb = (torch.sum(cu * acv) / sp["m"]) - torch.dot((cu.T @ sp["d_u"]) / sp["m"], (cv.T @ sp["d_v"]) / sp["m"])
        lcol = 0.5 * ((((sk / nu) * torch.norm(cu.sum(0), 2) - 1.0) / den) + (((sk / nv) * torch.norm(cv.sum(0), 2) - 1.0) / den))
        if ep >= warmup:
            pkl = ((cu.T @ acv) / sp["m"]).clamp_min(0.0) + 1e-12
            lmi = -torch.sum(pkl * torch.log(pkl / (pkl.sum(1, keepdim=True) * pkl.sum(0, keepdim=True)).clamp_min(1e-12))) / mi_den
        else:
            lmi = 0.0
        (-qb + 1.0 * lcol + beta * lmi).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    train_sec = time.perf_counter() - t0
    model.eval()
    with torch.no_grad():
        cu, cv = model(xau, xav, sp["a_sym"], sp["a_sym_t"], xsu, xsv)
    return model, dict(pu=cu.argmax(1).cpu().numpy(), pv=cv.argmax(1).cpu().numpy(), mu_u=mu_u, train_sec=train_sec)

K = 16
RESULTS = {
    "hardware": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
    "pytorch": torch.__version__,
}
print("Setup complete!")
"""

CELL_2 = """# ==============================================================================
# CELL 2: EXP 1 — COLD-START 0-EDGE AUDIT (5 SEEDS 42..46 ON GITHUB_CORE)
# Tests V1_fair+Centering (no SVD) & V2 w/o SVD vs V2 Full & V2 (svd_drop=0)
# under BOTH deg_u=0 AND strict zero-metadata (stars=forks=deg_u=0)
# ==============================================================================
raw_c = torch.load(CORE_PATH, map_location="cpu", weights_only=False)
NU_C, NV_C = int(raw_c["num_u"]), int(raw_c["num_v"])
EDGES_C = raw_c["edge_index_uv"].long()
EDGES_C_NP = EDGES_C.numpy()
XU_C, XV_C = raw_c["x_u"].float(), raw_c["x_v"].float()
COH_U_C, COH_V_C = raw_c["coherence_u"].float().numpy(), raw_c["coherence_v"].float().numpy()
SVD_U_C, SVD_V_C, ADJ_C = compute_svd(EDGES_C, NU_C, NV_C, 128, seed=42)

cold_variants = {
    "v1_fair_cent_deg0": [],
    "v1_fair_cent_nometa": [],
    "v2_wo_svd_deg0": [],
    "v2_wo_svd_nometa": [],
    "v2_full_deg0": [],
    "v2_full_nometa": [],
    "v2_nodrop_deg0": [],
    "bimod_text_knn": [],
    "text_kmeans_cold": [],
}

for seed in [42, 43, 44, 45, 46]:
    t0 = time.perf_counter()
    # Full-graph reference partitions (isolated seed)
    _, ref_v2_ctx = train_model(EDGES_C, NU_C, NV_C, XU_C, XV_C, SVD_U_C, SVD_V_C, seed, mode="gated", svd_drop=0.2, warmup=40)
    _, ref_v1_ctx = train_model(EDGES_C, NU_C, NV_C, XU_C, XV_C, SVD_U_C, SVD_V_C, seed, mode="none", svd_drop=0.0, warmup=0)
    bm_full_u, _ = run_bimod_brim_k16(ADJ_C, SVD_U_C.numpy(), SVD_V_C.numpy(), seed, K)

    # Exact 85% / 15% unseen repo split
    rng = np.random.default_rng(seed)
    perm = rng.permutation(NU_C)
    n_te = int(round(0.15 * NU_C))
    te_u, tr_u = np.sort(perm[:n_te]), np.sort(perm[n_te:])
    is_tr = np.zeros(NU_C, dtype=bool); is_tr[tr_u] = True
    tr_map = np.full(NU_C, -1, np.int64); tr_map[tr_u] = np.arange(len(tr_u))
    te_map = np.full(NU_C, -1, np.int64); te_map[te_u] = np.arange(len(te_u))
    tr_m = is_tr[EDGES_C_NP[0]]
    tr_e = np.vstack([tr_map[EDGES_C_NP[0, tr_m]], EDGES_C_NP[1, tr_m]])
    te_e = np.vstack([te_map[EDGES_C_NP[0, ~tr_m]], EDGES_C_NP[1, ~tr_m]])

    deg_v_tr = np.bincount(tr_e[1], minlength=NV_C).astype(np.float32)
    xv_tr = XV_C.clone()
    xv_tr[:, 384:385] = torch.from_numpy(StandardScaler().fit_transform(np.log1p(deg_v_tr).reshape(-1, 1)).astype(np.float32))
    svd_u_tr, svd_v_tr, adj_tr = compute_svd(torch.from_numpy(tr_e), len(tr_u), NV_C, 128, seed=42)

    m_v1f, ctx_v1f = train_model(torch.from_numpy(tr_e), len(tr_u), NV_C, XU_C[tr_u], xv_tr, svd_u_tr, svd_v_tr, seed, mode="none", svd_drop=0.0, warmup=0)
    m_wosvd, ctx_wosvd = train_model(torch.from_numpy(tr_e), len(tr_u), NV_C, XU_C[tr_u], xv_tr, svd_u_tr, svd_v_tr, seed, mode="none", svd_drop=0.0, warmup=40)
    m_v2, ctx_v2 = train_model(torch.from_numpy(tr_e), len(tr_u), NV_C, XU_C[tr_u], xv_tr, svd_u_tr, svd_v_tr, seed, mode="gated", svd_drop=0.2, warmup=40)
    m_nd, ctx_nd = train_model(torch.from_numpy(tr_e), len(tr_u), NV_C, XU_C[tr_u], xv_tr, svd_u_tr, svd_v_tr, seed, mode="gated", svd_drop=0.0, warmup=40)
    bm_tr_u, bm_tr_v = run_bimod_brim_k16(adj_tr, svd_u_tr.numpy(), svd_v_tr.numpy(), seed, K)

    ref_v2 = ref_v2_ctx["pu"][te_u]
    ref_v1 = ref_v1_ctx["pu"][te_u]
    ref_bm = bm_full_u[te_u]

    x_deg0 = XU_C[te_u].clone(); x_deg0[:, 408] = 0.0
    x_nometa = XU_C[te_u].clone(); x_nometa[:, 406:409] = 0.0

    for tag, model, ctx, ref in [
        ("v1_fair_cent", m_v1f, ctx_v1f, ref_v1),
        ("v2_wo_svd", m_wosvd, ctx_wosvd, ref_v2),
        ("v2_full", m_v2, ctx_v2, ref_v2),
    ]:
        xa_d0, _ = center_text(x_deg0.to(DEVICE), 384, mu=ctx["mu_u"])
        p_d0 = model.predict_cold_u(xa_d0).argmax(1).cpu().numpy()
        r_d0 = eval_all(te_e, len(te_u), NV_C, p_d0, ctx["pv"], COH_U_C[te_u], COH_V_C, seed)
        r_d0["nmi_vs_full"] = float(normalized_mutual_info_score(ref, p_d0))
        cold_variants[f"{tag}_deg0"].append(r_d0)

        xa_nm, _ = center_text(x_nometa.to(DEVICE), 384, mu=ctx["mu_u"])
        p_nm = model.predict_cold_u(xa_nm).argmax(1).cpu().numpy()
        r_nm = eval_all(te_e, len(te_u), NV_C, p_nm, ctx["pv"], COH_U_C[te_u], COH_V_C, seed)
        r_nm["nmi_vs_full"] = float(normalized_mutual_info_score(ref, p_nm))
        cold_variants[f"{tag}_nometa"].append(r_nm)

    xa_nd, _ = center_text(x_deg0.to(DEVICE), 384, mu=ctx_nd["mu_u"])
    p_nd = m_nd.predict_cold_u(xa_nd).argmax(1).cpu().numpy()
    r_nd = eval_all(te_e, len(te_u), NV_C, p_nd, ctx_nd["pv"], COH_U_C[te_u], COH_V_C, seed)
    r_nd["nmi_vs_full"] = float(normalized_mutual_info_score(ref_v2, p_nd))
    cold_variants["v2_nodrop_deg0"].append(r_nd)

    # Pure text heuristics (strictly zero-metadata & zero-edge)
    x_tr_txt = center_text(XU_C[tr_u], 384, mu=ctx_v2["mu_u"].cpu())[0][:, :384].numpy()
    x_te_txt = center_text(x_deg0, 384, mu=ctx_v2["mu_u"].cpu())[0][:, :384].numpy()
    sims = torch.from_numpy(x_te_txt).to(DEVICE) @ torch.from_numpy(x_tr_txt).to(DEVICE).T
    topk_lbl = torch.from_numpy(bm_tr_u).to(DEVICE)[sims.topk(5, dim=1).indices]
    p_knn = F.one_hot(topk_lbl, num_classes=K).sum(1).argmax(1).cpu().numpy()
    r_knn = eval_all(te_e, len(te_u), NV_C, p_knn, bm_tr_v, COH_U_C[te_u], COH_V_C, seed)
    r_knn["nmi_vs_full"] = float(normalized_mutual_info_score(ref_bm, p_knn))
    cold_variants["bimod_text_knn"].append(r_knn)

    km = KMeans(K, n_init=5, random_state=seed).fit(x_tr_txt)
    cm = np.zeros((K, K), np.int64); np.add.at(cm, (km.labels_, bm_tr_u), 1)
    ri, ci = linear_sum_assignment(-cm); mp = np.zeros(K, np.int64); mp[ri] = ci
    p_km = mp[km.predict(x_te_txt)]
    r_km = eval_all(te_e, len(te_u), NV_C, p_km, bm_tr_v, COH_U_C[te_u], COH_V_C, seed)
    r_km["nmi_vs_full"] = float(normalized_mutual_info_score(ref_bm, p_km))
    cold_variants["text_kmeans_cold"].append(r_km)

    print(f"Seed {seed} ({time.perf_counter()-t0:.1f}s) | V1_fair={cold_variants['v1_fair_cent_deg0'][-1]['q_bip']:.4f} | V2_noSVD={cold_variants['v2_wo_svd_deg0'][-1]['q_bip']:.4f} | V2_full={cold_variants['v2_full_deg0'][-1]['q_bip']:.4f} | V2_nodrop={r_nd['q_bip']:.4f} | kNN={r_knn['q_bip']:.4f}")

cold_sum = {k: agg_rows(v) for k, v in cold_variants.items()}
v2_d0_vals = cold_sum["v2_full_deg0"]["q_bip"]["values"]
cold_comps = ["v1_fair_cent_deg0", "v2_wo_svd_deg0", "v2_full_nometa", "v2_nodrop_deg0", "bimod_text_knn", "text_kmeans_cold"]
raw_p_cold = [float(mannwhitneyu(v2_d0_vals, cold_sum[c]["q_bip"]["values"], alternative="two-sided", method="exact").pvalue) for c in cold_comps]
holm_p_cold = holm(raw_p_cold)

RESULTS["exp1_cold_start_5seeds"] = cold_sum
RESULTS["exp1_cold_start_stats_vs_v2_deg0"] = {
    c: dict(p_mw_raw=raw_p_cold[i], p_mw_holm=holm_p_cold[i]) for i, c in enumerate(cold_comps)
}
print("\\n=== EXP 1 SUMMARY (Cold-Start 5 seeds, Kaggle T4) ===")
for k, d in cold_sum.items():
    print(f"  {k:22s} | Q_bip={d['q_bip']['mean']:.4f} +/- {d['q_bip']['std']:.4f} | Lift_UV={d['lift_uv']['mean']:+.4f} | Lift_U={d['lift_u']['mean']:+.4f} | NMI={d['nmi_vs_full']['mean']:.4f}")
print("Exact MW vs v2_full_deg0:", json.dumps(RESULTS["exp1_cold_start_stats_vs_v2_deg0"], indent=2))
"""

CELL_3 = """# ==============================================================================
# CELL 3: EXP 2 — CONFOUNDER-FREE 10-SEED STATIC AUDIT (GITHUB_CORE & GITHUB_FULL)
# Strictly isolated RNG per (model, seed), unified size-matched Coherence (U+V & U-only)
# ==============================================================================
SEEDS_10 = list(range(42, 52))

def run_static_10seeds(name: str, edges, nu, nv, xu, xv, coh_u, coh_v, include_fixed_avg: bool = False):
    print(f"\\n--- Running 10-seed Static Confounder Audit on {name} ---")
    edges_np = edges.numpy()
    svd_u, svd_v, adj = compute_svd(edges, nu, nv, 128, seed=42)
    models = {
        "v2_full": [],
        "v2_svd_only": [],
        "v1_fair_cent": [],
        "bimod_brim_k16": [],
    }
    if include_fixed_avg:
        models["v2_fixed_avg"] = []

    for s in SEEDS_10:
        t0 = time.perf_counter()
        _, c_v2 = train_model(edges, nu, nv, xu, xv, svd_u, svd_v, s, mode="gated", svd_drop=0.2, warmup=40)
        models["v2_full"].append({**eval_all(edges_np, nu, nv, c_v2["pu"], c_v2["pv"], coh_u, coh_v, s), "train_sec": c_v2["train_sec"]})

        _, c_svd = train_model(edges, nu, nv, xu, xv, svd_u, svd_v, s, mode="svd_only", svd_drop=0.0, warmup=40)
        models["v2_svd_only"].append({**eval_all(edges_np, nu, nv, c_svd["pu"], c_svd["pv"], coh_u, coh_v, s), "train_sec": c_svd["train_sec"]})

        _, c_v1 = train_model(edges, nu, nv, xu, xv, svd_u, svd_v, s, mode="none", svd_drop=0.0, warmup=0)
        models["v1_fair_cent"].append({**eval_all(edges_np, nu, nv, c_v1["pu"], c_v1["pv"], coh_u, coh_v, s), "train_sec": c_v1["train_sec"]})

        if include_fixed_avg:
            _, c_fa = train_model(edges, nu, nv, xu, xv, svd_u, svd_v, s, mode="fixed_avg", svd_drop=0.2, warmup=40)
            models["v2_fixed_avg"].append({**eval_all(edges_np, nu, nv, c_fa["pu"], c_fa["pv"], coh_u, coh_v, s), "train_sec": c_fa["train_sec"]})

        pu_b, pv_b = run_bimod_brim_k16(adj, svd_u.numpy(), svd_v.numpy(), s, K)
        models["bimod_brim_k16"].append(eval_all(edges_np, nu, nv, pu_b, pv_b, coh_u, coh_v, s))
        print(f"  [{name}] seed={s} ({time.perf_counter()-t0:.1f}s) | V2={models['v2_full'][-1]['q_bip']:.4f} | SVD_only={models['v2_svd_only'][-1]['q_bip']:.4f} | V1f={models['v1_fair_cent'][-1]['q_bip']:.4f} | BRIM={models['bimod_brim_k16'][-1]['q_bip']:.4f}")

    summary = {m: agg_rows(rows) for m, rows in models.items()}
    v2_q = summary["v2_full"]["q_bip"]["values"]
    bases = [m for m in models if m != "v2_full"]
    raw_p = [float(mannwhitneyu(v2_q, summary[b]["q_bip"]["values"], alternative="two-sided", method="exact").pvalue) for b in bases]
    adj_p = holm(raw_p)
    stats = {b: dict(p_mw_raw=raw_p[i], p_mw_holm=adj_p[i]) for i, b in enumerate(bases)}
    out = dict(summary=summary, exact_mw_holm_vs_v2=stats)
    if include_fixed_avg:
        stat_l, p_l = levene(v2_q, summary["v2_fixed_avg"]["q_bip"]["values"], center="median")
        out["levene_v2_vs_fixed_avg"] = dict(stat=float(stat_l), p=float(p_l))
    print(f"=== SUMMARY {name} (10 seeds, Kaggle T4) ===")
    for m, d in summary.items():
        print(f"  {m:16s} | Q_bip={d['q_bip']['mean']:.4f} +/- {d['q_bip']['std']:.4f} | Lift_UV={d['lift_uv']['mean']:+.4f} | Lift_U={d['lift_u']['mean']:+.4f} | k_u={d['k_u']['mean']:.1f}")
    print("  Exact MW-Holm vs v2_full:", json.dumps(stats, indent=2))
    return out

RESULTS["exp2_github_core_10seeds"] = run_static_10seeds("github_core", EDGES_C, NU_C, NV_C, XU_C, XV_C, COH_U_C, COH_V_C, include_fixed_avg=True)

raw_f = torch.load(FULL_PATH, map_location="cpu", weights_only=False)
NU_F, NV_F = int(raw_f["num_u"]), int(raw_f["num_v"])
EDGES_F = raw_f["edge_index_uv"].long()
XU_F, XV_F = raw_f["x_u"].float(), raw_f["x_v"].float()
COH_U_F, COH_V_F = raw_f["coherence_u"].float().numpy(), raw_f["coherence_v"].float().numpy()

RESULTS["exp2_github_full_10seeds"] = run_static_10seeds("github_full", EDGES_F, NU_F, NV_F, XU_F, XV_F, COH_U_F, COH_V_F, include_fixed_avg=False)
"""

CELL_4 = """# ==============================================================================
# CELL 4: EXP 3 — L_mi / ln(K) NORMALIZATION SENSITIVITY (5 SEEDS, GITHUB_CORE)
# + EXPORT VERIFIED JSON & ZIP
# ==============================================================================
mi_rows_raw, mi_rows_norm = [], []
for s in [42, 43, 44, 45, 46]:
    _, c_raw = train_model(EDGES_C, NU_C, NV_C, XU_C, XV_C, SVD_U_C, SVD_V_C, s, mode="gated", svd_drop=0.2, warmup=40, norm_mi_by_lnk=False)
    mi_rows_raw.append(eval_all(EDGES_C_NP, NU_C, NV_C, c_raw["pu"], c_raw["pv"], COH_U_C, COH_V_C, s))
    _, c_nrm = train_model(EDGES_C, NU_C, NV_C, XU_C, XV_C, SVD_U_C, SVD_V_C, s, mode="gated", svd_drop=0.2, warmup=40, norm_mi_by_lnk=True)
    mi_rows_norm.append(eval_all(EDGES_C_NP, NU_C, NV_C, c_nrm["pu"], c_nrm["pv"], COH_U_C, COH_V_C, s))

mi_sum_raw = agg_rows(mi_rows_raw)
mi_sum_norm = agg_rows(mi_rows_norm)
p_mi = float(mannwhitneyu(mi_sum_raw["q_bip"]["values"], mi_sum_norm["q_bip"]["values"], alternative="two-sided", method="exact").pvalue)
RESULTS["exp3_lmi_lnk_norm_5seeds"] = dict(
    unnormalized_lmi=mi_sum_raw,
    normalized_lmi_by_lnk=mi_sum_norm,
    p_mw_exact=p_mi,
)
print("\\n=== EXP 3 SUMMARY (L_mi vs L_mi / ln K, 5 seeds github_core) ===")
print(f"  Unnormalized L_mi     : Q_bip={mi_sum_raw['q_bip']['mean']:.4f} +/- {mi_sum_raw['q_bip']['std']:.4f} | k_u={mi_sum_raw['k_u']['mean']:.1f}")
print(f"  Normalized L_mi/ln(K) : Q_bip={mi_sum_norm['q_bip']['mean']:.4f} +/- {mi_sum_norm['q_bip']['std']:.4f} | k_u={mi_sum_norm['k_u']['mean']:.1f}")
print(f"  Exact MW p-value      : {p_mi:.4f}")

RESULTS["total_runtime_sec"] = float(time.perf_counter() - T_GLOBAL)
out_json = Path("/kaggle/working/p1_rebuttal_t4_results.json")
out_json.write_text(json.dumps(RESULTS, indent=2), encoding="utf-8")
zip_dst = Path("/kaggle/working/p1_rebuttal_t4_results.zip")
with zipfile.ZipFile(zip_dst, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    zf.write(out_json, arcname="p1_rebuttal_t4_results.json")
print(f"\\nDONE in {RESULTS['total_runtime_sec']:.1f}s -> {out_json} ({out_json.stat().st_size:,} bytes)")
"""

for i, src in enumerate((CELL_1, CELL_2, CELL_3, CELL_4), 1):
    ast.parse(src)
    print(f"Cell {i} syntax OK")

nb = nbf.v4.new_notebook()
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nb.metadata["language_info"] = {"name": "python", "version": "3.11"}
nb.cells = [
    nbf.v4.new_markdown_cell(MD_INTRO.strip()),
    nbf.v4.new_code_cell(CELL_1.strip()),
    nbf.v4.new_code_cell(CELL_2.strip()),
    nbf.v4.new_code_cell(CELL_3.strip()),
    nbf.v4.new_code_cell(CELL_4.strip()),
]
with OUT_NB.open("w", encoding="utf-8") as f:
    nbf.write(nb, f)
print(f"Wrote {OUT_NB} ({OUT_NB.stat().st_size:,} bytes)")
