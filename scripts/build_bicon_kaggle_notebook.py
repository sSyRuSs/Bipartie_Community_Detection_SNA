"""Build standalone Kaggle GPU T4 notebook comparing BiCoN+GCN (Zhou et al., CIKM 2022)
against Attr-BiModGNN-v2 and V1_fair + Centering on github_core and github_full (10 seeds 42..51).
"""
from __future__ import annotations

import json
from pathlib import Path
import nbformat as nbf

ROOT = Path(r"d:\Long\SNA\bipartite_gnn_community_detection")
OUT_NB = ROOT / "notebooks" / "BiCoN_vs_AttrBiModGNN_Kaggle_T4.ipynb"
OUT_NB.parent.mkdir(parents=True, exist_ok=True)


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(src: str):
    return nbf.v4.new_code_cell(src.strip())


CELL1 = r'''
# ==============================================================================
# CELL 1: ENVIRONMENT, GPU CHECK, DATA LOADING & UNIFIED METRICS
# ==============================================================================
import json, math, os, random, time, zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import sparse
from scipy.stats import mannwhitneyu
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler

T_GLOBAL = time.perf_counter()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WORK = Path("/kaggle/working/bicon_comparison_t4")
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
    return torch.from_numpy(su), torch.from_numpy(sv)


def build_sp(edge_uv: torch.Tensor, nu: int, nv: int):
    e = edge_uv.to(DEVICE, dtype=torch.long)
    ones = torch.ones(e.shape[1], dtype=torch.float32, device=DEVICE)
    a_raw = torch.sparse_coo_tensor(e, ones, (nu, nv), device=DEVICE).coalesce()
    u_c, v_c = a_raw.indices()[0], a_raw.indices()[1]
    wb = torch.ones_like(a_raw.values())
    a_bin = torch.sparse_coo_tensor(a_raw.indices(), wb, (nu, nv), device=DEVICE).coalesce()
    du = torch.zeros(nu, device=DEVICE).scatter_add_(0, u_c, wb)
    dv = torch.zeros(nv, device=DEVICE).scatter_add_(0, v_c, wb)
    # Attr-BiModGNN symmetric normalization (clamped d >= 1)
    sv = du.clamp_min(1.0)[u_c].pow(-0.5) * dv.clamp_min(1.0)[v_c].pow(-0.5)
    a_sym = torch.sparse_coo_tensor(a_raw.indices(), sv, (nu, nv), device=DEVICE).coalesce()
    a_sym_t = torch.sparse_coo_tensor(torch.stack([v_c, u_c], 0), sv, (nv, nu), device=DEVICE).coalesce()
    # BiCoN (Zhou et al., CIKM 2022) Eq. (5)-(6): D_tilde = D + I
    du_t = du + 1.0
    dv_t = dv + 1.0
    sv_bicon = du_t[u_c].pow(-0.5) * dv_t[v_c].pow(-0.5)
    b_bicon = torch.sparse_coo_tensor(a_raw.indices(), sv_bicon, (nu, nv), device=DEVICE).coalesce()
    b_bicon_t = torch.sparse_coo_tensor(torch.stack([v_c, u_c], 0), sv_bicon, (nv, nu), device=DEVICE).coalesce()
    return dict(
        a_bin=a_bin, a_sym=a_sym, a_sym_t=a_sym_t, d_u=du, d_v=dv, m=float(a_bin._nnz()),
        b_bicon=b_bicon, b_bicon_t=b_bicon_t, du_inv=du_t.pow(-1.0).unsqueeze(1), dv_inv=dv_t.pow(-1.0).unsqueeze(1),
    )


def center_text(x: torch.Tensor, text_dim: int = 384):
    out = x.clone()
    txt = out[:, :text_dim]
    mu = txt.mean(0, keepdim=True)
    out[:, :text_dim] = F.normalize(txt - mu, p=2, dim=-1, eps=1e-8)
    return out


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


def eval_all(edges_np, nu, nv, pu, pv, coh_u, coh_v, seed):
    qb = compute_q_bip_np(edges_np, nu, nv, pu, pv)
    ku = int(len(np.unique(pu)))
    kv = int(len(np.unique(pv)))
    intra = float(np.mean(pu[edges_np[0]] == pv[edges_np[1]]))
    c_uv, c_u = coh_uv_and_u(coh_u, coh_v, pu, pv)
    # Size-matched permutation baseline (3 draws for speed & stability)
    rng = np.random.default_rng(seed + 10000)
    b_uv, b_u = [], []
    for _ in range(3):
        pu_r = rng.permutation(pu)
        pv_r = rng.permutation(pv)
        buv, bu = coh_uv_and_u(coh_u, coh_v, pu_r, pv_r)
        b_uv.append(buv)
        b_u.append(bu)
    return dict(
        seed=int(seed), q_bip=qb, intra=intra, k_u=ku, k_v=kv,
        coh_uv=c_uv, lift_uv=float(c_uv - np.mean(b_uv)),
        coh_u=c_u, lift_u=float(c_u - np.mean(b_u)),
    )

print("Cell 1 ready.")
'''

CELL2 = r'''
# ==============================================================================
# CELL 2: MODELS — EXACT BiCoN+GCN (ZHOU ET AL., CIKM 2022, EQ. 5-7 & EQ. 10)
#                  VS ATTR-BIMODGNN-V2 & V1_FAIR + CENTERING
# ==============================================================================

class BiCoNGCN(nn.Module):
    """Exact BiCoN+GCN from Zhou et al. (CIKM 2022), Section 4.1 & 4.3, Eq. (5)-(7):
    - Coupled 2-layer bipartite spectral GCN with mutually shared W_u^t, W_v^t
    - Hidden dim = 128, output dim = 64 (Section 5.4, p. 2716)
    - Assignment heads: C_U = softmax(LL(H_u)), C_V = softmax(LL(H_v))
    """
    def __init__(self, in_u: int, in_v: int, k: int = 16, h1: int = 128, h2: int = 64):
        super().__init__()
        # Layer 0: projects heterogeneous dims (in_u=409, in_v=385) into shared h1=128
        self.wu0 = nn.Linear(in_u, h1, bias=False)
        self.wv0 = nn.Linear(in_v, h1, bias=False)
        # Layer 1: coupled shared weights W_u^1, W_v^1 (h1=128 -> h2=64)
        self.wu1 = nn.Linear(h1, h2, bias=False)
        self.wv1 = nn.Linear(h1, h2, bias=False)
        # Assignment linear layers LL(H_u), LL(H_v)
        self.ll_u = nn.Linear(h2, k)
        self.ll_v = nn.Linear(h2, k)

    def forward(self, xu, xv, b_bicon, b_bicon_t, du_inv, dv_inv):
        # Eq. (5)-(7), t = 0
        mu_uu0 = du_inv * xu
        mu_vu0 = torch.sparse.mm(b_bicon, xv)
        mv_vv0 = dv_inv * xv
        mv_uv0 = torch.sparse.mm(b_bicon_t, xu)
        hu1 = F.relu(self.wu0(mu_uu0) + self.wv0(mu_vu0))
        hv1 = F.relu(self.wv0(mv_vv0) + self.wu0(mv_uv0))
        # Eq. (5)-(7), t = 1
        mu_uu1 = du_inv * hu1
        mu_vu1 = torch.sparse.mm(b_bicon, hv1)
        mv_vv1 = dv_inv * hv1
        mv_uv1 = torch.sparse.mm(b_bicon_t, hu1)
        hu2 = F.relu(self.wu1(mu_uu1) + self.wv1(mu_vu1))
        hv2 = F.relu(self.wv1(mv_vv1) + self.wu1(mv_uv1))
        # Eq. (9): softmax(LL(H))
        return F.softmax(self.ll_u(hu2), dim=-1), F.softmax(self.ll_v(hv2), dim=-1)


def train_bicon(edges, nu, nv, xu_raw, xv_raw, seed, k=16, lr=1e-3, wd=0.0,
                epochs=200, norm_collapse=False, use_cent=False):
    """Train BiCoN+GCN with strictly isolated RNG per (model, seed).
    Note: We compute exact Barber modularity Q_B via O(|E|*K) sparse factorization
    (mathematically identical to Eq. 9-10) so BiCoN+GCN does not OOM on 21K graphs.
    - norm_collapse=False: EXACT Zhou et al. Eq. (10):
        L_col_bicon = (sqrt(K)/N)||sum C_U||_2 + (sqrt(K)/M)||sum C_V||_2 - 2   [max = 2*(sqrt(K)-1) = 6.0 at K=16]
    - norm_collapse=True: Applies our scale normalization dividing by 2*(sqrt(K)-1) -> [0, 1]
    """
    set_seed(seed)
    sp = build_sp(edges, nu, nv)
    if use_cent:
        xau = center_text(xu_raw.to(DEVICE), 384)
        xav = center_text(xv_raw.to(DEVICE), 384)
    else:
        xau = xu_raw.to(DEVICE)
        xav = xv_raw.to(DEVICE)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(DEVICE)
    model = BiCoNGCN(xau.shape[1], xav.shape[1], k=k, h1=128, h2=64).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    sk = math.sqrt(float(k))
    col_den = 2.0 * (sk - 1.0) if norm_collapse else 1.0
    t0 = time.perf_counter()
    model.train()
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        cu, cv = model(xau, xav, sp["b_bicon"], sp["b_bicon_t"], sp["du_inv"], sp["dv_inv"])
        acv = torch.sparse.mm(sp["a_bin"], cv)
        qb = (torch.sum(cu * acv) / sp["m"]) - torch.dot((cu.T @ sp["d_u"]) / sp["m"], (cv.T @ sp["d_v"]) / sp["m"])
        lcol_bicon = ((sk / nu) * torch.norm(cu.sum(0), 2) + (sk / nv) * torch.norm(cv.sum(0), 2) - 2.0) / col_den
        (-qb + lcol_bicon).backward()
        opt.step()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    train_sec = time.perf_counter() - t0
    peak_mb = torch.cuda.max_memory_allocated(DEVICE) / (1024 ** 2) if torch.cuda.is_available() else 0.0
    model.eval()
    with torch.no_grad():
        cu, cv = model(xau, xav, sp["b_bicon"], sp["b_bicon_t"], sp["du_inv"], sp["dv_inv"])
    return dict(pu=cu.argmax(1).cpu().numpy(), pv=cv.argmax(1).cpu().numpy(), train_sec=train_sec, peak_mb=peak_mb)


# --- Attr-BiModGNN (V2 Full & V1_fair + Centering) ---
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


class FusionInput(nn.Module):
    def __init__(self, svd_d, attr_d, d=128, mode="gated", svd_drop=0.2):
        super().__init__()
        self.mode, self.svd_drop = mode, svd_drop
        self.pa, self.la = nn.Linear(attr_d, d), nn.LayerNorm(d)
        if mode == "gated":
            self.ps, self.ls = nn.Linear(svd_d, d), nn.LayerNorm(d)
            self.gate = nn.Linear(2 * d, d)
            self.out_ln = nn.LayerNorm(d)

    def forward(self, xs, xa):
        ha = self.la(F.relu(self.pa(xa)))
        if self.mode == "none" or xs is None:
            return ha
        hs = self.ls(F.relu(self.ps(xs)))
        if self.training and self.svd_drop > 0:
            hs = hs * (torch.rand((hs.shape[0], 1), device=hs.device) >= self.svd_drop).to(hs.dtype)
        g = torch.sigmoid(self.gate(torch.cat([hs, ha], -1)))
        return self.out_ln(g * hs + (1.0 - g) * ha)


class AttrBiModGNN(nn.Module):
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


def train_attr_bimodgnn(edges, nu, nv, xu_raw, xv_raw, svd_u, svd_v, seed,
                        mode="gated", svd_drop=0.2, warmup=40, k=16, beta=0.1, epochs=200):
    set_seed(seed)
    sp = build_sp(edges, nu, nv)
    xau = center_text(xu_raw.to(DEVICE), 384)
    xav = center_text(xv_raw.to(DEVICE), 384)
    xsu = svd_u.to(DEVICE) if mode == "gated" else None
    xsv = svd_v.to(DEVICE) if mode == "gated" else None
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(DEVICE)
    model = AttrBiModGNN(svd_u.shape[1], svd_v.shape[1], xau.shape[1], xav.shape[1], k, mode, svd_drop).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)
    sk = math.sqrt(float(k))
    den = sk - 1.0
    t0 = time.perf_counter()
    model.train()
    for ep in range(epochs):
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
        (-qb + 1.0 * lcol + beta * lmi).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    train_sec = time.perf_counter() - t0
    peak_mb = torch.cuda.max_memory_allocated(DEVICE) / (1024 ** 2) if torch.cuda.is_available() else 0.0
    model.eval()
    with torch.no_grad():
        cu, cv = model(xau, xav, sp["a_sym"], sp["a_sym_t"], xsu, xsv)
    return dict(pu=cu.argmax(1).cpu().numpy(), pv=cv.argmax(1).cpu().numpy(), train_sec=train_sec, peak_mb=peak_mb)

print("Cell 2 ready: BiCoN+GCN (Exact Eq. 5-7, 10) & Attr-BiModGNN loaded.")
'''

CELL3 = r'''
# ==============================================================================
# CELL 3: 10-SEED CONTROLLED BENCHMARK ON GITHUB_CORE & GITHUB_FULL (K = 16)
# Strictly isolated RNG per (model, seed), exact Mann-Whitney U + Holm-Bonferroni
# ==============================================================================
SEEDS_10 = list(range(42, 52))
K = 16

ALL_RESULTS = {
    "hardware": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
    "pytorch": torch.__version__,
    "seeds": SEEDS_10,
    "K": K,
    "datasets": {},
}


def run_dataset_benchmark(ds_name: str, pt_path: Path):
    print(f"\n{'='*76}\nDATASET: {ds_name}\n{'='*76}")
    raw = torch.load(pt_path, map_location="cpu", weights_only=False)
    nu, nv = int(raw["num_u"]), int(raw["num_v"])
    edges = raw["edge_index_uv"].long()
    edges_np = edges.numpy()
    xu, xv = raw["x_u"].float(), raw["x_v"].float()
    coh_u, coh_v = raw["coherence_u"].float().numpy(), raw["coherence_v"].float().numpy()
    print(f"Nodes: U={nu:,}, V={nv:,}, E={edges.shape[1]:,}")

    svd_u, svd_v = compute_svd(edges, nu, nv, n_comp=128, seed=42)

    methods = [
        ("BiCoN+GCN (Exact Eq.10, lr=1e-3)", lambda s: train_bicon(edges, nu, nv, xu, xv, s, k=K, lr=1e-3, wd=0.0, epochs=200, norm_collapse=False, use_cent=False)),
        ("BiCoN+GCN (Exact Eq.10, lr=5e-3)", lambda s: train_bicon(edges, nu, nv, xu, xv, s, k=K, lr=5e-3, wd=1e-4, epochs=200, norm_collapse=False, use_cent=False)),
        ("BiCoN+GCN + L_col_norm",           lambda s: train_bicon(edges, nu, nv, xu, xv, s, k=K, lr=5e-3, wd=1e-4, epochs=200, norm_collapse=True,  use_cent=False)),
        ("BiCoN+GCN + L_col_norm + Center",  lambda s: train_bicon(edges, nu, nv, xu, xv, s, k=K, lr=5e-3, wd=1e-4, epochs=200, norm_collapse=True,  use_cent=True)),
        ("V1_fair + Centering (Minimal)",    lambda s: train_attr_bimodgnn(edges, nu, nv, xu, xv, svd_u, svd_v, s, mode="none",  svd_drop=0.0, warmup=0,  k=K, beta=0.1, epochs=200)),
        ("Attr-BiModGNN-v2 (Full)",          lambda s: train_attr_bimodgnn(edges, nu, nv, xu, xv, svd_u, svd_v, s, mode="gated", svd_drop=0.2, warmup=40, k=K, beta=0.1, epochs=200)),
    ]

    ds_out = {"num_u": nu, "num_v": nv, "num_e": int(edges.shape[1]), "methods": {}}
    for m_name, fn in methods:
        rows = []
        for s in SEEDS_10:
            res = fn(s)
            ev = eval_all(edges_np, nu, nv, res["pu"], res["pv"], coh_u, coh_v, s)
            ev["train_sec"] = float(res["train_sec"])
            ev["peak_mb"] = float(res["peak_mb"])
            rows.append(ev)
        qbs = [r["q_bip"] for r in rows]
        summary = {
            "q_bip_mean": float(np.mean(qbs)),
            "q_bip_std": float(np.std(qbs, ddof=1)),
            "intra_mean": float(np.mean([r["intra"] for r in rows])),
            "k_u_mean": float(np.mean([r["k_u"] for r in rows])),
            "k_v_mean": float(np.mean([r["k_v"] for r in rows])),
            "lift_uv_mean": float(np.mean([r["lift_uv"] for r in rows])),
            "lift_u_mean": float(np.mean([r["lift_u"] for r in rows])),
            "train_sec_mean": float(np.mean([r["train_sec"] for r in rows])),
            "peak_mb_mean": float(np.mean([r["peak_mb"] for r in rows])),
            "per_seed": rows,
        }
        ds_out["methods"][m_name] = summary
        print(
            f"  {m_name:34s} | Q_bip={summary['q_bip_mean']:.4f}+/-{summary['q_bip_std']:.4f} "
            f"| k_u={summary['k_u_mean']:4.1f} | Lift_U={summary['lift_u_mean']:+.4f} "
            f"| {summary['train_sec_mean']:.1f}s | {summary['peak_mb_mean']:.0f}MB"
        )

    # Exact two-sided Mann-Whitney U + Holm-Bonferroni (m = 5 comparisons vs V2 Full)
    v2_q = [r["q_bip"] for r in ds_out["methods"]["Attr-BiModGNN-v2 (Full)"]["per_seed"]]
    min_q = [r["q_bip"] for r in ds_out["methods"]["V1_fair + Centering (Minimal)"]["per_seed"]]
    others_v2 = [m for m, _ in methods if m != "Attr-BiModGNN-v2 (Full)"]
    raw_p_v2 = [float(mannwhitneyu(v2_q, [r["q_bip"] for r in ds_out["methods"][m]["per_seed"]], alternative="two-sided", method="exact").pvalue) for m in others_v2]
    holm_p_v2 = holm(raw_p_v2)

    others_min = [m for m, _ in methods if m != "V1_fair + Centering (Minimal)"]
    raw_p_min = [float(mannwhitneyu(min_q, [r["q_bip"] for r in ds_out["methods"][m]["per_seed"]], alternative="two-sided", method="exact").pvalue) for m in others_min]
    holm_p_min = holm(raw_p_min)

    ds_out["stats_vs_v2_full"] = {m: {"p_raw": pr, "p_holm_m5": ph} for m, pr, ph in zip(others_v2, raw_p_v2, holm_p_v2)}
    ds_out["stats_vs_v1_fair_cent"] = {m: {"p_raw": pr, "p_holm_m5": ph} for m, pr, ph in zip(others_min, raw_p_min, holm_p_min)}

    print("\n  [Stats vs Attr-BiModGNN-v2 (Full), Holm m=5]:")
    for m, st in ds_out["stats_vs_v2_full"].items():
        print(f"    vs {m:34s}: p_raw={st['p_raw']:.6f}, p_holm={st['p_holm_m5']:.6f}")
    return ds_out


ALL_RESULTS["datasets"]["github_core"] = run_dataset_benchmark("github_core", CORE_PATH)
ALL_RESULTS["datasets"]["github_full"] = run_dataset_benchmark("github_full", FULL_PATH)
ALL_RESULTS["total_elapsed_sec"] = float(time.perf_counter() - T_GLOBAL)

out_json = WORK / "bicon_vs_attr_bimodgnn_10seeds_t4.json"
out_json.write_text(json.dumps(ALL_RESULTS, indent=2), encoding="utf-8")
zip_path = Path("/kaggle/working/bicon_vs_attr_bimodgnn_t4_results.zip")
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    zf.write(out_json, arcname=out_json.name)

print(f"\nDONE in {ALL_RESULTS['total_elapsed_sec']:.1f}s! Saved: {out_json} and {zip_path}")
'''


def main():
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python", "version": "3.11"}
    nb.cells = [
        md(
            "# BiCoN+GCN (Zhou et al., CIKM 2022) vs Attr-BiModGNN (10 Seeds Kaggle GPU T4)\n\n"
            "Controlled apples-to-apples comparison on `github_core` and `github_full` ($K = 16$, 10 seeds `42..51`, strictly isolated RNG per `(model, seed)`):\n"
            "1. `BiCoN+GCN (Exact Eq.10, lr=1e-3)` — Zhou et al. (CIKM 2022) default LR, unnormalized collapse penalty $2(\\sqrt{K}-1)=6.0$.\n"
            "2. `BiCoN+GCN (Exact Eq.10, lr=5e-3)` — Matched LR/WD to remove optimizer confounder.\n"
            "3. `BiCoN+GCN + L_col_norm` — Applies our $2(\\sqrt{K}-1)$ collapse normalization directly to BiCoN.\n"
            "4. `BiCoN+GCN + L_col_norm + Center` — Applies BOTH our collapse normalization and MiniLM centering to BiCoN.\n"
            "5. `V1_fair + Centering (Minimal)` — Recommended parsimonious Attr-BiModGNN.\n"
            "6. `Attr-BiModGNN-v2 (Full)` — Full Gated SVD + Centering + Warm-up MI."
        ),
        code(CELL1),
        code(CELL2),
        code(CELL3),
    ]
    OUT_NB.write_text(nbf.writes(nb), encoding="utf-8")
    # Syntax self-check on all code cells
    for i, c in enumerate(nb.cells):
        if c.cell_type == "code":
            compile(c.source, f"cell_{i}", "exec")
    print(f"Built & syntax-checked: {OUT_NB} ({OUT_NB.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
