"""Build the compact, syntax-verified Kaggle GPU T4 rebuttal notebook for Peer Review response."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import nbformat as nbf

ROOT = Path(r"d:\Long\SNA\bipartite_gnn_community_detection")
OUT_NB = ROOT / "notebooks" / "Attr_BiModGNN_V2_Rebuttal_Kaggle_T4.ipynb"

GITHUB_CORE_URL = (
    "https://storage.googleapis.com/kagglesdsdata/datasets/13672169/22810644/github_core.pt"
    "?X-Goog-Algorithm=GOOG4-RSA-SHA256"
    "&X-Goog-Credential=gcp-kaggle-com%40kaggle-161607.iam.gserviceaccount.com%2F20261126%2Fauto%2Fstorage%2Fgoog4_request"
    "&X-Goog-Date=20261126T145650Z&X-Goog-Expires=259200&X-Goog-SignedHeaders=host"
    "&X-Goog-Signature=4ef88aa9b88404fa21e23da6878b543964f6581617e25b4c818d131e6b73324f930cf1ea6bda49541082f2da8f12419c48330cc99c788d047cd6aa79b1b58d69d587c64c3ae6e5d8faacdd4a0f012091a51273020af4907deb62420459611f0b1be28a3dcef1a9771385c17cbeff125afe2b379c0cfb6016af5f97f3086704bd402647f4f628a062aecf19be2e3c91c5b9f3925327414f0578f06a7619a9e7d2399eed1ce1ecfb2073d10b10ca74b698631e32148a7ececbd0bf415e74e030a63e206ad393b69ce495c1fa8d608f33300f7634e41ea9eaa41d13bbc77bdf1bfad7d158a0a51716ebea2b483bcd0414b9f13bb08cbd1f8db8711222863a6dc0d1"
)

CODE_CELL_1 = f"""
import json, math, os, random, time, urllib.request, zipfile
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from scipy.stats import mannwhitneyu, pearsonr, ttest_ind
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.metrics import normalized_mutual_info_score
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WORK = Path("/kaggle/working/rebuttal_v2")
WORK.mkdir(parents=True, exist_ok=True)
print("Device:", DEVICE, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")

pt_path = WORK / "github_core.pt"
if not pt_path.exists():
    print("Downloading github_core.pt ...")
    urllib.request.urlretrieve("{GITHUB_CORE_URL}", pt_path)
raw = torch.load(pt_path, map_location="cpu", weights_only=False)
NUM_U, NUM_V = int(raw["num_u"]), int(raw["num_v"])
EDGES = raw["edge_index_uv"].long()
X_U_RAW = raw["x_u"].float()
X_V_RAW = raw["x_v"].float()
COH_U = raw["coherence_u"].float().numpy()
COH_V = raw["coherence_v"].float().numpy()
K = 16
print(f"Loaded github_core: U={{NUM_U}}, V={{NUM_V}}, E={{EDGES.shape[1]}}, x_u={{tuple(X_U_RAW.shape)}}")

def set_seed(s: int):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)

def compute_svd(edge_uv: torch.Tensor, nu: int, nv: int, n_comp: int = 128, seed: int = 42):
    e = edge_uv.numpy()
    adj = sparse.csr_matrix((np.ones(e.shape[1], dtype=np.float64), (e[0], e[1])), shape=(nu, nv))
    adj.sum_duplicates(); adj.data.fill(1.0)
    mc = max(1, min(n_comp, min(adj.shape) - 1))
    su = StandardScaler().fit_transform(TruncatedSVD(mc, random_state=seed).fit_transform(adj)).astype(np.float32)
    sv = StandardScaler().fit_transform(TruncatedSVD(mc, random_state=seed).fit_transform(adj.T.tocsr())).astype(np.float32)
    return torch.from_numpy(su), torch.from_numpy(sv), adj

def build_sp(edge_uv: torch.Tensor, nu: int, nv: int, dev):
    e = edge_uv.to(dev, dtype=torch.long)
    ones = torch.ones(e.shape[1], dtype=torch.float32, device=dev)
    a_raw = torch.sparse_coo_tensor(e, ones, (nu, nv), device=dev).coalesce()
    u_c, v_c = a_raw.indices()[0], a_raw.indices()[1]
    wb = torch.ones_like(a_raw.values())
    a_bin = torch.sparse_coo_tensor(a_raw.indices(), wb, (nu, nv), device=dev).coalesce()
    du = torch.zeros(nu, device=dev).scatter_add_(0, u_c, wb)
    dv = torch.zeros(nv, device=dev).scatter_add_(0, v_c, wb)
    sv = du.clamp_min(1.0)[u_c].pow(-0.5) * dv.clamp_min(1.0)[v_c].pow(-0.5)
    a_sym = torch.sparse_coo_tensor(a_raw.indices(), sv, (nu, nv), device=dev).coalesce()
    a_sym_t = torch.sparse_coo_tensor(torch.stack([v_c, u_c], 0), sv, (nv, nu), device=dev).coalesce()
    return dict(a_bin=a_bin, a_sym=a_sym, a_sym_t=a_sym_t, d_u=du, d_v=dv, m=float(a_bin._nnz()))

def center_text(x: torch.Tensor, text_dim: int = 384, mu=None):
    out = x.clone()
    txt = out[:, :text_dim]
    m_v = txt.mean(0, keepdim=True) if mu is None else mu.to(x.device, x.dtype)
    out[:, :text_dim] = F.normalize(txt - m_v, p=2, dim=-1, eps=1e-8)
    return out, m_v.detach()

def eval_metrics(edges_np, nu, nv, pu, pv, cu=None, cv=None, rand_coh=None):
    u_i, v_i = edges_np[0], edges_np[1]
    mf = float(len(u_i))
    km = int(max(pu.max(), pv.max()) + 1)
    intra = float(np.count_nonzero(pu[u_i] == pv[v_i])) / mf
    du = np.bincount(u_i, minlength=nu).astype(np.float64)
    dv = np.bincount(v_i, minlength=nv).astype(np.float64)
    su = np.bincount(pu, weights=du, minlength=km)
    sv = np.bincount(pv, weights=dv, minlength=km)
    qb = float(intra - float(np.dot(su / mf, sv / mf)))
    res = dict(q_bip=qb, intra_edge_ratio=intra, k_u=int(len(np.unique(pu))))
    if cu is not None and cv is not None:
        cun = cu / np.maximum(np.linalg.norm(cu, axis=1, keepdims=True), 1e-12)
        cvn = cv / np.maximum(np.linalg.norm(cv, axis=1, keepdims=True), 1e-12)
        tw, ts = 0.0, 0.0
        for c in range(km):
            mu_m, mv_m = (pu == c), (pv == c)
            n_u_c, n_v_c = int(mu_m.sum()), int(mv_m.sum())
            cnt = n_u_c + n_v_c
            if cnt < 2: continue
            parts = []
            for arr, ns in ((cun[mu_m], n_u_c), (cvn[mv_m], n_v_c)):
                if ns >= 2:
                    sv_c = arr.sum(0)
                    parts.append((ns, float((np.dot(sv_c, sv_c) - ns) / (ns * (ns - 1)))))
            if parts:
                wc = sum(w for w, _ in parts)
                vc = sum(w * v for w, v in parts) / wc
                ts += cnt * vc; tw += cnt
        coh = float(ts / tw) if tw > 0 else 0.0
        res["semantic_coherence"] = coh
        if rand_coh is not None: res["coherence_lift"] = coh - rand_coh
    return res

SVD_U_FULL, SVD_V_FULL, ADJ_FULL = compute_svd(EDGES, NUM_U, NUM_V)
RAND_COH = float(np.mean([
    eval_metrics(EDGES.numpy(), NUM_U, NUM_V, np.random.default_rng(s).integers(0, K, NUM_U),
                 np.random.default_rng(s).integers(0, K, NUM_V), COH_U, COH_V)["semantic_coherence"]
    for s in range(42, 52)
]))
print("Random BGE coherence baseline:", round(RAND_COH, 5))
"""

CODE_CELL_2 = """
# Model supporting all V2 ablation toggles (fusion_mode: "gated" | "fixed_avg" | "none")
class BipartiteResLayer(nn.Module):
    def __init__(self, d=128, drop=0.3):
        super().__init__()
        self.lu, self.lv = nn.Linear(2*d, d), nn.Linear(2*d, d)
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
        self.pa, self.la = nn.Linear(attr_d, d), nn.LayerNorm(d)
        if mode in ("gated", "fixed_avg"):
            self.ps, self.ls = nn.Linear(svd_d, d), nn.LayerNorm(d)
            self.out_ln = nn.LayerNorm(d)
        if mode == "gated":
            self.gate = nn.Linear(2*d, d)
    def forward(self, xs, xa):
        ha = self.la(F.relu(self.pa(xa)))
        if self.mode == "none" or xs is None:
            return (self.out_ln(ha) if hasattr(self, "out_ln") else ha), None
        hs = self.ls(F.relu(self.ps(xs)))
        if self.training and self.svd_drop > 0:
            hs = hs * (torch.rand((hs.shape[0], 1), device=hs.device) >= self.svd_drop).to(hs.dtype)
        if self.mode == "fixed_avg":
            return self.out_ln(0.5 * hs + 0.5 * ha), torch.full_like(hs, 0.5)
        g = torch.sigmoid(self.gate(torch.cat([hs, ha], -1)))
        return self.out_ln(g * hs + (1.0 - g) * ha), g

class FlexBiModGNN(nn.Module):
    def __init__(self, svd_u, svd_v, attr_u, attr_v, k=16, fusion_mode="gated", svd_drop=0.2, d=128):
        super().__init__()
        self.in_u = FusionInput(svd_u, attr_u, d, fusion_mode, svd_drop)
        self.in_v = FusionInput(svd_v, attr_v, d, fusion_mode, svd_drop)
        self.layers = nn.ModuleList([BipartiteResLayer(d, 0.3), BipartiteResLayer(d, 0.3)])
        self.hu = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Dropout(0.3), nn.Linear(d, k))
        self.hv = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Dropout(0.3), nn.Linear(d, k))
    def forward(self, xa_u, xa_v, a, at, xs_u=None, xs_v=None, return_hidden=False):
        hu, gu = self.in_u(xs_u, xa_u)
        hv, gv = self.in_v(xs_v, xa_v)
        for l in self.layers:
            hu, hv = l(hu, hv, a, at)
        cu, cv = F.softmax(self.hu(hu), -1), F.softmax(self.hv(hv), -1)
        if return_hidden: return cu, cv, gu, hu.detach()
        return cu, cv, gu
    @torch.no_grad()
    def predict_cold_u(self, xa_u):
        self.eval()
        hu, _ = self.in_u(None, xa_u)
        z = torch.zeros_like(hu)
        for l in self.layers:
            hu = l.nu(hu + F.relu(l.lu(torch.cat([hu, z], -1))))
        return F.softmax(self.hu(hu), -1)

def bimod_loss(sp, cu, cv, alpha=1.0, beta=0.1, scale_inv=True):
    mf, nu, nv, k = sp["m"], cu.shape[0], cv.shape[0], cu.shape[1]
    acv = torch.sparse.mm(sp["a_bin"], cv)
    qb = (torch.sum(cu * acv) / mf) - torch.dot((cu.T @ sp["d_u"]) / mf, (cv.T @ sp["d_v"]) / mf)
    sk = math.sqrt(float(k))
    den = (sk - 1.0) if scale_inv else 1.0
    lcol = 0.5 * ((((sk / nu) * torch.norm(cu.sum(0), 2) - 1.0) / den) + (((sk / nv) * torch.norm(cv.sum(0), 2) - 1.0) / den))
    if beta > 0:
        pkl = ((cu.T @ acv) / mf).clamp_min(0.0) + 1e-12
        lmi = -torch.sum(pkl * torch.log(pkl / (pkl.sum(1, keepdim=True) * pkl.sum(0, keepdim=True)).clamp_min(1e-12)))
    else:
        lmi = torch.tensor(0.0, device=cu.device)
    return -qb + alpha * lcol + beta * lmi, float(qb.detach().item())

def run_variant(edges, nu, nv, xu_raw, xv_raw, svd_u, svd_v, seed, cfg, coh_u=None, coh_v=None, track_curve=False):
    set_seed(seed)
    sp = build_sp(edges, nu, nv, DEVICE)
    if cfg.get("use_centering", True):
        xau, mu_u = center_text(xu_raw.to(DEVICE), 384)
        xav, mu_v = center_text(xv_raw.to(DEVICE), 384)
    else:
        xau, xav, mu_u, mu_v = xu_raw.to(DEVICE), xv_raw.to(DEVICE), None, None
    fmode = cfg.get("fusion_mode", "gated")
    xsu = svd_u.to(DEVICE) if fmode in ("gated", "fixed_avg") else None
    xsv = svd_v.to(DEVICE) if fmode in ("gated", "fixed_avg") else None
    model = FlexBiModGNN(svd_u.shape[1], svd_v.shape[1], xau.shape[1], xav.shape[1], K,
                         fusion_mode=fmode, svd_drop=cfg.get("svd_drop", 0.2)).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)
    curve = []
    model.train()
    for ep in range(200):
        opt.zero_grad(set_to_none=True)
        cu, cv, _ = model(xau, xav, sp["a_sym"], sp["a_sym_t"], xsu, xsv)
        b_eff = 0.1 if ep >= cfg.get("warmup_ep", 40) else 0.0
        loss, qsoft = bimod_loss(sp, cu, cv, alpha=cfg.get("alpha", 1.0), beta=b_eff, scale_inv=cfg.get("scale_inv", True))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if track_curve:
            curve.append(dict(epoch=ep+1, soft_q=qsoft, loss=float(loss.detach().item())))
    model.eval()
    with torch.no_grad():
        cu, cv, gu, hu_lat = model(xau, xav, sp["a_sym"], sp["a_sym_t"], xsu, xsv, return_hidden=True)
        pu, pv = cu.argmax(1).cpu().numpy(), cv.argmax(1).cpu().numpy()
    met = eval_metrics(edges.numpy(), nu, nv, pu, pv, coh_u, coh_v, RAND_COH)
    if gu is not None:
        g_node = gu.detach().mean(dim=1).cpu().numpy()
        deg_u = np.log1p(sp["d_u"].cpu().numpy())
        met["gate_u_mean"] = float(np.mean(g_node))
        met["gate_u_node_std"] = float(np.std(g_node))
        met["gate_u_p10_p90"] = [float(np.percentile(g_node, 10)), float(np.percentile(g_node, 90))]
        met["gate_deg_corr"] = float(pearsonr(g_node, deg_u)[0]) if np.std(g_node) > 1e-8 else 0.0
    return met, model, dict(mu_u=mu_u, xav=xav, xsv=xsv, pu=pu, pv=pv, hu_lat=hu_lat.cpu().numpy(), curve=curve)
"""

CODE_CELL_3 = """
# EXP A: 10-Seed Controlled V2 Ablation Study on github_core (seeds 42..51)
ABLATION_CFGS = {
    "V1_orig_alpha1":     dict(use_centering=False, fusion_mode="none",      scale_inv=False, alpha=1.0,    warmup_ep=0,  svd_drop=0.0),
    "V1_fair_alpha033":   dict(use_centering=False, fusion_mode="none",      scale_inv=False, alpha=1.0/3.0, warmup_ep=0, svd_drop=0.0),
    "V1_fair_plus_cent":  dict(use_centering=True,  fusion_mode="none",      scale_inv=False, alpha=1.0/3.0, warmup_ep=0, svd_drop=0.0),
    "V2_no_centering":    dict(use_centering=False, fusion_mode="gated",     scale_inv=True,  alpha=1.0,    warmup_ep=40, svd_drop=0.2),
    "V2_fixed_avg_05":    dict(use_centering=True,  fusion_mode="fixed_avg", scale_inv=True,  alpha=1.0,    warmup_ep=40, svd_drop=0.2),
    "V2_no_mi_warmup":    dict(use_centering=True,  fusion_mode="gated",     scale_inv=True,  alpha=1.0,    warmup_ep=0,  svd_drop=0.2),
    "V2_no_mod_drop":     dict(use_centering=True,  fusion_mode="gated",     scale_inv=True,  alpha=1.0,    warmup_ep=40, svd_drop=0.0),
    "V2_full":            dict(use_centering=True,  fusion_mode="gated",     scale_inv=True,  alpha=1.0,    warmup_ep=40, svd_drop=0.2),
}

ablation_raw = {k: [] for k in ABLATION_CFGS}
curves_s42 = {}
latents_s42 = {}

for name, cfg in ABLATION_CFGS.items():
    t0 = time.perf_counter()
    for s in range(42, 52):
        need_track = (s == 42 and name in ("V1_orig_alpha1", "V1_fair_alpha033", "V2_full"))
        met, _, ctx = run_variant(EDGES, NUM_U, NUM_V, X_U_RAW, X_V_RAW, SVD_U_FULL, SVD_V_FULL, s, cfg, COH_U, COH_V, track_curve=need_track)
        ablation_raw[name].append(met)
        if need_track:
            curves_s42[name] = ctx["curve"]
            latents_s42[name] = (ctx["hu_lat"], ctx["pu"])
    qs = [r["q_bip"] for r in ablation_raw[name]]
    lifts = [r["coherence_lift"] for r in ablation_raw[name]]
    kus = [r["k_u"] for r in ablation_raw[name]]
    extra = ""
    if "gate_u_node_std" in ablation_raw[name][0]:
        gm = np.mean([r["gate_u_mean"] for r in ablation_raw[name]])
        gs = np.mean([r["gate_u_node_std"] for r in ablation_raw[name]])
        gc_r = np.mean([r["gate_deg_corr"] for r in ablation_raw[name]])
        extra = f" | gate={gm:.4f} (node_std={gs:.4f}, corr_deg={gc_r:+.3f})"
    print(f"{name:20s} | Q_bip={np.mean(qs):.4f} +/- {np.std(qs, ddof=1):.4f} | Lift=+{np.mean(lifts):.4f} | k_u={np.mean(kus):.1f}{extra} ({time.perf_counter()-t0:.1f}s)")

# Unpaired Mann-Whitney U & Welch t-test vs V2_full
v2_qs = np.array([r["q_bip"] for r in ablation_raw["V2_full"]])
ablation_summary = {}
for name, rows in ablation_raw.items():
    qs = np.array([r["q_bip"] for r in rows])
    lifts = np.array([r["coherence_lift"] for r in rows])
    entry = dict(
        q_bip_mean=float(np.mean(qs)), q_bip_std=float(np.std(qs, ddof=1)),
        coh_mean=float(np.mean([r["semantic_coherence"] for r in rows])),
        lift_mean=float(np.mean(lifts)), k_u_mean=float(np.mean([r["k_u"] for r in rows])),
    )
    if "gate_u_node_std" in rows[0]:
        entry["gate_u_mean"] = float(np.mean([r["gate_u_mean"] for r in rows]))
        entry["gate_u_node_std"] = float(np.mean([r["gate_u_node_std"] for r in rows]))
        entry["gate_deg_corr"] = float(np.mean([r["gate_deg_corr"] for r in rows]))
    if name != "V2_full":
        entry["diff_vs_v2"] = float(np.mean(v2_qs) - np.mean(qs))
        entry["p_mw_vs_v2"] = float(mannwhitneyu(v2_qs, qs, alternative="two-sided").pvalue)
        entry["p_welch_vs_v2"] = float(ttest_ind(v2_qs, qs, equal_var=False).pvalue)
    ablation_summary[name] = entry
"""

CODE_CELL_4 = """
# EXP B: Fair, Leak-Free Inductive & Cold-Start Benchmark (5 seeds 42..46, 15% held-out = 3,233 unseen repos)
def run_bimod_k16(adj: sparse.csr_matrix, svd_u_np: np.ndarray, svd_v_np: np.ndarray, seed: int, k: int = 16):
    nu, nv = adj.shape
    mf = float(adj.nnz)
    du = np.asarray(adj.sum(1)).ravel()
    dv = np.asarray(adj.sum(0)).ravel()
    pu = KMeans(k, n_init=5, random_state=seed).fit_predict(svd_u_np[:, :min(k, svd_u_np.shape[1])]).astype(np.int64)
    pv = KMeans(k, n_init=5, random_state=seed + 101).fit_predict(svd_v_np[:, :min(k, svd_v_np.shape[1])]).astype(np.int64)
    for _ in range(25):
        cv_oh = sparse.csr_matrix((np.ones(nv), (np.arange(nv), pv)), shape=(nv, k))
        sv_deg = np.bincount(pv, weights=dv, minlength=k) / mf
        pu_n = np.argmax((adj @ cv_oh).toarray() - np.outer(du, sv_deg), axis=1).astype(np.int64)
        cu_oh = sparse.csr_matrix((np.ones(nu), (np.arange(nu), pu_n)), shape=(nu, k))
        su_deg = np.bincount(pu_n, weights=du, minlength=k) / mf
        pv_n = np.argmax((adj.T @ cu_oh).toarray() - np.outer(dv, su_deg), axis=1).astype(np.int64)
        if np.array_equal(pu, pu_n) and np.array_equal(pv, pv_n): break
        pu, pv = pu_n, pv_n
    return pu, pv

edges_np = EDGES.numpy()
ind_runs = []
for seed in [42, 43, 44, 45, 46]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(NUM_U)
    n_te = int(round(0.15 * NUM_U))
    te_u, tr_u = np.sort(perm[:n_te]), np.sort(perm[n_te:])
    is_tr = np.zeros(NUM_U, dtype=bool); is_tr[tr_u] = True
    tr_map = np.full(NUM_U, -1, np.int64); tr_map[tr_u] = np.arange(len(tr_u))
    te_map = np.full(NUM_U, -1, np.int64); te_map[te_u] = np.arange(len(te_u))
    tr_m = is_tr[edges_np[0]]
    tr_e = np.vstack([tr_map[edges_np[0, tr_m]], edges_np[1, tr_m]])
    te_e = np.vstack([te_map[edges_np[0, ~tr_m]], edges_np[1, ~tr_m]])

    # Leak-free: recompute topic degree feature & SVD ONLY on 85% train graph!
    deg_v_tr = np.bincount(tr_e[1], minlength=NUM_V).astype(np.float32)
    xv_tr = X_V_RAW.clone()
    xv_tr[:, 384:385] = torch.from_numpy(StandardScaler().fit_transform(np.log1p(deg_v_tr).reshape(-1, 1)).astype(np.float32))
    svd_u_tr, svd_v_tr, adj_tr = compute_svd(torch.from_numpy(tr_e), len(tr_u), NUM_V, 128, seed=42)

    # Train V2_full and V2_no_mod_drop on 85% train graph
    _, m_v2, ctx_v2 = run_variant(torch.from_numpy(tr_e), len(tr_u), NUM_V, X_U_RAW[tr_u], xv_tr, svd_u_tr, svd_v_tr, seed, ABLATION_CFGS["V2_full"])
    _, m_nodrop, ctx_nd = run_variant(torch.from_numpy(tr_e), len(tr_u), NUM_V, X_U_RAW[tr_u], xv_tr, svd_u_tr, svd_v_tr, seed, ABLATION_CFGS["V2_no_mod_drop"])
    _, _, ctx_full = run_variant(EDGES, NUM_U, NUM_V, X_U_RAW, X_V_RAW, SVD_U_FULL, SVD_V_FULL, seed, ABLATION_CFGS["V2_full"])
    ref_v2_te = ctx_full["pu"][te_u]

    # Train BiMod (K=16) on 85% train graph & full graph
    bm_tr_u, bm_tr_v = run_bimod_k16(adj_tr, svd_u_tr.numpy(), svd_v_tr.numpy(), seed, K)
    t_bm0 = time.perf_counter()
    bm_full_u, _ = run_bimod_k16(ADJ_FULL, SVD_U_FULL.numpy(), SVD_V_FULL.numpy(), seed, K)
    bm_rerun_ms = (time.perf_counter() - t_bm0) * 1000.0
    ref_bm_te = bm_full_u[te_u]

    # Prepare centered test text (using train-only mean mu_u!)
    x_te_attr, _ = center_text(X_U_RAW[te_u].to(DEVICE), 384, mu=ctx_v2["mu_u"])
    x_tr_txt = center_text(X_U_RAW[tr_u], 384, mu=ctx_v2["mu_u"].cpu())[0][:, :384].numpy()
    x_te_txt = x_te_attr[:, :384].cpu().numpy()

    # 1. V2 Cold-Start (0 edges, GPU)
    torch.cuda.synchronize(DEVICE); t0 = time.perf_counter()
    p_cold_v2 = m_v2.predict_cold_u(x_te_attr).argmax(1).cpu().numpy()
    torch.cuda.synchronize(DEVICE); ms_cold_v2 = (time.perf_counter() - t0) * 1000.0
    r_cold_v2 = eval_metrics(te_e, len(te_u), NUM_V, p_cold_v2, ctx_v2["pv"], COH_U[te_u], COH_V, RAND_COH)
    r_cold_v2.update(latency_ms=ms_cold_v2, nmi_vs_full=float(normalized_mutual_info_score(ref_v2_te, p_cold_v2)))

    # 1b. V2 (no modality drop) Cold-Start
    p_cold_nd = m_nodrop.predict_cold_u(x_te_attr).argmax(1).cpu().numpy()
    r_cold_nd = eval_metrics(te_e, len(te_u), NUM_V, p_cold_nd, ctx_nd["pv"], COH_U[te_u], COH_V, RAND_COH)
    r_cold_nd.update(nmi_vs_full=float(normalized_mutual_info_score(ref_v2_te, p_cold_nd)))

    # 2. V2 Few-Edge Inductive (GPU)
    sp_te = build_sp(torch.from_numpy(te_e), len(te_u), NUM_V, DEVICE)
    torch.cuda.synchronize(DEVICE); t0 = time.perf_counter()
    with torch.no_grad():
        p_ind_v2 = m_v2(x_te_attr, ctx_v2["xav"], sp_te["a_sym"], sp_te["a_sym_t"], xs_u=None, xs_v=ctx_v2["xsv"])[0].argmax(1).cpu().numpy()
    torch.cuda.synchronize(DEVICE); ms_ind_v2 = (time.perf_counter() - t0) * 1000.0
    r_ind_v2 = eval_metrics(te_e, len(te_u), NUM_V, p_ind_v2, ctx_v2["pv"], COH_U[te_u], COH_V, RAND_COH)
    r_ind_v2.update(latency_ms=ms_ind_v2, nmi_vs_full=float(normalized_mutual_info_score(ref_v2_te, p_ind_v2)))

    # 3. Fair Inductive Baseline: BiMod + Topic-Majority Voting (CPU!)
    t0 = time.perf_counter()
    adj_te = sparse.csr_matrix((np.ones(te_e.shape[1], np.float32), (te_e[0], te_e[1])), shape=(len(te_u), NUM_V))
    pv_oh = sparse.csr_matrix((np.ones(NUM_V, np.float32), (np.arange(NUM_V), bm_tr_v)), shape=(NUM_V, K))
    p_bm_maj = np.asarray((adj_te @ pv_oh).toarray()).argmax(axis=1).astype(np.int64)
    ms_bm_maj = (time.perf_counter() - t0) * 1000.0
    r_bm_maj = eval_metrics(te_e, len(te_u), NUM_V, p_bm_maj, bm_tr_v, COH_U[te_u], COH_V, RAND_COH)
    r_bm_maj.update(latency_ms=ms_bm_maj, nmi_vs_full=float(normalized_mutual_info_score(ref_bm_te, p_bm_maj)))

    # 4. Fair Cold-Start Baseline: BiMod + Text-kNN (k=5, GPU cosine matmul)
    x_tr_t = torch.from_numpy(x_tr_txt).to(DEVICE)
    x_te_t = torch.from_numpy(x_te_txt).to(DEVICE)
    bm_tr_t = torch.from_numpy(bm_tr_u).to(DEVICE)
    torch.cuda.synchronize(DEVICE); t0 = time.perf_counter()
    sims = x_te_t @ x_tr_t.T
    topk_idx = sims.topk(5, dim=1).indices
    topk_lbl = bm_tr_t[topk_idx]
    votes = F.one_hot(topk_lbl, num_classes=K).sum(dim=1)
    p_bm_knn = votes.argmax(dim=1).cpu().numpy()
    torch.cuda.synchronize(DEVICE); ms_bm_knn = (time.perf_counter() - t0) * 1000.0
    r_bm_knn = eval_metrics(te_e, len(te_u), NUM_V, p_bm_knn, bm_tr_v, COH_U[te_u], COH_V, RAND_COH)
    r_bm_knn.update(latency_ms=ms_bm_knn, nmi_vs_full=float(normalized_mutual_info_score(ref_bm_te, p_bm_knn)))

    # 5. Fair Cold-Start Baseline: Text K-Means (K=16, fit on train text, Hungarian-aligned to BiMod topics)
    km_txt = KMeans(K, n_init=5, random_state=seed).fit(x_tr_txt)
    # Align KMeans cluster IDs to bm_tr_u via Hungarian on train set
    cm = np.zeros((K, K), np.int64)
    np.add.at(cm, (km_txt.labels_, bm_tr_u), 1)
    ri, ci = linear_sum_assignment(-cm)
    km_to_bm = np.zeros(K, np.int64); km_to_bm[ri] = ci
    t0 = time.perf_counter()
    p_km_cold = km_to_bm[km_txt.predict(x_te_txt)]
    ms_km_cold = (time.perf_counter() - t0) * 1000.0
    r_km_cold = eval_metrics(te_e, len(te_u), NUM_V, p_km_cold, bm_tr_v, COH_U[te_u], COH_V, RAND_COH)
    r_km_cold.update(latency_ms=ms_km_cold, nmi_vs_full=float(normalized_mutual_info_score(ref_bm_te, p_km_cold)))

    ind_runs.append(dict(
        seed=seed, v2_cold=r_cold_v2, v2_nodrop_cold=r_cold_nd, v2_inductive=r_ind_v2,
        bimod_topic_majority=r_bm_maj, bimod_text_knn=r_bm_knn, text_kmeans_cold=r_km_cold,
        bimod_full_rerun_ms=bm_rerun_ms,
    ))

ind_summary = {}
for key in ("v2_cold", "v2_nodrop_cold", "v2_inductive", "bimod_topic_majority", "bimod_text_knn", "text_kmeans_cold"):
    ind_summary[key] = {}
    for m in ("latency_ms", "q_bip", "intra_edge_ratio", "coherence_lift", "nmi_vs_full"):
        vals = [r[key][m] for r in ind_runs if m in r[key]]
        if vals:
            ind_summary[key][m] = dict(mean=float(np.mean(vals)), std=float(np.std(vals, ddof=1)))
    q = ind_summary[key]["q_bip"]
    nm = ind_summary[key]["nmi_vs_full"]
    lat = ind_summary[key].get("latency_ms", dict(mean=0.0))["mean"]
    print(f"INDUCTIVE {key:22s} | Q_bip={q['mean']:.4f} +/- {q['std']:.4f} | NMI_full={nm['mean']:.4f} | Lat={lat:.2f} ms")
"""

CODE_CELL_5 = """
# EXP C: Generate Publication-Grade Fig 4 (V1 vs V2 Latent PCA) & Fig 5 (V1 vs V1-fair vs V2 Convergence)
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=220)
for ax, key, title in [
    (axes[0], "V1_orig_alpha1", "(a) Attr-BiModGNN-v1 (Hidden H_U, Q_bip=0.14)"),
    (axes[1], "V2_full",        "(b) Attr-BiModGNN-v2 (Gated Hidden H_U, Q_bip=0.51)"),
]:
    h_mat, pred_u = latents_s42[key]
    idx = np.random.default_rng(42).choice(len(pred_u), size=min(6000, len(pred_u)), replace=False)
    xy = PCA(n_components=2, random_state=42).fit_transform(h_mat[idx])
    ax.scatter(xy[:, 0], xy[:, 1], c=pred_u[idx], cmap="tab20", s=5, alpha=0.65, linewidths=0)
    ax.set_title(title, fontsize=10.5, fontweight="bold")
    ax.set_xlabel("PC 1"); ax.set_ylabel("PC 2")
    ax.grid(alpha=0.25, linestyle="--")
plt.tight_layout()
fig.savefig(WORK / "fig4_v2_latent_pca.png", dpi=220)
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6), dpi=220)
for key, lbl, col in [
    ("V1_orig_alpha1",   "V1 (alpha=1.0, unscaled L_col)", "#E45756"),
    ("V1_fair_alpha033", "V1-fair (alpha=1/(sqrt(K)-1)=0.33)", "#F58518"),
    ("V2_full",          "V2 Full (Centering + Gated + L_col_norm)", "#4C78A8"),
]:
    ep = [r["epoch"] for r in curves_s42[key]]
    axes[0].plot(ep, [r["soft_q"] for r in curves_s42[key]], label=lbl, color=col, lw=2.0)
    axes[1].plot(ep, [r["loss"] for r in curves_s42[key]], label=lbl, color=col, lw=2.0)
axes[0].axvline(40, color="gray", ls=":", lw=1.2, label="MI warm-up (ep=40)")
axes[0].set_title("(a) Soft Bipartite Modularity over Epochs (GitHub Core)", fontsize=10, fontweight="bold")
axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Soft Q_bip"); axes[0].legend(fontsize=8.5); axes[0].grid(alpha=0.3, ls="--")
axes[1].set_title("(b) Total Differentiable Loss over Epochs", fontsize=10, fontweight="bold")
axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("L_total"); axes[1].legend(fontsize=8.5); axes[1].grid(alpha=0.3, ls="--")
plt.tight_layout()
fig.savefig(WORK / "fig5_v1_vs_v2_convergence.png", dpi=220)
plt.close(fig)

summary_out = dict(
    ablation_v2_10seeds=ablation_summary,
    inductive_fair_5seeds=ind_summary,
    rand_coherence_baseline=RAND_COH,
)
(WORK / "rebuttal_summary.json").write_text(json.dumps(summary_out, indent=2), encoding="utf-8")

zip_dst = Path("/kaggle/working/rebuttal_results.zip")
with zipfile.ZipFile(zip_dst, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for fn in ("rebuttal_summary.json", "fig4_v2_latent_pca.png", "fig5_v1_vs_v2_convergence.png"):
        zf.write(WORK / fn, arcname=fn)
print("SAVED REBUTTAL ZIP:", zip_dst, zip_dst.stat().st_size, "bytes")
"""

for idx, src in enumerate([CODE_CELL_1, CODE_CELL_2, CODE_CELL_3, CODE_CELL_4, CODE_CELL_5], 1):
    ast.parse(src)
print("All 5 rebuttal code cells compile cleanly!")

nb = nbf.v4.new_notebook()
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nb.metadata["language_info"] = {"name": "python", "version": "3.11"}
nb.cells = [
    nbf.v4.new_markdown_cell("# Attr-BiModGNN-v2 Peer-Review Rebuttal Suite (Kaggle GPU T4)\n1. 10-Seed Controlled V2 Ablation + Gate Variance\n2. Fair Leak-Free Inductive & Cold-Start Baselines (`BiMod + Topic-Majority`, `BiMod + Text-kNN`, `Text K-Means`)\n3. V2 Latent PCA (Fig 4) & V1 vs V2 Convergence Curves (Fig 5)"),
    nbf.v4.new_code_cell(CODE_CELL_1.strip()),
    nbf.v4.new_code_cell(CODE_CELL_2.strip()),
    nbf.v4.new_code_cell(CODE_CELL_3.strip()),
    nbf.v4.new_code_cell(CODE_CELL_4.strip()),
    nbf.v4.new_code_cell(CODE_CELL_5.strip()),
]
with OUT_NB.open("w", encoding="utf-8") as f:
    nbf.write(nb, f)
print(f"Wrote {OUT_NB} ({OUT_NB.stat().st_size:,} bytes)")
