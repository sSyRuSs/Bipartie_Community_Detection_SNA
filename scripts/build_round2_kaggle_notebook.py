"""Build Round 2 peer-review final verification notebook for Kaggle GPU T4:
1. Downstream Topic Recommendation (Link Prediction: Recall@10, NDCG@10 on 15% held-out edges of github_core, 5 seeds)
   comparing Attr-BiModGNN-v2 (soft C_U C_V^T & latent H_U H_V^T) vs BiMod-BRIM (K=16), TruncatedSVD(128), and Popularity.
2. Strictly Leak-Free Zero-Edge Cold-Start (column 408 log1p(degree_u) masked to 0.0 on unseen test repos, 5 seeds).
3. Unified 10-seed github_core BiMod-BRIM (K=16) + Levene variance test + exact Mann-Whitney U (Holm-Bonferroni)
   + Size-matched random Coherence baseline.
"""
from __future__ import annotations

import ast
from pathlib import Path
import nbformat as nbf

ROOT = Path(r"d:\Long\SNA\bipartite_gnn_community_detection")
OUT_NB = ROOT / "notebooks" / "Attr_BiModGNN_V2_Round2_Final_T4.ipynb"

GITHUB_CORE_URL = (
    "https://storage.googleapis.com/kagglesdsdata/datasets/13672169/22810644/github_core.pt"
    "?X-Goog-Algorithm=GOOG4-RSA-SHA256"
    "&X-Goog-Credential=gcp-kaggle-com%40kaggle-161607.iam.gserviceaccount.com%2F20261128%2Fauto%2Fstorage%2Fgoog4_request"
    "&X-Goog-Date=20261128T101425Z&X-Goog-Expires=259200&X-Goog-SignedHeaders=host"
    "&X-Goog-Signature=6ae9c1914fb1b412efd18a2352884b085f2c3352ba1d7b1eb960f174017f211e5363c7d40b9606fde0f6e2139bb95e468c1465af253dd8aa7b4fdf1734045d131547eddfab41bbffee09f9cf564947033435c3338ece99e2771be3fd9c0c647c432422df9f869419dc04b4338da3b36456ab62d926f6bae5bb850ceab167545ddbea7fc6ca0b2403d4df3d43e9274cbc9c0a0357e4330b59b9d4a2105828693c0138443617e83b1e4c5733e97e787a0e1e73499bad5178bbcfb81816677ec868acbefa492a7c90818926bd1f11eef35a872b2131e0dc7b278c490f843d2f0ae1037c65813f4a2f975ff0a13da9acf8cdd3907c788ba3c59549d339d21aeb3a8c"
)

CELL_1 = f"""
import json, math, random, time, urllib.request, zipfile
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from scipy.stats import levene, mannwhitneyu, ttest_ind
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import normalized_mutual_info_score
from sklearn.preprocessing import StandardScaler

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WORK = Path("/kaggle/working/round2_v2")
WORK.mkdir(parents=True, exist_ok=True)
print("Device:", DEVICE, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")

pt_path = WORK / "github_core.pt"
if not pt_path.exists():
    urllib.request.urlretrieve("{GITHUB_CORE_URL}", pt_path)
raw = torch.load(pt_path, map_location="cpu", weights_only=False)
NUM_U, NUM_V = int(raw["num_u"]), int(raw["num_v"])
EDGES = raw["edge_index_uv"].long()
X_U_RAW = raw["x_u"].float()
X_V_RAW = raw["x_v"].float()
COH_U = raw["coherence_u"].float().numpy()
COH_V = raw["coherence_v"].float().numpy()
K = 16

def set_seed(s: int):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)

def holm(pvals):
    m = len(pvals); order = np.argsort(pvals); adj = np.zeros(m)
    rm = 0.0
    for r, i in enumerate(order):
        rm = max(rm, min(1.0, pvals[i] * (m - r)))
        adj[i] = rm
    return [float(x) for x in adj]

def compute_svd(edge_uv: torch.Tensor, nu: int, nv: int, n_comp: int = 128, seed: int = 42):
    e = edge_uv.numpy()
    adj = sparse.csr_matrix((np.ones(e.shape[1], dtype=np.float64), (e[0], e[1])), shape=(nu, nv))
    adj.sum_duplicates(); adj.data.fill(1.0)
    mc = max(1, min(n_comp, min(adj.shape) - 1))
    svd_u_mod = TruncatedSVD(mc, random_state=seed)
    su_raw = svd_u_mod.fit_transform(adj)
    sv_raw = TruncatedSVD(mc, random_state=seed).fit_transform(adj.T.tocsr())
    su = StandardScaler().fit_transform(su_raw).astype(np.float32)
    sv = StandardScaler().fit_transform(sv_raw).astype(np.float32)
    return torch.from_numpy(su), torch.from_numpy(sv), adj, svd_u_mod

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

def coh_uv_unified(cu, cv, pu, pv):
    km = int(max(pu.max(), pv.max()) + 1)
    cun = cu / np.maximum(np.linalg.norm(cu, axis=1, keepdims=True), 1e-12)
    cvn = cv / np.maximum(np.linalg.norm(cv, axis=1, keepdims=True), 1e-12)
    tw, ts = 0.0, 0.0
    for c in range(km):
        mu_m, mv_m = (pu == c), (pv == c)
        nu_c, nv_c = int(mu_m.sum()), int(mv_m.sum())
        cnt = nu_c + nv_c
        if cnt < 2: continue
        parts = []
        for arr, ns in ((cun[mu_m], nu_c), (cvn[mv_m], nv_c)):
            if ns >= 2:
                sv_c = arr.sum(0)
                parts.append((ns, float((np.dot(sv_c, sv_c) - ns) / (ns * (ns - 1)))))
        if parts:
            wc = sum(w for w, _ in parts)
            vc = sum(w * v for w, v in parts) / wc
            ts += cnt * vc; tw += cnt
    return float(ts / tw) if tw > 0 else 0.0

def eval_all(edges_np, nu, nv, pu, pv, cu=None, cv=None, seed_rand=42):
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
        coh = coh_uv_unified(cu, cv, pu, pv)
        # Size-matched random baseline: permute pu and pv preserving exact cluster size distribution!
        rng = np.random.default_rng(seed_rand)
        rand_coh = coh_uv_unified(cu, cv, rng.permutation(pu), rng.permutation(pv))
        res["semantic_coherence"] = coh
        res["size_matched_rand_coh"] = rand_coh
        res["coherence_lift"] = coh - rand_coh
    return res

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
        if mode == "gated": self.gate = nn.Linear(2*d, d)
    def forward(self, xs, xa):
        ha = self.la(F.relu(self.pa(xa)))
        if self.mode == "none" or xs is None:
            return (self.out_ln(ha) if hasattr(self, "out_ln") else ha)
        hs = self.ls(F.relu(self.ps(xs)))
        if self.training and self.svd_drop > 0:
            hs = hs * (torch.rand((hs.shape[0], 1), device=hs.device) >= self.svd_drop).to(hs.dtype)
        if self.mode == "fixed_avg": return self.out_ln(0.5 * hs + 0.5 * ha)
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
        for l in self.layers: hu, hv = l(hu, hv, a, at)
        return F.softmax(self.hu(hu), -1), F.softmax(self.hv(hv), -1), hu, hv
    @torch.no_grad()
    def predict_cold_u(self, xa_u):
        self.eval()
        hu = self.in_u(None, xa_u)
        z = torch.zeros_like(hu)
        for l in self.layers: hu = l.nu(hu + F.relu(l.lu(torch.cat([hu, z], -1))))
        return F.softmax(self.hu(hu), -1)

def train_v2(edges, nu, nv, xu_raw, xv_raw, svd_u, svd_v, seed, mode="gated", svd_drop=0.2, alpha=1.0, scale_inv=True, warmup=40, use_cent=True):
    set_seed(seed)
    sp = build_sp(edges, nu, nv, DEVICE)
    if use_cent:
        xau, mu_u = center_text(xu_raw.to(DEVICE), 384)
        xav, _ = center_text(xv_raw.to(DEVICE), 384)
    else:
        xau, xav, mu_u = xu_raw.to(DEVICE), xv_raw.to(DEVICE), None
    xsu = svd_u.to(DEVICE) if mode in ("gated", "fixed_avg") else None
    xsv = svd_v.to(DEVICE) if mode in ("gated", "fixed_avg") else None
    model = FlexBiModGNN(svd_u.shape[1], svd_v.shape[1], xau.shape[1], xav.shape[1], K, mode, svd_drop).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)
    sk = math.sqrt(float(K)); den = (sk - 1.0) if scale_inv else 1.0
    model.train()
    for ep in range(200):
        opt.zero_grad(set_to_none=True)
        cu, cv, _, _ = model(xau, xav, sp["a_sym"], sp["a_sym_t"], xsu, xsv)
        acv = torch.sparse.mm(sp["a_bin"], cv)
        qb = (torch.sum(cu * acv) / sp["m"]) - torch.dot((cu.T @ sp["d_u"]) / sp["m"], (cv.T @ sp["d_v"]) / sp["m"])
        lcol = 0.5 * ((((sk / nu) * torch.norm(cu.sum(0), 2) - 1.0) / den) + (((sk / nv) * torch.norm(cv.sum(0), 2) - 1.0) / den))
        if ep >= warmup:
            pkl = ((cu.T @ acv) / sp["m"]).clamp_min(0.0) + 1e-12
            lmi = -torch.sum(pkl * torch.log(pkl / (pkl.sum(1, keepdim=True) * pkl.sum(0, keepdim=True)).clamp_min(1e-12)))
        else:
            lmi = 0.0
        (-qb + alpha * lcol + 0.1 * lmi).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    model.eval()
    with torch.no_grad():
        cu, cv, hu, hv = model(xau, xav, sp["a_sym"], sp["a_sym_t"], xsu, xsv)
    return model, dict(cu=cu.cpu().numpy(), cv=cv.cpu().numpy(), hu=hu.cpu().numpy(), hv=hv.cpu().numpy(),
                       pu=cu.argmax(1).cpu().numpy(), pv=cv.argmax(1).cpu().numpy(), mu_u=mu_u, xav=xav, xsv=xsv)

def run_bimod_brim_k16(adj: sparse.csr_matrix, svd_u_np: np.ndarray, svd_v_np: np.ndarray, seed: int, k: int = 16):
    nu, nv = adj.shape; mf = float(adj.nnz)
    du = np.asarray(adj.sum(1)).ravel(); dv = np.asarray(adj.sum(0)).ravel()
    pu = KMeans(k, n_init=5, random_state=seed).fit_predict(svd_u_np[:, :min(k, svd_u_np.shape[1])]).astype(np.int64)
    pv = KMeans(k, n_init=5, random_state=seed + 101).fit_predict(svd_v_np[:, :min(k, svd_v_np.shape[1])]).astype(np.int64)
    for _ in range(25):
        cv_oh = sparse.csr_matrix((np.ones(nv), (np.arange(nv), pv)), shape=(nv, k))
        pu_n = np.argmax((adj @ cv_oh).toarray() - np.outer(du, np.bincount(pv, weights=dv, minlength=k) / mf), axis=1).astype(np.int64)
        cu_oh = sparse.csr_matrix((np.ones(nu), (np.arange(nu), pu_n)), shape=(nu, k))
        pv_n = np.argmax((adj.T @ cu_oh).toarray() - np.outer(dv, np.bincount(pu_n, weights=du, minlength=k) / mf), axis=1).astype(np.int64)
        if np.array_equal(pu, pu_n) and np.array_equal(pv, pv_n): break
        pu, pv = pu_n, pv_n
    return pu, pv
"""

CELL_2 = """
# EXP 1: Downstream Topic Recommendation (Link Prediction on 15% held-out edges of github_core, 5 seeds)
def eval_link_pred(score_fn, train_adj_csr, test_dict, topk=10):
    recalls, ndcgs = [], []
    test_users = list(test_dict.keys())
    bs = 512
    for st in range(0, len(test_users), bs):
        u_batch = test_users[st:st+bs]
        scores = score_fn(u_batch).copy()
        for row_i, u in enumerate(u_batch):
            seen = train_adj_csr.indices[train_adj_csr.indptr[u]:train_adj_csr.indptr[u+1]]
            scores[row_i, seen] = -1e9
            top_idx = np.argpartition(-scores[row_i], topk)[:topk]
            top_idx = top_idx[np.argsort(-scores[row_i, top_idx])]
            gt = test_dict[u]
            hits = [1.0 if t in gt else 0.0 for t in top_idx]
            recalls.append(sum(hits) / min(len(gt), topk))
            dcg = sum(h / math.log2(r + 2) for r, h in enumerate(hits))
            idcg = sum(1.0 / math.log2(r + 2) for r in range(min(len(gt), topk)))
            ndcgs.append(dcg / idcg if idcg > 0 else 0.0)
    return dict(recall10=float(np.mean(recalls)), ndcg10=float(np.mean(ndcgs)))

edges_np = EDGES.numpy()
lp_results = {m: [] for m in ("popularity", "bimod_brim_k16", "svd_128", "v2_soft_cc", "v2_soft_cc_deg", "v2_latent_hh")}

for seed in [42, 43, 44, 45, 46]:
    rng = np.random.default_rng(seed)
    n_e = edges_np.shape[1]
    perm = rng.permutation(n_e)
    n_te = int(round(0.15 * n_e))
    te_e = edges_np[:, perm[:n_te]]
    tr_e = edges_np[:, perm[n_te:]]

    # Build train-only features & SVD (zero leakage!)
    deg_u_tr = np.bincount(tr_e[0], minlength=NUM_U).astype(np.float32)
    deg_v_tr = np.bincount(tr_e[1], minlength=NUM_V).astype(np.float32)
    xu_tr = X_U_RAW.clone(); xu_tr[:, 408:409] = torch.from_numpy(StandardScaler().fit_transform(np.log1p(deg_u_tr).reshape(-1, 1)).astype(np.float32))
    xv_tr = X_V_RAW.clone(); xv_tr[:, 384:385] = torch.from_numpy(StandardScaler().fit_transform(np.log1p(deg_v_tr).reshape(-1, 1)).astype(np.float32))
    svd_u_tr, svd_v_tr, adj_tr, svd_mod = compute_svd(torch.from_numpy(tr_e), NUM_U, NUM_V, 128, seed=42)

    test_dict = {}
    for u, v in zip(te_e[0], te_e[1]):
        test_dict.setdefault(int(u), set()).add(int(v))

    # Train V2 & BiMod-BRIM on train edges only
    _, ctx_v2 = train_v2(torch.from_numpy(tr_e), NUM_U, NUM_V, xu_tr, xv_tr, svd_u_tr, svd_v_tr, seed)
    bm_u, bm_v = run_bimod_brim_k16(adj_tr, svd_u_tr.numpy(), svd_v_tr.numpy(), seed, K)

    # 1. Popularity
    pop = np.log1p(deg_v_tr)
    lp_results["popularity"].append(eval_link_pred(lambda ub: np.tile(pop, (len(ub), 1)), adj_tr, test_dict))

    # 2. BiMod-BRIM (hard cluster match weighted by topic popularity)
    bm_cv = np.eye(K, dtype=np.float32)[bm_v] * pop[:, None]
    lp_results["bimod_brim_k16"].append(eval_link_pred(lambda ub: np.eye(K, dtype=np.float32)[bm_u[ub]] @ bm_cv.T, adj_tr, test_dict))

    # 3. TruncatedSVD(128) reconstruction score: U_svd @ V_svd^T
    u_svd_r = svd_mod.transform(adj_tr).astype(np.float32)
    v_svd_r = svd_mod.components_.T.astype(np.float32)
    lp_results["svd_128"].append(eval_link_pred(lambda ub: u_svd_r[ub] @ v_svd_r.T, adj_tr, test_dict))

    # 4. V2 Soft C_U @ C_V^T (pure soft community probabilities)
    cu_m, cv_m = ctx_v2["cu"], ctx_v2["cv"]
    lp_results["v2_soft_cc"].append(eval_link_pred(lambda ub: cu_m[ub] @ cv_m.T, adj_tr, test_dict))

    # 5. V2 Soft C_U @ C_V^T weighted by topic degree prior
    cv_deg = cv_m * pop[:, None]
    lp_results["v2_soft_cc_deg"].append(eval_link_pred(lambda ub: cu_m[ub] @ cv_deg.T, adj_tr, test_dict))

    # 6. V2 Continuous Latent H_U @ H_V^T (cosine similarity)
    hu_n = ctx_v2["hu"] / np.maximum(np.linalg.norm(ctx_v2["hu"], axis=1, keepdims=True), 1e-8)
    hv_n = ctx_v2["hv"] / np.maximum(np.linalg.norm(ctx_v2["hv"], axis=1, keepdims=True), 1e-8)
    lp_results["v2_latent_hh"].append(eval_link_pred(lambda ub: hu_n[ub] @ hv_n.T, adj_tr, test_dict))

lp_summary = {}
print("=== EXP 1: Topic Recommendation (Link Prediction, 15% held-out edges, 5 seeds) ===")
for m, rows in lp_results.items():
    r10 = [r["recall10"] for r in rows]; n10 = [r["ndcg10"] for r in rows]
    lp_summary[m] = dict(recall10_mean=float(np.mean(r10)), recall10_std=float(np.std(r10, ddof=1)),
                         ndcg10_mean=float(np.mean(n10)), ndcg10_std=float(np.std(n10, ddof=1)))
    print(f"  {m:18s} | Recall@10={np.mean(r10):.4f} +/- {np.std(r10, ddof=1):.4f} | NDCG@10={np.mean(n10):.4f} +/- {np.std(n10, ddof=1):.4f}")
"""

CELL_3 = """
# EXP 2: Strictly Leak-Free Cold-Start (masking column 408 log1p(degree_u) = 0.0 on unseen repos, 5 seeds)
cold_runs = {m: [] for m in ("v2_cold_deg0", "v2_nodrop_deg0", "bimod_text_knn", "text_kmeans_cold")}
SVD_U_FULL, SVD_V_FULL, ADJ_FULL, _ = compute_svd(EDGES, NUM_U, NUM_V)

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

    deg_v_tr = np.bincount(tr_e[1], minlength=NUM_V).astype(np.float32)
    xv_tr = X_V_RAW.clone()
    xv_tr[:, 384:385] = torch.from_numpy(StandardScaler().fit_transform(np.log1p(deg_v_tr).reshape(-1, 1)).astype(np.float32))
    svd_u_tr, svd_v_tr, adj_tr, _ = compute_svd(torch.from_numpy(tr_e), len(tr_u), NUM_V, 128, seed=42)

    m_v2, ctx_v2 = train_v2(torch.from_numpy(tr_e), len(tr_u), NUM_V, X_U_RAW[tr_u], xv_tr, svd_u_tr, svd_v_tr, seed, svd_drop=0.2)
    m_nd, ctx_nd = train_v2(torch.from_numpy(tr_e), len(tr_u), NUM_V, X_U_RAW[tr_u], xv_tr, svd_u_tr, svd_v_tr, seed, svd_drop=0.0)
    _, ctx_full = train_v2(EDGES, NUM_U, NUM_V, X_U_RAW, X_V_RAW, SVD_U_FULL, SVD_V_FULL, seed, svd_drop=0.2)
    ref_v2 = ctx_full["pu"][te_u]

    bm_tr_u, bm_tr_v = run_bimod_brim_k16(adj_tr, svd_u_tr.numpy(), svd_v_tr.numpy(), seed, K)
    bm_full_u, _ = run_bimod_brim_k16(ADJ_FULL, SVD_U_FULL.numpy(), SVD_V_FULL.numpy(), seed, K)
    ref_bm = bm_full_u[te_u]

    # STRICTLY MASK log1p(degree_u) column 408 to 0.0 (standardized neutral mean) for 0-edge unseen repos!
    x_te_clean = X_U_RAW[te_u].clone()
    x_te_clean[:, 408] = 0.0
    x_te_attr, _ = center_text(x_te_clean.to(DEVICE), 384, mu=ctx_v2["mu_u"])

    p_c = m_v2.predict_cold_u(x_te_attr).argmax(1).cpu().numpy()
    r_c = eval_all(te_e, len(te_u), NUM_V, p_c, ctx_v2["pv"], COH_U[te_u], COH_V, seed)
    r_c["nmi_vs_full"] = float(normalized_mutual_info_score(ref_v2, p_c))
    cold_runs["v2_cold_deg0"].append(r_c)

    p_nd = m_nd.predict_cold_u(x_te_attr).argmax(1).cpu().numpy()
    r_nd = eval_all(te_e, len(te_u), NUM_V, p_nd, ctx_nd["pv"], COH_U[te_u], COH_V, seed)
    r_nd["nmi_vs_full"] = float(normalized_mutual_info_score(ref_v2, p_nd))
    cold_runs["v2_nodrop_deg0"].append(r_nd)

    x_tr_txt = center_text(X_U_RAW[tr_u], 384, mu=ctx_v2["mu_u"].cpu())[0][:, :384].numpy()
    x_te_txt = x_te_attr[:, :384].cpu().numpy()

    # BiMod + Text-kNN (k=5)
    sims = torch.from_numpy(x_te_txt).to(DEVICE) @ torch.from_numpy(x_tr_txt).to(DEVICE).T
    topk_lbl = torch.from_numpy(bm_tr_u).to(DEVICE)[sims.topk(5, dim=1).indices]
    p_knn = F.one_hot(topk_lbl, num_classes=K).sum(1).argmax(1).cpu().numpy()
    r_knn = eval_all(te_e, len(te_u), NUM_V, p_knn, bm_tr_v, COH_U[te_u], COH_V, seed)
    r_knn["nmi_vs_full"] = float(normalized_mutual_info_score(ref_bm, p_knn))
    cold_runs["bimod_text_knn"].append(r_knn)

    # Text K-Means (K=16)
    km = KMeans(K, n_init=5, random_state=seed).fit(x_tr_txt)
    cm = np.zeros((K, K), np.int64); np.add.at(cm, (km.labels_, bm_tr_u), 1)
    ri, ci = linear_sum_assignment(-cm); mp = np.zeros(K, np.int64); mp[ri] = ci
    p_km = mp[km.predict(x_te_txt)]
    r_km = eval_all(te_e, len(te_u), NUM_V, p_km, bm_tr_v, COH_U[te_u], COH_V, seed)
    r_km["nmi_vs_full"] = float(normalized_mutual_info_score(ref_bm, p_km))
    cold_runs["text_kmeans_cold"].append(r_km)

cold_summary = {}
print("\\n=== EXP 2: Strictly Leak-Free Cold-Start (deg_u=0.0 masked, 5 seeds) ===")
for m, rows in cold_runs.items():
    cold_summary[m] = {k: dict(mean=float(np.mean([r[k] for r in rows])), std=float(np.std([r[k] for r in rows], ddof=1)))
                       for k in ("q_bip", "intra_edge_ratio", "coherence_lift", "nmi_vs_full")}
    print(f"  {m:18s} | Q_bip={cold_summary[m]['q_bip']['mean']:.4f} +/- {cold_summary[m]['q_bip']['std']:.4f} | Lift={cold_summary[m]['coherence_lift']['mean']:+.4f} | NMI_full={cold_summary[m]['nmi_vs_full']['mean']:.4f}")
"""

CELL_4 = """
# EXP 3: Unified 10-seed BiMod-BRIM (K=16) + V2_full vs V2_fixed_avg Levene Test & Exact MW-Holm on github_core
unified_core = {m: [] for m in ("bimod_brim_k16", "v2_full", "v2_fixed_avg", "v1_fair", "v1_fair_cent")}
for s in range(42, 52):
    pu_b, pv_b = run_bimod_brim_k16(ADJ_FULL, SVD_U_FULL.numpy(), SVD_V_FULL.numpy(), s, K)
    unified_core["bimod_brim_k16"].append(eval_all(edges_np, NUM_U, NUM_V, pu_b, pv_b, COH_U, COH_V, s))
    _, c_v2 = train_v2(EDGES, NUM_U, NUM_V, X_U_RAW, X_V_RAW, SVD_U_FULL, SVD_V_FULL, s, mode="gated", svd_drop=0.2)
    unified_core["v2_full"].append(eval_all(edges_np, NUM_U, NUM_V, c_v2["pu"], c_v2["pv"], COH_U, COH_V, s))
    _, c_fa = train_v2(EDGES, NUM_U, NUM_V, X_U_RAW, X_V_RAW, SVD_U_FULL, SVD_V_FULL, s, mode="fixed_avg", svd_drop=0.2)
    unified_core["v2_fixed_avg"].append(eval_all(edges_np, NUM_U, NUM_V, c_fa["pu"], c_fa["pv"], COH_U, COH_V, s))
    _, c_v1f = train_v2(EDGES, NUM_U, NUM_V, X_U_RAW, X_V_RAW, SVD_U_FULL, SVD_V_FULL, s, mode="none", svd_drop=0.0, alpha=1.0/3.0, scale_inv=False, warmup=0, use_cent=False)
    unified_core["v1_fair"].append(eval_all(edges_np, NUM_U, NUM_V, c_v1f["pu"], c_v1f["pv"], COH_U, COH_V, s))
    _, c_v1c = train_v2(EDGES, NUM_U, NUM_V, X_U_RAW, X_V_RAW, SVD_U_FULL, SVD_V_FULL, s, mode="none", svd_drop=0.0, alpha=1.0/3.0, scale_inv=False, warmup=0, use_cent=True)
    unified_core["v1_fair_cent"].append(eval_all(edges_np, NUM_U, NUM_V, c_v1c["pu"], c_v1c["pv"], COH_U, COH_V, s))

v2_q = np.array([r["q_bip"] for r in unified_core["v2_full"]])
fa_q = np.array([r["q_bip"] for r in unified_core["v2_fixed_avg"]])
lev_stat, lev_p = levene(v2_q, fa_q, center="median")

core_sum = {}
bases = [m for m in unified_core if m != "v2_full"]
mw_ps = [float(mannwhitneyu(v2_q, [r["q_bip"] for r in unified_core[b]], alternative="two-sided", method="exact").pvalue) for b in bases]
mw_h = holm(mw_ps)

print("\\n=== EXP 3: Unified 10-seed github_core (Size-Matched Coherence + Exact MW-Holm) ===")
for m, rows in unified_core.items():
    qs = [r["q_bip"] for r in rows]; ls = [r["coherence_lift"] for r in rows]; cs = [r["semantic_coherence"] for r in rows]
    core_sum[m] = dict(q_bip_mean=float(np.mean(qs)), q_bip_std=float(np.std(qs, ddof=1)),
                       coh_mean=float(np.mean(cs)), lift_mean=float(np.mean(ls)),
                       k_u_mean=float(np.mean([r["k_u"] for r in rows])))
    print(f"  {m:16s} | Q_bip={np.mean(qs):.4f} +/- {np.std(qs, ddof=1):.4f} | Coh={np.mean(cs):.4f} (Lift=+{np.mean(ls):.4f}) | k_u={core_sum[m]['k_u_mean']:.1f}")
print(f"  Brown-Forsythe/Levene variance test (V2_full vs V2_fixed_avg): stat={lev_stat:.4f}, p={lev_p:.4f}")
mw_stats = {b: dict(p_mw_exact=p, p_mw_exact_holm=ph) for b, p, ph in zip(bases, mw_ps, mw_h)}
print("  Exact MW-Holm vs V2_full:", json.dumps(mw_stats, indent=2))

out = dict(link_prediction_5seeds=lp_summary, leak_free_cold_start_5seeds=cold_summary,
           unified_core_10seeds=core_sum, exact_mw_holm_core=mw_stats,
           levene_v2_vs_fixed_avg=dict(stat=float(lev_stat), p=float(lev_p)))
(WORK / "round2_final_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
zip_dst = Path("/kaggle/working/round2_final_results.zip")
with zipfile.ZipFile(zip_dst, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    zf.write(WORK / "round2_final_summary.json", arcname="round2_final_summary.json")
print("SAVED:", zip_dst, zip_dst.stat().st_size, "bytes")
"""

for src in (CELL_1, CELL_2, CELL_3, CELL_4):
    ast.parse(src)
print("All 4 Round 2 cells compile cleanly!")

nb = nbf.v4.new_notebook()
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nb.metadata["language_info"] = {"name": "python", "version": "3.11"}
nb.cells = [
    nbf.v4.new_markdown_cell("# Attr-BiModGNN-v2 Round 2 Final Verification (Kaggle GPU T4)"),
    nbf.v4.new_code_cell(CELL_1.strip()),
    nbf.v4.new_code_cell(CELL_2.strip()),
    nbf.v4.new_code_cell(CELL_3.strip()),
    nbf.v4.new_code_cell(CELL_4.strip()),
]
with OUT_NB.open("w", encoding="utf-8") as f:
    nbf.write(nb, f)
print(f"Wrote {OUT_NB} ({OUT_NB.stat().st_size:,} bytes)")
