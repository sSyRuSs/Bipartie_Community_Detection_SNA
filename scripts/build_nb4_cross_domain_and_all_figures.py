"""Generate NB4: Cross-Domain Validation (GitHub 25K + Hugging Face .db) & All 9 Thesis Figures (300 DPI)."""
from __future__ import annotations

import ast
import json
import pathlib
import uuid


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "id": uuid.uuid4().hex[:8],
        "metadata": {},
        "source": text,
    }


def code_cell(code: str) -> dict:
    ast.parse(code)
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": uuid.uuid4().hex[:8],
        "metadata": {},
        "outputs": [],
        "source": code,
    }


NB4_INTRO = r"""# Phần 4/4 — Kiểm chứng Liên nền tảng (GitHub 25K & Hugging Face `.db`) & Xuất Trọn bộ Biểu đồ Báo cáo (Kaggle GPU T4)

Notebook hoàn thiện **Mục 3.8 (Bảng 8)** trực tiếp từ 2 cơ sở dữ liệu SQLite (`.db`) và **xuất trọn bộ 9 biểu đồ 300 DPI (`fig1` → `fig9`)** phục vụ trực tiếp cho tiểu luận bằng cách gắn đầu ra của cả 3 notebook trước (`NB1`, `NB2`, `NB3`):
- **Tập 1 — Kiểm chứng độ nhạy `GitHub 25K Full-Topic`** (đọc `github.db`, lọc `stars >= 50, forks >= 10`, **giữ nguyên chủ đề `python`** → `25,000` kho × `40,822` chủ đề, `225,328` cạnh, 5 seeds `42..46`).
- **Tập 2 — Tổng quát hóa liên nền tảng `Hugging Face Hub Model–Tag`** (đọc `huggingface.db`, lọc `likes >= 2, downloads >= 1,000` + lọc thẻ metadata/ISO → `23,872` mô hình × `10,508` thẻ, `176,378` cạnh, 5 seeds `42..46`, đo bổ sung `Spectral-CoClus` trên LCC `99.79%`).
- **Xuất trọn bộ biểu đồ báo cáo (300 DPI PNG):** `fig1_benchmark_comparison.png` → `fig9_hf_cocluster_matrix.png` (+ `fig9b_hf_convergence.png`), đóng gói gọn trong `/kaggle/working/attr_bimodgnn_all_report_figures.zip`."""

NB4_CELL_1 = r'''# ==============================================================================
# CELL 1: MÔI TRƯỜNG, ĐỌC TRỰC TIẾP github.db & huggingface.db, TRÍCH XUẤT ĐẶC TRƯNG
# ==============================================================================
import gc, json, math, os, random, re, sqlite3, subprocess, sys, time, zipfile
from pathlib import Path

T_GLOBAL = time.perf_counter()
IN_KAGGLE = Path("/kaggle/working").exists()
if IN_KAGGLE:
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "sentence-transformers"],
        stdout=subprocess.DEVNULL,
    )

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
from sklearn.preprocessing import StandardScaler

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WORK = Path("/kaggle/working") if IN_KAGGLE else (Path.cwd() / "kaggle_showcase_work")
FIG_DIR = WORK / "report_figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
SEEDS_5 = [42, 43, 44, 45, 46]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "axes.titlesize": 11.5,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

print(f"Runtime: {'Kaggle' if IN_KAGGLE else 'Local'} | Device: {DEVICE} "
      f"({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}) | PyTorch: {torch.__version__}")


def set_seed(seed: int) -> None:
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


TOPIC_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,49}$")
TOP_20_LANGUAGES = (
    "Python", "JavaScript", "TypeScript", "Java", "C++", "C#", "Go", "Rust",
    "C", "PHP", "Ruby", "Swift", "Kotlin", "Dart", "Shell", "HTML", "CSS",
    "Jupyter Notebook", "Scala", "Vue",
)
EXCLUDED_HF_TAGS = frozenset({
    "safetensors", "eval-results", "model-index", "custom-code",
    "text-generation-inference", "text-embeddings-inference",
    "has-space", "not-for-all-audiences",
})
TECH_TWO_LETTER = frozenset({"ai", "cv", "rl", "qa", "tf", "go", "js", "py", "ui", "ux", "vr"})
TOP_20_PIPELINES = (
    "transformers", "text-generation", "image-text-to-text", "text-to-image",
    "automatic-speech-recognition", "image-classification", "text-classification",
    "text-to-speech", "feature-extraction", "token-classification", "translation",
    "fill-mask", "sentence-similarity", "image-to-image", "any-to-any",
    "image-to-video", "text-to-video", "reinforcement-learning", "object-detection",
    "diffusers",
)


def encode_minilm_fp16(texts: list[str], batch_size: int = 512) -> np.ndarray:
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=str(DEVICE))
    if DEVICE.type == "cuda":
        enc.half()
    with torch.inference_mode():
        emb = enc.encode(
            texts, batch_size=batch_size, show_progress_bar=False,
            convert_to_numpy=True, normalize_embeddings=True,
        ).astype(np.float32)
    del enc
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    return emb


def build_cat_onehot(values: list[str], vocab: tuple[str, ...]) -> np.ndarray:
    mp = {v: i for i, v in enumerate(vocab)}
    out = np.zeros((len(values), 22), dtype=np.float32)
    for i, raw in enumerate(values):
        s = str(raw).strip() if raw else "Unknown"
        col = mp.get(s, 20 if s in ("Unknown", "") else 21)
        out[i, col] = 1.0
    return out


def load_db_graph(db_filename: str, domain: str) -> dict:
    db_path = find_input_file(db_filename)
    if db_path is None:
        raise FileNotFoundError(f"Thiếu {db_filename} trong /kaggle/input.")
    t0 = time.perf_counter()
    con = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro&immutable=1", uri=True)
    if domain == "github_25k":
        sql = "SELECT repo_id, full_name, description, language, stars, forks, topics_json FROM repositories WHERE stars >= 50 AND forks >= 10 ORDER BY repo_id"
        vocab = TOP_20_LANGUAGES
    else:
        sql = "SELECT repo_id, full_name, description, language, stars, forks, topics_json FROM repositories WHERE stars >= 2 AND forks >= 1000 ORDER BY repo_id"
        vocab = TOP_20_PIPELINES
    rows = con.execute(sql).fetchall()
    con.close()

    kept = []
    for rid, full_name, desc, lang, stars, forks, tjson in rows:
        try:
            raw_list = json.loads(tjson) if isinstance(tjson, str) else []
        except json.JSONDecodeError:
            raw_list = []
        if domain == "github_25k":
            tags = sorted({
                t for item in raw_list if isinstance(item, str)
                if (t := item.strip().lower()) and TOPIC_RE.fullmatch(t)
            })
        else:
            tags = sorted({
                t for item in raw_list if isinstance(item, str)
                if (t := item.strip().lower()) and TOPIC_RE.fullmatch(t)
                and t not in EXCLUDED_HF_TAGS
                and not (len(t) == 2 and t.isalpha() and t not in TECH_TWO_LETTER)
            })
        if tags:
            kept.append((int(rid), str(full_name or ""), str(desc or ""), str(lang or "Unknown"), max(0, int(stars or 0)), max(0, int(forks or 0)), tags))

    nu = len(kept)
    all_v = sorted({t for r in kept for t in r[6]})
    nv = len(all_v)
    v_map = {t: j for j, t in enumerate(all_v)}
    u_idx, v_idx = [], []
    deg_u = np.zeros(nu, dtype=np.float64)
    deg_v = np.zeros(nv, dtype=np.float64)
    for i, r in enumerate(kept):
        for t in r[6]:
            j = v_map[t]
            u_idx.append(i); v_idx.append(j)
            deg_u[i] += 1.0; deg_v[j] += 1.0
    u_arr = np.asarray(u_idx, dtype=np.int64)
    v_arr = np.asarray(v_idx, dtype=np.int64)
    edge_uv = torch.tensor(np.vstack([u_arr, v_arr]), dtype=torch.long)

    # Thành phần liên thông (CC & LCC)
    adj = sparse.csr_matrix((np.ones(len(u_arr), dtype=np.float64), (u_arr, v_arr)), shape=(nu, nv))
    bip_adj = sparse.bmat([[None, adj], [adj.T, None]], format="csr")
    n_cc, cc_labels = connected_components(bip_adj, directed=False)
    cc_u, cc_v = cc_labels[:nu], cc_labels[nu:]
    cc_counts = np.bincount(cc_labels)
    lcc_id = int(np.argmax(cc_counts))
    lcc_u_mask = (cc_u == lcc_id)
    lcc_v_mask = (cc_v == lcc_id)

    # Trích xuất MiniLM FP16 + one-hot + numerics + TruncatedSVD(128)
    u_texts = [
        f"{r[1].replace('/', ' ').replace('-', ' ')}: {r[2]}" if r[2] else r[1].replace("/", " ").replace("-", " ")
        for r in kept
    ]
    v_texts = [t.replace("-", " ") for t in all_v]
    emb_u = encode_minilm_fp16(u_texts, batch_size=512)
    emb_v = encode_minilm_fp16(v_texts, batch_size=1024)
    cat_oh = build_cat_onehot([r[3] for r in kept], vocab)
    num_u = StandardScaler().fit_transform(np.column_stack([
        np.log1p([r[4] for r in kept]),
        np.log1p([r[5] for r in kept]),
        np.log1p(deg_u),
    ])).astype(np.float32)
    num_v = StandardScaler().fit_transform(np.log1p(deg_v).reshape(-1, 1)).astype(np.float32)
    x_u = torch.from_numpy(np.hstack([emb_u, cat_oh, num_u]).astype(np.float32))
    x_v = torch.from_numpy(np.hstack([emb_v, num_v]).astype(np.float32))

    svd_u = StandardScaler().fit_transform(TruncatedSVD(128, random_state=42).fit_transform(adj)).astype(np.float32)
    svd_v = StandardScaler().fit_transform(TruncatedSVD(128, random_state=42).fit_transform(adj.T.tocsr())).astype(np.float32)

    deg1_pct = 100.0 * float(np.mean(deg_v == 1.0))
    print(f"[{domain}] Built from {db_path.name} in {time.perf_counter()-t0:.1f}s | "
          f"U={nu:,}, V={nv:,}, E={len(u_arr):,} | CCs={n_cc} (LCC U={int(lcc_u_mask.sum()):,}, V={int(lcc_v_mask.sum()):,}) | V deg=1: {deg1_pct:.2f}%")
    return dict(
        name=domain, num_u=nu, num_v=nv, edge_index_uv=edge_uv, adj=adj, k=16,
        x_u=x_u, x_v=x_v, svd_u=torch.from_numpy(svd_u), svd_v=torch.from_numpy(svd_v),
        deg_u=deg_u, deg_v=deg_v, n_cc=int(n_cc), lcc_u_mask=lcc_u_mask, lcc_v_mask=lcc_v_mask,
        deg1_pct=deg1_pct,
    )

print("Cell 1 (SQLite .db Loader & Feature Extractor) ready!")'''

NB4_CELL_2 = r'''# ==============================================================================
# CELL 2: MÔ HÌNH ĐỐI CHỨNG (Spectral-CoClus, BiMod-BRIM 5x, SVD-only, V2 Full)
# ==============================================================================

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
    return dict(a_bin=a_bin, a_sym=a_sym, a_sym_t=a_sym_t, d_u=du, d_v=dv, m=float(a_bin._nnz()))


def center_text_block(x: torch.Tensor, text_dim: int = 384):
    out = x.clone()
    t = out[:, :text_dim]
    out[:, :text_dim] = F.normalize(t - t.mean(0, keepdim=True), p=2, dim=-1, eps=1e-8)
    return out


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


class GatedFusionInput(nn.Module):
    def __init__(self, svd_d, attr_d, d=128, mode="gated", svd_drop=0.2):
        super().__init__()
        self.mode, self.svd_drop = mode, svd_drop
        self.ps, self.ls = nn.Linear(svd_d, d), nn.LayerNorm(d)
        if mode != "svd_only":
            self.pa, self.la = nn.Linear(attr_d, d), nn.LayerNorm(d)
            self.gate = nn.Linear(2 * d, d)
            self.out_ln = nn.LayerNorm(d)

    def forward(self, xs, xa):
        hs = self.ls(F.relu(self.ps(xs)))
        if self.mode == "svd_only":
            return hs
        ha = self.la(F.relu(self.pa(xa)))
        if self.training and self.svd_drop > 0:
            hs = hs * (torch.rand((hs.shape[0], 1), device=hs.device) >= self.svd_drop).to(hs.dtype)
        g = torch.sigmoid(self.gate(torch.cat([hs, ha], -1)))
        return self.out_ln(g * hs + (1.0 - g) * ha)


class AttrBiModGNNv2(nn.Module):
    def __init__(self, svd_u, svd_v, attr_u, attr_v, k=16, mode="gated", svd_drop=0.2, d=128):
        super().__init__()
        self.in_u = GatedFusionInput(svd_u, attr_u, d, mode, svd_drop)
        self.in_v = GatedFusionInput(svd_v, attr_v, d, mode, svd_drop)
        self.layers = nn.ModuleList([BipartiteResLayer(d, 0.3), BipartiteResLayer(d, 0.3)])
        self.hu = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Dropout(0.3), nn.Linear(d, k))
        self.hv = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Dropout(0.3), nn.Linear(d, k))

    def forward(self, xa_u, xa_v, a, at, xs_u, xs_v):
        hu, hv = self.in_u(xs_u, xa_u), self.in_v(xs_v, xa_v)
        for l in self.layers:
            hu, hv = l(hu, hv, a, at)
        return F.softmax(self.hu(hu), -1), F.softmax(self.hv(hv), -1)


def run_spectral_full_or_lcc(g: dict, seed: int, use_lcc: bool = False) -> dict:
    set_seed(seed)
    t0 = time.perf_counter()
    if use_lcc:
        adj_sub = g["adj"][g["lcc_u_mask"]][:, g["lcc_v_mask"]].tocsr()
        coo = adj_sub.tocoo()
        enp_sub = np.vstack([coo.row, coo.col])
        sc = SpectralCoclustering(n_clusters=g["k"], random_state=seed, n_init=10)
        sc.fit(adj_sub)
        pu, pv = sc.row_labels_.astype(np.int64), sc.column_labels_.astype(np.int64)
        q = compute_q_bip_np(enp_sub, adj_sub.shape[0], adj_sub.shape[1], pu, pv)
    else:
        sc = SpectralCoclustering(n_clusters=g["k"], random_state=seed, n_init=10)
        sc.fit(g["adj"])
        pu, pv = sc.row_labels_.astype(np.int64), sc.column_labels_.astype(np.int64)
        q = compute_q_bip_np(g["edge_index_uv"].numpy(), g["num_u"], g["num_v"], pu, pv)
    return dict(seed=seed, q_bip=q, k_u=int(len(np.unique(pu))), k_v=int(len(np.unique(pv))), train_sec=float(time.perf_counter() - t0))


def run_bimod_brim_5x(g: dict, seed: int, restarts: int = 5, max_iter: int = 30) -> dict:
    set_seed(seed)
    rng = np.random.default_rng(seed)
    adj, adj_t = g["adj"], g["adj"].T.tocsr()
    enp = g["edge_index_uv"].numpy()
    nu, nv, k = g["num_u"], g["num_v"], g["k"]
    du, dv = g["deg_u"], g["deg_v"]
    m_f = float(adj.nnz)
    t0 = time.perf_counter()
    best_q, best_u, best_v = -1e9, None, None
    for _ in range(restarts):
        pv = rng.integers(0, k, size=nv, dtype=np.int64)
        pu = np.zeros(nu, dtype=np.int64)
        for _ in range(max_iter):
            Pv = sparse.csr_matrix((np.ones(nv), (np.arange(nv), pv)), shape=(nv, k))
            sv = np.bincount(pv, weights=dv, minlength=k) / m_f
            new_pu = np.argmax((adj @ Pv).toarray() - np.outer(du, sv), axis=1).astype(np.int64)
            Pu = sparse.csr_matrix((np.ones(nu), (np.arange(nu), new_pu)), shape=(nu, k))
            su = np.bincount(new_pu, weights=du, minlength=k) / m_f
            new_pv = np.argmax((adj_t @ Pu).toarray() - np.outer(dv, su), axis=1).astype(np.int64)
            if np.array_equal(new_pu, pu) and np.array_equal(new_pv, pv):
                break
            pu, pv = new_pu, new_pv
        q = compute_q_bip_np(enp, nu, nv, pu, pv)
        if q > best_q:
            best_q, best_u, best_v = q, pu.copy(), pv.copy()
    return dict(seed=seed, q_bip=float(best_q), k_u=int(len(np.unique(best_u))), k_v=int(len(np.unique(best_v))), train_sec=float(time.perf_counter() - t0))


def run_v2_cross_domain(g: dict, seed: int, mode: str = "gated", record_details: bool = False):
    set_seed(seed)
    nu, nv, k = g["num_u"], g["num_v"], g["k"]
    sp = build_sp_tensors(g["edge_index_uv"], nu, nv)
    xsu, xsv = g["svd_u"].to(DEVICE), g["svd_v"].to(DEVICE)
    xau = center_text_block(g["x_u"].to(DEVICE), 384) if mode != "svd_only" else None
    xav = center_text_block(g["x_v"].to(DEVICE), 384) if mode != "svd_only" else None
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(DEVICE)
    model = AttrBiModGNNv2(
        xsu.shape[1], xsv.shape[1],
        g["x_u"].shape[1], g["x_v"].shape[1],
        k=k, mode=mode, svd_drop=(0.2 if mode == "gated" else 0.0),
    ).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)
    sk, den = math.sqrt(float(k)), math.sqrt(float(k)) - 1.0
    hist = [] if record_details else None
    t0 = time.perf_counter()
    model.train()
    for ep in range(200):
        opt.zero_grad(set_to_none=True)
        cu, cv = model(xau, xav, sp["a_sym"], sp["a_sym_t"], xsu, xsv)
        acv = torch.sparse.mm(sp["a_bin"], cv)
        qb = (torch.sum(cu * acv) / sp["m"]) - torch.dot((cu.T @ sp["d_u"]) / sp["m"], (cv.T @ sp["d_v"]) / sp["m"])
        lcol = 0.5 * ((((sk / nu) * torch.norm(cu.sum(0), 2) - 1.0) / den) + (((sk / nv) * torch.norm(cv.sum(0), 2) - 1.0) / den))
        if ep >= 40:
            pkl = ((cu.T @ acv) / sp["m"]).clamp_min(0.0) + 1e-12
            lmi = -torch.sum(pkl * torch.log(pkl / (pkl.sum(1, keepdim=True) * pkl.sum(0, keepdim=True)).clamp_min(1e-12)))
        else:
            lmi = 0.0
        loss = -qb + lcol + 0.1 * lmi
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if record_details:
            hist.append({"ep": ep + 1, "soft_qb": float(qb.item()), "loss": float(loss.item())})
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    sec = float(time.perf_counter() - t0)
    peak = torch.cuda.max_memory_allocated(DEVICE) / (1024**2) if torch.cuda.is_available() else 0.0
    model.eval()
    with torch.no_grad():
        cu, cv = model(xau, xav, sp["a_sym"], sp["a_sym_t"], xsu, xsv)
        pu, pv = cu.argmax(1).cpu().numpy(), cv.argmax(1).cpu().numpy()
        # Ma trận khối đồng cụm chuẩn hóa theo hàng (C_U^T A C_V)
        block_mat = None
        if record_details:
            bm = (cu.T @ torch.sparse.mm(sp["a_bin"], cv)).cpu().numpy()
            block_mat = bm / np.maximum(bm.sum(axis=1, keepdims=True), 1e-12)
    q = compute_q_bip_np(g["edge_index_uv"].numpy(), nu, nv, pu, pv)
    res = dict(seed=seed, q_bip=q, k_u=int(len(np.unique(pu))), k_v=int(len(np.unique(pv))), train_sec=sec, peak_mb=peak)
    return res, hist, block_mat


def summarize_rows(rows: list[dict]) -> dict:
    keys = [k for k in rows[0].keys() if k != "seed"]
    s = {"n_seeds": len(rows)}
    for k in keys:
        vals = [r[k] for r in rows]
        s[f"{k}_mean"] = float(np.mean(vals))
        s[f"{k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    s["per_seed"] = rows
    return s

print("Cell 2 (Section 3.8 Baselines & V2) ready!")'''

NB4_CELL_3 = r'''# ==============================================================================
# CELL 3: CHẠY THỰC NGHIỆM 5 SEEDS (42..46) TRÊN GITHUB 25K & HUGGING FACE .db
# ==============================================================================
NB4_OUT = {
    "notebook": "04_cross_domain_25k_hf_and_all_figures_t4",
    "hardware": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
    "pytorch": torch.__version__,
    "seeds": SEEDS_5,
    "datasets": {},
    "results": {},
    "holm_vs_v2": {},
    "hf_seed42_history": None,
    "hf_seed42_block_matrix": None,
    "hf_seed42_q_bip": None,
}

g_gh25k = load_db_graph("github.db", "github_25k")
g_hf = load_db_graph("huggingface.db", "huggingface")

for g in (g_gh25k, g_hf):
    ds = g["name"]
    NB4_OUT["datasets"][ds] = dict(
        num_u=g["num_u"], num_v=g["num_v"], num_e=int(g["edge_index_uv"].shape[1]),
        n_cc=g["n_cc"], lcc_u=int(g["lcc_u_mask"].sum()), lcc_v=int(g["lcc_v_mask"].sum()),
        deg1_pct=g["deg1_pct"],
    )
    print(f"\n{'='*72}\n[NB4 SECTION 3.8] {ds} (5 seeds: {SEEDS_5})\n{'='*72}")
    NB4_OUT["results"][ds] = {}

    # 1. Spectral-CoClus (Full)
    rows = [run_spectral_full_or_lcc(g, s, use_lcc=False) for s in SEEDS_5]
    NB4_OUT["results"][ds]["Spectral-CoClus"] = summarize_rows(rows)

    # 1b. Spectral-CoClus (LCC) riêng cho Hugging Face
    if ds == "huggingface":
        rows_lcc = [run_spectral_full_or_lcc(g, s, use_lcc=True) for s in SEEDS_5]
        NB4_OUT["results"][ds]["Spectral-CoClus (LCC)"] = summarize_rows(rows_lcc)

    # 2. BiMod-BRIM (K=16, 5x multi-start)
    rows_brim = [run_bimod_brim_5x(g, s, restarts=5) for s in SEEDS_5]
    NB4_OUT["results"][ds]["BiMod-BRIM (5x)"] = summarize_rows(rows_brim)

    # 3. Attr-BiModGNN-v2 (w/o MiniLM — SVD-only)
    rows_svd = [run_v2_cross_domain(g, s, mode="svd_only")[0] for s in SEEDS_5]
    NB4_OUT["results"][ds]["Attr-BiModGNN-v2 (SVD-only)"] = summarize_rows(rows_svd)

    # 4. Attr-BiModGNN-v2 (Full)
    rows_v2 = []
    for s in SEEDS_5:
        rec = (ds == "huggingface" and s == 42)
        r, hist, bm = run_v2_cross_domain(g, s, mode="gated", record_details=rec)
        rows_v2.append(r)
        if rec:
            NB4_OUT["hf_seed42_history"] = hist
            NB4_OUT["hf_seed42_block_matrix"] = bm.tolist()
            NB4_OUT["hf_seed42_q_bip"] = float(r["q_bip"])
    NB4_OUT["results"][ds]["Attr-BiModGNN-v2 (Full)"] = summarize_rows(rows_v2)

    # Kiểm định Mann-Whitney U exact + Holm-Bonferroni (vs V2 Full)
    v2_vals = [r["q_bip"] for r in NB4_OUT["results"][ds]["Attr-BiModGNN-v2 (Full)"]["per_seed"]]
    others = [k for k in NB4_OUT["results"][ds] if k != "Attr-BiModGNN-v2 (Full)"]
    raw_p = [
        float(mannwhitneyu(v2_vals, [r["q_bip"] for r in NB4_OUT["results"][ds][k]["per_seed"]], alternative="two-sided", method="exact").pvalue)
        for k in others
    ]
    NB4_OUT["holm_vs_v2"][ds] = dict(zip(others, holm(raw_p)))

    for m_name, sm in NB4_OUT["results"][ds].items():
        p_s = "—" if m_name == "Attr-BiModGNN-v2 (Full)" else f"{NB4_OUT['holm_vs_v2'][ds][m_name]:.4f}"
        print(f"  {m_name:28s} | Q_bip={sm['q_bip_mean']:.4f}+/-{sm['q_bip_std']:.4f} | "
              f"k_u/k_v={sm['k_u_mean']:.1f}/{sm['k_v_mean']:.1f} | {sm['train_sec_mean']:.2f}s | p_Holm={p_s}")

# Lưu Markdown Bảng 8
md_lines = ["# BẢNG 8 — KIỂM CHỨNG TỔNG QUÁT HÓA LIÊN NỀN TẢNG (GITHUB 25K & HUGGING FACE .db, 5 SEEDS T4)\n"]
for ds in ("github_25k", "huggingface"):
    meta = NB4_OUT["datasets"][ds]
    md_lines.append(f"\n## {ds} (|U|={meta['num_u']:,}, |V|={meta['num_v']:,}, |E|={meta['num_e']:,}, CCs={meta['n_cc']})\n")
    md_lines.append("| Phương pháp | Q_bip (mean ± std) | Cụm hoạt động (U/V) | p_MW-Holm (vs V2) | Thời gian TB/seed |")
    md_lines.append("| :--- | :---: | :---: | :---: | :---: |")
    for m_name, sm in NB4_OUT["results"][ds].items():
        p_s = "—" if m_name == "Attr-BiModGNN-v2 (Full)" else f"{NB4_OUT['holm_vs_v2'][ds][m_name]:.4f}"
        md_lines.append(f"| {m_name} | {sm['q_bip_mean']:.4f} ± {sm['q_bip_std']:.4f} | {sm['k_u_mean']:.1f} / {sm['k_v_mean']:.1f} | {p_s} | {sm['train_sec_mean']:.2f} s |")

(WORK / "SUMMARY_NB4_SECTION38.md").write_text("\n".join(md_lines), encoding="utf-8")
NB4_OUT["total_elapsed_sec"] = float(time.perf_counter() - T_GLOBAL)
(WORK / "nb4_cross_domain_results.json").write_text(json.dumps(NB4_OUT, indent=2), encoding="utf-8")
print(f"\n[NB4 SECTION 3.8 COMPLETE in {NB4_OUT['total_elapsed_sec']:.1f}s]")'''

NB4_CELL_4 = r'''# ==============================================================================
# CELL 4: XUẤT TRỌN BỘ 9 BIỂU ĐỒ BÁO CÁO (300 DPI PNG) TỪ NB1 + NB2 + NB3 + NB4
# ==============================================================================
p_nb1 = find_input_file("nb1_baselines_results.json")
p_nb2 = find_input_file("nb2_v1_results.json")
p_nb3 = find_input_file("nb3_v2_results.json")
p_pca1 = find_input_file("nb2_v1_pca_seed42.npz")
p_pca2 = find_input_file("nb3_v2_pca_seed42.npz")

nb1 = json.loads(p_nb1.read_text(encoding="utf-8")) if p_nb1 else None
nb2 = json.loads(p_nb2.read_text(encoding="utf-8")) if p_nb2 else None
nb3 = json.loads(p_nb3.read_text(encoding="utf-8")) if p_nb3 else None
print("Loaded inputs:", {"nb1": bool(nb1), "nb2": bool(nb2), "nb3": bool(nb3), "pca1": bool(p_pca1), "pca2": bool(p_pca2)})

NAVY = "#044F9E"
BLUE = "#2072B7"
TEAL = "#0F766E"
RED = "#DC2626"
AMBER = "#D97706"
SLATE = "#64748B"
LIGHT = "#94A3B8"


def merge_static(ds_name: str) -> dict:
    m = {}
    if nb1 and ds_name in nb1.get("static", {}):
        m.update(nb1["static"][ds_name])
    if nb2 and ds_name in nb2.get("static", {}):
        m.update(nb2["static"][ds_name])
    if nb2 and ds_name in nb2.get("v1_transition_and_regularizers", {}):
        for k, v in nb2["v1_transition_and_regularizers"][ds_name].items():
            if "Minimal" in k:
                m[k] = v
    if nb3 and ds_name in nb3.get("static", {}):
        m.update(nb3["static"][ds_name])
    return m


# --- HÌNH 1: So sánh NMI & Q_bip 10 seeds trên 3 Benchmark chuẩn (WebKB, Wisconsin, IMDB) ---
if nb1 and nb2 and nb3:
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.2))
    order_b = [
        "Proj-Louvain", "Proj-Leiden", "Spectral-CoClus", "BiMod-BRIM",
        "BiMod-Louvain", "SHGP", "Attr-BiModGNN-v1 (Raw)", "BiModGNN (w/o Attr)", "Attr-BiModGNN-v2 (Full)",
    ]
    short_b = ["Proj-Louv", "Proj-Leid", "Spectral", "BiMod-BRIM", "Bip-Leiden", "SHGP", "V1 (Raw)", "w/o Attr", "V2 (Full)"]
    cols_b = [LIGHT, LIGHT, SLATE, "#475569", "#334155", AMBER, RED, BLUE, NAVY]
    for col_i, (ds, ttl) in enumerate([("webkb", "WebKB (K=4)"), ("wisconsin", "Wisconsin (K=5)"), ("imdb", "IMDB (K=17)")]):
        m = merge_static(ds)
        for row_i, (metric, ylabel) in enumerate([("nmi", "NMI (10 seeds)"), ("q_bip", "Q_bip (10 seeds)")]):
            ax = axes[row_i, col_i]
            vals = [m[k][f"{metric}_mean"] for k in order_b]
            errs = [m[k][f"{metric}_std"] for k in order_b]
            x = np.arange(len(order_b))
            bars = ax.bar(x, vals, yerr=errs, color=cols_b, capsize=3, alpha=0.92, edgecolor="#1E293B", linewidth=0.5)
            ax.set_xticks(x); ax.set_xticklabels(short_b, rotation=32, ha="right", fontsize=8.2)
            if col_i == 0:
                ax.set_ylabel(ylabel, fontweight="bold")
            if row_i == 0:
                ax.set_title(ttl, fontweight="bold")
            ax.grid(axis="y", alpha=0.3)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width()/2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=7.2)
            ax.set_ylim(0, max(vals) * 1.22)
    fig.suptitle("Hình 1: So sánh NMI và Q_bip (10 seeds T4) trên 3 bộ Benchmark chuẩn", fontsize=13, fontweight="bold", y=0.995)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig1_benchmark_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()

# --- HÌNH 2: So sánh Q_bip và Coherence Lift (U-only) trên GitHub 21K Core & Full ---
if nb1 and nb2 and nb3:
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.2))
    order_gh = [
        "Attr-BiModGNN-v1 (Raw)", "BiCoN+GCN (Eq.10, 200ep)", "BiCoN+GCN (Eq.10, 400ep)",
        "SHGP", "Proj-Leiden", "Proj-Louvain", "Spectral-CoClus",
        "V1_fair + Centering (Minimal)", "Attr-BiModGNN-v2 (Full)", "BiModGNN (w/o Attr)",
        "BiMod-BRIM", "BiMod-Louvain",
    ]
    for col_i, (ds, ttl) in enumerate([("github_core", "GitHub 21K Core (U=21.6K, V=4.6K)"), ("github_full", "GitHub 21K Full (U=21.6K, V=36.8K)")]):
        m = merge_static(ds)
        keys = [k for k in order_gh if k in m]
        colors = [NAVY if "v2 (Full)" in k else (BLUE if "Minimal" in k else (RED if "v1 (Raw)" in k or "BiCoN" in k else (TEAL if "w/o Attr" in k else SLATE))) for k in keys]
        y = np.arange(len(keys))
        for row_i, (metric, xlabel) in enumerate([("q_bip", "Bipartite Modularity Q_bip (10 seeds)"), ("lift_u", "Semantic Coherence Lift U-only (BGE-small)")]):
            ax = axes[row_i, col_i]
            vals = [m[k][f"{metric}_mean"] for k in keys]
            errs = [m[k][f"{metric}_std"] for k in keys]
            ax.barh(y, vals, xerr=errs, color=colors, capsize=3, alpha=0.92)
            disp_keys = ["Bipartite-Leiden" if k == "BiMod-Louvain" else k for k in keys]
            ax.set_yticks(y); ax.set_yticklabels(disp_keys if col_i == 0 else [""] * len(keys), fontsize=8.5)
            ax.set_xlabel(xlabel, fontweight="bold")
            if row_i == 0:
                ax.set_title(ttl, fontweight="bold")
            ax.grid(axis="x", alpha=0.3); ax.invert_yaxis()
            for yi, v in zip(y, vals):
                ax.text(v + (0.008 if metric == "q_bip" else 0.0008), yi, f"{v:.4f}", va="center", fontsize=8)
            ax.set_xlim(0, max(vals) * 1.18)
    fig.suptitle("Hình 2: So sánh Q_bip và Coherence Lift trên GitHub 21K Core & Full (10 seeds T4)", fontsize=13, fontweight="bold", y=0.995)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig2_github_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()

# --- HÌNH 3: Nghiên cứu cắt bỏ có kiểm soát V2 & Lộ trình V1 -> V1_fair -> Minimal -> V2 ---
if nb2 and nb3:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    # Panel A: Lộ trình V1 -> V2
    tr = nb2["v1_transition_and_regularizers"]["github_core"]
    v1_raw = nb2["static"]["github_core"]["Attr-BiModGNN-v1 (Raw)"]
    v2_full = nb3["static"]["github_core"]["Attr-BiModGNN-v2 (Full)"]
    prog_labels = ["V1 (Raw)\nα=1.0", "V1 w/o L_col\n(Sụp cụm k=2.2)", "V1_fair\nL_col chuẩn hóa", "V1_fair + Center\n(Bản tối giản)", "V2 (Full)\nGated+Warmup"]
    prog_objs = [v1_raw, tr["V1 w/o L_col (alpha=0 — collapse)"], tr["V1_fair (alpha=1/(sqrt(K)-1))"], tr["V1_fair + Centering (Minimal)"], v2_full]
    p_vals = [o["q_bip_mean"] for o in prog_objs]
    p_errs = [o["q_bip_std"] for o in prog_objs]
    p_cols = [RED, "#991B1B", AMBER, BLUE, NAVY]
    x = np.arange(len(prog_labels))
    axes[0].bar(x, p_vals, yerr=p_errs, color=p_cols, capsize=4, alpha=0.92)
    axes[0].set_xticks(x); axes[0].set_xticklabels(prog_labels, fontsize=8.5)
    axes[0].set_ylabel("Q_bip (github_core)", fontweight="bold")
    axes[0].set_title("(a) Lộ trình khắc phục 2 nút thắt V1 → V2", fontweight="bold")
    axes[0].grid(axis="y", alpha=0.3); axes[0].set_ylim(0, 0.62)
    for xi, v, e in zip(x, p_vals, p_errs):
        axes[0].text(xi, v + e + 0.015, f"{v:.4f}\n±{e:.4f}", ha="center", va="bottom", fontsize=8)

    # Panel B: Controlled V2 ablations
    ab = nb3["ablations_core"]
    ab_names = [
        ("V2 (Full)", v2_full, NAVY),
        ("V2 SVD-only (warmup=40)", nb3["confounder_svd_only"]["github_core"], TEAL),
        ("V2 - Modality Dropout", ab["V2 - Modality Dropout"], BLUE),
        ("V2 - Gate (0.5/0.5)", ab["V2 - Gate (0.5/0.5)"], AMBER),
        ("V2 - Warmup MI", ab["V2 - Warmup MI"], "#EA580C"),
        ("V2 - Centering", ab["V2 - Centering"], RED),
    ]
    y = np.arange(len(ab_names))
    av = [o["q_bip_mean"] for _, o, _ in ab_names]
    ae = [o["q_bip_std"] for _, o, _ in ab_names]
    ac = [c for _, _, c in ab_names]
    axes[1].barh(y, av, xerr=ae, color=ac, capsize=4, alpha=0.92)
    axes[1].set_yticks(y); axes[1].set_yticklabels([n for n, _, _ in ab_names], fontsize=9)
    axes[1].set_xlabel("Q_bip (10 seeds, github_core)", fontweight="bold")
    bf = ab["brown_forsythe_v2_vs_fixed"]
    axes[1].set_title(f"(b) Cắt bỏ thành phần V2 (Brown–Forsythe Gate: F={bf['F']:.2f}, p={bf['p']:.3f})", fontweight="bold")
    axes[1].grid(axis="x", alpha=0.3); axes[1].invert_yaxis(); axes[1].set_xlim(0.42, 0.545)
    for yi, v, e in zip(y, av, ae):
        axes[1].text(v + e + 0.002, yi, f"{v:.4f} ± {e:.4f}", va="center", fontsize=8.3)
    fig.suptitle("Hình 3: Nghiên cứu cắt bỏ có kiểm soát 10 seeds trên GitHub Core", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig3_ablation_and_sensitivity.png", dpi=300, bbox_inches="tight")
    plt.close()

# --- HÌNH 4: PCA 2D không gian ẩn H_U (V1 Raw vs V2 Full, seed 42) ---
if p_pca1 and p_pca2:
    d1, d2 = np.load(p_pca1), np.load(p_pca2)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    for ax, d, ttl in zip(
        axes, [d1, d2],
        ["Attr-BiModGNN-v1 (Raw) — Không gian ẩn co cụm do dị hướng", "Attr-BiModGNN-v2 (Full) — Phân tách cụm rõ ràng"],
    ):
        ax.scatter(d["xy"][:, 0], d["xy"][:, 1], c=d["labels"], cmap="tab20", s=6, alpha=0.65, linewidths=0)
        ax.set_title(ttl, fontweight="bold"); ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.grid(alpha=0.25)
    fig.suptitle("Hình 4: So sánh PCA 2D không gian ẩn H_U (4.000 kho mẫu, GitHub Core, seed 42)", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig4_v2_latent_pca.png", dpi=300, bbox_inches="tight")
    plt.close()

# --- HÌNH 5: Đường cong hội tụ Soft Q_bip và Total Loss (V1 vs V1_fair vs V2) ---
if nb2 and nb3:
    c_v1 = nb2["convergence_curves"]["v1_raw_seed42"]
    c_vf = nb2["convergence_curves"]["v1_fair_seed42"]
    c_v2 = nb3["convergence_curves"]["v2_full_seed42"]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    for key, ttl, ylab, ax in [
        ("soft_qb", "(a) Bipartite Modularity mềm (Soft Q_bip) theo Epoch", "Soft Q_bip", axes[0]),
        ("loss", "(b) Hàm mất mát tổng L_total theo Epoch", "Total Loss", axes[1]),
    ]:
        ax.plot([x["ep"] for x in c_v1], [x[key] for x in c_v1], color=RED, lw=2.0, label="V1 (Raw, α=1.0)")
        ax.plot([x["ep"] for x in c_vf], [x[key] for x in c_vf], color=AMBER, lw=2.0, linestyle="--", label="V1_fair (L_col chuẩn hóa)")
        ax.plot([x["ep"] for x in c_v2], [x[key] for x in c_v2], color=NAVY, lw=2.2, label="V2 (Full, Warmup MI=40)")
        ax.axvline(40, color="#64748B", linestyle=":", lw=1.4, label="Mốc bật L_mi (ep=40)")
        ax.set_title(ttl, fontweight="bold"); ax.set_xlabel("Epoch"); ax.set_ylabel(ylab, fontweight="bold")
        ax.grid(alpha=0.3); ax.legend()
    fig.suptitle("Hình 5: Đường cong hội tụ giữa V1, V1_fair và V2 (GitHub Core, seed 42)", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig5_v1_vs_v2_convergence.png", dpi=300, bbox_inches="tight")
    plt.close()

# --- HÌNH 6: Tổng hợp đánh giá phản biện (Link Prediction + Inductive/Cold-Start + BiCoN Patched) ---
if nb1 and nb2 and nb3:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))
    # (a) Link Prediction Recall@10 & NDCG@10
    lp_items = [
        ("Popularity", nb1["link_prediction_baselines"]["Popularity"]),
        ("BiMod-BRIM", nb1["link_prediction_baselines"]["BiMod-BRIM (Top-in-Cluster)"]),
        ("V2 Soft W.", nb3["link_prediction_v2"]["V2 Soft Weighted"]),
        ("SVD-128", nb1["link_prediction_baselines"]["TruncatedSVD-128"]),
        ("V2 Soft Raw", nb3["link_prediction_v2"]["V2 Soft Raw"]),
    ]
    xl = np.arange(len(lp_items)); w = 0.36
    axes[0].bar(xl - w/2, [o["recall10_mean"] for _, o in lp_items], w, yerr=[o["recall10_std"] for _, o in lp_items], color=NAVY, label="Recall@10", capsize=3)
    axes[0].bar(xl + w/2, [o["ndcg10_mean"] for _, o in lp_items], w, yerr=[o["ndcg10_std"] for _, o in lp_items], color=TEAL, label="NDCG@10", capsize=3)
    axes[0].set_xticks(xl); axes[0].set_xticklabels([n for n, _ in lp_items], rotation=20, ha="right", fontsize=8.5)
    axes[0].set_ylabel("Điểm xếp hạng Top-10", fontweight="bold"); axes[0].set_title("(a) Gợi ý chủ đề (15% cạnh ẩn, 5s)", fontweight="bold")
    axes[0].grid(axis="y", alpha=0.3); axes[0].legend()

    # (b) Inductive & Cold-Start 0-edge (không rò rỉ)
    cs_items = [
        ("Topic-Maj (FE)", nb1["inductive_baselines"]["BiMod+Topic-Majority (Few-Edge)"], SLATE),
        ("V2 Few-Edge", nb3["inductive_v2"]["V2 Few-Edge"], NAVY),
        ("Text-kNN (CS)", nb1["inductive_baselines"]["BiMod+Text-kNN (Cold-Start)"], "#475569"),
        ("Text KM (CS)", nb1["inductive_baselines"]["Text K-Means (Cold-Start)"], LIGHT),
        ("V2 CS (deg=0)", nb3["inductive_v2"]["V2 Cold-Start (deg_u=0)"], BLUE),
        ("V2 CS (0-meta)", nb3["inductive_v2"]["V2 Cold-Start (stars=forks=deg_u=0)"], TEAL),
        ("Minimal CS", nb2["v1_fair_cent_coldstart"]["deg0"], AMBER),
        ("V2 CS drop=0", nb3["inductive_v2"]["V2 Cold-Start (svd_drop=0.0)"], RED),
    ]
    yc = np.arange(len(cs_items))
    axes[1].barh(yc, [o["q_bip_mean"] for _, o, _ in cs_items], xerr=[o["q_bip_std"] for _, o, _ in cs_items], color=[c for _, _, c in cs_items], capsize=3)
    axes[1].set_yticks(yc); axes[1].set_yticklabels([n for n, _, _ in cs_items], fontsize=8.3)
    axes[1].set_xlabel("Held-out Q_bip (5 seeds)", fontweight="bold"); axes[1].set_title("(b) Quy nạp Few-Edge & Cold-Start 0 cạnh", fontweight="bold")
    axes[1].grid(axis="x", alpha=0.3); axes[1].invert_yaxis()

    # (c) BiCoN+GCN gốc vs đã vá bằng 2 cải tiến (lr=1e-3, 10s Core)
    bc_items = [
        ("BiCoN 200ep\n(Gốc)", nb1["static"]["github_core"]["BiCoN+GCN (Eq.10, 200ep)"], RED),
        ("BiCoN 400ep\n(Gốc)", nb1["static"]["github_core"]["BiCoN+GCN (Eq.10, 400ep)"], "#EA580C"),
        ("BiCoN +\nL_col_norm", nb3["bicon_patched"]["github_core"]["BiCoN+GCN + L_col_norm (lr=1e-3)"], AMBER),
        ("BiCoN + L_col\n+ Center", nb3["bicon_patched"]["github_core"]["BiCoN+GCN + L_col_norm + Center (lr=1e-3)"], BLUE),
        ("V2 (Full)\n(Đề xuất)", nb3["static"]["github_core"]["Attr-BiModGNN-v2 (Full)"], NAVY),
    ]
    xb = np.arange(len(bc_items))
    bv = [o["q_bip_mean"] for _, o, _ in bc_items]
    be = [o["q_bip_std"] for _, o, _ in bc_items]
    axes[2].bar(xb, bv, yerr=be, color=[c for _, _, c in bc_items], capsize=4)
    axes[2].set_xticks(xb); axes[2].set_xticklabels([n for n, _, _ in bc_items], fontsize=8.2)
    axes[2].set_ylabel("Q_bip (10 seeds, github_core)", fontweight="bold"); axes[2].set_title("(c) Tác động 2 cải tiến lên BiCoN+GCN", fontweight="bold")
    axes[2].grid(axis="y", alpha=0.3); axes[2].set_ylim(0, 0.59)
    for xi, v, e in zip(xb, bv, be):
        axes[2].text(xi, v + e + 0.012, f"{v:.3f}", ha="center", fontsize=8.3)

    fig.suptitle("Hình 6: Tổng hợp đánh giá phản biện — Gợi ý chủ đề, Cold-Start không rò rỉ & Đối chứng BiCoN", fontsize=12.8, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig6_v2_evaluation_and_inductive.png", dpi=300, bbox_inches="tight")
    plt.close()

# --- HÌNH 7: Mở rộng quy mô 100,024 kho GitHub (Q_bip 10 seeds & Phình đại cạnh chiếu) ---
if nb1 and nb2 and nb3:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.9))
    order_100k = ["Attr-BiModGNN-v1 (Raw)", "Spectral-CoClus", "SHGP", "Attr-BiModGNN-v2 (Full)", "BiModGNN (w/o Attr)", "BiMod-BRIM", "BiMod-Louvain"]
    cols_100k = [RED, AMBER, SLATE, NAVY, TEAL, "#475569", "#334155"]
    for idx_a, (ds, ttl) in enumerate([("github_100k_core", "(a) GitHub 100K Core (V=14.4K)"), ("github_100k_full", "(b) GitHub 100K Full (V=97.9K)")]):
        m = merge_static(ds)
        y = np.arange(len(order_100k))
        vals = [m[k]["q_bip_mean"] for k in order_100k]
        errs = [m[k]["q_bip_std"] for k in order_100k]
        axes[idx_a].barh(y, vals, xerr=errs, color=cols_100k, capsize=3)
        disp_100k = ["Bipartite-Leiden" if k == "BiMod-Louvain" else k for k in order_100k]
        axes[idx_a].set_yticks(y); axes[idx_a].set_yticklabels(disp_100k if idx_a == 0 else [""] * len(order_100k), fontsize=8.8)
        axes[idx_a].set_xlabel("Q_bip (10 seeds T4)", fontweight="bold"); axes[idx_a].set_title(ttl, fontweight="bold")
        axes[idx_a].grid(axis="x", alpha=0.3); axes[idx_a].invert_yaxis(); axes[idx_a].set_xlim(0, 0.67)
        for yi, v in zip(y, vals):
            axes[idx_a].text(v + 0.012, yi, f"{v:.4f}", va="center", fontsize=8.3)

    # Panel (c): Phình đại cạnh chiếu (log scale)
    b_core = nb1["projection_blowup_100k"]["github_100k_core"]
    b_full = nb1["projection_blowup_100k"]["github_100k_full"]
    cats = ["100K Core\nHai phía |E|", "100K Core\nChiếu 1 phía\n(OOM >40GB)", "100K Full\nHai phía |E|", "100K Full\nChiếu 1 phía\n(OOM >40GB)"]
    counts = [b_core["bipartite_edges"], b_core["clique_pair_sum_upper"], b_full["bipartite_edges"], b_full["clique_pair_sum_upper"]]
    xb = np.arange(len(cats))
    axes[2].bar(xb, counts, color=[NAVY, RED, BLUE, "#991B1B"], alpha=0.92)
    axes[2].set_yscale("log"); axes[2].set_xticks(xb); axes[2].set_xticklabels(cats, fontsize=8.2)
    axes[2].set_ylabel("Số cạnh / cặp (thang log)", fontweight="bold"); axes[2].set_title("(c) Phình đại cạnh khi chiếu 1 phía", fontweight="bold")
    axes[2].grid(axis="y", alpha=0.3)
    for xi, c in zip(xb, counts):
        lbl = f"{c/1e6:.2f}M" if c < 1e9 else f"{c/1e9:.2f}B"
        axes[2].text(xi, c * 1.3, lbl, ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    axes[2].set_ylim(1e5, max(counts) * 5)

    fig.suptitle("Hình 7: Mở rộng quy mô lên 100.024 kho GitHub (Q_bip 10 seeds & Phình đại cạnh chiếu)", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig7_github_100k_scalability.png", dpi=300, bbox_inches="tight")
    plt.close()

# --- HÌNH 8: Kiểm chứng tổng quát hóa liên nền tảng 5 seeds (GitHub 25K & Hugging Face) ---
fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2))
for row_i, (ds, ttl) in enumerate([("github_25k", "GitHub 25K Full-Topic (giữ 'python', 25K×40.8K)"), ("huggingface", "Hugging Face Hub Model–Tag (23.9K×10.5K)")]):
    res_d = NB4_OUT["results"][ds]
    names = list(res_d.keys())
    cols = [NAVY if "Full" in n else (TEAL if "SVD" in n else (BLUE if "BRIM" in n else (AMBER if "LCC" in n else RED))) for n in names]
    x = np.arange(len(names))
    short_n = [n.replace("Attr-BiModGNN-v2 ", "V2 ").replace("Spectral-CoClus", "Spectral") for n in names]
    # Left: Q_bip
    qv = [res_d[n]["q_bip_mean"] for n in names]; qe = [res_d[n]["q_bip_std"] for n in names]
    axes[row_i, 0].bar(x, qv, yerr=qe, color=cols, capsize=4, alpha=0.92)
    axes[row_i, 0].set_xticks(x); axes[row_i, 0].set_xticklabels(short_n, rotation=15, ha="right", fontsize=8.8)
    axes[row_i, 0].set_ylabel("Q_bip (5 seeds)", fontweight="bold"); axes[row_i, 0].set_title(f"{ttl} — Q_bip", fontweight="bold")
    axes[row_i, 0].grid(axis="y", alpha=0.3); axes[row_i, 0].set_ylim(0, max(qv) * 1.24)
    for xi, v, e in zip(x, qv, qe):
        axes[row_i, 0].text(xi, v + e + 0.012, f"{v:.4f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    # Right: Runtime
    tv = [res_d[n]["train_sec_mean"] for n in names]; te = [res_d[n]["train_sec_std"] for n in names]
    axes[row_i, 1].bar(x, tv, yerr=te, color=cols, capsize=4, alpha=0.92)
    axes[row_i, 1].set_xticks(x); axes[row_i, 1].set_xticklabels(short_n, rotation=15, ha="right", fontsize=8.8)
    axes[row_i, 1].set_ylabel("Thời gian TB / seed (giây)", fontweight="bold"); axes[row_i, 1].set_title(f"{ttl} — Thời gian chạy", fontweight="bold")
    axes[row_i, 1].grid(axis="y", alpha=0.3); axes[row_i, 1].set_ylim(0, max(tv) * 1.25)
    for xi, v, e in zip(x, tv, te):
        axes[row_i, 1].text(xi, v + e + 0.25, f"{v:.2f}s", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

fig.suptitle("Hình 8: Kiểm chứng độ nhạy GitHub 25K và tổng quát hóa liên nền tảng Hugging Face Hub (5 seeds T4)", fontsize=13, fontweight="bold", y=0.995)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig8_cross_platform_5seeds.png", dpi=300, bbox_inches="tight")
plt.close()

# --- HÌNH 9: Ma trận khối đồng cụm Hugging Face (C_U^T A C_V chuẩn hóa theo hàng) ---
bm = np.array(NB4_OUT["hf_seed42_block_matrix"], dtype=np.float64)
q_hf42 = NB4_OUT["hf_seed42_q_bip"]
fig, ax = plt.subplots(figsize=(7.6, 6.2))
im = ax.imshow(bm, cmap="YlGnBu", aspect="auto", vmin=0.0, vmax=max(0.85, float(bm.max())))
cbar = plt.colorbar(im, ax=ax)
cbar.set_label("Tỷ lệ cạnh từ cụm Model sang cụm Tag", fontweight="bold")
ax.set_xlabel("Tag Cluster", fontweight="bold"); ax.set_ylabel("Model Cluster", fontweight="bold")
ax.set_title(f"Hình 9: Ma trận khối đồng cụm Hugging Face (Q_bip = {q_hf42:.4f}, seed 42)", fontweight="bold")
ax.set_xticks(np.arange(0, 16, 2)); ax.set_yticks(np.arange(0, 16, 2))
plt.tight_layout()
plt.savefig(FIG_DIR / "fig9_hf_cocluster_matrix.png", dpi=300, bbox_inches="tight")
plt.close()

# --- HÌNH 9b (Phụ lục / Slide): Đường cong hội tụ Loss & Q_bip trên Hugging Face ---
hist_hf = NB4_OUT["hf_seed42_history"]
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
eps = [h["ep"] for h in hist_hf]
axes[0].plot(eps, [h["loss"] for h in hist_hf], color=NAVY, lw=2.0, label="Total Loss")
axes[0].axvline(40, color=RED, linestyle="--", lw=1.4, label="MI Warmup (ep=40)")
axes[0].set_title("Hội tụ hàm mất mát Attr-BiModGNN v2 (Hugging Face)", fontweight="bold")
axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss", fontweight="bold"); axes[0].grid(alpha=0.3); axes[0].legend()
axes[1].plot(eps, [h["soft_qb"] for h in hist_hf], color=TEAL, lw=2.0, label="Soft Q_bip (train)")
axes[1].axhline(q_hf42, color=AMBER, linestyle=":", lw=2.0, label=f"Hard Q_bip = {q_hf42:.4f}")
axes[1].set_title("Bipartite Modularity Q_bip theo Epoch (Hugging Face)", fontweight="bold")
axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Q_bip", fontweight="bold"); axes[1].grid(alpha=0.3); axes[1].legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "fig9b_hf_convergence.png", dpi=300, bbox_inches="tight")
plt.close()

# Đóng gói trọn bộ biểu đồ báo cáo + JSON + Bảng 8
zip_path = WORK / "attr_bimodgnn_all_report_figures.zip"
exported = sorted(FIG_DIR.glob("*.png"))
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    zf.write(WORK / "nb4_cross_domain_results.json", arcname="nb4_cross_domain_results.json")
    zf.write(WORK / "SUMMARY_NB4_SECTION38.md", arcname="SUMMARY_NB4_SECTION38.md")
    for img in exported:
        zf.write(img, arcname=f"report_figures/{img.name}")

print(f"\n[ALL {len(exported)} REPORT FIGURES EXPORTED -> {zip_path.name} ({zip_path.stat().st_size/1e3:.1f} KB)]")
for img in exported:
    print(f"  - {img.name} ({img.stat().st_size/1e3:.1f} KB)")'''


def main() -> None:
    out_dir = pathlib.Path(r"d:\Long\SNA\bipartite_gnn_community_detection\notebooks\kaggle_showcase")
    out_dir.mkdir(parents=True, exist_ok=True)
    nb = {
        "cells": [
            md_cell(NB4_INTRO),
            md_cell("## Cell 1 — Môi trường, Đọc trực tiếp `github.db` & `huggingface.db`, Trích xuất Đặc trưng"),
            code_cell(NB4_CELL_1),
            md_cell("## Cell 2 — Cài đặt Mô hình Đối chứng (`Spectral`, `BiMod-BRIM 5×`, `V2 SVD-only`, `V2 Full`)"),
            code_cell(NB4_CELL_2),
            md_cell("## Cell 3 — Thực nghiệm 5 Seeds Mục 3.8 (`GitHub 25K` & `Hugging Face`) + Holm–Bonferroni"),
            code_cell(NB4_CELL_3),
            md_cell("## Cell 4 — Xuất Trọn bộ 9 Biểu đồ Báo cáo (300 DPI PNG) & Đóng gói ZIP"),
            code_cell(NB4_CELL_4),
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    pretty_p = out_dir / "04_cross_domain_25k_hf_and_all_figures_t4.ipynb"
    compact_p = out_dir / "04_cross_domain_25k_hf_and_all_figures_t4.compact.ipynb"
    pretty_p.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
    compact_p.write_text(json.dumps(nb, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    print(f"Generated: {pretty_p.name} ({pretty_p.stat().st_size:,} B) | compact ({compact_p.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
