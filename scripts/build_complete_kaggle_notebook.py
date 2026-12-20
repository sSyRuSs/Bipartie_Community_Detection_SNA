"""Build the unified, thoroughly commented Kaggle GPU T4 evaluation notebook:
notebooks/Attr_BiModGNN_V2_Complete_Evaluation_T4.ipynb

Combines Rebuttal Suite + Round 2 Final into ONE clean, reproducible notebook:
  - Cell 1: Environment, GPU check, data loading (auto /kaggle/input or signed URL)
  - Cell 2: Unified metrics (Q_bip, size-matched Coherence Lift, Exact MW-Holm, Levene, BiMod-BRIM K=16)
  - Cell 3: Attr-BiModGNN (V1/V2) architecture & O(|E|*K) differentiable loss
  - Cell 4: Exp 1 — 10-seed Controlled Ablation (8 variants + BiMod-BRIM K=16) + Levene + Exact MW-Holm
  - Cell 5: Exp 2 — 5-seed Fair Few-Edge Inductive & Strictly Leak-Free Cold-Start (deg_u=0.0)
  - Cell 6: Exp 3 — 5-seed Downstream Topic Recommendation (Link Prediction: Recall@10, NDCG@10)
  - Cell 7: Generate Fig 4, Fig 5, Fig 6 & export attr_bimodgnn_v2_complete_results.zip
"""
from __future__ import annotations

import ast
from pathlib import Path
import nbformat as nbf

ROOT = Path(r"d:\Long\SNA\bipartite_gnn_community_detection")
OUT_NB = ROOT / "notebooks" / "Attr_BiModGNN_V2_Complete_Evaluation_T4.ipynb"

GITHUB_CORE_URL = (
    "https://storage.googleapis.com/kagglesdsdata/datasets/13672169/22810644/github_core.pt"
    "?X-Goog-Algorithm=GOOG4-RSA-SHA256"
    "&X-Goog-Credential=gcp-kaggle-com%40kaggle-161607.iam.gserviceaccount.com%2F20261129%2Fauto%2Fstorage%2Fgoog4_request"
    "&X-Goog-Date=20261129T091200Z&X-Goog-Expires=259200&X-Goog-SignedHeaders=host"
    "&X-Goog-Signature=a92384c0d664b983b9a7f3d18e9786e94d92529c04aa6b452d8e7372ede2775b428eb23383ecbbf27c38aeec33e6b3be602533e0a6e5ab039e2fe8abd0198f133456e7626f0e962e7b406088259765c5b179d92312286f564a0fc070d0d4587a08ed4622e679030d3e7f422ca83f7d56982b680443ac2443d73bec194091ef391029b599a2a98ed4d6d5094aa9141a29c8ef3c08d64ec28283f0ae2a0b60086aad63b84651393ef05b93c0e715130142e9c7ba83f0fe9163a005a48f7519bfab4143013befe43159a97a61d24722b4ae8a8ec6cba12493dc8bcaac3d524060558531b87e819afbfc949fa8a3f8c52f9fe073de289763b4a1fcc95f7f24926df1"
)

MD_INTRO = """# Attr-BiModGNN (V1 -> V2): Bộ Thực Nghiệm Đánh Giá Hoàn Chỉnh trên Kaggle GPU Tesla T4

Notebook này gộp trọn bộ hai giai đoạn kiểm chứng phản biện (**Rebuttal Suite + Round 2 Final**) thành **1 quy trình tái lập duy nhất** (~12–14 phút trên Kaggle GPU T4) cho tiểu luận *“Phát hiện cộng đồng trực tiếp trên đồ thị hai phía có thuộc tính bằng Mạng Nơ-ron Đồ thị tối ưu Bipartite Modularity khả vi (Attr-BiModGNN): Thiết kế và đánh giá phản biện”*.

### Cấu trúc 7 Cell chính
1. **Cell 1 — Môi trường & Dữ liệu (`github_core.pt`):** Kiểm tra GPU, nạp đồ thị GitHub Core (`21.555` kho, `4.584` chủ đề, `141.041` cạnh).
2. **Cell 2 — Thước đo & Kiểm định thống kê:** $Q_{\\text{bip}}$, nền Semantic Coherence **bảo toàn phân bố kích thước cụm**, thuật toán cổ điển `BiMod-BRIM (K=16)`, kiểm định **Exact Mann–Whitney U + Holm–Bonferroni** và **Brown–Forsythe/Levene**.
3. **Cell 3 — Kiến trúc `Attr-BiModGNN` & Hàm mất mát $O(|E|\\cdot K)$:** Khử lệch tâm văn bản, Gated Fusion, Modality Dropout, chuẩn hóa phạt chống sụp cụm $L_{\\text{col}}/(\\sqrt{K}-1)$ và warm-up $L_{\\text{mi}}$.
4. **Cell 4 — Thực nghiệm 1 (Bảng 4):** Nghiên cứu cắt bỏ có kiểm soát **8 biến thể + `BiMod-BRIM (K=16)`** trên **10 seeds (`42..51`)**, phân tích cổng `gate_u`, kiểm định phương sai Levene và lưu dữ liệu vẽ Hình 4 & 5.
5. **Cell 5 — Thực nghiệm 2 (Bảng 5):** Suy luận quy nạp (**Few-Edge Inductive**) và **Cold-Start 0 cạnh không rò rỉ (`log1p(degree_u) = 0.0`)** trên `3.233` kho ẩn (5 seeds `42..46`) đối chứng `Topic-Majority`, `Text-kNN`, `Text K-Means`.
6. **Cell 6 — Thực nghiệm 3 (Bảng 6):** Tác vụ hạ nguồn **Gợi ý chủ đề (Link Prediction: Recall@10, NDCG@10)** trên 15% cạnh ẩn (5 seeds `42..46`), kiểm chứng trực tiếp xác suất mềm $C_U, C_V$ và biểu diễn ẩn $H_U, H_V$.
7. **Cell 7 — Xuất hình (`fig4`, `fig5`, `fig6`) & Đóng gói `.zip`:** Xuất toàn bộ số liệu JSON và 3 biểu đồ vào `/kaggle/working/attr_bimodgnn_v2_complete_results.zip`.
"""

MD_CELL_1 = """## Cell 1: Khởi tạo môi trường GPU & Tải dữ liệu `github_core.pt`
- Tự động tìm `github_core.pt` trong `/kaggle/input` nếu người dùng đã gắn dataset `nguyexenlong/github-dataset` trên giao diện Kaggle; nếu không có sẵn sẽ tự tải qua URL ký sẵn.
- Trích xuất ma trận đặc trưng kho `X_U_RAW` (`21555 x 409`), đặc trưng chủ đề `X_V_RAW` (`4584 x 385`), embedding ngữ nghĩa độc lập `BAAI/bge-small-en-v1.5` (`COH_U`, `COH_V`) và đặc trưng phổ `TruncatedSVD(128)`.
"""

CODE_CELL_1 = f"""# ==============================================================================
# CELL 1: KHỞI TẠO MÔI TRƯỜNG, HÀM TIỆN ÍCH CƠ BẢN & NẠP DỮ LIỆU GITHUB_CORE
# ==============================================================================
import json, math, os, random, time, urllib.request, zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from scipy.stats import levene, mannwhitneyu, pearsonr, ttest_ind
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.metrics import normalized_mutual_info_score
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 1. Chọn thiết bị tính toán (ưu tiên GPU Kaggle Tesla T4) và thư mục làm việc
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WORK = Path("/kaggle/working/complete_v2")
WORK.mkdir(parents=True, exist_ok=True)
print("Device:", DEVICE, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")

# 2. Tìm hoặc tải tệp dữ liệu github_core.pt (ưu tiên /kaggle/input để bền vững lâu dài)
pt_path = WORK / "github_core.pt"
kaggle_candidates = list(Path("/kaggle/input").rglob("github_core.pt")) if Path("/kaggle/input").exists() else []
if kaggle_candidates:
    pt_path = kaggle_candidates[0]
    print("Loaded from Kaggle Input:", pt_path)
elif not pt_path.exists():
    print("Downloading github_core.pt ...")
    urllib.request.urlretrieve("{GITHUB_CORE_URL}", pt_path)
    print("Downloaded:", pt_path, f"({{pt_path.stat().st_size:,}} bytes)")

# 3. Giải nén các tensor đồ thị hai phía
raw = torch.load(pt_path, map_location="cpu", weights_only=False)
NUM_U, NUM_V = int(raw["num_u"]), int(raw["num_v"])
EDGES = raw["edge_index_uv"].long()           # Cạnh hai phía (2, |E|): hàng 0 là kho u, hàng 1 là chủ đề v
X_U_RAW = raw["x_u"].float()                  # 409 chiều = 384 MiniLM + 22 one-hot ngôn ngữ + 3 cột (stars, forks, degree_u)
X_V_RAW = raw["x_v"].float()                  # 385 chiều = 384 MiniLM + 1 cột degree_v
COH_U = raw["coherence_u"].float().numpy()    # Embedding độc lập BAAI/bge-small-en-v1.5 cho phía kho U
COH_V = raw["coherence_v"].float().numpy()    # Embedding độc lập BAAI/bge-small-en-v1.5 cho phía chủ đề V
K = 16                                        # Số cộng đồng mục tiêu (ứng với 16 chủ đề hạt giống)
print(f"Dataset github_core: |U|={{NUM_U:,}}, |V|={{NUM_V:,}}, |E|={{EDGES.shape[1]:,}}, X_U={{tuple(X_U_RAW.shape)}}")

# 4. Cố định hạt giống ngẫu nhiên để đảm bảo khả năng tái lập
def set_seed(s: int):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)

# 5. Tính đặc trưng phổ cấu trúc TruncatedSVD(128) + StandardScaler trên ma trận kề thưa A và A^T
def compute_svd(edge_uv: torch.Tensor, nu: int, nv: int, n_comp: int = 128, seed: int = 42):
    e = edge_uv.numpy()
    adj = sparse.csr_matrix((np.ones(e.shape[1], dtype=np.float64), (e[0], e[1])), shape=(nu, nv))
    adj.sum_duplicates()
    adj.data.fill(1.0)
    mc = max(1, min(n_comp, min(adj.shape) - 1))
    svd_u_mod = TruncatedSVD(mc, random_state=seed)
    su_raw = svd_u_mod.fit_transform(adj)
    sv_raw = TruncatedSVD(mc, random_state=seed).fit_transform(adj.T.tocsr())
    su = StandardScaler().fit_transform(su_raw).astype(np.float32)
    sv = StandardScaler().fit_transform(sv_raw).astype(np.float32)
    return torch.from_numpy(su), torch.from_numpy(sv), adj, svd_u_mod

# 6. Xây dựng ma trận kề thưa nhị phân A và ma trận chuẩn hóa đối xứng hai phía A_tilde = D_U^(-1/2) A D_V^(-1/2)
def build_sp(edge_uv: torch.Tensor, nu: int, nv: int, dev, d_v_fixed=None):
    \"\"\"Nếu truyền d_v_fixed (từ tập train), dùng bậc chủ đề cố định đó khi chuẩn hóa A_new (tránh rò rỉ test).\"\"\"
    e = edge_uv.to(dev, dtype=torch.long)
    ones = torch.ones(e.shape[1], dtype=torch.float32, device=dev)
    a_raw = torch.sparse_coo_tensor(e, ones, (nu, nv), device=dev).coalesce()
    u_c, v_c = a_raw.indices()[0], a_raw.indices()[1]
    wb = torch.ones_like(a_raw.values())
    a_bin = torch.sparse_coo_tensor(a_raw.indices(), wb, (nu, nv), device=dev).coalesce()
    du = torch.zeros(nu, device=dev).scatter_add_(0, u_c, wb)
    dv = torch.zeros(nv, device=dev).scatter_add_(0, v_c, wb)
    dv_norm = d_v_fixed.to(dev) if d_v_fixed is not None else dv
    # Kẹp bậc tối thiểu >= 1.0 trước lũy thừa -0.5 để tránh chia 0 / NaN
    sv = du.clamp_min(1.0)[u_c].pow(-0.5) * dv_norm.clamp_min(1.0)[v_c].pow(-0.5)
    a_sym = torch.sparse_coo_tensor(a_raw.indices(), sv, (nu, nv), device=dev).coalesce()
    a_sym_t = torch.sparse_coo_tensor(torch.stack([v_c, u_c], 0), sv, (nv, nu), device=dev).coalesce()
    return dict(a_bin=a_bin, a_sym=a_sym, a_sym_t=a_sym_t, d_u=du, d_v=dv, m=float(a_bin._nnz()))

# 7. Khử độ lệch tâm không gian văn bản (Mean-Centering + L2 Normalization trên 384 chiều MiniLM)
def center_text(x: torch.Tensor, text_dim: int = 384, mu=None):
    out = x.clone()
    txt = out[:, :text_dim]
    m_v = txt.mean(0, keepdim=True) if mu is None else mu.to(x.device, x.dtype)
    out[:, :text_dim] = F.normalize(txt - m_v, p=2, dim=-1, eps=1e-8)
    return out, m_v.detach()

# Tính sẵn SVD toàn đồ thị một lần cho Thực nghiệm 1 và mốc tham chiếu Full-Graph
SVD_U_FULL, SVD_V_FULL, ADJ_FULL, _ = compute_svd(EDGES, NUM_U, NUM_V)
print("Precomputed full-graph TruncatedSVD(128) successfully.")
"""

MD_CELL_2 = """## Cell 2: Thước đo đánh giá, Kiểm định thống kê & Baseline cổ điển `BiMod-BRIM (K=16)`
- **`eval_all`:** Tính $Q_{\\text{bip}}$ của Barber, tỷ lệ cạnh nội cụm (`intra_edge_ratio`), số cụm khác rỗng (`k_u`) và **Semantic Coherence Lift** dùng **nền ngẫu nhiên bảo toàn phân bố kích thước cụm** (hoán vị nhãn cụm để tránh thiên lệch vi-cụm).
- **`holm`:** Hiệu chỉnh đa kiểm định Holm–Bonferroni cho họ $m$ phép so sánh.
- **`run_bimod_brim_k16`:** Thuật toán cổ điển khởi tạo `KMeans(K=16)` trên SVD + tối đa 25 vòng cập nhật luân phiên BRIM ($k_u \\le 16$).
"""

CODE_CELL_2 = """# ==============================================================================
# CELL 2: THƯỚC ĐO ĐÁNH GIÁ, KIỂM ĐỊNH THỐNG KÊ & BASELINE BIMOD-BRIM (K=16)
# ==============================================================================

# 1. Hiệu chỉnh đa kiểm định Holm-Bonferroni (giữ kiểm soát sai lầm loại I FWER)
def holm(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        running_max = max(running_max, min(1.0, float(pvals[idx]) * (m - rank)))
        adj[idx] = running_max
    return [float(x) for x in adj]

# 2. Tính Semantic Coherence gộp có trọng số trên cả hai phía U và V trong O(|c|*d)
def coh_uv_unified(cu, cv, pu, pv):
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
        # Công thức rút gọn: (||sum e_i||^2 - |c|) / (|c|*(|c|-1)) = cosine trung bình mọi cặp trong cụm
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

# 3. Hàm đánh giá tổng hợp (Q_bip, Intra-Edge, k_u, Coherence & Size-Matched Coherence Lift)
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
        # Nền ngẫu nhiên bảo toàn phân bố kích thước cụm: hoán vị ngẫu nhiên nhãn pu, pv
        rng = np.random.default_rng(seed_rand)
        rand_coh = coh_uv_unified(cu, cv, rng.permutation(pu), rng.permutation(pv))
        res["semantic_coherence"] = coh
        res["size_matched_rand_coh"] = rand_coh
        res["coherence_lift"] = coh - rand_coh
    return res

# 4. Baseline cổ điển BiMod-BRIM cố định K=16 (khởi tạo K-Means trên SVD + cập nhật luân phiên BRIM)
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

print("Metrics, Holm-Bonferroni, and BiMod-BRIM(K=16) ready.")
"""

MD_CELL_3 = """## Cell 3: Kiến trúc `Attr-BiModGNN` (V1 / V2) & Hàm mất mát khả vi $O(|E|\\cdot K)$
- **`FusionInput`:** Hỗ trợ đầy đủ 3 chế độ cắt bỏ (`gated` = cổng sigmoid V2, `fixed_avg` = cộng cố định `0.5/0.5`, `none` = chỉ dùng thuộc tính như V1) và **Modality Dropout** trên nhánh SVD (`svd_drop = 0.2`).
- **`BipartiteResLayer`:** 2 tầng truyền thông điệp hai phía có kết nối dư (Residual + LayerNorm + Dropout `0.3`).
- **`bimod_loss`:** Tối ưu đồng thời $-Q_{\\text{bip}} + \\alpha \\cdot L_{\\text{col\\_norm}} + \\beta \\cdot L_{\\text{mi}}$ bằng duy nhất 1 phép nhân thưa `A_CV = sparse.mm(A, C_V)`.
"""

CODE_CELL_3 = """# ==============================================================================
# CELL 3: KIẾN TRÚC ATTR-BIMODGNN (HỖ TRỢ MỌI BIẾN THỂ V1/V2) & HÀM MẤT MÁT
# ==============================================================================

class BipartiteResLayer(nn.Module):
    \"\"\"Một tầng truyền thông điệp hai chiều U <-> V có kết nối dư và LayerNorm.\"\"\"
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
    \"\"\"Tầng dung hợp nhánh phổ SVD và nhánh thuộc tính văn bản đã khử lệch tâm.\"\"\"
    def __init__(self, svd_d, attr_d, d=128, mode="gated", svd_drop=0.2):
        super().__init__()
        self.mode, self.svd_drop = mode, svd_drop
        self.pa, self.la = nn.Linear(attr_d, d), nn.LayerNorm(d)
        if mode in ("gated", "fixed_avg"):
            self.ps, self.ls = nn.Linear(svd_d, d), nn.LayerNorm(d)
            self.out_ln = nn.LayerNorm(d)
        if mode == "gated":
            self.gate = nn.Linear(2 * d, d)

    def forward(self, xs, xa):
        ha = self.la(F.relu(self.pa(xa)))
        # Chế độ V1 (mode='none') hoặc nút mới chưa có SVD (xs is None -> ép cổng g = 0)
        if self.mode == "none" or xs is None:
            return (self.out_ln(ha) if hasattr(self, "out_ln") else ha), None
        hs = self.ls(F.relu(self.ps(xs)))
        # Modality Dropout: tắt ngẫu nhiên nhánh SVD lúc train để nhánh văn bản tự đứng vững ở Cold-Start
        if self.training and self.svd_drop > 0:
            mask = (torch.rand((hs.shape[0], 1), device=hs.device) >= self.svd_drop).to(hs.dtype)
            hs = hs * mask
        if self.mode == "fixed_avg":
            return self.out_ln(0.5 * hs + 0.5 * ha), torch.full_like(hs, 0.5)
        g = torch.sigmoid(self.gate(torch.cat([hs, ha], -1)))
        return self.out_ln(g * hs + (1.0 - g) * ha), g


class FlexBiModGNN(nn.Module):
    \"\"\"Mô hình đồng phân cụm hai phía đầu-cuối Attr-BiModGNN.\"\"\"
    def __init__(self, svd_u, svd_v, attr_u, attr_v, k=16, fusion_mode="gated", svd_drop=0.2, d=128):
        super().__init__()
        self.in_u = FusionInput(svd_u, attr_u, d, fusion_mode, svd_drop)
        self.in_v = FusionInput(svd_v, attr_v, d, fusion_mode, svd_drop)
        self.layers = nn.ModuleList([BipartiteResLayer(d, 0.3), BipartiteResLayer(d, 0.3)])
        # Hai đầu phân cụm MLP 2 tầng (128 -> 128 -> K) + softmax (nhiệt độ tau = 1.0)
        self.hu = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Dropout(0.3), nn.Linear(d, k))
        self.hv = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Dropout(0.3), nn.Linear(d, k))

    def forward(self, xa_u, xa_v, a, at, xs_u=None, xs_v=None):
        hu, gu = self.in_u(xs_u, xa_u)
        hv, _ = self.in_v(xs_v, xa_v)
        for layer in self.layers:
            hu, hv = layer(hu, hv, a, at)
        cu, cv = F.softmax(self.hu(hu), -1), F.softmax(self.hv(hv), -1)
        return cu, cv, gu, hu, hv

    @torch.no_grad()
    def predict_cold_u(self, xa_u):
        \"\"\"Suy luận Cold-Start 0 cạnh: bỏ nhánh SVD (g=0), đặt thông điệp láng giềng = 0.\"\"\"
        self.eval()
        hu, _ = self.in_u(None, xa_u)
        z = torch.zeros_like(hu)
        for layer in self.layers:
            hu = layer.nu(hu + F.relu(layer.lu(torch.cat([hu, z], -1))))
        return F.softmax(self.hu(hu), -1)


def bimod_loss(sp, cu, cv, alpha=1.0, beta=0.1, scale_inv=True):
    \"\"\"Hàm mất mát khả vi O(|E|*K): L_bmod + alpha * L_col_norm + beta * L_mi.\"\"\"
    mf, nu, nv, k = sp["m"], cu.shape[0], cv.shape[0], cu.shape[1]
    # 1. Tính đúng 1 lần phép nhân thưa A_CV (n x K) và tái sử dụng cho cả Q_bip lẫn L_mi
    acv = torch.sparse.mm(sp["a_bin"], cv)
    qb = (torch.sum(cu * acv) / mf) - torch.dot((cu.T @ sp["d_u"]) / mf, (cv.T @ sp["d_v"]) / mf)
    # 2. Phạt chống sụp cụm chuẩn hóa theo (sqrt(K) - 1) ở V2 để luôn thuộc [0, 1]
    sk = math.sqrt(float(k))
    den = (sk - 1.0) if scale_inv else 1.0
    lcol = 0.5 * (
        (((sk / nu) * torch.norm(cu.sum(0), 2) - 1.0) / den)
        + (((sk / nv) * torch.norm(cv.sum(0), 2) - 1.0) / den)
    )
    # 3. Thông tin tương hỗ đồng cụm L_mi = -I(K; L) trên ma trận nhỏ P_KL (K x K)
    if beta > 0:
        pkl = ((cu.T @ acv) / mf).clamp_min(0.0) + 1e-12
        denom = (pkl.sum(1, keepdim=True) * pkl.sum(0, keepdim=True)).clamp_min(1e-12)
        lmi = -torch.sum(pkl * torch.log(pkl / denom))
    else:
        lmi = torch.tensor(0.0, device=cu.device)
    return -qb + alpha * lcol + beta * lmi, float(qb.detach().item())


def run_variant(edges, nu, nv, xu_raw, xv_raw, svd_u, svd_v, seed, cfg, coh_u=None, coh_v=None, track_curve=False):
    \"\"\"Huấn luyện 1 cấu hình mô hình trong 200 epochs trên GPU và trả về chỉ số + ngữ cảnh.\"\"\"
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
    model = FlexBiModGNN(
        svd_u.shape[1], svd_v.shape[1], xau.shape[1], xav.shape[1], K,
        fusion_mode=fmode, svd_drop=cfg.get("svd_drop", 0.2),
    ).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)

    curve = []
    model.train()
    for ep in range(200):
        opt.zero_grad(set_to_none=True)
        cu, cv, _, _, _ = model(xau, xav, sp["a_sym"], sp["a_sym_t"], xsu, xsv)
        b_eff = 0.1 if ep >= cfg.get("warmup_ep", 40) else 0.0
        loss, qsoft = bimod_loss(
            sp, cu, cv, alpha=cfg.get("alpha", 1.0), beta=b_eff, scale_inv=cfg.get("scale_inv", True)
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if track_curve:
            curve.append(dict(epoch=ep + 1, soft_q=qsoft, loss=float(loss.detach().item())))

    model.eval()
    with torch.no_grad():
        cu, cv, gu, hu_lat, hv_lat = model(xau, xav, sp["a_sym"], sp["a_sym_t"], xsu, xsv)
        pu, pv = cu.argmax(1).cpu().numpy(), cv.argmax(1).cpu().numpy()

    met = eval_all(edges.numpy(), nu, nv, pu, pv, coh_u, coh_v, seed_rand=seed)
    if gu is not None:
        g_node = gu.detach().mean(dim=1).cpu().numpy()
        deg_u = np.log1p(sp["d_u"].cpu().numpy())
        met["gate_u_mean"] = float(np.mean(g_node))
        met["gate_u_node_std"] = float(np.std(g_node))
        met["gate_deg_corr"] = float(pearsonr(g_node, deg_u)[0]) if np.std(g_node) > 1e-8 else 0.0

    ctx = dict(
        mu_u=mu_u, xav=xav, xsv=xsv, d_v_train=sp["d_v"].detach().clone(),
        cu=cu.cpu().numpy(), cv=cv.cpu().numpy(), pu=pu, pv=pv,
        hu=hu_lat.cpu().numpy(), hv=hv_lat.cpu().numpy(), curve=curve,
    )
    return met, model, ctx

print("Attr-BiModGNN model and O(|E|*K) loss ready.")
"""

MD_CELL_4 = """## Cell 4: Thực nghiệm 1 — Nghiên cứu cắt bỏ có kiểm soát (Bảng 4, 10 seeds `42..51`)
- Chạy **8 biến thể V1/V2** (bao gồm mốc công bằng `V1_fair (alpha=0.333)` và `V1_fair + Centering`) cùng **`BiMod-BRIM (K=16)`** trên cùng 10 seeds và cùng nền Coherence bảo toàn phân bố kích thước cụm.
- Tính kiểm định **Exact Mann–Whitney U (`method='exact'`) + Holm–Bonferroni** và kiểm định phương sai **Brown–Forsythe/Levene (`center='median'`)** giữa `V2_full` và `V2_fixed_avg_05`.
- Lưu dữ liệu seed 42 để vẽ **Hình 4 (PCA không gian ẩn $H_U$)** và **Hình 5 (đường cong hội tụ V1 vs V1-fair vs V2)**.
"""

CODE_CELL_4 = """# ==============================================================================
# CELL 4: THỰC NGHIỆM 1 — ABLATION 8 BIẾN THỂ + BIMOD-BRIM (10 SEEDS, BẢNG 4)
# ==============================================================================
ABLATION_CFGS = {
    "V1_orig_alpha1":     dict(use_centering=False, fusion_mode="none",      scale_inv=False, alpha=1.0,     warmup_ep=0,  svd_drop=0.0),
    "V1_fair_alpha033":   dict(use_centering=False, fusion_mode="none",      scale_inv=False, alpha=1.0/3.0, warmup_ep=0,  svd_drop=0.0),
    "V1_fair_plus_cent":  dict(use_centering=True,  fusion_mode="none",      scale_inv=False, alpha=1.0/3.0, warmup_ep=0,  svd_drop=0.0),
    "V2_no_centering":    dict(use_centering=False, fusion_mode="gated",     scale_inv=True,  alpha=1.0,     warmup_ep=40, svd_drop=0.2),
    "V2_fixed_avg_05":    dict(use_centering=True,  fusion_mode="fixed_avg", scale_inv=True,  alpha=1.0,     warmup_ep=40, svd_drop=0.2),
    "V2_no_mi_warmup":    dict(use_centering=True,  fusion_mode="gated",     scale_inv=True,  alpha=1.0,     warmup_ep=0,  svd_drop=0.2),
    "V2_no_mod_drop":     dict(use_centering=True,  fusion_mode="gated",     scale_inv=True,  alpha=1.0,     warmup_ep=40, svd_drop=0.0),
    "V2_full":            dict(use_centering=True,  fusion_mode="gated",     scale_inv=True,  alpha=1.0,     warmup_ep=40, svd_drop=0.2),
}

ablation_raw = {k: [] for k in ABLATION_CFGS}
ablation_raw["BiMod_BRIM_K16"] = []
curves_s42, latents_s42 = {}, {}

# 1. Chạy 10 seeds cho 8 biến thể GNN trên GPU T4
for name, cfg in ABLATION_CFGS.items():
    t0 = time.perf_counter()
    for s in range(42, 52):
        need_track = (s == 42 and name in ("V1_orig_alpha1", "V1_fair_alpha033", "V2_full"))
        met, _, ctx = run_variant(
            EDGES, NUM_U, NUM_V, X_U_RAW, X_V_RAW, SVD_U_FULL, SVD_V_FULL,
            s, cfg, COH_U, COH_V, track_curve=need_track,
        )
        ablation_raw[name].append(met)
        if need_track:
            curves_s42[name] = ctx["curve"]
            latents_s42[name] = (ctx["hu"], ctx["pu"])
    qs = [r["q_bip"] for r in ablation_raw[name]]
    lifts = [r["coherence_lift"] for r in ablation_raw[name]]
    kus = [r["k_u"] for r in ablation_raw[name]]
    extra = ""
    if "gate_u_node_std" in ablation_raw[name][0]:
        gm = np.mean([r["gate_u_mean"] for r in ablation_raw[name]])
        gs = np.mean([r["gate_u_node_std"] for r in ablation_raw[name]])
        gc = np.mean([r["gate_deg_corr"] for r in ablation_raw[name]])
        extra = f" | gate={gm:.3f} (std={gs:.4f}, r_deg={gc:+.3f})"
    print(f"{name:19s} | Q_bip={np.mean(qs):.4f} +/- {np.std(qs, ddof=1):.4f} | Lift={np.mean(lifts):+.4f} | k_u={np.mean(kus):.1f}{extra} ({time.perf_counter()-t0:.1f}s)")

# 2. Chạy đối chứng BiMod-BRIM (K=16) trên cùng 10 seeds
t0 = time.perf_counter()
for s in range(42, 52):
    pu_b, pv_b = run_bimod_brim_k16(ADJ_FULL, SVD_U_FULL.numpy(), SVD_V_FULL.numpy(), s, K)
    ablation_raw["BiMod_BRIM_K16"].append(eval_all(EDGES.numpy(), NUM_U, NUM_V, pu_b, pv_b, COH_U, COH_V, seed_rand=s))
qs_b = [r["q_bip"] for r in ablation_raw["BiMod_BRIM_K16"]]
lifts_b = [r["coherence_lift"] for r in ablation_raw["BiMod_BRIM_K16"]]
print(f"{'BiMod_BRIM_K16':19s} | Q_bip={np.mean(qs_b):.4f} +/- {np.std(qs_b, ddof=1):.4f} | Lift={np.mean(lifts_b):+.4f} | k_u=16.0 ({time.perf_counter()-t0:.1f}s)")

# 3. Kiểm định Exact Mann-Whitney U + Holm-Bonferroni (m=8) và Brown-Forsythe/Levene phương sai cổng
v2_qs = np.array([r["q_bip"] for r in ablation_raw["V2_full"]])
comp_names = [n for n in ablation_raw if n != "V2_full"]
raw_mw_p = [float(mannwhitneyu(v2_qs, [r["q_bip"] for r in ablation_raw[n]], alternative="two-sided", method="exact").pvalue) for n in comp_names]
adj_mw_p = holm(raw_mw_p)
raw_w_p = [float(ttest_ind(v2_qs, [r["q_bip"] for r in ablation_raw[n]], equal_var=False).pvalue) for n in comp_names]
adj_w_p = holm(raw_w_p)

lev_stat, lev_p = levene(v2_qs, [r["q_bip"] for r in ablation_raw["V2_fixed_avg_05"]], center="median")
print(f"\\nBrown-Forsythe/Levene variance test (V2_full vs V2_fixed_avg_05): F={lev_stat:.4f}, p={lev_p:.4f}")

ablation_summary = {}
for name, rows in ablation_raw.items():
    qs = np.array([r["q_bip"] for r in rows])
    entry = dict(
        q_bip_mean=float(np.mean(qs)), q_bip_std=float(np.std(qs, ddof=1)),
        coh_mean=float(np.mean([r["semantic_coherence"] for r in rows])),
        lift_mean=float(np.mean([r["coherence_lift"] for r in rows])),
        k_u_mean=float(np.mean([r["k_u"] for r in rows])),
    )
    if "gate_u_node_std" in rows[0]:
        entry["gate_u_mean"] = float(np.mean([r["gate_u_mean"] for r in rows]))
        entry["gate_u_node_std"] = float(np.mean([r["gate_u_node_std"] for r in rows]))
        entry["gate_deg_corr"] = float(np.mean([r["gate_deg_corr"] for r in rows]))
    if name != "V2_full":
        idx = comp_names.index(name)
        entry["p_mw_exact"] = raw_mw_p[idx]
        entry["p_mw_exact_holm"] = adj_mw_p[idx]
        entry["p_welch_holm"] = adj_w_p[idx]
    ablation_summary[name] = entry
"""

MD_CELL_5 = """## Cell 5: Thực nghiệm 2 — Suy luận quy nạp & Cold-Start không rò rỉ (Bảng 5, 5 seeds)
- Tách ẩn 15% kho (`3.233` kho mới) trên `github_core` qua 5 seeds `42..46`.
- **Kiểm soát rò rỉ tuyệt đối:**
  - `TruncatedSVD`, vector trung bình $\\mu_U$ và `StandardScaler(log1p(degree_v))` chỉ ước lượng trên 85% tập huấn luyện.
  - Ở **Cold-Start 0 cạnh**, cột 408 (`log1p(degree_u)`) của mọi kho ẩn được **che cứng về `0.0`** để mô hình không biết trước số chủ đề thật.
  - Ở **Few-Edge Inductive**, ma trận $\\tilde{A}_{\\text{new}}$ chuẩn hóa bậc chủ đề theo bậc cố định của tập huấn luyện `d_V_train`.
- Đối chứng trực tiếp với 3 baseline nhẹ: `BiMod + Topic-Majority`, `BiMod + Text-kNN (k=5)`, và `Text K-Means (K=16)`.
"""

CODE_CELL_5 = """# ==============================================================================
# CELL 5: THỰC NGHIỆM 2 — FEW-EDGE INDUCTIVE & COLD-START KHÔNG RÒ RỈ (BẢNG 5)
# ==============================================================================
edges_np = EDGES.numpy()
ind_keys = ("v2_few_edge", "bimod_topic_maj", "v2_cold_deg0", "v2_nodrop_deg0", "bimod_text_knn", "text_kmeans_cold")
ind_runs = {k: [] for k in ind_keys}

for seed in [42, 43, 44, 45, 46]:
    # 1. Chia 85% kho huấn luyện / 15% kho kiểm thử ẩn (3.233 kho)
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

    # 2. Tính lại đặc trưng bậc chủ đề & SVD CHỈ trên 85% tập huấn luyện (không rò rỉ)
    deg_v_tr = np.bincount(tr_e[1], minlength=NUM_V).astype(np.float32)
    xv_tr = X_V_RAW.clone()
    xv_tr[:, 384:385] = torch.from_numpy(StandardScaler().fit_transform(np.log1p(deg_v_tr).reshape(-1, 1)).astype(np.float32))
    svd_u_tr, svd_v_tr, adj_tr, _ = compute_svd(torch.from_numpy(tr_e), len(tr_u), NUM_V, 128, seed=42)

    # 3. Huấn luyện V2 Full, V2 không Modality Dropout và mốc Full-Graph
    _, m_v2, ctx_v2 = run_variant(torch.from_numpy(tr_e), len(tr_u), NUM_V, X_U_RAW[tr_u], xv_tr, svd_u_tr, svd_v_tr, seed, ABLATION_CFGS["V2_full"])
    _, m_nd, ctx_nd = run_variant(torch.from_numpy(tr_e), len(tr_u), NUM_V, X_U_RAW[tr_u], xv_tr, svd_u_tr, svd_v_tr, seed, ABLATION_CFGS["V2_no_mod_drop"])
    _, _, ctx_full = run_variant(EDGES, NUM_U, NUM_V, X_U_RAW, X_V_RAW, SVD_U_FULL, SVD_V_FULL, seed, ABLATION_CFGS["V2_full"])
    ref_v2 = ctx_full["pu"][te_u]

    bm_tr_u, bm_tr_v = run_bimod_brim_k16(adj_tr, svd_u_tr.numpy(), svd_v_tr.numpy(), seed, K)
    bm_full_u, _ = run_bimod_brim_k16(ADJ_FULL, SVD_U_FULL.numpy(), SVD_V_FULL.numpy(), seed, K)
    ref_bm = bm_full_u[te_u]

    # 4. Chuẩn bị đặc trưng kho ẩn: CHE CỨNG cột 408 (log1p(degree_u) = 0.0) cho Cold-Start
    x_te_few, _ = center_text(X_U_RAW[te_u].to(DEVICE), 384, mu=ctx_v2["mu_u"])
    x_te_cold_raw = X_U_RAW[te_u].clone(); x_te_cold_raw[:, 408] = 0.0
    x_te_cold, _ = center_text(x_te_cold_raw.to(DEVICE), 384, mu=ctx_v2["mu_u"])

    # --- (A) Few-Edge Inductive: V2 (dùng bậc chủ đề cố định tập train d_V_train) ---
    sp_te = build_sp(torch.from_numpy(te_e), len(te_u), NUM_V, DEVICE, d_v_fixed=ctx_v2["d_v_train"])
    torch.cuda.synchronize(DEVICE); t0 = time.perf_counter()
    with torch.no_grad():
        p_few = m_v2(x_te_few, ctx_v2["xav"], sp_te["a_sym"], sp_te["a_sym_t"], xs_u=None, xs_v=ctx_v2["xsv"])[0].argmax(1).cpu().numpy()
    torch.cuda.synchronize(DEVICE); ms_few = (time.perf_counter() - t0) * 1000.0
    r_few = eval_all(te_e, len(te_u), NUM_V, p_few, ctx_v2["pv"], COH_U[te_u], COH_V, seed)
    r_few.update(latency_ms=ms_few, nmi_vs_full=float(normalized_mutual_info_score(ref_v2, p_few)))
    ind_runs["v2_few_edge"].append(r_few)

    # --- (B) Few-Edge Baseline: BiMod-BRIM + Topic-Majority Voting (CPU) ---
    t0 = time.perf_counter()
    adj_te = sparse.csr_matrix((np.ones(te_e.shape[1], np.float32), (te_e[0], te_e[1])), shape=(len(te_u), NUM_V))
    pv_oh = sparse.csr_matrix((np.ones(NUM_V, np.float32), (np.arange(NUM_V), bm_tr_v)), shape=(NUM_V, K))
    p_maj = np.asarray((adj_te @ pv_oh).toarray()).argmax(axis=1).astype(np.int64)
    ms_maj = (time.perf_counter() - t0) * 1000.0
    r_maj = eval_all(te_e, len(te_u), NUM_V, p_maj, bm_tr_v, COH_U[te_u], COH_V, seed)
    r_maj.update(latency_ms=ms_maj, nmi_vs_full=float(normalized_mutual_info_score(ref_bm, p_maj)))
    ind_runs["bimod_topic_maj"].append(r_maj)

    # --- (C) Zero-Edge Cold-Start: V2 Full (deg_u=0.0, GPU) ---
    torch.cuda.synchronize(DEVICE); t0 = time.perf_counter()
    p_c = m_v2.predict_cold_u(x_te_cold).argmax(1).cpu().numpy()
    torch.cuda.synchronize(DEVICE); ms_c = (time.perf_counter() - t0) * 1000.0
    r_c = eval_all(te_e, len(te_u), NUM_V, p_c, ctx_v2["pv"], COH_U[te_u], COH_V, seed)
    r_c.update(latency_ms=ms_c, nmi_vs_full=float(normalized_mutual_info_score(ref_v2, p_c)))
    ind_runs["v2_cold_deg0"].append(r_c)

    # --- (D) Zero-Edge Cold-Start Ablation: V2 tắt Modality Dropout ---
    p_nd = m_nd.predict_cold_u(x_te_cold).argmax(1).cpu().numpy()
    r_nd = eval_all(te_e, len(te_u), NUM_V, p_nd, ctx_nd["pv"], COH_U[te_u], COH_V, seed)
    r_nd.update(latency_ms=ms_c, nmi_vs_full=float(normalized_mutual_info_score(ref_v2, p_nd)))
    ind_runs["v2_nodrop_deg0"].append(r_nd)

    # --- (E) Cold-Start Baseline: BiMod + Text-kNN (k=5, GPU cosine) ---
    x_tr_txt = center_text(X_U_RAW[tr_u], 384, mu=ctx_v2["mu_u"].cpu())[0][:, :384].numpy()
    x_te_txt = x_te_cold[:, :384].cpu().numpy()
    x_tr_t, x_te_t = torch.from_numpy(x_tr_txt).to(DEVICE), torch.from_numpy(x_te_txt).to(DEVICE)
    bm_tr_t = torch.from_numpy(bm_tr_u).to(DEVICE)
    torch.cuda.synchronize(DEVICE); t0 = time.perf_counter()
    topk_lbl = bm_tr_t[(x_te_t @ x_tr_t.T).topk(5, dim=1).indices]
    p_knn = F.one_hot(topk_lbl, num_classes=K).sum(1).argmax(1).cpu().numpy()
    torch.cuda.synchronize(DEVICE); ms_knn = (time.perf_counter() - t0) * 1000.0
    r_knn = eval_all(te_e, len(te_u), NUM_V, p_knn, bm_tr_v, COH_U[te_u], COH_V, seed)
    r_knn.update(latency_ms=ms_knn, nmi_vs_full=float(normalized_mutual_info_score(ref_bm, p_knn)))
    ind_runs["bimod_text_knn"].append(r_knn)

    # --- (F) Cold-Start Baseline: Text K-Means (K=16, Hungarian-aligned, CPU) ---
    km = KMeans(K, n_init=5, random_state=seed).fit(x_tr_txt)
    cm = np.zeros((K, K), np.int64); np.add.at(cm, (km.labels_, bm_tr_u), 1)
    ri, ci = linear_sum_assignment(-cm); mp = np.zeros(K, np.int64); mp[ri] = ci
    t0 = time.perf_counter()
    p_km = mp[km.predict(x_te_txt)]
    ms_km = (time.perf_counter() - t0) * 1000.0
    r_km = eval_all(te_e, len(te_u), NUM_V, p_km, bm_tr_v, COH_U[te_u], COH_V, seed)
    r_km.update(latency_ms=ms_km, nmi_vs_full=float(normalized_mutual_info_score(ref_bm, p_km)))
    ind_runs["text_kmeans_cold"].append(r_km)

ind_summary = {}
print("=== EXP 2: Fair Inductive & Leak-Free Cold-Start (3,233 unseen repos, 5 seeds) ===")
for m, rows in ind_runs.items():
    ind_summary[m] = {k: dict(mean=float(np.mean([r[k] for r in rows])), std=float(np.std([r[k] for r in rows], ddof=1)))
                      for k in ("latency_ms", "q_bip", "intra_edge_ratio", "coherence_lift", "nmi_vs_full")}
    print(f"  {m:18s} | {ind_summary[m]['latency_ms']['mean']:6.2f} ms | Q={ind_summary[m]['q_bip']['mean']:.4f} +/- {ind_summary[m]['q_bip']['std']:.4f} | Lift={ind_summary[m]['coherence_lift']['mean']:+.4f} | NMI={ind_summary[m]['nmi_vs_full']['mean']:.4f}")
"""

MD_CELL_6 = """## Cell 6: Thực nghiệm 3 — Tác vụ hạ nguồn Gợi ý chủ đề / Link Prediction (Bảng 6, 5 seeds)
- Ẩn ngẫu nhiên 15% cạnh kho–chủ đề trên `github_core` (5 seeds `42..46`), huấn luyện lại hoàn toàn các mô hình chỉ trên 85% cạnh còn lại (tính lại bậc & SVD trên 85% cạnh train để tránh rò rỉ).
- Xếp hạng toàn bộ `4.584` chủ đề chưa quan sát và đo **Recall@10** & **NDCG@10** cho 6 phương pháp: `Popularity`, `BiMod-BRIM (K=16)`, `SVD-128`, `V2 Soft C_U C_V^T`, `V2 Soft C_U (C_V ⊙ log(1+d_V))^T`, và `V2 Latent H_U H_V^T`.
"""

CODE_CELL_6 = """# ==============================================================================
# CELL 6: THỰC NGHIỆM 3 — GỢI Ý CHỦ ĐỀ HẠ NGUỒN (LINK PREDICTION, BẢNG 6)
# ==============================================================================

def eval_link_pred(score_fn, train_adj_csr, test_dict, topk=10):
    \"\"\"Đánh giá Recall@10 và NDCG@10 theo từng lô 512 kho để tiết kiệm RAM.\"\"\"
    recalls, ndcgs = [], []
    test_users = list(test_dict.keys())
    for st in range(0, len(test_users), 512):
        u_batch = test_users[st:st + 512]
        scores = score_fn(u_batch).copy()
        for row_i, u in enumerate(u_batch):
            # Che các chủ đề đã xuất hiện ở tập huấn luyện
            seen = train_adj_csr.indices[train_adj_csr.indptr[u]:train_adj_csr.indptr[u + 1]]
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

lp_results = {m: [] for m in ("popularity", "bimod_brim_k16", "svd_128", "v2_soft_cc", "v2_soft_cc_deg", "v2_latent_hh")}

for seed in [42, 43, 44, 45, 46]:
    # 1. Chia ngẫu nhiên 85% cạnh train / 15% cạnh test
    rng = np.random.default_rng(seed)
    n_e = edges_np.shape[1]
    perm = rng.permutation(n_e)
    n_te = int(round(0.15 * n_e))
    te_e, tr_e = edges_np[:, perm[:n_te]], edges_np[:, perm[n_te:]]

    # 2. Tính lại cột bậc & SVD chỉ từ 85% cạnh train (không rò rỉ)
    deg_u_tr = np.bincount(tr_e[0], minlength=NUM_U).astype(np.float32)
    deg_v_tr = np.bincount(tr_e[1], minlength=NUM_V).astype(np.float32)
    xu_tr = X_U_RAW.clone(); xu_tr[:, 408:409] = torch.from_numpy(StandardScaler().fit_transform(np.log1p(deg_u_tr).reshape(-1, 1)).astype(np.float32))
    xv_tr = X_V_RAW.clone(); xv_tr[:, 384:385] = torch.from_numpy(StandardScaler().fit_transform(np.log1p(deg_v_tr).reshape(-1, 1)).astype(np.float32))
    svd_u_tr, svd_v_tr, adj_tr, svd_mod = compute_svd(torch.from_numpy(tr_e), NUM_U, NUM_V, 128, seed=42)

    test_dict = {}
    for u, v in zip(te_e[0], te_e[1]):
        test_dict.setdefault(int(u), set()).add(int(v))

    # 3. Huấn luyện V2 & BiMod-BRIM chỉ trên 85% cạnh train
    _, _, ctx_v2 = run_variant(torch.from_numpy(tr_e), NUM_U, NUM_V, xu_tr, xv_tr, svd_u_tr, svd_v_tr, seed, ABLATION_CFGS["V2_full"])
    bm_u, bm_v = run_bimod_brim_k16(adj_tr, svd_u_tr.numpy(), svd_v_tr.numpy(), seed, K)
    pop = np.log1p(deg_v_tr)

    # 4. Chấm điểm & đánh giá 6 phương pháp
    lp_results["popularity"].append(eval_link_pred(lambda ub: np.tile(pop, (len(ub), 1)), adj_tr, test_dict))
    bm_cv = np.eye(K, dtype=np.float32)[bm_v] * pop[:, None]
    lp_results["bimod_brim_k16"].append(eval_link_pred(lambda ub: np.eye(K, dtype=np.float32)[bm_u[ub]] @ bm_cv.T, adj_tr, test_dict))

    u_svd_r = svd_mod.transform(adj_tr).astype(np.float32)
    v_svd_r = svd_mod.components_.T.astype(np.float32)
    lp_results["svd_128"].append(eval_link_pred(lambda ub: u_svd_r[ub] @ v_svd_r.T, adj_tr, test_dict))

    cu_m, cv_m = ctx_v2["cu"], ctx_v2["cv"]
    lp_results["v2_soft_cc"].append(eval_link_pred(lambda ub: cu_m[ub] @ cv_m.T, adj_tr, test_dict))
    lp_results["v2_soft_cc_deg"].append(eval_link_pred(lambda ub: cu_m[ub] @ (cv_m * pop[:, None]).T, adj_tr, test_dict))

    hu_n = ctx_v2["hu"] / np.maximum(np.linalg.norm(ctx_v2["hu"], axis=1, keepdims=True), 1e-8)
    hv_n = ctx_v2["hv"] / np.maximum(np.linalg.norm(ctx_v2["hv"], axis=1, keepdims=True), 1e-8)
    lp_results["v2_latent_hh"].append(eval_link_pred(lambda ub: hu_n[ub] @ hv_n.T, adj_tr, test_dict))

lp_summary = {}
print("=== EXP 3: Downstream Topic Recommendation (Link Prediction, 15% held-out edges, 5 seeds) ===")
for m, rows in lp_results.items():
    r10 = [r["recall10"] for r in rows]; n10 = [r["ndcg10"] for r in rows]
    lp_summary[m] = dict(recall10_mean=float(np.mean(r10)), recall10_std=float(np.std(r10, ddof=1)),
                         ndcg10_mean=float(np.mean(n10)), ndcg10_std=float(np.std(n10, ddof=1)))
    print(f"  {m:18s} | Recall@10={np.mean(r10):.4f} +/- {np.std(r10, ddof=1):.4f} | NDCG@10={np.mean(n10):.4f} +/- {np.std(n10, ddof=1):.4f}")
"""

MD_CELL_7 = """## Cell 7: Vẽ đủ 3 hình (`fig4`, `fig5`, `fig6`) & Đóng gói kết quả `.zip`
- **Hình 4 (`fig4_v2_latent_pca.png`):** Phép chiếu PCA 2D trên không gian ẩn $H_U$ sau 2 tầng GNN giữa V1 và V2.
- **Hình 5 (`fig5_v1_vs_v2_convergence.png`):** Đường cong hội tụ `soft Q_bip` và `L_total` qua 200 epochs của V1, V1-fair và V2.
- **Hình 6 (`fig6_v2_evaluation_and_inductive.png`):** Biểu đồ 3 khung tổng hợp Link Prediction, Suy luận quy nạp/Cold-Start không rò rỉ và Cắt bỏ có kiểm soát.
- Đóng gói tất cả vào `/kaggle/working/attr_bimodgnn_v2_complete_results.zip`.
"""

CODE_CELL_7 = """# ==============================================================================
# CELL 7: VẼ HÌNH 4, HÌNH 5, HÌNH 6 & ĐÓNG GÓI TOÀN BỘ KẾT QUẢ RA FILE ZIP
# ==============================================================================
plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold"})

# --- HÌNH 4: PCA 2D không gian ẩn H_U sau GNN (V1 gốc vs V2 đầy đủ, seed 42) ---
fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=180)
for ax, key, title in [
    (axes[0], "V1_orig_alpha1", "Attr-BiModGNN-v1 (alpha=1.0, unscaled L_col)"),
    (axes[1], "V2_full", "Attr-BiModGNN-v2 (Centering + Gated + L_col_norm)"),
]:
    hu_mat, pu_lbl = latents_s42[key]
    coords = PCA(n_components=2, random_state=42).fit_transform(hu_mat)
    idx_sub = np.random.default_rng(42).choice(len(coords), size=min(8000, len(coords)), replace=False)
    ax.scatter(coords[idx_sub, 0], coords[idx_sub, 1], c=pu_lbl[idx_sub], cmap="tab20", s=4, alpha=0.55)
    ax.set_title(title)
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    ax.grid(True, linestyle="--", alpha=0.3)
plt.tight_layout()
fig4_path = WORK / "fig4_v2_latent_pca.png"
plt.savefig(fig4_path, dpi=180, bbox_inches="tight")
plt.close(fig)

# --- HÌNH 5: Đường cong hội tụ soft Q_bip và L_total (V1 vs V1_fair vs V2) ---
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=180)
styles = [
    ("V1_orig_alpha1", "V1 orig (alpha=1.0)", "#C00000", "--"),
    ("V1_fair_alpha033", "V1 fair (alpha=0.333)", "#ED7D31", "-."),
    ("V2_full", "V2 full (Gated + Centering)", "#4472C4", "-"),
]
for key, lbl, col, ls in styles:
    ep = [r["epoch"] for r in curves_s42[key]]
    axes[0].plot(ep, [r["soft_q"] for r in curves_s42[key]], label=lbl, color=col, linestyle=ls, linewidth=2.0)
    axes[1].plot(ep, [r["loss"] for r in curves_s42[key]], label=lbl, color=col, linestyle=ls, linewidth=2.0)
axes[0].set_title("(a) Soft Q_bip Convergence (200 epochs)"); axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Soft Q_bip")
axes[1].set_title("(b) Total Loss Convergence (200 epochs)"); axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("L_total")
for ax in axes:
    ax.grid(True, linestyle="--", alpha=0.35); ax.legend(frameon=False)
plt.tight_layout()
fig5_path = WORK / "fig5_v1_vs_v2_convergence.png"
plt.savefig(fig5_path, dpi=180, bbox_inches="tight")
plt.close(fig)

# --- HÌNH 6: Tổng hợp 3 bảng đánh giá chính (Link Prediction, Inductive/Cold-Start, Ablation) ---
fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.4), dpi=180)
# (a) Link Prediction
lp_order = [("popularity", "Popularity"), ("bimod_brim_k16", "BiMod-BRIM\\n(K=16)"), ("v2_soft_cc_deg", "V2 Soft\\n(deg-wt)"),
            ("svd_128", "SVD-128"), ("v2_soft_cc", "V2 Soft\\n(raw)"), ("v2_latent_hh", "V2 Latent\\nH_U H_V")]
x = np.arange(len(lp_order)); w = 0.36
axes[0].bar(x - w/2, [lp_summary[k]["recall10_mean"] for k, _ in lp_order], w, label="Recall@10", color="#4472C4")
axes[0].bar(x + w/2, [lp_summary[k]["ndcg10_mean"] for k, _ in lp_order], w, label="NDCG@10", color="#ED7D31")
axes[0].set_xticks(x); axes[0].set_xticklabels([lbl for _, lbl in lp_order], fontsize=8)
axes[0].set_ylabel("Score (15% held-out edges)"); axes[0].set_title("(a) Downstream Topic Recommendation")
axes[0].set_ylim(0, 0.25); axes[0].grid(axis="y", linestyle="--", alpha=0.35); axes[0].legend(frameon=False, fontsize=8.5)

# (b) Fair Inductive & Leak-Free Cold-Start
ind_order = [
    ("bimod_topic_maj", "BiMod+\\nTopicMaj", "#70AD47"), ("v2_few_edge", "V2 Full\\n(Few-Edge)", "#4472C4"),
    ("bimod_text_knn", "BiMod+\\nText-kNN", "#70AD47"), ("text_kmeans_cold", "Text\\nK-Means", "#A5A5A5"),
    ("v2_cold_deg0", "V2 Full\\n(Cold 0-e)", "#4472C4"), ("v2_nodrop_deg0", "V2 NoDrop\\n(Cold 0-e)", "#C00000"),
]
x2 = np.arange(len(ind_order))
axes[1].bar(x2, [ind_summary[k]["q_bip"]["mean"] for k, _, _ in ind_order],
            yerr=[ind_summary[k]["q_bip"]["std"] for k, _, _ in ind_order], capsize=3,
            color=[c for _, _, c in ind_order], width=0.62)
axes[1].set_xticks(x2); axes[1].set_xticklabels([lbl for _, lbl, _ in ind_order], fontsize=7.8)
axes[1].set_ylabel("Held-out Q_bip (deg_u=0 masked)"); axes[1].set_title("(b) Fair Inductive & Leak-Free Cold-Start")
axes[1].set_ylim(0, 0.58); axes[1].grid(axis="y", linestyle="--", alpha=0.35)

# (c) Controlled Ablation + Levene p-value
ab_order = [
    ("V1_orig_alpha1", "V1\\n(a=1.0)", "#C00000"), ("V1_fair_alpha033", "V1_fair\\n(a=0.33)", "#ED7D31"),
    ("V1_fair_plus_cent", "V1_fair+\\nCenter", "#FFC000"), ("V2_fixed_avg_05", "V2\\nFixedAvg", "#5B9BD5"),
    ("V2_full", "V2\\nFull", "#4472C4"), ("BiMod_BRIM_K16", "BiMod\\nBRIM(16)", "#70AD47"),
]
x3 = np.arange(len(ab_order))
axes[2].bar(x3, [ablation_summary[k]["q_bip_mean"] for k, _, _ in ab_order],
            yerr=[ablation_summary[k]["q_bip_std"] for k, _, _ in ab_order], capsize=3,
            color=[c for _, _, c in ab_order], width=0.62)
axes[2].set_xticks(x3); axes[2].set_xticklabels([lbl for _, lbl, _ in ab_order], fontsize=8)
axes[2].set_ylabel("Q_bip (10 seeds, github_core)")
axes[2].set_title(f"(c) Ablation (Levene p={lev_p:.2f} ns)")
axes[2].set_ylim(0, 0.60); axes[2].grid(axis="y", linestyle="--", alpha=0.35)

plt.tight_layout()
fig6_path = WORK / "fig6_v2_evaluation_and_inductive.png"
plt.savefig(fig6_path, dpi=180, bbox_inches="tight")
plt.close(fig)

# --- LƯU TOÀN BỘ KẾT QUẢ JSON & ĐÓNG GÓI FILE ZIP ---
summary = dict(
    ablation_10seeds=ablation_summary,
    levene_v2_vs_fixed_avg=dict(stat=float(lev_stat), p=float(lev_p)),
    inductive_leak_free_5seeds=ind_summary,
    link_prediction_5seeds=lp_summary,
)
json_path = WORK / "complete_evaluation_summary.json"
json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

zip_out = Path("/kaggle/working/attr_bimodgnn_v2_complete_results.zip")
with zipfile.ZipFile(zip_out, "w", zipfile.ZIP_DEFLATED) as zf:
    for p in (json_path, fig4_path, fig5_path, fig6_path):
        zf.write(p, p.name)
print(f"DONE! Saved unified results zip: {zip_out} ({zip_out.stat().st_size:,} bytes)")
"""


def main() -> None:
    code_cells = [CODE_CELL_1, CODE_CELL_2, CODE_CELL_3, CODE_CELL_4, CODE_CELL_5, CODE_CELL_6, CODE_CELL_7]
    for idx, src in enumerate(code_cells, 1):
        ast.parse(src)
        print(f"Cell {idx} syntax OK ({len(src.splitlines())} lines)")

    nb = nbf.v4.new_notebook()
    nb.cells = [
        nbf.v4.new_markdown_cell(MD_INTRO.strip()),
        nbf.v4.new_markdown_cell(MD_CELL_1.strip()),
        nbf.v4.new_code_cell(CODE_CELL_1.strip()),
        nbf.v4.new_markdown_cell(MD_CELL_2.strip()),
        nbf.v4.new_code_cell(CODE_CELL_2.strip()),
        nbf.v4.new_markdown_cell(MD_CELL_3.strip()),
        nbf.v4.new_code_cell(CODE_CELL_3.strip()),
        nbf.v4.new_markdown_cell(MD_CELL_4.strip()),
        nbf.v4.new_code_cell(CODE_CELL_4.strip()),
        nbf.v4.new_markdown_cell(MD_CELL_5.strip()),
        nbf.v4.new_code_cell(CODE_CELL_5.strip()),
        nbf.v4.new_markdown_cell(MD_CELL_6.strip()),
        nbf.v4.new_code_cell(CODE_CELL_6.strip()),
        nbf.v4.new_markdown_cell(MD_CELL_7.strip()),
        nbf.v4.new_code_cell(CODE_CELL_7.strip()),
    ]
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    with OUT_NB.open("w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Saved unified notebook: {OUT_NB} ({OUT_NB.stat().st_size:,} bytes, {len(nb.cells)} cells)")


if __name__ == "__main__":
    main()
