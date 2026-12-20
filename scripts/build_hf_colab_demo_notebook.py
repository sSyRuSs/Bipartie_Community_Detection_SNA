"""Generate a self-contained Google Colab demo notebook for Attr-BiModGNN v2 on Hugging Face (huggingface_raw.csv)
with Google Drive mounting, HF tag cleaning (likes >= 2, downloads >= 1000), and 12h-safe checkpoint/backup.
"""
import ast
import json
from pathlib import Path

OUT_PATH = Path(r"d:\Long\SNA\bipartite_gnn_community_detection\notebooks\Attr_BiModGNN_HuggingFace_Colab_Demo.ipynb")


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip().splitlines()],
    }


def code_cell(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.strip().splitlines()],
    }


CELLS = [
    md_cell("""
# Attr-BiModGNN v2 — Google Colab Demo trên Hugging Face (`huggingface_raw.csv`)

Notebook này demo đầy đủ mô hình **Attr-BiModGNN v2** (*Phát hiện cộng đồng trực tiếp trên đồ thị hai phía có thuộc tính bằng Mạng Nơ-ron Đồ thị tối ưu Bipartite Modularity khả vi*) trên hệ sinh thái mô hình AI mã nguồn mở **Hugging Face Hub** (`Model ↔ Tag`), đọc trực tiếp từ **Google Drive**.

### Tính năng chính
1. **Kết nối trực tiếp Google Drive:** Tự động mount `/content/drive` để đọc `huggingface_raw.csv` và lưu toàn bộ cache/checkpoint/kết quả lên Drive.
2. **Làm sạch chuẩn cho Hugging Face Hub:**
   - Giữ model đạt **`likes ≥ 2`** và **`downloads ≥ 1.000`** (cột `stars` = likes, `forks` = downloads).
   - Lọc tag tiền tố metadata (`region:*`, `license:*`, `dataset:*`, `arxiv:*`, `base_model:*`), cờ nền tảng gạch dưới, 8 tag metadata gạch nối (`safetensors`, `eval-results`, `model-index`…) và mã ngôn ngữ ISO 639-1 2 chữ cái (giữ 11 từ viết tắt công nghệ).
   - Tạo đồ thị hai phía gốc $G = (U, V, E)$: **Nút $U$ = Model (`23.872`)**, **Nút $V$ = Tag công nghệ (`10.508`)**, **Cạnh $E$ = Model gắn Tag (`176.378`)**.
3. **Checkpoint & Backup an toàn trước giới hạn 12 giờ của Colab:**
   - Cache MiniLM embedding + Structural SVD lên Google Drive.
   - Lưu `checkpoint_latest.pt`, `checkpoint_best.pt` và backup định kỳ `checkpoint_backup_ep*.pt` theo kiểu ghi nguyên tử (*atomic write*).
   - Bộ bảo vệ thời gian chạy (`max_runtime_hours = 11.5`): tự động lưu checkpoint + backup và dừng an toàn trước mốc 12h; chạy lại sẽ **tự động khôi phục (resume)** đúng epoch đã dừng.
4. **Demo ứng dụng trực tiếp:** Cold-Start Inductive Prediction cho model mới (0 cạnh tag) và Tag Recommendation (Link Prediction).

> **Khuyến nghị trên Google Colab:** Chọn `Runtime → Change runtime type → T4 GPU`.
"""),

    md_cell("## 1. Kết nối Google Drive, cấu hình & thiết lập Checkpoint / Backup 12h"),

    code_cell("""
import importlib.util
if importlib.util.find_spec("sentence_transformers") is None:
    import subprocess, sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "sentence-transformers"])

import json
import math
import os
import random
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler

SESSION_START_TIME = time.monotonic()

# ===== KẾT NỐI GOOGLE DRIVE =====
IN_COLAB = importlib.util.find_spec("google.colab") is not None
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive", force_remount=False)

# ===== ĐƯỜNG DẪN TRÊN GOOGLE DRIVE (sửa nếu bạn đặt file trong thư mục con khác) =====
DRIVE_CSV_PATH = Path("/content/drive/MyDrive/huggingface_raw.csv")
WORK_DIR = Path("/content/drive/MyDrive/Attr_BiModGNN_HF_Colab") if IN_COLAB else Path("./attr_bimodgnn_hf_colab_work")
CKPT_DIR = WORK_DIR / "checkpoints"
BACKUP_DIR = WORK_DIR / "backups"
CACHE_DIR = WORK_DIR / "cache"
for d in (WORK_DIR, CKPT_DIR, BACKUP_DIR, CACHE_DIR):
    d.mkdir(parents=True, exist_ok=True)

# ===== CẤU HÌNH MÔ HÌNH & BẢO VỆ RUNTIME 12H =====
CONFIG = {
    "min_likes": 2,           # Tương ứng cột stars >= 2
    "min_downloads": 1000,    # Tương ứng cột forks >= 1,000
    "k": 16,                  # Số đồng cụm mục tiêu K
    "hidden_dim": 128,        # Số chiều ẩn GNN
    "num_layers": 2,          # Số tầng BipartiteResidualLayer
    "epochs": 200,            # Tổng số epoch huấn luyện
    "warmup_mi_epochs": 40,   # Warmup trước khi bật Co-Cluster MI
    "lr": 0.005,
    "weight_decay": 1e-4,
    "dropout": 0.3,
    "svd_drop_prob": 0.2,     # Modality Dropout cho suy luận Cold-Start
    "alpha": 1.0,             # Trọng số Scale-Invariant Collapse Regularization
    "beta": 0.1,              # Trọng số Co-Cluster MI
    "tau": 1.0,               # Softmax temperature
    "seed": 42,
    "text_model": "sentence-transformers/all-MiniLM-L6-v2",
    # Cấu hình Checkpoint & Backup
    "checkpoint_every": 20,       # Lưu checkpoint định kỳ mỗi 20 epoch
    "backup_every": 50,           # Tạo bản sao backup riêng mỗi 50 epoch
    "max_runtime_hours": 11.5,    # Dừng & backup an toàn trước giới hạn 12h của Colab
    "resume_from_checkpoint": True,
}

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def atomic_torch_save(obj, path: Path):
    \"\"\"Ghi file an toàn qua tệp tạm để tránh hỏng checkpoint nếu Colab ngắt giữa chừng.\"\"\"
    path = Path(path)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp_path)
    os.replace(tmp_path, path)

def elapsed_hours() -> float:
    return (time.monotonic() - SESSION_START_TIME) / 3600.0

set_seed(CONFIG["seed"])
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if not DRIVE_CSV_PATH.exists():
    raise FileNotFoundError(
        f"Chưa tìm thấy tệp dữ liệu tại {DRIVE_CSV_PATH}. "
        "Hãy tải huggingface_raw.csv lên Google Drive (MyDrive/huggingface_raw.csv) hoặc sửa biến DRIVE_CSV_PATH ở trên."
    )

print(f"Device    : {DEVICE}")
print(f"Dataset   : {DRIVE_CSV_PATH} ({DRIVE_CSV_PATH.stat().st_size / 1e6:.2f} MB)")
print(f"Work dir  : {WORK_DIR} (checkpoints & backups lưu trực tiếp trên Drive)")
"""),

    md_cell("## 2. Làm sạch dữ liệu Hugging Face (`likes ≥ 2`, `downloads ≥ 1.000`, lọc tag nhiễu) & Dựng Đồ thị Hai phía $G = (U, V, E)$"),

    code_cell("""
TOPIC_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,49}$")
EXCLUDED_METADATA_TAGS = frozenset({
    "safetensors", "eval-results", "model-index", "custom-code",
    "text-generation-inference", "text-embeddings-inference",
    "has-space", "not-for-all-audiences",
})
TECH_TWO_LETTER_TAGS = frozenset({"ai", "cv", "rl", "qa", "tf", "go", "js", "py", "ui", "ux", "vr"})

TOP_20_PIPELINES = (
    "transformers", "text-generation", "image-text-to-text", "text-to-image",
    "automatic-speech-recognition", "image-classification", "text-classification",
    "text-to-speech", "feature-extraction", "token-classification", "translation",
    "fill-mask", "sentence-similarity", "image-to-image", "any-to-any",
    "image-to-video", "text-to-video", "reinforcement-learning", "object-detection",
    "diffusers",
)

def parse_hf_tags(val):
    if isinstance(val, str):
        try:
            val = json.loads(val)
        except json.JSONDecodeError:
            return []
    if not isinstance(val, list):
        return []
    return sorted({
        t for item in val if isinstance(item, str)
        if (t := item.strip().lower())
        and TOPIC_RE.fullmatch(t)
        and t not in EXCLUDED_METADATA_TAGS
        and not (len(t) == 2 and t.isalpha() and t not in TECH_TWO_LETTER_TAGS)
    })

raw_df = pd.read_csv(DRIVE_CSV_PATH)
print(f"Số dòng thô trong huggingface_raw.csv: {len(raw_df):,}")

df = raw_df.drop_duplicates("repo_id").copy()
df["tags_list"] = df["topics_json"].map(parse_hf_tags)
df["language"] = df["language"].fillna("Unknown").astype(str).str.strip().replace("", "Unknown")
df["description"] = df["description"].fillna("").astype(str)
df["likes"] = pd.to_numeric(df["stars"], errors="coerce").fillna(0).clip(lower=0).astype(int)
df["downloads"] = pd.to_numeric(df["forks"], errors="coerce").fillna(0).clip(lower=0).astype(int)

before_filter = len(df)
df = df[
    (df["likes"] >= CONFIG["min_likes"])
    & (df["downloads"] >= CONFIG["min_downloads"])
    & df["tags_list"].map(bool)
].sort_values("repo_id").reset_index(drop=True)

print(f"Sau lọc (likes >= {CONFIG['min_likes']}, downloads >= {CONFIG['min_downloads']:,}): {len(df):,} / {before_filter:,} models")

# Dựng bảng cạnh hai phía (model_id -> tag)
edge_rows = [(int(r.repo_id), t) for r in df.itertuples(index=False) for t in r.tags_list]
edges_df = pd.DataFrame(edge_rows, columns=["repo_id", "tag"]).drop_duplicates()

models_df = df.copy()
tags_list = sorted(edges_df["tag"].unique().tolist())

model_to_idx = {int(rid): i for i, rid in enumerate(models_df["repo_id"].tolist())}
tag_to_idx = {t: j for j, t in enumerate(tags_list)}

u_idx = edges_df["repo_id"].map(model_to_idx).to_numpy(dtype=np.int64)
v_idx = edges_df["tag"].map(tag_to_idx).to_numpy(dtype=np.int64)
edge_index_uv = np.vstack([u_idx, v_idx])

NUM_U = len(models_df)
NUM_V = len(tags_list)
NUM_E = edge_index_uv.shape[1]
deg_u_np = np.bincount(u_idx, minlength=NUM_U).astype(np.float64)
deg_v_np = np.bincount(v_idx, minlength=NUM_V).astype(np.float64)
models_df["effective_tag_count"] = deg_u_np.astype(int)

print("=== ĐỒ THỊ HAI PHÍA G = (U, V, E) [Hugging Face] ===")
print(f"  |U| (Models)       : {NUM_U:,}")
print(f"  |V| (Tags)         : {NUM_V:,}")
print(f"  |E| (Model-Tag)    : {NUM_E:,}")
print(f"  Bậc TB Model / Tag : {deg_u_np.mean():.2f} / {deg_v_np.mean():.2f}")
"""),

    md_cell(r"""
## 3. Trích xuất Đặc trưng Đa phương thức (có Cache trên Google Drive)

- **Nhánh thuộc tính nút $U$ (409-d):** `384-d` MiniLM (`modelId: pipeline/library`) + `22-d` One-hot Pipeline/Library + `3-d` chuẩn hóa `log1p(likes, downloads, degree_u)`.
- **Nhánh thuộc tính nút $V$ (385-d):** `384-d` MiniLM (tên tag đổi `-` thành khoảng trắng) + `1-d` chuẩn hóa `log1p(degree_v)`.
- **Nhánh cấu trúc (128-d):** `TruncatedSVD` trên ma trận liên thuộc $A$ và $A^T$ (chuẩn hóa `StandardScaler`).
- **Isotropic Text Centering:** Trừ vector trung bình $\mu$ và chuẩn hóa L2 cho khối 384-d.
- Toàn bộ embedding & SVD được cache vào `WORK_DIR/cache/` trên Drive để khi resume sau 12h không cần tính lại.
"""),

    code_cell("""
from sentence_transformers import SentenceTransformer

def encode_texts(texts, model_name, batch_size=256):
    encoder = SentenceTransformer(model_name, device=str(DEVICE))
    with torch.inference_mode():
        emb = encoder.encode(
            list(texts),
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True,
        )
    return np.asarray(emb, dtype=np.float32)

def build_pipeline_onehot(pipelines):
    pipe_map = {p: i for i, p in enumerate(TOP_20_PIPELINES)}
    out = np.zeros((len(pipelines), 22), dtype=np.float32)
    for idx, raw_p in enumerate(pipelines):
        p = str(raw_p) if raw_p else "Unknown"
        col = pipe_map.get(p, 20 if p in ("Unknown", "") else 21)
        out[idx, col] = 1.0
    return out

t0 = time.perf_counter()
model_texts = [
    f"{name.replace('/', ' ').replace('-', ' ')}: {desc}" if desc else name.replace("/", " ").replace("-", " ")
    for name, desc in zip(models_df["full_name"], models_df["description"])
]
tag_texts = [t.replace("-", " ") for t in tags_list]

emb_cache = CACHE_DIR / f"hf_minilm_emb_u{NUM_U}_v{NUM_V}.npz"
if emb_cache.exists():
    cached = np.load(emb_cache)
    emb_u, emb_v = cached["emb_u"], cached["emb_v"]
    print(f"Đã khôi phục MiniLM embedding từ Drive cache: {emb_cache.name}")
else:
    print(f"Đang trích xuất MiniLM embeddings ({CONFIG['text_model']}) trên {DEVICE}...")
    emb_u = encode_texts(model_texts, CONFIG["text_model"])
    emb_v = encode_texts(tag_texts, CONFIG["text_model"])
    tmp_npz = emb_cache.with_suffix(".tmp.npz")
    np.savez_compressed(tmp_npz, emb_u=emb_u, emb_v=emb_v)
    os.replace(tmp_npz, emb_cache)
    print(f"Đã lưu MiniLM cache lên Drive: {emb_cache}")

pipe_oh = build_pipeline_onehot(models_df["language"].tolist())
num_u_raw = np.column_stack([
    np.log1p(models_df["likes"].to_numpy(dtype=np.float64)),
    np.log1p(models_df["downloads"].to_numpy(dtype=np.float64)),
    np.log1p(deg_u_np),
])
u_num_scaler = StandardScaler().fit(num_u_raw)
num_u_scaled = u_num_scaler.transform(num_u_raw).astype(np.float32)
raw_x_u = torch.from_numpy(np.hstack([emb_u, pipe_oh, num_u_scaled]).astype(np.float32))

v_deg_scaler = StandardScaler().fit(np.log1p(deg_v_np).reshape(-1, 1))
num_v_scaled = v_deg_scaler.transform(np.log1p(deg_v_np).reshape(-1, 1)).astype(np.float32)
raw_x_v = torch.from_numpy(np.hstack([emb_v, num_v_scaled]).astype(np.float32))

svd_dim = min(128, min(NUM_U, NUM_V) - 1)
svd_cache = CACHE_DIR / f"hf_svd_{svd_dim}_u{NUM_U}_v{NUM_V}.npz"
if svd_cache.exists():
    sc = np.load(svd_cache)
    svd_u, svd_v = sc["svd_u"], sc["svd_v"]
    print(f"Đã khôi phục Structural SVD từ Drive cache: {svd_cache.name}")
else:
    print("Đang tính TruncatedSVD (128-d) trên ma trận kề thưa A và A^T...")
    adj_scipy = sparse.csr_matrix((np.ones(NUM_E, dtype=np.float32), (u_idx, v_idx)), shape=(NUM_U, NUM_V))
    svd_u = StandardScaler().fit_transform(
        TruncatedSVD(n_components=svd_dim, random_state=CONFIG["seed"]).fit_transform(adj_scipy)
    ).astype(np.float32)
    svd_v = StandardScaler().fit_transform(
        TruncatedSVD(n_components=svd_dim, random_state=CONFIG["seed"]).fit_transform(adj_scipy.T)
    ).astype(np.float32)
    tmp_svd = svd_cache.with_suffix(".tmp.npz")
    np.savez_compressed(tmp_svd, svd_u=svd_u, svd_v=svd_v)
    os.replace(tmp_svd, svd_cache)
    print(f"Đã lưu SVD cache lên Drive: {svd_cache}")

x_svd_u = torch.from_numpy(svd_u).to(DEVICE)
x_svd_v = torch.from_numpy(svd_v).to(DEVICE)

print(f"Hoàn tất bước đặc trưng trong {time.perf_counter() - t0:.1f}s | x_u={tuple(raw_x_u.shape)}, x_v={tuple(raw_x_v.shape)}")
"""),

    md_cell("## 4. Kiến trúc Attr-BiModGNN v2 & Hàm mục tiêu Bipartite Modularity khả vi"),

    code_cell("""
def center_and_normalize_text_block(x: torch.Tensor, text_dim: int = 384, mean_vec=None):
    out = x.clone()
    txt = out[:, :text_dim]
    mu = txt.mean(dim=0, keepdim=True) if mean_vec is None else mean_vec.to(device=x.device, dtype=x.dtype)
    out[:, :text_dim] = F.normalize(txt - mu, p=2, dim=-1, eps=1e-8)
    return out, mu.detach()

def build_sparse_tensors(edge_index: np.ndarray, num_u: int, num_v: int, device: torch.device):
    u = torch.from_numpy(edge_index[0]).long()
    v = torch.from_numpy(edge_index[1]).long()
    m = len(u)
    ones = torch.ones(m, dtype=torch.float32)
    a_bin = torch.sparse_coo_tensor(torch.stack([u, v]), ones, size=(num_u, num_v)).coalesce()

    d_u = torch.bincount(u, minlength=num_u).float()
    d_v = torch.bincount(v, minlength=num_v).float()
    inv_sqrt_u = torch.where(d_u > 0, d_u.pow(-0.5), torch.zeros_like(d_u))
    inv_sqrt_v = torch.where(d_v > 0, d_v.pow(-0.5), torch.zeros_like(d_v))
    sym_vals = inv_sqrt_u[u] * inv_sqrt_v[v]

    a_sym = torch.sparse_coo_tensor(torch.stack([u, v]), sym_vals, size=(num_u, num_v)).coalesce()
    a_sym_t = torch.sparse_coo_tensor(torch.stack([v, u]), sym_vals, size=(num_v, num_u)).coalesce()
    return a_bin.to(device), a_sym.to(device), a_sym_t.to(device), d_u.to(device), d_v.to(device)

class GatedFusionInput(nn.Module):
    def __init__(self, svd_dim: int, attr_dim: int, hidden_dim: int, svd_drop_prob: float = 0.2):
        super().__init__()
        self.proj_svd = nn.Linear(svd_dim, hidden_dim)
        self.proj_attr = nn.Linear(attr_dim, hidden_dim)
        self.ln_svd = nn.LayerNorm(hidden_dim)
        self.ln_attr = nn.LayerNorm(hidden_dim)
        self.gate = nn.Linear(2 * hidden_dim, hidden_dim)
        self.out_ln = nn.LayerNorm(hidden_dim)
        self.svd_drop_prob = float(svd_drop_prob)

    def forward(self, x_svd, x_attr):
        h_attr = self.ln_attr(F.relu(self.proj_attr(x_attr)))
        if x_svd is None:
            return self.out_ln(h_attr), torch.zeros_like(h_attr)
        h_svd = self.ln_svd(F.relu(self.proj_svd(x_svd)))
        if self.training and self.svd_drop_prob > 0.0:
            keep = (torch.rand((h_svd.shape[0], 1), device=h_svd.device) >= self.svd_drop_prob).to(h_svd.dtype)
            h_svd_eff = h_svd * keep
        else:
            h_svd_eff = h_svd
        g = torch.sigmoid(self.gate(torch.cat([h_svd_eff, h_attr], dim=-1)))
        fused = g * h_svd_eff + (1.0 - g) * h_attr
        return self.out_ln(fused), g

class BipartiteResidualLayer(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float = 0.3):
        super().__init__()
        self.lin_u = nn.Linear(2 * hidden_dim, hidden_dim)
        self.lin_v = nn.Linear(2 * hidden_dim, hidden_dim)
        self.ln_u = nn.LayerNorm(hidden_dim)
        self.ln_v = nn.LayerNorm(hidden_dim)
        self.dropout = float(dropout)

    def forward(self, h_u, h_v, a_sym, a_sym_t):
        msg_u = torch.sparse.mm(a_sym, h_v)
        msg_v = torch.sparse.mm(a_sym_t, h_u)
        upd_u = F.dropout(F.relu(self.lin_u(torch.cat([h_u, msg_u], dim=-1))), p=self.dropout, training=self.training)
        upd_v = F.dropout(F.relu(self.lin_v(torch.cat([h_v, msg_v], dim=-1))), p=self.dropout, training=self.training)
        return self.ln_u(h_u + upd_u), self.ln_v(h_v + upd_v)

class AttrBiModGNNv2(nn.Module):
    def __init__(self, svd_dim, attr_u_dim, attr_v_dim, k, hidden_dim=128, num_layers=2, dropout=0.3, tau=1.0, svd_drop_prob=0.2):
        super().__init__()
        self.tau = float(tau)
        self.in_u = GatedFusionInput(svd_dim, attr_u_dim, hidden_dim, svd_drop_prob=svd_drop_prob)
        self.in_v = GatedFusionInput(svd_dim, attr_v_dim, hidden_dim, svd_drop_prob=svd_drop_prob)
        self.layers = nn.ModuleList([BipartiteResidualLayer(hidden_dim, dropout=dropout) for _ in range(num_layers)])
        self.head_u = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, k))
        self.head_v = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, k))

    def forward(self, x_attr_u, x_attr_v, a_sym, a_sym_t, x_svd_u, x_svd_v):
        h_u, g_u = self.in_u(x_svd_u, x_attr_u)
        h_v, g_v = self.in_v(x_svd_v, x_attr_v)
        for layer in self.layers:
            h_u, h_v = layer(h_u, h_v, a_sym, a_sym_t)
        c_u = F.softmax(self.head_u(h_u) / self.tau, dim=-1)
        c_v = F.softmax(self.head_v(h_v) / self.tau, dim=-1)
        return c_u, c_v, {"gate_u": float(g_u.detach().mean()), "gate_v": float(g_v.detach().mean())}

    @torch.no_grad()
    def predict_cold_start_u(self, x_attr_u: torch.Tensor) -> torch.Tensor:
        self.eval()
        h_u, _ = self.in_u(None, x_attr_u)
        zeros_msg = torch.zeros_like(h_u)
        for layer in self.layers:
            upd_u = F.relu(layer.lin_u(torch.cat([h_u, zeros_msg], dim=-1)))
            h_u = layer.ln_u(h_u + upd_u)
        return F.softmax(self.head_u(h_u) / self.tau, dim=-1)

def compute_loss_v2(a_bin, d_u, d_v, c_u, c_v, num_edges, alpha=1.0, beta=0.1, eps=1e-12):
    m_f = max(float(num_edges), 1.0)
    n_u, k = c_u.shape
    n_v = c_v.shape[0]
    a_cv = torch.sparse.mm(a_bin, c_v)
    intra = torch.sum(c_u * a_cv) / m_f
    q_soft = intra - torch.dot((c_u.T @ d_u) / m_f, (c_v.T @ d_v) / m_f)
    loss_bmod = -q_soft

    sqrt_k = math.sqrt(float(k))
    denom = max(sqrt_k - 1.0, 1e-6)
    col_u = ((sqrt_k / float(n_u)) * torch.norm(c_u.sum(dim=0), p=2) - 1.0) / denom
    col_v = ((sqrt_k / float(n_v)) * torch.norm(c_v.sum(dim=0), p=2) - 1.0) / denom
    loss_col = 0.5 * (col_u + col_v)

    if beta > 0.0:
        p_kl = (c_u.T @ a_cv) / m_f
        p_safe = p_kl.clamp_min(0.0) + eps
        loss_mi = -torch.sum(p_safe * torch.log(p_safe / (p_safe.sum(1, keepdim=True) * p_safe.sum(0, keepdim=True)).clamp_min(eps)))
    else:
        loss_mi = torch.tensor(0.0, device=c_u.device)

    total = loss_bmod + alpha * loss_col + beta * loss_mi
    return total, {"loss": float(total.detach()), "q_soft": float(q_soft.detach()), "col": float(loss_col.detach()), "mi": float(loss_mi.detach())}

def compute_q_bip_hard(edge_index, pred_u, pred_v, num_u, num_v):
    u, v = edge_index[0], edge_index[1]
    k = int(max(pred_u.max(), pred_v.max())) + 1
    m_f = float(len(u))
    intra = float(np.count_nonzero(pred_u[u] == pred_v[v]))
    d_u = np.bincount(u, minlength=num_u).astype(np.float64)
    d_v = np.bincount(v, minlength=num_v).astype(np.float64)
    s_u = np.bincount(pred_u, weights=d_u, minlength=k)
    s_v = np.bincount(pred_v, weights=d_v, minlength=k)
    return float((intra / m_f) - np.dot(s_u / m_f, s_v / m_f))

print("Đã khởi tạo kiến trúc AttrBiModGNNv2 & hàm loss O(|E|*K).")
"""),

    md_cell("## 5. Huấn luyện Attr-BiModGNN v2 (Tự động Resume, Checkpoint & Backup trước 12 giờ)"),

    code_cell("""
a_bin, a_sym, a_sym_t, d_u, d_v = build_sparse_tensors(edge_index_uv, NUM_U, NUM_V, DEVICE)
x_attr_u, mu_u = center_and_normalize_text_block(raw_x_u.to(DEVICE), text_dim=384)
x_attr_v, mu_v = center_and_normalize_text_block(raw_x_v.to(DEVICE), text_dim=384)

set_seed(CONFIG["seed"])
model = AttrBiModGNNv2(
    svd_dim=svd_dim,
    attr_u_dim=x_attr_u.shape[1],
    attr_v_dim=x_attr_v.shape[1],
    k=CONFIG["k"],
    hidden_dim=CONFIG["hidden_dim"],
    num_layers=CONFIG["num_layers"],
    dropout=CONFIG["dropout"],
    tau=CONFIG["tau"],
    svd_drop_prob=CONFIG["svd_drop_prob"],
).to(DEVICE)

optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"])

latest_ckpt_path = CKPT_DIR / "hf_checkpoint_latest.pt"
best_ckpt_path = CKPT_DIR / "hf_checkpoint_best.pt"

start_epoch = 1
best_q_soft = -float("inf")
history = []

def save_checkpoint(epoch: int, tag: str = "latest"):
    payload = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "best_q_soft": best_q_soft,
        "history": history,
        "config": CONFIG,
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    atomic_torch_save(payload, latest_ckpt_path)
    if tag == "best":
        atomic_torch_save(payload, best_ckpt_path)
    elif tag.startswith("backup"):
        bpath = BACKUP_DIR / f"hf_checkpoint_{tag}_ep{epoch:04d}.pt"
        atomic_torch_save(payload, bpath)
        print(f"  [BACKUP] Đã sao lưu checkpoint an toàn tại: {bpath.name}")

if CONFIG["resume_from_checkpoint"] and latest_ckpt_path.exists():
    ckpt = torch.load(latest_ckpt_path, map_location=DEVICE, weights_only=False)
    if ckpt.get("config", {}).get("k") == CONFIG["k"] and ckpt.get("config", {}).get("hidden_dim") == CONFIG["hidden_dim"]:
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_q_soft = float(ckpt.get("best_q_soft", -float("inf")))
        history = list(ckpt.get("history", []))
        print(f"[RESUME] Khôi phục từ epoch {start_epoch - 1} (best Q_soft={best_q_soft:.4f}, lưu lúc {ckpt.get('saved_at_utc')})")
    else:
        print("[INFO] Checkpoint cũ khác cấu hình K/hidden_dim -> huấn luyện mới từ epoch 1.")

t_start = time.perf_counter()
stopped_for_12h_guard = False

model.train()
for epoch in range(start_epoch, CONFIG["epochs"] + 1):
    if elapsed_hours() >= CONFIG["max_runtime_hours"]:
        save_checkpoint(epoch - 1, tag="backup_12h_guard")
        stopped_for_12h_guard = True
        print(
            f"\\n[12H GUARD] Đã chạy {elapsed_hours():.2f}h (>= {CONFIG['max_runtime_hours']}h). "
            "Đã lưu checkpoint & backup lên Google Drive. Hãy kết nối lại runtime và chạy lại cell này để tiếp tục!"
        )
        break

    optimizer.zero_grad(set_to_none=True)
    c_u, c_v, gstats = model(x_attr_u, x_attr_v, a_sym, a_sym_t, x_svd_u, x_svd_v)
    beta_eff = CONFIG["beta"] if epoch > CONFIG["warmup_mi_epochs"] else 0.0
    loss, parts = compute_loss_v2(
        a_bin, d_u, d_v, c_u, c_v, NUM_E, alpha=CONFIG["alpha"], beta=beta_eff
    )
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()

    parts["epoch"] = epoch
    parts.update(gstats)
    history.append(parts)

    if parts["q_soft"] > best_q_soft:
        best_q_soft = parts["q_soft"]
        save_checkpoint(epoch, tag="best")
    elif epoch % CONFIG["checkpoint_every"] == 0 or epoch == CONFIG["epochs"]:
        save_checkpoint(epoch, tag="latest")

    if epoch % CONFIG["backup_every"] == 0:
        save_checkpoint(epoch, tag="backup")

    if epoch == 1 or epoch % 25 == 0 or epoch == CONFIG["epochs"]:
        print(
            f"Epoch {epoch:3d}/{CONFIG['epochs']} | loss={parts['loss']:+.4f} "
            f"| Q_soft={parts['q_soft']:.4f} | col={parts['col']:.4f} "
            f"| gate_u={parts['gate_u']:.3f}, gate_v={parts['gate_v']:.3f} "
            f"| runtime={elapsed_hours()*60:.1f}m"
        )

train_sec = time.perf_counter() - t_start

model.eval()
with torch.no_grad():
    c_u_eval, c_v_eval, eval_gates = model(x_attr_u, x_attr_v, a_sym, a_sym_t, x_svd_u, x_svd_v)
    c_u_np = c_u_eval.cpu().numpy()
    c_v_np = c_v_eval.cpu().numpy()

pred_u = np.argmax(c_u_np, axis=1)
pred_v = np.argmax(c_v_np, axis=1)
q_hard = compute_q_bip_hard(edge_index_uv, pred_u, pred_v, NUM_U, NUM_V)
active_u = len(np.unique(pred_u))
active_v = len(np.unique(pred_v))

print(f"\\n=== KẾT QUẢ HUẤN LUYỆN HUGGING FACE ({train_sec:.2f}s trên {DEVICE}) ===")
print(f"  Barber's Bipartite Modularity (Q_bip) : {q_hard:.4f}")
print(f"  Số cụm hoạt động (Model / Tag)        : {active_u}/{CONFIG['k']} | {active_v}/{CONFIG['k']}")
print(f"  Trọng số cổng cấu trúc (gate_u/v)     : {eval_gates['gate_u']:.3f} / {eval_gates['gate_v']:.3f}")

hist_df = pd.DataFrame(history)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(hist_df["epoch"], hist_df["loss"], label="Total Loss", color="#2563eb", lw=2)
axes[0].axvline(CONFIG["warmup_mi_epochs"], color="#dc2626", ls="--", alpha=0.7, label="MI Warmup")
axes[0].set_title("Hội tụ hàm mất mát Attr-BiModGNN v2 (Hugging Face)")
axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss"); axes[0].legend(); axes[0].grid(alpha=0.3)

axes[1].plot(hist_df["epoch"], hist_df["q_soft"], label="Soft Q_bip (train)", color="#059669", lw=2)
axes[1].axhline(q_hard, color="#d97706", ls=":", lw=2, label=f"Hard Q_bip = {q_hard:.4f}")
axes[1].set_title("Bipartite Modularity Q_bip theo Epoch")
axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Q_bip"); axes[1].legend(); axes[1].grid(alpha=0.3)
plt.tight_layout(); plt.show()
"""),

    md_cell("## 6. So sánh với các phương pháp cơ sở (Baselines: Spectral Co-Clustering, BiMod-BRIM, GNN chỉ cấu trúc)"),

    code_cell("""
from sklearn.cluster import SpectralCoclustering

adj_cmp = sparse.csr_matrix((np.ones(NUM_E, dtype=np.float32), (u_idx, v_idx)), shape=(NUM_U, NUM_V))
adj_cmp_t = adj_cmp.T.tocsr()
k_cmp = CONFIG["k"]

# 1) Baseline 1: Spectral Co-Clustering (Dhillon 2001)
t_sp = time.perf_counter()
sc_model = SpectralCoclustering(n_clusters=k_cmp, random_state=CONFIG["seed"])
sc_model.fit(adj_cmp)
sp_u = sc_model.row_labels_.astype(np.int64)
sp_v = sc_model.column_labels_.astype(np.int64)
sp_sec = time.perf_counter() - t_sp
sp_q = compute_q_bip_hard(edge_index_uv, sp_u, sp_v, NUM_U, NUM_V)

# 2) Baseline 2: BiMod-BRIM (Barber 2007, tối ưu Q_bip thuần cấu trúc, cố định K)
def run_bimod_brim_sparse(adj, adj_t, d_u_arr, d_v_arr, k, max_iter=30, seed=42):
    rng = np.random.default_rng(seed)
    n_u, n_v = adj.shape
    m_f = float(adj.nnz)
    # Khởi tạo từ phân hoạch Spectral để tránh cực tiểu cục bộ xấu
    cur_v = sp_v.copy()
    cur_u = sp_u.copy()
    best_q = compute_q_bip_hard(edge_index_uv, cur_u, cur_v, n_u, n_v)
    best_u, best_v = cur_u.copy(), cur_v.copy()
    for _ in range(max_iter):
        T = sparse.csr_matrix((np.ones(n_v, dtype=np.float64), (np.arange(n_v), cur_v)), shape=(n_v, k))
        dv_sum = np.bincount(cur_v, weights=d_v_arr, minlength=k)
        scores_u = adj.dot(T).toarray() - np.outer(d_u_arr, dv_sum) / m_f
        new_u = np.argmax(scores_u, axis=1).astype(np.int64)

        R = sparse.csr_matrix((np.ones(n_u, dtype=np.float64), (np.arange(n_u), new_u)), shape=(n_u, k))
        du_sum = np.bincount(new_u, weights=d_u_arr, minlength=k)
        scores_v = adj_t.dot(R).toarray() - np.outer(d_v_arr, du_sum) / m_f
        new_v = np.argmax(scores_v, axis=1).astype(np.int64)

        q_now = compute_q_bip_hard(edge_index_uv, new_u, new_v, n_u, n_v)
        if q_now > best_q + 1e-6:
            best_q, best_u, best_v = q_now, new_u.copy(), new_v.copy()
        if np.array_equal(new_u, cur_u) and np.array_equal(new_v, cur_v):
            break
        cur_u, cur_v = new_u, new_v
    return best_u, best_v, best_q

t_brim = time.perf_counter()
brim_u, brim_v, brim_q = run_bimod_brim_sparse(adj_cmp, adj_cmp_t, deg_u_np, deg_v_np, k_cmp, max_iter=30, seed=CONFIG["seed"])
brim_sec = time.perf_counter() - t_brim

# 3) Baseline 3 (Ablation): Attr-BiModGNN v2 chỉ dùng cấu trúc SVD (bỏ nhánh thuộc tính MiniLM)
class StructOnlyBiModGNN(nn.Module):
    def __init__(self, svd_d, k, hidden_dim=128, num_layers=2, dropout=0.3, tau=1.0):
        super().__init__()
        self.tau = float(tau)
        self.in_u = nn.Sequential(nn.Linear(svd_d, hidden_dim), nn.ReLU(), nn.LayerNorm(hidden_dim))
        self.in_v = nn.Sequential(nn.Linear(svd_d, hidden_dim), nn.ReLU(), nn.LayerNorm(hidden_dim))
        self.layers = nn.ModuleList([BipartiteResidualLayer(hidden_dim, dropout=dropout) for _ in range(num_layers)])
        self.head_u = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, k))
        self.head_v = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, k))

    def forward(self, xu, xv, a_s, a_st):
        hu, hv = self.in_u(xu), self.in_v(xv)
        for layer in self.layers:
            hu, hv = layer(hu, hv, a_s, a_st)
        return F.softmax(self.head_u(hu) / self.tau, dim=-1), F.softmax(self.head_v(hv) / self.tau, dim=-1)

set_seed(CONFIG["seed"])
ab_model = StructOnlyBiModGNN(svd_dim, k_cmp, CONFIG["hidden_dim"], CONFIG["num_layers"], CONFIG["dropout"], CONFIG["tau"]).to(DEVICE)
ab_opt = torch.optim.Adam(ab_model.parameters(), lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"])
t_ab = time.perf_counter()
ab_model.train()
for ep in range(1, CONFIG["epochs"] + 1):
    ab_opt.zero_grad(set_to_none=True)
    cu_a, cv_a = ab_model(x_svd_u, x_svd_v, a_sym, a_sym_t)
    beta_a = CONFIG["beta"] if ep > CONFIG["warmup_mi_epochs"] else 0.0
    loss_a, _ = compute_loss_v2(a_bin, d_u, d_v, cu_a, cv_a, NUM_E, alpha=CONFIG["alpha"], beta=beta_a)
    loss_a.backward()
    torch.nn.utils.clip_grad_norm_(ab_model.parameters(), max_norm=1.0)
    ab_opt.step()
ab_sec = time.perf_counter() - t_ab
ab_model.eval()
with torch.no_grad():
    cu_ae, cv_ae = ab_model(x_svd_u, x_svd_v, a_sym, a_sym_t)
    ab_u = cu_ae.argmax(dim=1).cpu().numpy()
    ab_v = cv_ae.argmax(dim=1).cpu().numpy()
ab_q = compute_q_bip_hard(edge_index_uv, ab_u, ab_v, NUM_U, NUM_V)

# Bảng tổng hợp so sánh
comparison_df = pd.DataFrame([
    {
        "Phương pháp": "Spectral Co-Clustering (Dhillon 2001)",
        "Q_bip (Barber)": round(sp_q, 5),
        "Cụm hoạt động (U/V)": f"{len(np.unique(sp_u))}/{len(np.unique(sp_v))}",
        "Thời gian (s)": round(sp_sec, 2),
        "Dùng ngữ nghĩa": "Không",
        "Hỗ trợ Cold-Start": "Không",
    },
    {
        "Phương pháp": "BiMod-BRIM (Barber 2007, K=16)",
        "Q_bip (Barber)": round(brim_q, 5),
        "Cụm hoạt động (U/V)": f"{len(np.unique(brim_u))}/{len(np.unique(brim_v))}",
        "Thời gian (s)": round(brim_sec, 2),
        "Dùng ngữ nghĩa": "Không",
        "Hỗ trợ Cold-Start": "Không",
    },
    {
        "Phương pháp": "Attr-BiModGNN v2 (w/o MiniLM — chỉ SVD)",
        "Q_bip (Barber)": round(ab_q, 5),
        "Cụm hoạt động (U/V)": f"{len(np.unique(ab_u))}/{len(np.unique(ab_v))}",
        "Thời gian (s)": round(ab_sec, 2),
        "Dùng ngữ nghĩa": "Không",
        "Hỗ trợ Cold-Start": "Không",
    },
    {
        "Phương pháp": "Attr-BiModGNN v2 (Full — Đề xuất)",
        "Q_bip (Barber)": round(q_hard, 5),
        "Cụm hoạt động (U/V)": f"{active_u}/{active_v}",
        "Thời gian (s)": round(train_sec, 2),
        "Dùng ngữ nghĩa": "Có (MiniLM 384-d)",
        "Hỗ trợ Cold-Start": "Có (0 cạnh)",
    },
])
display(comparison_df)

comparison_csv_path = WORK_DIR / "hf_baseline_comparison.csv"
comparison_df.to_csv(comparison_csv_path, index=False, encoding="utf-8-sig")
print(f"Đã lưu bảng so sánh baseline lên Google Drive: {comparison_csv_path}")

# Biểu đồ cột so sánh Q_bip và Thời gian chạy
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
short_names = ["Spectral\\nCo-Clus", "BiMod-BRIM\\n(K=16)", "BiModGNN\\n(chỉ SVD)", "Attr-BiModGNN v2\\n(Đề xuất)"]
colors = ["#94a3b8", "#64748b", "#38bdf8", "#059669"]

bars1 = axes[0].bar(short_names, comparison_df["Q_bip (Barber)"], color=colors, width=0.58)
axes[0].set_title("So sánh Bipartite Modularity Q_bip (cao hơn là tốt hơn)")
axes[0].set_ylabel("Q_bip"); axes[0].set_ylim(0, max(comparison_df["Q_bip (Barber)"]) * 1.18); axes[0].grid(axis="y", alpha=0.3)
for b in bars1:
    axes[0].text(b.get_x() + b.get_width()/2, b.get_height() + 0.01, f"{b.get_height():.4f}", ha="center", va="bottom", fontweight="bold")

bars2 = axes[1].bar(short_names, comparison_df["Thời gian (s)"], color=colors, width=0.58)
axes[1].set_title("So sánh thời gian chạy (giây)")
axes[1].set_ylabel("Giây (s)"); axes[1].grid(axis="y", alpha=0.3)
for b in bars2:
    axes[1].text(b.get_x() + b.get_width()/2, b.get_height() + 0.2, f"{b.get_height():.2f}s", ha="center", va="bottom", fontweight="bold")

plt.tight_layout(); plt.show()
"""),

    md_cell("## 7. Khám phá các Đồng cụm (Co-Clusters: AI Models & Tags)"),

    code_cell("""
models_df["cluster"] = pred_u
tags_df = pd.DataFrame({"tag": tags_list, "deg": deg_v_np.astype(int), "cluster": pred_v})

summary_rows = []
for cid in range(CONFIG["k"]):
    m_sub = models_df[models_df["cluster"] == cid].sort_values("downloads", ascending=False)
    t_sub = tags_df[tags_df["cluster"] == cid].sort_values("deg", ascending=False)
    if len(m_sub) == 0 and len(t_sub) == 0:
        continue
    summary_rows.append({
        "Cluster": cid,
        "Models": len(m_sub),
        "Tags": len(t_sub),
        "Top Tags": ", ".join(t_sub["tag"].head(7).tolist()),
        "Top Models (by downloads)": ", ".join(m_sub["full_name"].head(3).tolist()),
    })

cluster_summary_df = pd.DataFrame(summary_rows).sort_values("Models", ascending=False).reset_index(drop=True)
display(cluster_summary_df)

co_edge_mat = np.zeros((CONFIG["k"], CONFIG["k"]), dtype=np.float64)
np.add.at(co_edge_mat, (pred_u[u_idx], pred_v[v_idx]), 1.0)
row_sums = co_edge_mat.sum(axis=1, keepdims=True)
co_edge_norm = np.divide(co_edge_mat, row_sums, out=np.zeros_like(co_edge_mat), where=row_sums > 0)

plt.figure(figsize=(7, 6))
plt.imshow(co_edge_norm, cmap="YlGnBu", aspect="auto")
plt.colorbar(label="Tỷ lệ cạnh từ cụm Model sang cụm Tag")
plt.title(f"Ma trận khối đồng cụm Hugging Face (Q_bip = {q_hard:.4f})")
plt.xlabel("Tag Cluster"); plt.ylabel("Model Cluster")
plt.tight_layout(); plt.show()
"""),

    md_cell("""
## 8. Demo 1 — Suy luận Cold-Start (Inductive) cho Model AI hoàn toàn mới

Dự đoán cộng đồng cho 5 model Hugging Face hoàn toàn mới chưa gắn tag nào (**0 cạnh**, `log1p(degree_u) = 0.0` không rò rỉ dữ liệu).
"""),

    code_cell("""
new_models = [
    {"full_name": "demo/Qwen3-32B-Reasoning-Q4_K_M-GGUF", "description": "Pipeline: text-generation | Library: gguf", "language": "text-generation", "likes": 450, "downloads": 85000},
    {"full_name": "demo/Flux-Anime-Portrait-LoRA-ComfyUI", "description": "Pipeline: text-to-image | Library: diffusers", "language": "text-to-image", "likes": 320, "downloads": 42000},
    {"full_name": "demo/Whisper-Large-V3-Vietnamese-ASR", "description": "Pipeline: automatic-speech-recognition | Library: transformers", "language": "automatic-speech-recognition", "likes": 210, "downloads": 61000},
    {"full_name": "demo/BGE-Multilingual-Retrieval-Embedding", "description": "Pipeline: sentence-similarity | Library: sentence-transformers", "language": "sentence-similarity", "likes": 540, "downloads": 190000},
    {"full_name": "demo/MedCLIP-ChestXray-Classifier-ViT", "description": "Pipeline: image-classification | Library: timm", "language": "image-classification", "likes": 130, "downloads": 18000},
]

new_df = pd.DataFrame(new_models)
new_texts = [
    f"{r['full_name'].replace('/', ' ').replace('-', ' ')}: {r['description']}"
    for r in new_models
]
new_emb = encode_texts(new_texts, CONFIG["text_model"], batch_size=16)
new_pipe = build_pipeline_onehot(new_df["language"].tolist())
new_num_raw = np.column_stack([
    np.log1p(new_df["likes"].to_numpy(dtype=np.float64)),
    np.log1p(new_df["downloads"].to_numpy(dtype=np.float64)),
    np.zeros(len(new_df), dtype=np.float64),
])
new_num_scaled = u_num_scaler.transform(new_num_raw).astype(np.float32)
new_x_u = torch.from_numpy(np.hstack([new_emb, new_pipe, new_num_scaled]).astype(np.float32)).to(DEVICE)
new_x_u_centered, _ = center_and_normalize_text_block(new_x_u, text_dim=384, mean_vec=mu_u)

probs = model.predict_cold_start_u(new_x_u_centered).cpu().numpy()
top_tags_map = {
    cid: ", ".join(tags_df[tags_df["cluster"] == cid].sort_values("deg", ascending=False)["tag"].head(5).tolist())
    for cid in range(CONFIG["k"])
}

for i, row in enumerate(new_models):
    top2 = np.argsort(-probs[i])[:2]
    c1, c2 = int(top2[0]), int(top2[1])
    print(f"[{row['full_name']}] ({row['language']})")
    print(f"  -> Dự đoán #1: Cluster {c1:2d} (p={probs[i, c1]:.3f}) | Tags: {top_tags_map[c1]}")
    print(f"  -> Dự đoán #2: Cluster {c2:2d} (p={probs[i, c2]:.3f}) | Tags: {top_tags_map[c2]}\\n")
"""),

    md_cell("## 9. Demo 2 — Gợi ý Tag (Link Prediction) & Lưu kết quả cuối lên Google Drive"),

    code_cell("""
sample_idx = int(models_df["downloads"].idxmax())
sample_model = models_df.iloc[sample_idx]
existing_tags = set(edges_df[edges_df["repo_id"] == sample_model["repo_id"]]["tag"])

# Trích xuất biểu diễn ẩn 128 chiều (trước lớp Softmax) để tránh đồng hạng 1.0000 do bão hòa cụm
model.eval()
with torch.no_grad():
    h_u_emb, _ = model.in_u(x_svd_u, x_attr_u)
    h_v_emb, _ = model.in_v(x_svd_v, x_attr_v)
    for layer in model.layers:
        h_u_emb, h_v_emb = layer(h_u_emb, h_v_emb, a_sym, a_sym_t)
    h_u_norm = F.normalize(h_u_emb[sample_idx : sample_idx + 1], p=2, dim=-1)
    h_v_norm = F.normalize(h_v_emb, p=2, dim=-1)
    gnn_cos = (h_u_norm @ h_v_norm.T).squeeze(0).cpu().numpy()

sem_cos = emb_u[sample_idx] @ emb_v.T
cluster_aff = c_u_np[sample_idx] @ c_v_np.T
# Điểm tổng hợp kết hợp không gian ẩn GNN 128-d + ngữ nghĩa MiniLM + xác suất đồng cụm
scores = (0.55 * gnn_cos + 0.45 * sem_cos) * (0.5 + 0.5 * cluster_aff)

# Ưu tiên các tag xuất hiện tối thiểu 10 model để tránh tag quá hiếm/nhiễu
valid_mask = deg_v_np >= 10
ranked_idx = np.argsort(-np.where(valid_mask, scores, -1.0))
recs = [
    (tags_list[j], float(scores[j]), float(gnn_cos[j]), float(sem_cos[j]), int(pred_v[j]))
    for j in ranked_idx
    if tags_list[j] not in existing_tags
][:8]

print(f"Model mẫu: {sample_model['full_name']} (Downloads={sample_model['downloads']:,}, Likes={sample_model['likes']:,}, Cluster={pred_u[sample_idx]})")
print(f"Tags hiện có: {sorted(existing_tags)[:10]}")
print("Top-8 Tag gợi ý (Attr-BiModGNN v2 — 128-d Hidden Cosine + Semantic + Co-Cluster):")
for rank, (t, sc, gc, sm, tc) in enumerate(recs, 1):
    print(f"  {rank}. {t:<28s} | score={sc:.4f} (gnn={gc:.3f}, sem={sm:.3f}) | cluster={tc}")

# Lưu toàn bộ sản phẩm đầu ra trực tiếp vào Google Drive
summary_csv_path = WORK_DIR / "hf_co_clusters_summary.csv"
report_json_path = WORK_DIR / "hf_attr_bimodgnn_demo_results.json"
final_model_path = WORK_DIR / "hf_attr_bimodgnn_final.pt"

cluster_summary_df.to_csv(summary_csv_path, index=False, encoding="utf-8-sig")
atomic_torch_save({"model_state": model.state_dict(), "config": CONFIG, "q_bip": q_hard}, final_model_path)

demo_report = {
    "dataset_csv": str(DRIVE_CSV_PATH),
    "cleaning": {"min_likes": CONFIG["min_likes"], "min_downloads": CONFIG["min_downloads"]},
    "num_u": NUM_U, "num_v": NUM_V, "num_edges": NUM_E,
    "k": CONFIG["k"], "q_bip": round(q_hard, 5),
    "active_clusters_u": active_u, "active_clusters_v": active_v,
    "train_seconds": round(train_sec, 2), "device": str(DEVICE),
    "stopped_for_12h_guard": stopped_for_12h_guard,
    "saved_at_utc": datetime.now(timezone.utc).isoformat(),
}
report_json_path.write_text(json.dumps(demo_report, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"\\nĐã sao lưu toàn bộ kết quả vào Google Drive ({WORK_DIR}):")
print(f"  - {summary_csv_path.name}")
print(f"  - {report_json_path.name}")
print(f"  - {final_model_path.name}")
"""),
]

for i, cell in enumerate(CELLS):
    if cell["cell_type"] == "code":
        ast.parse("".join(cell["source"]))

notebook = {
    "cells": CELLS,
    "metadata": {
        "colab": {"provenance": [], "gpuType": "T4"},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.0"},
        "accelerator": "GPU",
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
OUT_PATH.write_text(json.dumps(notebook, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"Successfully generated {OUT_PATH} ({len(CELLS)} cells, all code cells ast.parse verified)")
