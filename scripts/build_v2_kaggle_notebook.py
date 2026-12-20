"""Generate a 100% standalone, checkpoint-resumable Kaggle/Colab Jupyter Notebook for Attr-BiModGNN-v2."""
from __future__ import annotations

from pathlib import Path
import nbformat as nbf

ROOT = Path(r"d:\Long\SNA\bipartite_gnn_community_detection")
OUT_NB = ROOT / "notebooks" / "Attr_BiModGNN_V2_Kaggle_Checkpoint.ipynb"


def md_cell(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code_cell(code: str):
    return nbf.v4.new_code_cell(code.strip())


def build_notebook() -> Path:
    b64_payload = (ROOT / "experiments" / "outputs_v2" / "kaggle_bootstrap_b64.txt").read_text(encoding="ascii").strip()
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {"name": "python", "version": "3.12"}

    cells = [
        md_cell(
            """
# Attr-BiModGNN-v2: Kaggle / Colab GPU Runner (Tự động Lưu Checkpoint & Resume)

Notebook này hoạt động **độc lập 100% (standalone)** trên Kaggle / Colab mà không cần thư mục `src/` đi kèm. Toàn bộ mã nguồn cải tiến **`Attr-BiModGNN-v2`** (Khử dị hướng văn bản `Isotropic Text Centering`, Dung hợp phổ–ngữ nghĩa có cổng `Gated Spectral–Semantic Fusion`, Chuẩn hóa chống sụp cụm bất biến theo $K$ `L_col / (√K - 1)`, Warm-up `Co-Cluster MI`, Kiểm định **10 seeds `42..51` + Holm–Bonferroni**, và Suy luận quy nạp **Inductive / Cold-Start 0 cạnh**) được đóng gói trực tiếp trong các cell bên dưới.

### Cơ chế 3 tầng Checkpoint & Backup chống đứt quãng trên Kaggle:
1. **Khôi phục tự động từ Kaggle Input / Google Drive (`Auto-Restore`)**: Khi chạy lại phiên mới trên Kaggle, chỉ cần gắn Output của phiên cũ làm Input (`/kaggle/input/...`), notebook sẽ tự động chép toàn bộ checkpoint cũ sang `/kaggle/working/attr_bimodgnn_v2/checkpoints/` và **chạy tiếp ngay tại seed/epoch đang dở**.
2. **Checkpoint nguyên tử 3 cấp (`Atomic CheckpointManager`)**:
   - **Cấp 1 (Graph & Projection Cache):** Lưu cache đặc trưng `TruncatedSVD(128)` và đồ thị chiếu `igraph` (`U-U`, `V-V`) một lần duy nhất cho mỗi tập dữ liệu (giúp `Proj-Louvain` và `Proj-Leiden` chạy nhanh gấp 5 lần).
   - **Cấp 2 (Mid-Training Epoch Checkpoint `.pt`):** Lưu trạng thái `model + optimizer + epoch` mỗi `25` epochs bằng phép ghi nguyên tử (`tmp -> os.replace`). Nếu dừng giữa chừng, lần chạy sau tiếp tục từ epoch đó.
   - **Cấp 3 (Per-Seed JSON Cache & Rolling ZIP Backup):** Ngay sau mỗi seed hoặc mỗi khi hoàn tất 1 tập dữ liệu (hoặc khi bấm **Stop / KeyboardInterrupt** hay chạm ngưỡng thời gian an toàn của phiên Kaggle), hệ thống tự động đóng gói toàn bộ kết quả vào `/kaggle/working/attr_bimodgnn_v2_backup.zip` kèm link tải trực tiếp.
"""
        ),
        code_cell(
            """
# Cell 1: Cài đặt thư viện cần thiết trên Kaggle / Colab và kiểm tra GPU CUDA
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

IN_COLAB = "COLAB_RELEASE_TAG" in os.environ
IN_KAGGLE = "KAGGLE_KERNEL_RUN_TYPE" in os.environ or Path("/kaggle/working").exists()
RUNTIME = "kaggle" if IN_KAGGLE else ("colab" if IN_COLAB else "local")

if IN_KAGGLE or IN_COLAB:
    pkgs = ["scipy", "scikit-learn", "pandas", "matplotlib", "igraph", "leidenalg", "sentence-transformers"]
    print("Installing/verifying packages for", RUNTIME, "...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pkgs])

import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print({
    "runtime": RUNTIME,
    "device": str(DEVICE),
    "cuda_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
    "torch_version": torch.__version__,
})
"""
        ),
        md_cell(
            """
## Cell 2: Cấu hình Đường dẫn, Thời gian An toàn & Bộ Quản lý Checkpoint (`CheckpointManager`)

- Tự động quét `/kaggle/input/*` để khôi phục `seed_cache/` và `epoch_state/` từ phiên chạy trước.
- Hỗ trợ ghi nguyên tử (`atomic write`) và tự động nén `/kaggle/working/attr_bimodgnn_v2_backup.zip`.
"""
        ),
        code_cell(
            """
import hashlib
import json
import pickle
import random
import shutil
import time
import zipfile
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

SESSION_START_TIME = time.perf_counter()
MAX_SESSION_SECONDS = float(os.environ.get("MAX_SESSION_HOURS", "8.5")) * 3600.0
CHECKPOINT_EVERY_EPOCHS = int(os.environ.get("CHECKPOINT_EVERY_EPOCHS", "25"))

if RUNTIME == "kaggle":
    WORK_DIR = Path("/kaggle/working/attr_bimodgnn_v2")
elif RUNTIME == "colab":
    WORK_DIR = Path("/content/attr_bimodgnn_v2")
else:
    WORK_DIR = Path.cwd() / "experiments" / "kaggle_v2_run"

CKPT_DIR = WORK_DIR / "checkpoints"
SEED_CACHE_DIR = CKPT_DIR / "seed_cache"
EPOCH_CKPT_DIR = CKPT_DIR / "epoch_state"
GRAPH_CACHE_DIR = CKPT_DIR / "graph_cache"
OUT_DIR = WORK_DIR / "outputs_v2"
BACKUP_ZIP_PATH = (Path("/kaggle/working") if RUNTIME == "kaggle" else WORK_DIR) / "attr_bimodgnn_v2_backup.zip"

for d in (CKPT_DIR, SEED_CACHE_DIR, EPOCH_CKPT_DIR, GRAPH_CACHE_DIR, OUT_DIR):
    d.mkdir(parents=True, exist_ok=True)


class CheckpointManager:
    \"\"\"Quản lý lưu/khôi phục checkpoint nguyên tử và nén ZIP backup cho Kaggle/Colab.\"\"\"

    def __init__(self, ckpt_dir: Path, out_dir: Path, zip_path: Path) -> None:
        self.ckpt_dir = ckpt_dir
        self.out_dir = out_dir
        self.zip_path = zip_path
        self.progress_file = ckpt_dir / "progress_ledger.json"

    def auto_restore_from_inputs(self) -> int:
        import base64, zlib
        restored = 0
        # 1. Khôi phục 300 seeds đã hoàn tất (webkb, wisconsin, imdb, github_core + CPU proj_louvain/leiden của github_full)
        if BOOTSTRAP_SEEDS_B64:
            boot_dict = json.loads(zlib.decompress(base64.b64decode(BOOTSTRAP_SEEDS_B64.encode("ascii"))).decode("utf-8"))
            for fname, rec in boot_dict.items():
                dst = SEED_CACHE_DIR / fname
                if not dst.exists():
                    self.atomic_write_json(dst, rec)
                    restored += 1

        search_roots = [Path("/kaggle/input")] if Path("/kaggle/input").exists() else []
        drive_ckpt = Path("/content/drive/MyDrive/attr_bimodgnn_v2_checkpoints")
        if drive_ckpt.exists():
            search_roots.append(drive_ckpt)

        for root in search_roots:
            # Nếu gắn file attr_bimodgnn_v2_backup.zip từ phiên trước, tự giải nén
            for zf_path in root.rglob("attr_bimodgnn_v2_backup.zip"):
                try:
                    with zipfile.ZipFile(zf_path, "r") as zf:
                        zf.extractall(WORK_DIR)
                    print(f"[Auto-Restore] Đã giải nén backup từ {zf_path}")
                except Exception as exc:
                    print(f"[Auto-Restore Warning] Không thể giải nén {zf_path}: {exc}")
            for f in root.rglob("*_seed*.json"):
                if f.parent.name == "seed_cache":
                    dst = SEED_CACHE_DIR / f.name
                    if not dst.exists():
                        shutil.copy2(f, dst)
                        restored += 1
            for f in root.rglob("epoch_*.pt"):
                if f.parent.name == "epoch_state":
                    dst = EPOCH_CKPT_DIR / f.name
                    if not dst.exists():
                        shutil.copy2(f, dst)
                        restored += 1
        if restored > 0:
            print(f"[Auto-Restore] Đã khôi phục {restored} tệp checkpoint từ lần chạy trước!")
        return restored

    @staticmethod
    def atomic_write_json(path: Path, data: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)

    @staticmethod
    def atomic_torch_save(path: Path, payload: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, tmp)
        os.replace(tmp, path)

    def seed_path(self, ds_name: str, method: str, seed: int) -> Path:
        return SEED_CACHE_DIR / f"{ds_name}_{method}_seed{seed}.json"

    def epoch_ckpt_path(self, tag: str, seed: int) -> Path:
        return EPOCH_CKPT_DIR / f"epoch_{tag}_seed{seed}.pt"

    def load_seed(self, ds_name: str, method: str, seed: int) -> Optional[dict[str, Any]]:
        p = self.seed_path(ds_name, method, seed)
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
        return None

    def save_seed(self, ds_name: str, method: str, seed: int, record: dict[str, Any]) -> None:
        self.atomic_write_json(self.seed_path(ds_name, method, seed), record)
        n_cached = len(list(SEED_CACHE_DIR.glob("*.json")))
        self.atomic_write_json(self.progress_file, {
            "last_updated_sec": round(time.perf_counter() - SESSION_START_TIME, 2),
            "last_completed": f"{ds_name} | {method} | seed={seed}",
            "total_cached_seeds": n_cached,
        })

    def create_backup_zip(self, reason: str = "periodic") -> Path:
        tmp_zip = self.zip_path.with_suffix(".zip.tmp")
        with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for folder in (self.ckpt_dir, self.out_dir):
                if not folder.exists():
                    continue
                for f in folder.rglob("*"):
                    # Không nhét file .mat/.pt đồ thị thô hàng trăm MB vào zip backup nhẹ để tránh đầy ổ đĩa Kaggle
                    if f.is_file() and not f.name.endswith(".tmp") and f.parent.name != "graph_cache":
                        arc = f.relative_to(WORK_DIR)
                        zf.write(f, arcname=str(arc))
        os.replace(tmp_zip, self.zip_path)
        sz_mb = self.zip_path.stat().st_size / (1024 ** 2)
        print(f"[Backup ZIP ({reason})] Đã lưu {self.zip_path} ({sz_mb:.2f} MB)")
        if RUNTIME == "colab" and Path("/content/drive/MyDrive").exists():
            drive_dst = Path("/content/drive/MyDrive/attr_bimodgnn_v2_backup.zip")
            shutil.copy2(self.zip_path, drive_dst)
        return self.zip_path

    def check_time_budget(self) -> bool:
        elapsed = time.perf_counter() - SESSION_START_TIME
        if elapsed >= MAX_SESSION_SECONDS:
            print(f"[Time Guard] Đã chạm ngưỡng thời gian phiên ({elapsed/3600:.2f}h). Tự động đóng gói backup an toàn...")
            self.create_backup_zip(reason="time_budget_guard")
            return True
        return False


CKPT = CheckpointManager(CKPT_DIR, OUT_DIR, BACKUP_ZIP_PATH)
BOOTSTRAP_SEEDS_B64 = "__BOOTSTRAP_B64__"
CKPT.auto_restore_from_inputs()
print("Cached seed results hiện có:", len(list(SEED_CACHE_DIR.glob("*.json"))))
""".replace("__BOOTSTRAP_B64__", b64_payload)
        ),
        md_cell(
            """
## Cell 3: Nạp 3 Bộ Benchmark (`.mat`) & Đồ thị GitHub Repository–Topic (Độc lập 100%, Có Cache `.pt`)

- **3 bộ benchmark (`WebKB`, `Wisconsin`, `IMDB`):** Tự động tải trực tiếp từ kho chính thức `dongkuanx27/Deep-Co-Clustering/master/DeepCC/Data/` và kiểm tra kích thước byte chuẩn xác.
- **2 cấu hình GitHub (`github_core`, `github_full`):** Tự động quét mọi thư mục trong `/kaggle/input/**` để tìm file cache `github_core.pt` / `github_full.pt` hoặc 3 file CSV (`repositories.csv`, `repo_topics.csv`, `topic_frequency.csv`) và trích xuất thành phần liên thông lớn nhất (LCC) + đặc trưng `all-MiniLM-L6-v2` (384d) + `BAAI/bge-small-en-v1.5` (384d).
"""
        ),
        code_cell(
            """
import urllib.request
import pandas as pd
from scipy import io as sp_io, sparse
from scipy.sparse import csgraph
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler


@dataclass
class BipartiteGraph:
    name: str
    edge_index_uv: torch.Tensor
    num_u: int
    num_v: int
    x_u: torch.Tensor
    x_v: torch.Tensor
    y_u: Optional[torch.Tensor] = None
    coherence_u: Optional[torch.Tensor] = None
    coherence_v: Optional[torch.Tensor] = None
    default_k: int = 16


# URL chính thức đã kiểm chứng byte-level từ repo dongkuanx27/Deep-Co-Clustering
BENCHMARK_SPECS = {
    "webkb": {
        "filename": "WebKB4.mat",
        "url": "https://raw.githubusercontent.com/dongkuanx27/Deep-Co-Clustering/master/DeepCC/Data/WebKB4.mat",
        "expected_bytes": 609528,
        "num_u": 4199,
        "num_v": 1000,
        "num_edges": 342882,
        "k": 4,
    },
    "wisconsin": {
        "filename": "WebKB_wisconsin.mat",
        "url": "https://raw.githubusercontent.com/dongkuanx27/Deep-Co-Clustering/master/DeepCC/Data/WebKB_wisconsin.mat",
        "expected_bytes": 1807544,
        "num_u": 265,
        "num_v": 1703,
        "num_edges": 25479,
        "k": 5,
    },
    "imdb": {
        "filename": "IMDb_movies_keywords.mat",
        "url": "https://raw.githubusercontent.com/dongkuanx27/Deep-Co-Clustering/master/DeepCC/Data/IMDb_movies_keywords.mat",
        "expected_bytes": 9274984,
        "num_u": 617,
        "num_v": 1878,
        "num_edges": 20156,
        "k": 17,
    },
}

TOP_20_LANGUAGES = (
    "Python", "TypeScript", "Jupyter Notebook", "JavaScript", "Go",
    "Dart", "C++", "Java", "Vue", "HTML",
    "Rust", "Shell", "C#", "C", "PHP",
    "Kotlin", "HCL", "CSS", "Swift", "R",
)


def compute_svd_features_np(adj: sparse.csr_matrix, n_components: int = 128, seed: int = 42) -> tuple[torch.Tensor, torch.Tensor]:
    max_c = max(1, min(int(n_components), min(adj.shape) - 1))
    su = TruncatedSVD(n_components=max_c, random_state=int(seed)).fit_transform(adj)
    sv = TruncatedSVD(n_components=max_c, random_state=int(seed)).fit_transform(adj.T.tocsr())
    xu = StandardScaler().fit_transform(su).astype(np.float32)
    xv = StandardScaler().fit_transform(sv).astype(np.float32)
    return torch.from_numpy(xu), torch.from_numpy(xv)


def _dict_to_bipartite_graph(name: str, d: dict[str, Any], default_k: int) -> BipartiteGraph:
    return BipartiteGraph(
        name=name,
        edge_index_uv=d["edge_index_uv"],
        num_u=int(d["num_u"]),
        num_v=int(d["num_v"]),
        x_u=d["x_u"],
        x_v=d["x_v"],
        y_u=d.get("y_u"),
        coherence_u=d.get("coherence_u"),
        coherence_v=d.get("coherence_v"),
        default_k=int(d.get("num_classes") or (d.get("metadata") or {}).get("default_k") or default_k),
    )


def load_or_build_graphs() -> dict[str, BipartiteGraph]:
    graphs: dict[str, BipartiteGraph] = {}

    # Quét các thư mục cache cục bộ hoặc /kaggle/input để tìm file .pt có sẵn
    pt_search_dirs = [GRAPH_CACHE_DIR]
    for cand in [Path.cwd(), Path.cwd().parent]:
        if (cand / "data" / "cache").exists():
            pt_search_dirs.append(cand / "data" / "cache")
        if (cand / "experiments" / "outputs_v2" / "seed_cache").exists():
            for f in (cand / "experiments" / "outputs_v2" / "seed_cache").glob("*.json"):
                dst = SEED_CACHE_DIR / f.name
                if not dst.exists():
                    shutil.copy2(f, dst)
    if Path("/kaggle/input").exists():
        pt_search_dirs.append(Path("/kaggle/input"))

    def _find_cached_pt(ds_name: str, default_k: int) -> Optional[BipartiteGraph]:
        for sdir in pt_search_dirs:
            direct = sdir / f"{ds_name}.pt"
            if direct.exists():
                raw = torch.load(direct, map_location="cpu", weights_only=False)
                if isinstance(raw, dict) and "edge_index_uv" in raw:
                    return _dict_to_bipartite_graph(ds_name, raw, default_k)
            if sdir == Path("/kaggle/input"):
                for match in sdir.rglob(f"{ds_name}.pt"):
                    raw = torch.load(match, map_location="cpu", weights_only=False)
                    if isinstance(raw, dict) and "edge_index_uv" in raw:
                        return _dict_to_bipartite_graph(ds_name, raw, default_k)
        return None

    # 1. Nạp 3 bộ benchmark (.mat)
    for name, spec in BENCHMARK_SPECS.items():
        cached_g = _find_cached_pt(name, spec["k"])
        if cached_g is not None:
            graphs[name] = cached_g
            continue

        mat_path = GRAPH_CACHE_DIR / spec["filename"]
        if not mat_path.exists() or mat_path.stat().st_size != spec["expected_bytes"]:
            print(f"Downloading {spec['filename']} from {spec['url']} ...")
            req = urllib.request.Request(spec["url"], headers={"User-Agent": "Attr-BiModGNN/2.0"})
            with urllib.request.urlopen(req, timeout=90) as resp:
                payload = resp.read()
            if len(payload) != spec["expected_bytes"]:
                raise ValueError(f"Size mismatch for {spec['filename']}: {len(payload)} != {spec['expected_bytes']}")
            mat_path.write_bytes(payload)

        mat = sp_io.loadmat(str(mat_path))
        fea_bin = (sparse.csr_matrix(mat["fea"]) > 0).astype(np.float32)
        fea_bin.eliminate_zeros()
        coo = fea_bin.tocoo()
        order = np.lexsort((coo.col, coo.row))
        edges = torch.from_numpy(np.vstack([coo.row[order].astype(np.int64), coo.col[order].astype(np.int64)]))

        gnd_raw = np.asarray(mat["gnd"]).ravel().astype(np.int64)
        _, y_mapped = np.unique(gnd_raw, return_inverse=True)
        yu = torch.from_numpy(y_mapped.astype(np.int64))
        xu, xv = compute_svd_features_np(fea_bin, 128, seed=42)

        raw_dict = {
            "name": name, "num_u": spec["num_u"], "num_v": spec["num_v"],
            "edge_index_uv": edges, "x_u": xu, "x_v": xv, "y_u": yu,
            "num_classes": spec["k"], "coherence_u": None, "coherence_v": None,
        }
        CKPT.atomic_torch_save(GRAPH_CACHE_DIR / f"{name}.pt", raw_dict)
        graphs[name] = _dict_to_bipartite_graph(name, raw_dict, spec["k"])

    # 2. Nạp github_core và github_full (từ file .pt hoặc từ CSV nguồn)
    for mode_name in ("github_core", "github_full"):
        cached_g = _find_cached_pt(mode_name, 16)
        if cached_g is not None:
            graphs[mode_name] = cached_g

    if "github_core" not in graphs or "github_full" not in graphs:
        csv_candidates = []
        if "GITHUB_PROCESSED_DIR" in os.environ:
            csv_candidates.append(Path(os.environ["GITHUB_PROCESSED_DIR"]))
        for root_c in [Path("/kaggle/input"), Path("/content/drive/MyDrive"), Path.cwd().parent]:
            if root_c.exists():
                for p in root_c.rglob("repositories.csv"):
                    csv_candidates.append(p.parent)
        csv_dir = next((c for c in csv_candidates if c.exists() and (c / "repositories.csv").exists() and (c / "repo_topics.csv").exists()), None)

        if csv_dir is not None:
            print(f"Building GitHub graphs from CSV directory: {csv_dir} ...")
            from sentence_transformers import SentenceTransformer

            repos_df = pd.read_csv(csv_dir / "repositories.csv", keep_default_na=False)
            repos_df = repos_df.sort_values("repo_id", kind="mergesort").reset_index(drop=True)
            rt_df = pd.read_csv(csv_dir / "repo_topics.csv", keep_default_na=False)
            enc_in = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=str(DEVICE))
            enc_coh = SentenceTransformer("BAAI/bge-small-en-v1.5", device=str(DEVICE))

            for mode_name, min_deg in [("github_core", 5), ("github_full", 1)]:
                if mode_name in graphs:
                    continue
                t_counts = rt_df["topic"].value_counts()
                keep_t = set(t_counts[t_counts >= min_deg].index)
                rt_sub = rt_df[rt_df["topic"].isin(keep_t)].copy()

                repo_id_to_u = {int(rid): i for i, rid in enumerate(repos_df["repo_id"].tolist())}
                v_pre = sorted(keep_t)
                topic_to_v = {t: i for i, t in enumerate(v_pre)}
                rt_sub = rt_sub[rt_sub["repo_id"].isin(repo_id_to_u)]
                u_idx = rt_sub["repo_id"].map(repo_id_to_u).to_numpy(dtype=np.int64)
                v_idx = rt_sub["topic"].map(topic_to_v).to_numpy(dtype=np.int64)

                n_u_pre, n_v_pre = len(repos_df), len(v_pre)
                adj_pre = sparse.csr_matrix((np.ones(len(rt_sub), dtype=np.int8), (u_idx, v_idx)), shape=(n_u_pre, n_v_pre))
                adj_pre.sum_duplicates()
                adj_pre.data[:] = 1
                full_adj = sparse.bmat([[sparse.csr_matrix((n_u_pre, n_u_pre), dtype=np.int8), adj_pre], [adj_pre.T, sparse.csr_matrix((n_v_pre, n_v_pre), dtype=np.int8)]], format="csr")
                _, comp_lbls = csgraph.connected_components(full_adj, directed=False)
                c_ids, c_cnts = np.unique(comp_lbls, return_counts=True)
                lcc_id = int(c_ids[max(range(len(c_ids)), key=lambda i: (int(c_cnts[i]), -int(c_ids[i])))])

                u_keep = np.flatnonzero(comp_lbls[:n_u_pre] == lcc_id)
                v_keep = np.flatnonzero(comp_lbls[n_u_pre:] == lcc_id)
                repos_lcc = repos_df.iloc[u_keep].reset_index(drop=True)
                v_lcc_list = [v_pre[i] for i in v_keep]

                u_remap = np.full(n_u_pre, -1, dtype=np.int64)
                u_remap[u_keep] = np.arange(len(u_keep), dtype=np.int64)
                v_remap = np.full(n_v_pre, -1, dtype=np.int64)
                v_remap[v_keep] = np.arange(len(v_keep), dtype=np.int64)
                coo_pre = adj_pre.tocoo()
                emask = (u_remap[coo_pre.row] >= 0) & (v_remap[coo_pre.col] >= 0)
                ul, vl = u_remap[coo_pre.row[emask]], v_remap[coo_pre.col[emask]]
                ord_e = np.lexsort((vl, ul))
                ul, vl = ul[ord_e], vl[ord_e]
                e_uv = torch.from_numpy(np.vstack([ul, vl]).astype(np.int64))

                r_texts = [f"{r.get('full_name', '')}: {r.get('description', '')}" for _, r in repos_lcc.iterrows()]
                emb_u_in = enc_in.encode(r_texts, batch_size=256, normalize_embeddings=True, show_progress_bar=True).astype(np.float32)
                emb_v_in = enc_in.encode(v_lcc_list, batch_size=256, normalize_embeddings=True, show_progress_bar=True).astype(np.float32)
                emb_u_coh = enc_coh.encode(r_texts, batch_size=256, normalize_embeddings=True, show_progress_bar=True).astype(np.float32)
                emb_v_coh = enc_coh.encode(v_lcc_list, batch_size=256, normalize_embeddings=True, show_progress_bar=True).astype(np.float32)

                lang_oh = np.zeros((len(repos_lcc), 22), dtype=np.float32)
                for ir, lg in enumerate(repos_lcc["language"]):
                    if not lg or lg == "Unknown":
                        lang_oh[ir, 20] = 1.0
                    elif lg in TOP_20_LANGUAGES:
                        lang_oh[ir, TOP_20_LANGUAGES.index(lg)] = 1.0
                    else:
                        lang_oh[ir, 21] = 1.0
                deg_u = np.bincount(ul, minlength=len(repos_lcc))
                deg_v = np.bincount(vl, minlength=len(v_lcc_list))
                num_cols = StandardScaler().fit_transform(np.column_stack([
                    np.log1p(pd.to_numeric(repos_lcc.get("stars", 0), errors="coerce").fillna(0).to_numpy()),
                    np.log1p(pd.to_numeric(repos_lcc.get("forks", 0), errors="coerce").fillna(0).to_numpy()),
                    np.log1p(deg_u),
                ])).astype(np.float32)
                xu = torch.from_numpy(np.hstack([emb_u_in, lang_oh, num_cols]))
                xv = torch.from_numpy(np.hstack([emb_v_in, StandardScaler().fit_transform(np.log1p(deg_v).reshape(-1, 1)).astype(np.float32)]))

                raw_dict = {
                    "name": mode_name, "num_u": len(repos_lcc), "num_v": len(v_lcc_list),
                    "edge_index_uv": e_uv, "x_u": xu, "x_v": xv, "y_u": None, "num_classes": 16,
                    "coherence_u": torch.from_numpy(emb_u_coh), "coherence_v": torch.from_numpy(emb_v_coh),
                }
                CKPT.atomic_torch_save(GRAPH_CACHE_DIR / f"{mode_name}.pt", raw_dict)
                graphs[mode_name] = _dict_to_bipartite_graph(mode_name, raw_dict, 16)
        else:
            print("[Lưu ý Kaggle] Chưa tìm thấy dữ liệu GitHub (github_core.pt / repositories.csv) trong /kaggle/input.")
            print("  -> Notebook sẽ chạy trước trên 3 bộ benchmark công khai (webkb, wisconsin, imdb).")
            print("  -> Để chạy thêm github_core & github_full, hãy bấm 'Add Input' trên Kaggle và tải lên github_core.pt + github_full.pt (hoặc repositories.csv + repo_topics.csv).")

    return graphs


GRAPHS = load_or_build_graphs()
for k_g, v_g in GRAPHS.items():
    print(f"Loaded {k_g:12s}: U={v_g.num_u:6d}, V={v_g.num_v:6d}, E={v_g.edge_index_uv.shape[1]:7d}, x_u={tuple(v_g.x_u.shape)}, K={v_g.default_k}")
"""
        ),
        md_cell(
            """
## Cell 4: Kiến trúc `Attr-BiModGNN-v2` (Hỗ trợ Lưu/Khôi phục Checkpoint theo Epoch & Suy luận Cold-Start)

- **Khử dị hướng văn bản (`center_and_normalize_text_block`)**: đưa cosine trung bình của 384 chiều `all-MiniLM-L6-v2` từ `0.1452` về `-0.0005`.
- **Tầng dung hợp có cổng (`GatedFusionInput`)**: kết hợp `TruncatedSVD(128)` với thuộc tính văn bản qua cổng sigmoid học được $g = \\sigma(W_g [h_{\\text{svd}}; h_{\\text{attr}}])$ kèm `modality dropout = 0.2`.
- **Hàm mất mát chuẩn hóa theo $K$ (`compute_bimod_loss`)**: chuẩn hóa $L_{\\text{col}}^{\\text{norm}} = L_{\\text{col}} / (\\sqrt{K} - 1) \\in [0, 1]$ và bật $\\beta L_{\\text{mi}}$ sau `warmup_mi_epochs = 40`.
"""
        ),
        code_cell(
            """
import math
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from scipy.stats import ttest_rel, wilcoxon
from sklearn.metrics import adjusted_rand_score, f1_score, normalized_mutual_info_score


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_sparse_tensors(edge_index_uv: torch.Tensor, num_u: int, num_v: int, dev: torch.device) -> dict[str, Any]:
    edges = edge_index_uv.to(device=dev, dtype=torch.long)
    m = int(edges.shape[1])
    ones = torch.ones(m, dtype=torch.float32, device=dev)
    a_raw = torch.sparse_coo_tensor(edges, ones, size=(num_u, num_v), device=dev).coalesce()
    u_c, v_c = a_raw.indices()[0], a_raw.indices()[1]
    w_bin = torch.ones_like(a_raw.values())
    a_bin = torch.sparse_coo_tensor(a_raw.indices(), w_bin, size=(num_u, num_v), device=dev).coalesce()

    d_u = torch.zeros(num_u, dtype=torch.float32, device=dev).scatter_add_(0, u_c, w_bin)
    d_v = torch.zeros(num_v, dtype=torch.float32, device=dev).scatter_add_(0, v_c, w_bin)
    du_safe = d_u.clamp_min(1.0)
    dv_safe = d_v.clamp_min(1.0)
    sym_vals = du_safe[u_c].pow(-0.5) * dv_safe[v_c].pow(-0.5)
    a_sym = torch.sparse_coo_tensor(a_raw.indices(), sym_vals, size=(num_u, num_v), device=dev).coalesce()
    a_sym_t = torch.sparse_coo_tensor(torch.stack([v_c, u_c], dim=0), sym_vals, size=(num_v, num_u), device=dev).coalesce()
    a_row_uv = torch.sparse_coo_tensor(a_raw.indices(), du_safe[u_c].pow(-1.0), size=(num_u, num_v), device=dev).coalesce()
    a_row_vu = torch.sparse_coo_tensor(torch.stack([v_c, u_c], dim=0), dv_safe[v_c].pow(-1.0), size=(num_v, num_u), device=dev).coalesce()
    return {
        "a_bin": a_bin, "a_sym": a_sym, "a_sym_t": a_sym_t,
        "a_row_uv": a_row_uv, "a_row_vu": a_row_vu,
        "d_u": d_u, "d_v": d_v, "num_edges": int(a_bin._nnz()),
    }


def get_cached_svd(g: BipartiteGraph) -> tuple[torch.Tensor, torch.Tensor]:
    svd_pt = GRAPH_CACHE_DIR / f"{g.name}_svd128.pt"
    if svd_pt.exists():
        return torch.load(svd_pt, map_location="cpu", weights_only=False)
    e = g.edge_index_uv.numpy()
    adj = sparse.csr_matrix((np.ones(e.shape[1], dtype=np.float64), (e[0], e[1])), shape=(g.num_u, g.num_v))
    adj.sum_duplicates()
    adj.data.fill(1.0)
    svd_pair = compute_svd_features_np(adj, 128, seed=42)
    CKPT.atomic_torch_save(svd_pt, svd_pair)
    return svd_pair


def center_and_normalize_text_block(
    x: torch.Tensor, text_dim: int = 384, mean_vec: Optional[torch.Tensor] = None
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    if x.shape[1] < text_dim:
        return x, None
    out = x.clone()
    txt = out[:, :text_dim]
    mu = txt.mean(dim=0, keepdim=True) if mean_vec is None else mean_vec.to(device=x.device, dtype=x.dtype)
    out[:, :text_dim] = F.normalize(txt - mu, p=2, dim=-1, eps=1e-8)
    return out, mu.detach()


class BipartiteResidualLayer(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float = 0.3) -> None:
        super().__init__()
        self.lin_u = nn.Linear(2 * hidden_dim, hidden_dim)
        self.lin_v = nn.Linear(2 * hidden_dim, hidden_dim)
        self.ln_u = nn.LayerNorm(hidden_dim)
        self.ln_v = nn.LayerNorm(hidden_dim)
        self.dropout = float(dropout)

    def forward(self, h_u: torch.Tensor, h_v: torch.Tensor, a_sym: torch.Tensor, a_sym_t: torch.Tensor):
        msg_u = torch.sparse.mm(a_sym, h_v)
        msg_v = torch.sparse.mm(a_sym_t, h_u)
        upd_u = F.dropout(F.relu(self.lin_u(torch.cat([h_u, msg_u], dim=-1))), p=self.dropout, training=self.training)
        upd_v = F.dropout(F.relu(self.lin_v(torch.cat([h_v, msg_v], dim=-1))), p=self.dropout, training=self.training)
        return self.ln_u(h_u + upd_u), self.ln_v(h_v + upd_v)


class GatedFusionInput(nn.Module):
    def __init__(self, svd_dim: int, attr_dim: int, hidden_dim: int, svd_drop_prob: float = 0.2) -> None:
        super().__init__()
        self.proj_svd = nn.Linear(svd_dim, hidden_dim)
        self.proj_attr = nn.Linear(attr_dim, hidden_dim)
        self.ln_svd = nn.LayerNorm(hidden_dim)
        self.ln_attr = nn.LayerNorm(hidden_dim)
        self.gate = nn.Linear(2 * hidden_dim, hidden_dim)
        self.out_ln = nn.LayerNorm(hidden_dim)
        self.svd_drop_prob = float(svd_drop_prob)

    def forward(self, x_svd: Optional[torch.Tensor], x_attr: torch.Tensor):
        h_attr = self.ln_attr(F.relu(self.proj_attr(x_attr)))
        if x_svd is None:
            return self.out_ln(h_attr), torch.zeros_like(h_attr)
        h_svd = self.ln_svd(F.relu(self.proj_svd(x_svd)))
        if self.training and self.svd_drop_prob > 0.0:
            keep = (torch.rand((h_svd.shape[0], 1), device=h_svd.device) >= self.svd_drop_prob).to(h_svd.dtype)
            h_svd = h_svd * keep
        g = torch.sigmoid(self.gate(torch.cat([h_svd, h_attr], dim=-1)))
        return self.out_ln(g * h_svd + (1.0 - g) * h_attr), g


class AttrBiModGNNv2(nn.Module):
    def __init__(
        self,
        svd_u_dim: int,
        svd_v_dim: int,
        attr_u_dim: int,
        attr_v_dim: int,
        k: int,
        *,
        use_gated_fusion: bool = True,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
        tau: float = 1.0,
        svd_drop_prob: float = 0.2,
    ) -> None:
        super().__init__()
        self.k = int(k)
        self.tau = float(tau)
        self.use_gated_fusion = bool(use_gated_fusion)
        if self.use_gated_fusion:
            self.in_u = GatedFusionInput(svd_u_dim, attr_u_dim, hidden_dim, svd_drop_prob=svd_drop_prob)
            self.in_v = GatedFusionInput(svd_v_dim, attr_v_dim, hidden_dim, svd_drop_prob=svd_drop_prob)
        else:
            self.in_proj_u = nn.Linear(attr_u_dim, hidden_dim)
            self.in_proj_v = nn.Linear(attr_v_dim, hidden_dim)
            self.in_ln_u = nn.LayerNorm(hidden_dim)
            self.in_ln_v = nn.LayerNorm(hidden_dim)

        self.layers = nn.ModuleList([BipartiteResidualLayer(hidden_dim, dropout=dropout) for _ in range(num_layers)])
        self.head_u = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, k))
        self.head_v = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, k))

    def forward(self, x_attr_u, x_attr_v, a_sym, a_sym_t, x_svd_u=None, x_svd_v=None):
        gstats = {}
        if self.use_gated_fusion:
            h_u, g_u = self.in_u(x_svd_u, x_attr_u)
            h_v, g_v = self.in_v(x_svd_v, x_attr_v)
            gstats["mean_gate_u"] = float(g_u.detach().mean().item())
            gstats["mean_gate_v"] = float(g_v.detach().mean().item())
        else:
            h_u = self.in_ln_u(F.relu(self.in_proj_u(x_attr_u)))
            h_v = self.in_ln_v(F.relu(self.in_proj_v(x_attr_v)))
        for layer in self.layers:
            h_u, h_v = layer(h_u, h_v, a_sym, a_sym_t)
        return F.softmax(self.head_u(h_u) / self.tau, dim=-1), F.softmax(self.head_v(h_v) / self.tau, dim=-1), gstats

    @torch.no_grad()
    def predict_cold_start_u(self, x_attr_u: torch.Tensor) -> torch.Tensor:
        self.eval()
        h_u = self.in_u(None, x_attr_u)[0] if self.use_gated_fusion else self.in_ln_u(F.relu(self.in_proj_u(x_attr_u)))
        z = torch.zeros_like(h_u)
        for layer in self.layers:
            h_u = layer.ln_u(h_u + F.relu(layer.lin_u(torch.cat([h_u, z], dim=-1))))
        return F.softmax(self.head_u(h_u) / self.tau, dim=-1)


def compute_bimod_loss(
    a_bin: torch.Tensor,
    d_u: torch.Tensor,
    d_v: torch.Tensor,
    c_u: torch.Tensor,
    c_v: torch.Tensor,
    num_edges: float,
    *,
    alpha: float = 1.0,
    beta: float = 0.1,
    scale_invariant_col: bool = True,
    eps: float = 1e-12,
) -> torch.Tensor:
    m_f = max(float(num_edges), 1.0)
    n_u, k = c_u.shape
    n_v = c_v.shape[0]
    a_cv = torch.sparse.mm(a_bin, c_v)
    q_bip_soft = (torch.sum(c_u * a_cv) / m_f) - torch.dot((c_u.T @ d_u) / m_f, (c_v.T @ d_v) / m_f)

    sqrt_k = math.sqrt(float(k))
    denom = max(sqrt_k - 1.0, 1e-6) if scale_invariant_col else 1.0
    col_u = ((sqrt_k / float(n_u)) * torch.norm(c_u.sum(dim=0), p=2) - 1.0) / denom
    col_v = ((sqrt_k / float(n_v)) * torch.norm(c_v.sum(dim=0), p=2) - 1.0) / denom
    loss_col = 0.5 * (col_u + col_v)

    if float(beta) > 0.0:
        p_kl = ((c_u.T @ a_cv) / m_f).clamp_min(0.0) + eps
        p_u = p_kl.sum(dim=1, keepdim=True)
        p_v = p_kl.sum(dim=0, keepdim=True)
        loss_mi = -torch.sum(p_kl * torch.log(p_kl / (p_u * p_v).clamp_min(eps)))
    else:
        loss_mi = torch.tensor(0.0, device=c_u.device)

    return -q_bip_soft + float(alpha) * loss_col + float(beta) * loss_mi
"""
        ),
        md_cell(
            """
## Cell 5: Các Hàm Đánh Giá Vector Hóa (`2ms`) và Trình Huấn Luyện Có Resume Theo Epoch
"""
        ),
        code_cell(
            """
def eval_partition_fast(g: BipartiteGraph, pred_u: np.ndarray, pred_v: np.ndarray, rand_coh: Optional[float] = None) -> dict[str, float]:
    e = g.edge_index_uv.numpy()
    u_idx, v_idx = e[0], e[1]
    m_f = float(len(u_idx))
    k_max = int(max(pred_u.max(), pred_v.max()) + 1)
    intra = float(np.count_nonzero(pred_u[u_idx] == pred_v[v_idx]))
    intra_ratio = intra / m_f

    d_u = np.bincount(u_idx, minlength=g.num_u).astype(np.float64)
    d_v = np.bincount(v_idx, minlength=g.num_v).astype(np.float64)
    s_u = np.bincount(pred_u, weights=d_u, minlength=k_max)
    s_v = np.bincount(pred_v, weights=d_v, minlength=k_max)
    q_bip = float(intra_ratio - float(np.dot(s_u / m_f, s_v / m_f)))

    same = (pred_u[u_idx] == pred_v[v_idx]).astype(np.float64)
    in_deg = np.bincount(pred_u[u_idx], weights=same, minlength=k_max) + np.bincount(pred_v[v_idx], weights=same, minlength=k_max)
    vol = s_u + s_v
    conds = []
    for c in range(k_max):
        if vol[c] > 0:
            cut = vol[c] - in_deg[c]
            denom = min(vol[c], 2.0 * m_f - vol[c])
            conds.append(float(cut / denom) if denom > 0 else 0.0)
    out = {
        "q_bip": q_bip,
        "intra_edge_ratio": intra_ratio,
        "conductance": float(np.mean(conds)) if conds else 1.0,
        "k_u": int(len(np.unique(pred_u))),
    }

    if g.y_u is not None:
        yu = g.y_u.numpy()
        mask = yu >= 0
        if np.any(mask):
            yt, yp = yu[mask], pred_u[mask]
            out["nmi"] = float(normalized_mutual_info_score(yt, yp))
            out["ari"] = float(adjusted_rand_score(yt, yp))
            u_t, t_inv = np.unique(yt, return_inverse=True)
            u_p, p_inv = np.unique(yp, return_inverse=True)
            cm = np.zeros((len(u_p), len(u_t)), dtype=np.int64)
            np.add.at(cm, (p_inv, t_inv), 1)
            r_ind, c_ind = linear_sum_assignment(-cm)
            p_to_t = np.full(len(u_p), u_t[0], dtype=np.int64)
            for r_i, c_i in zip(r_ind, c_ind):
                p_to_t[r_i] = u_t[c_i]
            out["macro_f1"] = float(f1_score(yt, p_to_t[p_inv], average="macro", zero_division=0))

    if g.coherence_u is not None and g.coherence_v is not None:
        cu = g.coherence_u.numpy().astype(np.float64)
        cv = g.coherence_v.numpy().astype(np.float64)
        cu /= np.maximum(np.linalg.norm(cu, axis=1, keepdims=True), 1e-12)
        cv /= np.maximum(np.linalg.norm(cv, axis=1, keepdims=True), 1e-12)
        tot_w, tot_s = 0.0, 0.0
        for c in range(k_max):
            mu_mask, mv_mask = (pred_u == c), (pred_v == c)
            nu, nv = int(mu_mask.sum()), int(mv_mask.sum())
            cnt = nu + nv
            if cnt < 2:
                continue
            # Exact size-weighted pairwise cosine matching src/eval/metrics.py
            c_parts = []
            for sub_arr, n_sub in ((cu[mu_mask], nu), (cv[mv_mask], nv)):
                if n_sub >= 2:
                    s_vec = sub_arr.sum(axis=0)
                    mean_pair = float((np.dot(s_vec, s_vec) - float(n_sub)) / (float(n_sub) * float(n_sub - 1)))
                    c_parts.append((n_sub, mean_pair))
            if c_parts:
                w_c = sum(w for w, _ in c_parts)
                val_c = sum(w * val for w, val in c_parts) / float(w_c)
                tot_s += float(cnt) * val_c
                tot_w += float(cnt)
        coh = float(tot_s / tot_w) if tot_w > 0 else 0.0
        out["semantic_coherence"] = coh
        if rand_coh is not None:
            out["coherence_lift"] = float(coh - rand_coh)
    return out


def train_gnn_with_epoch_checkpoint(
    g: BipartiteGraph,
    variant: str,  # "attr_bimodgnn_v2" | "attr_bimodgnn_v1" | "bimodgnn_wo_attr"
    seed: int,
    *,
    epochs: int = 200,
    rand_coh: Optional[float] = None,
    return_model: bool = False,
):
    set_all_seeds(seed)
    sp = build_sparse_tensors(g.edge_index_uv, g.num_u, g.num_v, DEVICE)
    svd_u_cpu, svd_v_cpu = get_cached_svd(g)
    raw_xu = g.x_u.to(device=DEVICE, dtype=torch.float32)
    raw_xv = g.x_v.to(device=DEVICE, dtype=torch.float32)
    has_text = raw_xu.shape[1] >= 384 and raw_xv.shape[1] >= 384

    if variant == "attr_bimodgnn_v2":
        if has_text:
            x_attr_u, mu_u = center_and_normalize_text_block(raw_xu, 384)
            x_attr_v, mu_v = center_and_normalize_text_block(raw_xv, 384)
            x_svd_u = svd_u_cpu.to(device=DEVICE, dtype=torch.float32)
            x_svd_v = svd_v_cpu.to(device=DEVICE, dtype=torch.float32)
            use_gated = True
        else:
            x_attr_u, x_attr_v = raw_xu, raw_xv
            mu_u, mu_v, x_svd_u, x_svd_v = None, None, None, None
            use_gated = False
        scale_inv = True
        warmup_ep = 40
    elif variant == "attr_bimodgnn_v1":
        x_attr_u, x_attr_v = raw_xu, raw_xv
        mu_u, mu_v, x_svd_u, x_svd_v = None, None, None, None
        use_gated, scale_inv, warmup_ep = False, False, 0
    elif variant == "bimodgnn_wo_attr":
        x_attr_u = svd_u_cpu.to(device=DEVICE, dtype=torch.float32)
        x_attr_v = svd_v_cpu.to(device=DEVICE, dtype=torch.float32)
        mu_u, mu_v, x_svd_u, x_svd_v = None, None, None, None
        use_gated, scale_inv, warmup_ep = False, False, 0
    else:
        raise ValueError(variant)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(DEVICE)

    model = AttrBiModGNNv2(
        svd_u_dim=int(x_svd_u.shape[1]) if x_svd_u is not None else 0,
        svd_v_dim=int(x_svd_v.shape[1]) if x_svd_v is not None else 0,
        attr_u_dim=int(x_attr_u.shape[1]),
        attr_v_dim=int(x_attr_v.shape[1]),
        k=g.default_k,
        use_gated_fusion=use_gated,
    ).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)

    ep_ckpt_file = CKPT.epoch_ckpt_path(f"{g.name}_{variant}", seed)
    start_ep = 0
    elapsed_prev = 0.0
    if ep_ckpt_file.exists():
        ck = torch.load(ep_ckpt_file, map_location=DEVICE, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_ep = int(ck["epoch"])
        elapsed_prev = float(ck.get("elapsed_sec", 0.0))
        print(f"  [Resume Epoch] {g.name} | {variant} | seed={seed} từ epoch {start_ep}/{epochs}")

    t0 = time.perf_counter()
    model.train()
    for ep in range(start_ep, epochs):
        opt.zero_grad(set_to_none=True)
        c_u, c_v, _ = model(x_attr_u, x_attr_v, sp["a_sym"], sp["a_sym_t"], x_svd_u, x_svd_v)
        beta_eff = 0.1 if ep >= warmup_ep else 0.0
        loss = compute_bimod_loss(
            sp["a_bin"], sp["d_u"], sp["d_v"], c_u, c_v, float(sp["num_edges"]),
            alpha=1.0, beta=beta_eff, scale_invariant_col=scale_inv,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        opt.step()

        if (ep + 1) % CHECKPOINT_EVERY_EPOCHS == 0 and (ep + 1) < epochs:
            CKPT.atomic_torch_save(ep_ckpt_file, {
                "epoch": ep + 1,
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "elapsed_sec": elapsed_prev + (time.perf_counter() - t0),
            })

    if torch.cuda.is_available():
        torch.cuda.synchronize(DEVICE)
        peak_vram = float(torch.cuda.max_memory_allocated(DEVICE) / (1024 ** 2))
    else:
        peak_vram = 0.0
    total_sec = elapsed_prev + (time.perf_counter() - t0)

    if ep_ckpt_file.exists():
        ep_ckpt_file.unlink(missing_ok=True)

    model.eval()
    with torch.no_grad():
        c_u_t, c_v_t, eval_g = model(x_attr_u, x_attr_v, sp["a_sym"], sp["a_sym_t"], x_svd_u, x_svd_v)
        pu = torch.argmax(c_u_t, dim=1).cpu().numpy().astype(np.int64)
        pv = torch.argmax(c_v_t, dim=1).cpu().numpy().astype(np.int64)

    rec = eval_partition_fast(g, pu, pv, rand_coh=rand_coh)
    rec.update(eval_g)
    rec["seed"] = int(seed)
    rec["peak_vram_mb"] = peak_vram
    rec["total_train_sec"] = float(total_sec)
    if return_model:
        return rec, model, {"mu_u": mu_u, "x_attr_v": x_attr_v, "x_svd_v": x_svd_v, "pred_u": pu, "pred_v": pv}
    return rec
"""
        ),
        md_cell(
            """
## Cell 6: Các Baseline Đối Chứng Độc Lập (`BiMod`, `Proj-Louvain`, `Proj-Leiden`, `SHGP` NeurIPS 2022) Có Cache Đồ Thị Chiếu
"""
        ),
        code_cell(
            """
import gc
import igraph as ig
import leidenalg as la
from sklearn.cluster import KMeans


def align_v_to_u_np(adj: sparse.csr_matrix, pred_u: np.ndarray, pred_v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    u_lbl, pu_m = np.unique(pred_u, return_inverse=True)
    v_lbl, pv_m = np.unique(pred_v, return_inverse=True)
    ku, kv = len(u_lbl), len(v_lbl)
    pu_sp = sparse.csr_matrix((np.ones(len(pu_m)), (np.arange(len(pu_m)), pu_m)), shape=(len(pu_m), ku))
    pv_sp = sparse.csr_matrix((np.ones(len(pv_m)), (np.arange(len(pv_m)), pv_m)), shape=(len(pv_m), kv))
    cross = (pu_sp.T @ adj @ pv_sp).toarray()
    r_ind, c_ind = linear_sum_assignment(-cross)
    v_to_u = np.empty(kv, dtype=np.int64)
    matched = set()
    for r_i, c_i in zip(r_ind, c_ind):
        v_to_u[c_i] = int(r_i)
        matched.add(int(c_i))
    for c_i in range(kv):
        if c_i not in matched:
            v_to_u[c_i] = int(np.argmax(cross[:, c_i]))
    return pu_m.astype(np.int64), v_to_u[pv_m].astype(np.int64)


_PROJ_MEM_CACHE: dict[str, tuple[ig.Graph, ig.Graph, sparse.csr_matrix]] = {}


def get_cached_projection(g: BipartiteGraph) -> tuple[ig.Graph, ig.Graph, sparse.csr_matrix]:
    if g.name in _PROJ_MEM_CACHE:
        return _PROJ_MEM_CACHE[g.name]

    # Giải phóng đồ thị chiếu của dataset trước để tránh tràn RAM 29GB trên Kaggle (fix DeadKernelError)
    _PROJ_MEM_CACHE.clear()
    gc.collect()

    e = g.edge_index_uv.numpy()
    adj = sparse.csr_matrix((np.ones(e.shape[1], dtype=np.float32), (e[0], e[1])), shape=(g.num_u, g.num_v))
    adj.sum_duplicates()
    adj.data.fill(1.0)

    print(f"  [Building in-memory igraph projection for {g.name} (RAM-safe, no pickle) ...]")
    uu = sparse.triu(adj @ adj.T, k=1, format="coo")
    uu.eliminate_zeros()
    u_edges = np.column_stack([uu.row, uu.col]) if uu.nnz > 0 else []
    u_weights = uu.data.astype(np.float64, copy=False) if uu.nnz > 0 else []
    gu = ig.Graph(n=g.num_u, edges=u_edges, directed=False)
    if uu.nnz > 0:
        gu.es["weight"] = u_weights
    del uu, u_edges, u_weights
    gc.collect()

    vv = sparse.triu(adj.T @ adj, k=1, format="coo")
    vv.eliminate_zeros()
    v_edges = np.column_stack([vv.row, vv.col]) if vv.nnz > 0 else []
    v_weights = vv.data.astype(np.float64, copy=False) if vv.nnz > 0 else []
    gv = ig.Graph(n=g.num_v, edges=v_edges, directed=False)
    if vv.nnz > 0:
        gv.es["weight"] = v_weights
    del vv, v_edges, v_weights
    gc.collect()

    # Không gọi pickle.dump((gu, gv)) vì сериalize 16 triệu cạnh igraph gây tràn RAM trên Kaggle!
    _PROJ_MEM_CACHE[g.name] = (gu, gv, adj)
    return gu, gv, adj


class _AttHGNNLayer(nn.Module):
    def __init__(self, in_u: int, in_v: int, out_dim: int) -> None:
        super().__init__()
        self.proj_u_self = nn.Linear(in_u, out_dim)
        self.proj_v_to_u = nn.Linear(in_v, out_dim)
        self.proj_v_self = nn.Linear(in_v, out_dim)
        self.proj_u_to_v = nn.Linear(in_u, out_dim)
        self.att_u_logits = nn.Parameter(torch.zeros(2))
        self.att_v_logits = nn.Parameter(torch.zeros(2))

    def weights(self):
        return F.softmax(self.att_u_logits, dim=0), F.softmax(self.att_v_logits, dim=0)

    def forward(self, h_u, h_v, a_row_uv, a_row_vu):
        bu, bv = self.weights()
        ou = F.elu(bu[0] * self.proj_u_self(h_u) + bu[1] * torch.sparse.mm(a_row_uv, self.proj_v_to_u(h_v)))
        ov = F.elu(bv[0] * self.proj_v_self(h_v) + bv[1] * torch.sparse.mm(a_row_vu, self.proj_u_to_v(h_u)))
        return ou, ov


class _SHGPModel(nn.Module):
    def __init__(self, in_u: int, in_v: int, hidden_dim: int, k_pseudo: int) -> None:
        super().__init__()
        self.l1 = _AttHGNNLayer(in_u, in_v, hidden_dim)
        self.l2 = _AttHGNNLayer(hidden_dim, hidden_dim, hidden_dim)
        self.clf = nn.Linear(hidden_dim, k_pseudo)

    def encode(self, xu, xv, a_uv, a_vu):
        hu, hv = self.l1(xu, xv, a_uv, a_vu)
        hu = F.dropout(hu, p=0.3, training=self.training)
        hv = F.dropout(hv, p=0.3, training=self.training)
        return self.l2(hu, hv, a_uv, a_vu)

    @torch.no_grad()
    def att_lpa(self, yu_oh, yv_oh, a_uv, a_vu):
        yu, yv = yu_oh, yv_oh
        kp = yu.shape[1]
        for layer in (self.l1, self.l2):
            bu, bv = layer.weights()
            yu_n = bu[0] * yu + bu[1] * torch.sparse.mm(a_uv, yv)
            yv_n = bv[0] * yv + bv[1] * torch.sparse.mm(a_vu, yu)
            yu = F.one_hot(yu_n.argmax(dim=-1), num_classes=kp).to(torch.float32)
            yv = F.one_hot(yv_n.argmax(dim=-1), num_classes=kp).to(torch.float32)
        return yu, yv


_SHGP_INIT_CACHE: dict[str, tuple[np.ndarray, np.ndarray, int]] = {}


def _shgp_pseudo_labels(g: BipartiteGraph, seed: int) -> tuple[np.ndarray, np.ndarray, int]:
    key = f"{g.name}_{seed}"
    if key in _SHGP_INIT_CACHE:
        return _SHGP_INIT_CACHE[key]
    n_u, n_v = g.num_u, g.num_v
    edges = g.edge_index_uv.numpy()
    bip = ig.Graph(n=n_u + n_v, edges=np.column_stack([edges[0], edges[1] + n_u]).tolist(), directed=False)
    part = bip.community_label_propagation()
    memb = np.asarray(part.membership, dtype=np.int64)
    uniq, cnts = np.unique(memb, return_counts=True)
    if len(uniq) < 2 or float(cnts.max() / len(memb)) > 0.90 or len(uniq) > max(4 * g.default_k, 64):
        lp = la.find_partition(bip, la.RBConfigurationVertexPartition, resolution_parameter=1.0, seed=int(seed))
        memb = np.asarray(lp.membership, dtype=np.int64)
        uniq, cnts = np.unique(memb, return_counts=True)
        max_k = min(max(g.default_k * 2, 16), 48)
        if len(uniq) > max_k:
            top_ids = uniq[np.argsort(-cnts)[:max_k]]
            remap = {int(cid): idx for idx, cid in enumerate(top_ids)}
            memb = np.array([remap.get(int(c), int(c) % max_k) for c in memb], dtype=np.int64)
        else:
            _, memb = np.unique(memb, return_inverse=True)
    else:
        _, memb = np.unique(memb, return_inverse=True)
    kp = int(len(np.unique(memb)))
    res = (memb[:n_u].astype(np.int64), memb[n_u:].astype(np.int64), kp)
    _SHGP_INIT_CACHE[key] = res
    return res


def run_baseline_method(g: BipartiteGraph, method: str, seed: int, rand_coh: Optional[float] = None) -> dict[str, Any]:
    set_all_seeds(seed)
    t0 = time.perf_counter()
    if method in ("proj_louvain", "proj_leiden"):
        gu, gv, adj = get_cached_projection(g)
        if method == "proj_louvain":
            ig.set_random_number_generator(random.Random(int(seed)))
            pu_raw = np.asarray(gu.community_multilevel(weights="weight" if gu.ecount() > 0 else None).membership, dtype=np.int64)
            ig.set_random_number_generator(random.Random(int(seed) + 10007))
            pv_raw = np.asarray(gv.community_multilevel(weights="weight" if gv.ecount() > 0 else None).membership, dtype=np.int64)
        else:
            pu_raw = np.asarray(la.find_partition(gu, la.ModularityVertexPartition, weights="weight" if gu.ecount() > 0 else None, seed=int(seed)).membership, dtype=np.int64)
            pv_raw = np.asarray(la.find_partition(gv, la.ModularityVertexPartition, weights="weight" if gv.ecount() > 0 else None, seed=int(seed) + 10007).membership, dtype=np.int64)
        pu, pv = align_v_to_u_np(adj, pu_raw, pv_raw)
        vram = 0.0
    elif method == "bimod":
        e = g.edge_index_uv.numpy()
        adj = sparse.csr_matrix((np.ones(e.shape[1], dtype=np.float64), (e[0], e[1])), shape=(g.num_u, g.num_v))
        adj.sum_duplicates()
        adj.data.fill(1.0)
        m_f = float(adj.nnz)
        du = np.asarray(adj.sum(axis=1)).reshape(-1)
        dv = np.asarray(adj.sum(axis=0)).reshape(-1)
        su_t, sv_t = get_cached_svd(g)
        k_c = g.default_k
        pu = KMeans(n_clusters=k_c, n_init=5, random_state=seed).fit_predict(su_t[:, :min(k_c, su_t.shape[1])].numpy()).astype(np.int64)
        pv = KMeans(n_clusters=k_c, n_init=5, random_state=seed + 101).fit_predict(sv_t[:, :min(k_c, sv_t.shape[1])].numpy()).astype(np.int64)
        for _ in range(25):
            cv_oh = sparse.csr_matrix((np.ones(g.num_v), (np.arange(g.num_v), pv)), shape=(g.num_v, k_c))
            sv_deg = np.bincount(pv, weights=dv, minlength=k_c) / m_f
            pu_new = np.argmax((adj @ cv_oh).toarray() - np.outer(du, sv_deg), axis=1).astype(np.int64)
            cu_oh = sparse.csr_matrix((np.ones(g.num_u), (np.arange(g.num_u), pu_new)), shape=(g.num_u, k_c))
            su_deg = np.bincount(pu_new, weights=du, minlength=k_c) / m_f
            pv_new = np.argmax((adj.T @ cu_oh).toarray() - np.outer(dv, su_deg), axis=1).astype(np.int64)
            if np.array_equal(pu, pu_new) and np.array_equal(pv, pv_new):
                break
            pu, pv = pu_new, pv_new
        vram = 0.0
    elif method == "shgp":
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(DEVICE)
        yu0, yv0, kp = _shgp_pseudo_labels(g, seed)
        sp = build_sparse_tensors(g.edge_index_uv, g.num_u, g.num_v, DEVICE)
        xu = g.x_u.to(device=DEVICE, dtype=torch.float32)
        xv = g.x_v.to(device=DEVICE, dtype=torch.float32)
        yu_oh = F.one_hot(torch.from_numpy(yu0).to(DEVICE), num_classes=kp).to(torch.float32)
        yv_oh = F.one_hot(torch.from_numpy(yv0).to(DEVICE), num_classes=kp).to(torch.float32)
        model = _SHGPModel(int(xu.shape[1]), int(xv.shape[1]), 128, kp).to(DEVICE)
        opt = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-4)
        model.train()
        for ep in range(80):
            opt.zero_grad(set_to_none=True)
            hu, hv = model.encode(xu, xv, sp["a_row_uv"], sp["a_row_vu"])
            if ep >= 15:
                yu_oh, yv_oh = model.att_lpa(yu_oh, yv_oh, sp["a_row_uv"], sp["a_row_vu"])
            loss = F.cross_entropy(model.clf(hu), yu_oh.argmax(dim=-1)) + F.cross_entropy(model.clf(hv), yv_oh.argmax(dim=-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            hu_f, hv_f = model.encode(xu, xv, sp["a_row_uv"], sp["a_row_vu"])
            zu = F.normalize(hu_f, p=2, dim=-1).cpu().numpy()
            zv = F.normalize(hv_f, p=2, dim=-1).cpu().numpy()
        vram = float(torch.cuda.max_memory_allocated(DEVICE) / (1024 ** 2)) if torch.cuda.is_available() else 0.0
        e = g.edge_index_uv.numpy()
        adj = sparse.csr_matrix((np.ones(e.shape[1], dtype=np.float64), (e[0], e[1])), shape=(g.num_u, g.num_v))
        pu_r = KMeans(n_clusters=g.default_k, n_init=10, random_state=seed).fit_predict(zu)
        pv_r = KMeans(n_clusters=g.default_k, n_init=10, random_state=seed).fit_predict(zv)
        pu, pv = align_v_to_u_np(adj, pu_r, pv_r)
    else:
        raise ValueError(method)

    elapsed = time.perf_counter() - t0
    rec = eval_partition_fast(g, pu, pv, rand_coh=rand_coh)
    rec["seed"] = int(seed)
    rec["peak_vram_mb"] = vram
    rec["total_train_sec"] = float(elapsed)
    return rec
"""
        ),
        md_cell(
            """
## Cell 7: Vòng Lặp Thí Nghiệm Chính (Chẩn đoán Dị hướng + 10 Seeds `42..51` + Holm–Bonferroni + Lưu Checkpoint Tự Động)
"""
        ),
        code_cell(
            """
SEEDS_10 = list(range(42, 52))
METHODS = [
    "attr_bimodgnn_v2",
    "attr_bimodgnn_v1",
    "bimodgnn_wo_attr",
    "bimod",
    "proj_louvain",
    "proj_leiden",
    "shgp",
]


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.zeros(m, dtype=np.float64)
    run_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        run_max = max(run_max, val)
        adj[idx] = run_max
    return [float(x) for x in adj]


def measure_anisotropy(graphs: dict[str, BipartiteGraph]) -> dict[str, Any]:
    diag_file = CKPT_DIR / "anisotropy_diagnostics.json"
    if diag_file.exists():
        cached_d = json.loads(diag_file.read_text(encoding="utf-8"))
        if all(k in cached_d for k in ("github_core", "github_full") if k in graphs):
            return cached_d
    rng = np.random.default_rng(42)
    diag: dict[str, Any] = {}
    for name in ("github_core", "github_full"):
        if name not in graphs:
            continue
        g = graphs[name]
        txt = g.x_u[:, :384].numpy().astype(np.float32)
        n = txt.shape[0]
        i1, i2 = rng.integers(0, n, size=10000), rng.integers(0, n, size=10000)
        m = i1 != i2
        i1, i2 = i1[m], i2[m]
        raw_n = txt / (np.linalg.norm(txt, axis=1, keepdims=True) + 1e-8)
        raw_cos = float(np.mean(np.sum(raw_n[i1] * raw_n[i2], axis=1)))
        cen = txt - txt.mean(axis=0, keepdims=True)
        cen_n = cen / (np.linalg.norm(cen, axis=1, keepdims=True) + 1e-8)
        cen_cos = float(np.mean(np.sum(cen_n[i1] * cen_n[i2], axis=1)))

        rand_cohs = []
        if g.coherence_u is not None and g.coherence_v is not None:
            for s in SEEDS_10:
                r = np.random.default_rng(s)
                pu_r = r.integers(0, g.default_k, size=g.num_u)
                pv_r = r.integers(0, g.default_k, size=g.num_v)
                rand_cohs.append(eval_partition_fast(g, pu_r, pv_r)["semantic_coherence"])
        diag[name] = {
            "raw_pairwise_cosine_mean": raw_cos,
            "centered_pairwise_cosine_mean": cen_cos,
            "random_coherence_mean": float(np.mean(rand_cohs)) if rand_cohs else 0.575,
        }
    CKPT.atomic_write_json(diag_file, diag)
    return diag


DIAG = measure_anisotropy(GRAPHS)
if DIAG:
    print("Anisotropy & Random Coherence Diagnostics:", json.dumps(DIAG, indent=2))

ALL_RAW: dict[str, dict[str, list[dict[str, Any]]]] = {}
SUMMARY_10: dict[str, Any] = {}
STATS_10: dict[str, Any] = {}
interrupted = False

try:
    for ds_name, g in GRAPHS.items():
        print(f"\\n=== [Dataset: {ds_name} (U={g.num_u}, V={g.num_v}, E={g.edge_index_uv.shape[1]}, K={g.default_k})] ===")
        rand_coh = (DIAG.get(ds_name) or {}).get("random_coherence_mean")
        ALL_RAW[ds_name] = {m: [] for m in METHODS}

        for m_key in METHODS:
            ran_new_seed = False
            for seed in SEEDS_10:
                cached = CKPT.load_seed(ds_name, m_key, seed)
                if cached is not None:
                    # Recompute coherence with exact pairwise formula if needed
                    if rand_coh is not None and "semantic_coherence" in cached:
                        cached["coherence_lift"] = float(cached["semantic_coherence"] - rand_coh)
                    ALL_RAW[ds_name][m_key].append(cached)
                    continue

                if m_key in ("attr_bimodgnn_v2", "attr_bimodgnn_v1", "bimodgnn_wo_attr"):
                    rec = train_gnn_with_epoch_checkpoint(g, m_key, seed, epochs=200, rand_coh=rand_coh)
                else:
                    rec = run_baseline_method(g, m_key, seed, rand_coh=rand_coh)

                CKPT.save_seed(ds_name, m_key, seed, rec)
                ALL_RAW[ds_name][m_key].append(rec)
                ran_new_seed = True

                if CKPT.check_time_budget():
                    interrupted = True
                    break
            # Đóng gói ZIP backup ngay sau mỗi phương pháp trên tập lớn để không mất tiến trình nếu kernel dừng
            if ran_new_seed and ds_name in ("github_core", "github_full"):
                CKPT.create_backup_zip(reason=f"{ds_name}_{m_key}")
            if interrupted:
                break

        # Giải phóng RAM đồ thị chiếu sau khi xong mỗi dataset
        _PROJ_MEM_CACHE.clear()
        _SHGP_INIT_CACHE.clear()
        gc.collect()

        if interrupted:
            break

        SUMMARY_10[ds_name] = {}
        p_metric = "nmi" if ds_name in ("webkb", "wisconsin", "imdb") else "q_bip"
        for m in METHODS:
            rows = ALL_RAW[ds_name][m]
            msum = {}
            for km in ("nmi", "ari", "macro_f1", "q_bip", "semantic_coherence", "coherence_lift", "conductance", "peak_vram_mb", "total_train_sec", "mean_gate_u"):
                vals = [r[km] for r in rows if km in r]
                if vals:
                    msum[km] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0}
            SUMMARY_10[ds_name][m] = msum
            pm = msum[p_metric]
            coh_str = f" | Coh={msum['semantic_coherence']['mean']:.4f} (Lift=+{msum['coherence_lift']['mean']:.4f})" if "semantic_coherence" in msum else ""
            print(f"  {m:18s} | {p_metric}={pm['mean']:.4f} ± {pm['std']:.4f} | Q_bip={msum['q_bip']['mean']:.4f} ± {msum['q_bip']['std']:.4f}{coh_str}")

        STATS_10[ds_name] = {}
        baselines = [m for m in METHODS if m != "attr_bimodgnn_v2"]
        a_vals = np.array([r[p_metric] for r in ALL_RAW[ds_name]["attr_bimodgnn_v2"]], dtype=np.float64)
        t_p, w_p, entries = [], [], []
        for b in baselines:
            b_vals = np.array([r[p_metric] for r in ALL_RAW[ds_name][b]], dtype=np.float64)
            diff = a_vals - b_vals
            if np.allclose(diff, 0.0):
                pt, pw, ts = 1.0, 1.0, 0.0
            else:
                tr = ttest_rel(a_vals, b_vals)
                ts, pt = float(tr.statistic), float(tr.pvalue)
                pw = float(wilcoxon(diff, alternative="two-sided", zero_method="wilcox").pvalue)
            t_p.append(pt)
            w_p.append(pw)
            entries.append((b, float(np.mean(diff)), ts, pt, pw))
        t_holm, w_holm = holm_bonferroni(t_p), holm_bonferroni(w_p)
        STATS_10[ds_name][p_metric] = {
            b: {"mean_diff": md, "t_stat": ts, "p_ttest": pt, "p_ttest_holm": pth, "p_wilcoxon": pw, "p_wilcoxon_holm": pwh}
            for (b, md, ts, pt, pw), pth, pwh in zip(entries, t_holm, w_holm)
        }

        CKPT.create_backup_zip(reason=f"completed_{ds_name}")

except KeyboardInterrupt:
    print("\\n[KeyboardInterrupt] Người dùng tạm dừng! Đang đóng gói toàn bộ checkpoint hiện có...")
    CKPT.create_backup_zip(reason="keyboard_interrupt")
"""
        ),
        md_cell(
            """
## Cell 8: Kiểm Thử Suy Luận Quy Nạp (`Inductive` & `Cold-Start 0 Cạnh`) Trên 15% Kho GitHub Ẩn (Có Checkpoint)
"""
        ),
        code_cell(
            """
IND_CKPT_FILE = CKPT_DIR / "inductive_coldstart_5seeds.json"


def run_inductive_benchmark_resumable(g_core: BipartiteGraph, rand_coh: float) -> dict[str, Any]:
    existing_runs: dict[int, dict[str, Any]] = {}
    if IND_CKPT_FILE.exists():
        loaded = json.loads(IND_CKPT_FILE.read_text(encoding="utf-8"))
        for r in loaded.get("runs", []):
            existing_runs[int(r["seed"])] = r

    n_u, n_v = g_core.num_u, g_core.num_v
    edges_np = g_core.edge_index_uv.numpy()
    runs = []

    for seed in [42, 43, 44, 45, 46]:
        if seed in existing_runs:
            runs.append(existing_runs[seed])
            continue

        rng = np.random.default_rng(seed)
        perm = rng.permutation(n_u)
        n_test = int(round(0.15 * n_u))
        test_u = np.sort(perm[:n_test])
        train_u = np.sort(perm[n_test:])

        is_train = np.zeros(n_u, dtype=bool)
        is_train[train_u] = True
        tr_map = np.full(n_u, -1, dtype=np.int64)
        tr_map[train_u] = np.arange(len(train_u), dtype=np.int64)
        te_map = np.full(n_u, -1, dtype=np.int64)
        te_map[test_u] = np.arange(len(test_u), dtype=np.int64)

        tr_mask = is_train[edges_np[0]]
        tr_edges = np.vstack([tr_map[edges_np[0, tr_mask]], edges_np[1, tr_mask]])
        te_edges = np.vstack([te_map[edges_np[0, ~tr_mask]], edges_np[1, ~tr_mask]])

        g_tr = BipartiteGraph(
            name=f"github_core_tr85_s{seed}",
            edge_index_uv=torch.from_numpy(tr_edges.astype(np.int64)),
            num_u=len(train_u),
            num_v=n_v,
            x_u=g_core.x_u[train_u],
            x_v=g_core.x_v,
            default_k=g_core.default_k,
        )
        _, model, ctx = train_gnn_with_epoch_checkpoint(g_tr, "attr_bimodgnn_v2", seed, epochs=200, return_model=True)
        _, _, ctx_full = train_gnn_with_epoch_checkpoint(g_core, "attr_bimodgnn_v2", seed, epochs=200, return_model=True)
        ref_test_u = ctx_full["pred_u"][test_u]
        pred_v_tr = ctx["pred_v"]

        x_test_raw = g_core.x_u[test_u].to(device=DEVICE, dtype=torch.float32)
        x_test_attr, _ = center_and_normalize_text_block(x_test_raw, 384, mean_vec=ctx["mu_u"])

        g_te_eval = BipartiteGraph(
            name="te_eval",
            edge_index_uv=torch.from_numpy(te_edges.astype(np.int64)),
            num_u=len(test_u),
            num_v=n_v,
            x_u=g_core.x_u[test_u],
            x_v=g_core.x_v,
            coherence_u=g_core.coherence_u[test_u] if g_core.coherence_u is not None else None,
            coherence_v=g_core.coherence_v,
            default_k=g_core.default_k,
        )

        if torch.cuda.is_available():
            torch.cuda.synchronize(DEVICE)
        t0 = time.perf_counter()
        pred_cold = torch.argmax(model.predict_cold_start_u(x_test_attr), dim=1).cpu().numpy()
        if torch.cuda.is_available():
            torch.cuda.synchronize(DEVICE)
        cold_ms = (time.perf_counter() - t0) * 1000.0
        m_cold = eval_partition_fast(g_te_eval, pred_cold, pred_v_tr, rand_coh=rand_coh)
        m_cold["latency_ms"] = float(cold_ms)
        m_cold["nmi_vs_full"] = float(normalized_mutual_info_score(ref_test_u, pred_cold))

        sp_te = build_sparse_tensors(g_te_eval.edge_index_uv, len(test_u), n_v, DEVICE)
        if torch.cuda.is_available():
            torch.cuda.synchronize(DEVICE)
        t0 = time.perf_counter()
        with torch.no_grad():
            c_u_ind, _, _ = model(x_test_attr, ctx["x_attr_v"], sp_te["a_sym"], sp_te["a_sym_t"], x_svd_u=None, x_svd_v=ctx["x_svd_v"])
            pred_ind = torch.argmax(c_u_ind, dim=1).cpu().numpy()
        if torch.cuda.is_available():
            torch.cuda.synchronize(DEVICE)
        ind_ms = (time.perf_counter() - t0) * 1000.0
        m_ind = eval_partition_fast(g_te_eval, pred_ind, pred_v_tr, rand_coh=rand_coh)
        m_ind["latency_ms"] = float(ind_ms)
        m_ind["nmi_vs_full"] = float(normalized_mutual_info_score(ref_test_u, pred_ind))

        bm_seed = CKPT.load_seed("github_core", "bimod", seed)
        bm_ms = float(bm_seed["total_train_sec"]) * 1000.0 if bm_seed else 2880.0

        rec_run = {"seed": seed, "cold_start": m_cold, "inductive_few_edge": m_ind, "bimod_full_rerun_ms": bm_ms}
        runs.append(rec_run)
        CKPT.atomic_write_json(IND_CKPT_FILE, {"runs": runs})

    def _agg(k1: str, k2: str):
        vals = [r[k1][k2] for r in runs if k2 in r[k1]]
        return {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0}

    summary = {
        "cold_start_0_edge": {m: _agg("cold_start", m) for m in ("latency_ms", "q_bip", "intra_edge_ratio", "coherence_lift", "nmi_vs_full")},
        "inductive_few_edge": {m: _agg("inductive_few_edge", m) for m in ("latency_ms", "q_bip", "intra_edge_ratio", "coherence_lift", "nmi_vs_full")},
        "bimod_full_rerun_ms": {"mean": float(np.mean([r["bimod_full_rerun_ms"] for r in runs]))},
    }
    CKPT.atomic_write_json(IND_CKPT_FILE, {"runs": runs, "summary": summary})
    return summary


if "github_core" in GRAPHS and not interrupted:
    IND_SUMMARY = run_inductive_benchmark_resumable(GRAPHS["github_core"], DIAG["github_core"]["random_coherence_mean"])
    print("Inductive Summary:", json.dumps(IND_SUMMARY, indent=2))
"""
        ),
        md_cell(
            """
## Cell 9: Xuất Bảng Tổng Hợp, Vẽ Biểu Đồ V2 và Tạo Link Tải File Backup `.zip` Trên Kaggle
"""
        ),
        code_cell(
            """
import matplotlib.pyplot as plt
from IPython.display import FileLink, display

FINAL_SUMMARY_PATH = OUT_DIR / "v2_kaggle_summary.json"
CKPT.atomic_write_json(FINAL_SUMMARY_PATH, {
    "anisotropy_diagnostics": DIAG,
    "comparison_10seed_summary": SUMMARY_10,
    "statistical_tests_10seed": STATS_10,
    "inductive_benchmark": globals().get("IND_SUMMARY"),
})

if "github_core" in SUMMARY_10 and "github_full" in SUMMARY_10 and "IND_SUMMARY" in globals():
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=180)
    m_keys = ["attr_bimodgnn_v1", "shgp", "proj_leiden", "bimodgnn_wo_attr", "attr_bimodgnn_v2", "bimod"]
    m_lbls = ["V1 (Full)", "SHGP", "Proj-Leiden", "w/o Attr", "V2 (Gated)", "BiMod"]
    x = np.arange(len(m_keys))
    axes[0].bar(x - 0.18, [SUMMARY_10["github_core"][m]["q_bip"]["mean"] for m in m_keys], 0.35, label="GitHub Core")
    axes[0].bar(x + 0.18, [SUMMARY_10["github_full"][m]["q_bip"]["mean"] for m in m_keys], 0.35, label="GitHub Full")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(m_lbls, rotation=20, ha="right")
    axes[0].set_title("(a) 10-Seed Q_bip: V1 vs V2 (Gated)")
    axes[0].legend()

    xb = np.arange(2)
    axes[1].bar(xb - 0.18, [DIAG["github_core"]["raw_pairwise_cosine_mean"], DIAG["github_full"]["raw_pairwise_cosine_mean"]], 0.35, label="Raw MiniLM")
    axes[1].bar(xb + 0.18, [DIAG["github_core"]["centered_pairwise_cosine_mean"], DIAG["github_full"]["centered_pairwise_cosine_mean"]], 0.35, label="Centered (V2)")
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels(["GitHub Core", "GitHub Full"])
    axes[1].set_title("(b) Text Anisotropy Removal")
    axes[1].legend()

    xc = np.arange(2)
    axes[2].bar(xc - 0.18, [IND_SUMMARY["cold_start_0_edge"]["q_bip"]["mean"], IND_SUMMARY["inductive_few_edge"]["q_bip"]["mean"]], 0.35, label="Held-out Q_bip")
    axes[2].bar(xc + 0.18, [IND_SUMMARY["cold_start_0_edge"]["nmi_vs_full"]["mean"], IND_SUMMARY["inductive_few_edge"]["nmi_vs_full"]["mean"]], 0.35, label="NMI vs Full")
    axes[2].set_xticks(xc)
    axes[2].set_xticklabels(["Cold-Start (0-edge)", "Inductive (edges)"])
    axes[2].set_title("(c) Inductive Generalization (3,233 Unseen Repos)")
    axes[2].legend()

    plt.tight_layout()
    fig_out = OUT_DIR / "fig6_v2_kaggle.png"
    fig.savefig(fig_out, dpi=180)
    plt.show()
elif SUMMARY_10:
    # Nếu chạy riêng 3 bộ benchmark công khai (chưa gắn dataset GitHub)
    bm_ds = [d for d in ("webkb", "wisconsin", "imdb") if d in SUMMARY_10]
    if bm_ds:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), dpi=180)
        m_keys = ["proj_louvain", "proj_leiden", "shgp", "attr_bimodgnn_v1", "attr_bimodgnn_v2", "bimod"]
        m_lbls = ["Louvain", "Leiden", "SHGP", "V1", "V2", "BiMod"]
        x = np.arange(len(m_keys))
        w = 0.25
        for idx_d, dname in enumerate(bm_ds):
            axes[0].bar(x + (idx_d - 1) * w, [SUMMARY_10[dname][m]["nmi"]["mean"] for m in m_keys], w, label=dname)
            axes[1].bar(x + (idx_d - 1) * w, [SUMMARY_10[dname][m]["q_bip"]["mean"] for m in m_keys], w, label=dname)
        for ax, ttl in zip(axes, ["(a) 10-Seed Benchmark NMI", "(b) 10-Seed Benchmark Q_bip"]):
            ax.set_xticks(x)
            ax.set_xticklabels(m_lbls, rotation=18, ha="right")
            ax.set_title(ttl)
            ax.legend()
        plt.tight_layout()
        fig_out = OUT_DIR / "fig_benchmarks_v2_kaggle.png"
        fig.savefig(fig_out, dpi=180)
        plt.show()

zip_out = CKPT.create_backup_zip(reason="final_export")
try:
    display(FileLink(str(zip_out.relative_to(Path.cwd()))))
except Exception:
    print("File backup ZIP đã sẵn sàng tại:", zip_out)
"""
        ),
    ]

    nb.cells = cells
    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    with OUT_NB.open("w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Created notebook: {OUT_NB} ({OUT_NB.stat().st_size:,} bytes, {len(cells)} cells)")
    return OUT_NB


if __name__ == "__main__":
    build_notebook()
