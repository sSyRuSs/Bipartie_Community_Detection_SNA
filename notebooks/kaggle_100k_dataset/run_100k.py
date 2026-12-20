from __future__ import annotations
# Cell 1: Cài đặt thư viện cần thiết trên Kaggle / Colab và kiểm tra GPU CUDA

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

import gc
import hashlib
import json
import math
import random
import shutil
import sqlite3
import time
import zipfile
from collections import Counter
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

SESSION_START_TIME = time.perf_counter()
MAX_SESSION_SECONDS = float(os.environ.get("MAX_SESSION_HOURS", "8.5")) * 3600.0
CHECKPOINT_EVERY_EPOCHS = int(os.environ.get("CHECKPOINT_EVERY_EPOCHS", "25"))

if RUNTIME == "kaggle":
    WORK_DIR = Path("/kaggle/working/attr_bimodgnn_100k")
elif RUNTIME == "colab":
    WORK_DIR = Path("/content/attr_bimodgnn_100k")
else:
    WORK_DIR = Path.cwd() / "experiments" / "kaggle_100k_run"

CKPT_DIR = WORK_DIR / "checkpoints"
SEED_CACHE_DIR = CKPT_DIR / "seed_cache"
EPOCH_CKPT_DIR = CKPT_DIR / "epoch_state"
GRAPH_CACHE_DIR = CKPT_DIR / "graph_cache"
OUT_DIR = WORK_DIR / "outputs_100k"
BACKUP_ZIP_PATH = (Path("/kaggle/working") if RUNTIME == "kaggle" else WORK_DIR) / "attr_bimodgnn_100k_backup.zip"

for d in (CKPT_DIR, SEED_CACHE_DIR, EPOCH_CKPT_DIR, GRAPH_CACHE_DIR, OUT_DIR):
    d.mkdir(parents=True, exist_ok=True)


def safe_replace(src: Path, dst: Path) -> None:
    for attempt in range(10):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == 9:
                shutil.copy2(src, dst)
                src.unlink(missing_ok=True)
                return
            time.sleep(0.25 * (attempt + 1))


class CheckpointManager:
    """Quản lý lưu/khôi phục checkpoint nguyên tử và nén ZIP backup cho Kaggle/Colab."""

    def __init__(self, ckpt_dir: Path, out_dir: Path, zip_path: Path) -> None:
        self.ckpt_dir = ckpt_dir
        self.out_dir = out_dir
        self.zip_path = zip_path
        self.progress_file = ckpt_dir / "progress_ledger.json"

    def auto_restore_from_inputs(self) -> int:
        import base64, zlib
        restored = 0
        # Khôi phục 65 tệp seed 42..46 đã chạy (nếu FORCE_RERUN_ALL_100K=False) để Kaggle chỉ cần chạy tiếp seeds 47..51 (đủ 10 seeds)!
        if BOOTSTRAP_100K_SEEDS_B64 and not FORCE_RERUN_ALL_100K:
            boot_dict = json.loads(zlib.decompress(base64.b64decode(BOOTSTRAP_100K_SEEDS_B64.encode("ascii"))).decode("utf-8"))
            for fname, rec in boot_dict.items():
                dst = SEED_CACHE_DIR / fname
                if not dst.exists():
                    self.atomic_write_json(dst, rec)
                    restored += 1

        search_roots = []
        if Path("/kaggle/input").exists():
            search_roots.append(Path("/kaggle/input"))
        drive_ckpt = Path("/content/drive/MyDrive/attr_bimodgnn_100k_checkpoints")
        if drive_ckpt.exists():
            search_roots.append(drive_ckpt)
        for cand in [Path.cwd(), Path.cwd().parent]:
            if (cand / "experiments" / "outputs_100k" / "seed_cache").exists():
                search_roots.append(cand / "experiments" / "outputs_100k")

        for root in search_roots:
            for zf_path in root.rglob("attr_bimodgnn_100k_backup.zip"):
                try:
                    with zipfile.ZipFile(zf_path, "r") as zf:
                        zf.extractall(WORK_DIR)
                    print(f"[Auto-Restore] Đã giải nén backup từ {zf_path}")
                except Exception as exc:
                    print(f"[Auto-Restore Warning] Không thể giải nén {zf_path}: {exc}")
            for f in root.rglob("*_seed*.json"):
                if f.parent.name == "seed_cache" and ("100k" in f.name or "inductive_100k" in f.name):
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
        safe_replace(tmp, path)

    @staticmethod
    def atomic_torch_save(path: Path, payload: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, tmp)
        safe_replace(tmp, path)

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
                    if f.is_file() and not f.name.endswith(".tmp") and f.parent.name != "graph_cache":
                        arc = f.relative_to(WORK_DIR)
                        zf.write(f, arcname=str(arc))
        safe_replace(tmp_zip, self.zip_path)
        sz_mb = self.zip_path.stat().st_size / (1024 ** 2)
        print(f"[Backup ZIP ({reason})] Đã lưu {self.zip_path} ({sz_mb:.2f} MB)")
        return self.zip_path

    def check_time_budget(self) -> bool:
        elapsed = time.perf_counter() - SESSION_START_TIME
        if elapsed >= MAX_SESSION_SECONDS:
            print(f"[Time Guard] Đã chạm ngưỡng thời gian phiên ({elapsed/3600:.2f}h). Đóng gói backup an toàn...")
            self.create_backup_zip(reason="time_budget_guard")
            return True
        return False


# Đặt FORCE_RERUN_ALL_100K = True nếu muốn Kaggle chạy lại từ đầu cả seeds 42..46; để False (mặc định) để tự động nạp sẵn seeds 42..46 và chạy tiếp seeds 47..51 (đủ 10 seeds)!
FORCE_RERUN_ALL_100K = os.environ.get("FORCE_RERUN_ALL_100K", "0") == "1"
BOOTSTRAP_100K_SEEDS_B64 = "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"

CKPT = CheckpointManager(CKPT_DIR, OUT_DIR, BACKUP_ZIP_PATH)
CKPT.auto_restore_from_inputs()
print("Cached 100K seed results hiện có:", len(list(SEED_CACHE_DIR.glob("*.json"))))

from scipy import sparse
from scipy.sparse import csgraph
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler

EMBEDDED_100K_XZ_B64 = ""


@dataclass
class BipartiteGraph100K:
    name: str
    edge_index_uv: torch.Tensor
    num_u: int
    num_v: int
    x_u: torch.Tensor
    x_v: torch.Tensor
    coherence_u: Optional[torch.Tensor] = None
    coherence_v: Optional[torch.Tensor] = None
    seed_topic_y_u: Optional[torch.Tensor] = None
    default_k: int = 16
    metadata: Optional[dict[str, Any]] = None


TOP_20_LANGUAGES = (
    "Python", "TypeScript", "Jupyter Notebook", "JavaScript", "Go",
    "Dart", "C++", "Java", "Vue", "HTML",
    "Rust", "Shell", "C#", "C", "PHP",
    "Kotlin", "HCL", "CSS", "Swift", "R",
)


def _dict_to_100k_graph(name: str, d: dict[str, Any]) -> BipartiteGraph100K:
    meta = d.get("metadata") or {}
    return BipartiteGraph100K(
        name=name,
        edge_index_uv=d["edge_index_uv"],
        num_u=int(d["num_u"]),
        num_v=int(d["num_v"]),
        x_u=d["x_u"],
        x_v=d["x_v"],
        coherence_u=d.get("coherence_u"),
        coherence_v=d.get("coherence_v"),
        seed_topic_y_u=meta.get("seed_topic_y_u"),
        default_k=int(d.get("num_classes") or meta.get("default_k") or 16),
        metadata=meta,
    )


def find_or_build_100k_graphs() -> dict[str, BipartiteGraph100K]:
    search_dirs = [GRAPH_CACHE_DIR]
    for cand in [Path.cwd(), Path.cwd().parent]:
        if (cand / "data" / "cache").exists():
            search_dirs.append(cand / "data" / "cache")
    if Path("/kaggle/input").exists():
        search_dirs.append(Path("/kaggle/input"))

    def _find_pt(ds_name: str) -> Optional[BipartiteGraph100K]:
        for sdir in search_dirs:
            direct = sdir / f"{ds_name}.pt"
            if direct.exists():
                raw = torch.load(direct, map_location="cpu", weights_only=False)
                if isinstance(raw, dict) and "edge_index_uv" in raw:
                    return _dict_to_100k_graph(ds_name, raw)
            if sdir == Path("/kaggle/input"):
                for match in sdir.rglob(f"{ds_name}.pt"):
                    raw = torch.load(match, map_location="cpu", weights_only=False)
                    if isinstance(raw, dict) and "edge_index_uv" in raw:
                        return _dict_to_100k_graph(ds_name, raw)
        return None

    graphs: dict[str, BipartiteGraph100K] = {}
    for name in ("github_100k_core", "github_100k_full"):
        g = _find_pt(name)
        if g is not None:
            graphs[name] = g

    if len(graphs) == 2:
        return graphs

    # Tìm github.db, github_100k_compact.json.xz hoặc giải nén từ payload LZMA nhúng sẵn (0-upload!)
    db_path: Optional[Path] = None
    compact_xz_path: Optional[Path] = None
    scan_roots = [Path("/kaggle/input"), Path("/content"), Path.cwd(), Path.cwd().parent]
    for root in scan_roots:
        if not root.exists():
            continue
        for p in root.rglob("github.db"):
            db_path = p
            break
        if db_path is not None:
            break
        for p_xz in root.rglob("github_100k_compact.json.xz"):
            compact_xz_path = p_xz
            break
        if compact_xz_path is not None:
            break
        for zf_p in root.rglob("*100k*input*.zip"):
            extract_db = GRAPH_CACHE_DIR / "github.db"
            if not extract_db.exists():
                with zipfile.ZipFile(zf_p, "r") as zf:
                    zf.extract("github.db", GRAPH_CACHE_DIR)
            db_path = extract_db
            break
        if db_path is not None:
            break

    t0 = time.perf_counter()
    repos = []
    topic_counter: Counter[str] = Counter()

    if db_path is not None and db_path.exists():
        print(f"Building 100K GitHub graphs directly from SQLite database: {db_path} ...")
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        rows = con.execute(
            """
            SELECT repo_id, full_name, description, language, stars, forks, topics_json, search_topic
            FROM repositories
            WHERE topics_json IS NOT NULL AND topics_json != '' AND topics_json != '[]'
            ORDER BY repo_id ASC
            """
        ).fetchall()
        con.close()
        for rid, fname, desc, lang, stars, forks, t_json, s_topic in rows:
            try:
                t_list = [str(t).strip() for t in json.loads(t_json) if str(t).strip() and str(t).strip() != "python"]
            except Exception:
                continue
            if not t_list:
                continue
            t_uniq = sorted(set(t_list))
            topic_counter.update(t_uniq)
            repos.append({
                "repo_id": int(rid),
                "full_name": str(fname or ""),
                "description": str(desc or ""),
                "language": str(lang or "Unknown") if str(lang or "").strip() else "Unknown",
                "stars": float(stars or 0),
                "forks": float(forks or 0),
                "topics": t_uniq,
                "search_topic": str(s_topic or "unknown"),
            })
    else:
        import base64, lzma
        if compact_xz_path is not None and compact_xz_path.exists():
            print(f"Loading 100,024 repos from {compact_xz_path} ...")
            xz_raw = compact_xz_path.read_bytes()
        elif "EMBEDDED_100K_XZ_B64" in globals() and EMBEDDED_100K_XZ_B64:
            print("Unpacking 100,024 repos from embedded LZMA payload (Zero-Upload Kaggle Cloud Mode) ...")
            xz_raw = base64.b64decode(EMBEDDED_100K_XZ_B64.encode("ascii"))
        else:
            raise FileNotFoundError("Không tìm thấy dữ liệu 100K (github.db / github_100k_compact.json.xz)!")
        compact_rows = json.loads(lzma.decompress(xz_raw).decode("utf-8"))
        del xz_raw
        gc.collect()
        for idx_r, item in enumerate(compact_rows):
            short_name, desc, lang, stars, forks, t_uniq, s_topic = item
            topic_counter.update(t_uniq)
            repos.append({
                "repo_id": idx_r,
                "full_name": short_name,
                "description": desc,
                "language": lang,
                "stars": float(stars),
                "forks": float(forks),
                "topics": t_uniq,
                "search_topic": s_topic,
            })
        del compact_rows
        gc.collect()

    all_topics_sorted = sorted(topic_counter.keys())
    print(f"Active repos: {len(repos):,} | Unique non-python topics: {len(all_topics_sorted):,}")

    from sentence_transformers import SentenceTransformer

    repo_texts = [
        f"{r['full_name'].split('/')[-1] if '/' in r['full_name'] else r['full_name']}: {r['description']}".strip()
        for r in repos
    ]
    topic_texts = [f"topic: {t}" for t in all_topics_sorted]

    def _enc_fp16(model_name: str) -> tuple[np.ndarray, np.ndarray]:
        t_m = time.perf_counter()
        enc = SentenceTransformer(model_name, device=str(DEVICE))
        if DEVICE.type == "cuda":
            enc.half()
        with torch.inference_mode():
            u_emb = enc.encode(repo_texts, batch_size=512, show_progress_bar=True, convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)
            v_emb = enc.encode(topic_texts, batch_size=1024, show_progress_bar=True, convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)
        del enc
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()
        print(f"  Encoded {model_name} in {time.perf_counter() - t_m:.1f}s")
        return u_emb, v_emb

    u_minilm_all, v_minilm_all = _enc_fp16("sentence-transformers/all-MiniLM-L6-v2")
    u_bge_all, v_bge_all = _enc_fp16("BAAI/bge-small-en-v1.5")

    lang_to_idx = {lg: i for i, lg in enumerate(TOP_20_LANGUAGES)}
    lang_oh_all = np.zeros((len(repos), 22), dtype=np.float32)
    for i, r in enumerate(repos):
        lg = r["language"]
        if lg == "Unknown":
            lang_oh_all[i, 20] = 1.0
        elif lg in lang_to_idx:
            lang_oh_all[i, lang_to_idx[lg]] = 1.0
        else:
            lang_oh_all[i, 21] = 1.0

    stars_all = np.array([r["stars"] for r in repos], dtype=np.float32)
    forks_all = np.array([r["forks"] for r in repos], dtype=np.float32)
    uniq_seed_topics, seed_topic_ids_all = np.unique([r["search_topic"] for r in repos], return_inverse=True)
    topic_global_idx = {t: i for i, t in enumerate(all_topics_sorted)}

    for variant_name, min_deg in [("github_100k_core", 5), ("github_100k_full", 1)]:
        keep_topics = [t for t in all_topics_sorted if topic_counter[t] >= min_deg]
        keep_set = set(keep_topics)
        v_pre_map = {t: idx for idx, t in enumerate(keep_topics)}
        v_global_indices = np.array([topic_global_idx[t] for t in keep_topics], dtype=np.int64)

        u_rows, v_cols = [], []
        for u_i, r in enumerate(repos):
            for t in r["topics"]:
                if t in keep_set:
                    u_rows.append(u_i)
                    v_cols.append(v_pre_map[t])

        u_pre = np.array(u_rows, dtype=np.int64)
        v_pre = np.array(v_cols, dtype=np.int64)
        n_u_pre, n_v_pre = len(repos), len(keep_topics)

        adj_pre = sparse.csr_matrix((np.ones(len(u_pre), dtype=np.int8), (u_pre, v_pre)), shape=(n_u_pre, n_v_pre))
        adj_pre.sum_duplicates()
        adj_pre.data[:] = 1

        full_adj = sparse.bmat(
            [[sparse.csr_matrix((n_u_pre, n_u_pre), dtype=np.int8), adj_pre],
             [adj_pre.T, sparse.csr_matrix((n_v_pre, n_v_pre), dtype=np.int8)]],
            format="csr",
        )
        _, comp_labels = csgraph.connected_components(full_adj, directed=False)
        c_ids, c_cnts = np.unique(comp_labels, return_counts=True)
        lcc_id = int(c_ids[max(range(len(c_ids)), key=lambda i: (int(c_cnts[i]), -int(c_ids[i])))])

        u_keep = np.flatnonzero(comp_labels[:n_u_pre] == lcc_id)
        v_keep = np.flatnonzero(comp_labels[n_u_pre:] == lcc_id)
        u_remap = np.full(n_u_pre, -1, dtype=np.int64)
        u_remap[u_keep] = np.arange(len(u_keep), dtype=np.int64)
        v_remap = np.full(n_v_pre, -1, dtype=np.int64)
        v_remap[v_keep] = np.arange(len(v_keep), dtype=np.int64)

        coo = adj_pre.tocoo()
        emask = (u_remap[coo.row] >= 0) & (v_remap[coo.col] >= 0)
        u_lcc, v_lcc = u_remap[coo.row[emask]], v_remap[coo.col[emask]]
        order = np.lexsort((v_lcc, u_lcc))
        u_lcc, v_lcc = u_lcc[order], v_lcc[order]
        edge_index_uv = torch.from_numpy(np.vstack([u_lcc, v_lcc]).astype(np.int64))

        deg_u = np.bincount(u_lcc, minlength=len(u_keep)).astype(np.float32)
        deg_v = np.bincount(v_lcc, minlength=len(v_keep)).astype(np.float32)

        num_u_cols = StandardScaler().fit_transform(
            np.column_stack([np.log1p(stars_all[u_keep]), np.log1p(forks_all[u_keep]), np.log1p(deg_u)])
        ).astype(np.float32)
        xu = torch.from_numpy(np.hstack([u_minilm_all[u_keep], lang_oh_all[u_keep], num_u_cols]))

        v_glob_keep = v_global_indices[v_keep]
        num_v_col = StandardScaler().fit_transform(np.log1p(deg_v).reshape(-1, 1)).astype(np.float32)
        xv = torch.from_numpy(np.hstack([v_minilm_all[v_glob_keep], num_v_col]))

        coh_u = torch.from_numpy(u_bge_all[u_keep])
        coh_v = torch.from_numpy(v_bge_all[v_glob_keep])
        seed_y_u = torch.from_numpy(seed_topic_ids_all[u_keep].astype(np.int64))

        adj_lcc = sparse.csr_matrix((np.ones(len(u_lcc), dtype=np.float32), (u_lcc, v_lcc)), shape=(len(u_keep), len(v_keep)))
        uu_proj = adj_lcc @ adj_lcc.T
        uu_edges_undirected = int((uu_proj.nnz - len(u_keep)) // 2)
        del uu_proj
        gc.collect()

        raw_dict = {
            "name": variant_name,
            "num_u": int(len(u_keep)),
            "num_v": int(len(v_keep)),
            "edge_index_uv": edge_index_uv,
            "x_u": xu,
            "x_v": xv,
            "y_u": None,
            "num_classes": 16,
            "coherence_u": coh_u,
            "coherence_v": coh_v,
            "metadata": {
                "min_topic_deg": min_deg,
                "default_k": 16,
                "seed_topic_names": [str(s) for s in uniq_seed_topics],
                "seed_topic_y_u": seed_y_u,
                "projected_uu_undirected_edges": uu_edges_undirected,
                "projection_edge_blowup_factor": round(float(uu_edges_undirected) / max(1.0, float(len(u_lcc))), 2),
            },
        }
        CKPT.atomic_torch_save(GRAPH_CACHE_DIR / f"{variant_name}.pt", raw_dict)
        graphs[variant_name] = _dict_to_100k_graph(variant_name, raw_dict)
        print(
            f"Built & cached {variant_name}: U={len(u_keep):,}, V={len(v_keep):,}, E={len(u_lcc):,} | "
            f"Projected U-U edges={uu_edges_undirected:,} ({raw_dict['metadata']['projection_edge_blowup_factor']}x blowup!)"
        )

    print(f"100K Graph Preparation finished in {time.perf_counter() - t0:.1f}s")
    return graphs


GRAPHS_100K = find_or_build_100k_graphs()
for k_g, v_g in GRAPHS_100K.items():
    meta = v_g.metadata or {}
    print(
        f"Loaded {k_g:16s}: U={v_g.num_u:7,d}, V={v_g.num_v:6,d}, E={v_g.edge_index_uv.shape[1]:7,d} | "
        f"Proj U-U Edges={meta.get('projected_uu_undirected_edges', 0):13,d} ({meta.get('projection_edge_blowup_factor', 0)}x)"
    )

import igraph as ig
import leidenalg as la
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from scipy.stats import ttest_rel, wilcoxon
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, f1_score, normalized_mutual_info_score


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_svd_features_np(adj: sparse.csr_matrix, n_components: int = 128, seed: int = 42) -> tuple[torch.Tensor, torch.Tensor]:
    max_c = max(1, min(int(n_components), min(adj.shape) - 1))
    su = TruncatedSVD(n_components=max_c, random_state=int(seed)).fit_transform(adj)
    sv = TruncatedSVD(n_components=max_c, random_state=int(seed)).fit_transform(adj.T.tocsr())
    xu = StandardScaler().fit_transform(su).astype(np.float32)
    xv = StandardScaler().fit_transform(sv).astype(np.float32)
    return torch.from_numpy(xu), torch.from_numpy(xv)


def get_cached_svd_100k(g: BipartiteGraph100K) -> tuple[torch.Tensor, torch.Tensor]:
    for sdir in [GRAPH_CACHE_DIR, Path("/kaggle/input"), Path.cwd() / "data" / "cache", Path.cwd().parent / "data" / "cache"]:
        if not sdir.exists():
            continue
        direct = sdir / f"{g.name}_svd128.pt"
        if direct.exists():
            return torch.load(direct, map_location="cpu", weights_only=False)
        if sdir == Path("/kaggle/input"):
            for m in sdir.rglob(f"{g.name}_svd128.pt"):
                return torch.load(m, map_location="cpu", weights_only=False)
    print(f"  Computing 1-time TruncatedSVD(128) for {g.name} ...")
    e = g.edge_index_uv.numpy()
    adj = sparse.csr_matrix((np.ones(e.shape[1], dtype=np.float64), (e[0], e[1])), shape=(g.num_u, g.num_v))
    adj.sum_duplicates()
    adj.data.fill(1.0)
    svd_pair = compute_svd_features_np(adj, 128, seed=42)
    CKPT.atomic_torch_save(GRAPH_CACHE_DIR / f"{g.name}_svd128.pt", svd_pair)
    return svd_pair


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

def eval_100k_partition_fast(g: BipartiteGraph100K, pred_u: np.ndarray, pred_v: np.ndarray, rand_coh: Optional[float] = None) -> dict[str, float]:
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

    if g.seed_topic_y_u is not None:
        yt = g.seed_topic_y_u.numpy()
        yp = pred_u
        out["seed_topic_nmi"] = float(normalized_mutual_info_score(yt, yp))
        out["seed_topic_ari"] = float(adjusted_rand_score(yt, yp))
        u_t, t_inv = np.unique(yt, return_inverse=True)
        u_p, p_inv = np.unique(yp, return_inverse=True)
        cm = np.zeros((len(u_p), len(u_t)), dtype=np.int64)
        np.add.at(cm, (p_inv, t_inv), 1)
        r_ind, c_ind = linear_sum_assignment(-cm)
        p_to_t = np.full(len(u_p), u_t[0], dtype=np.int64)
        for r_i, c_i in zip(r_ind, c_ind):
            p_to_t[r_i] = u_t[c_i]
        out["seed_topic_f1"] = float(f1_score(yt, p_to_t[p_inv], average="macro", zero_division=0))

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


def train_100k_gnn_with_checkpoint(
    g: BipartiteGraph100K,
    variant: str,
    seed: int,
    *,
    epochs: int = 200,
    rand_coh: Optional[float] = None,
    return_model: bool = False,
):
    set_all_seeds(seed)
    sp = build_sparse_tensors(g.edge_index_uv, g.num_u, g.num_v, DEVICE)
    svd_u_cpu, svd_v_cpu = get_cached_svd_100k(g)
    raw_xu = g.x_u.to(device=DEVICE, dtype=torch.float32)
    raw_xv = g.x_v.to(device=DEVICE, dtype=torch.float32)

    if variant == "attr_bimodgnn_v2":
        x_attr_u, mu_u = center_and_normalize_text_block(raw_xu, 384)
        x_attr_v, mu_v = center_and_normalize_text_block(raw_xv, 384)
        x_svd_u = svd_u_cpu.to(device=DEVICE, dtype=torch.float32)
        x_svd_v = svd_v_cpu.to(device=DEVICE, dtype=torch.float32)
        use_gated, scale_inv, warmup_ep = True, True, 40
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
    start_ep, elapsed_prev = 0, 0.0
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

    rec = eval_100k_partition_fast(g, pu, pv, rand_coh=rand_coh)
    rec.update(eval_g)
    rec["seed"] = int(seed)
    rec["peak_vram_mb"] = peak_vram
    rec["total_train_sec"] = float(total_sec)
    if return_model:
        return rec, model, {"mu_u": mu_u, "x_attr_v": x_attr_v, "x_svd_v": x_svd_v, "pred_u": pu, "pred_v": pv}
    return rec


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


_SHGP_100K_CACHE: dict[str, tuple[np.ndarray, np.ndarray, int]] = {}


def _shgp_100k_pseudo_labels(g: BipartiteGraph100K, seed: int) -> tuple[np.ndarray, np.ndarray, int]:
    key = f"{g.name}_{seed}"
    if key in _SHGP_100K_CACHE:
        return _SHGP_100K_CACHE[key]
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
    _SHGP_100K_CACHE[key] = res
    return res


def run_100k_baseline_method(g: BipartiteGraph100K, method: str, seed: int, rand_coh: Optional[float] = None) -> dict[str, Any]:
    set_all_seeds(seed)
    t0 = time.perf_counter()
    e = g.edge_index_uv.numpy()
    adj = sparse.csr_matrix((np.ones(e.shape[1], dtype=np.float64), (e[0], e[1])), shape=(g.num_u, g.num_v))
    adj.sum_duplicates()
    adj.data.fill(1.0)
    k_c = g.default_k

    if method == "bimod":
        m_f = float(adj.nnz)
        du = np.asarray(adj.sum(axis=1)).reshape(-1)
        dv = np.asarray(adj.sum(axis=0)).reshape(-1)
        su_t, sv_t = get_cached_svd_100k(g)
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
    elif method == "spectral_coclus":
        du_inv = 1.0 / np.sqrt(np.maximum(np.asarray(adj.sum(axis=1)).reshape(-1), 1.0))
        dv_inv = 1.0 / np.sqrt(np.maximum(np.asarray(adj.sum(axis=0)).reshape(-1), 1.0))
        an = sparse.diags(du_inv) @ adj @ sparse.diags(dv_inv)
        n_comp = max(2, int(np.ceil(np.log2(k_c))) + 1)
        svd = TruncatedSVD(n_components=min(n_comp, min(an.shape) - 1), random_state=seed)
        u_vecs = svd.fit_transform(an)
        v_vecs = an.T @ (u_vecs / np.maximum(svd.singular_values_, 1e-12))
        z_u = du_inv[:, None] * u_vecs[:, 1:]
        z_v = dv_inv[:, None] * v_vecs[:, 1:]
        z_all = StandardScaler().fit_transform(np.vstack([z_u, z_v]))
        lbls = KMeans(n_clusters=k_c, n_init=10, random_state=seed).fit_predict(z_all).astype(np.int64)
        pu, pv = lbls[:g.num_u], lbls[g.num_u:]
        vram = 0.0
    elif method == "shgp":
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(DEVICE)
        yu0, yv0, kp = _shgp_100k_pseudo_labels(g, seed)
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
        pu_r = KMeans(n_clusters=k_c, n_init=10, random_state=seed).fit_predict(zu)
        pv_r = KMeans(n_clusters=k_c, n_init=10, random_state=seed).fit_predict(zv)
        pu, pv = align_v_to_u_np(adj, pu_r, pv_r)
    else:
        raise ValueError(method)

    elapsed = time.perf_counter() - t0
    rec = eval_100k_partition_fast(g, pu, pv, rand_coh=rand_coh)
    rec["seed"] = int(seed)
    rec["peak_vram_mb"] = vram
    rec["total_train_sec"] = float(elapsed)
    return rec

# Mặc định chạy đủ 10 seeds (42..51) trên Kaggle Tesla T4 (hoặc đặt NUM_SEEDS_100K=5 trong env nếu muốn chạy nhanh 5 seeds)
N_SEEDS_100K = int(os.environ.get("NUM_SEEDS_100K", "10"))
SEEDS_TO_RUN = list(range(42, 42 + N_SEEDS_100K))
METHODS_100K = [
    "attr_bimodgnn_v2",
    "attr_bimodgnn_v1",
    "bimodgnn_wo_attr",
    "bimod",
    "spectral_coclus",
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


def measure_100k_diagnostics(graphs: dict[str, BipartiteGraph100K]) -> dict[str, Any]:
    diag_file = CKPT_DIR / "diagnostics_100k.json"
    if diag_file.exists():
        return json.loads(diag_file.read_text(encoding="utf-8"))
    rng = np.random.default_rng(42)
    diag: dict[str, Any] = {}
    for name, g in graphs.items():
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
        for s in [42, 43, 44, 45, 46]:
            r = np.random.default_rng(s)
            pu_r = r.integers(0, g.default_k, size=g.num_u)
            pv_r = r.integers(0, g.default_k, size=g.num_v)
            rand_cohs.append(eval_100k_partition_fast(g, pu_r, pv_r)["semantic_coherence"])
        meta = g.metadata or {}
        diag[name] = {
            "num_u": g.num_u,
            "num_v": g.num_v,
            "bipartite_edges": int(g.edge_index_uv.shape[1]),
            "projected_uu_undirected_edges": int(meta.get("projected_uu_undirected_edges", 0)),
            "projection_edge_blowup_factor": float(meta.get("projection_edge_blowup_factor", 0.0)),
            "raw_pairwise_cosine_mean": raw_cos,
            "centered_pairwise_cosine_mean": cen_cos,
            "random_coherence_mean": float(np.mean(rand_cohs)),
        }
    CKPT.atomic_write_json(diag_file, diag)
    return diag


DIAG_100K = measure_100k_diagnostics(GRAPHS_100K)
print("100K Clique Explosion & Anisotropy Diagnostics:", json.dumps(DIAG_100K, indent=2))

ALL_RAW_100K: dict[str, dict[str, list[dict[str, Any]]]] = {}
SUMMARY_100K: dict[str, Any] = {}
STATS_100K: dict[str, Any] = {}
interrupted = False

try:
    for ds_name, g in GRAPHS_100K.items():
        print(f"\n=== [100K Dataset: {ds_name} (U={g.num_u:,}, V={g.num_v:,}, E={g.edge_index_uv.shape[1]:,}, K={g.default_k})] ===")
        rand_coh = DIAG_100K[ds_name]["random_coherence_mean"]
        ALL_RAW_100K[ds_name] = {m: [] for m in METHODS_100K}

        for m_key in METHODS_100K:
            ran_new = False
            for seed in SEEDS_TO_RUN:
                cached = CKPT.load_seed(ds_name, m_key, seed)
                if cached is not None:
                    if "semantic_coherence" in cached and "coherence_lift" not in cached:
                        cached["coherence_lift"] = float(cached["semantic_coherence"] - rand_coh)
                    ALL_RAW_100K[ds_name][m_key].append(cached)
                    continue

                if m_key in ("attr_bimodgnn_v2", "attr_bimodgnn_v1", "bimodgnn_wo_attr"):
                    rec = train_100k_gnn_with_checkpoint(g, m_key, seed, epochs=200, rand_coh=rand_coh)
                else:
                    rec = run_100k_baseline_method(g, m_key, seed, rand_coh=rand_coh)

                CKPT.save_seed(ds_name, m_key, seed, rec)
                ALL_RAW_100K[ds_name][m_key].append(rec)
                ran_new = True

                if CKPT.check_time_budget():
                    interrupted = True
                    break

            if ran_new:
                CKPT.create_backup_zip(reason=f"{ds_name}_{m_key}")
            if interrupted:
                break

        _SHGP_100K_CACHE.clear()
        gc.collect()
        if interrupted:
            break

        SUMMARY_100K[ds_name] = {}
        for m in METHODS_100K:
            rows = ALL_RAW_100K[ds_name][m]
            msum = {}
            for km in ("q_bip", "intra_edge_ratio", "conductance", "semantic_coherence", "coherence_lift", "seed_topic_nmi", "seed_topic_f1", "peak_vram_mb", "total_train_sec", "mean_gate_u"):
                vals = [r[km] for r in rows if km in r]
                if vals:
                    msum[km] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0}
            SUMMARY_100K[ds_name][m] = msum
            print(
                f"  {m:18s} | Q_bip={msum['q_bip']['mean']:.4f} ± {msum['q_bip']['std']:.4f} | "
                f"Coh={msum['semantic_coherence']['mean']:.4f} (Lift=+{msum['coherence_lift']['mean']:.4f}) | "
                f"SeedNMI={msum['seed_topic_nmi']['mean']:.4f} | VRAM={msum['peak_vram_mb']['mean']:.1f}MB | "
                f"Time={msum['total_train_sec']['mean']:.1f}s"
            )

        STATS_100K[ds_name] = {}
        baselines = [m for m in METHODS_100K if m != "attr_bimodgnn_v2"]
        a_vals = np.array([r["q_bip"] for r in ALL_RAW_100K[ds_name]["attr_bimodgnn_v2"]], dtype=np.float64)
        t_p, w_p, entries = [], [], []
        for b in baselines:
            b_vals = np.array([r["q_bip"] for r in ALL_RAW_100K[ds_name][b]], dtype=np.float64)
            diff = a_vals - b_vals
            if np.allclose(diff, 0.0):
                pt, pw, ts = 1.0, 1.0, 0.0
            else:
                tr = ttest_rel(a_vals, b_vals)
                ts, pt = float(tr.statistic), float(tr.pvalue)
                pw = float(wilcoxon(diff, alternative="two-sided", zero_method="wilcox").pvalue) if len(diff) >= 5 else pt
            t_p.append(pt)
            w_p.append(pw)
            entries.append((b, float(np.mean(diff)), ts, pt, pw))
        t_holm, w_holm = holm_bonferroni(t_p), holm_bonferroni(w_p)
        STATS_100K[ds_name] = {
            b: {"mean_diff": md, "t_stat": ts, "p_ttest": pt, "p_ttest_holm": pth, "p_wilcoxon": pw, "p_wilcoxon_holm": pwh}
            for (b, md, ts, pt, pw), pth, pwh in zip(entries, t_holm, w_holm)
        }
        CKPT.create_backup_zip(reason=f"completed_{ds_name}")

except KeyboardInterrupt:
    print("\n[KeyboardInterrupt] Tạm dừng! Đang đóng gói backup an toàn...")
    CKPT.create_backup_zip(reason="keyboard_interrupt")

def run_100k_inductive_resumable(g_core: BipartiteGraph100K, rand_coh: float) -> dict[str, Any]:
    n_u, n_v = g_core.num_u, g_core.num_v
    edges_np = g_core.edge_index_uv.numpy()
    runs = []

    for seed in [42, 43, 44, 45, 46]:
        ind_file = SEED_CACHE_DIR / f"inductive_100k_seed{seed}.json"
        if ind_file.exists():
            runs.append(json.loads(ind_file.read_text(encoding="utf-8")))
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

        g_tr = BipartiteGraph100K(
            name=f"github_100k_core_tr85_s{seed}",
            edge_index_uv=torch.from_numpy(tr_edges.astype(np.int64)),
            num_u=len(train_u),
            num_v=n_v,
            x_u=g_core.x_u[train_u],
            x_v=g_core.x_v,
            default_k=g_core.default_k,
        )
        _, model, ctx = train_100k_gnn_with_checkpoint(g_tr, "attr_bimodgnn_v2", seed, epochs=200, return_model=True)
        _, _, ctx_full = train_100k_gnn_with_checkpoint(g_core, "attr_bimodgnn_v2", seed, epochs=200, return_model=True)
        ref_test_u = ctx_full["pred_u"][test_u]
        pred_v_tr = ctx["pred_v"]

        x_test_raw = g_core.x_u[test_u].to(device=DEVICE, dtype=torch.float32)
        x_test_attr, _ = center_and_normalize_text_block(x_test_raw, 384, mean_vec=ctx["mu_u"])

        g_te_eval = BipartiteGraph100K(
            name="te_100k_eval",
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
        m_cold = eval_100k_partition_fast(g_te_eval, pred_cold, pred_v_tr, rand_coh=rand_coh)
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
        m_ind = eval_100k_partition_fast(g_te_eval, pred_ind, pred_v_tr, rand_coh=rand_coh)
        m_ind["latency_ms"] = float(ind_ms)
        m_ind["nmi_vs_full"] = float(normalized_mutual_info_score(ref_test_u, pred_ind))

        bm_seed = CKPT.load_seed("github_100k_core", "bimod", seed)
        bm_ms = float(bm_seed["total_train_sec"]) * 1000.0 if bm_seed else 25000.0

        rec_run = {
            "seed": seed,
            "n_test_repos": int(len(test_u)),
            "n_test_edges": int(te_edges.shape[1]),
            "cold_start": m_cold,
            "inductive_few_edge": m_ind,
            "bimod_full_rerun_ms": bm_ms,
        }
        CKPT.atomic_write_json(ind_file, rec_run)
        runs.append(rec_run)
        CKPT.create_backup_zip(reason=f"inductive_100k_seed{seed}")

    def _agg(k1: str, k2: str):
        vals = [r[k1][k2] for r in runs if k2 in r[k1]]
        return {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0}

    summary = {
        "n_test_repos": runs[0]["n_test_repos"],
        "cold_start_0_edge": {m: _agg("cold_start", m) for m in ("latency_ms", "q_bip", "intra_edge_ratio", "coherence_lift", "nmi_vs_full")},
        "inductive_few_edge": {m: _agg("inductive_few_edge", m) for m in ("latency_ms", "q_bip", "intra_edge_ratio", "coherence_lift", "nmi_vs_full")},
        "bimod_full_rerun_ms": {"mean": float(np.mean([r["bimod_full_rerun_ms"] for r in runs]))},
    }
    return summary


if "github_100k_core" in GRAPHS_100K and not interrupted:
    IND_100K_SUMMARY = run_100k_inductive_resumable(GRAPHS_100K["github_100k_core"], DIAG_100K["github_100k_core"]["random_coherence_mean"])
    print("100K Inductive Summary (15,004 Unseen Repos):", json.dumps(IND_100K_SUMMARY, indent=2))

import matplotlib.pyplot as plt
from IPython.display import FileLink, display

FINAL_100K_JSON = OUT_DIR / "v2_100k_kaggle_summary.json"
CKPT.atomic_write_json(FINAL_100K_JSON, {
    "seeds": SEEDS_TO_RUN,
    "diagnostics_100k": DIAG_100K,
    "comparison_100k_summary": SUMMARY_100K,
    "statistical_tests_100k": STATS_100K,
    "inductive_100k_benchmark": globals().get("IND_100K_SUMMARY"),
})

if "github_100k_core" in SUMMARY_100K and "github_100k_full" in SUMMARY_100K and "IND_100K_SUMMARY" in globals():
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=200)
    m_keys = ["attr_bimodgnn_v1", "shgp", "spectral_coclus", "bimodgnn_wo_attr", "attr_bimodgnn_v2", "bimod"]
    m_lbls = ["V1 (Full)", "SHGP", "Spectral", "w/o Attr", "V2 (Gated)", "BiMod"]
    x = np.arange(len(m_keys))
    axes[0].bar(x - 0.18, [SUMMARY_100K["github_100k_core"][m]["q_bip"]["mean"] for m in m_keys], 0.35, label="100K Core (679K edges)")
    axes[0].bar(x + 0.18, [SUMMARY_100K["github_100k_full"][m]["q_bip"]["mean"] for m in m_keys], 0.35, label="100K Full (798K edges)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(m_lbls, rotation=20, ha="right")
    axes[0].set_title("(a) 100K GitHub Q_bip (100,024 Repos)")
    axes[0].legend()

    xb = np.arange(2)
    bip_e = [DIAG_100K["github_100k_core"]["bipartite_edges"] / 1e6, DIAG_100K["github_100k_full"]["bipartite_edges"] / 1e6]
    prj_e = [DIAG_100K["github_100k_core"]["projected_uu_undirected_edges"] / 1e6, DIAG_100K["github_100k_full"]["projected_uu_undirected_edges"] / 1e6]
    axes[1].bar(xb - 0.18, bip_e, 0.35, label="Bipartite Edges |E| (M)")
    axes[1].bar(xb + 0.18, prj_e, 0.35, label="Projected U-U Edges (M)")
    axes[1].set_yscale("log")
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels(["100K Core", "100K Full"])
    axes[1].set_title("(b) 1.055 Billion Projected Edges Blowup")
    axes[1].legend()

    xc = np.arange(2)
    axes[2].bar(xc - 0.18, [IND_100K_SUMMARY["cold_start_0_edge"]["q_bip"]["mean"], IND_100K_SUMMARY["inductive_few_edge"]["q_bip"]["mean"]], 0.35, label="Held-out Q_bip")
    axes[2].bar(xc + 0.18, [IND_100K_SUMMARY["cold_start_0_edge"]["nmi_vs_full"]["mean"], IND_100K_SUMMARY["inductive_few_edge"]["nmi_vs_full"]["mean"]], 0.35, label="NMI vs Full")
    axes[2].set_xticks(xc)
    axes[2].set_xticklabels(["Cold-Start (0-edge)", "Inductive (edges)"])
    axes[2].set_title("(c) 15,004 Unseen Repos Inductive Inference")
    axes[2].legend()

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig7_github_100k_kaggle.png", dpi=200)
    plt.show()

zip_out = CKPT.create_backup_zip(reason="final_100k_export")
try:
    display(FileLink(str(zip_out.relative_to(Path.cwd()))))
except Exception:
    print("File backup ZIP đã sẵn sàng tại:", zip_out)
