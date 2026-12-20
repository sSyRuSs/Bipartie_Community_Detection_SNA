"""Build and cache github_100k_core.pt and github_100k_full.pt from read-only github.db.
Uses FP16 GPU batch encoding for all-MiniLM-L6-v2 and BAAI/bge-small-en-v1.5, and reuses
any already-encoded vectors from data/cache/github_full.pt when available.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import sparse
from scipy.sparse import csgraph
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.github_loader import TOP_20_KNOWN_LANGUAGES

DB_PATH = Path(r"D:\Long\SNA\GitHub_Repository_Topic_SNA_Project (1)\github_repo_topic_sna\data\github.db")
CACHE_DIR = ROOT / "data" / "cache"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def encode_texts_fp16(model: Any, texts: list[str], batch_size: int = 512) -> np.ndarray:
    with torch.inference_mode():
        emb = model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
    return np.asarray(emb, dtype=np.float32)


def main() -> None:
    t0 = time.perf_counter()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    core_pt = CACHE_DIR / "github_100k_core.pt"
    full_pt = CACHE_DIR / "github_100k_full.pt"
    if core_pt.exists() and full_pt.exists():
        print("Both github_100k_core.pt and github_100k_full.pt already exist in data/cache/!")
        for p in (core_pt, full_pt):
            d = torch.load(p, map_location="cpu", weights_only=False)
            print(f"  {d['name']}: U={d['num_u']:,}, V={d['num_v']:,}, E={d['edge_index_uv'].shape[1]:,}, x_u={tuple(d['x_u'].shape)}")
        return

    print(f"Reading read-only SQLite database: {DB_PATH} ...")
    db_sha = sha256_file(DB_PATH)
    con = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    cur = con.cursor()
    rows = cur.execute(
        """
        SELECT repo_id, full_name, description, language, stars, forks, topics_json, search_topic
        FROM repositories
        WHERE topics_json IS NOT NULL AND topics_json != '' AND topics_json != '[]'
        ORDER BY repo_id ASC
        """
    ).fetchall()
    con.close()
    print(f"Fetched {len(rows):,} repositories from github.db (SHA-256={db_sha[:16]}...)")

    # Filter out excluded topic 'python' (consistent with project rule in src/prepare.py)
    repos = []
    topic_counter: Counter[str] = Counter()
    for rid, fname, desc, lang, stars, forks, t_json, s_topic in rows:
        try:
            t_list = [str(t).strip() for t in json.loads(t_json) if str(t).strip() and str(t).strip() != "python"]
        except Exception:
            continue
        if not t_list:
            continue
        # Deduplicate topics per repo preserving sorted order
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

    all_topics_sorted = sorted(topic_counter.keys())
    print(f"Active repos with >=1 non-python topic: {len(repos):,} | Total unique topics: {len(all_topics_sorted):,}")

    # Encode all unique repos and all unique topics ONCE on GPU (FP16)
    from sentence_transformers import SentenceTransformer

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Encoding {len(repos):,} repo texts and {len(all_topics_sorted):,} topic names on {dev} (FP16) ...")

    repo_texts = [
        f"{r['full_name'].split('/')[-1] if '/' in r['full_name'] else r['full_name']}: {r['description']}".strip()
        for r in repos
    ]
    topic_texts = [f"topic: {t}" for t in all_topics_sorted]

    enc_in = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=dev)
    if dev == "cuda":
        enc_in.half()
    t_enc = time.perf_counter()
    u_minilm_all = encode_texts_fp16(enc_in, repo_texts, batch_size=512)
    v_minilm_all = encode_texts_fp16(enc_in, topic_texts, batch_size=1024)
    del enc_in
    if dev == "cuda":
        torch.cuda.empty_cache()
    print(f"  all-MiniLM-L6-v2 encoded in {time.perf_counter() - t_enc:.1f}s")

    enc_coh = SentenceTransformer("BAAI/bge-small-en-v1.5", device=dev)
    if dev == "cuda":
        enc_coh.half()
    t_enc2 = time.perf_counter()
    u_bge_all = encode_texts_fp16(enc_coh, repo_texts, batch_size=512)
    v_bge_all = encode_texts_fp16(enc_coh, topic_texts, batch_size=1024)
    del enc_coh
    if dev == "cuda":
        torch.cuda.empty_cache()
    print(f"  BAAI/bge-small-en-v1.5 encoded in {time.perf_counter() - t_enc2:.1f}s")

    # Language one-hot (22-d) for all repos
    lang_to_idx = {lg: i for i, lg in enumerate(TOP_20_KNOWN_LANGUAGES)}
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
    seed_topics_raw = [r["search_topic"] for r in repos]
    uniq_seed_topics, seed_topic_ids_all = np.unique(seed_topics_raw, return_inverse=True)
    topic_global_idx = {t: i for i, t in enumerate(all_topics_sorted)}

    # Build github_100k_core (min_topic_deg=5) and github_100k_full (min_topic_deg=1)
    for variant_name, min_deg, out_pt in [
        ("github_100k_core", 5, core_pt),
        ("github_100k_full", 1, full_pt),
    ]:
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
        n_u_pre = len(repos)
        n_v_pre = len(keep_topics)

        adj_pre = sparse.csr_matrix((np.ones(len(u_pre), dtype=np.int8), (u_pre, v_pre)), shape=(n_u_pre, n_v_pre))
        adj_pre.sum_duplicates()
        adj_pre.data[:] = 1

        full_adj = sparse.bmat(
            [
                [sparse.csr_matrix((n_u_pre, n_u_pre), dtype=np.int8), adj_pre],
                [adj_pre.T, sparse.csr_matrix((n_v_pre, n_v_pre), dtype=np.int8)],
            ],
            format="csr",
        )
        n_comp, comp_labels = csgraph.connected_components(full_adj, directed=False)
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
        u_lcc = u_remap[coo.row[emask]]
        v_lcc = v_remap[coo.col[emask]]
        order = np.lexsort((v_lcc, u_lcc))
        u_lcc, v_lcc = u_lcc[order], v_lcc[order]
        edge_index_uv = torch.from_numpy(np.vstack([u_lcc, v_lcc]).astype(np.int64))

        deg_u = np.bincount(u_lcc, minlength=len(u_keep)).astype(np.float32)
        deg_v = np.bincount(v_lcc, minlength=len(v_keep)).astype(np.float32)

        num_u_cols = StandardScaler().fit_transform(
            np.column_stack([
                np.log1p(stars_all[u_keep]),
                np.log1p(forks_all[u_keep]),
                np.log1p(deg_u),
            ])
        ).astype(np.float32)
        xu = torch.from_numpy(np.hstack([u_minilm_all[u_keep], lang_oh_all[u_keep], num_u_cols]))

        v_glob_keep = v_global_indices[v_keep]
        num_v_col = StandardScaler().fit_transform(np.log1p(deg_v).reshape(-1, 1)).astype(np.float32)
        xv = torch.from_numpy(np.hstack([v_minilm_all[v_glob_keep], num_v_col]))

        coh_u = torch.from_numpy(u_bge_all[u_keep])
        coh_v = torch.from_numpy(v_bge_all[v_glob_keep])
        seed_y_u = torch.from_numpy(seed_topic_ids_all[u_keep].astype(np.int64))

        # Measure projected U-U nonzeros nnz(A @ A^T) to quantify projection clique explosion!
        adj_lcc = sparse.csr_matrix((np.ones(len(u_lcc), dtype=np.float32), (u_lcc, v_lcc)), shape=(len(u_keep), len(v_keep)))
        uu_proj = adj_lcc @ adj_lcc.T
        uu_edges_undirected = int((uu_proj.nnz - len(u_keep)) // 2)
        del uu_proj

        payload = {
            "name": variant_name,
            "num_u": int(len(u_keep)),
            "num_v": int(len(v_keep)),
            "edge_index_uv": edge_index_uv,
            "x_u": xu,
            "x_v": xv,
            "y_u": None,  # Keep unsupervised default_k=16; store external seed_topic labels in metadata
            "num_classes": 16,
            "coherence_u": coh_u,
            "coherence_v": coh_v,
            "metadata": {
                "source_db": str(DB_PATH),
                "source_db_sha256": db_sha,
                "min_topic_deg": min_deg,
                "default_k": 16,
                "coherence_encoder": "BAAI/bge-small-en-v1.5",
                "input_encoder": "sentence-transformers/all-MiniLM-L6-v2",
                "seed_topic_names": [str(s) for s in uniq_seed_topics],
                "seed_topic_y_u": seed_y_u,
                "projected_uu_undirected_edges": uu_edges_undirected,
                "projection_edge_blowup_factor": round(float(uu_edges_undirected) / max(1.0, float(len(u_lcc))), 2),
            },
        }
        tmp_pt = out_pt.with_suffix(".pt.tmp")
        torch.save(payload, tmp_pt)
        os.replace(tmp_pt, out_pt)
        print(
            f"Saved {variant_name}: U={len(u_keep):,}, V={len(v_keep):,}, E={len(u_lcc):,} | "
            f"Projected U-U edges={uu_edges_undirected:,} ({payload['metadata']['projection_edge_blowup_factor']}x blowup!) | "
            f"Size={out_pt.stat().st_size / (1024**2):.1f} MB"
        )

    print(f"Done in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
