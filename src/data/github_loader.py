"""Strictly read-only ingestion for the GitHub Repository-Topic bipartite dataset."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from scipy.sparse import csgraph

from src.data import BipartiteGraphData
from src.utils.io import compute_sha256

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GITHUB_PROCESSED_DIR = Path(
    os.environ.get(
        "GITHUB_PROCESSED_DIR",
        r"D:\Long\SNA\GitHub_Repository_Topic_SNA_Project (1)\github_repo_topic_sna\data\processed",
    )
)
DEFAULT_CACHE_DIR = REPO_ROOT / "data" / "cache"

SOURCE_SHA256_BASELINE: dict[str, str] = {
    "manifest.json": "541b84d9aa1b180b44caa000f5e5c655986eff776663f62618e374528dbca55b",
    "repositories.csv": "4d85df37f58439a5845bc63b0fee1e1af3ddd676bbefa82f900e0fb81365bbab",
    "topic_frequency.csv": "702ff76755e044ba6500fb3a073076c068af5c5803f86656053c73a94a8d49e6",
    "repo_topics.csv": "d7afa1a0d6923752f1ebd8309be828ed3bcfa1a77330f0e7781c1d52f863cd20",
}

TOP_20_KNOWN_LANGUAGES: tuple[str, ...] = (
    "Python",
    "TypeScript",
    "Jupyter Notebook",
    "JavaScript",
    "Go",
    "Dart",
    "C++",
    "Java",
    "Vue",
    "HTML",
    "Rust",
    "Shell",
    "C#",
    "C",
    "PHP",
    "Kotlin",
    "HCL",
    "CSS",
    "Swift",
    "R",
)


def normalize_github_variant(name: str) -> str:
    norm = name.strip().lower()
    if norm in ("github_core", "core"):
        return "github_core"
    if norm in ("github_full", "full"):
        return "github_full"
    raise ValueError(f"Unknown GitHub graph variant: {name!r}")


def verify_source_provenance(
    source_dir: str | Path = DEFAULT_GITHUB_PROCESSED_DIR,
    strict: bool = True,
) -> dict[str, str]:
    """Compute and verify SHA-256 digests of the read-only GitHub processed files."""
    src = Path(source_dir)
    if not src.exists():
        raise FileNotFoundError(f"GitHub processed source directory not found: {src}")

    digests: dict[str, str] = {}
    for fname, expected in SOURCE_SHA256_BASELINE.items():
        fpath = src / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Missing required GitHub source file: {fpath}")
        actual = compute_sha256(fpath)
        if strict and actual != expected:
            raise ValueError(
                f"SHA-256 mismatch on read-only source {fpath}: expected {expected}, got {actual}"
            )
        digests[fname] = actual
    return digests


def load_github_tables(
    source_dir: str | Path = DEFAULT_GITHUB_PROCESSED_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Read GitHub CSVs strictly read-only with keep_default_na=False."""
    src = Path(source_dir)
    manifest_path = src / "manifest.json"
    repos_path = src / "repositories.csv"
    tf_path = src / "topic_frequency.csv"
    rt_path = src / "repo_topics.csv"

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    repos_df = pd.read_csv(repos_path, keep_default_na=False)
    tf_df = pd.read_csv(tf_path, keep_default_na=False)
    rt_df = pd.read_csv(rt_path, keep_default_na=False)

    repos_df = repos_df.sort_values("repo_id", kind="mergesort").reset_index(drop=True)
    repos_df["description"] = repos_df["description"].fillna("").astype(str)
    repos_df["full_name"] = repos_df["full_name"].fillna("").astype(str)
    repos_df["language"] = repos_df["language"].fillna("Unknown").astype(str)
    rt_df["topic"] = rt_df["topic"].astype(str)
    tf_df["topic"] = tf_df["topic"].astype(str)

    if int((rt_df["topic"] == "nan").sum()) < 1 or int((tf_df["topic"] == "nan").sum()) < 1:
        raise ValueError("Literal topic 'nan' missing — verify keep_default_na=False")

    return repos_df, tf_df, rt_df, manifest


def build_github_topology(
    repos_df: pd.DataFrame,
    rt_df: pd.DataFrame,
    variant: str = "github_core",
) -> dict[str, Any]:
    """Filter topics by degree threshold, extract deterministic LCC, and order U/V nodes."""
    norm_variant = normalize_github_variant(variant)
    min_topic_deg = 5 if norm_variant == "github_core" else 1

    topic_counts = rt_df["topic"].value_counts()
    keep_topics = set(topic_counts[topic_counts >= min_topic_deg].index)
    rt_sub = rt_df[rt_df["topic"].isin(keep_topics)].copy()

    # Deterministic pre-LCC index ordering: ascending repo_id for U, lexicographical for V
    repos_sorted = repos_df.sort_values("repo_id", kind="mergesort").reset_index(drop=True)
    repo_id_to_u = {int(rid): idx for idx, rid in enumerate(repos_sorted["repo_id"].tolist())}
    v_topics_pre = sorted(keep_topics)
    topic_to_v = {topic: idx for idx, topic in enumerate(v_topics_pre)}

    u_pre = rt_sub["repo_id"].map(repo_id_to_u).to_numpy(dtype=np.int64)
    v_pre = rt_sub["topic"].map(topic_to_v).to_numpy(dtype=np.int64)

    n_u_pre = len(repos_sorted)
    n_v_pre = len(v_topics_pre)
    adj_pre = sparse.csr_matrix(
        (np.ones(len(rt_sub), dtype=np.int8), (u_pre, v_pre)),
        shape=(n_u_pre, n_v_pre),
    )
    adj_pre.sum_duplicates()
    adj_pre.data[:] = 1

    full_adj = sparse.bmat(
        [
            [sparse.csr_matrix((n_u_pre, n_u_pre), dtype=np.int8), adj_pre],
            [adj_pre.T, sparse.csr_matrix((n_v_pre, n_v_pre), dtype=np.int8)],
        ],
        format="csr",
    )
    n_comp, labels = csgraph.connected_components(full_adj, directed=False)
    comp_ids, comp_counts = np.unique(labels, return_counts=True)
    # Deterministic tie-break: largest component size, then lowest component id
    best_idx = max(range(len(comp_ids)), key=lambda i: (int(comp_counts[i]), -int(comp_ids[i])))
    lcc_id = int(comp_ids[best_idx])

    u_keep_mask = labels[:n_u_pre] == lcc_id
    v_keep_mask = labels[n_u_pre:] == lcc_id

    u_keep_indices = np.flatnonzero(u_keep_mask)
    v_keep_indices = np.flatnonzero(v_keep_mask)

    repos_lcc = repos_sorted.iloc[u_keep_indices].reset_index(drop=True)
    v_topics_lcc = [v_topics_pre[i] for i in v_keep_indices]

    u_remap = np.full(n_u_pre, -1, dtype=np.int64)
    u_remap[u_keep_indices] = np.arange(len(u_keep_indices), dtype=np.int64)
    v_remap = np.full(n_v_pre, -1, dtype=np.int64)
    v_remap[v_keep_indices] = np.arange(len(v_keep_indices), dtype=np.int64)

    coo_pre = adj_pre.tocoo()
    edge_mask = (u_remap[coo_pre.row] >= 0) & (v_remap[coo_pre.col] >= 0)
    u_lcc = u_remap[coo_pre.row[edge_mask]]
    v_lcc = v_remap[coo_pre.col[edge_mask]]

    order = np.lexsort((v_lcc, u_lcc))
    u_lcc = u_lcc[order]
    v_lcc = v_lcc[order]
    edge_index_uv = torch.from_numpy(np.vstack([u_lcc, v_lcc]).astype(np.int64))

    deg_u = np.bincount(u_lcc, minlength=len(repos_lcc)).astype(np.int64)
    deg_v = np.bincount(v_lcc, minlength=len(v_topics_lcc)).astype(np.int64)

    topology_stats = {
        "variant": norm_variant,
        "min_topic_deg": min_topic_deg,
        "n_components_pre_lcc": int(n_comp),
        "num_u": int(len(repos_lcc)),
        "num_v": int(len(v_topics_lcc)),
        "num_edges": int(edge_index_uv.shape[1]),
        "min_deg_u": int(deg_u.min()),
        "max_deg_u": int(deg_u.max()),
        "min_deg_v": int(deg_v.min()),
        "max_deg_v": int(deg_v.max()),
    }
    return {
        "name": norm_variant,
        "edge_index_uv": edge_index_uv,
        "repos_df": repos_lcc,
        "v_topics": v_topics_lcc,
        "deg_u": deg_u,
        "deg_v": deg_v,
        "topology_stats": topology_stats,
    }


def load_github_graph(
    name: str = "github_core",
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    source_dir: str | Path = DEFAULT_GITHUB_PROCESSED_DIR,
    allow_build: bool = False,
) -> BipartiteGraphData:
    """Load cached github_core or github_full BipartiteGraphData (or build if allowed)."""
    norm_name = normalize_github_variant(name)
    cache_path = Path(cache_dir) / f"{norm_name}.pt"
    if cache_path.exists():
        payload = torch.load(cache_path, map_location="cpu", weights_only=False)
        if isinstance(payload, BipartiteGraphData):
            payload.validate()
            return payload
        return BipartiteGraphData.from_dict(payload)

    if not allow_build:
        raise FileNotFoundError(
            f"Cached GitHub graph not found at {cache_path}. Run `python scripts/prepare_data.py` first."
        )

    from src.data.features import build_and_cache_github_graphs

    graphs = build_and_cache_github_graphs(
        variants=[norm_name],
        source_dir=source_dir,
        cache_dir=cache_dir,
    )
    return graphs[norm_name]
