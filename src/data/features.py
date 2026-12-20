"""Offline text, metadata, and independent semantic coherence feature extraction."""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from src.data import BipartiteGraphData
from src.data.github_loader import (
    DEFAULT_CACHE_DIR,
    DEFAULT_GITHUB_PROCESSED_DIR,
    TOP_20_KNOWN_LANGUAGES,
    build_github_topology,
    load_github_tables,
    normalize_github_variant,
    verify_source_provenance,
)
from src.utils.env import resolve_device

logger = logging.getLogger(__name__)

TEXT_ENCODER_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
COHERENCE_ENCODER_MODEL = "BAAI/bge-small-en-v1.5"


def format_repo_texts(repos_df: pd.DataFrame) -> list[str]:
    """Format repository texts as 'full_name: description' or 'full_name' if description is empty."""
    names = repos_df["full_name"].fillna("").astype(str).tolist()
    descs = repos_df["description"].fillna("").astype(str).tolist()
    return [f"{name}: {desc}" if desc != "" else name for name, desc in zip(names, descs)]


def format_topic_texts(topics: Sequence[str]) -> list[str]:
    """Format topic strings by replacing hyphens with spaces."""
    return [str(topic).replace("-", " ") for topic in topics]


def encode_texts(
    texts: Sequence[str],
    model_name: str,
    batch_size: int = 256,
    device: str | torch.device | None = None,
    local_files_only: bool = False,
) -> np.ndarray:
    """Encode texts into L2-normalized float32 embeddings using SentenceTransformer."""
    from sentence_transformers import SentenceTransformer

    dev = resolve_device(device)
    model = SentenceTransformer(
        model_name,
        device=str(dev),
        local_files_only=local_files_only,
    )
    with torch.inference_mode():
        emb = model.encode(
            list(texts),
            batch_size=int(batch_size),
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
    arr = np.asarray(emb, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] != len(texts) or arr.shape[1] <= 0:
        raise ValueError(f"Unexpected embedding shape {arr.shape} for {len(texts)} texts")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"Non-finite embeddings produced by {model_name}")
    norms = np.linalg.norm(arr, axis=1)
    if not bool(np.all(norms > 0.0)):
        raise ValueError(f"Zero-norm embeddings produced by {model_name}")
    return arr


def build_language_onehot(languages: Sequence[str]) -> np.ndarray:
    """Encode language strings into 22-d one-hot (Top-20 known + 'Unknown' + 'Other')."""
    lang_to_idx = {lang: i for i, lang in enumerate(TOP_20_KNOWN_LANGUAGES)}
    unknown_idx = len(TOP_20_KNOWN_LANGUAGES)  # 20
    other_idx = unknown_idx + 1                # 21

    out = np.zeros((len(languages), 22), dtype=np.float32)
    for row_idx, raw_lang in enumerate(languages):
        lang = str(raw_lang) if raw_lang is not None else "Unknown"
        if lang in lang_to_idx:
            col = lang_to_idx[lang]
        elif lang == "Unknown" or lang == "":
            col = unknown_idx
        else:
            col = other_idx
        out[row_idx, col] = 1.0
    if not bool(np.allclose(out.sum(axis=1), 1.0, atol=1e-6)):
        raise ValueError("Language one-hot rows must sum to 1.0")
    return out


def build_github_u_features(repos_df: pd.DataFrame, text_emb_u: np.ndarray) -> torch.FloatTensor:
    """Build [21555, 409] float32 U features: 384-d MiniLM + 22-d lang + 3-d scaled numeric."""
    emb = np.asarray(text_emb_u, dtype=np.float32)
    if emb.shape != (len(repos_df), 384):
        raise ValueError(f"Expected text_emb_u shape ({len(repos_df)}, 384), got {emb.shape}")

    lang_oh = build_language_onehot(repos_df["language"].tolist())
    stars = repos_df["stars"].to_numpy(dtype=np.float64)
    forks = repos_df["forks"].to_numpy(dtype=np.float64)
    topic_count = repos_df["topic_count"].to_numpy(dtype=np.float64)

    num_raw = np.column_stack([np.log1p(stars), np.log1p(forks), np.log1p(topic_count)])
    num_scaled = StandardScaler().fit_transform(num_raw).astype(np.float32)

    combined = np.hstack([emb, lang_oh, num_scaled]).astype(np.float32)
    tensor = torch.from_numpy(combined)
    if not bool(torch.isfinite(tensor).all().item()):
        raise ValueError("Non-finite values in built GitHub x_u")
    return tensor


def build_github_v_features(
    topics: Sequence[str],
    deg_v: np.ndarray,
    text_emb_v: np.ndarray,
) -> torch.FloatTensor:
    """Build [|V|, 385] float32 V features: 384-d MiniLM + 1-d scaled log1p(deg_v)."""
    emb = np.asarray(text_emb_v, dtype=np.float32)
    if emb.shape != (len(topics), 384):
        raise ValueError(f"Expected text_emb_v shape ({len(topics)}, 384), got {emb.shape}")

    deg_arr = np.asarray(deg_v, dtype=np.float64).reshape(-1, 1)
    if deg_arr.shape[0] != len(topics):
        raise ValueError(f"deg_v length {deg_arr.shape[0]} != topics length {len(topics)}")
    deg_scaled = StandardScaler().fit_transform(np.log1p(deg_arr)).astype(np.float32)

    combined = np.hstack([emb, deg_scaled]).astype(np.float32)
    tensor = torch.from_numpy(combined)
    if not bool(torch.isfinite(tensor).all().item()):
        raise ValueError("Non-finite values in built GitHub x_v")
    return tensor


def _atomic_torch_save(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.stem}_", suffix=".tmp", dir=str(path.parent)
    )
    os.close(fd)
    try:
        torch.save(obj, tmp_name)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise


def build_and_cache_github_graphs(
    variants: Sequence[str] = ("github_core", "github_full"),
    source_dir: str | Path = DEFAULT_GITHUB_PROCESSED_DIR,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    device: str | torch.device | None = "auto",
    batch_size: int = 256,
    local_files_only: bool = False,
    force_rebuild: bool = False,
) -> dict[str, BipartiteGraphData]:
    """Ingest read-only GitHub CSVs, encode X_U/X_V + BGE coherence, and cache .pt artifacts."""
    norm_variants = [normalize_github_variant(v) for v in variants]
    out_dir = Path(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, BipartiteGraphData] = {}
    pending_variants: list[str] = []
    for var in norm_variants:
        cpath = out_dir / f"{var}.pt"
        if cpath.exists() and not force_rebuild:
            payload = torch.load(cpath, map_location="cpu", weights_only=False)
            graph = payload if isinstance(payload, BipartiteGraphData) else BipartiteGraphData.from_dict(payload)
            graph.validate()
            results[var] = graph
        else:
            pending_variants.append(var)

    if not pending_variants:
        return results

    source_sha256 = verify_source_provenance(source_dir=source_dir, strict=True)
    repos_df, _, rt_df, manifest = load_github_tables(source_dir=source_dir)

    topos: dict[str, dict[str, Any]] = {
        var: build_github_topology(repos_df, rt_df, variant=var) for var in pending_variants
    }

    # Verify U alignment across variants (Core & Full both preserve all 21,555 repos in ascending repo_id order)
    repo_texts = format_repo_texts(repos_df)
    logger.info("Encoding %d repo texts with %s ...", len(repo_texts), TEXT_ENCODER_MODEL)
    text_emb_u = encode_texts(
        repo_texts,
        model_name=TEXT_ENCODER_MODEL,
        batch_size=batch_size,
        device=device,
        local_files_only=local_files_only,
    )
    logger.info("Encoding %d repo texts with independent coherence encoder %s ...", len(repo_texts), COHERENCE_ENCODER_MODEL)
    coh_emb_u = encode_texts(
        repo_texts,
        model_name=COHERENCE_ENCODER_MODEL,
        batch_size=batch_size,
        device=device,
        local_files_only=local_files_only,
    )

    # Anti-circularity check on U embeddings
    mean_cos = float(np.mean(np.sum(text_emb_u[:500] * coh_emb_u[:500], axis=1)))
    if mean_cos >= 0.98:
        raise ValueError(f"Coherence encoder appears circular with text encoder (mean_cos={mean_cos:.4f})")

    # Encode superset of topics across pending variants once
    all_topics = sorted({topic for topo in topos.values() for topic in topo["v_topics"]})
    topic_to_super_idx = {t: i for i, t in enumerate(all_topics)}
    topic_texts = format_topic_texts(all_topics)

    logger.info("Encoding %d unique topic texts with %s ...", len(topic_texts), TEXT_ENCODER_MODEL)
    text_emb_v_all = encode_texts(
        topic_texts,
        model_name=TEXT_ENCODER_MODEL,
        batch_size=batch_size,
        device=device,
        local_files_only=local_files_only,
    )
    logger.info("Encoding %d unique topic texts with %s ...", len(topic_texts), COHERENCE_ENCODER_MODEL)
    coh_emb_v_all = encode_texts(
        topic_texts,
        model_name=COHERENCE_ENCODER_MODEL,
        batch_size=batch_size,
        device=device,
        local_files_only=local_files_only,
    )

    full_u_ids = repos_df["repo_id"].tolist()
    u_id_to_row = {int(rid): idx for idx, rid in enumerate(full_u_ids)}

    for var, topo in topos.items():
        var_repos_df: pd.DataFrame = topo["repos_df"]
        var_u_rows = [u_id_to_row[int(rid)] for rid in var_repos_df["repo_id"].tolist()]
        var_v_topics: list[str] = topo["v_topics"]
        var_v_rows = [topic_to_super_idx[t] for t in var_v_topics]

        x_u = build_github_u_features(var_repos_df, text_emb_u[var_u_rows])
        x_v = build_github_v_features(var_v_topics, topo["deg_v"], text_emb_v_all[var_v_rows])
        coherence_u = torch.from_numpy(coh_emb_u[var_u_rows].astype(np.float32))
        coherence_v = torch.from_numpy(coh_emb_v_all[var_v_rows].astype(np.float32))

        u_names = var_repos_df["full_name"].tolist()
        repo_ids = [int(x) for x in var_repos_df["repo_id"].tolist()]

        graph = BipartiteGraphData(
            name=var,
            num_u=len(var_repos_df),
            num_v=len(var_v_topics),
            edge_index_uv=topo["edge_index_uv"],
            x_u=x_u,
            x_v=x_v,
            y_u=None,
            num_classes=None,
            coherence_u=coherence_u,
            coherence_v=coherence_v,
            metadata={
                "source_dir": str(source_dir),
                "source_sha256": source_sha256,
                "manifest_generated_at": manifest.get("generated_at"),
                "text_encoder": TEXT_ENCODER_MODEL,
                "coherence_encoder": COHERENCE_ENCODER_MODEL,
                "feature_dims": {
                    "u": int(x_u.shape[1]),
                    "v": int(x_v.shape[1]),
                    "text_u": 384,
                    "lang_onehot": 22,
                    "numeric_u": 3,
                    "text_v": 384,
                    "numeric_v": 1,
                    "coherence": int(coherence_u.shape[1]),
                },
                "language_buckets": list(TOP_20_KNOWN_LANGUAGES) + ["Unknown", "Other"],
                "numeric_columns_u": ["log1p(stars)", "log1p(forks)", "log1p(topic_count)"],
                "numeric_columns_v": ["log1p(deg_v)"],
                "u_names": u_names,
                "repo_ids": repo_ids,
                "v_names": var_v_topics,
                "node_names": {"u": u_names, "v": var_v_topics},
                "topology_stats": topo["topology_stats"],
            },
        )
        _atomic_torch_save(graph.to_dict(), out_dir / f"{var}.pt")
        results[var] = graph

    return results
