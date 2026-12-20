"""Unified RunResult contract, cluster diagnostics, and strict JSON/.npz persistence."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

from src.utils.io import save_json

REPO_ROOT = Path(__file__).resolve().parents[2]


def compute_cluster_diagnostics(
    pred_u: np.ndarray,
    pred_v: np.ndarray,
) -> dict[str, Any]:
    """Compute non-empty cluster counts, max cluster share, and normalized Shannon entropies."""
    pu = np.asarray(pred_u, dtype=np.int64)
    pv = np.asarray(pred_v, dtype=np.int64)

    _, counts_u = np.unique(pu, return_counts=True)
    _, counts_v = np.unique(pv, return_counts=True)

    active_u = int(len(counts_u))
    active_v = int(len(counts_v))
    max_share_u = float(counts_u.max() / len(pu)) if len(pu) > 0 else 0.0
    max_share_v = float(counts_v.max() / len(pv)) if len(pv) > 0 else 0.0
    max_cluster_share = max(max_share_u, max_share_v)

    def _entropy(counts: np.ndarray, total: int) -> float:
        if total <= 0 or len(counts) <= 1:
            return 0.0
        probs = counts.astype(np.float64) / float(total)
        probs = probs[probs > 0.0]
        return float(-np.sum(probs * np.log(probs)))

    return {
        "active_clusters_u": active_u,
        "active_clusters_v": active_v,
        "max_cluster_share": float(max_cluster_share),
        "max_cluster_share_u": max_share_u,
        "max_cluster_share_v": max_share_v,
        "cluster_entropy_u": _entropy(counts_u, len(pu)),
        "cluster_entropy_v": _entropy(counts_v, len(pv)),
    }


@dataclass
class RunResult:
    """Unified output schema shared across classical, deep baseline, and Attr-BiModGNN models."""

    method: str
    dataset: str
    seed: int
    k_u: int
    k_v: int
    pred_u: np.ndarray
    pred_v: np.ndarray
    c_u: Optional[np.ndarray] = None
    c_v: Optional[np.ndarray] = None
    metrics: dict[str, float] = field(default_factory=dict)
    sec_per_epoch: Optional[float] = None
    total_train_sec: float = 0.0
    peak_vram_mb: float = 0.0
    device: str = "cpu"
    config: dict[str, Any] = field(default_factory=dict)
    active_clusters_u: Optional[int] = None
    active_clusters_v: Optional[int] = None
    max_cluster_share: Optional[float] = None
    assignments_path: Optional[str] = None

    def __post_init__(self) -> None:
        self.pred_u = np.asarray(self.pred_u, dtype=np.int64)
        self.pred_v = np.asarray(self.pred_v, dtype=np.int64)
        diag = compute_cluster_diagnostics(self.pred_u, self.pred_v)
        if self.active_clusters_u is None:
            self.active_clusters_u = diag["active_clusters_u"]
        if self.active_clusters_v is None:
            self.active_clusters_v = diag["active_clusters_v"]
        if self.max_cluster_share is None:
            self.max_cluster_share = diag["max_cluster_share"]

    def to_json_dict(self, *, include_inline_assignments: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "method": str(self.method),
            "dataset": str(self.dataset),
            "seed": int(self.seed),
            "k_u": int(self.k_u),
            "k_v": int(self.k_v),
            "active_clusters_u": int(self.active_clusters_u) if self.active_clusters_u is not None else int(self.k_u),
            "active_clusters_v": int(self.active_clusters_v) if self.active_clusters_v is not None else int(self.k_v),
            "max_cluster_share": float(self.max_cluster_share) if self.max_cluster_share is not None else 0.0,
            "metrics": {str(k): float(v) for k, v in self.metrics.items()},
            "sec_per_epoch": float(self.sec_per_epoch) if self.sec_per_epoch is not None else None,
            "total_train_sec": float(self.total_train_sec),
            "peak_vram_mb": float(self.peak_vram_mb),
            "device": str(self.device),
            "assignments_path": self.assignments_path,
            "config": dict(self.config),
        }
        if include_inline_assignments:
            payload["pred_u"] = self.pred_u.tolist()
            payload["pred_v"] = self.pred_v.tolist()
        return payload


def _rel_or_abs_posix(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path.resolve()).replace("\\", "/")


def save_run_outputs(
    result: RunResult,
    out_dir: str | Path,
    *,
    save_assignments: bool = True,
    include_inline_assignments: bool = False,
) -> tuple[Path, Optional[Path]]:
    """Save compressed .npz assignments and strict JSON RunResult to out_dir."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    npz_path: Optional[Path] = None
    if save_assignments:
        npz_path = target_dir / f"{result.method}_seed{int(result.seed)}_assignments.npz"
        np.savez_compressed(
            npz_path,
            pred_u=np.asarray(result.pred_u, dtype=np.int64),
            pred_v=np.asarray(result.pred_v, dtype=np.int64),
        )
        result.assignments_path = _rel_or_abs_posix(npz_path)

    json_path = target_dir / f"{result.method}_seed{int(result.seed)}.json"
    save_json(result.to_json_dict(include_inline_assignments=include_inline_assignments), json_path)
    return json_path, npz_path


def save_summary_outputs(
    summary: dict[str, Any],
    out_dir: str | Path,
    method: str,
) -> Path:
    """Save strict finite summary JSON (<method>_summary.json) to out_dir."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    summary_path = target_dir / f"{method}_summary.json"
    save_json(summary, summary_path)
    return summary_path


__all__ = [
    "RunResult",
    "compute_cluster_diagnostics",
    "save_run_outputs",
    "save_summary_outputs",
]
