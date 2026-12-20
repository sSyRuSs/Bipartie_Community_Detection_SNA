"""Statistical aggregation and paired significance tests (t-test & Wilcoxon)."""

from __future__ import annotations

import math
import warnings
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import stats as sp_stats

from src.eval.metrics import compute_stability


def summarize_values(values: Sequence[float]) -> dict[str, float]:
    """Compute mean and sample std (ddof=1 if n >= 2 else 0.0) over finite values."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or len(arr) == 0:
        raise ValueError(f"values must be a non-empty 1D sequence, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("values contains NaN or Inf")
    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr, ddof=1)) if len(arr) >= 2 else 0.0
    return {
        "n": int(len(arr)),
        "mean": mean_val,
        "std": std_val,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def format_mean_std(mean: float, std: float, decimals: int = 4) -> str:
    """Format mean ± std cleanly."""
    return f"{float(mean):.{decimals}f} ± {float(std):.{decimals}f}"


def paired_significance_test(a: Sequence[float], b: Sequence[float]) -> dict[str, Any]:
    """Run paired t-test and Wilcoxon signed-rank test with zero-variance finite guards."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if arr_a.ndim != 1 or arr_b.ndim != 1 or len(arr_a) != len(arr_b) or len(arr_a) < 2:
        raise ValueError(
            f"a and b must be 1D sequences of equal length >= 2, got {arr_a.shape} and {arr_b.shape}"
        )
    if not (np.all(np.isfinite(arr_a)) and np.all(np.isfinite(arr_b))):
        raise ValueError("a and b must contain only finite numbers")

    n = int(len(arr_a))
    diff = arr_a - arr_b
    mean_a = float(np.mean(arr_a))
    std_a = float(np.std(arr_a, ddof=1))
    mean_b = float(np.mean(arr_b))
    std_b = float(np.std(arr_b, ddof=1))
    mean_diff = float(np.mean(diff))
    std_diff = float(np.std(diff, ddof=1))

    if np.all(np.abs(diff) <= 1e-15):
        t_stat = 0.0
        p_ttest = 1.0
        w_stat = 0.0
        p_wilcoxon = 1.0
        note = "zero_difference"
    elif std_diff <= 1e-15:
        t_stat = float(np.sign(mean_diff) * 1e12)
        p_ttest = 0.0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                w_res = sp_stats.wilcoxon(arr_a, arr_b, zero_method="wilcox", alternative="two-sided")
                w_stat = float(w_res.statistic) if math.isfinite(float(w_res.statistic)) else 0.0
                p_wilcoxon = float(w_res.pvalue) if math.isfinite(float(w_res.pvalue)) else 1.0
            except ValueError:
                w_stat = 0.0
                p_wilcoxon = 1.0
        p_wilcoxon = float(np.clip(p_wilcoxon, 0.0, 1.0))
        note = "constant_nonzero_difference"
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            t_res = sp_stats.ttest_rel(arr_a, arr_b, alternative="two-sided")
            t_stat = float(t_res.statistic)
            p_ttest = float(t_res.pvalue)
            if not math.isfinite(p_ttest):
                p_ttest = 1.0 if abs(mean_diff) <= 1e-15 else 0.0
            if not math.isfinite(t_stat):
                t_stat = 0.0 if abs(mean_diff) <= 1e-15 else float(np.sign(mean_diff) * 1e12)
            p_ttest = float(np.clip(p_ttest, 0.0, 1.0))

            try:
                w_res = sp_stats.wilcoxon(arr_a, arr_b, zero_method="wilcox", alternative="two-sided")
                w_stat = float(w_res.statistic) if math.isfinite(float(w_res.statistic)) else 0.0
                p_wilcoxon = float(w_res.pvalue) if math.isfinite(float(w_res.pvalue)) else 1.0
            except ValueError:
                w_stat = 0.0
                p_wilcoxon = 1.0
            p_wilcoxon = float(np.clip(p_wilcoxon, 0.0, 1.0))
        note = "ok"

    return {
        "n": n,
        "mean_a": mean_a,
        "std_a": std_a,
        "mean_b": mean_b,
        "std_b": std_b,
        "mean_diff": mean_diff,
        "std_diff": std_diff,
        "t_stat": t_stat,
        "p_ttest": p_ttest,
        "w_stat": w_stat,
        "p_wilcoxon": p_wilcoxon,
        "significant_ttest_05": bool(p_ttest < 0.05),
        "significant_wilcoxon_05": bool(p_wilcoxon < 0.05),
        "note": note,
    }


compare_metric_vectors = paired_significance_test
compute_paired_tests = paired_significance_test
summarize_paired = paired_significance_test


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def summarize_method_runs(
    runs: Sequence[Any],
    *,
    group: str = "classical",
    coherence_encoder: str | None = None,
    paired_tests: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Aggregate multi-seed RunResult objects or dicts into strict finite summary dict."""
    if not runs:
        raise ValueError("runs must be non-empty")

    method = str(_get_field(runs[0], "method"))
    dataset = str(_get_field(runs[0], "dataset"))
    seeds = [int(_get_field(r, "seed")) for r in runs]
    n_seeds = len(runs)

    metric_dicts = [_get_field(r, "metrics") or {} for r in runs]
    common_keys = [k for k in metric_dicts[0].keys() if all(k in md for md in metric_dicts)]
    metrics_mean: dict[str, float] = {}
    metrics_std: dict[str, float] = {}
    for mk in common_keys:
        vals = np.asarray([float(md[mk]) for md in metric_dicts], dtype=np.float64)
        metrics_mean[mk] = float(np.mean(vals))
        metrics_std[mk] = float(np.std(vals, ddof=1)) if n_seeds > 1 else 0.0

    train_secs = np.asarray([float(_get_field(r, "total_train_sec", 0.0)) for r in runs], dtype=np.float64)
    vrams = np.asarray([float(_get_field(r, "peak_vram_mb", 0.0)) for r in runs], dtype=np.float64)
    k_us = np.asarray([float(_get_field(r, "k_u", 0)) for r in runs], dtype=np.float64)
    k_vs = np.asarray([float(_get_field(r, "k_v", 0)) for r in runs], dtype=np.float64)

    sec_per_epochs = [
        _get_field(r, "sec_per_epoch", None)
        for r in runs
        if _get_field(r, "sec_per_epoch", None) is not None
    ]
    sec_per_epoch_mean = float(np.mean(sec_per_epochs)) if sec_per_epochs else None
    sec_per_epoch_std = (
        float(np.std(sec_per_epochs, ddof=1))
        if len(sec_per_epochs) > 1
        else (0.0 if sec_per_epochs else None)
    )

    pred_us = [_get_field(r, "pred_u", None) for r in runs]
    pred_vs = [_get_field(r, "pred_v", None) for r in runs]
    if n_seeds >= 2 and all(p is not None for p in pred_us):
        stab_u = compute_stability(pred_us)
        stability_ari = float(stab_u["stability_ari"])
        stability_nmi = float(stab_u["stability_nmi"])
    else:
        stability_ari = 1.0
        stability_nmi = 1.0

    if n_seeds >= 2 and all(p is not None for p in pred_vs):
        stab_v = compute_stability(pred_vs)
        stability_ari_v = float(stab_v["stability_ari"])
        stability_nmi_v = float(stab_v["stability_nmi"])
    else:
        stability_ari_v = 1.0
        stability_nmi_v = 1.0

    if coherence_encoder is None:
        for r in runs:
            cfg = _get_field(r, "config") or {}
            if isinstance(cfg, Mapping) and cfg.get("coherence_encoder"):
                coherence_encoder = str(cfg["coherence_encoder"])
                break

    summary: dict[str, Any] = {
        "method": method,
        "group": group,
        "dataset": dataset,
        "n_seeds": n_seeds,
        "seeds": seeds,
        "metrics_mean": metrics_mean,
        "metrics_std": metrics_std,
        "k_u_mean": float(np.mean(k_us)),
        "k_u_std": float(np.std(k_us, ddof=1)) if n_seeds > 1 else 0.0,
        "k_v_mean": float(np.mean(k_vs)),
        "k_v_std": float(np.std(k_vs, ddof=1)) if n_seeds > 1 else 0.0,
        "stability_ari": stability_ari,
        "stability_nmi": stability_nmi,
        "stability_ari_v": stability_ari_v,
        "stability_nmi_v": stability_nmi_v,
        "total_train_sec_mean": float(np.mean(train_secs)),
        "total_train_sec_std": float(np.std(train_secs, ddof=1)) if n_seeds > 1 else 0.0,
        "sec_per_epoch_mean": sec_per_epoch_mean,
        "sec_per_epoch_std": sec_per_epoch_std,
        "peak_vram_mb_mean": float(np.mean(vrams)),
        "peak_vram_mb_std": float(np.std(vrams, ddof=1)) if n_seeds > 1 else 0.0,
        "peak_vram_mb_max": float(np.max(vrams)),
        "coherence_encoder": coherence_encoder,
    }
    if paired_tests is not None:
        summary["paired_tests"] = paired_tests
    return summary


aggregate_seed_runs = summarize_method_runs


__all__ = [
    "aggregate_seed_runs",
    "compare_metric_vectors",
    "compute_paired_tests",
    "format_mean_std",
    "paired_significance_test",
    "summarize_method_runs",
    "summarize_paired",
    "summarize_values",
]
