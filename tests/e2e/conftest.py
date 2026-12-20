"""Shared opaque-box fixtures, progressive milestone helpers, and independent verifiers."""

from __future__ import annotations

import csv
import hashlib
import importlib
import inspect
import itertools
import json
import math
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csgraph
from sklearn.metrics import adjusted_rand_score, f1_score, normalized_mutual_info_score

REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE_DATA_DIR = Path(
    r"D:\Long\SNA\GitHub_Repository_Topic_SNA_Project (1)\github_repo_topic_sna\data\processed"
)

SOURCE_FILES_BASELINE: dict[str, tuple[int, str]] = {
    "manifest.json": (
        1481,
        "541b84d9aa1b180b44caa000f5e5c655986eff776663f62618e374528dbca55b",
    ),
    "repositories.csv": (
        8374017,
        "4d85df37f58439a5845bc63b0fee1e1af3ddd676bbefa82f900e0fb81365bbab",
    ),
    "topic_frequency.csv": (
        614560,
        "702ff76755e044ba6500fb3a073076c068af5c5803f86656053c73a94a8d49e6",
    ),
    "repo_topics.csv": (
        9221679,
        "d7afa1a0d6923752f1ebd8309be828ed3bcfa1a77330f0e7781c1d52f863cd20",
    ),
    "raw_repositories.csv": (
        43633619,
        "c6bf0af63e5f7226c8be73f81aa683172454380458249a0305ad5d0829117856",
    ),
}

PDF_SHA256_BASELINE: dict[str, str] = {
    "COIN_2206.00006v2.pdf": "b2622683a6be7c82c0c9e2b487e20ea8b8ef6c45332b755483c1c4c843225b14",
    "CP-GNN_2109.02058v1.pdf": "b23a5b944d6edb40a482f9404a52ac50e567cbe2516aeff8eb94ce568749eed9",
    "SHGP_2210.10462v2.pdf": "d44dde0010468cb0705b612e0b7e2721bbe233928e9bef21179bbf31b7e5fc56",
}

SEEDS: tuple[int, ...] = (42, 43, 44, 45, 46)
DATASETS: tuple[str, ...] = ("github_core", "github_full", "webkb", "wisconsin", "imdb")
GITHUB_DATASETS: tuple[str, ...] = ("github_core", "github_full")
BENCHMARK_DATASETS: tuple[str, ...] = ("webkb", "wisconsin", "imdb")

# (num_u, num_v, num_edges, num_classes, mat_filename)
BENCHMARK_SPECS: dict[str, tuple[int, int, int, int, str]] = {
    "webkb": (4199, 1000, 342882, 4, "WebKB4.mat"),
    "wisconsin": (265, 1703, 25479, 5, "WebKB_wisconsin.mat"),
    "imdb": (617, 1878, 20156, 17, "IMDb_movies_keywords.mat"),
}

METHOD_GROUPS: dict[str, tuple[str, ...]] = {
    "classical": ("proj_louvain", "proj_leiden", "spectral_coclus", "bimod"),
    "deep_baselines": ("coin", "shgp", "cp_gnn"),
    "attr_bimodgnn": ("attr_bimodgnn",),
    "ablations": ("wo_attr", "wo_mi", "wo_col"),
}

ALL_METHODS: dict[str, str] = {
    method: group
    for group, methods in METHOD_GROUPS.items()
    for method in methods
}

TRELLO_STEP_CARDS: dict[str, str] = {
    "Step 3": "6b029dd7e433018796a1f3c1",
    "Step 4": "6b029ddaf856064363f248c3",
    "Step 5": "6b029ddc9100e539ac40f97e",
    "Step 6": "6b029ddeb6275f4638bfafe6",
    "Step 7": "6b029de2dd03da67172db47c",
    "Step 8": "6b029de5e40fae649b63fa41",
    "Step 9": "6b029de885b76ec112b92673",
    "Step 10": "6b029dea06b623148e8c2c7d",
}
TRELLO_DONE_LIST_ID = "6b029d3fc0908a424a7cb46b"

FORBIDDEN_SYNTHETIC_DATASETS = {"demo", "synthetic", "mock", "toy", "dummy"}
ALLOWED_LOG_STATUSES = {"NOT_STARTED", "IN_PROGRESS", "BLOCKED", "VERIFIED"}


def compute_sha256(path: Path) -> str:
    """Compute lowercase SHA-256 hex digest streaming in 1 MiB chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest().lower()


def require_path(path: Path, milestone: str, hint: str = "") -> Path:
    """Fail cleanly with a deterministic pending message when an artifact is absent."""
    if not path.exists():
        suffix = f" ({hint})" if hint else ""
        pytest.fail(f"[MILESTONE {milestone} PENDING] Missing required artifact: {path}{suffix}")
    return path


def _reject_nonfinite_json_constant(val: str) -> Any:
    raise ValueError(f"Non-standard JSON constant {val!r} is forbidden (allow_nan=False)")


def load_json_or_fail(path: Path, milestone: str) -> dict[str, Any]:
    """Load strict JSON (rejecting NaN/Infinity/-Infinity) or fail cleanly."""
    require_path(path, milestone)
    try:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw, parse_constant=_reject_nonfinite_json_constant)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        pytest.fail(f"[{milestone} INVALID JSON] {path}: {exc}")
    if not isinstance(data, dict):
        pytest.fail(f"[{milestone} INVALID JSON] Expected dict object in {path}, got {type(data).__name__}")
    return data


def import_public_symbol(module_path: str, symbol: str, milestone: str) -> Any:
    """Lazily import a documented public symbol inside a test body."""
    try:
        mod = importlib.import_module(module_path)
        return getattr(mod, symbol)
    except (ImportError, AttributeError) as exc:
        pytest.fail(
            f"[MILESTONE {milestone} PENDING] Public contract {module_path}.{symbol} unavailable: {exc}"
        )


def import_first_public_symbol(
    module_candidates: Sequence[str],
    symbol_candidates: Sequence[str],
    milestone: str,
) -> Any:
    """Try candidate (module, symbol) pairs and return first available public symbol."""
    errors: list[str] = []
    for mod_name in module_candidates:
        try:
            mod = importlib.import_module(mod_name)
        except ImportError as exc:
            errors.append(f"{mod_name}: {exc}")
            continue
        for sym in symbol_candidates:
            if hasattr(mod, sym):
                return getattr(mod, sym)
        errors.append(f"{mod_name}: none of {list(symbol_candidates)} found")
    pytest.fail(
        f"[MILESTONE {milestone} PENDING] None of public contracts "
        f"{list(module_candidates)} -> {list(symbol_candidates)} available ({'; '.join(errors)})"
    )


_ALIAS_GROUPS: tuple[tuple[str, ...], ...] = (
    ("graph", "data"),
    ("k", "n_clusters", "num_clusters"),
    ("tau", "temperature"),
    ("pred_u", "y_pred"),
    ("preds", "partitions"),
    ("a", "x", "values_a"),
    ("b", "y", "values_b"),
    ("name", "dataset", "variant"),
)


def call_public_fn_flex(
    fn: Any,
    *,
    required_arg_groups: Sequence[Sequence[str]] | None = None,
    **kwargs: Any,
) -> Any:
    """Invoke a public function matching accepted keyword parameters via inspect.signature."""
    sig = inspect.signature(fn)
    params = sig.parameters
    accepts_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if accepts_varkw:
        selected: dict[str, Any] = {}
        handled: set[str] = set()
        for group in _ALIAS_GROUPS:
            present = [k for k in group if k in kwargs]
            if not present:
                continue
            handled.update(present)
            explicit = [k for k in present if k in params]
            chosen = explicit[0] if explicit else present[0]
            selected[chosen] = kwargs[chosen]
        for k, v in kwargs.items():
            if k not in handled:
                selected[k] = v
        call_kwargs = selected
    else:
        call_kwargs = {k: v for k, v in kwargs.items() if k in params}

    if required_arg_groups:
        for req_group in required_arg_groups:
            if not any(arg in call_kwargs for arg in req_group):
                raise AssertionError(
                    f"Target function {getattr(fn, '__name__', fn)} did not accept any parameter "
                    f"from required group {tuple(req_group)} (accepted params={list(params.keys())})"
                )
    return fn(**call_kwargs)


def assert_all_finite_json(obj: Any, context: str = "") -> None:
    """Recursively verify every float/int in parsed JSON is finite (not NaN or Inf)."""
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float {obj!r} found in {context}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            assert_all_finite_json(v, f"{context}.{k}")
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            assert_all_finite_json(v, f"{context}[{idx}]")


def read_source_csv(filename: str, keep_default_na: bool = False) -> pd.DataFrame:
    """Read a CSV from the read-only source directory."""
    path = SOURCE_DATA_DIR / filename
    require_path(path, "SOURCE", "Read-only GitHub processed CSV directory")
    return pd.read_csv(path, keep_default_na=keep_default_na)


def build_bipartite_edges_from_source(core: bool = False) -> tuple[int, int, int, int]:
    """Compute (num_u, num_v, num_edges, n_components) independently from repo_topics.csv."""
    rt = read_source_csv("repo_topics.csv", keep_default_na=False)
    if core:
        counts = rt["topic"].value_counts()
        keep_topics = set(counts[counts >= 5].index)
        rt = rt[rt["topic"].isin(keep_topics)].copy()

    u_codes, u_uniques = pd.factorize(rt["repo_id"], sort=False)
    v_codes, v_uniques = pd.factorize(rt["topic"], sort=False)
    n_u = len(u_uniques)
    n_v = len(v_uniques)
    n_edges = len(rt)
    mat = sparse.csr_matrix(
        (np.ones(n_edges, dtype=np.int8), (u_codes, v_codes)),
        shape=(n_u, n_v),
    )
    zero_uu = sparse.csr_matrix((n_u, n_u), dtype=np.int8)
    zero_vv = sparse.csr_matrix((n_v, n_v), dtype=np.int8)
    full_adj = sparse.bmat([[zero_uu, mat], [mat.T, zero_vv]], format="csr")
    n_comp, _ = csgraph.connected_components(full_adj, directed=False)
    return n_u, n_v, n_edges, int(n_comp)


def run_seed_json_path(group: str, dataset: str, method: str, seed: int) -> Path:
    return REPO_ROOT / "experiments" / "outputs" / group / dataset / f"{method}_seed{seed}.json"


def run_summary_json_path(group: str, dataset: str, method: str) -> Path:
    return REPO_ROOT / "experiments" / "outputs" / group / dataset / f"{method}_summary.json"


def verify_summary_matches_raw_seeds(
    group: str,
    dataset: str,
    method: str,
    milestone: str,
) -> dict[str, Any]:
    """Verify summary JSON mean/std matches independent recomputation from the 5 raw seed JSONs."""
    summary_path = run_summary_json_path(group, dataset, method)
    summary = load_json_or_fail(summary_path, milestone)
    assert_all_finite_json(summary, str(summary_path))
    assert summary.get("n_seeds") == 5
    assert list(summary.get("seeds", [])) == list(SEEDS)

    raw_runs = [load_json_or_fail(run_seed_json_path(group, dataset, method, s), milestone) for s in SEEDS]
    means = summary.get("metrics_mean", {})
    stds = summary.get("metrics_std", {})
    for metric_name, reported_mean in means.items():
        vals = np.array([float(r["metrics"][metric_name]) for r in raw_runs], dtype=np.float64)
        assert math.isclose(float(reported_mean), float(vals.mean()), abs_tol=1e-5), (
            f"Summary mean mismatch for {method}/{dataset}/{metric_name}"
        )
        if metric_name in stds:
            std_ddof0 = float(vals.std(ddof=0))
            std_ddof1 = float(vals.std(ddof=1))
            rep_std = float(stds[metric_name])
            assert math.isclose(rep_std, std_ddof0, abs_tol=1e-5) or math.isclose(
                rep_std, std_ddof1, abs_tol=1e-5
            ), f"Summary std mismatch for {method}/{dataset}/{metric_name}"
    return summary


def iter_existing_output_jsons() -> list[Path]:
    out_dir = REPO_ROOT / "experiments" / "outputs"
    if not out_dir.exists():
        return []
    return sorted(out_dir.rglob("*.json"))


def load_assignments_from_run_json(
    data: dict[str, Any],
    json_path: Path,
    milestone: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Load (pred_u, pred_v) from inline JSON fields or referenced .npz/.npy file."""
    if "pred_u" in data and "pred_v" in data and data["pred_u"] is not None and data["pred_v"] is not None:
        return np.asarray(data["pred_u"], dtype=np.int64), np.asarray(data["pred_v"], dtype=np.int64)

    for key in ("assignments_path", "predictions_path", "npz_path"):
        rel = data.get(key)
        if rel:
            cand = Path(rel)
            if not cand.is_absolute():
                for base in (REPO_ROOT, json_path.parent):
                    if (base / cand).exists():
                        cand = base / cand
                        break
            require_path(cand, milestone, f"Assignments file referenced by {json_path.name}")
            if cand.suffix == ".npz":
                npz = np.load(cand, allow_pickle=False)
                return np.asarray(npz["pred_u"], dtype=np.int64), np.asarray(npz["pred_v"], dtype=np.int64)
            if cand.suffix == ".pt":
                import torch

                loaded = torch.load(cand, map_location="cpu", weights_only=False)
                return np.asarray(loaded["pred_u"], dtype=np.int64), np.asarray(loaded["pred_v"], dtype=np.int64)

    pytest.fail(
        f"[{milestone} CONTRACT ERROR] {json_path} contains neither inline pred_u/pred_v nor valid assignments_path"
    )


def load_cached_graph_artifact(dataset_slug: str, milestone: str) -> Any:
    """Load a BipartiteGraphData instance via public loader or disk cache."""
    # Prefer public loader if available
    if dataset_slug in GITHUB_DATASETS:
        loader_modules = ("src.data.github_loader", "src.data")
        loader_names = (
            "load_github_graph",
            "load_bipartite_graph",
            "load_dataset",
            "get_dataset",
            "load_cached_graph",
        )
    else:
        loader_modules = ("src.data.benchmarks", "src.data")
        loader_names = (
            "load_benchmark",
            "load_bipartite_graph",
            "load_dataset",
            "get_dataset",
            "load_cached_graph",
        )
    for mod_name in loader_modules:
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        for fn_name in loader_names:
            if hasattr(mod, fn_name):
                fn = getattr(mod, fn_name)
                try:
                    return fn(dataset_slug)
                except TypeError:
                    try:
                        return call_public_fn_flex(
                            fn,
                            name=dataset_slug,
                            dataset=dataset_slug,
                            variant=dataset_slug.replace("github_", ""),
                            repo_root=REPO_ROOT,
                        )
                    except Exception:
                        pass
                except FileNotFoundError:
                    pass

    # Fallback: inspect data/cache/ directly for .pt or .npz artifacts
    cache_dir = REPO_ROOT / "data" / "cache"
    require_path(cache_dir, milestone, f"Cache directory for {dataset_slug}")
    candidates = [
        p
        for p in sorted(cache_dir.rglob("*"))
        if p.is_file() and dataset_slug in p.stem.lower() and p.suffix in {".pt", ".pth", ".npz"}
    ]
    if not candidates and dataset_slug.startswith("github_"):
        short = dataset_slug.replace("github_", "")
        candidates = [
            p
            for p in sorted(cache_dir.rglob("*"))
            if p.is_file() and short in p.stem.lower() and p.suffix in {".pt", ".pth", ".npz"}
        ]
    if not candidates:
        pytest.fail(f"[MILESTONE {milestone} PENDING] No public loader or cache file found for {dataset_slug} under {cache_dir}")

    path = candidates[0]
    if path.suffix in {".pt", ".pth"}:
        import torch

        obj = torch.load(path, map_location="cpu", weights_only=False)
        return obj
    return dict(np.load(path, allow_pickle=True))


def get_graph_field(graph: Any, field: str, default: Any = None) -> Any:
    """Access field from dataclass/object or dict transparently."""
    if isinstance(graph, dict):
        return graph.get(field, default)
    return getattr(graph, field, default)


def to_numpy(arr: Any) -> np.ndarray:
    """Convert torch.Tensor / list / np.ndarray to numpy array without importing torch if unnecessary."""
    if isinstance(arr, np.ndarray):
        return arr
    if hasattr(arr, "detach"):
        return arr.detach().cpu().numpy()
    return np.asarray(arr)


def recompute_q_bip_from_assignments(
    edge_index_uv: np.ndarray,
    pred_u: np.ndarray,
    pred_v: np.ndarray,
    num_u: int,
    num_v: int,
) -> float:
    """Independent Barber's bipartite modularity verifier using scipy.sparse."""
    edges = np.asarray(edge_index_uv, dtype=np.int64)
    if edges.ndim != 2 or edges.shape[0] != 2 or edges.shape[1] == 0:
        raise ValueError("edge_index_uv must have shape (2, M) with M > 0")
    m = edges.shape[1]
    u_idx = edges[0]
    v_idx = edges[1]
    adj = sparse.csr_matrix((np.ones(m, dtype=np.float64), (u_idx, v_idx)), shape=(num_u, num_v))
    d_u = np.asarray(adj.sum(axis=1)).ravel()
    d_v = np.asarray(adj.sum(axis=0)).ravel()

    pu = np.asarray(pred_u, dtype=np.int64)
    pv = np.asarray(pred_v, dtype=np.int64)
    if pu.ndim != 1 or pv.ndim != 1 or len(pu) != num_u or len(pv) != num_v:
        raise ValueError(
            f"Assignment length mismatch: len(pred_u)={len(pu)} vs num_u={num_u}, "
            f"len(pred_v)={len(pv)} vs num_v={num_v}"
        )
    labels = np.unique(np.concatenate([pu, pv]))
    label_map = {int(lbl): i for i, lbl in enumerate(labels)}
    pu_mapped = np.array([label_map[int(x)] for x in pu], dtype=np.int64)
    pv_mapped = np.array([label_map[int(x)] for x in pv], dtype=np.int64)
    k = len(labels)

    c_u = sparse.csr_matrix((np.ones(num_u), (np.arange(num_u), pu_mapped)), shape=(num_u, k))
    c_v = sparse.csr_matrix((np.ones(num_v), (np.arange(num_v), pv_mapped)), shape=(num_v, k))

    intra = float((pu[u_idx] == pv[v_idx]).sum())
    expected_u = np.asarray(c_u.T @ d_u).ravel()
    expected_v = np.asarray(c_v.T @ d_v).ravel()
    null_term = float(np.dot(expected_u, expected_v)) / (m * m)
    return (intra / m) - null_term


def recompute_intra_edge_and_conductance(
    edge_index_uv: np.ndarray,
    pred_u: np.ndarray,
    pred_v: np.ndarray,
    num_u: int,
    num_v: int,
) -> tuple[float, float]:
    """Independent intra-community edge ratio and average bipartite conductance verifier."""
    edges = np.asarray(edge_index_uv, dtype=np.int64)
    if edges.ndim != 2 or edges.shape[0] != 2 or edges.shape[1] == 0:
        raise ValueError("edge_index_uv must have shape (2, M) with M > 0")
    m = edges.shape[1]
    u_idx = edges[0]
    v_idx = edges[1]
    pu = np.asarray(pred_u, dtype=np.int64)
    pv = np.asarray(pred_v, dtype=np.int64)
    if pu.ndim != 1 or pv.ndim != 1 or len(pu) != num_u or len(pv) != num_v:
        raise ValueError(
            f"Assignment length mismatch: len(pred_u)={len(pu)} vs num_u={num_u}, "
            f"len(pred_v)={len(pv)} vs num_v={num_v}"
        )

    same = pu[u_idx] == pv[v_idx]
    intra_ratio = float(same.sum()) / float(m)

    d_u = np.bincount(u_idx, minlength=num_u).astype(np.float64)
    d_v = np.bincount(v_idx, minlength=num_v).astype(np.float64)
    total_vol = 2.0 * m

    clusters = np.unique(np.concatenate([pu, pv]))
    if len(clusters) <= 1:
        return intra_ratio, 0.0

    conds: list[float] = []
    for c in clusters:
        in_u = pu == c
        in_v = pv == c
        vol_c = float(d_u[in_u].sum() + d_v[in_v].sum())
        denom = min(vol_c, total_vol - vol_c)
        if denom <= 0.0:
            continue
        cut_c = float(np.sum(in_u[u_idx] != in_v[v_idx]))
        conds.append(cut_c / denom)
    avg_cond = float(np.mean(conds)) if conds else 0.0
    return intra_ratio, avg_cond


def recompute_labeled_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Independent NMI, ARI, and rectangular Hungarian Macro-F1 verifier."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    if yt.shape != yp.shape:
        raise ValueError(f"Length mismatch: y_true {yt.shape} vs y_pred {yp.shape}")

    nmi = float(normalized_mutual_info_score(yt, yp, average_method="arithmetic"))
    ari = float(adjusted_rand_score(yt, yp))

    true_labels = np.unique(yt)
    pred_labels = np.unique(yp)
    t_map = {int(lbl): i for i, lbl in enumerate(true_labels)}
    p_map = {int(lbl): j for j, lbl in enumerate(pred_labels)}

    cm = np.zeros((len(true_labels), len(pred_labels)), dtype=np.int64)
    for t_val, p_val in zip(yt, yp):
        cm[t_map[int(t_val)], p_map[int(p_val)]] += 1

    row_ind, col_ind = linear_sum_assignment(-cm)
    # Map matched predicted labels to their matched true label; unmatched pred labels map to unique sentinel
    pred_to_true: dict[int, int] = {}
    for r, c in zip(row_ind, col_ind):
        pred_to_true[int(pred_labels[c])] = int(true_labels[r])

    next_sentinel = int(true_labels.max()) + 1
    mapped_pred = np.empty_like(yp)
    unmatched_map: dict[int, int] = {}
    for idx, p_val in enumerate(yp):
        pv = int(p_val)
        if pv in pred_to_true:
            mapped_pred[idx] = pred_to_true[pv]
        else:
            if pv not in unmatched_map:
                unmatched_map[pv] = next_sentinel
                next_sentinel += 1
            mapped_pred[idx] = unmatched_map[pv]

    macro_f1 = float(f1_score(yt, mapped_pred, labels=true_labels, average="macro", zero_division=0))
    return {"nmi": nmi, "ari": ari, "macro_f1": macro_f1}


def recompute_semantic_coherence(
    coherence_u: np.ndarray,
    coherence_v: np.ndarray,
    pred_u: np.ndarray,
    pred_v: np.ndarray,
) -> float:
    """Independent size-weighted 0.5 * (coh_u + coh_uv) coherence verifier per methodology_addendum s1(vii)."""
    cu = np.asarray(coherence_u, dtype=np.float64)
    cv = np.asarray(coherence_v, dtype=np.float64)
    if not (np.all(np.isfinite(cu)) and np.all(np.isfinite(cv))):
        raise ValueError("Non-finite coherence embeddings")
    pu = np.asarray(pred_u, dtype=np.int64)
    pv = np.asarray(pred_v, dtype=np.int64)
    if len(pu) != len(cu) or len(pv) != len(cv):
        raise ValueError("Assignment length mismatch in recompute_semantic_coherence")

    def _norm_rows(x: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        return x / norms

    cu_n = _norm_rows(cu)
    cv_n = _norm_rows(cv)

    coh_u_num = 0.0
    coh_u_den = 0
    coh_uv_num = 0.0
    coh_uv_den = 0
    all_clusters = np.unique(np.concatenate([pu, pv]))
    for k in all_clusters:
        u_vecs = cu_n[pu == k]
        v_vecs = cv_n[pv == k]
        n_u = len(u_vecs)
        n_v = len(v_vecs)
        if n_u >= 2:
            # Exact off-diagonal mean cosine without assuming unit norm on zero vectors:
            # sum_{i != j} (u_i . u_j) = ||sum u_i||^2 - sum ||u_i||^2
            s_u = u_vecs.sum(axis=0)
            sum_sq_norms = float(np.sum(u_vecs**2))
            uu_cos = (float(np.dot(s_u, s_u)) - sum_sq_norms) / (n_u * (n_u - 1))
            coh_u_num += n_u * uu_cos
            coh_u_den += n_u
        if n_u >= 1 and n_v >= 1:
            mean_u = u_vecs.mean(axis=0)
            mean_v = v_vecs.mean(axis=0)
            uv_cos = float(np.dot(mean_u, mean_v))
            coh_uv_num += (n_u + n_v) * uv_cos
            coh_uv_den += n_u + n_v

    coh_u = coh_u_num / coh_u_den if coh_u_den > 0 else 0.0
    coh_uv = coh_uv_num / coh_uv_den if coh_uv_den > 0 else 0.0
    return float(0.5 * (coh_u + coh_uv))


def recompute_pairwise_stability(preds: Sequence[np.ndarray]) -> tuple[float, float]:
    """Compute mean pairwise ARI and NMI over all pairs of partitions."""
    if len(preds) < 2:
        raise ValueError(f"At least 2 partitions required for pairwise stability, got {len(preds)}")
    aris: list[float] = []
    nmis: list[float] = []
    for a, b in itertools.combinations(preds, 2):
        aris.append(float(adjusted_rand_score(a, b)))
        nmis.append(float(normalized_mutual_info_score(a, b, average_method="arithmetic")))
    return float(np.mean(aris)), float(np.mean(nmis))


def parse_freeze_sha256_entries(freeze_text: str) -> list[tuple[str, str]]:
    """Extract (relative_path, 64-hex sha256) pairs for repo-internal artifacts from results_freeze.md."""
    entries: list[tuple[str, str]] = []
    hex_re = re.compile(r"\b([0-9a-fA-F]{64})\b")
    path_re = re.compile(
        r"(?<![A-Za-z0-9_.:/\\-])"
        r"(?:\.[\\/])?"
        r"((?:experiments|data|notebooks|research|literature|paper|slides|src|scripts)[\\/]"
        r"[A-Za-z0-9_./\\-]+\.(?:json|csv|png|pdf|pt|pth|npz|npy|ipynb|md|mat))"
    )
    for line in freeze_text.splitlines():
        h_match = hex_re.search(line)
        p_match = path_re.search(line)
        if h_match and p_match:
            rel_path = p_match.group(1).replace("\\", "/")
            digest = h_match.group(1).lower()
            entries.append((rel_path, digest))
    return entries


def extract_markdown_numbers(text: str) -> list[float]:
    """Extract decimal numbers from Markdown tables/text for cross-check traceability."""
    nums: list[float] = []
    for match in re.finditer(r"(?<![A-Za-z0-9_.])(-?\d+\.\d+)(?![A-Za-z0-9_.])", text):
        try:
            nums.append(float(match.group(1)))
        except ValueError:
            continue
    return nums


def read_csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    return fieldnames, rows


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def source_data_dir() -> Path:
    return SOURCE_DATA_DIR


@pytest.fixture(scope="session")
def experiments_outputs_dir() -> Path:
    return REPO_ROOT / "experiments" / "outputs"


@pytest.fixture(scope="session")
def cache_dir() -> Path:
    return REPO_ROOT / "data" / "cache"


@pytest.fixture(scope="session")
def benchmarks_dir() -> Path:
    return REPO_ROOT / "data" / "benchmarks"
