"""Deterministic I/O, strict JSON (allow_nan=False), CSV, and SHA-256 helpers."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch


def compute_sha256(path: str | Path) -> str:
    """Compute lowercase SHA-256 hex digest streaming in 1 MiB chunks."""
    file_path = Path(path)
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest().lower()


sha256_file = compute_sha256
file_sha256 = compute_sha256


def _reject_nonfinite_constant(val: str) -> Any:
    raise ValueError(f"Non-finite JSON constant {val!r} is forbidden (allow_nan=False)")


def _to_json_safe(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Cannot serialize non-finite float {obj!r} to strict JSON")
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Cannot serialize non-finite numpy float {val!r} to strict JSON")
        return val
    if isinstance(obj, np.ndarray):
        return [_to_json_safe(item) for item in obj.tolist()]
    if isinstance(obj, torch.Tensor):
        return [_to_json_safe(item) for item in obj.detach().cpu().tolist()] if obj.ndim > 0 else _to_json_safe(obj.detach().cpu().item())
    if isinstance(obj, Mapping):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def save_json(data: Any, path: str | Path, indent: int = 2) -> Path:
    """Atomically write strict JSON (allow_nan=False, UTF-8)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    safe_payload = _to_json_safe(data)
    text = json.dumps(safe_payload, indent=indent, allow_nan=False, ensure_ascii=False) + "\n"

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{out_path.stem}_", suffix=".tmp", dir=str(out_path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        import time
        for attempt in range(5):
            try:
                os.replace(tmp_name, out_path)
                break
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.1 * (attempt + 1))
    except Exception:
        if os.path.exists(tmp_name):
            try:
                os.remove(tmp_name)
            except OSError:
                pass
        raise
    return out_path


def load_json(path: str | Path) -> Any:
    """Load strict JSON rejecting NaN/Infinity constants."""
    in_path = Path(path)
    raw = in_path.read_text(encoding="utf-8")
    return json.loads(raw, parse_constant=_reject_nonfinite_constant)


def save_csv(rows: Sequence[Mapping[str, Any]] | pd.DataFrame, path: str | Path) -> Path:
    """Save rows or DataFrame as UTF-8 CSV without index."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(list(rows))
    df.to_csv(out_path, index=False, encoding="utf-8")
    return out_path
