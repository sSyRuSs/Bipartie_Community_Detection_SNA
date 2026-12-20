"""Environment, seed, device, timing, and CUDA Peak VRAM utilities."""

from __future__ import annotations

import os
import platform
import random
import sys
import time
from typing import Any

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = False) -> int:
    """Set Python, NumPy, and PyTorch CPU/CUDA seeds deterministically."""
    seed_int = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed_int)
    random.seed(seed_int)
    np.random.seed(seed_int)
    torch.manual_seed(seed_int)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_int)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    return seed_int


seed_everything = set_seed
fix_seed = set_seed


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    """Resolve 'auto'/None to CUDA when available, otherwise CPU."""
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if isinstance(device, str):
        norm = device.strip().lower()
        if norm in ("", "auto"):
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(norm)
    return device


def reset_peak_vram(device: str | torch.device | None = None) -> None:
    """Reset CUDA peak memory stats when running on CUDA (no-op on CPU)."""
    dev = resolve_device(device)
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)


def get_peak_vram_mb(device: str | torch.device | None = None) -> float:
    """Return peak CUDA memory allocated in MiB, or 0.0 on CPU."""
    dev = resolve_device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return 0.0
    torch.cuda.synchronize(dev)
    return float(torch.cuda.max_memory_allocated(dev) / (1024 ** 2))


peak_vram_mb = get_peak_vram_mb
measure_peak_vram_mb = get_peak_vram_mb


class Timer:
    """Context manager measuring wall-clock seconds with CUDA synchronization."""

    def __init__(self, device: str | torch.device | None = None) -> None:
        self.device = resolve_device(device)
        self.elapsed_sec: float = 0.0
        self._start: float = 0.0

    def __enter__(self) -> "Timer":
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
        self._start = time.perf_counter()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
        self.elapsed_sec = time.perf_counter() - self._start


def get_env_info() -> dict[str, Any]:
    """Collect runtime environment and GPU metadata."""
    cuda_avail = bool(torch.cuda.is_available())
    info: dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "cuda_available": cuda_avail,
        "cuda_version": torch.version.cuda if cuda_avail else None,
        "device_count": int(torch.cuda.device_count()) if cuda_avail else 0,
        "device_name": torch.cuda.get_device_name(0) if cuda_avail else "cpu",
        "total_vram_mb": (
            float(torch.cuda.get_device_properties(0).total_memory / (1024 ** 2))
            if cuda_avail
            else 0.0
        ),
    }
    return info


def run_sparse_vram_smoke(
    num_u: int,
    num_v: int,
    num_edges: int,
    k: int = 16,
    device: str | torch.device | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Run O(|E| * K) sparse P_KL forward + backward smoke test and measure Peak VRAM."""
    if num_u <= 0 or num_v <= 0 or num_edges <= 0 or k <= 0:
        raise ValueError("num_u, num_v, num_edges, and k must all be positive")

    dev = resolve_device(device)
    set_seed(seed)
    reset_peak_vram(dev)

    rng = np.random.default_rng(seed)
    u_idx = rng.integers(0, num_u, size=num_edges, dtype=np.int64)
    v_idx = rng.integers(0, num_v, size=num_edges, dtype=np.int64)
    indices = torch.from_numpy(np.vstack([u_idx, v_idx])).to(dev)
    values = torch.ones(num_edges, dtype=torch.float32, device=dev)

    a_sparse = torch.sparse_coo_tensor(
        indices, values, size=(num_u, num_v), dtype=torch.float32, device=dev
    ).coalesce()
    m_edges = float(a_sparse._nnz())
    m_safe = max(m_edges, 1.0)

    d_u = torch.sparse.sum(a_sparse, dim=1).to_dense().to(torch.float32)
    d_v = torch.sparse.sum(a_sparse, dim=0).to_dense().to(torch.float32)

    logits_u = torch.randn((num_u, k), dtype=torch.float32, device=dev, requires_grad=True)
    logits_v = torch.randn((num_v, k), dtype=torch.float32, device=dev, requires_grad=True)

    with Timer(dev) as timer:
        c_u = torch.softmax(logits_u, dim=-1)
        c_v = torch.softmax(logits_v, dim=-1)

        # Stability Guard #1: O(|E| * K) sparse matmul, never [|E|, K, K]
        a_cv = torch.sparse.mm(a_sparse, c_v)
        p_kl = (c_u.T @ a_cv) / m_safe

        # Stability Guard #2: float division before dot to avoid int32 M^2 overflow
        s_u = c_u.T @ d_u
        s_v = c_v.T @ d_v
        q_bip = torch.trace(p_kl) - torch.dot(s_u / m_safe, s_v / m_safe)

        # Stability Guard #4: log-domain clamp in L_mi
        p_u = p_kl.sum(dim=1).clamp_min(0.0)
        p_v = p_kl.sum(dim=0).clamp_min(0.0)
        p_kl_safe = p_kl.clamp_min(0.0) + 1e-12
        denom_safe = (p_u[:, None] * p_v[None, :]).clamp_min(0.0) + 1e-12
        l_mi = (p_kl_safe * torch.log(p_kl_safe / denom_safe)).sum()

        loss = -q_bip - 0.1 * l_mi
        loss.backward()

    peak_mb = get_peak_vram_mb(dev)
    grad_finite = bool(
        logits_u.grad is not None
        and logits_v.grad is not None
        and torch.isfinite(logits_u.grad).all().item()
        and torch.isfinite(logits_v.grad).all().item()
    )
    return {
        "num_u": int(num_u),
        "num_v": int(num_v),
        "num_edges": int(m_edges),
        "k": int(k),
        "device": str(dev),
        "peak_vram_mb": float(peak_mb),
        "loss": float(loss.detach().cpu().item()),
        "q_bip": float(q_bip.detach().cpu().item()),
        "elapsed_sec": float(timer.elapsed_sec),
        "grad_finite": grad_finite,
    }
