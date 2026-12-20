"""Models package: RunResult base schema and classical baselines."""

from src.models.base import (
    RunResult,
    compute_cluster_diagnostics,
    save_run_outputs,
    save_summary_outputs,
)
from src.models.classical import (
    align_v_to_u,
    build_projection_igraphs,
    run_bimod,
    run_classical_baseline,
    run_proj_leiden,
    run_proj_louvain,
    run_spectral_coclus,
)

__all__ = [
    "RunResult",
    "align_v_to_u",
    "build_projection_igraphs",
    "compute_cluster_diagnostics",
    "run_bimod",
    "run_classical_baseline",
    "run_proj_leiden",
    "run_proj_louvain",
    "run_spectral_coclus",
    "save_run_outputs",
    "save_summary_outputs",
]
