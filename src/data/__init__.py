"""Bipartite graph data structures, validation, and loaders."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import torch


@dataclass
class BipartiteGraphData:
    """Unified attributed bipartite graph contract shared by data, eval, and model layers."""

    name: str
    num_u: int
    num_v: int
    edge_index_uv: torch.LongTensor
    x_u: torch.FloatTensor
    x_v: torch.FloatTensor
    y_u: Optional[torch.LongTensor] = None
    num_classes: Optional[int] = None
    coherence_u: Optional[torch.FloatTensor] = None
    coherence_v: Optional[torch.FloatTensor] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        validate_bipartite_graph(self)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "num_u": int(self.num_u),
            "num_v": int(self.num_v),
            "edge_index_uv": self.edge_index_uv,
            "x_u": self.x_u,
            "x_v": self.x_v,
            "y_u": self.y_u,
            "num_classes": int(self.num_classes) if self.num_classes is not None else None,
            "coherence_u": self.coherence_u,
            "coherence_v": self.coherence_v,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "BipartiteGraphData":
        return cls(
            name=str(payload["name"]),
            num_u=int(payload["num_u"]),
            num_v=int(payload["num_v"]),
            edge_index_uv=payload["edge_index_uv"],
            x_u=payload["x_u"],
            x_v=payload["x_v"],
            y_u=payload.get("y_u"),
            num_classes=payload.get("num_classes"),
            coherence_u=payload.get("coherence_u"),
            coherence_v=payload.get("coherence_v"),
            metadata=dict(payload.get("metadata") or {}),
        )


def validate_bipartite_graph(graph: BipartiteGraphData) -> None:
    """Validate structural, index-bound, dtype, and finiteness invariants."""
    if int(graph.num_u) <= 0 or int(graph.num_v) <= 0:
        raise ValueError(
            f"Graph {graph.name!r} must have positive num_u and num_v, got ({graph.num_u}, {graph.num_v})"
        )

    if not isinstance(graph.edge_index_uv, torch.Tensor):
        raise ValueError("edge_index_uv must be a torch.Tensor")
    if graph.edge_index_uv.ndim != 2 or graph.edge_index_uv.shape[0] != 2:
        raise ValueError(
            f"edge_index_uv must have shape [2, |E|], got {tuple(graph.edge_index_uv.shape)}"
        )
    if graph.edge_index_uv.shape[1] == 0:
        raise ValueError(f"Graph {graph.name!r} has empty edge_index_uv (|E| == 0)")
    if graph.edge_index_uv.dtype not in (torch.int64, torch.int32):
        raise ValueError(f"edge_index_uv must have integer dtype, got {graph.edge_index_uv.dtype}")

    u_idx = graph.edge_index_uv[0]
    v_idx = graph.edge_index_uv[1]
    if int(u_idx.min().item()) < 0 or int(u_idx.max().item()) >= int(graph.num_u):
        raise ValueError(
            f"edge_index_uv[0] out of range [0, {graph.num_u}): "
            f"min={int(u_idx.min().item())}, max={int(u_idx.max().item())}"
        )
    if int(v_idx.min().item()) < 0 or int(v_idx.max().item()) >= int(graph.num_v):
        raise ValueError(
            f"edge_index_uv[1] out of range [0, {graph.num_v}): "
            f"min={int(v_idx.min().item())}, max={int(v_idx.max().item())}"
        )

    for attr_name, expected_rows in (("x_u", int(graph.num_u)), ("x_v", int(graph.num_v))):
        tensor = getattr(graph, attr_name)
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f"{attr_name} must be a torch.Tensor")
        if tensor.ndim != 2 or tensor.shape[0] != expected_rows or tensor.shape[1] <= 0:
            raise ValueError(
                f"{attr_name} must have shape [{expected_rows}, d>0], got {tuple(tensor.shape)}"
            )
        if not tensor.is_floating_point():
            raise ValueError(f"{attr_name} must be floating point, got {tensor.dtype}")
        if not bool(torch.isfinite(tensor).all().item()):
            raise ValueError(f"{attr_name} contains NaN or Inf values")

    if graph.coherence_u is not None:
        if (
            not isinstance(graph.coherence_u, torch.Tensor)
            or graph.coherence_u.ndim != 2
            or graph.coherence_u.shape[0] != int(graph.num_u)
            or graph.coherence_u.shape[1] <= 0
        ):
            raise ValueError(
                f"coherence_u must have shape [{graph.num_u}, d>0], got {tuple(graph.coherence_u.shape)}"
            )
        if not bool(torch.isfinite(graph.coherence_u).all().item()):
            raise ValueError("coherence_u contains NaN or Inf values")

    if graph.coherence_v is not None:
        if (
            not isinstance(graph.coherence_v, torch.Tensor)
            or graph.coherence_v.ndim != 2
            or graph.coherence_v.shape[0] != int(graph.num_v)
            or graph.coherence_v.shape[1] <= 0
        ):
            raise ValueError(
                f"coherence_v must have shape [{graph.num_v}, d>0], got {tuple(graph.coherence_v.shape)}"
            )
        if not bool(torch.isfinite(graph.coherence_v).all().item()):
            raise ValueError("coherence_v contains NaN or Inf values")

    if graph.coherence_u is not None and graph.coherence_v is not None:
        if graph.coherence_u.shape[1] != graph.coherence_v.shape[1]:
            raise ValueError(
                f"coherence_u dim {graph.coherence_u.shape[1]} != coherence_v dim {graph.coherence_v.shape[1]}"
            )

    if graph.y_u is not None:
        if not isinstance(graph.y_u, torch.Tensor) or graph.y_u.ndim != 1 or graph.y_u.shape[0] != int(graph.num_u):
            raise ValueError(f"y_u must have shape [{graph.num_u}], got {tuple(graph.y_u.shape)}")
        if int(graph.y_u.min().item()) < 0:
            raise ValueError("y_u contains negative class labels")
        if graph.num_classes is not None:
            if int(graph.num_classes) <= 0 or int(graph.y_u.max().item()) >= int(graph.num_classes):
                raise ValueError(
                    f"y_u labels exceed num_classes={graph.num_classes}: max={int(graph.y_u.max().item())}"
                )


from src.data.benchmarks import load_all_benchmarks, load_benchmark  # noqa: E402
from src.data.github_loader import load_github_graph  # noqa: E402


def load_bipartite_graph(name: str, **kwargs: Any) -> BipartiteGraphData:
    """Unified dispatcher for GitHub graphs ('github_core', 'github_full') and benchmarks."""
    norm = name.strip().lower()
    if norm in ("github_core", "core", "github_full", "full"):
        return load_github_graph(norm, **kwargs)
    if norm in ("webkb", "wisconsin", "imdb"):
        return load_benchmark(norm, **kwargs)
    raise ValueError(f"Unknown bipartite graph dataset: {name!r}")


load_dataset = load_bipartite_graph

__all__ = [
    "BipartiteGraphData",
    "load_all_benchmarks",
    "load_benchmark",
    "load_bipartite_graph",
    "load_dataset",
    "load_github_graph",
    "validate_bipartite_graph",
]
