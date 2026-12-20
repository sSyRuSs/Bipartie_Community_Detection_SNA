"""E2E tests for Area A10 (Colab/Kaggle Notebook, Packaging, & CUDA/IO Helpers)."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import nbformat
import pytest

from tests.e2e.conftest import (
    REPO_ROOT,
    SEEDS,
    compute_sha256,
    import_first_public_symbol,
    require_path,
)

NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "Attr_BiModGNN_Colab_Kaggle.ipynb"


_PYTHON_CELL_MAGICS = {"time", "timeit", "capture", "prun", "debug", "python", "python3"}
_SHELL_CAPTURE_RE = re.compile(
    r"^([A-Za-z_][A-Za-z0-9_]*(?:\s*,\s*[A-Za-z_][A-Za-z0-9_]*)*)\s*=\s*(?:!|%[A-Za-z_]).*$"
)


def _has_line_continuation(line: str) -> bool:
    s = line.rstrip()
    bs = 0
    for ch in reversed(s):
        if ch == "\\":
            bs += 1
        else:
            break
    return (bs % 2) == 1


def _advance_python_state(line: str, paren_depth: int, triple_quote: str | None) -> tuple[int, str | None]:
    i = 0
    n = len(line)
    while i < n:
        if triple_quote is not None:
            if line[i] == "\\":
                i += 2
                continue
            if line.startswith(triple_quote, i):
                triple_quote = None
                i += 3
                continue
            i += 1
            continue
        ch = line[i]
        if ch == "#":
            break
        if line.startswith('"""', i) or line.startswith("'''", i):
            triple_quote = line[i : i + 3]
            i += 3
            continue
        if ch in ('"', "'"):
            q = ch
            i += 1
            while i < n:
                if line[i] == "\\":
                    i += 2
                    continue
                if line[i] == q:
                    i += 1
                    break
                i += 1
            continue
        if ch in "([{":
            paren_depth += 1
        elif ch in ")]}":
            paren_depth = max(0, paren_depth - 1)
        i += 1
    return paren_depth, triple_quote


def _strip_ipython_magics(src: str) -> str:
    lines = src.splitlines()
    first_non_empty = next((i for i, ln in enumerate(lines) if ln.strip()), None)
    start_idx = 0
    cleaned: list[str] = []

    if first_non_empty is not None and lines[first_non_empty].lstrip().startswith("%%"):
        hdr = lines[first_non_empty].lstrip()[2:].strip()
        magic_name = hdr.split()[0].lower() if hdr else ""
        if magic_name in _PYTHON_CELL_MAGICS:
            idx = first_non_empty
            while _has_line_continuation(lines[idx]) and idx + 1 < len(lines):
                idx += 1
            start_idx = idx + 1
        else:
            return "pass"

    paren_depth = 0
    triple_quote: str | None = None
    idx = start_idx
    while idx < len(lines):
        line = lines[idx]
        stripped = line.lstrip()
        indent = line[: len(line) - len(stripped)]

        if triple_quote is None and paren_depth == 0:
            capture_match = _SHELL_CAPTURE_RE.match(stripped)
            if capture_match:
                lhs = capture_match.group(1).strip()
                while _has_line_continuation(lines[idx]) and idx + 1 < len(lines):
                    idx += 1
                cleaned.append(f"{indent}{lhs} = ''")
                idx += 1
                continue
            if stripped.startswith("%") or stripped.startswith("!"):
                while _has_line_continuation(lines[idx]) and idx + 1 < len(lines):
                    idx += 1
                cleaned.append(f"{indent}pass")
                idx += 1
                continue

        cleaned.append(line)
        paren_depth, triple_quote = _advance_python_state(line, paren_depth, triple_quote)
        idx += 1
    return "\n".join(cleaned)


# =============================================================================
# Area A10 — Colab/Kaggle Notebook & CUDA Environment (Tier 1: 5, Tier 2: 5)
# =============================================================================


@pytest.mark.milestone_m2
@pytest.mark.tier1
@pytest.mark.area_a10
def test_colab_kaggle_notebook_valid_nbformat() -> None:
    """T1-A10-01: Attr_BiModGNN_Colab_Kaggle.ipynb parses as nbformat v4 and passes ast.parse."""
    nb_path = require_path(NOTEBOOK_PATH, "M2")
    nb = nbformat.read(nb_path, as_version=4)
    assert len(nb.cells) >= 5
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    md_cells = [c for c in nb.cells if c.cell_type == "markdown"]
    assert len(code_cells) >= 3 and len(md_cells) >= 1
    for idx, cell in enumerate(code_cells):
        cleaned = _strip_ipython_magics(cell.source)
        try:
            ast.parse(cleaned)
        except SyntaxError as exc:
            pytest.fail(f"SyntaxError in notebook code cell #{idx}: {exc}")


@pytest.mark.milestone_m2
@pytest.mark.tier1
@pytest.mark.area_a10
def test_requirements_and_packaging_files_valid() -> None:
    """T1-A10-02: requirements.txt / requirements-colab.txt / pyproject.toml declare core packages."""
    req_local = require_path(REPO_ROOT / "requirements.txt", "M2")
    req_colab = require_path(REPO_ROOT / "requirements-colab.txt", "M2")
    combined = (
        req_local.read_text(encoding="utf-8") + "\n" + req_colab.read_text(encoding="utf-8")
    ).lower()
    for pkg in ("torch", "numpy", "scipy", "scikit-learn", "pandas", "sentence-transformers", "leidenalg"):
        assert pkg in combined, f"Missing required dependency {pkg!r} in requirements files"


@pytest.mark.milestone_m2
@pytest.mark.tier1
@pytest.mark.area_a10
def test_notebook_contains_cloud_gpu_and_5seed_pipeline() -> None:
    """T1-A10-03: Notebook includes CUDA check, 5 seeds [42..46], Peak VRAM logging, and output export."""
    nb = nbformat.read(require_path(NOTEBOOK_PATH, "M2"), as_version=4)
    all_code = "\n".join(c.source for c in nb.cells if c.cell_type == "code")
    assert "cuda" in all_code.lower()
    assert "max_memory_allocated" in all_code or "peak_vram" in all_code.lower()
    for seed in SEEDS:
        assert str(seed) in all_code, f"Seed {seed} missing in notebook pipeline"
    assert "experiments/outputs" in all_code.replace("\\", "/")


@pytest.mark.milestone_m2
@pytest.mark.tier1
@pytest.mark.area_a10
def test_utils_env_and_io_public_contracts(tmp_path: Path) -> None:
    """T1-A10-04: src.utils.env & src.utils.io provide deterministic seed, SHA-256, and VRAM helpers."""
    seed_fn = import_first_public_symbol(
        ("src.utils.env", "src.utils"),
        ("set_seed", "seed_everything", "fix_seed"),
        "M2",
    )
    sha_fn = import_first_public_symbol(
        ("src.utils.io", "src.utils"),
        ("compute_sha256", "sha256_file", "file_sha256"),
        "M2",
    )
    seed_fn(42)
    sample = tmp_path / "probe.bin"
    sample.write_bytes(b"attr-bimodgnn-hash-check")
    assert sha_fn(sample).lower() == compute_sha256(sample)


@pytest.mark.milestone_m2
@pytest.mark.tier1
@pytest.mark.area_a10
def test_readme_reproducibility_commands_present() -> None:
    """T1-A10-05: README.md documents data prep, Colab/Kaggle notebook workflow, and pytest commands."""
    readme = require_path(REPO_ROOT / "README.md", "M2")
    text = readme.read_text(encoding="utf-8").lower()
    assert len(text) > 300
    assert "colab" in text or "kaggle" in text
    assert "pytest" in text
    assert "experiments/outputs" in text


@pytest.mark.milestone_m2
@pytest.mark.tier2
@pytest.mark.area_a10
def test_notebook_no_unguarded_windows_paths() -> None:
    """T2-A10-01: Notebook code cells do not hardcode unguarded Windows D:\\Long\\ paths."""
    nb = nbformat.read(require_path(NOTEBOOK_PATH, "M2"), as_version=4)
    for idx, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        src = cell.source
        if "D:\\Long\\" in src or "D:/Long/" in src:
            # Only permissible if guarded by os.name == 'nt' or Path.exists() fallback
            assert ("os.name" in src or "exists()" in src or "colab" in src.lower()), (
                f"Unguarded Windows path in notebook cell #{idx}"
            )


@pytest.mark.milestone_m2
@pytest.mark.tier2
@pytest.mark.area_a10
def test_no_leaked_secrets_or_tokens_in_repo_or_notebook() -> None:
    """T2-A10-02: Zero leaked API tokens/secrets in notebooks, src/, scripts/, or README."""
    require_path(NOTEBOOK_PATH, "M2")
    secret_patterns = [
        re.compile(r"hf_[A-Za-z0-9]{15,}"),
        re.compile(r"ghp_[A-Za-z0-9]{20,}"),
        re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
        re.compile(r"ATATT[A-Za-z0-9_-]{20,}"),
        re.compile(r"KAGGLE_KEY\s*=\s*['\"][A-Za-z0-9]{12,}['\"]"),
        re.compile(r"TRELLO_TOKEN\s*=\s*['\"][A-Za-z0-9]{16,}['\"]"),
    ]
    scan_paths = [NOTEBOOK_PATH]
    for folder in ("src", "scripts"):
        d = REPO_ROOT / folder
        if d.exists():
            scan_paths.extend(d.rglob("*.py"))
    if (REPO_ROOT / "README.md").exists():
        scan_paths.append(REPO_ROOT / "README.md")

    for p in scan_paths:
        content = p.read_text(encoding="utf-8", errors="ignore")
        for pat in secret_patterns:
            assert not pat.search(content), f"Potential secret leak matching {pat.pattern!r} in {p}"


@pytest.mark.milestone_m2
@pytest.mark.tier2
@pytest.mark.area_a10
def test_env_vram_helper_cpu_vs_cuda_contract() -> None:
    """T2-A10-03: Peak VRAM helper returns 0.0 when device is CPU."""
    vram_fn = import_first_public_symbol(
        ("src.utils.env", "src.utils"),
        ("get_peak_vram_mb", "peak_vram_mb", "measure_peak_vram_mb"),
        "M2",
    )
    val = float(vram_fn("cpu"))
    assert val == 0.0


@pytest.mark.milestone_m5
@pytest.mark.tier2
@pytest.mark.area_a10
def test_notebook_no_traceback_errors_in_saved_outputs() -> None:
    """T2-A10-04: Saved notebook outputs contain zero error/OOM traceback cells."""
    require_path(REPO_ROOT / "experiments" / "outputs" / "attr_bimodgnn", "M5")
    nb = nbformat.read(require_path(NOTEBOOK_PATH, "M5"), as_version=4)
    for idx, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        for out in cell.get("outputs", []):
            assert out.get("output_type") != "error", (
                f"Saved error traceback in notebook cell #{idx}: {out.get('ename')}: {out.get('evalue')}"
            )


@pytest.mark.milestone_m2
@pytest.mark.tier2
@pytest.mark.area_a10
def test_notebook_no_legacy_dgl_0_4_pin() -> None:
    """T2-A10-05: Requirements and notebook contain zero fragile legacy DGL 0.4 / Torch 1.6 pins."""
    files = [
        require_path(REPO_ROOT / "requirements.txt", "M2"),
        require_path(REPO_ROOT / "requirements-colab.txt", "M2"),
        require_path(NOTEBOOK_PATH, "M2"),
    ]
    if (REPO_ROOT / "pyproject.toml").exists():
        files.append(REPO_ROOT / "pyproject.toml")
    for fpath in files:
        txt = fpath.read_text(encoding="utf-8")
        for bad in ("dgl==0.4", "torch==1.6", "numpy==1.16"):
            assert bad not in txt, f"Fragile legacy pin {bad!r} in {fpath}"
