"""E2E tests for Area A11 (Results Freeze, Academic Review, Vietnamese Thesis/Slides, Trello)."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from tests.e2e.conftest import (
    ALL_METHODS,
    DATASETS,
    REPO_ROOT,
    SEEDS,
    TRELLO_DONE_LIST_ID,
    TRELLO_STEP_CARDS,
    compute_sha256,
    extract_markdown_numbers,
    load_json_or_fail,
    parse_freeze_sha256_entries,
    require_path,
    run_seed_json_path,
    run_summary_json_path,
)


_TELEMETRY_KEY_TOKENS: frozenset[str] = frozenset(
    {
        "sec",
        "secs",
        "second",
        "seconds",
        "time",
        "runtime",
        "vram",
        "mb",
        "memory",
        "duration",
        "latency",
    }
)


def _is_telemetry_key(key: str) -> bool:
    tokens = {tok for tok in re.split(r"[^a-z0-9]+", key.lower()) if tok}
    return bool(tokens & _TELEMETRY_KEY_TOKENS)


def _is_real_number(val: object) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _pct_tolerance(val: float) -> float:
    av = abs(val)
    if av <= 1e-6:
        return 0.0005
    if av < 0.01:
        return 0.05
    return 0.5


def _extract_nested_mean_std_pairs(
    obj: object,
    ratio_pairs: list[tuple[float, float]],
    telemetry_pairs: list[tuple[float, float]],
    parent_key: str = "",
) -> None:
    """Recursively collect (mean, std) float pairs separated into ratios vs telemetry."""
    if isinstance(obj, dict):
        means = obj.get("metrics_mean")
        stds = obj.get("metrics_std")
        if isinstance(means, dict):
            s_dict = stds if isinstance(stds, dict) else {}
            for k, mv in means.items():
                if _is_real_number(mv):
                    sv = s_dict.get(k, 0.0)
                    target = telemetry_pairs if _is_telemetry_key(str(k)) else ratio_pairs
                    target.append((float(mv), float(sv) if _is_real_number(sv) else 0.0))

        if _is_real_number(obj.get("mean")):
            sv = obj.get("std", 0.0)
            target = telemetry_pairs if _is_telemetry_key(parent_key) else ratio_pairs
            target.append((float(obj["mean"]), float(sv) if _is_real_number(sv) else 0.0))

        for k, v in obj.items():
            k_str = str(k)
            next_parent = f"{parent_key}.{k_str}" if parent_key else k_str
            if k_str.endswith("_mean") and _is_real_number(v):
                prefix = k_str[:-5]
                sv = obj.get(f"{prefix}_std", 0.0)
                target = telemetry_pairs if _is_telemetry_key(next_parent) else ratio_pairs
                target.append((float(v), float(sv) if _is_real_number(sv) else 0.0))
            if isinstance(v, (dict, list)):
                _extract_nested_mean_std_pairs(v, ratio_pairs, telemetry_pairs, parent_key=next_parent)
    elif isinstance(obj, list):
        for item in obj:
            _extract_nested_mean_std_pairs(item, ratio_pairs, telemetry_pairs, parent_key=parent_key)


def _collect_frozen_metric_pairs() -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    ratio_pairs: list[tuple[float, float]] = []
    telemetry_pairs: list[tuple[float, float]] = []
    seen_paths: set[Path] = set()

    for method, group in ALL_METHODS.items():
        for ds in DATASETS:
            p = run_summary_json_path(group, ds, method)
            if p.exists():
                seen_paths.add(p.resolve())
                s = load_json_or_fail(p, "M6")
                _extract_nested_mean_std_pairs(s, ratio_pairs, telemetry_pairs)
                for stab_key in ("stability_ari", "stability_nmi"):
                    if _is_real_number(s.get(stab_key)):
                        sv = s.get(f"{stab_key}_std", 0.0)
                        ratio_pairs.append((float(s[stab_key]), float(sv) if _is_real_number(sv) else 0.0))
                for vram_key in ("peak_vram_mb_max", "peak_vram_mb_mean", "peak_vram_mb"):
                    if _is_real_number(s.get(vram_key)):
                        vram_std = s.get("peak_vram_mb_std", 0.0)
                        telemetry_pairs.append(
                            (
                                float(s[vram_key]),
                                float(vram_std) if _is_real_number(vram_std) else 0.0,
                            )
                        )

            # Also collect raw 5-seed telemetry mean ± std (total_train_sec, sec_per_epoch, peak_vram_mb)
            seed_docs = []
            for seed in SEEDS:
                sp = run_seed_json_path(group, ds, method, seed)
                if sp.exists():
                    seen_paths.add(sp.resolve())
                    seed_docs.append(load_json_or_fail(sp, "M6"))
            if len(seed_docs) == len(SEEDS):
                for t_key in ("total_train_sec", "sec_per_epoch", "peak_vram_mb"):
                    vals = [
                        float(sd[t_key])
                        for sd in seed_docs
                        if sd.get(t_key) is not None and _is_real_number(sd[t_key])
                    ]
                    if len(vals) == len(SEEDS):
                        arr = np.asarray(vals, dtype=np.float64)
                        mean_v = float(arr.mean())
                        telemetry_pairs.append((mean_v, float(arr.std(ddof=0))))
                        telemetry_pairs.append((mean_v, float(arr.std(ddof=1))))

    for extra_dir in (
        REPO_ROOT / "experiments" / "outputs" / "summary",
        REPO_ROOT / "experiments" / "outputs" / "ablations",
    ):
        if extra_dir.exists():
            for jf in sorted(extra_dir.rglob("*.json")):
                if jf.resolve() in seen_paths:
                    continue
                doc = load_json_or_fail(jf, "M6")
                _extract_nested_mean_std_pairs(doc, ratio_pairs, telemetry_pairs)
    return ratio_pairs, telemetry_pairs


def _number_matches_any_frozen(val: float, frozen_vals: list[float]) -> bool:
    for fv in frozen_vals:
        if abs(val - fv) <= 0.005:
            return True
        if abs(val - fv * 100.0) <= _pct_tolerance(fv):
            return True
    return False


# =============================================================================
# Area A11 — Freeze, Review, Thesis, Slides & Trello (Tier 1: 5, Tier 2: 5)
# =============================================================================


@pytest.mark.milestone_m6
@pytest.mark.tier1
@pytest.mark.area_a11
def test_results_freeze_md_complete_and_sha256_format() -> None:
    """T1-A11-01: research/results_freeze.md records FROZEN status, seeds, commands, and SHA-256 table."""
    freeze_path = require_path(REPO_ROOT / "research" / "results_freeze.md", "M6")
    text = freeze_path.read_text(encoding="utf-8")
    assert "FROZEN" in text.upper() or "ĐÓNG BĂNG" in text.upper()
    for seed in SEEDS:
        assert str(seed) in text, f"Seed {seed} missing from results_freeze.md"
    entries = parse_freeze_sha256_entries(text)
    assert len(entries) >= 10, f"Expected >= 10 SHA-256 frozen entries, found {len(entries)}"


@pytest.mark.milestone_m6
@pytest.mark.tier1
@pytest.mark.area_a11
def test_academic_review_report_pass_verdict() -> None:
    """T1-A11-02: research/review_report.md uses severity rubric and concludes PASS (0 blockers)."""
    rev_path = require_path(REPO_ROOT / "research" / "review_report.md", "M6")
    text = rev_path.read_text(encoding="utf-8")
    upper = text.upper()
    assert any(sev in upper for sev in ("BLOCKER", "HIGH", "MEDIUM", "LOW"))
    assert "PASS" in upper
    # Ensure final verdict is not REVISION_REQUIRED
    last_tail = upper[-600:]
    assert "PASS" in last_tail and "VERDICT: REVISION_REQUIRED" not in last_tail


@pytest.mark.milestone_m6
@pytest.mark.tier1
@pytest.mark.area_a11
def test_vietnamese_thesis_report_structure() -> None:
    """T1-A11-03: paper/thesis_report.md exists in Vietnamese with required sections, tables, & figures."""
    thesis = require_path(REPO_ROOT / "paper" / "thesis_report.md", "M6")
    text = thesis.read_text(encoding="utf-8")
    assert len(text) > 5000, "Thesis report is too short"
    low = text.lower()
    # Vietnamese diacritics check
    assert any(ch in text for ch in ("ă", "â", "đ", "ê", "ô", "ơ", "ư", "ế", "ộ", "ả"))
    for topic in ("attr-bimodgnn", "coin", "shgp", "cp-gnn", "ablation"):
        assert topic in low, f"Missing {topic!r} in thesis_report.md"
    assert "![" in text, "Thesis report must embed visualization figures"
    assert "|" in text and ("±" in text or "+/-" in text), "Thesis must include mean ± std result tables"


@pytest.mark.milestone_m6
@pytest.mark.tier1
@pytest.mark.area_a11
def test_vietnamese_presentation_slides_structure() -> None:
    """T1-A11-04: slides/presentation_slides.md is a >=10-slide Vietnamese deck covering RQ1-RQ3."""
    slides = require_path(REPO_ROOT / "slides" / "presentation_slides.md", "M6")
    text = slides.read_text(encoding="utf-8")
    assert any(ch in text for ch in ("ă", "â", "đ", "ê", "ô", "ơ", "ư", "ế", "ộ", "ả"))
    slide_breaks = [line for line in text.splitlines() if line.strip() == "---"]
    assert len(slide_breaks) >= 9, f"Expected >= 10 slides (>=9 '---' breaks), found {len(slide_breaks)}"
    low = text.lower()
    for token in ("rq1", "rq2", "rq3", "attr-bimodgnn"):
        assert token in low, f"Missing {token!r} in presentation_slides.md"


@pytest.mark.milestone_m6
@pytest.mark.tier1
@pytest.mark.area_a11
def test_trello_progression_evidence_steps_3_to_10() -> None:
    """T1-A11-05: research_log.md / trello audit documents all 8 cards (Steps 3-10) in Done & VERIFIED."""
    require_path(REPO_ROOT / "research" / "results_freeze.md", "M6")
    log_path = require_path(REPO_ROOT / "research" / "research_log.md", "M6")
    log_text = log_path.read_text(encoding="utf-8")
    docs = [log_text]
    for cand in ("trello_audit.md", "trello_sync.md", "approvals.md"):
        p = REPO_ROOT / "research" / cand
        if p.exists():
            docs.append(p.read_text(encoding="utf-8"))
    combined = "\n".join(docs)
    for step_name, card_id in TRELLO_STEP_CARDS.items():
        assert card_id in combined or (
            re.search(rf"{step_name}.*(?:Done|Hoàn thành)", combined, re.IGNORECASE) is not None
        ), f"Missing Trello Done evidence for {step_name} ({card_id})"
    assert TRELLO_DONE_LIST_ID in combined or "hoàn thành" in combined.lower() or "done" in combined.lower()
    # Check each table row individually (no re.DOTALL cross-row leakage)
    for step in range(3, 11):
        row_matches = [
            line
            for line in log_text.splitlines()
            if line.strip().startswith("|") and re.search(rf"\bStep\s*{step}\b", line, re.IGNORECASE)
        ]
        assert row_matches and any("VERIFIED" in row for row in row_matches), (
            f"Step {step} row is not VERIFIED in research_log.md"
        )


@pytest.mark.milestone_m6
@pytest.mark.tier2
@pytest.mark.area_a11
@pytest.mark.anti_cheat
def test_results_freeze_sha256_matches_disk_anti_cheat() -> None:
    """T2-A11-01: Every (path, sha256) in results_freeze.md exists on disk and matches byte-for-byte."""
    freeze_path = require_path(REPO_ROOT / "research" / "results_freeze.md", "M6")
    entries = parse_freeze_sha256_entries(freeze_path.read_text(encoding="utf-8"))
    assert entries, "No SHA-256 entries parsed from research/results_freeze.md"
    for rel_path, expected_hash in entries:
        target = REPO_ROOT / rel_path
        require_path(target, "M6", f"Frozen artifact listed in results_freeze.md: {rel_path}")
        actual_hash = compute_sha256(target)
        assert actual_hash == expected_hash, (
            f"Freeze SHA-256 mismatch for {rel_path}: disk={actual_hash} != freeze={expected_hash}"
        )


@pytest.mark.milestone_m6
@pytest.mark.tier2
@pytest.mark.area_a11
def test_thesis_and_slides_no_unresolved_placeholders() -> None:
    """T2-A11-02: Final thesis and slides contain zero unresolved NEED_EXPERIMENT/TODO/TBD markers."""
    for doc_path in (
        REPO_ROOT / "paper" / "thesis_report.md",
        REPO_ROOT / "slides" / "presentation_slides.md",
    ):
        require_path(doc_path, "M6")
        text = doc_path.read_text(encoding="utf-8")
        for bad in ("NEED_EXPERIMENT:", "NEED_SOURCE:", "SOURCE_NOT_VERIFIED", "REVISION_REQUIRED", "TBD", "TODO"):
            assert bad not in text, f"Unresolved placeholder {bad!r} in {doc_path}"


@pytest.mark.milestone_m6
@pytest.mark.tier2
@pytest.mark.area_a11
@pytest.mark.anti_cheat
def test_thesis_and_slides_numbers_match_frozen_outputs() -> None:
    """T2-A11-03: Mean ± std table values in thesis and slides trace directly to frozen JSON summaries."""
    thesis = require_path(REPO_ROOT / "paper" / "thesis_report.md", "M6").read_text(encoding="utf-8")
    slides = require_path(REPO_ROOT / "slides" / "presentation_slides.md", "M6").read_text(encoding="utf-8")
    ratio_pairs, telemetry_pairs = _collect_frozen_metric_pairs()
    assert ratio_pairs or telemetry_pairs, "No frozen summary metrics found under experiments/outputs/"

    # Verify every 'mean ± std' pair in markdown tables matches a frozen summary pair
    pm_pattern = re.compile(r"(-?\d+\.\d+)\s*(%?)\s*(?:±|\+/-)\s*(\d+\.\d+)\s*(%?)")
    for doc_name, doc_text in (("thesis_report.md", thesis), ("presentation_slides.md", slides)):
        matches = pm_pattern.findall(doc_text)
        assert len(matches) >= 5, f"Expected >= 5 'mean ± std' result entries in {doc_name}"
        for m_str, m_pct, s_str, s_pct in matches:
            m_val, s_val = float(m_str), float(s_str)
            has_pct = bool(m_pct or s_pct)
            matched_ratio = any(
                (not has_pct and abs(m_val - fm) <= 0.005 and abs(s_val - fs) <= 0.005)
                or (
                    (has_pct or (abs(m_val) > 1.0 and abs(fm) > 0.005))
                    and abs(m_val - fm * 100.0) <= _pct_tolerance(fm)
                    and abs(s_val - fs * 100.0) <= _pct_tolerance(fs)
                )
                for fm, fs in ratio_pairs
            )
            matched_telemetry = not has_pct and any(
                (abs(m_val - fm) <= (0.005 if abs(fm) < 1.0 else 0.05))
                and (abs(s_val - fs) <= (0.005 if abs(fm) < 1.0 else 0.05))
                for fm, fs in telemetry_pairs
            )
            assert matched_ratio or matched_telemetry, (
                f"Untraced or altered table number {m_val}{m_pct} ± {s_val}{s_pct} "
                f"in {doc_name} (not in frozen summaries)"
            )

    # Also ensure key Attr-BiModGNN github_core q_bip appears in thesis
    core_sum = load_json_or_fail(run_summary_json_path("attr_bimodgnn", "github_core", "attr_bimodgnn"), "M6")
    core_qbip = float(core_sum["metrics_mean"]["q_bip"])
    thesis_nums = extract_markdown_numbers(thesis)
    assert any(_number_matches_any_frozen(num, [core_qbip]) for num in thesis_nums), (
        f"Attr-BiModGNN github_core q_bip={core_qbip:.4f} not cited in thesis_report.md"
    )


@pytest.mark.milestone_m6
@pytest.mark.tier2
@pytest.mark.area_a11
def test_thesis_and_slides_all_image_links_resolve() -> None:
    """T2-A11-04: Every Markdown image link ![...](path) in thesis and slides resolves on disk."""
    img_re = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")
    for doc_path in (
        REPO_ROOT / "paper" / "thesis_report.md",
        REPO_ROOT / "slides" / "presentation_slides.md",
    ):
        require_path(doc_path, "M6")
        links = img_re.findall(doc_path.read_text(encoding="utf-8"))
        assert links, f"No figure links found in {doc_path}"
        for raw_link in links:
            rel = raw_link.strip().split()[0]
            cand = (doc_path.parent / rel).resolve()
            if not cand.exists():
                cand = (REPO_ROOT / rel).resolve()
            assert cand.exists() and cand.stat().st_size > 0, (
                f"Broken image link {raw_link!r} in {doc_path}"
            )


@pytest.mark.milestone_m6
@pytest.mark.tier2
@pytest.mark.area_a11
@pytest.mark.anti_cheat
def test_thesis_and_slides_no_synthetic_data_claims() -> None:
    """T2-A11-05: Thesis & slides reference real 21,555 GitHub repos & benchmarks, never data/demo."""
    for doc_path in (
        REPO_ROOT / "paper" / "thesis_report.md",
        REPO_ROOT / "slides" / "presentation_slides.md",
    ):
        text = require_path(doc_path, "M6").read_text(encoding="utf-8")
        low = text.lower()
        assert "data/demo" not in low and "data\\demo" not in low
        assert "21.555" in text or "21,555" in text or "21555" in text, (
            f"{doc_path} must cite real GitHub 21,555 repositories count"
        )
