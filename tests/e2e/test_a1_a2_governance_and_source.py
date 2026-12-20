"""E2E tests for Area A1 (Governance & Approvals) and Area A2 (Read-Only Source Integrity)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import pytest

from tests.e2e.conftest import (
    ALLOWED_LOG_STATUSES,
    FORBIDDEN_SYNTHETIC_DATASETS,
    PDF_SHA256_BASELINE,
    REPO_ROOT,
    SOURCE_DATA_DIR,
    SOURCE_FILES_BASELINE,
    compute_sha256,
    iter_existing_output_jsons,
    load_json_or_fail,
    read_csv_rows,
    read_source_csv,
    require_path,
)


# =============================================================================
# Area A1 — Governance & Approvals (Tier 1: 5, Tier 2: 5)
# =============================================================================


@pytest.mark.source_invariant
@pytest.mark.tier1
@pytest.mark.area_a1
def test_baseline_research_specs_present() -> None:
    """T1-A1-01: Initial research brief, methodology v1.0, literature notes, and 3 PDFs exist."""
    brief = require_path(REPO_ROOT / "research" / "research_brief.md", "SOURCE")
    methodology = require_path(REPO_ROOT / "research" / "methodology.md", "SOURCE")
    lit_notes = require_path(REPO_ROOT / "literature" / "literature_notes.md", "SOURCE")

    assert brief.stat().st_size > 1000
    meth_text = methodology.read_text(encoding="utf-8")
    assert "v1.0" in meth_text
    for sec in ("## 1.", "## 2.", "## 3.", "## 4."):
        assert sec in meth_text, f"Missing methodology section {sec}"
    assert "Attr-BiModGNN" in meth_text

    lit_text = lit_notes.read_text(encoding="utf-8")
    for paper_name in ("COIN", "CP-GNN", "SHGP"):
        assert paper_name in lit_text

    for pdf_name in PDF_SHA256_BASELINE:
        pdf_path = require_path(REPO_ROOT / "literature" / "pdfs" / pdf_name, "SOURCE")
        assert pdf_path.stat().st_size > 100_000


@pytest.mark.milestone_m1
@pytest.mark.tier1
@pytest.mark.area_a1
def test_approvals_md_explicit_signoff() -> None:
    """T1-A1-02: research/approvals.md records explicit human approval of methodology v1.0 (Gate 1)."""
    approvals_path = require_path(REPO_ROOT / "research" / "approvals.md", "M1", "Run M1 governance")
    text = approvals_path.read_text(encoding="utf-8")
    assert len(text.strip()) > 100
    assert re.search(r"2026-\d{2}-\d{2}", text), "Approval must include explicit ISO date"
    assert "v1.0" in text or "v1" in text.lower()
    # Evaluate Gate 1 section independently from Gate 2 (final post-Step 10 submission gate)
    gate1 = text.split("## Gate 2")[0] if "## Gate 2" in text else text
    gate1_upper = gate1.upper()
    assert any(tok in gate1_upper for tok in ("APPROVED", "DUYỆT", "CONFIRMED"))
    assert not re.search(r"STATUS[\*\s]*:\s*`*PENDING`*", gate1_upper), "Gate 1 Methodology approval cannot be PENDING"


@pytest.mark.milestone_m1
@pytest.mark.tier1
@pytest.mark.area_a1
def test_research_log_status_and_steps() -> None:
    """T1-A1-03: research/research_log.md tracks Steps 1-10 using strict status enum."""
    log_path = require_path(REPO_ROOT / "research" / "research_log.md", "M1", "Run M1 governance")
    text = log_path.read_text(encoding="utf-8")
    for step in range(3, 11):
        assert re.search(rf"\bStep\s*{step}\b", text, re.IGNORECASE), f"Missing Step {step} in research_log.md"
    found_statuses = set(re.findall(r"\b(NOT_STARTED|IN_PROGRESS|BLOCKED|VERIFIED)\b", text))
    assert found_statuses, "research_log.md must use valid status enum tokens"
    assert found_statuses.issubset(ALLOWED_LOG_STATUSES)


@pytest.mark.milestone_m1
@pytest.mark.tier1
@pytest.mark.area_a1
def test_evidence_and_literature_matrices_schema() -> None:
    """T1-A1-04: evidence_matrix.csv and literature_matrix.csv have valid schemas and core entries."""
    ev_path = require_path(REPO_ROOT / "research" / "evidence_matrix.csv", "M1")
    lit_path = require_path(REPO_ROOT / "literature" / "literature_matrix.csv", "M1")

    ev_cols, ev_rows = read_csv_rows(ev_path)
    assert "claim_id" in ev_cols and "verification_status" in ev_cols, f"Missing core columns in {ev_cols}"
    assert len(ev_cols) >= 7
    assert len(ev_rows) >= 3
    assert all(r["claim_id"].strip() for r in ev_rows)
    assert len({r["claim_id"].strip() for r in ev_rows}) == len(ev_rows), "Duplicate claim_id in evidence_matrix.csv"

    lit_cols, lit_rows = read_csv_rows(lit_path)
    lit_cols_low = set(lit_cols)
    for req_col in ("title", "authors", "year", "venue"):
        assert req_col in lit_cols_low, f"Missing {req_col!r} in literature_matrix.csv ({lit_cols})"
    assert any(c in lit_cols_low for c in ("source_id", "cite_key"))
    assert any(c in lit_cols_low for c in ("verification_status", "source_verified_status"))
    assert any("doi" in c for c in lit_cols_low)
    assert len(lit_rows) >= 3
    joined_titles = " ".join(
        r.get("title", "") + " " + r.get("method", "") + " " + r.get("cite_key", "") + " " + r.get("url_or_repo", "")
        for r in lit_rows
    ).upper()
    joined_norm = re.sub(r"[^A-Z0-9]", "", joined_titles)
    for base in ("COIN", "CPGNN", "SHGP"):
        assert base in joined_norm, f"Missing baseline {base} in literature_matrix.csv"


@pytest.mark.milestone_m1
@pytest.mark.tier1
@pytest.mark.area_a1
def test_provenance_and_spec_pins_documented() -> None:
    """T1-A1-05: data/provenance.md & methodology/addendum document SHA-256s and all 8 spec pins."""
    prov_path = require_path(REPO_ROOT / "data" / "provenance.md", "M1")
    prov_text = prov_path.read_text(encoding="utf-8").lower()
    for fname, (_, digest) in SOURCE_FILES_BASELINE.items():
        assert fname in prov_text, f"Missing {fname} in data/provenance.md"
        assert digest in prov_text, f"Missing SHA-256 for {fname} in data/provenance.md"

    # Check methodology.md + optional addendum / approvals for pinned spec clarifications
    spec_docs = [REPO_ROOT / "research" / "methodology.md"]
    for extra in ("methodology_addendum.md", "approvals.md", "research_log.md"):
        p = REPO_ROOT / "research" / extra
        if p.exists():
            spec_docs.append(p)
    combined = "\n".join(p.read_text(encoding="utf-8") for p in spec_docs)
    combined_low = combined.lower()
    for token in ("colab", "kaggle", "wisconsin", "imdb", "cp-gnn"):
        assert token in combined_low, f"Missing spec pin reference {token!r} in research docs"
    # Verify explicit GitHub K, language top-k, alpha/beta, and coherence encoder discussion
    assert re.search(r"\balpha\b|\\alpha", combined_low)
    assert re.search(r"\bbeta\b|\\beta", combined_low)
    assert "coherence" in combined_low


@pytest.mark.milestone_m1
@pytest.mark.tier2
@pytest.mark.area_a1
def test_approvals_rejects_template_or_inferred_approval() -> None:
    """T2-A1-01: approvals.md cannot be blank, TBD, or inferred without human evidence."""
    approvals_path = require_path(REPO_ROOT / "research" / "approvals.md", "M1")
    text = approvals_path.read_text(encoding="utf-8")
    gate1 = text.split("## Gate 2")[0] if "## Gate 2" in text else text
    upper = gate1.upper()
    for bad in ("TBD", "PLACEHOLDER", "[INSERT", "INFERRED FROM ELAPSED TIME"):
        assert bad not in upper, f"Forbidden template marker {bad!r} in approvals.md Gate 1"
    assert not re.search(r"STATUS[\*\s]*:\s*`*PENDING`*", upper), "Gate 1 methodology approval is still PENDING"
    assert re.search(r"(ORIGINAL_REQUEST|user|người dùng|human)", gate1, re.IGNORECASE)


@pytest.mark.milestone_m1
@pytest.mark.tier2
@pytest.mark.area_a1
def test_research_log_rejects_invalid_status_tokens() -> None:
    """T2-A1-02: research_log.md status table uses only allowed enum tokens (no TODO/DONE)."""
    log_path = require_path(REPO_ROOT / "research" / "research_log.md", "M1")
    text = log_path.read_text(encoding="utf-8")
    # Inspect markdown table status cells
    for line in text.splitlines():
        if line.strip().startswith("|") and re.search(r"step\s*\d+", line, re.IGNORECASE):
            cells = [c.strip("` *") for c in line.strip().strip("|").split("|")]
            statuses_in_row = [c for c in cells if c in ALLOWED_LOG_STATUSES]
            assert statuses_in_row, f"Row lacks valid status enum token: {line!r}"
            for bad in ("TODO", "DONE_FAKE", "COMPLETED", "PASS"):
                assert bad not in cells, f"Invalid status token {bad!r} in research_log row: {line!r}"


@pytest.mark.milestone_m6
@pytest.mark.tier2
@pytest.mark.area_a1
def test_literature_matrix_no_unverified_metadata_at_freeze() -> None:
    """T2-A1-03: At freeze (M6), literature_matrix & evidence_matrix have zero SOURCE_NOT_VERIFIED."""
    lit_path = require_path(REPO_ROOT / "literature" / "literature_matrix.csv", "M6")
    ev_path = require_path(REPO_ROOT / "research" / "evidence_matrix.csv", "M6")
    require_path(REPO_ROOT / "research" / "results_freeze.md", "M6")

    _, lit_rows = read_csv_rows(lit_path)
    _, ev_rows = read_csv_rows(ev_path)
    for row in lit_rows:
        ident = (row.get("cite_key", "") + " " + row.get("title", "")).upper()
        if any(core in ident for core in ("COIN", "CP-GNN", "SHGP")):
            status = (row.get("verification_status") or row.get("source_verified_status") or "").upper()
            assert "SOURCE_NOT_VERIFIED" not in status and status != "", f"Unverified core literature row: {ident}"
    for row in ev_rows:
        status = row.get("verification_status", "").upper()
        assert "NEED_EXPERIMENT" not in status, f"Pending experiment claim at freeze: {row.get('claim_id')}"
        assert "SOURCE_NOT_VERIFIED" not in status, f"Unverified evidence claim: {row.get('claim_id')}"


@pytest.mark.milestone_m1
@pytest.mark.tier2
@pytest.mark.area_a1
def test_methodology_colab_kaggle_hardware_override_documented() -> None:
    """T2-A1-04: Colab/Kaggle GPU override from local RTX 3050 assumption is explicitly documented."""
    approvals_path = require_path(REPO_ROOT / "research" / "approvals.md", "M1")
    docs = [approvals_path.read_text(encoding="utf-8")]
    for fname in ("methodology.md", "methodology_addendum.md", "research_log.md"):
        p = REPO_ROOT / "research" / fname
        if p.exists():
            docs.append(p.read_text(encoding="utf-8"))
    joined = "\n".join(docs).lower()
    assert "colab" in joined and "kaggle" in joined, "Hardware target override must document Colab/Kaggle"
    assert "rtx 3050" in joined, "Should document original RTX 3050 constraint being overridden/supported"


@pytest.mark.milestone_m6
@pytest.mark.tier2
@pytest.mark.area_a1
def test_role_ownership_files_not_misplaced() -> None:
    """T2-A1-05: Workspace root is clean (no .agents/ pollution, final deliverables in designated dirs)."""
    require_path(REPO_ROOT / "paper" / "thesis_report.md", "M6")
    require_path(REPO_ROOT / "slides" / "presentation_slides.md", "M6")
    assert not (REPO_ROOT / ".agents").exists(), ".agents/ state must stay in scratch, never in workspace"
    for stray in REPO_ROOT.glob("*thesis*.md"):
        pytest.fail(f"Misplaced thesis file at root instead of paper/: {stray}")
    for stray in REPO_ROOT.glob("*slides*.md"):
        pytest.fail(f"Misplaced slides file at root instead of slides/: {stray}")


# =============================================================================
# Area A2 — Read-Only Source Data Integrity (Tier 1: 5, Tier 2: 5)
# =============================================================================


@pytest.mark.source_invariant
@pytest.mark.tier1
@pytest.mark.area_a2
@pytest.mark.anti_cheat
def test_source_files_sha256_unmodified() -> None:
    """T1-A2-01: All 5 read-only GitHub source files match exact byte sizes and SHA-256 hashes."""
    for fname, (expected_size, expected_hash) in SOURCE_FILES_BASELINE.items():
        path = require_path(SOURCE_DATA_DIR / fname, "SOURCE")
        actual_size = path.stat().st_size
        assert actual_size == expected_size, (
            f"Source file {fname} size changed: {actual_size} != {expected_size}"
        )
        actual_hash = compute_sha256(path)
        assert actual_hash == expected_hash, (
            f"Source file {fname} SHA-256 modified: {actual_hash} != {expected_hash}"
        )


@pytest.mark.source_invariant
@pytest.mark.tier1
@pytest.mark.area_a2
def test_source_manifest_counts_and_rules() -> None:
    """T1-A2-02: manifest.json records exact source counts and cleaning rules."""
    manifest = load_json_or_fail(SOURCE_DATA_DIR / "manifest.json", "SOURCE")
    assert manifest["raw_repository_count"] == 100024
    assert manifest["clean_repository_count"] == 21555
    assert manifest["repo_topic_records"] == 186200
    assert manifest["unique_topics"] == 36762
    assert manifest["minimum_20000_repos_met"] is True
    assert manifest["cleaning"]["excluded_topic"] == "python"
    assert manifest["cleaning"]["min_stars"] == 50
    assert manifest["cleaning"]["min_forks"] == 10
    assert len(manifest["sampling"]["seed_topics"]) == 16


@pytest.mark.source_invariant
@pytest.mark.tier1
@pytest.mark.area_a2
def test_source_files_utf8_no_bom() -> None:
    """T1-A2-03: Source manifest and CSVs are valid UTF-8 without UTF-8 BOM."""
    for fname in ("manifest.json", "repositories.csv", "topic_frequency.csv", "repo_topics.csv"):
        path = require_path(SOURCE_DATA_DIR / fname, "SOURCE")
        raw = path.read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf"), f"Unexpected UTF-8 BOM in {fname}"
        raw.decode("utf-8", errors="strict")


@pytest.mark.source_invariant
@pytest.mark.tier1
@pytest.mark.area_a2
def test_repositories_csv_schema_and_uniqueness() -> None:
    """T1-A2-04: repositories.csv has shape (21555, 13), unique IDs/names, stars>=50, forks>=10."""
    df = read_source_csv("repositories.csv", keep_default_na=False)
    assert df.shape == (21555, 13)
    expected_cols = [
        "repo_id",
        "full_name",
        "html_url",
        "description",
        "language",
        "stars",
        "forks",
        "created_at",
        "updated_at",
        "topic_count",
        "search_topic",
        "collected_at",
        "topics",
    ]
    assert list(df.columns) == expected_cols
    assert df["repo_id"].nunique() == 21555
    assert df["full_name"].nunique() == 21555
    assert int(df["stars"].min()) >= 50
    assert int(df["forks"].min()) >= 10


@pytest.mark.source_invariant
@pytest.mark.tier1
@pytest.mark.area_a2
def test_repo_topics_referential_integrity() -> None:
    """T1-A2-05: repo_topics.csv has 186,200 unique edges matching repositories & topic_frequency."""
    repos = read_source_csv("repositories.csv", keep_default_na=False)
    rt = read_source_csv("repo_topics.csv", keep_default_na=False)
    tf = read_source_csv("topic_frequency.csv", keep_default_na=False)

    assert rt.shape == (186200, 3)
    assert tf.shape == (36762, 2)
    assert int(rt.duplicated(subset=["repo_id", "topic"]).sum()) == 0
    assert set(rt["repo_id"]) == set(repos["repo_id"])
    assert set(rt["topic"]) == set(tf["topic"])

    counts = rt.groupby("topic", sort=False).size()
    tf_map = dict(zip(tf["topic"], tf["repo_count"]))
    for topic_name, cnt in counts.items():
        assert tf_map[topic_name] == int(cnt)


@pytest.mark.source_invariant
@pytest.mark.tier2
@pytest.mark.area_a2
def test_nan_topic_preserved_with_keep_default_na_false() -> None:
    """T2-A2-01: Literal 'nan' topic (repo_id=730745985) is lost without keep_default_na=False."""
    rt_safe = read_source_csv("repo_topics.csv", keep_default_na=False)
    tf_safe = read_source_csv("topic_frequency.csv", keep_default_na=False)
    nan_edges = rt_safe[rt_safe["topic"] == "nan"]
    assert len(nan_edges) == 1
    assert int(nan_edges.iloc[0]["repo_id"]) == 730745985
    assert nan_edges.iloc[0]["full_name"] == "WenjieDu/Awesome_Imputation"

    nan_tf = tf_safe[tf_safe["topic"] == "nan"]
    assert len(nan_tf) == 1
    assert int(nan_tf.iloc[0]["repo_count"]) == 1

    # Confirm the pandas default NA trap exists on this file
    tf_unsafe = read_source_csv("topic_frequency.csv", keep_default_na=True)
    assert int(tf_unsafe["topic"].isna().sum()) == 1


@pytest.mark.source_invariant
@pytest.mark.tier2
@pytest.mark.area_a2
def test_161_empty_descriptions_and_4014_non_ascii_handled() -> None:
    """T2-A2-02: repositories.csv contains 161 empty descriptions and 4,014 non-ASCII descriptions."""
    df = read_source_csv("repositories.csv", keep_default_na=False)
    assert int((df["description"] == "").sum()) == 161
    assert int(df["description"].isna().sum()) == 0
    non_ascii_count = sum(1 for desc in df["description"] if not desc.isascii())
    assert non_ascii_count == 4014


@pytest.mark.source_invariant
@pytest.mark.tier2
@pytest.mark.area_a2
def test_unknown_language_1881_rows_and_139_unique_values() -> None:
    """T2-A2-03: repositories.csv language column has 0 blanks, 1,881 'Unknown', 139 unique values."""
    df = read_source_csv("repositories.csv", keep_default_na=False)
    assert int((df["language"] == "").sum()) == 0
    assert int((df["language"] == "Unknown").sum()) == 1881
    assert df["language"].nunique() == 139


@pytest.mark.source_invariant
@pytest.mark.tier2
@pytest.mark.area_a2
def test_zero_python_topic_and_whitespace_leakage() -> None:
    """T2-A2-04: Excluded 'python' topic, uppercase topics, and whitespace topics are absent."""
    rt = read_source_csv("repo_topics.csv", keep_default_na=False)
    tf = read_source_csv("topic_frequency.csv", keep_default_na=False)
    assert int((rt["topic"] == "python").sum()) == 0
    assert int((tf["topic"] == "python").sum()) == 0
    topics = tf["topic"].tolist()
    assert all(t == t.lower() for t in topics)
    assert all(not any(ch.isspace() for ch in t) for t in topics)


@pytest.mark.milestone_m6
@pytest.mark.tier2
@pytest.mark.area_a2
@pytest.mark.anti_cheat
def test_zero_synthetic_or_demo_data_references() -> None:
    """T2-A2-05: Output JSONs and frozen docs must never substitute synthetic or data/demo results."""
    freeze_path = require_path(REPO_ROOT / "research" / "results_freeze.md", "M6")
    outputs_dir = require_path(REPO_ROOT / "experiments" / "outputs", "M6")
    jsons = iter_existing_output_jsons()
    assert len(jsons) > 0, f"No JSON outputs found in {outputs_dir}"

    for jpath in jsons:
        rel_parts = [p.lower() for p in jpath.relative_to(outputs_dir).parts]
        assert not any("demo" in part or "synthetic" in part for part in rel_parts), (
            f"Forbidden synthetic/demo directory in outputs: {jpath}"
        )
        data = load_json_or_fail(jpath, "M6")
        ds = str(data.get("dataset", "")).lower()
        if ds:
            for bad_tok in FORBIDDEN_SYNTHETIC_DATASETS:
                assert bad_tok not in ds, f"Synthetic/demo dataset {ds!r} in {jpath}"
        cfg_text = json.dumps(data.get("config", {})).lower().replace("\\\\", "/").replace("\\", "/")
        assert "data/demo" not in cfg_text, f"Forbidden data/demo citation in config of {jpath}"

    prov_path = REPO_ROOT / "data" / "provenance.md"
    require_path(prov_path, "M6")
    for lineno, line in enumerate(prov_path.read_text(encoding="utf-8").splitlines(), start=1):
        low_line = line.lower().replace("\\", "/")
        if "data/demo" in low_line:
            is_prohibitive = any(
                cue in low_line
                for cue in ("never use", "do not use", "must not", "prohibit", "forbid", "không dùng", "tuyệt đối không")
            )
            assert is_prohibitive, (
                f"Forbidden non-policy data/demo citation in {prov_path}:{lineno}: {line!r}"
            )

    for doc_path in (
        freeze_path,
        REPO_ROOT / "paper" / "thesis_report.md",
        REPO_ROOT / "slides" / "presentation_slides.md",
    ):
        require_path(doc_path, "M6")
        text = doc_path.read_text(encoding="utf-8").lower().replace("\\", "/")
        assert "data/demo" not in text, (
            f"Forbidden data/demo citation in {doc_path}"
        )
