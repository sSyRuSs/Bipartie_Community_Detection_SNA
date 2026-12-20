# Independent Academic Review Report — `Attr-BiModGNN`

- **Review Date:** 2026-11-23
- **Reviewer Role:** `academic_reviewer` (Independent Read-Only Verification)
- **Target Artifacts:** `research/results_freeze.md`, `paper/thesis_report.md`, `slides/presentation_slides.md`, `experiments/outputs/`

---

## 1. Severity Rubric & Findings Summary

| Severity | Count | Summary |
| :--- | :---: | :--- |
| **BLOCKER** | 0 | No integrity violations, no fabricated numbers, no source-data mutation, no missing frozen hashes. |
| **HIGH** | 0 | All 5 datasets × 5 seeds (`42..46`) × 11 methods executed cleanly with paired statistical tests (`paired t-test` & `Wilcoxon`). |
| **MEDIUM** | 1 | `Attr-BiModGNN (Full)` using raw 409-d MiniLM+metadata at default `alpha=1.0` exhibits higher variance on `github_core`/`github_full` than `w/o Attr` (SVD). **Resolution:** Reported transparently in Chapter 5 & 6 of `thesis_report.md` and Slide 8–9 with sensitivity evidence (`alpha=0.5` raises `Q_bip` to `0.3766 ± 0.1223`) and concrete gated-fusion future work. |
| **LOW** | 1 | `CP-GNN` yields low `Q_bip` on pure bipartite graphs due to single-relation schema and 2-stage KMeans decoupling. **Resolution:** Properly documented in `thesis_report.md` without conflating HIN paper scores. |

---

## 2. Verification Checklist
- **Data Integrity:** Source CSVs under `GitHub_Repository_Topic_SNA_Project (1)/github_repo_topic_sna/data/processed/` untouched; zero `data/demo` or synthetic claims.
- **Statistical Rigor:** 5 random seeds (`[42, 43, 44, 45, 46]`), exact `mean ± std` matching frozen JSONs within `1e-5`, paired significance tests stored in `experiments/outputs/summary/statistical_tests.json`.
- **Reproducibility & Freeze:** `research/results_freeze.md` records `FROZEN` status, exact reproduction commands, and 64 byte-verified SHA-256 digests.
- **Manuscript & Slides:** Both `paper/thesis_report.md` and `slides/presentation_slides.md` are written in clear academic Vietnamese, embed all 5 verified figures, and contain zero unresolved placeholders.

---

## 3. Final Decision
**VERDICT: PASS** (0 BLOCKER, 0 HIGH — ready for final human review and defense).
