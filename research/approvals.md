# Human Approvals & Authorization Log (`Attr-BiModGNN`)

This file records explicit human authorization checkpoints required by the `academic-research` workflow (`Methodology Approval` prior to Steps 4–9 experiments, and `Final Thesis / Publication Approval` post-Step 10).

---

## Gate 1 — Methodology v1.0 & Steps 3–10 Execution Authorization

- **Status:** `APPROVED`
- **Approved Revision:** `research/methodology.md` (`v1.0`, dated `2026-11-22`, untouched) **augmented by** `research/methodology_addendum.md` (`v1.0-addendum`, Step 3 implementation clarifications)
- **Approval Date (UTC):** `2026-11-22T08:06:28Z`
- **Authorization Source:** Initial user dispatch message (`ORIGINAL_REQUEST.md`, `## Initial Request — 2026-11-22T08:06:28Z`, Requirements `R1`–`R4`)
- **Verbatim Evidence:**
  - *"research/methodology.md (v1.0 — dùng trực tiếp để triển khai; phần giả định phần cứng cục bộ trong tài liệu này được thay bằng môi trường triển khai trên Google Colab hoặc Kaggle)"*
  - *"Sử dụng trực tiếp `research/methodology.md` v1.0 để triển khai xuyên suốt từ Step 3 đến hết Step 10 (cập nhật môi trường triển khai mục tiêu thành Google Colab hoặc Kaggle thay cho GPU cục bộ), phân công rõ phạm vi theo các vai trò của plugin `academic-research` và ghi nhận nhật ký thực hiện."*
- **Approved Scope & Conditions:**
  1. **Direct Methodology Execution (Steps 3–10):** Implement `Attr-BiModGNN`, 4 classical baselines (`Proj-Louvain`, `Proj-Leiden`, `Spectral-CoClus`, `BiMod`), 3 deep baselines (`COIN`, `SHGP`, `CP-GNN`), and 3 ablations (`w/o Attr`, `w/o MI`, `w/o Col`) across 5 random seeds (`[42, 43, 44, 45, 46]`).
  2. **Hardware Environment Override (Dual-Stage Support):** Primary target deployment and GPU training environment is **Google Colab / Kaggle (GPU)** (via packaged `.ipynb` + `requirements-colab.txt`), replacing the local-only RTX 3050 assumption in `methodology.md` v1.0, while also supporting local **NVIDIA GeForce RTX 3050 Laptop GPU (4,096 MiB VRAM)** via a dedicated CUDA `.venv` if local CUDA setup succeeds. Every run must log `device`, `peak_vram_mb`, `sec_per_epoch`, and `total_train_sec`.
  3. **Step 3 Pinned Addendum:** All 8 implementation clarifications and 4 numerical/VRAM stability guards in `research/methodology_addendum.md` are pinned prior to Milestone M2 coding without altering `research/methodology.md` v1.0.
  4. **Data Integrity Constraint:** `D:\Long\SNA\GitHub_Repository_Topic_SNA_Project (1)\github_repo_topic_sna\data\processed\` is strictly **READ-ONLY**; synthetic/demo data must never be reported as real GitHub results. Public benchmarks (`WebKB4.mat`, `WebKB_wisconsin.mat`, `IMDb_movies_keywords.mat`), lightweight pretrained encoders (`all-MiniLM-L6-v2`, `BAAI/bge-small-en-v1.5`), and public reference implementations (`RManLuo/CP-GNN`, `kepsail/SHGP`, `dongkuanx27/Deep-Co-Clustering`) are authorized for download.

---

## Gate 1.5 — Methodology v2.0 Upgrade Authorization

- **Status:** `APPROVED`
- **Approved Revision:** `research/methodology_v2.md` (`v2.0`, dated `2026-11-23`)
- **Approval Date (UTC):** `2026-11-23T08:16:55Z`
- **Authorization Source:** Direct user approval after adversarial peer review
- **Verbatim Evidence:** *"chạy v2 đi"*
- **Approved Scope:** Implement `Attr-BiModGNN-v2` (isotropic text centering, Gated Spectral–Semantic Fusion, scale-invariant $L_{\text{col}} / (\sqrt{K}-1)$, MI warm-up), measure anisotropy & Coherence Lift, run 10-seed (`42..51`) statistical tests with Holm–Bonferroni correction, run 15% held-out inductive cold-start & few-edge generalization benchmark on `github_core`, freeze v2 outputs under `experiments/outputs_v2/`, and preserve v1.0 code/tests/outputs intact.

---

## Gate 2 — Final Thesis / Publication Submission Approval (Post-Step 10)

- **Status:** `PENDING` (`NOT_YET_REQUESTED`)
- **Required Preconditions Before Requesting Human Sign-off:**
  1. All Steps 4–9 experiments complete with 5 seeds and full telemetry in `experiments/outputs/`.
  2. `research/results_freeze.md` generated with SHA-256 hashes of all frozen output artifacts and datasets.
  3. Independent `academic_reviewer` audit (`research/review_report.md`) completed and all revision items resolved.
  4. `paper/thesis_report.md` and `slides/presentation_slides.md` completed in Vietnamese, strictly grounded in frozen `experiments/outputs/`.
  5. All Trello Steps 3–10 cards updated and moved to `Hoàn thành (Done)`.
