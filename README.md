# Attr-BiModGNN — Direct Attributed Bipartite Graph Community Detection

Official research repository for **Attr-BiModGNN** (*Phát hiện cộng đồng trực tiếp trên đồ thị hai phía có thuộc tính bằng Mạng Nơ-ron Đồ thị tối ưu Bipartite Modularity khả vi*).

## 1. Repository Layout

- `research/`: `research_brief.md`, `methodology.md`, `methodology_addendum.md`, `approvals.md`, `research_log.md`, `evidence_matrix.csv`, `results_freeze.md`, `review_report.md`
- `literature/`: `literature_notes.md`, `literature_matrix.csv`, `pdfs/`
- `data/`: `provenance.md`, `benchmarks/` (`WebKB4.mat`, `WebKB_wisconsin.mat`, `IMDb_movies_keywords.mat`), `cache/` (`.pt` graph/feature caches + `manifest.json`)
- `src/`: `utils/` (`env.py`, `io.py`), `data/` (`github_loader.py`, `benchmarks.py`, `features.py`), `eval/`, `models/`
- `scripts/`: `prepare_data.py` and experiment/analysis runners
- `notebooks/`: `Attr_BiModGNN_Colab_Kaggle.ipynb` (Google Colab / Kaggle GPU runner)
- `experiments/outputs/`: Per-seed JSONs, aggregated `mean ± std` summaries, ablation studies, statistical tests, and figures
- `tests/`: `unit/` (module unit tests) and `e2e/` (opaque-box verification suite)

## 2. Local Setup (Windows / Linux CUDA `.venv`)

```powershell
uv venv .venv --python 3.13
uv pip install --python .venv\Scripts\python.exe torch==2.14.1+cu126 --index-url https://download.pytorch.org/whl/cu126
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 3. Google Colab / Kaggle GPU Workflow

1. Upload or clone this repository into Colab (`/content/...`) or Kaggle (`/kaggle/working/...`), and mount the read-only GitHub processed CSVs (`repositories.csv`, `topic_frequency.csv`, `repo_topics.csv`, `manifest.json`) via Drive/Dataset or `GITHUB_PROCESSED_DIR`.
2. Open `notebooks/Attr_BiModGNN_Colab_Kaggle.ipynb`.
3. Install dependencies with `pip install -q -r requirements-colab.txt` (preserving the cloud VM's preinstalled CUDA PyTorch).
4. Run all cells top-to-bottom to prepare offline caches, execute the sparse VRAM smoke check, and run the 5-seed `[42, 43, 44, 45, 46]` pipeline exporting JSON/CSV artifacts to `experiments/outputs/`.

## 4. Offline Data & Feature Preparation

```powershell
.venv\Scripts\python.exe scripts/prepare_data.py
```

This downloads & SHA-256 verifies the 3 public COIN/DeepCC `.mat` benchmarks (`webkb`, `wisconsin`, `imdb`), reads the GitHub Repo–Topic CSVs strictly read-only (`keep_default_na=False`) for `github_core` (`21,555 x 4,584`, `141,041` edges) and `github_full` (`21,555 x 36,762`, `186,200` edges), extracts `all-MiniLM-L6-v2` + metadata (`X_U`, `X_V`) and independent `BAAI/bge-small-en-v1.5` coherence embeddings, and saves cached `.pt` artifacts plus `data/cache/manifest.json`.

## 5. Verification & Tests

```powershell
# Unit tests (including CUDA/CPU sparse VRAM smoke check)
.venv\Scripts\python.exe -m pytest tests/unit -v

# Opaque-box E2E tests (source invariants & milestone gates)
.venv\Scripts\python.exe -m pytest tests/e2e -m "source_invariant or milestone_m1 or milestone_m2" -v
```
