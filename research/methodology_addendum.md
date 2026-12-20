# Methodology v1.0 Implementation Addendum (`Attr-BiModGNN`)

- **Version:** `v1.0-addendum` (2026-11-22, Milestone M1 / Step 3)
- **Purpose:** Pin all 8 implementation specifications, 4 numerical/VRAM stability guards, and literature errata notes required to execute `research/methodology.md` (`v1.0`, kept untouched) reproducibly across Milestones M2–M6.

---

## 1. Pinned Implementation Clarifications (i)–(viii)

### (i) GitHub Cluster Count `K`, Sweep, Auto-`K` Comparison & Cross-Side Alignment
- **Primary `K`:** $K = 16$ on both `github_core` and `github_full` (grounded in the 16 stratified `seed_topics` in `manifest.json`).
- **Sensitivity Sweep:** $K \in \{8, 12, 16, 20\}$ across all 5 seeds (`[42, 43, 44, 45, 46]`) on `github_core` (and reported on `github_full` for scaling/sensitivity verification).
- **Auto-`K` Baselines (`Proj-Louvain`, `Proj-Leiden`, `BiMod`):** Run at default resolution $\gamma = 1.0$; log exact auto-determined `k_u`, `k_v`, non-empty cluster counts, and cluster-size entropy alongside fixed-$K$ methods.
- **Cross-Side Cluster Alignment (`Proj-Louvain`, `Proj-Leiden`):** Because unipartite projections cluster $U$ and $V$ independently with arbitrary IDs, align each $V$-cluster $l$ to a $U$-cluster before computing $Q_{\text{bip}}$, intra-edge ratio, and conductance:
  - When $|C_V^{\text{id}}| = |C_U^{\text{id}}|$, use **Hungarian matching** (`scipy.optimize.linear_sum_assignment`) maximizing cross-cluster edge counts $E_{kl}$; otherwise map each $V$-cluster $l \mapsto \arg\max_k E_{kl}$ deterministically (lowest-$k$ tie-break).

### (ii) Exact `X_U` / `X_V` Encoding, CSV Mapping & `keep_default_na=False`
- **Mandatory CSV Parsing Rule:** All loaders reading `repositories.csv`, `topic_frequency.csv`, and `repo_topics.csv` **MUST** pass `keep_default_na=False` to `pandas.read_csv`. Reason: the literal topic string `"nan"` exists (`repo_id=730745985`, `WenjieDu/Awesome_Imputation`, `repo_count=1`), which default pandas `NA` parsing turns into `NaN`.
- **CSV Column Mapping:** Map `methodology.md` §2.1 `primary_language` $\to$ CSV column `language`, and `name` $\to$ CSV column `full_name`.
- **Missing Descriptions:** Exactly `161` rows (`0.7469%`) have empty `description == ""`. Format repo text as `f"{full_name}: {description}"` when `description != ""`, else `full_name` (with defensive `.fillna("")`).
- **Repository Features $X_U \in \mathbb{R}^{21,555 \times 409}$ (`float32`, identical across `Core` and `Full`):**
  - `384-d`: `sentence-transformers/all-MiniLM-L6-v2` L2-normalized embedding of `text_u`.
  - `22-d`: One-hot encoding of `language` (`139` unique values): **top-20 known languages** excluding `"Unknown"` (`Python`, `TypeScript`, `Jupyter Notebook`, `JavaScript`, `Go`, `Dart`, `C++`, `Java`, `Vue`, `HTML`, `Rust`, `Shell`, `C#`, `C`, `PHP`, `Kotlin`, `HCL`, `CSS`, `Swift`, `R` — `87.2327%`) + **`"Unknown"`** (`1,881` repos, `8.7265%`) + **`"Other"`** (`118` tail languages, `871` repos, `4.0408%`).
  - `3-d`: `StandardScaler` fit on `[log1p(stars), log1p(forks), log1p(topic_count)]` (where `topic_count` from `repositories.csv` keeps $X_U$ invariant between `Core` and `Full`).
- **Topic Features $X_V \in \mathbb{R}^{|V| \times 385}$ (`float32`):**
  - `384-d`: `sentence-transformers/all-MiniLM-L6-v2` L2-normalized embedding of `topic.replace("-", " ")`.
  - `1-d`: `StandardScaler` fit on `[log1p(degree_v)]` computed on the active graph (`github_core` or `github_full`).
- **Benchmarks (`WebKB`, `Wisconsin`, `IMDB`) & `BiModGNN (w/o Attr)`:**
  - `TruncatedSVD(n_components=128, random_state=42)` on $A$ (for $U$) and $A^\top$ (for $V$), followed by `StandardScaler`, yielding $d_U = d_V = 128$ (`float32`).
  - Note: Because `.mat` benchmarks lack external text attributes, RQ2's attribute ablation (`Full` vs `w/o Attr`) is evaluated on `GitHub Repo–Topic`, whereas loss ablations (`w/o MI`, `w/o Col`) are evaluated on all 5 datasets.

### (iii) Default Hyperparameters & Optimization Schedule
- **Optimizer & Schedule:** `Adam(lr=0.005, weight_decay=1e-4)`, fixed `epochs=200`, gradient clipping `torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)`.
- **Encoder (`Attr-BiModGNN`):** Hidden dim $d = 128$, $L = 2$ Post-LN residual layers:
  $$H_U^{(0)} = \text{LayerNorm}(\text{ReLU}(X_U W_{U,0})), \quad H_V^{(0)} = \text{LayerNorm}(\text{ReLU}(X_V W_{V,0}))$$
  $$H_U^{(l)} = \text{LayerNorm}\!\left(H_U^{(l-1)} + \text{Dropout}_{0.3}\!\left(\text{ReLU}\!\left([H_U^{(l-1)} \,\|\, \tilde{A} H_V^{(l-1)}] W_U^{(l)}\right)\right)\right)$$
  (and symmetrically for $H_V^{(l)}$ with $\tilde{A}^\top$).
- **Co-Clustering Heads:** 2-layer MLPs $f_U, f_V$: `Linear(128, 128) -> ReLU -> Dropout(0.3) -> Linear(128, K)`, softmax temperature $\tau = 1.0$.
- **Loss Weights:** Default **`alpha = 1.0`**, **`beta = 0.1`**. Sensitivity sweep across 5 seeds: $\alpha \in \{0.5, 1.0, 2.0\}$ (at $\beta = 0.1$) and $\beta \in \{0.0, 0.1, 0.5\}$ (at $\alpha = 1.0$).

### (iv) `IMDB` & Public Benchmark Alignment
- Standardize the 3 labeled bipartite benchmarks on the **COIN / DeepCC (`dongkuanx27/Deep-Co-Clustering`, Xu et al., SDM 2019)** `.mat` suite:
  - `WebKB4.mat`: $|U| = 4,199,\; |V| = 1,000,\; |E| = 342,882$, $K = 4$ classes.
  - `WebKB_wisconsin.mat`: $|U| = 265,\; |V| = 1,703,\; |E| = 25,479$, $K = 5$ classes.
  - `IMDb_movies_keywords.mat`: $|U| = 617,\; |V| = 1,878,\; |E| = 20,156$, $K = 17$ classes (movie descriptions $\times$ keywords).
- **Explicit Distinction:** This 617-movie 17-class bipartite graph is distinct from the 4-type HIN `IMDB` datasets in `CP-GNN` (4,275 movies, 3 classes) and `SHGP` (3,328 movies, 4 classes); published HIN numbers from those papers must never be conflated with `IMDb_movies_keywords.mat` results.
- *(Step 5 `.mat` inspection guard)*: Verify whether `.mat` edge matrices are binary or weighted; binarize ($A > 0$) if needed for unweighted $Q_{\text{bip}}$ parity and record exact `.mat` keys/SHA-256 in `data/provenance.md`.

### (v) `Wisconsin` Ground-Truth `K = 5`
- Pin **`K = 5`** (`student`, `project`, `course`, `staff`, `faculty`) per `COIN_2206.00006v2.pdf` Table 1 (p. 5), §4.4 (p. 8), Fig. 2b (p. 9), Table 7 (p. 15), and Appendix B (p. 15).
- Record that COIN §4.1 (p. 6) `"4, 3, 17"` is a typographic error in the original paper. Assert `len(unique(y_u)) == 5` at benchmark ingestion.

### (vi) `CP-GNN` $V$-Side Cluster Assignment Rule
- `CP-GNN` (`arXiv:2109.02058v1`) clusters only primary nodes $U$ via post-hoc $k$-Means on $Z_U$, while Eq. (6) (p. 5) transforms auxiliary embeddings via $Z_V = \text{ReLU}(A_{UV}^\top Z_U W + B)$ (equivalently $\text{ReLU}(A_{VU} Z_U W + B)$).
- **Primary Rule (Pinned):** Run `KMeans(n_clusters=K, n_init=10, random_state=seed)` on L2-normalized $Z_U$ and independently on L2-normalized $Z_V = \text{ReLU}(A_{UV}^\top Z_U W + B)$, then bijectively align $V$-cluster IDs to $U$-cluster IDs via **Hungarian matching** (`scipy.optimize.linear_sum_assignment`) maximizing cross-cluster edge counts $\sum_k M_{k,\pi(k)}$, where $M = P_U^\top A P_V \in \mathbb{R}^{K\times K}$.
- **Sensitivity Check:** Also evaluate $U$-neighbor majority vote ($\hat{y}_v = \arg\max_k \sum_{u \in N(v)} \mathbf{1}(\hat{y}_u = k)$, deterministic lowest-$k$ tie-break) on GitHub to verify $Q_{\text{bip}}$ robustness. (Note: `NMI`/`ARI`/`Macro-F1` on labeled benchmarks depend solely on `pred_u`.)

### (vii) Independent Semantic Coherence Encoder & Exact Formula
- **Primary Independent Neural Encoder:** `BAAI/bge-small-en-v1.5` (384-d L2-normalized, ~33.4M params, 12-layer BERT + RetroMAE/BGE contrastive pretraining, MIT License) — architecturally and pretraining-wise independent from `all-MiniLM-L6-v2` (22.7M params, 6-layer MiniLM) and **strictly excluded** from $X_U, X_V$ training inputs.
- **Complementary Model-Free Metrics:** `tfidf_coh_u` (TF-IDF cosine similarity on repo text) and `topic_npmi` (Normalized Pointwise Mutual Information over intra-cluster topic pairs).
- **Exact $O(n \cdot d)$ Centroid Coherence Formula:** Given L2-normalized embeddings $e_u, e_v$ and non-empty cluster $k$ with $n_k = |U_k|, m_k = |V_k|$ and cluster means $\bar{e}_{U,k}, \bar{e}_{V,k}$:
  - $\text{coh}_U(k) = \frac{n_k \|\bar{e}_{U,k}\|_2^2 - 1}{n_k - 1}$ (for $n_k \ge 2$), size-weighted across clusters; similarly $\text{coh}_V(k)$ (for $m_k \ge 2$).
  - Cross-side coherence: $\text{coh}_{UV}(k) = \bar{e}_{U,k}^\top \bar{e}_{V,k}$ (for $n_k \ge 1, m_k \ge 1$), weighted by $(n_k + m_k)$.
  - Primary scalar: `semantic_coherence = 0.5 * (coh_u + coh_uv)`. Also log `coh_u`, `coh_v`, `coh_uv`, `tfidf_coh_u`, `topic_npmi`.

### (viii) Target Environment & Execution Telemetry
- **Dual-Stage Target:**
  1. **Primary Deployment Target:** **Google Colab / Kaggle GPU** (per `ORIGINAL_REQUEST.md` override), packaged in `notebooks/Attr_BiModGNN_Colab_Kaggle.ipynb` + `requirements-colab.txt`.
  2. **Local GPU Verification Target:** **NVIDIA GeForce RTX 3050 Laptop GPU (4,096 MiB VRAM, CUDA 13.3 UMD)** via a dedicated project `.venv` (noting system Python `3.13.15` currently has CPU-only `torch 2.14.1+cpu`).
- **Mandatory Telemetry in Every Run JSON:** Record `device`, `peak_vram_mb` (`torch.cuda.max_memory_allocated() / 1024**2` on CUDA, `0.0` on CPU), `sec_per_epoch` (`null` for non-iterative methods), and `total_train_sec`.

---

## 2. Numerical & VRAM Stability Guards (Required in `src/models/attr_bimodgnn.py` & `src/eval/metrics.py`)

1. **Sparse `P_KL` without $[|E|, K, K]$ Blowup:** Never materialize edge-wise $[|E|, K, K]$ outer products (~298 MB at $|E|=186,200, K=20$). Compute `A_CV = torch.sparse.mm(A_sparse, C_V)` ($[n, K]$, < 2 MB) followed by `P_KL = (C_U.T @ A_CV) / float(M)` in $O(|E|\cdot K)$ time.
2. **Prevent `int32` $M^2$ Overflow:** On `github_full`, $M = 186,200 \implies M^2 = 34,670,440,000 > 2^{31}-1$. Compute the null-model term in `float32`/`float64` via `torch.dot(s_U / float(M), s_V / float(M))`, with `M = max(float(num_edges), 1.0)`.
3. **Zero-Degree Clamp in $\tilde{A}$:** Clamp $\tilde{d}_U = \max(d_U, 1.0)$, $\tilde{d}_V = \max(d_V, 1.0)$ before computing `.pow(-0.5)` for $\tilde{A} = D_U^{-1/2} A D_V^{-1/2}$ so `0 * inf = NaN` cannot occur, while keeping raw $d_U, d_V$ inside $Q_{\text{bip}}$.
4. **Log-Domain Guard in $\mathcal{L}_{\text{mi}}$:** Clamp `P_KL = P_KL.clamp_min(0.0) + 1e-12` and `(p_U[:, None] * p_V[None, :]).clamp_min(0.0) + 1e-12` prior to `torch.log` to eliminate float32 negative-zero roundoff NaNs.

---

## 3. Literature Audit Errata Preserved for Reference

- **Barber (2007) vs. "Barber (2010)":** `methodology.md` §3.1 writes `"Barber (2007/2010)"`. Verified canonical reference is **Barber (2007)** (*Phys. Rev. E* 76(6):066102, DOI `10.1103/PhysRevE.76.066102`). `"Barber (2010)"` is `SOURCE_NOT_VERIFIED` (likely conflated with Liu & Murata 2010).
- **COIN (`arXiv:2206.00006v2`) Formula & Typo Notes:** Eq. (2) (p. 3) writes a positive exponential ratio $\frac{e^{\mathcal{S}(\mathbf{u},\mathbf{v})}}{e^{\mathcal{S}(\mathbf{u},\mathbf{v})}+e^{\mathcal{S}(\mathbf{u},\mathbf{v}')}}$ rather than $-\log$; p. 6 prints $\mathbf{W}_2 \in \mathbb{R}^{d \times d}$ for scalar $\mathcal{S}(\mathbf{u},\mathbf{v})$ (implementation uses $\mathbb{R}^{1 \times d}$); p. 6 `"4, 3, 17"` Wisconsin typo is overridden by $K=5$.
- **SHGP (`arXiv:2210.10462v2`) PDF Note:** The local 12-page arXiv v2 PDF prints `Preprint. Under review.` and omits Appendices A.1/A.2 referenced on p. 5; publication at **NeurIPS 2022** (`openreview.net/forum?id=fBU4qsM6Fkf`, repo `kepsail/SHGP`) is externally verified.
