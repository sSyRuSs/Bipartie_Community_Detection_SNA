# Data Provenance & Integrity Specification (`Attr-BiModGNN`)

- **Last Audited:** 2026-11-23 (Milestone M2 / Steps 4–5 — read-only ingestion + benchmark/feature cache verified)
- **Raw/Processed GitHub Source Policy:** Strictly **READ-ONLY**. Never modify files in `D:\Long\SNA\GitHub_Repository_Topic_SNA_Project (1)\github_repo_topic_sna\data\processed\`. Never use synthetic/demo data in `data/demo/` for research results.

---

## 1. Primary Real-World Dataset: GitHub Repository–Topic Bipartite Graph

### 1.1 Source & Retrieval Provenance
- **Source Directory (Read-Only):** `D:\Long\SNA\GitHub_Repository_Topic_SNA_Project (1)\github_repo_topic_sna\data\processed\`
- **Upstream Pipeline:** `github_repo_topic_sna/src/prepare.py` reading `data/github.db` (GitHub API crawler, `source="github_api"`).
- **Snapshot Timestamp (`manifest.json`):** `2026-11-15T00:40:57.515305+00:00`
- **Repository Creation Window:** `2018-01-01T05:40:47Z` to `2026-11-04T12:58:50Z` (`updated_at` up to `2026-11-14T14:09:01Z`; `collected_at` `2026-11-08` to `2026-11-14`).
- **Sampling Method & Bias:** Stratified discovery across 16 seed topics (`llm`, `deep-learning`, `machine-learning`, `react`, `artificial-intelligence`, `flutter`, `kubernetes`, `vue`, `computer-vision`, `devops`, `cybersecurity`, `natural-language-processing`, `data-science`, `backend`, `cloud-native`, `web-development`), recursive created-date shard splitting, sorted by stars. **Limitation:** Not a uniform random sample of all GitHub repositories.
- **Upstream Filtering (`raw_repository_count = 100,024` → `clean_repository_count = 21,555`):**
  - `duplicate_repo_id`: `0` removed
  - `no_valid_topics` (regex `^[a-z0-9][a-z0-9-]{0,49}$`): `0` removed
  - `excluded_python_topic` (`topic == "python"`): `15,835` removed
  - `below_min_stars` (`stars < 50`): `58,389` removed
  - `below_min_forks` (`forks < 10`): `4,245` removed

### 1.2 Verified File Checksums & Schemas
| File | Size (bytes) | SHA-256 | Rows × Cols | Key Columns & Types |
|---|---:|---|---:|---|
| `manifest.json` | 1,481 | `541b84d9aa1b180b44caa000f5e5c655986eff776663f62618e374528dbca55b` | — | Cleaning/sampling metadata |
| `repositories.csv` | 8,374,017 | `4d85df37f58439a5845bc63b0fee1e1af3ddd676bbefa82f900e0fb81365bbab` | 21,555 × 13 | `repo_id` (int64), `full_name` (str), `description` (str), `language` (str), `stars` (int64), `forks` (int64), `topic_count` (int64), `search_topic` (str), `topics` (str) |
| `topic_frequency.csv` | 614,560 | `702ff76755e044ba6500fb3a073076c068af5c5803f86656053c73a94a8d49e6` | 36,762 × 2 | `topic` (str), `repo_count` (int64) |
| `repo_topics.csv` | 9,221,679 | `d7afa1a0d6923752f1ebd8309be828ed3bcfa1a77330f0e7781c1d52f863cd20` | 186,200 × 3 | `repo_id` (int64), `full_name` (str), `topic` (str) |
| `raw_repositories.csv` | 43,633,619 | `c6bf0af63e5f7226c8be73f81aa683172454380458249a0305ad5d0829117856` | 100,024 | Raw pre-filter snapshot (reference only) |

### 1.3 Verified Integrity Rules & Measured Statistics
- **Mandatory CSV Parsing Rule:** All loaders **MUST** pass `keep_default_na=False` to `pandas.read_csv`.
  - Reason: `topic_frequency.csv` and `repo_topics.csv` contain a valid literal topic `"nan"` (`repo_id=730745985`, `WenjieDu/Awesome_Imputation`, `repo_count=1`), which pandas otherwise parses as `NaN`.
- **Missingness:** Only `repositories.description` has missing/empty entries (`161` empty strings `""`, `0.7469%`; handled directly by `keep_default_na=False` + defensive `.fillna("")`). All other columns have `0` missing values.
- **Duplicates & Referential Integrity:** `0` duplicate `repo_id`s, `0` duplicate `topic`s, `0` duplicate `(repo_id, topic)` edges; `100%` edge foreign-key match; `topic_count` and `repo_count` match actual bipartite edge degrees (`True`).
- **Numeric Distributions (`N = 21,555` repos):**
  - `stars`: `[50, 302,682]`, median `208.0`, mean `1,211.32` (`log1p`: mean `5.6573`, std `1.3452`)
  - `forks`: `[10, 59,338]`, median `38.0`, mean `189.18` (`log1p`: mean `3.9747`, std `1.2454`)
  - `topic_count` (Full $d_U$): `[1, 20]`, median `7.0`, mean `8.64` (`log1p`: mean `2.1370`, std `0.5105`)
  - `repo_count` (Full $d_V$): `[1, 5,894]`, median `1.0`, p75 `2.0`, p95 `12.0`, mean `5.065`
- **Language Distribution (`139` unique values = `138` known + `'Unknown'`):**
  - `'Unknown'`: `1,881` repos (`8.7265%`)
  - Top-20 known languages (`Python`, `TypeScript`, `Jupyter Notebook`, `JavaScript`, `Go`, `Dart`, `C++`, `Java`, `Vue`, `HTML`, `Rust`, `Shell`, `C#`, `C`, `PHP`, `Kotlin`, `HCL`, `CSS`, `Swift`, `R`): `18,803` repos (`87.2327%`)
  - Remaining `'Other'` (`118` tail languages): `871` repos (`4.0408%`)
  - *(Note: Top-20 by raw value counts including `'Unknown'` covers `20,610` repos = `95.6159%`; Top-20 known + `'Unknown'` covers `20,684` = `95.9592%`.)*

### 1.4 Graph Construction Configurations (`Core` vs `Full`)
| Graph Variant | Filter | Connected Components | LCC `|U|` | LCC `|V|` | LCC `|E|` | Bipartite Density |
|---|---|---:|---:|---:|---:|---:|
| **`Full graph`** (`github_full`) | Clean snapshot (all edges) | 1 | 21,555 | 36,762 | 186,200 | 0.00023498 |
| **`Core graph`** (`github_core`) | Keep topics with `repo_count >= 5`, then LCC | 1 | 21,555 | 4,584 | 141,041 | 0.00142742 |

- Core graph retains `100.00%` of repositories (`0` isolated repos dropped), `12.4694%` of topics, and `75.7470%` of edges (`d_U` in `[1, 20]` mean `6.5433`; `d_V` in `[5, 5894]` mean `30.7681`).

---

## 2. Offline Feature & Coherence Encoder Provenance
- **Input Text & Metadata Features (`X_U`, `X_V` — cached in `data/cache/`, Step 5 / M2):**
  - Encoder: `sentence-transformers/all-MiniLM-L6-v2` (384-d, ~22.7M params, Apache 2.0, `MiniLM-L6-H384-uncased` backbone).
  - `X_U` (`21,555 x 409`, `float32`): `384`-d text embedding (`f"{full_name}: {description}"` if `description != ""` else `full_name`) + `22`-d language one-hot (`top-20 known` + `'Unknown'` + `'Other'`) + `3`-d `StandardScaler([log1p(stars), log1p(forks), log1p(topic_count)])`.
  - `X_V` (`|V| x 385`, `float32`): `384`-d text embedding (`topic.replace("-", " ")`) + `1`-d `StandardScaler(log1p(deg_v))`.
- **Independent Semantic Coherence Evaluators (NEVER used in `X_U`/`X_V`):**
  - Independent Neural Encoder: `BAAI/bge-small-en-v1.5` (384-d, ~33.4M params, MIT License, 12-layer BERT + RetroMAE pre-training — zero weight/architecture overlap with `all-MiniLM-L6-v2`).
  - Non-Neural Metrics: `TF-IDF` cosine similarity (on repo text) and `NPMI` (Normalized Pointwise Mutual Information on intra-cluster topics).
- **Status:** `VERIFIED` (`data/cache/` generated 2026-11-23 via `scripts/prepare_data.py` on CUDA RTX 3050; mean cosine between `all-MiniLM-L6-v2` and `BAAI/bge-small-en-v1.5` on first 500 repos = `0.224294 < 0.98`; zero `NaN`/`Inf`).

| Cache Artifact | Size (bytes) | SHA-256 | Shape (`|U| × |V|`, `|E|`) | Feature Dims (`d_u`, `d_v`, `coh`) |
|---|---:|---|---|---|
| `data/cache/github_core.pt` | 85,703,283 | `683f68f4a4fd689fbff3b3b1138b56b4edbe1517b7bbbb741c1a4d104f906ef9` | `21,555 × 4,584`, `141,041 E` | `(409, 385, 384)` |
| `data/cache/github_full.pt` | 186,140,467 | `9dc9e23dc96a1174b9a38ef1e2f71cb3d2c00628e0e6d82c1ed856cb692733e8` | `21,555 × 36,762`, `186,200 E` | `(409, 385, 384)` |
| `data/cache/webkb.pt` | 8,184,713 | `dd8829bc19bc85abfc94ed7d8b7e5d09607d418a2012d23c59624dcb03d9219d` | `4,199 × 1,000`, `342,882 E` ($K=4$) | `(128, 128, None)` |
| `data/cache/wisconsin.pt` | 1,420,721 | `cdf0eb0ec3891b83ce14d83a0213886fa513093cb144fd5ce5152f2c2bd79d44` | `265 × 1,703`, `25,479 E` ($K=5$) | `(128, 128, None)` |
| `data/cache/imdb.pt` | 1,608,063 | `ce4b1e094abd8b929385c89d3d76ee108466c5fd775ba4f25e55f07ae56ac283` | `617 × 1,878`, `20,156 E` ($K=17$) | `(128, 128, None)` |
| `data/cache/manifest.json` | — | Generated `2026-11-23T00:49:08Z` | 5 datasets | Strict JSON (`allow_nan=False`) |

---

## 3. Public Labeled Benchmark Datasets (`data/benchmarks/`)
Used strictly for supervised co-clustering accuracy comparison (`NMI`, `ARI`, `Macro-F1`) alongside `Q_bip`, following **COIN (`arXiv:2206.00006v2`, Table 1 & Appendix B)** and **DeepCC (`dongkuanx27/Deep-Co-Clustering`, SDM 2019)**:

| Dataset | Target Filename | Source Repo | Expected `|U|` | Expected `|V|` | Expected `|E|` | Ground-Truth `K` | Status |
|---|---|---|---:|---:|---:|---:|---|
| **WebKB** | `WebKB4.mat` | `dongkuanx27/Deep-Co-Clustering` | 4,199 | 1,000 | 342,882 | **4** | `VERIFIED` (`609,528` B; SHA-256 `b1476061c365eb6fca813c2a774639d4a2f6fb2ebde07ce8525fbd8e5c3d648b`) |
| **Wisconsin** | `WebKB_wisconsin.mat` | `dongkuanx27/Deep-Co-Clustering` | 265 | 1,703 | 25,479 | **5** *(student, project, course, staff, faculty; overrides COIN p.6 typo "3")* | `VERIFIED` (`1,807,544` B; SHA-256 `181002c7f5ea5013717459b4101e9afa5bcaabbe9a036ba943bade2fe7868c84`) |
| **IMDB** | `IMDb_movies_keywords.mat` | `dongkuanx27/Deep-Co-Clustering` | 617 | 1,878 | 20,156 | **17** | `VERIFIED` (`9,274,984` B; SHA-256 `7c601ca67eef73f80f8663c62e9868cab40000d5c315cb5395b0f8e275e8a880`) |

- **Benchmark Node Features (`X_U`, `X_V`):** Structural `TruncatedSVD(n_components=128, random_state=42)` + `StandardScaler` on binarized $A > 0$ and $A^\top$ (zero external attribute leakage).
- **Step 5 Retrieval & `.mat` Inspection (2026-11-22 / 2026-11-23):**
  - **Source URLs (`master` branch):** `https://raw.githubusercontent.com/dongkuanx27/Deep-Co-Clustering/master/DeepCC/Data/{WebKB4.mat,WebKB_wisconsin.mat,IMDb_movies_keywords.mat}`.
  - **Upstream License Status:** `Unspecified (no LICENSE file in repo; GitHub API license=null; public academic reference implementation accompanying Xu et al., SDM 2019)`.
  - **`.mat` Keys & Binarization Check:** All 3 files expose keys `["fea", "gnd"]`. `WebKB4.mat` has `float64` weights `[0.0261, 5.8577]` (`is_binary=False`); `WebKB_wisconsin.mat` has `int32` binary `{1}` (`is_binary=True`, `77` zero-degree columns in `V`); `IMDb_movies_keywords.mat` has `float64` values `[1.0, 2.0]` (`is_binary=False`). Binarizing `fea > 0` yields exact COIN Table 1 edge counts (`342,882`, `25,479`, `20,156`), and 1-based `gnd` labels map cleanly to contiguous `[0..K-1]` (`K = 4, 5, 17`).
