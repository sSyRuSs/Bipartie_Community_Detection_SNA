# Results Freeze V3 — GitHub 100K Scale-Up & Kaggle Tesla T4 Verification

- **Freeze Date:** 2026-11-26
- **Status:** `FROZEN_VERIFIED`
- **Source Database (Strictly Read-Only):** `D:\Long\SNA\GitHub_Repository_Topic_SNA_Project (1)\github_repo_topic_sna\data\github.db` (`SHA-256: 66a7c6d2f9ebd039...`)
- **Scale-Up Script:** `scripts/prepare_github_100k.py` and `scripts/run_100k_experiments.py`

## 1. Frozen Artifacts & SHA-256 Hashes

| Artifact | Path | SHA-256 |
| :--- | :--- | :--- |
| `v2_100k_summary.json` | `experiments/outputs_100k/v2_100k_summary.json` | `8c70fa666d8710ef2ffca0acae898893c3ebc4ad956605cd56820789cdc86f3a` |
| `fig7_github_100k_scalability.png` | `experiments/outputs_100k/fig7_github_100k_scalability.png` | `fd5d4576f6a4d59e59bda1cf888826b46efe541900a37d10e4c89014d3da1955` |
| `github_100k_core.pt` | `data/cache/github_100k_core.pt` | `2681b96b3c31528c18b5ec02f2cd7d1c839dca60f53a919c170ee0eebecb366a` |
| `github_100k_full.pt` | `data/cache/github_100k_full.pt` | `34646287df07ff3b49da933582cf04b53dfb65dcbda1b15942c2ad59a786e141` |
| `v2_kaggle_full_summary.json` | `experiments/outputs_v2/v2_kaggle_full_summary.json` | Verified 355-file Kaggle Tesla T4 archive (`kaggle_t4_full_350seeds_backup.zip`) |

## 2. One-Mode Projection Clique Explosion at 100K Scale

| Dataset | $\|U\|$ (Repos) | $\|V\|$ (Topics) | $\|E\|$ (Bipartite Edges) | Projected U–U Edges ($A A^T$) | Edge Blowup Factor | Raw Text Cosine | Centered Text Cosine |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `github_100k_core` | 100,024 | 14,450 | 679,167 | **1,055,576,527** (1.055B) | **1,554.22×** | 0.1318 | +0.0014 |
| `github_100k_full` | 100,024 | 97,881 | 798,055 | **1,055,591,633** (1.055B) | **1,322.71×** | 0.1306 | -0.0008 |

- **Empirical Breakdown of One-Mode Projection (`Proj-Louvain` / `Proj-Leiden`):** Constructing a 1.055-billion-edge undirected graph in `igraph`/NetworkX requires >40 GB RAM (`OOM`), whereas our sparse $O(|E|\cdot K)$ `Attr-BiModGNN-v2` trains 200 epochs directly on the bipartite edges in `33.6s` (`1,755.3 MB` VRAM on Core) and `54.0s` (`2,929.1 MB` VRAM on Full).

## 3. 100K Comparison Results — Full 10 Seeds (`42..51`, $K=16$, Kaggle GPU Tesla T4, Holm–Bonferroni)

- **Kaggle Kernel:** `nguyexenlong/attr-bimodgnn-v2-100k-gpu-t4x2` (Version 4, `COMPLETE`, 129 archived files in `experiments/outputs_100k/kaggle_t4_100k_10seeds_backup.zip`, SHA-256 `25156ea58bde1a67...`)

| Dataset (10 seeds) | Method | $Q_{\text{bip}}$ (mean ± std) | Semantic Coherence | Coherence Lift | External 16-Topic NMI | $p_{\text{Wilcoxon-Holm}}$ (vs V2) | Peak VRAM (MB) | Train Time (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | ---: | ---: |
| `github_100k_core` | **Attr-BiModGNN-v2 (Gated)** | **0.4745 ± 0.0171** | **0.6116** | **+0.0270** | **0.3724** | — | 1,744.0 | 33.9 |
| `github_100k_core` | Attr-BiModGNN-v1 (Full cũ) | 0.0471 ± 0.0769 | 0.5889 | +0.0043 | 0.0570 | **0.0098 (*)** | 1,059.0 | 28.2 |
| `github_100k_core` | BiModGNN (w/o Attr / SVD) | 0.4645 ± 0.0091 | 0.6141 | +0.0294 | 0.4362 | 0.1309 (ns) | 1,027.6 | 26.9 |
| `github_100k_core` | BiMod (Cổ điển CPU) | 0.5062 ± 0.0117 | 0.6193 | +0.0346 | 0.4526 | 0.0117 (*) | 0.0 | 14.1 |
| `github_100k_core` | Spectral-CoClus | 0.4235 ± 0.0199 | 0.6133 | +0.0286 | 0.4742 | **0.0098 (*)** | 0.0 | 2.8 |
| `github_100k_core` | SHGP (NeurIPS 2022) | 0.2946 ± 0.0425 | 0.6135 | +0.0288 | 0.4237 | **0.0098 (*)** | 968.3 | 19.0 |
| `github_100k_core` | Proj-Louvain / Proj-Leiden | OOM (1.055B edges) | — | — | — | — | >40 GB RAM | — |
| `github_100k_full` | **Attr-BiModGNN-v2 (Gated)** | **0.5237 ± 0.0128** | **0.6184** | **+0.0237** | **0.4298** | — | 2,916.8 | 53.5 |
| `github_100k_full` | Attr-BiModGNN-v1 (Full cũ) | 0.2430 ± 0.0998 | 0.6082 | +0.0136 | 0.2192 | **0.0098 (*)** | 1,762.5 | 42.1 |
| `github_100k_full` | BiModGNN (w/o Attr / SVD) | 0.4901 ± 0.0213 | 0.6180 | +0.0234 | 0.4660 | **0.0098 (*)** | 1,708.5 | 40.5 |
| `github_100k_full` | BiMod (Cổ điển CPU) | 0.5363 ± 0.0133 | 0.6279 | +0.0332 | 0.4631 | **0.1055 (ns)** | 0.0 | 16.5 |
| `github_100k_full` | Spectral-CoClus | 0.0435 ± 0.1246 | 0.5958 | +0.0012 | 0.0275 | **0.0098 (*)** | 0.0 | 4.9 |
| `github_100k_full` | SHGP (NeurIPS 2022) | 0.3565 ± 0.0235 | 0.6215 | +0.0268 | 0.4648 | **0.0098 (*)** | 1,452.1 | 42.4 |
| `github_100k_full` | Proj-Louvain / Proj-Leiden | OOM (1.055B edges) | — | — | — | — | >40 GB RAM | — |

## 4. 100K Inductive & Cold-Start Benchmark (`15,004` Unseen Repositories, 5 Seeds `42..46`)

| Inference Mode on 15,004 Unseen Repos | Latency (ms) | Held-out $Q_{\text{bip}}$ | Intra-Edge Ratio | Coherence Lift | NMI vs Full-Graph | Speedup vs BiMod |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Attr-BiModGNN-v2 (Cold-Start 0-Edge — Text Only)** | **4.44 ± 1.12 ms** | **0.2161 ± 0.0401** | **0.3590 ± 0.0308** | **+0.0199** | **0.2479 ± 0.0253** | **5,969×** (BiMod unsupported) |
| **Attr-BiModGNN-v2 (Few-Edge Inductive Forward Pass)** | **16.37 ± 5.37 ms** | **0.4339 ± 0.0290** | **0.5594 ± 0.0276** | **+0.0241** | **0.4841 ± 0.0428** | **1,618×** (`26,490.8 ms`) |
| Classical `BiMod` (Transductive Full Re-run Required) | 26,490.82 ± 9,740.78 ms | Unsupported (0-edge) | Unsupported | Unsupported | Requires full re-clustering | 1.0× |
