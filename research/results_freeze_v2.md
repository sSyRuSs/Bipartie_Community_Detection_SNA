# Frozen Results Manifest v2.0 — `Attr-BiModGNN-v2`

- **Freeze Status:** `FROZEN`
- **Freeze Date:** 2026-11-25
- **Methodology Reference:** `research/methodology_v2.md` (approved under Gate 1.5 in `research/approvals.md`)
- **Reproduction Command:** `.\.venv\Scripts\python.exe -u scripts\run_v2_experiments.py`

## 1. Frozen V2 Artifacts & SHA-256 Digests (`experiments/outputs_v2/`)

| Artifact | Relative Path | SHA-256 Digest |
| :--- | :--- | :--- |
| V2 Consolidated Summary & 10-Seed Statistical Tests | `experiments/outputs_v2/v2_summary.json` | `82bd759a34f23cdec5f42b91bd2bbb666b42aa7b47061e4c703c2706b024ea15` |
| V2 Raw Runs (10-Seed Comparison + 5-Seed Inductive) | `experiments/outputs_v2/v2_raw_runs.json` | `90f284a0e04030a5489838b1196739f431d59b62ae27a4e70d3c0e3ed26f09d1` |
| V2 Figure 6 (10-Seed Breakthrough, Anisotropy, Inductive) | `experiments/outputs_v2/fig6_v2_breakthrough_and_inductive.png` | `4e478a6ea61ab85ad7efab9a0d81567666c8ab312f57b1be699ff82741b2d488` |

## 2. Headline V2 Experimental Findings (10 Seeds `42..51`)

1. **Anisotropy & Random Coherence Diagnostics:**
   - Raw `all-MiniLM-L6-v2` pairwise cosine mean (10,000 random repo pairs): **`0.1452 ± 0.1043`** (`github_core`) and **`0.1456 ± 0.1055`** (`github_full`).
   - Mean-centered + L2-normalized (V2): **`-0.0005 ± 0.1045`** (`github_core`) and **`-0.0002 ± 0.1057`** (`github_full`).
   - Random-partition Semantic Coherence baseline on `BAAI/bge-small-en-v1.5`: **`0.5759 ± 0.00001`** (`github_core`) and **`0.5732 ± 0.000005`** (`github_full`).
2. **10-Seed Main Comparison on Attributed GitHub Graphs (`seeds 42..51`):**
   - **`github_core` (`21,555 × 4,584`, `141,041` edges, `K=16`):**
     - `Attr-BiModGNN-v2`: **$Q_{\text{bip}} = 0.5056 \pm 0.0089$**, Semantic Coherence `0.6043 ± 0.0009` (**Lift `+0.0283`**), learned gate `mean_gate_u = 0.4804 ± 0.0091`.
     - Statistically outperforms `Attr-BiModGNN-v1` (`0.1415 ± 0.1410`, $p_{\text{ttest}} = 2.47 \times 10^{-5}$, $p_{\text{Wilcoxon-Holm}} = 0.0117$), `BiModGNN (w/o Attr / SVD)` (`0.4944 ± 0.0112`, $p_{\text{ttest}} = 0.0093$, $p_{\text{Wilcoxon-Holm}} = 0.0273$), `Proj-Leiden` (`0.4116 ± 0.0235`, $p_{\text{Wilcoxon-Holm}} = 0.0117$), `Proj-Louvain` (`0.4074 ± 0.0161`), and `SHGP` (`0.3420 ± 0.0311`).
   - **`github_full` (`21,555 × 36,762`, `186,200` edges, `K=16`):**
     - `Attr-BiModGNN-v2`: **$Q_{\text{bip}} = 0.5701 \pm 0.0064$** (**#1 overall**), Semantic Coherence `0.6000 ± 0.0008` (**Lift `+0.0268`**), learned gate `mean_gate_u = 0.4830 ± 0.0125`.
     - Statistically outperforms classical `BiMod` (`0.5634 ± 0.0059`, $p_{\text{Wilcoxon-Holm}} = 0.0488$), `BiModGNN (w/o Attr / SVD)` (`0.5491 ± 0.0158`, $p_{\text{ttest}} = 0.00345$, $p_{\text{Wilcoxon-Holm}} = 0.0117$), `Attr-BiModGNN-v1` (`0.3023 ± 0.1134`, $p_{\text{Wilcoxon-Holm}} = 0.0117$), `Proj-Leiden` (`0.4469 ± 0.0170`), `Proj-Louvain` (`0.4457 ± 0.0178`), and `SHGP` (`0.4072 ± 0.0265`).
3. **Inductive & Cold-Start Benchmark on 15% Held-Out `github_core` Repos (`3,233` unseen repos, 5 seeds):**
   - **Zero-Edge Cold-Start (Text + Metadata only, 0 edges):** Held-out $Q_{\text{bip}} = 0.1704 \pm 0.0301$, Intra-Edge Ratio `0.2403 ± 0.0336`, Coherence `0.5970` (**Lift `+0.0210`**), NMI vs. full-graph V2 `0.2519 ± 0.0227`, inference latency **`3.08 ± 0.99 ms`** (impossible for transductive `BiMod`).
   - **Few-Edge Inductive Forward Pass (unseen repos + topic edges, 0 retraining):** Held-out $Q_{\text{bip}} = 0.4764 \pm 0.0111$, Intra-Edge Ratio `0.6116 ± 0.0077`, Coherence `0.6028` (**Lift `+0.0269`**), NMI vs. full-graph V2 `0.5335 ± 0.0378`, inference latency **`5.78 ± 1.02 ms`** (**498× faster** than `BiMod` full re-run `2,880.4 ± 378.8 ms`).
