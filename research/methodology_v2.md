# Methodology Revision v2.0 — `Attr-BiModGNN-v2`

- **Revision Date:** 2026-11-23
- **Supersedes / Extends:** `research/methodology.md` (v1.0, preserved intact) and `research/methodology_addendum.md`
- **Motivation:** Directly resolves all Critical & Major findings from the adversarial peer review of v1.0.

## 1. Algorithmic Upgrades (`Attr-BiModGNN-v2`)
1. **Isotropic Text Preprocessing:** Mean-center and L2-normalize the 384-d `all-MiniLM-L6-v2` text block (`x[:, :384]`) prior to GNN encoding to remove the high-cosine anisotropy cone, while preserving language one-hot and log-scale metadata columns.
2. **Gated Spectral–Semantic Fusion:** Combine `TruncatedSVD(128)` structural features $X^{\text{svd}}$ and isotropic attribute features $X^{\text{attr}}$ via a learnable per-node sigmoid gate $g = \sigma(W_g [h_{\text{svd}}; h_{\text{attr}}])$ so the encoder adaptively balances spectral topology and text semantics per node (and cleanly supports zero-edge cold-start inference through the attribute branch).
3. **Scale-Invariant Collapse Regularization:** Normalize $L_{\text{col}}^{\text{norm}} = L_{\text{col}} / (\sqrt{K} - 1) \in [0, 1]$ so the regularization scale stays invariant to $K$ and does not overwhelm $L_{\text{bmod}} \in [-1, 1]$ at $K = 16, 20$.
4. **Delayed Co-Cluster MI Warm-up:** Activate $\beta L_{\text{mi}}$ after epoch 40 (`warmup_epochs=40`) so $L_{\text{bmod}}$ establishes diagonal cluster alignment ($k=l$) before permutation-invariant MI sharpens co-cluster assignments.

## 2. Experimental Upgrades (v2 Suite — `experiments/outputs_v2/`)
1. **Anisotropy & Coherence Lift Diagnostics:** Measure mean pairwise cosine similarity (10,000 random repo pairs) for raw vs. mean-centered vs. PCA-whitened `all-MiniLM-L6-v2`, plus random-partition Semantic Coherence baseline on `BAAI/bge-small-en-v1.5`.
2. **10-Seed Statistical Rigor (`seeds 42..51`):** Run 10 seeds across all 5 datasets (`webkb`, `wisconsin`, `imdb`, `github_core`, `github_full`) with paired t-test, exact two-sided Wilcoxon signed-rank ($p_{\min} = 0.00195 < 0.05$), and Holm–Bonferroni multiple-testing correction.
3. **Inductive Cold-Start & Few-Edge Generalization (`github_core`):** Hold out 15% of repositories (`~3,233` unseen repos) across 5 seeds; evaluate zero-edge cold-start (text+metadata only) and few-edge inductive forward pass (latency, held-out $Q_{\text{bip}}$, Intra-Edge Ratio, Coherence Lift) versus transductive `BiMod`.
