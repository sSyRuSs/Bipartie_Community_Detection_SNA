# TỔNG HỢP KẾT QUẢ 3 NOTEBOOK KAGGLE GPU T4 (NB1 + NB2 + NB3)


## Dataset: webkb (Kiểm định chính: nmi, Holm m=8)

| Phương pháp | Q_bip | NMI / Seed-NMI | k_u | p_MW-Holm (vs V2) |
| :--- | :---: | :---: | :---: | :---: |
| Proj-Louvain | 0.1693 ± 0.0279 | 0.2558 | 3.2 | 0.0006062 |
| Proj-Leiden | 0.1805 ± 0.0041 | 0.2631 | 3.3 | 0.0006062 |
| Spectral-CoClus | 0.1612 ± 0.0001 | 0.4103 | 4.0 | 1 |
| BiMod-BRIM | 0.1940 ± 0.0000 | 0.3919 | 4.0 | 1 |
| BiMod-Louvain | 0.1937 ± 0.0015 | 0.4025 | 4.7 | 1 |
| SHGP | 0.1619 ± 0.0321 | 0.3866 | 4.0 | 1 |
| Attr-BiModGNN-v1 (Raw) | 0.1762 ± 0.0060 | 0.3503 | 4.0 | 1 |
| BiModGNN (w/o Attr) | 0.1763 ± 0.0063 | 0.3535 | 4.0 | 1 |
| Attr-BiModGNN-v2 (Full) | 0.1795 ± 0.0043 | 0.3857 | 4.0 | — |

## Dataset: wisconsin (Kiểm định chính: nmi, Holm m=8)

| Phương pháp | Q_bip | NMI / Seed-NMI | k_u | p_MW-Holm (vs V2) |
| :--- | :---: | :---: | :---: | :---: |
| Proj-Louvain | 0.2189 ± 0.0385 | 0.5837 | 3.0 | 8.66e-05 |
| Proj-Leiden | 0.2318 ± 0.0000 | 0.5848 | 3.0 | 8.66e-05 |
| Spectral-CoClus | 0.2339 ± 0.0006 | 0.4408 | 5.0 | 8.66e-05 |
| BiMod-BRIM | 0.2537 ± 0.0013 | 0.4757 | 5.0 | 8.66e-05 |
| BiMod-Louvain | 0.2533 ± 0.0080 | 0.3990 | 5.1 | 0.1505 |
| SHGP | 0.2269 ± 0.0198 | 0.3653 | 5.0 | 0.5787 |
| Attr-BiModGNN-v1 (Raw) | 0.2228 ± 0.0074 | 0.3095 | 5.0 | 0.09292 |
| BiModGNN (w/o Attr) | 0.2230 ± 0.0084 | 0.3063 | 5.0 | 0.1064 |
| Attr-BiModGNN-v2 (Full) | 0.2293 ± 0.0097 | 0.3572 | 5.0 | — |

## Dataset: imdb (Kiểm định chính: nmi, Holm m=8)

| Phương pháp | Q_bip | NMI / Seed-NMI | k_u | p_MW-Holm (vs V2) |
| :--- | :---: | :---: | :---: | :---: |
| Proj-Louvain | 0.1893 ± 0.0124 | 0.1560 | 4.0 | 8.66e-05 |
| Proj-Leiden | 0.1844 ± 0.0181 | 0.1563 | 4.0 | 8.66e-05 |
| Spectral-CoClus | 0.2162 ± 0.0027 | 0.3244 | 17.0 | 8.66e-05 |
| BiMod-BRIM | 0.2873 ± 0.0075 | 0.2661 | 12.7 | 0.8534 |
| BiMod-Louvain | 0.3047 ± 0.0057 | 0.2347 | 7.2 | 0.04465 |
| SHGP | 0.1332 ± 0.0121 | 0.2557 | 17.0 | 0.7613 |
| Attr-BiModGNN-v1 (Raw) | 0.2303 ± 0.0255 | 0.2528 | 16.4 | 0.7613 |
| BiModGNN (w/o Attr) | 0.2234 ± 0.0288 | 0.2489 | 16.5 | 0.7613 |
| Attr-BiModGNN-v2 (Full) | 0.2580 ± 0.0048 | 0.2701 | 17.0 | — |

## Dataset: github_core (Kiểm định chính: q_bip, Holm m=13)

| Phương pháp | Q_bip | NMI / Seed-NMI | k_u | p_MW-Holm (vs V2) |
| :--- | :---: | :---: | :---: | :---: |
| Proj-Louvain | 0.4129 ± 0.0217 | — | 6.1 | 0.0001407 |
| Proj-Leiden | 0.4116 ± 0.0235 | — | 6.0 | 0.0001407 |
| Spectral-CoClus | 0.4395 ± 0.0039 | — | 16.0 | 0.0001407 |
| BiMod-BRIM | 0.5346 ± 0.0075 | — | 16.0 | 0.0001407 |
| BiMod-Louvain | 0.5763 ± 0.0027 | — | 9.8 | 0.0001407 |
| SHGP | 0.3864 ± 0.0247 | — | 16.0 | 0.0001407 |
| BiCoN+GCN (Eq.10, 200ep) | 0.3076 ± 0.0168 | — | 16.0 | 0.0001407 |
| BiCoN+GCN (Eq.10, 400ep) | 0.3428 ± 0.0086 | — | 16.0 | 0.0001407 |
| Attr-BiModGNN-v1 (Raw) | 0.1010 ± 0.1197 | — | 14.1 | 0.0001407 |
| BiModGNN (w/o Attr) | 0.5166 ± 0.0087 | — | 15.8 | 0.04646 |
| V1_fair + Centering (Minimal) | 0.4949 ± 0.0200 | — | 15.2 | 0.2475 |
| Attr-BiModGNN-v2 (Full) | 0.5062 ± 0.0087 | — | 15.8 | — |
| BiCoN+GCN + L_col_norm (lr=1e-3) | 0.4263 ± 0.0038 | — | 14.5 | 0.0001407 |
| BiCoN+GCN + L_col_norm + Center (lr=1e-3) | 0.4603 ± 0.0092 | — | 11.9 | 0.0001407 |

## Dataset: github_full (Kiểm định chính: q_bip, Holm m=13)

| Phương pháp | Q_bip | NMI / Seed-NMI | k_u | p_MW-Holm (vs V2) |
| :--- | :---: | :---: | :---: | :---: |
| Proj-Louvain | 0.4397 ± 0.0195 | — | 6.0 | 0.0001407 |
| Proj-Leiden | 0.4469 ± 0.0170 | — | 6.0 | 0.0001407 |
| Spectral-CoClus | 0.4232 ± 0.0653 | — | 16.0 | 0.0001407 |
| BiMod-BRIM | 0.5737 ± 0.0062 | — | 16.0 | 0.00315 |
| BiMod-Louvain | 0.6217 ± 0.0022 | — | 219.9 | 0.0001407 |
| SHGP | 0.3947 ± 0.0217 | — | 16.0 | 0.0001407 |
| BiCoN+GCN (Eq.10, 200ep) | 0.2839 ± 0.0367 | — | 16.0 | 0.0001407 |
| BiCoN+GCN (Eq.10, 400ep) | 0.3380 ± 0.0176 | — | 16.0 | 0.0001407 |
| Attr-BiModGNN-v1 (Raw) | 0.3362 ± 0.1081 | — | 14.5 | 0.0001407 |
| BiModGNN (w/o Attr) | 0.5635 ± 0.0134 | — | 15.0 | 0.3527 |
| V1_fair + Centering (Minimal) | 0.5340 ± 0.0229 | — | 15.3 | 0.004178 |
| Attr-BiModGNN-v2 (Full) | 0.5600 ± 0.0100 | — | 15.2 | — |
| BiCoN+GCN + L_col_norm (lr=1e-3) | 0.3860 ± 0.0070 | — | 16.0 | 0.0001407 |
| BiCoN+GCN + L_col_norm + Center (lr=1e-3) | 0.3786 ± 0.0314 | — | 13.2 | 0.0001407 |

## Dataset: github_100k_core (Kiểm định chính: q_bip, Holm m=6)

| Phương pháp | Q_bip | NMI / Seed-NMI | k_u | p_MW-Holm (vs V2) |
| :--- | :---: | :---: | :---: | :---: |
| Spectral-CoClus | 0.4156 ± 0.0133 | 0.4702 | 16.0 | 6.495e-05 |
| BiMod-BRIM | 0.5309 ± 0.0051 | 0.5223 | 16.0 | 6.495e-05 |
| BiMod-Louvain | 0.5433 ± 0.0062 | 0.4619 | 13.8 | 6.495e-05 |
| SHGP | 0.3699 ± 0.0173 | 0.4808 | 16.0 | 6.495e-05 |
| Attr-BiModGNN-v1 (Raw) | 0.0522 ± 0.0873 | 0.0556 | 15.3 | 6.495e-05 |
| BiModGNN (w/o Attr) | 0.4976 ± 0.0135 | 0.4270 | 15.7 | 0.002879 |
| Attr-BiModGNN-v2 (Full) | 0.4750 ± 0.0146 | 0.3818 | 15.9 | — |

## Dataset: github_100k_full (Kiểm định chính: q_bip, Holm m=6)

| Phương pháp | Q_bip | NMI / Seed-NMI | k_u | p_MW-Holm (vs V2) |
| :--- | :---: | :---: | :---: | :---: |
| Spectral-CoClus | 0.1110 ± 0.1731 | 0.0802 | 16.0 | 6.495e-05 |
| BiMod-BRIM | 0.5594 ± 0.0040 | 0.5613 | 16.0 | 6.495e-05 |
| BiMod-Louvain | 0.5704 ± 0.0089 | 0.4249 | 565.2 | 6.495e-05 |
| SHGP | 0.3517 ± 0.0262 | 0.4588 | 16.0 | 6.495e-05 |
| Attr-BiModGNN-v1 (Raw) | 0.2374 ± 0.1044 | 0.2113 | 14.9 | 6.495e-05 |
| BiModGNN (w/o Attr) | 0.5285 ± 0.0090 | 0.4604 | 15.7 | 0.04326 |
| Attr-BiModGNN-v2 (Full) | 0.5140 ± 0.0179 | 0.4182 | 15.9 | — |