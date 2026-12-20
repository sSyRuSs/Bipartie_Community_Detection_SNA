# BẢNG 8 — KIỂM CHỨNG TỔNG QUÁT HÓA LIÊN NỀN TẢNG (GITHUB 25K & HUGGING FACE .db, 5 SEEDS T4)


## github_25k (|U|=25,000, |V|=40,822, |E|=225,328, CCs=1)

| Phương pháp | Q_bip (mean ± std) | Cụm hoạt động (U/V) | p_MW-Holm (vs V2) | Thời gian TB/seed |
| :--- | :---: | :---: | :---: | :---: |
| Spectral-CoClus | 0.2480 ± 0.0499 | 16.0 / 16.0 | 0.0238 | 1.77 s |
| BiMod-BRIM (5x) | 0.5460 ± 0.0080 | 16.0 / 16.0 | 0.5476 | 1.87 s |
| Attr-BiModGNN-v2 (SVD-only) | 0.5293 ± 0.0138 | 15.8 / 16.0 | 0.4444 | 10.98 s |
| Attr-BiModGNN-v2 (Full) | 0.5409 ± 0.0116 | 14.8 / 15.6 | — | 14.51 s |

## huggingface (|U|=23,872, |V|=10,508, |E|=176,378, CCs=30)

| Phương pháp | Q_bip (mean ± std) | Cụm hoạt động (U/V) | p_MW-Holm (vs V2) | Thời gian TB/seed |
| :--- | :---: | :---: | :---: | :---: |
| Spectral-CoClus | 0.0005 ± 0.0001 | 16.0 / 16.0 | 0.0317 | 0.76 s |
| Spectral-CoClus (LCC) | 0.1423 ± 0.0028 | 15.6 / 16.0 | 0.0317 | 0.94 s |
| BiMod-BRIM (5x) | 0.4793 ± 0.0053 | 16.0 / 16.0 | 0.0317 | 0.72 s |
| Attr-BiModGNN-v2 (SVD-only) | 0.4223 ± 0.0154 | 16.0 / 16.0 | 0.0952 | 6.27 s |
| Attr-BiModGNN-v2 (Full) | 0.4063 ± 0.0146 | 16.0 / 16.0 | — | 8.31 s |