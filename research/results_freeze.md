# Results Freeze — Attr-BiModGNN (Đề tài 3)

- **Trạng thái:** `FROZEN` (ĐÓNG BĂNG KẾT QUẢ)
- **Thời điểm đóng băng (UTC):** `2026-11-23T07:03:21Z`
- **Random seeds cố định:** `42, 43, 44, 45, 46` (5 seeds cho mọi phương pháp và bộ dữ liệu)
- **Môi trường thực nghiệm đã chạy:** Local CUDA RTX 3050 (`PyTorch 2.14.1+cu126`) + gói triển khai Google Colab / Kaggle (`notebooks/Attr_BiModGNN_Colab_Kaggle.ipynb`, `requirements-colab.txt`).
- **Lệnh tái lập chính:**
  - `python scripts/prepare_data.py`
  - `python scripts/run_classical.py --skip-existing`
  - `python scripts/run_deep_baselines.py --device auto --skip-existing`
  - `python scripts/run_attr_bimodgnn.py --device auto --run-sensitivity --skip-existing`
  - `python scripts/run_analysis_and_plots.py`

## Bảng SHA-256 các artifact đã đóng băng

| Relative Path | Size (Bytes) | SHA-256 |
| :--- | ---: | :--- |
| `experiments/outputs/summary/consolidated_results.json` | 90834 | `7fe391f6086380dffa713e9e37ac6d5253456dacce4ac33ca0ad81fbee7700ca` |
| `experiments/outputs/summary/consolidated_table.csv` | 15470 | `9e8805e73b51ab025b97e6dd3094eb6cd9d3afb8bd577b03b726e929432a057d` |
| `experiments/outputs/summary/github_core_qualitative_communities.json` | 8600 | `336a7ac661520fe76af325cc78050b3a3f88c13540d422551f6f7802f1be496c` |
| `experiments/outputs/summary/statistical_tests.json` | 111012 | `8d09f915bdc5b0477e3253c95b6ef8e5842ed5d989e908a4310df2fc7b58097f` |
| `experiments/outputs/figures/fig1_benchmark_comparison.png` | 71307 | `a104530bf463a50424b793eceb60ff7544a962ec474838aac63d0c59fa85b3f5` |
| `experiments/outputs/figures/fig2_github_comparison.png` | 101423 | `8d108850598e2d5cd5a7ceb6a5850fa9b5124ce82a3d3df645fa8ef153ccf94c` |
| `experiments/outputs/figures/fig3_ablation_and_sensitivity.png` | 166409 | `8bbb2eec670cb99ab155a55e3beeb06f332ff029403050ddeba6055e3b309082` |
| `experiments/outputs/figures/fig4_github_core_communities_pca.png` | 459265 | `0ffb29ae16a3f7f90678f1963d05d17ccd2896c52c0631650bd219bebee31dc2` |
| `experiments/outputs/figures/fig5_convergence_and_vram.png` | 102594 | `19690b07fffa119e213ee540db4596edea417a9590a16bd0d9910dd2ddfee94a` |
| `experiments/outputs/ablations/github_core_sensitivity.json` | 10464 | `c9c159003c4c8c3e3c6a241de089855a0e869c8a4f60e2895f05bcffc2d40dbf` |
| `experiments/outputs/classical/github_core/bimod_summary.json` | 1431 | `eac762ad41d928c0a8813bebc574c11e2a391d7a817b179bbc5dda0e009cd271` |
| `experiments/outputs/classical/github_core/proj_leiden_summary.json` | 1434 | `aa87834992b5f9d8a5d7d91c04631f220955c9a72bbd74a3dec42fd066a57ace` |
| `experiments/outputs/classical/github_core/proj_louvain_summary.json` | 1434 | `49bf1e4db6136caaceeecc22b7c8fec2b951ef6e3dd8d42f5146c6d3dbee6ea8` |
| `experiments/outputs/classical/github_core/spectral_coclus_summary.json` | 1430 | `53ec96f7fdf5cfd05bcbf9d5919a5c961541c620d9837cbe80bf2d335d0f913e` |
| `experiments/outputs/classical/github_full/bimod_summary.json` | 1444 | `57adb80e71a2ad86056a18d8e500baf242b912bc7674310928099952fbe820db` |
| `experiments/outputs/classical/github_full/proj_leiden_summary.json` | 1423 | `d27106a168e9273c4f2fd1fa7806f2b56704a0a670cf0a3d637b3d3a033800ec` |
| `experiments/outputs/classical/github_full/proj_louvain_summary.json` | 1425 | `16bcfc1a8c61520b68a1a3b88c5d87539be7fc9dd2a9b5895464327f1513bb3d` |
| `experiments/outputs/classical/github_full/spectral_coclus_summary.json` | 1427 | `9c9457bc0b747e7d7db2fced045adf86ba39310968e2819d915384be3cad77ae` |
| `experiments/outputs/classical/imdb/bimod_summary.json` | 1235 | `020ec0e1d2a2e227024f85b4fb9a54ce40cab4e0a3c1cbf4f6cbddfe49cd1b47` |
| `experiments/outputs/classical/imdb/proj_leiden_summary.json` | 1211 | `983d17da21b5c5004c16f08ed9e3798c2b3444c709133282cddffd78c49b43aa` |
| `experiments/outputs/classical/imdb/proj_louvain_summary.json` | 1212 | `4cc25ac6e6e51cbd3aa49c826d45a4e608d3291d22fe859f64bd7f8d9f8cfce3` |
| `experiments/outputs/classical/imdb/spectral_coclus_summary.json` | 1218 | `8edfcc4a037ed76d02c9e377e73e35067118f105960f2b0a65ccf0188f008f7a` |
| `experiments/outputs/classical/webkb/bimod_summary.json` | 1234 | `cfc63c521c9f4557c028f20401cd0aa46bdfde027278842a21c6aae2f1d02161` |
| `experiments/outputs/classical/webkb/proj_leiden_summary.json` | 1226 | `ab5df89681dd7734fa18297eecff41984660505803e60bba9207a91b59181c41` |
| `experiments/outputs/classical/webkb/proj_louvain_summary.json` | 1224 | `c8cf7b54fb092c32dbe023e58964ebb7bfc14129538ee33b314357c24fb46f79` |
| `experiments/outputs/classical/webkb/spectral_coclus_summary.json` | 1221 | `a7cc9b00068c8f1cffa1d22a81f5847b2f30bc1fdc8bfaf560c10d537208e9e0` |
| `experiments/outputs/classical/wisconsin/bimod_summary.json` | 1241 | `b9ad483f097c53ce5adfc97755b3281d0b3b68d27f6eaaab87daa5815057784f` |
| `experiments/outputs/classical/wisconsin/proj_leiden_summary.json` | 1141 | `2bf01d17d4221ada94504a084d407b7aa25c87b614be83dc0a97046e41484a35` |
| `experiments/outputs/classical/wisconsin/proj_louvain_summary.json` | 1193 | `a22f8279c7798af2402975e31827b90e256621de1878c67a5d4340cc3c713a78` |
| `experiments/outputs/classical/wisconsin/spectral_coclus_summary.json` | 1225 | `6d5eec8ac41158519d204f7f51488885c347beb32ec16e1a47db6314faf1ddfb` |
| `experiments/outputs/deep_baselines/github_core/coin_summary.json` | 1516 | `1354612a33d4aaedacb7c47ae7b1349151c919045b1aa6213e87846544cc4dd9` |
| `experiments/outputs/deep_baselines/github_core/cp_gnn_summary.json` | 1512 | `6a1fd386ada48b5c2e5910b7d7e4151b7c226f80a9ae0e5d5f80f4abfda51069` |
| `experiments/outputs/deep_baselines/github_core/shgp_summary.json` | 1486 | `b7704113f77f3bfafa9aa0726069eef60d7c313f285e7c7ec3a02c43f18a34f5` |
| `experiments/outputs/deep_baselines/github_full/coin_summary.json` | 1519 | `f91b90a67f7b4e163407484768ad796e5c9757f1bd87b77d892e8e2b163c3483` |
| `experiments/outputs/deep_baselines/github_full/cp_gnn_summary.json` | 1505 | `64d305f1423c64db2472a712bfaa8af3b574096d4b925d1743679b5ce1fdbf22` |
| `experiments/outputs/deep_baselines/github_full/shgp_summary.json` | 1492 | `738674c25c1bc78b33c3e3b612e441e033c156636048c2d420d6df9b8ec310c9` |
| `experiments/outputs/deep_baselines/imdb/coin_summary.json` | 1298 | `f1fe4c79f3359e23299e0f7adb09022245ec0f9db4dda9b3619031e427e62359` |
| `experiments/outputs/deep_baselines/imdb/cp_gnn_summary.json` | 1284 | `9f7f89df2250a2529a09f79a53c59ed76972e346c2a76116f50839f184b1d7d0` |
| `experiments/outputs/deep_baselines/imdb/shgp_summary.json` | 1286 | `30c157acd8448ea3da2933aa1cd6474392481d2c7c930f877c081c52b8b2007b` |
| `experiments/outputs/deep_baselines/webkb/coin_summary.json` | 1304 | `3dec271aff65e400d05b0757a7cb8f19abe59852dfed1bbcf5e6ccdd840de3a4` |
| `experiments/outputs/deep_baselines/webkb/cp_gnn_summary.json` | 1296 | `28418d05eb424922da17305c0016c118b7b7448edba16ae2d8c3079cbd629ad9` |
| `experiments/outputs/deep_baselines/webkb/shgp_summary.json` | 1279 | `3a818ad178383b8af5ea3e0f8d9a13f00e1b322e4c3a92d77c8b909cd5063adf` |
| `experiments/outputs/deep_baselines/wisconsin/coin_summary.json` | 1266 | `707f3cef932f25472e6a0d0f1eff07f277d52d9c30e51763c77a8d1168b205ed` |
| `experiments/outputs/deep_baselines/wisconsin/cp_gnn_summary.json` | 1273 | `069c7d6ad1aafc9848e46145cdc02eeffec5edcdf3c93601ccc3031a8d3066f8` |
| `experiments/outputs/deep_baselines/wisconsin/shgp_summary.json` | 1268 | `3d99bfa2a013a10166e0a041ac21136a38d8e579e596d667e89f00881c64bc5a` |
| `experiments/outputs/attr_bimodgnn/github_core/attr_bimodgnn_summary.json` | 1509 | `a099196ce71cfa3670cf57570520fcc83b64059b69c64e5d58019f69fcee1990` |
| `experiments/outputs/attr_bimodgnn/github_full/attr_bimodgnn_summary.json` | 1524 | `f5129430868977858dc2a83a9ff88c7d46bcaa4f7f8bf4fae6224501d93af0e1` |
| `experiments/outputs/attr_bimodgnn/imdb/attr_bimodgnn_summary.json` | 1289 | `cd4c4bd1719b34f95079ceae9ab82e8c60ea03f59bbe1f1e07804235b6f0f16b` |
| `experiments/outputs/attr_bimodgnn/webkb/attr_bimodgnn_summary.json` | 1283 | `bc6984a5891ecc7f3567d95ed532eea35389d0653ea61c2941c55497cb1825bc` |
| `experiments/outputs/attr_bimodgnn/wisconsin/attr_bimodgnn_summary.json` | 1280 | `cddd93544586a503bbb32f918e2cb44094c65e1cead9c3c81ea9126cd4398431` |
| `experiments/outputs/ablations/github_core/wo_attr_summary.json` | 1472 | `57771998405f5195a111670201edd9775b8a82ee175a4e27eb50a99b1686cb04` |
| `experiments/outputs/ablations/github_core/wo_col_summary.json` | 1502 | `1df6965246163956f604293da5c43e5dd83bb0900b6886d2f9a01c94df2e8537` |
| `experiments/outputs/ablations/github_core/wo_mi_summary.json` | 1498 | `355fa902de705c1007a36ecde9eb1b91c362fed5dd32c0a159f8fe40caca663e` |
| `experiments/outputs/ablations/github_full/wo_attr_summary.json` | 1474 | `67c16bc2ca1bc7ed91010ac16c7ee288da9a1b252e2430736a45bb1fdae8a186` |
| `experiments/outputs/ablations/github_full/wo_col_summary.json` | 1504 | `45cc9f0cd15a2a956d3a3c6452704d657e12abd3753c0992e0980151e754f3dc` |
| `experiments/outputs/ablations/github_full/wo_mi_summary.json` | 1482 | `b74435ce92e727dda7afb22fa0e97010124850168097365a6a35e1de5fb97b2c` |
| `experiments/outputs/ablations/imdb/wo_attr_summary.json` | 1279 | `591a33dd5ddd7f706842fa225e4402e76eec4576ecf0c32829b2a9ea5a0a71b2` |
| `experiments/outputs/ablations/imdb/wo_col_summary.json` | 1297 | `34ec47f1f202349446e7280ec1169d7916353e70fd590f837cdea592fc5e5045` |
| `experiments/outputs/ablations/imdb/wo_mi_summary.json` | 1292 | `5bc8c677cf8cd3473f4c1187ef7a1df5b2e4a91cec2e5921066af4fdceef966c` |
| `experiments/outputs/ablations/webkb/wo_attr_summary.json` | 1263 | `da36bcd4030b77f00708f40da879c62aae918f47cc840aafd113c4cd54a175a0` |
| `experiments/outputs/ablations/webkb/wo_col_summary.json` | 1293 | `8024b75085cb74fc907cce889fffb9aae3acad86fffc311558c5ec2c8c710b7f` |
| `experiments/outputs/ablations/webkb/wo_mi_summary.json` | 1255 | `99deb7af554e6494714e150122d3132b7a88d465ba0b6c02edc36cb60d53bead` |
| `experiments/outputs/ablations/wisconsin/wo_attr_summary.json` | 1271 | `50b15eee9dd734c08a8d15110434ef835f6644c26c6df9de2ed9a105736469a1` |
| `experiments/outputs/ablations/wisconsin/wo_col_summary.json` | 1292 | `ec462a0f909e922a03dff728e6358f2ae73ae2ebc5f9d385e40749fca1f39e0a` |
| `experiments/outputs/ablations/wisconsin/wo_mi_summary.json` | 1266 | `c95b104ce2ee2eebaa5c2ded30aed9f318ac07ed96698a9e8dbdeef0565d8ae8` |
