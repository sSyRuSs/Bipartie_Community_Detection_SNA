# Attr-BiModGNN — Phát hiện cộng đồng trực tiếp trên đồ thị hai phía có thuộc tính

Kho mã nguồn và tư liệu nghiên cứu cho đề tài:
> **Phát hiện cộng đồng trực tiếp trên đồ thị hai phía có thuộc tính bằng mạng nơ-ron đồ thị tối ưu Bipartite Modularity khả vi (`Attr-BiModGNN`): Thiết kế và đánh giá phản biện**

- **Đơn vị:** Trường Đại học Công Thương TP. Hồ Chí Minh (HUIT)
- **Nhóm thực hiện:** Bùi Lê Thanh Ngân, Nguyễn Đức Huy, Nguyễn Thành Long
- **Giảng viên hướng dẫn:** TS. Phạm Nguyễn Huy Phương

---

## 1. Tóm tắt đóng góp & Kết luận chính

Thay vì chiếu đồ thị hai phía $G = (U, V, E)$ về một phía bằng $A A^\top$ (gây phình lên hơn **1,055 tỷ cạnh** và tràn RAM > 40 GB trên mạng 100K kho GitHub), `Attr-BiModGNN` tối ưu trực tiếp **Barber's Bipartite Modularity khả vi ($Q_{\text{bip}}$)** bằng phép nhân ma trận thưa `sparse.mm` trong độ phức tạp $O(|E|\cdot K)$:

1. **Khắc phục lỗi tràn bộ nhớ (OOM) & sụp đổ phổ:**
   - Chạy trọn vẹn trên **100.024 kho GitHub × 97.881 chủ đề** (798.055 cạnh) chỉ với **1,67–2,73 GB VRAM** trên GPU Tesla T4 (giải quyết điểm nghẽn OOM trên GPU 12 GB của `BiCoN+GCN` — Zhou et al., CIKM 2022).
   - Giữ ổn định `Q_bip = 0.5140 ± 0.0179` trên mạng đuôi dài `100K Full` (62,09% chủ đề bậc 1), nơi `Spectral-CoClus` sụp xuống `0.1110 ± 0.1731`.
2. **Xác định và xử lý 2 nguyên nhân gốc khiến GNN hai phía (V1 và BiCoN+GCN) bị kẹt:**
   - **Chuẩn hóa thang phạt chống sụp cụm** $L_{\text{col,norm}} = L_{\text{col}} / (\sqrt{K}-1) \in [0, 1]$: riêng bước này (`V1_fair`) kéo `Q_bip` trên `github_core` từ `0.1010 → 0.4509` (`+0.3499`), đồng thời khi vá trực tiếp vào mã nguồn `BiCoN+GCN` gốc cũng nâng BiCoN từ `0.3076 → 0.4263` (`+0.1187`).
   - **Khử lệch tâm vector văn bản `all-MiniLM-L6-v2`** (trừ $\mu_{\text{train}}$ và chuẩn hóa $L_2$): đưa cosine cặp kho ngẫu nhiên từ `0.1453 → -0.0004`, kéo `Q_bip` tiếp lên `0.4949` (`+0.0440`).
   - Kết hợp nhánh phổ `TruncatedSVD(128)` + cổng sigmoid + `Modality Dropout (svd_drop = 0.2)` + `warm-up` 40 epochs cho $L_{\text{mi}}$, `V2 Full` đạt **`0.5062`** (`21K Core`) và **`0.5600`** (`21K Full`), vượt có ý nghĩa toàn bộ biến thể `BiCoN+GCN` và `SHGP` ($p_{\text{MW-Holm}} \le 0.0021$).
3. **Đánh giá phản biện minh bạch ranh giới ứng dụng:**
   - **Phân cụm tĩnh / Cold-Start 0 cạnh / gợi ý chủ đề độc lập:** `BiMod-BRIM` đa khởi tạo và `Bipartite-Leiden` trên CPU kết hợp heuristic nhẹ (`Topic-Majority`, `Text-kNN`) vẫn vượt GNN cả về chất lượng lẫn tốc độ (0,7–2,8 giây CPU).
   - **Hệ học sâu đa nhiệm đầu-cuối cần tầng phân cụm hai phía khả vi** (truyền ngược gradient trong VRAM thấp < 3 GB): `Attr-BiModGNN` (`V2` hoặc biến thể tối giản `V1_fair + Centering`) là lựa chọn phù hợp nhất trong họ GNN.

---

## 2. Kết quả thực nghiệm chốt (Kaggle GPU Tesla T4, PyTorch 2.11.0+cu130)

### 2.1. Mạng GitHub 21K & 100K (10 seeds, $K = 16$, kiểm định Mann–Whitney U + Holm–Bonferroni)

| Phương pháp | `21K Core` ($Q_{\text{bip}}$) | `21K Full` ($Q_{\text{bip}}$) | `100K Core` ($Q_{\text{bip}}$) | `100K Full` ($Q_{\text{bip}}$) |
| :--- | :---: | :---: | :---: | :---: |
| `Proj-Louvain` / `Proj-Leiden` (CPU) | `0.4129` / `0.4116` | `0.4397` / `0.4469` | OOM (> 40 GB RAM) | OOM (> 40 GB RAM) |
| `Spectral-CoClus` (CPU) | `0.4395 ± 0.0039` | `0.4232 ± 0.0653` | `0.4156 ± 0.0133` | `0.1110 ± 0.1731` |
| `BiMod-BRIM` ($K=16$, CPU) | `0.5346 ± 0.0075` | `0.5737 ± 0.0062` | `0.5309 ± 0.0051` | `0.5594 ± 0.0040` |
| `Bipartite-Leiden` ($K$ tự do, CPU) | `0.5763 ± 0.0027` | `0.6217 ± 0.0022` | `0.5433 ± 0.0062` | `0.5704 ± 0.0089` |
| `SHGP` (GNN) | `0.3864 ± 0.0247` | `0.3947 ± 0.0217` | `0.3699 ± 0.0173` | `0.3517 ± 0.0262` |
| `BiCoN+GCN` gốc (Eq. 10, 200ep) | `0.3076 ± 0.0168` | `0.2839 ± 0.0367` | — *(OOM ở bài gốc)* | — *(OOM ở bài gốc)* |
| `BiCoN+GCN` + $L_{\text{col,norm}}$ + Centering | `0.4603 ± 0.0092` | `0.3786 ± 0.0314` | — | — |
| `Attr-BiModGNN-v1` (Raw, $\alpha=1.0$) | `0.1010 ± 0.1197` | `0.3362 ± 0.1081` | `0.0522 ± 0.0873` | `0.2374 ± 0.1044` |
| `V1_fair + Centering` (Tối giản) | `0.4949 ± 0.0200` | `0.5340 ± 0.0229` | — | — |
| `BiModGNN (w/o Attr)` | `0.5166 ± 0.0087` | `0.5635 ± 0.0134` | `0.4976 ± 0.0135` | `0.5285 ± 0.0090` |
| **`Attr-BiModGNN-v2 (Full)`** | **`0.5062 ± 0.0087`** | **`0.5600 ± 0.0100`** | **`0.4750 ± 0.0146`** | **`0.5140 ± 0.0179`** |

### 2.2. Kiểm chứng độ nhạy & Tổng quát hóa liên nền tảng (NB4, 5 seeds)

| Tập dữ liệu | `Spectral-CoClus` | `BiMod-BRIM (5×)` | `V2 (SVD-only)` | **`Attr-BiModGNN-v2 (Full)`** |
| :--- | :---: | :---: | :---: | :---: |
| **GitHub 25K** (giữ `"python"`, 25K × 40,8K) | `0.2480 ± 0.0499` | `0.5460 ± 0.0080` | `0.5293 ± 0.0138` | **`0.5409 ± 0.0116`** ($p=0.5476$ vs BRIM) |
| **Hugging Face Hub** (23,8K × 10,5K, 30 CCs) | `0.0005` (`0.1423` trên LCC) | `0.4793 ± 0.0053` | `0.4223 ± 0.0154` | **`0.4063 ± 0.0146`** (vượt ~3× Spectral LCC) |

- **3 bộ benchmark có nhãn (10 seeds, NMI):** `WebKB` = `0.3857` (dẫn đầu Macro-F1 `0.6327`), `IMDB` = `0.2701` (vượt chiếu một phía & `Bipartite-Leiden`), `Wisconsin` (265 tài liệu) = `0.3572` (thuật toán cổ điển vượt trội ở quy mô siêu nhỏ).

---

## 3. Quy trình 4 Notebook tái lập thống nhất trên Kaggle GPU T4

Toàn bộ kết quả và 9 biểu đồ trong báo cáo được tái lập thống nhất qua 4 notebook tại `notebooks/kaggle_showcase/`:

1. `01_baselines_old_methods_t4.ipynb` — Chạy toàn bộ phương pháp cũ (`Proj-Louvain/Leiden`, `Spectral-CoClus`, `BiMod-BRIM`, `Bipartite-Leiden`, `SHGP`, `BiCoN+GCN` gốc) trên 3 benchmark + GitHub 21K & 100K.
2. `02_attr_bimodgnn_v1_and_minimal_t4.ipynb` — Chạy `Attr-BiModGNN-v1` (Raw), `BiModGNN (w/o Attr)` và biến thể tối giản `V1_fair + Centering`.
3. `03_attr_bimodgnn_v2_audit_and_summary_t4.ipynb` — Chạy `Attr-BiModGNN-v2 (Full)`, cắt bỏ thành phần, vá trực tiếp 2 cải tiến lên `BiCoN+GCN`, kiểm chứng Cold-Start 0 cạnh không rò rỉ và gợi ý chủ đề.
4. `04_cross_domain_25k_hf_and_all_figures_t4.ipynb` — Kiểm chứng độ nhạy GitHub 25K (giữ `"python"`), tổng quát hóa Hugging Face Hub và xuất trọn bộ 9 biểu đồ 300 DPI.

---

## 4. Cấu trúc thư mục chính

```text
bipartite_gnn_community_detection/
├── src/                        # Mã nguồn cốt lõi (data/, models/, eval/, utils/)
├── scripts/                    # Script chuẩn bị dữ liệu, chạy thực nghiệm, dựng báo cáo & biểu đồ
├── notebooks/
│   └── kaggle_showcase/        # 4 notebook chạy liên hoàn trên Kaggle GPU T4 (NB1–NB4)
├── data/
│   ├── provenance.md           # Nguồn gốc & quy tắc lọc dữ liệu
│   └── benchmarks/             # 3 tập chuẩn công khai WebKB4, Wisconsin, IMDB (.mat)
├── experiments/
│   └── outputs_3nb_showcase/   # Kết quả JSON/MD tổng hợp NB1–NB4 và 9 hình 300 DPI
├── paper/
│   ├── Tieu_luan_Attr_BiModGNN_HUIT_v7_final_NB1234_r3.docx   # Bản tiểu luận Word cuối
│   ├── Tieu_luan_Attr_BiModGNN_HUIT_v7_final_NB1234_r3.pdf    # Bản tiểu luận PDF cuối
│   ├── overleaf_huit_thesis/   # Mã nguồn LaTeX luận văn HUIT
│   ├── overleaf_poster_a0/     # Mã nguồn LaTeX Poster khoa học khổ A0
│   └── cau_hoi_tai_sao_phan_bien.md  # Bộ câu hỏi phản biện & giải thích thuật ngữ
├── slides/
│   ├── kich_ban_thuyet_trinh_v7_NB1234.md  # Kịch bản thuyết trình 18 slide
│   └── assets_v7/              # Tài nguyên nền HUIT & 9 hình thực nghiệm
├── research/                   # Hồ sơ phương pháp luận, log nghiên cứu, results_freeze
├── literature/                 # Ghi chú & ma trận tổng quan tài liệu
└── tests/                      # Unit tests và E2E tests (pytest)
```

> *Lưu ý:* Các tệp cache tensor `.pt` (~1,38 GB), cơ sở dữ liệu `.db` thô và gói `.zip` nặng được loại khỏi Git qua `.gitignore`; có thể tái tạo cache bằng `scripts/prepare_data.py` hoặc chạy trực tiếp 4 notebook trong `notebooks/kaggle_showcase/`.

---

## 5. Cài đặt cục bộ & Kiểm thử

```powershell
# Tạo môi trường ảo và cài đặt phụ thuộc (CUDA 12.6)
uv venv .venv --python 3.13
uv pip install --python .venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cu126
uv pip install --python .venv\Scripts\python.exe -r requirements.txt

# Kiểm tra GPU
.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"

# Chuẩn bị dữ liệu & cache ngoại tuyến
.venv\Scripts\python.exe scripts/prepare_data.py

# Chạy bộ kiểm thử đơn vị và E2E
.venv\Scripts\python.exe -m pytest tests/unit -v
.venv\Scripts\python.exe -m pytest tests/e2e -m "source_invariant or milestone_m1 or milestone_m2" -v
```
