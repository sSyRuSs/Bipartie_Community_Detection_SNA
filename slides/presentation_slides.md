# Phát hiện cộng đồng trực tiếp trên Đồ thị hai phía có thuộc tính bằng Mạng Nơ-ron Đồ thị (`Attr-BiModGNN`)

**Báo cáo Bảo vệ Khóa luận Tốt nghiệp / Đồ án Nghiên cứu**  
Môi trường triển khai: Google Colab / Kaggle GPU & kiểm chứng CUDA cục bộ (`RTX 3050`)

---

## Slide 2: Đặt vấn đề & Hạn chế của hướng tiếp cận cổ điển

- Nhiều mạng thực tế có bản chất **đồ thị hai phía có thuộc tính** $G = (U, V, E, X_U, X_V)$, tiêu biểu là mạng **GitHub Repository–Topic** với **21.555 kho mã nguồn**, **36.762 chủ đề** và **186.200 liên kết**.
- **Hạn chế của phép chiếu một phía (Louvain / Leiden):**
  - Tạo ra hàng loạt clique giả từ các topic bậc cao.
  - Mất thông tin đồng phân cụm giữa hai phía $U$ và $V$.
  - Bỏ qua thuộc tính văn bản mô tả kho mã nguồn và ngữ nghĩa chủ đề.

---

## Slide 3: Tổng quan tài liệu hội nghị & Khoảng trống nghiên cứu

| Phương pháp | Hội nghị | Đồng phân cụm End-to-End | Dùng thuộc tính | Tối ưu $Q_{\text{bip}}$ khả vi |
| :--- | :--- | :---: | :---: | :---: |
| **CP-GNN** (Luo et al.) | ACM CIKM 2021 | Không (K-Means sau) | Không | Không |
| **SHGP** (Yang et al.) | NeurIPS 2022 | Không (K-Means sau) | Có | Không |
| **COIN** (Jing et al.) | NeurIPS 2022 Workshop | Có | Không | Không (dùng $I(K;L)$) |
| **`Attr-BiModGNN` (Đề xuất)** | **Khóa luận này** | **Có** | **Có** | **Có ($O(|E|\cdot K)$)** |

---

## Slide 4: 3 Câu hỏi nghiên cứu (RQ1 – RQ3)

- **RQ1 (Tránh phép chiếu):** Đồng phân cụm trực tiếp trên đồ thị hai phía bằng GNN có cải thiện chất lượng cộng đồng so với `Proj-Louvain`/`Proj-Leiden` và các baseline học sâu không?
- **RQ2 (Thuộc tính & Hàm mất mát):** Thuộc tính ngữ nghĩa, Collapse Regularization ($\alpha$) và Co-Cluster MI ($\beta$) đóng góp thế nào đến $Q_{\text{bip}}$, độ nhất quán ngữ nghĩa độc lập (`BAAI/bge-small-en-v1.5`) và độ ổn định 5 seeds?
- **RQ3 (Khả năng mở rộng):** Phân tích nhân tử thưa $O(|E|\cdot K)$ có chạy mượt không OOM trên GPU phổ thông & Colab/Kaggle?

---

## Slide 5: Kiến trúc mô hình `Attr-BiModGNN`

- **Đầu vào offline:** $X_U \in \mathbb{R}^{21.555 \times 409}$ (`all-MiniLM-L6-v2` + Top-20 ngôn ngữ + metadata chuẩn hóa), $X_V \in \mathbb{R}^{|V| \times 385}$.
- **Bộ mã hóa Bipartite GNN 2 tầng:** Truyền thông điệp hai chiều $U \leftrightarrow V$ qua ma trận thưa chuẩn hóa $\tilde{A} = D_U^{-1/2} A D_V^{-1/2}$ kèm Post-LN Residual và Dropout `0.3`.
- **Đầu đồng phân cụm mềm:** $C_U = \text{softmax}(f_U(H_U^{(2)})/\tau)$, $C_V = \text{softmax}(f_V(H_V^{(2)})/\tau)$.

---

## Slide 6: Hàm mất mát khả vi & Tối ưu thưa $O(|E|\cdot K)$

$$\mathcal{L}_{\text{total}} = \underbrace{-Q_{\text{bip}}(C_U, C_V)}_{\text{Barber's Bipartite Modularity}} + \alpha \underbrace{\mathcal{L}_{\text{col}}(C_U, C_V)}_{\text{Chống sụp cụm 2 phía}} + \beta \underbrace{(-I(K; L))}_{\text{Co-Cluster MI}}$$

- Tính trực tiếp qua tích thưa `A_CV = torch.sparse.mm(A_bin, C_V)` — **không bao giờ tạo ma trận dày $n \times m$**.
- Ngăn tràn số nguyên $M^2$ bằng chuẩn hóa float `(s_U/M) @ (s_V/M)` và kẹp $\epsilon = 10^{-12}$ cho miền logarit.

---

## Slide 7: Kết quả trên 3 Bộ Benchmark có nhãn (RQ1)

| Phương pháp | WebKB NMI | WebKB Macro-F1 | IMDB NMI | IMDB $Q_{\text{bip}}$ |
| :--- | :---: | :---: | :---: | :---: |
| Proj-Louvain | 0.2485 ± 0.0552 | 0.4702 ± 0.0117 | 0.1536 ± 0.0027 | 0.2027 ± 0.0173 |
| COIN | 0.1150 ± 0.0481 | 0.2734 ± 0.0570 | 0.1034 ± 0.0241 | 0.0931 ± 0.0272 |
| SHGP | 0.3803 ± 0.0266 | 0.6133 ± 0.0241 | 0.2628 ± 0.0215 | 0.1354 ± 0.0128 |
| CP-GNN | 0.0008 ± 0.0004 | 0.2511 ± 0.0036 | 0.0857 ± 0.0079 | 0.0205 ± 0.0013 |
| **Attr-BiModGNN** | **0.3658 ± 0.0684** | **0.6192 ± 0.0940** | **0.2488 ± 0.0304** | **0.2195 ± 0.0317** |

![So sánh trên 3 bộ benchmark](../experiments/outputs/figures/fig1_benchmark_comparison.png)

---

## Slide 8: Kết quả trên Dữ liệu GitHub Repo–Topic thật (RQ1 & RQ2)

| Phương pháp | Core $Q_{\text{bip}}$ | Core Coherence | Full $Q_{\text{bip}}$ | Full Coherence |
| :--- | :---: | :---: | :---: | :---: |
| Proj-Louvain | 0.4024 ± 0.0200 | 0.5993 ± 0.0006 | 0.4431 ± 0.0228 | 0.5977 ± 0.0001 |
| Proj-Leiden | 0.3990 ± 0.0129 | 0.6001 ± 0.0009 | 0.4475 ± 0.0171 | 0.5977 ± 0.0002 |
| BiMod (Cổ điển 2 phía) | 0.5287 ± 0.0466 | 0.6181 ± 0.0109 | 0.5655 ± 0.0062 | 0.6302 ± 0.0008 |
| SHGP (Học sâu) | 0.3400 ± 0.0278 | 0.6074 ± 0.0015 | 0.4011 ± 0.0335 | 0.6057 ± 0.0008 |
| **Attr-BiModGNN (Full)** | 0.1944 ± 0.1607 | 0.5938 ± 0.0120 | 0.2655 ± 0.1004 | 0.5926 ± 0.0061 |
| **BiModGNN (w/o Attr / SVD)** | **0.4934 ± 0.0060** | **0.6066 ± 0.0014** | **0.5554 ± 0.0090** | **0.6026 ± 0.0010** |

![So sánh trên GitHub Repo–Topic](../experiments/outputs/figures/fig2_github_comparison.png)

---

## Slide 9: Nghiên cứu cắt bỏ (Ablation) & Độ nhạy siêu tham số (RQ2)

- **Bỏ Collapse Reg. (`w/o Col`):** Mô hình sụp xuống còn **2–3 cụm** (`max_share` lên tới `0.94`), Macro-F1 trên IMDB tụt từ `0.2316 ± 0.0356` xuống `0.0409 ± 0.0121`.
- **Bỏ Co-Cluster MI (`w/o MI`):** $Q_{\text{bip}}$ trên `github_full` giảm từ `0.2655 ± 0.1004` xuống `0.1466 ± 0.0251`.
- **Phát hiện về thuộc tính:** Giảm $\alpha = 0.5$ nâng `Attr-BiModGNN` trên `github_core` lên `0.3766 ± 0.1223`; đặc trưng phổ SVD (`w/o Attr`) đạt `0.4934 ± 0.0060` (Core) và `0.5554 ± 0.0090` (Full).

![Ablation và độ nhạy siêu tham số](../experiments/outputs/figures/fig3_ablation_and_sensitivity.png)

---

## Slide 10: Trực quan hóa cộng đồng GitHub Repo–Topic

- Phân bố 2D PCA của các kho mã nguồn `github_core` tô màu theo 16 cộng đồng do `Attr-BiModGNN` phát hiện (seed 42).

![Trực quan hóa PCA 2D các cộng đồng GitHub Core](../experiments/outputs/figures/fig4_github_core_communities_pca.png)

---

## Slide 11: Hiệu năng GPU & Khả năng mở rộng Colab / Kaggle (RQ3)

- Peak VRAM trên RTX 3050 (và hoàn toàn tương thích Google Colab/Kaggle T4 15 GB):
  - `github_core`: **`261.3 MB`** (~6.2 giây / 200 epochs)
  - `github_full` (21.555 repo, 36.762 topic, 186.200 cạnh): **`543.4 MB`** (~11.2 giây / 200 epochs)
- Không xảy ra lỗi OOM trên toàn bộ 275+ lượt chạy thực nghiệm.

![Hội tụ huấn luyện và Peak VRAM](../experiments/outputs/figures/fig5_convergence_and_vram.png)

---

## Slide 12: Kết luận & Hướng phát triển

- **Đóng góp chính:**
  1. Thiết kế và cài đặt thành công `Attr-BiModGNN` tối ưu Barber's Bipartite Modularity khả vi trong $O(|E|\cdot K)$ kèm Collapse Regularization và Co-Cluster MI.
  2. Xây dựng bộ thực nghiệm tái lập (5 seeds, 11 biến thể, 5 tập dữ liệu thật, kiểm định thống kê & bộ kiểm thử tự động 144 E2E tests).
  3. Cung cấp bằng chứng thực nghiệm trung thực về vai trò của từng thành phần hàm mất mát và tương tác giữa đặc trưng văn bản dày với cấu trúc đồ thị hai phía.
- **Hướng phát triển:** Dung hợp có cổng giữa đặc trưng phổ SVD và văn bản (*Gated Spectral–Semantic Fusion*) + phát hiện cộng đồng chồng lấp từ ma trận phân hoạch mềm $C_U, C_V$.
