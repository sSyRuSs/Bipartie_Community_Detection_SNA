BỘ CÔNG THƯƠNG
TRƯỜNG ĐẠI HỌC CÔNG THƯƠNG TP. HỒ CHÍ MINH
KHOA CÔNG NGHỆ THÔNG TIN

---

# TIỂU LUẬN SAU ĐẠI HỌC

**ĐỀ TÀI:**
**PHÁT HIỆN CỘNG ĐỒNG TRỰC TIẾP TRÊN ĐỒ THỊ HAI PHÍA CÓ THUỘC TÍNH BẰNG MẠNG NƠ-RON ĐỒ THỊ TỐI ƯU BIPARTITE MODULARITY KHẢ VI (ATTR-BIMODGNN): THIẾT KẾ VÀ ĐÁNH GIÁ PHẢN BIỆN**

- **GVHD:** [Họ và tên giảng viên hướng dẫn]
- **HVTH:** [Họ và tên học viên]
- **MSHV:** [Mã số học viên]

TP. HỒ CHÍ MINH, THÁNG 12 NĂM 2026

---

## TÓM TẮT

Phát hiện cộng đồng trên đồ thị hai phía có thuộc tính gặp hai trở ngại: phép chiếu một phía gây bùng nổ cạnh và nhiễu ranh giới cụm, còn thuật toán rời rạc khó kết hợp văn bản hay suy luận nút mới. Kế thừa khung tối ưu modularity hai phía khả vi bằng GNN, tiểu luận thiết kế và đánh giá phản biện Attr-BiModGNN (V1 đến V2) trong bộ nhớ $O(|E|\cdot K)$, bổ sung chuẩn hóa chống sụp cụm theo $(\sqrt{K}-1)$ và khử lệch tâm văn bản.

Thực nghiệm chạy trên 9 đồ thị gồm WebKB, Wisconsin, IMDB, 5 mạng GitHub (21K–100K kho) và Hugging Face (23,872 mô hình) qua 10 hạt giống trên Kaggle T4 (5 hạt giống cho quy nạp và Colab T4), dùng kiểm định Mann–Whitney U chính xác hiệu chỉnh Holm–Bonferroni. Ở quy mô 100K nút, các phương pháp trực tiếp — Attr-BiModGNN-v2 (1.74–2.92 GB VRAM) và BiMod-BRIM (1.4–1.9s CPU) — tránh được OOM từ 1.055 tỷ cạnh chiếu; trên mạng đuôi dài, V2 ổn định nơi Spectral-CoClus suy biến (100K Full: 0.5237 so với 0.0435; Hugging Face LCC: 0.4224 so với 0.2067). Đối chứng 10 hạt giống với BiCoN+GCN (CIKM 2022) cho thấy V2 (0.5021/0.5600) và V1_fair + Centering (0.4894/0.5361) vượt rõ BiCoN gốc (0.3095/0.2840, $p_{\text{MW-Holm}} = 5.4\text{e-}05$), còn hai cải tiến đề xuất nâng trực tiếp BiCoN lên 0.4603/0.3860.

Ở chiều phản biện, cắt bỏ chứng minh phần tăng đến từ chuẩn hóa $\alpha/(\sqrt{K}-1)$ (+0.3493) và khử lệch tâm (+0.0343); bản tối giản V1_fair + Centering ngang thống kê V2 ở phân cụm tĩnh và Cold-Start không rò rỉ ($p = 0.6905$). Với phân cụm tĩnh, quy nạp và gợi ý chủ đề, BiMod-BRIM cùng heuristic nhẹ hiệu quả hơn; GNN tối giản chỉ phù hợp khi hệ học sâu cần tầng cộng đồng khả vi.

---

## MỤC LỤC

- **DANH MỤC BẢNG BIỂU**
- **DANH MỤC HÌNH ẢNH**
- **DANH MỤC KÝ HIỆU VÀ CHỮ VIẾT TẮT**
- **TÓM TẮT**
- **PHẦN 1: PHẦN MỞ ĐẦU**
  - 1. Lý do chọn đề tài
  - 2. Mục đích và nhiệm vụ nghiên cứu
  - 3. Đối tượng và phạm vi nghiên cứu
  - 4. Phương pháp nghiên cứu
  - 5. Kết cấu của tiểu luận
- **PHẦN 2: PHẦN NỘI DUNG**
  - **1. CƠ SỞ LÝ THUYẾT VÀ TỔNG QUAN NGHIÊN CỨU**
    - 1.1. Đồ thị hai phía và bài toán phát hiện cộng đồng
    - 1.2. Hạn chế của phép chiếu một phía và modularity hai phía của Barber
    - 1.3. Tổng quan các phương pháp liên quan và khoảng trống nghiên cứu
  - **2. MÔ HÌNH ĐỀ XUẤT ATTR-BIMODGNN (TỪ V1 ĐẾN KIẾN TRÚC DUNG HỢP V2)**
    - 2.1. Phát biểu bài toán và mã hóa đặc trưng đầu vào
    - 2.2. Kiến trúc Bipartite GNN hai chiều và cơ chế dung hợp có cổng (Gated Fusion V2)
    - 2.3. Hàm mất mát khả vi O(|E|·K) và chuẩn hóa chống sụp cụm theo K
    - 2.4. Các cơ chế ổn định số học, công thức suy luận quy nạp và kiểm soát rò rỉ dữ liệu
  - **3. THIẾT KẾ THỰC NGHIỆM VÀ KẾT QUẢ ĐÁNH GIÁ**
    - 3.1. Bộ dữ liệu thực nghiệm: Benchmark chuẩn và mạng GitHub Repository–Topic
    - 3.2. Quy trình đánh giá đa seed, bảng siêu tham số, chuẩn Coherence và kiểm định thống kê
    - 3.3. Kết quả trên ba bộ benchmark có nhãn WebKB, Wisconsin và IMDB (10 seeds)
    - 3.4. Kết quả thực nghiệm trên mạng GitHub 21K (Core và Full)
    - 3.5. Nghiên cứu cắt bỏ có kiểm soát cho V2, kiểm định phương sai cổng và hiệu năng phần cứng
    - 3.6. Đánh giá suy luận quy nạp, Cold-Start không rò rỉ và tác vụ hạ nguồn gợi ý chủ đề
    - 3.7. Mở rộng quy mô lên 100,024 kho GitHub: Phình đại cạnh chiếu và kiểm định 10 seeds
    - 3.8. Kiểm chứng tổng quát hóa liên nền tảng trên GitHub 25K và Hugging Face Hub (Model–Tag)
  - **4. THẢO LUẬN, HẠN CHẾ VÀ Ý NGHĨA THỰC TIỄN**
    - 4.1. Phân tích thẳng thắn nghịch lý thuộc tính văn bản, độ nhất quán ngữ nghĩa và số cụm k_u
    - 4.2. Các hạn chế phương pháp luận và hướng phát triển tiếp theo
    - 4.3. Ý nghĩa đối với ứng dụng thực tế và quá trình nghiên cứu của người học
- **PHẦN 3: PHẦN KẾT LUẬN**
- **PHẦN 4: TÀI LIỆU THAM KHẢO**

---

## DANH MỤC BẢNG BIỂU

- **Bảng 1:** Cấu hình siêu tham số của Attr-BiModGNN (V1, V2) và các mô hình đối chứng
- **Bảng 2:** Kết quả 10 seeds trên WebKB, Wisconsin và IMDB (Holm–Bonferroni với m = 8)
- **Bảng 3:** Kết quả thực nghiệm 10 seeds trên mạng GitHub 21K Core và Full (Holm–Bonferroni với m = 7)
- **Bảng 3b:** Đối chứng trực tiếp 10 seeds trên Kaggle GPU T4 giữa BiCoN+GCN (Zhou et al., CIKM 2022) và Attr-BiModGNN trên GitHub 21K Core và Full (Holm–Bonferroni m = 5)
- **Bảng 4:** Nghiên cứu cắt bỏ có kiểm soát cho V2 trên github_core (10 seeds Kaggle T4, Holm–Bonferroni m = 7)
- **Bảng 5:** Đối chứng suy luận quy nạp và Cold-Start không rò rỉ trên 3,233 kho ẩn của github_core (5 seeds)
- **Bảng 6:** Đánh giá tác vụ hạ nguồn Gợi ý chủ đề (Link Prediction, 15% cạnh ẩn trên github_core, 5 seeds Kaggle T4)
- **Bảng 7:** Kết quả mở rộng quy mô 100K GitHub (10 seeds Kaggle T4 / CPU, Holm–Bonferroni m = 6)
- **Bảng 8:** Kiểm chứng tổng quát hóa liên nền tảng 5 seeds trên GitHub 25K và Hugging Face Hub Model–Tag (Colab T4 GPU, K = 16, Holm–Bonferroni m = 3 cho GitHub 25K và m = 4 cho Hugging Face)

---

## DANH MỤC HÌNH ẢNH

- **Hình 1:** So sánh NMI và Q_bip 10 seeds của các phương pháp trên WebKB, Wisconsin và IMDB
- **Hình 2:** So sánh Q_bip và Coherence Lift 10 seeds trên GitHub 21K Core và Full
- **Hình 3:** Kết quả nghiên cứu cắt bỏ có kiểm soát 10 seeds cho các thành phần V2 trên github_core
- **Hình 4:** So sánh PCA 2D không gian ẩn H_U sau GNN giữa V1 và V2 trên GitHub Core
- **Hình 5:** Đường cong hội tụ soft Q_bip và hàm mất mát tổng L_total giữa V1, V1-fair và V2
- **Hình 6:** Tổng hợp đánh giá phản biện — Gợi ý chủ đề hạ nguồn, Suy luận quy nạp/Cold-Start không rò rỉ và Cắt bỏ có kiểm soát
- **Hình 7:** Mở rộng quy mô lên 100,024 kho GitHub: So sánh Q_bip 10 seeds và phình đại cạnh chiếu một phía
- **Hình 8:** Kiểm chứng tổng quát hóa liên nền tảng 5 seeds (Q_bip và thời gian chạy) trên GitHub 25K và Hugging Face Hub
- **Hình 9:** Ma trận khối đồng cụm (C_U^T A C_V chuẩn hóa theo hàng) của Attr-BiModGNN-v2 trên Hugging Face Hub (seed 42 đại diện, Q_bip = 0.4072)

---

## DANH MỤC KÝ HIỆU VÀ CHỮ VIẾT TẮT

| Ký hiệu / Viết tắt | Ý nghĩa / Giải thích |
| :--- | :--- |
| G = (U, V, E, X_U, X_V) | Đồ thị hai phía vô hướng có thuộc tính gồm hai tập nút U, V, tập cạnh chéo E và ma trận đặc trưng X_U, X_V |
| n, m, M = \|E\| | Số nút phía U (kho mã nguồn / tài liệu), số nút phía V (chủ đề / từ khóa) và tổng số cạnh của đồ thị |
| A, Ã | Ma trận kề nhị phân thưa kích thước n × m và ma trận chuẩn hóa đối xứng hai phía Ã = D_U^(-1/2) · A · D_V^(-1/2) |
| d_U, d_V | Vector bậc của hai phía nút (d_U = A·1_m, d_V = A^T·1_n); d_V_train là bậc chủ đề cố định trên tập huấn luyện |
| K, k_u | Số cộng đồng mục tiêu đặt trước (K) và số cụm khác rỗng thực tế có ít nhất một nút phía U (k_u) |
| C_U, C_V | Ma trận xác suất gán cụm mềm kích thước n × K và m × K (tổng mỗi hàng bằng 1, xuất qua softmax với nhiệt độ τ = 1.0) |
| H_U, H_V | Ma trận biểu diễn ẩn 128 chiều sau 2 tầng truyền thông điệp hai phía BipartiteResidualLayer |
| h_svd, h_attr, g | Nhánh biểu diễn phổ SVD, nhánh thuộc tính đã khử lệch tâm và cổng sigmoid học được g = σ(W_g[h_svd; h_attr]) |
| μ, p_drop (`svd_drop`) | Vector trung bình văn bản tính trên tập huấn luyện (để khử lệch tâm) và xác suất modality dropout trên nhánh SVD |
| Q_bip | Độ đo Bipartite Modularity của Barber (2007) đánh giá mức độ tập trung cạnh nội cụm so với mô hình rỗng bảo toàn bậc |
| L_total, L_bmod | Hàm mất mát tổng và số hạng tối ưu modularity hai phía khả vi (L_bmod = −Q_bip) tính trong O(\|E\|·K) |
| L_col, L_col_norm | Hàm phạt chống sụp cụm (Collapse Regularization) bản V1 và bản chuẩn hóa theo K ở V2: L_col / (√K − 1) ∈ [0, 1] |
| L_mi, I(K; L), P_KL | Mất mát thông tin tương hỗ đồng cụm L_mi = −I(K; L) tính trên ma trận xác suất đồng xuất hiện cụm P_KL kích thước K × K |
| α, β | Trọng số cân bằng cho L_col (hoặc L_col_norm) và L_mi trong hàm mất mát tổng |
| NMI, ARI, Macro-F1 | Các thước đo phân cụm ngoại sinh: Normalized Mutual Information, Adjusted Rand Index và trung bình F1 theo lớp |
| Seed-Topic NMI | Chỉ số NMI đối chiếu cụm dự đoán trên tập 100K với 16 nhãn chủ đề hạt giống (`search_topic`) khi thu thập |
| Coherence Lift, Lift_U | Độ chênh lệch Semantic Coherence (`BAAI/bge-small-en-v1.5`) so với nền ngẫu nhiên; `Lift_U` đo riêng trên tập nút U |
| LCC | Thành phần liên thông lớn nhất (Largest Connected Component) của đồ thị |
| Recall@10, NDCG@10 | Thước đo xếp hạng top-10 trong bài toán gợi ý chủ đề hạ nguồn (Link Prediction) trên 15% cạnh bị ẩn |
| p_MW-Holm | Giá trị p của kiểm định chính phi tham số Mann–Whitney U hai phía chính xác sau hiệu chỉnh Holm–Bonferroni |
| Brown–Forsythe / Levene | Kiểm định chênh lệch phương sai (dùng trung vị `center='median'`) giữa biến thể có cổng và cộng cố định 0.5/0.5 |
| GNN, MLP, SVD, kNN | Graph Neural Network, Multi-Layer Perceptron, Singular Value Decomposition và k-Nearest Neighbors |
| BRIM, OOM, VRAM | Bipartite Recursively Induced Modules, Out-Of-Memory (tràn bộ nhớ) và Video RAM trên GPU |

---

## PHẦN 1: PHẦN MỞ ĐẦU

### 1. Lý do chọn đề tài

Nhiều mạng dữ liệu thực tế có cấu trúc hai phía: hai nhóm thực thể khác loại nối chéo nhau và không có cạnh nội bộ trong từng nhóm. Ví dụ phổ biến gồm mạng người dùng – sản phẩm, tài liệu – từ khóa hay kho mã nguồn – chủ đề trên GitHub. Tập dữ liệu GitHub tự thu thập cho nghiên cứu này có 100,024 kho và 97,881 chủ đề với gần 800 nghìn cạnh trực tiếp; tập con lọc theo độ phổ biến gồm 21,555 kho và 36,762 chủ đề.

Các thuật toán phát hiện cộng đồng quen thuộc như Louvain, Leiden hay lan truyền nhãn (LPA) lại làm việc trên đồ thị một phía. Khi chiếu đồ thị hai phía xuống một phía để dùng chúng, cấu trúc gốc dễ bị méo và tốn bộ nhớ. Một chủ đề phổ biến nối hàng nghìn kho sẽ tạo thành khối cạnh đầy đủ (clique) giả, che mờ ranh giới giữa các nhóm chuyên sâu.

Các thuật toán hai phía rời rạc như BiMod hay Spectral Co-Clustering tránh được phép chiếu nhưng chỉ phân hoạch tĩnh trên tập nút đã biết. Để phân loại nút mới hoặc kết hợp mô tả văn bản trong cùng quy trình học, cần cơ chế suy luận riêng hoặc dùng mạng nơ-ron đồ thị (GNN) [2].

Khảo sát các mô hình học sâu cho đồ thị hai phía và dị thể như CP-GNN [3], SHGP [4], COIN [5], BiNE [8], BiGI [9], STERLING [18] và TPO [19] cho thấy nhiều hướng vẫn tách bước học biểu diễn khỏi K-Means hoặc tối ưu mục tiêu khác modularity hai phía của Barber [1]. Hướng trực diện nhất là Zhou và cộng sự (CIKM 2022) [15] — nhóm đã đề xuất tối ưu modularity hai phía khả vi đầu – cuối bằng GNN kèm phạt chống sụp cụm cho hai phía — và gần đây Hurpeau (2026) [16] mở rộng nhánh modularity khả vi tuyến tính sang đồ thị ba phía. Tuy vậy, khi gắn thuộc tính văn bản Transformer lên mạng thực tế quy mô lớn nhiều chủ đề đuôi dài, nếu phạt chống sụp cụm không chuẩn hóa theo số cụm K kết hợp với độ lệch tâm (anisotropy) của embedding văn bản, gradient bị lệch và chất lượng phân cụm giảm mạnh; đồng thời khả năng suy luận Cold-Start không rò rỉ, tác vụ hạ nguồn và tính tối giản kiến trúc trước thuật toán cổ điển như BiMod-BRIM vẫn chưa được kiểm chứng phản biện đầy đủ.

Kế thừa khung tối ưu modularity hai phía khả vi đầu – cuối [15] cùng các thành phần nền tảng từ Barber [1], DMoN [2] và COIN [5], đề tài này xây dựng, thử nghiệm và đánh giá phản biện mô hình `Attr-BiModGNN` từ bản V1 sang bản V2. Mục tiêu là kiểm định chặt chẽ cả điểm đạt được lẫn giới hạn thực tế của hướng tiếp cận này.

### 2. Mục đích và nhiệm vụ nghiên cứu

Tiểu luận xây dựng một mô hình đồng phân cụm hai phía đầu – cuối tối ưu modularity khả vi với bộ nhớ $O(|E|\cdot K)$, kết hợp đặc trưng phổ với văn bản đã khử lệch tâm, sau đó kiểm chứng hiệu năng trên phân cụm tĩnh, suy luận quy nạp và gợi ý chủ đề.

Nghiên cứu triển khai năm nhiệm vụ trọng tâm:
1. Hệ thống hóa lý thuyết đồ thị hai phía, modularity của Barber, các thuật toán cổ điển (BRIM, Bipartite Louvain, Spectral Co-Clustering) và các mô hình học sâu liên quan.
2. Thiết kế Attr-BiModGNN bản V1 và bản V2 (chuẩn hóa phạt chống sụp cụm theo K, khử lệch tâm văn bản, dung hợp phổ – ngữ nghĩa có cổng, warm-up thông tin tương hỗ).
3. Chạy thực nghiệm 10 hạt giống trên 3 benchmark chuẩn (WebKB, Wisconsin, IMDB) và 4 cấu hình mạng GitHub (21K Core/Full, 100K Core/Full), tách riêng BiMod-BRIM (K cố định) và BiMod-Louvain (K tự do), kiểm định bằng Mann–Whitney U chính xác hiệu chỉnh Holm–Bonferroni.
4. Thực hiện nghiên cứu cắt bỏ có kiểm soát cho từng thành phần V2 kèm đối chứng kiến trúc tối giản V1_fair + Centering (cả phân cụm tĩnh lẫn Cold-Start 0 cạnh không rò rỉ), kiểm định phương sai cổng Brown–Forsythe/Levene và đánh giá tác vụ gợi ý chủ đề (Recall@10, NDCG@10).
5. Thực hiện kiểm chứng độ nhạy quy tắc lọc (giữ nguyên chủ đề `python` trên GitHub 25K Full-Topic) và kiểm chứng tổng quát hóa liên nền tảng (Hugging Face Hub Model–Tag: 23,872 mô hình × 10,508 thẻ) qua 5 hạt giống, kèm đối chứng điều kiện thành phần liên thông lớn nhất (LCC).

### 3. Đối tượng và phạm vi nghiên cứu

Đối tượng nghiên cứu là bài toán đồng phân cụm không giám sát, suy luận quy nạp và gợi ý liên kết trên đồ thị hai phía vô hướng có thuộc tính.

Dữ liệu gồm ba nhóm. Nhóm một là ba benchmark có nhãn (WebKB, Wisconsin, IMDB) theo thiết lập của DeepCC [7] và COIN [5]. Nhóm hai là mạng GitHub Repository–Topic tự thu thập gồm hai cấp quy mô chính (đều áp dụng cùng quy tắc loại chủ đề chung `python`): 21,555 kho (Core/Full, lọc `stars ≥ 50, forks ≥ 10`) và 100,024 kho (100K Core/Full), kèm một tập kiểm chứng độ nhạy `GitHub 25K Full-Topic` (25,000 kho, giữ nguyên chủ đề `python`) để xác nhận kết luận không phụ thuộc vào bước loại chủ đề này. Nhóm ba là mạng Hugging Face Hub Model–Tag (23,872 mô hình × 10,508 thẻ lọc từ 100,000 mô hình có lượt tải cao nhất). Mã nguồn cài đặt bằng PyTorch thuần, phát triển và kiểm thử cục bộ trên RTX 3050 (4 GB), toàn bộ thực nghiệm chính thức báo cáo chạy trên Kaggle Tesla T4 (15 GB) và Google Colab T4.

### 4. Phương pháp nghiên cứu

Nghiên cứu kết hợp rút gọn đại số, thực nghiệm có kiểm soát và phân tích sai số. Về lý thuyết, công thức modularity hai phía và thông tin tương hỗ được đưa về nhân ma trận thưa $O(|E|\cdot K)$, đồng thời phân tích tương quan biên độ giữa các số hạng mất mát theo K.

Về thực nghiệm, các mô hình chạy 10 hạt giống (5 hạt giống cho suy luận quy nạp, gợi ý chủ đề, kiểm chứng liên nền tảng và các lô kiểm toán bổ sung) và đo trên bộ thước đo: NMI, ARI, Macro-F1, $Q_{\text{bip}}$, tỷ lệ cạnh nội cụm, số cụm khác rỗng ($k_u$), Coherence Lift (`Lift_UV` và `Lift_U`), Seed-Topic NMI (100K) và Recall@10, NDCG@10. Kiểm định thống kê chính xuyên suốt là Mann–Whitney U hai phía chính xác (`method='exact'`) hiệu chỉnh Holm–Bonferroni, kèm kiểm định phương sai Brown–Forsythe/Levene (`center='median'`).

### 5. Kết cấu của tiểu luận

Ngoài tóm tắt, mở đầu, kết luận và tài liệu tham khảo, phần nội dung gồm bốn mục: Cơ sở lý thuyết và tổng quan nghiên cứu; Mô hình đề xuất Attr-BiModGNN (V1 và V2); Thiết kế thực nghiệm và kết quả đánh giá; Thảo luận, hạn chế và ý nghĩa thực tiễn.

---

## PHẦN 2: PHẦN NỘI DUNG

### 1. CƠ SỞ LÝ THUYẾT VÀ TỔNG QUAN NGHIÊN CỨU

#### 1.1. Đồ thị hai phía và bài toán phát hiện cộng đồng

Đồ thị hai phía vô hướng có thuộc tính được ký hiệu là $G = (U, V, E, X_U, X_V)$, gồm hai tập nút rời nhau $U$ (kích thước $n$) và $V$ (kích thước $m$), tập cạnh chéo $E \subseteq U \times V$ và hai ma trận đặc trưng $X_U, X_V$. Với ma trận kề nhị phân thưa $A \in \{0.1\}^{n \times m}$ và $M = |E|$ cạnh, vector bậc của hai phía là $d_U = A\mathbf{1}_m$ và $d_V = A^T\mathbf{1}_n$.

Bài toán đồng phân cụm chia đồng thời $U$ và $V$ vào $K$ cộng đồng sao cho cạnh thực tế tập trung cao hơn kỳ vọng ngẫu nhiên trong từng cặp cộng đồng và phù hợp với thuộc tính nút. Trên GitHub, mỗi cộng đồng kho mã nguồn tương ứng trực tiếp với nhóm chủ đề đặc trưng cho mảng đó.

#### 1.2. Hạn chế của phép chiếu một phía và modularity hai phía của Barber

Chiếu đồ thị hai phía xuống một phía bằng $A A^T$ hoặc $A^T A$ làm số cạnh tăng mạnh quanh các nút bậc cao. Ví dụ, chủ đề “machine-learning” nối 4,451 kho sẽ sinh khoảng `9.9 triệu` cặp cạnh. Ở quy mô 100,024 kho, phép chiếu đầy đủ tạo hơn 1.055 tỷ cạnh vô hướng, vượt quá RAM của máy thử nghiệm tiêu chuẩn nếu không lọc ngưỡng trọng số.

Để đo chất lượng phân hoạch ngay trên đồ thị gốc, Barber (2007) đề xuất modularity hai phía $Q_{\text{bip}}$ [1]. Dưới mô hình rỗng bảo toàn bậc, số cạnh kỳ vọng giữa nút $u$ và $v$ là $(d_u d_v) / M$. Với hai ma trận phân hoạch $C_U \in \mathbb{R}^{n \times K}$ và $C_V \in \mathbb{R}^{m \times K}$:

$$Q_{\text{bip}}(C_U, C_V) = \frac{1}{M}\mathrm{Tr}\!\left(C_U^\top \left(A - \frac{d_U d_V^\top}{M}\right) C_V\right) \qquad (1.1)$$

Giá trị $Q_{\text{bip}}$ nằm trong $[-1, 1]$; càng lớn thì cạnh nội cụm càng dày so với ngẫu nhiên. Barber dùng thuật toán BRIM cập nhật luân phiên hai phía với tối đa $K$ cụm [1]. Sau đó, Liu và Murata cải tiến bằng LP-BRIM [10], còn họ tham lam đa tầng kiểu Bipartite Louvain cho phép tự do mở rộng số cụm để tối đa $Q_{\text{bip}}$.

#### 1.3. Tổng quan các phương pháp liên quan và khoảng trống nghiên cứu

Các nghiên cứu liên quan chia thành bốn nhóm.

Nhóm đầu là tối ưu cấu trúc hai phía cổ điển: Spectral Co-Clustering của Dhillon (KDD 2001) [6] dựa trên phân rã kỳ dị ma trận kề chuẩn hóa bậc, và họ tối ưu Barber’s modularity (BRIM [1], LP-BRIM [10], Bipartite Louvain). Nhóm này chạy nhanh trên CPU nhưng mang tính tĩnh (transductive) và không dùng thuộc tính văn bản khi phân cụm.

Nhóm thứ hai là học biểu diễn hai phía, gồm BiNE (SIGIR 2018) [8] dùng bước đi ngẫu nhiên có thiên lệch và BiGI (WSDM 2021) [9] tối đa thông tin tương hỗ cục bộ – toàn cục. Các phương pháp này phù hợp cho dự đoán liên kết nhưng vẫn cần thuật toán phân cụm tách rời ở bước sau.

Nhóm thứ ba là phân cụm GNN không giám sát trên đồ thị một phía: DAEGC [11], MinCutPool [12] và DMoN (JMLR 2023) [2]. DMoN cho thấy có thể tối ưu trực tiếp modularity khả vi cùng phạt chống sụp cụm. Bên cạnh đó, Ethayarajh (2019) [13] và Su cùng cộng sự (2021) [14] chỉ ra embedding văn bản từ Transformer thường bị nén về một hình nón hẹp (anisotropy), nên cần trừ trung bình hoặc làm trắng trước khi tính tương đồng.

Nhóm thứ tư là phân cụm sâu và phân cụm có thuộc tính trên đồ thị hai phía và dị thể:
- **BiCoN — Zhou và cộng sự (CIKM 2022)** [15]: công trình trực diện nhất với hướng thiết kế của tiểu luận; nhóm tác giả mở rộng tích chập đồ thị phổ (`BiCoN+GCN`, 2 tầng chia sẻ chéo trọng số $W_u^t, W_v^t$) và không gian (`BiCoN+SAGE`) sang đồ thị hai phía, xây dựng hàm mất mát dựa trên modularity hai phía khả vi kèm hai số hạng phạt chống sụp cụm (Eq. 10) và tối ưu đầu – cuối bằng SGD. Tuy nhiên, phân tích toàn văn bài báo cho thấy ba hạn chế kỹ thuật rõ rệt: (i) số hạng chống sụp cụm trong Eq. (10) của BiCoN có cực đại tăng theo $2(\sqrt{K}-1)$ (bằng 6.0 tại $K=16$, chưa chuẩn hóa theo $K$, không bị lộ ở bài gốc vì các tập có nhãn chỉ có $K \in \{3, 6, 7\}$); (ii) do chưa rút gọn nhân tử hóa thưa $O(|E|\cdot K)$, `BiCoN+GCN` bị tràn bộ nhớ (OOM) trên GPU Titan-V 12 GB ngay ở 55K–123K nút (`Coauthor`, `Citation`, `OGBN-arXiv`, Mục 5.4 và 5.7), buộc phải hạ sang lấy mẫu `BiCoN+SAGE` khiến NMI trên tập có nhãn tụt về 0.0005–0.0541 (Bảng 4 bài gốc); và (iii) BiCoN không đối chứng với `BiMod-BRIM` của Barber, không kiểm tra lệch tâm văn bản Transformer hay bài toán Cold-Start/gợi ý chủ đề. Gần đây, **Hurpeau (2026)** [16] tiếp tục mở rộng nhánh modularity khả vi kiểu DMoN sang đồ thị ba phía (tripartite) bằng kỹ thuật nhân tử hóa chính xác có độ phức tạp tuyến tính theo số cạnh và chuẩn hóa nút trục để chống sụp cụm.
- **COIN (NeurIPS 2022 Workshop)** [5] và bản nâng cấp trực tiếp **STERLING (AAAI 2024)** [18]: đồng phân cụm mềm hai phía dựa trên thông tin tương hỗ đồng cụm $I(K; L)$ (STERLING bỏ mẫu âm và kết hợp tối đa hóa hiệp lực cục bộ), nhưng không tối ưu trực tiếp $Q_{\text{bip}}$ của Barber.
- **ABC (PVLDB 2022)** [17] và **TPO (KDD 2024)** [19]: giải trực tiếp bài toán phân cụm đồ thị hai phía có thuộc tính quy mô lớn; ABC kết hợp modularity hai phía với độ gắn kết thuộc tính bằng các thuật toán rời rạc (top-down, bottom-up, ghép nhóm), còn TPO tối ưu độ tương đồng thuộc tính đa tỷ lệ (Multi-scale Attribute Affinity) mà không dựng ma trận dày.
- **CP-GNN (CIKM 2021)** [3]: dùng đường đi ngữ cảnh với Relation Attention và GRU cho đồ thị dị thể, rồi chạy K-Means hậu xử lý.
- **SHGP (NeurIPS 2022)** [4]: kết hợp Att-HGNN và Att-LPA sinh nhãn giả cấu trúc tuyến tính, sau đó dùng K-Means gán cụm.

Kế thừa khung tối ưu modularity hai phía khả vi đầu – cuối bằng GNN của Zhou và cộng sự [15] cùng hàm phạt chống sụp cụm từ DMoN [2] và thông tin tương hỗ đồng cụm từ COIN [5], tiểu luận này tập trung giải quyết và kiểm chứng hai khoảng trống còn bỏ ngỏ: (1) xử lý đồng thời lỗi thang phạt chống sụp cụm tăng theo $(\sqrt{K}-1)$ và độ lệch tâm của biểu diễn văn bản Transformer (`MiniLM`) trong bộ tối ưu thưa $O(|E|\cdot K)$ trên mạng thực tế có đuôi dài bậc 1 cao; và (2) đánh giá phản biện nghiêm ngặt không chỉ phân cụm tĩnh mà cả tính tối giản kiến trúc (`V1_fair + Centering`), suy luận Cold-Start 0 cạnh không rò rỉ, gợi ý chủ đề hạ nguồn và đối chứng công bằng với `BiMod-BRIM` đa khởi tạo trên hai nền tảng GitHub 100K và Hugging Face Hub.

---

### 2. MÔ HÌNH ĐỀ XUẤT ATTR-BIMODGNN (TỪ V1 ĐẾN KIẾN TRÚC DUNG HỢP V2)

#### 2.1. Phát biểu bài toán và mã hóa đặc trưng đầu vào

Cho đồ thị hai phía có thuộc tính $G = (U, V, E, X_U, X_V)$ và số cụm mục tiêu $K \ge 2$, mô hình học hai ma trận xác suất mềm $C_U \in [0, 1]^{n \times K}$ và $C_V \in [0, 1]^{m \times K}$ (tổng mỗi hàng bằng 1). Nhãn cứng lấy theo `argmax` từng hàng.

Để tiết kiệm VRAM, văn bản được mã hóa trước và lưu cache dạng tensor. Trên GitHub, dữ liệu đọc với `keep_default_na=False` để không làm mất chủ đề hợp lệ tên “nan”. Mỗi kho $u \in U$ có vector 409 chiều gồm 384 chiều `all-MiniLM-L6-v2` (tên và mô tả kho, chuẩn hóa L2), 22 chiều one-hot ngôn ngữ (20 ngôn ngữ phổ biến, Unknown, Other) và 3 cột chuẩn hóa Z-score (`log1p(stars)`, `log1p(forks)`, `log1p(degree_u)` ở cột 408). Mỗi chủ đề $v \in V$ có vector 385 chiều gồm 384 chiều `all-MiniLM-L6-v2` của tên chủ đề ghép với `log1p(degree_v)`.

Trên ba benchmark nhị phân không có văn bản (WebKB, Wisconsin, IMDB) và ở nhánh đặc trưng phổ, đầu vào trích xuất bằng `TruncatedSVD(128, random_state=42)` trên $A$ và $A^T$ kèm `StandardScaler`.

#### 2.2. Kiến trúc Bipartite GNN hai chiều và cơ chế dung hợp có cổng (Gated Fusion V2)

Ma trận kề nhị phân $A$ được chuẩn hóa đối xứng hai phía thành $\tilde{A} = D_U^{-1/2} A D_V^{-1/2}$.

Ở bản **V1**, $X_U$ và $X_V$ đi thẳng qua tầng tuyến tính, ReLU và LayerNorm về 128 chiều. Đo trên 10,000 cặp kho GitHub ngẫu nhiên cho thấy vector `all-MiniLM-L6-v2` thô có cosine trung bình 0.1452 (21K) và 0.1318 (100K) do các từ kỹ thuật chung như “framework”, “library”, “api”.

Bản **V2** bổ sung hai thành phần ở tầng đầu vào:
1. **Khử lệch tâm văn bản:** trừ vector trung bình $\mu$ (tính trên tập huấn luyện) khỏi khối 384 chiều rồi chuẩn hóa L2 lại. Thao tác này đưa cosine trung bình cặp ngẫu nhiên về gần 0 (-0.0005 trên 21K và +0.0014 trên 100K), loại bỏ hướng chung dù chưa phải đẳng hướng hoàn toàn bậc cao.
2. **Dung hợp phổ – ngữ nghĩa có cổng:** mỗi nút đi song song qua nhánh phổ `TruncatedSVD(128)` ($h_{\text{svd}}$) và nhánh thuộc tính đã khử lệch tâm ($h_{\text{attr}}$). Cổng sigmoid theo nút $g = \sigma(W_g [h_{\text{svd}}; h_{\text{attr}}])$ trộn hai nhánh thành $h^{(0)} = \text{LayerNorm}(g \odot h_{\text{svd}} + (1 - g) \odot h_{\text{attr}})$. Khi huấn luyện, nhánh SVD áp dụng modality dropout (`p_drop = 0.2`) để nhánh thuộc tính tự căn chỉnh vào không gian cụm khi thiếu cạnh.

Sau $h^{(0)}$, cả V1 và V2 qua 2 tầng truyền thông điệp hai phía có kết nối dư (`BipartiteResidualLayer`). Phía $U$ nối trạng thái hiện tại với $\tilde{A} H_V^{(l-1)}$, qua `Linear(256 → 128)`, ReLU, Dropout (0.3), cộng dư và LayerNorm; phía $V$ cập nhật đối xứng qua $\tilde{A}^T H_U^{(l-1)}$. Cuối cùng, hai MLP riêng ($128 \to 128 \to K$) và softmax ($\tau = 1.0$) xuất ra $C_U, C_V$.

#### 2.3. Hàm mất mát khả vi O(|E|·K) và chuẩn hóa chống sụp cụm theo K

Hàm mất mát tổng:

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{bmod}} + \alpha\,\mathcal{L}_{\text{col}} + \beta\,\mathcal{L}_{\text{mi}} \qquad (2.1)$$

Trong đó, $\mathcal{L}_{\text{bmod}} = -Q_{\text{bip}}(C_U, C_V)$ chỉ cần một phép nhân thưa `A_CV = sparse.mm(A, C_V)` kích thước $n \times K$. Phần nội cụm là tổng phần tử của $(C_U \odot A_{CV}) / M$, phần mô hình rỗng là tích vô hướng của hai vector $K$ chiều $(C_U^\top d_U)/M$ và $(C_V^\top d_V)/M$. Tổng chi phí thời gian và bộ nhớ đạt $O(|E|\cdot K + (n + m)\cdot K)$.

Số hạng chống sụp cụm từ DMoN [2] ở V1:

$$\mathcal{L}_{\text{col}} = \frac{1}{2}\left[\left(\frac{\sqrt{K}}{n}\|\mathbf{1}_n^\top C_U\|_2 - 1\right) + \left(\frac{\sqrt{K}}{m}\|\mathbf{1}_m^\top C_V\|_2 - 1\right)\right] \qquad (2.2)$$

Vì cực đại của $\mathcal{L}_{\text{col}}$ tăng theo $(\sqrt{K} - 1)$ (bằng 3.0 khi $K = 16$, trong khi $\mathcal{L}_{\text{bmod}} \in [-1, 1]$), đặt $\alpha = 1.0$ ở V1 làm lực phạt lớn gấp 3 lần. Bản V2 chuẩn hóa thành $\mathcal{L}_{\text{col\_norm}} = \mathcal{L}_{\text{col}} / (\sqrt{K} - 1) \in [0, 1]$. Với một $K$ cố định, phép chia này tương đương đặt $\alpha' = \alpha / (\sqrt{K} - 1)$ (0.333 tại $K = 16$), nhưng giữ thang đo $\alpha = 1.0$ ổn định khi đổi giữa các mạng có $K$ khác nhau (từ $K = 4$ trên WebKB đến $K = 17$ trên IMDB).

Số hạng thứ ba là $\mathcal{L}_{\text{mi}} = -I(K; L)$ [5] tính trên ma trận xác suất đồng xuất hiện cụm $P_{KL} = (C_U^\top A_{CV}) / M$ kích thước $K \times K$, với logarit tự nhiên $\ln$, hằng số ổn định số học $\epsilon = 10^{-12}$ ở cả tử số lẫn mẫu số, và hai phân phối biên $P_K(k) = \sum_{l=1}^{K} P_{KL}(k, l)$, $P_L(l) = \sum_{k=1}^{K} P_{KL}(k, l)$:

$$I(K; L) = \sum_{k=1}^{K}\sum_{l=1}^{K} P_{KL}(k, l)\,\ln\!\left(\frac{P_{KL}(k, l) + \epsilon}{P_K(k)\,P_L(l) + \epsilon}\right) \qquad (2.3)$$

Vì $I(K; L)$ bất biến theo hoán vị nhãn cụm, V2 chỉ bật $\beta \mathcal{L}_{\text{mi}}$ sau `warmup_mi_epochs = 40` khi $\mathcal{L}_{\text{bmod}}$ đã định hình đường chéo. Cần lưu ý rằng cực đại lý thuyết của $I(K; L)$ cũng tăng theo $\ln K$ (từ $\ln 4 \approx 1.39$ trên WebKB đến $\ln 17 \approx 2.83$ trên IMDB). Kiểm chứng bổ sung 5 seeds (42..46, tập con của lô cô lập RNG 10 seeds $0.5011 \pm 0.0107$) trên Kaggle GPU T4 với `github_core` ($K = 16$, $\ln 16 \approx 2.77$) cho thấy chia $\mathcal{L}_{\text{mi}}$ cho $\ln K$ đạt $Q_{\text{bip}} = 0.5100 \pm 0.0069$ (`k_u = 15.8`) so với $0.5039 \pm 0.0135$ (`k_u = 15.6`) ở bản gốc ($p_{\text{MW}} = 0.6905$, không khác biệt có ý nghĩa thống kê, độ lệch chuẩn gọn hơn). Vì với $\beta = 0.1$ biên độ $\beta I(K; L) \in [0; 0.28]$ vẫn nhỏ hơn rõ rệt $\mathcal{L}_{\text{bmod}} \in [-1, 1]$ trên toàn miền $K \le 17$, tiểu luận giữ công thức gốc ở các bảng chính và khuyến nghị dùng chuẩn hóa $\mathcal{L}_{\text{mi\_norm}} = -I(K; L) / \ln K \in [-1, 0]$ khi mở rộng lên $K$ rất lớn (hàng trăm cụm).

#### 2.4. Các cơ chế ổn định số học, công thức suy luận quy nạp và kiểm soát rò rỉ dữ liệu

Bốn quy tắc ổn định số học được dùng xuyên suốt: tái sử dụng $A_{CV}$ giữa $L_{\text{bmod}}$ và $L_{\text{mi}}$; chia vector bậc cho $M$ ở dạng dấu phẩy động trước khi nhân vô hướng; kẹp bậc tối thiểu $d \ge 1$ trước lũy thừa -0.5 để tránh NaN ở nút cô lập (như 77 cột bậc 0 trong Wisconsin); và cộng $\epsilon = 10^{-12}$ vào $P_{KL}$ trước phép log.

Khi đánh giá suy luận quy nạp trên 15% kho ẩn $U_{\text{new}}$, toàn bộ `TruncatedSVD`, vector trung bình $\mu_U$ và `StandardScaler` chỉ khớp trên 85% kho huấn luyện:
- **Cold-Start (0 cạnh, không rò rỉ `degree_u`):** kho mới đặt `x_svd_u = None` và che cứng cột 408 (`log1p(degree_u)` đã chuẩn hóa Z-score) về 0.0. Lưu ý giá trị trung tính này vẫn tạo độ lệch phân phối nhẹ vì kho huấn luyện luôn có bậc $\ge 1$. Tầng `GatedFusionInput` bỏ nhánh SVD ($g = 0$) để lấy $h_u^{(0)} = \text{LayerNorm}(h_{\text{attr}})$; trong 2 tầng GNN, thông điệp láng giềng bằng 0 và đầu ra đi qua nhánh self-loop tới $f_U$.
- **Few-Edge Inductive (có cạnh mới tới chủ đề cũ $V$):** kho mới vẫn đặt `x_svd_u = None` (không chạy lại SVD hay Nyström), còn phía $V$ giữ nguyên đặc trưng huấn luyện. Ma trận $\tilde{A}_{\text{new}}$ chuẩn hóa phía kho theo bậc quan sát `d_u_new` và phía chủ đề theo bậc huấn luyện cố định `d_V_train` (kẹp $\ge 1$), rồi chạy một lượt lan truyền xuôi để xuất $C_{U_{\text{new}}}$.

---

### 3. THIẾT KẾ THỰC NGHIỆM VÀ KẾT QUẢ ĐÁNH GIÁ

#### 3.1. Bộ dữ liệu thực nghiệm: Benchmark chuẩn và mạng GitHub Repository–Topic

Thực nghiệm chạy trên ba nhóm dữ liệu:
1. **Ba bộ benchmark có nhãn chuẩn** theo thiết lập của DeepCC [7] và COIN [5]: WebKB (4,199 tài liệu, 1,000 từ khóa, 342,882 cạnh, $K = 4$), Wisconsin (265 tài liệu, 1,703 từ khóa, 25,479 cạnh, $K = 5$) và IMDB (617 mô tả phim, 1,878 từ khóa, 20,156 cạnh, $K = 17$). Wisconsin vốn là một tập con thuộc họ dữ liệu WebKB nên hai tập không hoàn toàn độc lập; nghiên cứu giữ cả hai để đối chiếu trực tiếp với bài báo gốc.
2. **Mạng GitHub Repository–Topic thật** tự cào từ GitHub API theo 16 chủ đề hạt giống (`search_topic`). Ở cả hai cấp quy mô chính (**21K** và **100K**), bước làm sạch áp dụng thống nhất quy tắc loại nhãn chủ đề chung “python” (vốn chỉ phản ánh ngôn ngữ lập trình đã được mã hóa riêng ở 22 chiều one-hot, chiếm 35.9% trên tập 100K và 37.8% trên nhóm lọc `stars ≥ 50, forks ≥ 10`, theo sau là Jupyter Notebook 16.1%, JavaScript 9.2%, Unknown 7.0% và TypeScript 6.9%). Mạng GitHub gồm hai cấp quy mô chính và một tập kiểm chứng độ nhạy:
   - **Quy mô chính 21K** (phân tích sâu, cắt bỏ, đối chứng BiCoN, Cold-Start và gợi ý chủ đề; lọc `stars ≥ 50`, `forks ≥ 10`, bỏ `python`): `github_core` (chủ đề bậc $\ge 5$: 21,555 kho, 4,584 chủ đề, 141,041 cạnh; 1 thành phần liên thông — 100% LCC) và `github_full` (21,555 kho, 36,762 chủ đề, 186,200 cạnh; 1 thành phần liên thông — 100% LCC, 64.97% chủ đề bậc 1).
   - **Quy mô chính 100K** (kiểm chứng mở rộng quy mô & OOM; toàn bộ kho có chủ đề trong `github.db`, bỏ `python`): `github_100k_core` (100,024 kho, 14,450 chủ đề, 679,167 cạnh; 1 thành phần liên thông — 100% LCC) và `github_100k_full` (100,024 kho, 97,881 chủ đề, 798,055 cạnh; kiểm toán trực tiếp xác nhận đồ thị liên thông hoàn toàn với đúng 1 thành phần liên thông — 100% LCC, nhưng 62.09% chủ đề có bậc 1).
   - **Kiểm chứng độ nhạy quy tắc lọc — `GitHub 25K Full-Topic` (Mục 3.8):** không phải cấp quy mô thứ ba, mà là cấu hình kiểm chứng độ nhạy giữ nguyên chủ đề `python` và toàn bộ đuôi dài trên tập lọc `stars ≥ 50`, `forks ≥ 10` (25,000 kho, 40,822 chủ đề, 225,328 cạnh; 100% LCC, 64.51% chủ đề bậc 1), nhằm kiểm tra xem kết luận có bị ảnh hưởng bởi bước loại nhãn `python` hay không.
3. **Mạng Hugging Face Hub Model–Tag:** thu thập 100,000 mô hình AI công khai có lượt tải cao nhất từ API của Hugging Face (ngày 06/12/2026). Lọc giữ mô hình đạt `likes ≥ 2`, `downloads ≥ 1,000`, bỏ thẻ tiền tố metadata (`region:*`, `license:*`, `dataset:*`, `arxiv:*`, `base_model:*`), cờ nền tảng có gạch dưới, 8 thẻ metadata gạch nối (`safetensors`, `eval-results`, `model-index`, `custom-code`, `text-generation-inference`, `text-embeddings-inference`, `has-space`, `not-for-all-audiences`) và mã ngôn ngữ ISO 639-1 hai chữ cái (giữ 11 từ viết tắt công nghệ như `ai`, `cv`, `rl`, `qa`, `tf`). Đồ thị thu được gồm 23,872 mô hình ($U$), 10,508 thẻ ($V$) và 176,378 cạnh ($E$), dùng cùng vector 409 chiều cho phía $U$ (384 chiều MiniLM, 22 chiều one-hot pipeline/thư viện, 3 cột số `log1p(likes, downloads, degree_u)`). Kiểm toán liên thông cho thấy đồ thị Hugging Face gồm 30 thành phần liên thông (LCC chiếm 23,822 mô hình — 99.79%, 10,475 thẻ — 99.69% và 176,324 cạnh — 99.97%; 38.65% thẻ có bậc 1). Trên 3 benchmark chuẩn, WebKB và IMDB liên thông hoàn toàn (1 thành phần), còn Wisconsin có 78 thành phần do 77 từ khóa cô lập bậc 0 (100% tài liệu nằm trong LCC).

#### 3.2. Quy trình đánh giá đa seed, bảng siêu tham số, chuẩn Coherence và kiểm định thống kê

Các phương pháp đối chứng gồm nhóm cổ điển (`Proj-Louvain`, `Proj-Leiden`, `Spectral-CoClus` [6], `BiMod-BRIM` [1], `BiMod-Louvain`) và nhóm học sâu (`COIN` [5], `SHGP` [4], `CP-GNN` [3]) cài đặt trên PyTorch thuần. Để tránh nhầm lẫn về số cụm $k_u$, nghiên cứu tách riêng hai biến thể tối ưu modularity hai phía: `BiMod-BRIM (K cố định)` (khởi tạo K-Means trên SVD(K) rồi lặp BRIM, $k_u \le K$) và `BiMod-Louvain (K tự do)` (tham lam đa tầng hai phía cực đại hóa $Q_{\text{bip}}$, có thể tách hàng nghìn vi-cụm). Bảng 1 liệt kê siêu tham số của toàn bộ mô hình.

**Bảng 1: Cấu hình siêu tham số của Attr-BiModGNN (V1, V2) và các mô hình đối chứng**

| Mô hình | Tối ưu hóa / Thuật toán | LR / WD | Epochs / Vòng | Kiến trúc & Siêu tham số chi tiết |
| :--- | :--- | :---: | :---: | :--- |
| Attr-BiModGNN-v1 | Adam | 0.005 / 1e-4 | 200 | 2 tầng BipartiteRes (d=128, drop=0.3), MLP head (128→128→K, τ=1.0), α=1.0, β=0.1, không chuẩn hóa L_col |
| Attr-BiModGNN-v2 | Adam | 0.005 / 1e-4 | 200 | Centering + GatedFusion (`TruncatedSVD(128, seed=42)`, svd_drop=0.2), MLP head (128→128→K, τ=1.0), α=1.0, L_col/(√K−1), β=0.1 (warm-up 40 ep) |
| BiModGNN (w/o Attr) | Adam | 0.005 / 1e-4 | 200 | Đầu vào `TruncatedSVD(128, seed=42)`, kiến trúc và hàm mất mát giống V1 (trên GitHub dùng L_col_norm để đối chứng công bằng với V2) |
| SHGP (tự cài) | Adam + K-Means | 0.005 / 1e-4 | 80 | 2 tầng Att-HGNN (d=128, drop=0.3), Att-LPA từ epoch 15, `KMeans(n_init=10)` hậu xử lý |
| COIN (tự cài) | Adam | 0.005 / 1e-4 | 200 | Khởi tạo embedding ngẫu nhiên (d=128), InfoNCE + Co-Cluster MI (chưa tinh chỉnh riêng từng tập) |
| CP-GNN (tự cài) | Adam + K-Means | 0.005 / 1e-4 | 100 | Context-path GRU (d=128) + Relation Attention (1 loại cạnh), `KMeans(n_init=10)` hậu xử lý |
| BiMod-BRIM (K cố định) | Phổ SVD + BRIM | — | Tối đa 25 vòng | Khởi tạo `KMeans(K, n_init=10)` trên `TruncatedSVD(K)`, cập nhật luân phiên Barber modularity ($k_u \le K$) |
| BiMod-Louvain (K tự do) | Tham lam đa tầng hai phía | — | Hội tụ | Tối ưu trực tiếp $Q_{\text{bip}}$ theo pha cục bộ & gom siêu nút (không ép $K$, $k_u$ có thể lên hàng nghìn) |
| Spectral-CoClus | SVD chuẩn hóa bậc | — | Hội tụ | Dhillon (2001) + `KMeans(K, n_init=10)` trên vector kỳ dị |
| Proj-Louvain / Leiden | Đồ thị chiếu A·A^T | — | Hội tụ | Phép chiếu có trọng số + căn chỉnh nhãn hai phía bằng thuật toán Hungarian |

**Quy ước đo lường và kiểm định thống kê thống nhất:**
- **Độ nhất quán ngữ nghĩa (Semantic Coherence) và Nền ngẫu nhiên:** Sử dụng vector ngữ nghĩa độc lập `BAAI/bge-small-en-v1.5` (384 chiều chuẩn hóa L2). Trên mỗi cụm $c$ (kích thước $\ge 2$), độ nhất quán nội cụm là cosine trung bình cặp tính chính xác qua $\|\sum_{i \in c} e_i\|_2^2 - |c|$ chia $|c|(|c|-1)$. Cần nêu rõ hai điểm kỹ thuật: (1) ở Bảng 3 và Bảng 7 (lô đo toàn cục ban đầu), `Coherence Lift` tính gộp có trọng số kích thước trên $U + V$ so với nền ngẫu nhiên đồng đều toàn cục (0.5923 trên `github_core`, 0.5642 trên `github_full`); còn ở Bảng 4, Bảng 5 và phần kiểm chứng bổ sung, `Coherence Lift` dùng **nền hoán vị bảo toàn phân bố kích thước cụm** (làm giá trị Lift trên `github_core` chuyển từ +0.0120 sang +0.0305 do loại bỏ chênh lệch kích thước cụm); (2) để kiểm tra xem việc gộp hai phía $U$ và $V$ có gây méo độ đo hay không, nghiên cứu đo tách riêng **`Lift_U` (chỉ tính trên tập kho $U$)** song song với `Lift_UV` trong thực nghiệm kiểm toán ở Mục 3.5 và 3.6.
- **Một kiểm định thống kê chính xuyên suốt:** Vì hạt giống ngẫu nhiên (42..51) giữa các thuật toán khác họ không tạo cặp quan sát tự nhiên và phân phối $Q_{\text{bip}}$ có thể lệch chuẩn, nghiên cứu chốt **một kiểm định chính duy nhất là Mann–Whitney U hai phía chính xác (`method='exact'`)** kèm hiệu chỉnh đa kiểm định **Holm–Bonferroni** trên toàn bộ họ $m$ phép so sánh trong từng tập dữ liệu (ghi rõ $m$ và hướng thắng/thua trong từng bảng). Ký hiệu `(*)` chỉ V2 vượt có ý nghĩa ($p_{\text{MW-Holm}} < 0.05$), `(thua)` chỉ V2 thấp hơn có ý nghĩa ($p_{\text{MW-Holm}} < 0.05$), và `(ns)` chỉ không khác biệt có ý nghĩa thống kê. Chênh lệch phương sai giữa hai biến thể (có/không cổng sigmoid) được kiểm định riêng bằng **Brown–Forsythe/Levene (`center='median'`)**.
- **Quy ước trình bày bảng:** Trong tất cả các bảng kết quả, **chỉ in đậm duy nhất giá trị tốt nhất mỗi cột trong mỗi tập dữ liệu**.

#### 3.3. Kết quả trên ba bộ benchmark có nhãn WebKB, Wisconsin và IMDB (10 seeds)

Bảng 2 báo cáo đầy đủ kết quả **10 seeds (42..51)** trên cả ba bộ benchmark có nhãn, bổ sung đủ 10 seeds cho cả `Spectral-CoClus` lẫn hai biến thể `BiMod-BRIM (K cố định)` và `BiMod-Louvain (K tự do)`. Cần nêu thẳng một điểm quan trọng về kiến trúc: **trên 3 bộ benchmark không có thuộc tính văn bản gốc này, đầu vào của cả V1, `w/o Attr` và V2 đều là `TruncatedSVD(128)`**; do đó khác biệt giữa V1 và V2 chỉ còn nằm ở thang chuẩn hóa $\alpha / (\sqrt{K}-1)$ (trùng nhau hoàn toàn trên WebKB vì $\sqrt{4}-1 = 1$, và tạo chênh lệch rõ nhất trên IMDB vì $\sqrt{17}-1 \approx 3.12$), còn sai khác nhỏ giữa V1 (0.3571) và `w/o Attr` (0.3520, $p = 1.0$) chỉ là nhiễu khởi tạo ngẫu nhiên.

**Bảng 2: Kết quả 10 seeds trên WebKB, Wisconsin và IMDB (Holm–Bonferroni với m = 8)**

| Tập dữ liệu | Phương pháp | NMI | ARI | Macro-F1 | Q_bip | k_u | p_MW-Holm (NMI vs V2, m=8) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| WebKB (K=4) | Attr-BiModGNN-v2 (10s) | 0.3564 ± 0.0652 | 0.3415 ± 0.0677 | 0.6248 ± 0.0675 | 0.1761 ± 0.0059 | 4.0 | — |
| WebKB | Attr-BiModGNN-v1 (10s) | 0.3571 ± 0.0690 | 0.3405 ± 0.0729 | 0.6290 ± 0.0672 | 0.1761 ± 0.0058 | 4.0 | 1.0000 (ns) |
| WebKB | BiModGNN w/o Attr (10s) | 0.3520 ± 0.0661 | 0.3355 ± 0.0693 | 0.6183 ± 0.0679 | 0.1760 ± 0.0059 | 4.0 | 1.0000 (ns) |
| WebKB | BiMod-BRIM (K=4, 10s) | 0.3933 ± 0.0030 | 0.3165 ± 0.0050 | 0.5875 ± 0.0055 | **0.1942 ± 0.0002** | 4.0 | 1.0000 (ns) |
| WebKB | BiMod-Louvain (K tự do, 10s) | 0.3783 ± 0.0244 | 0.3430 ± 0.0206 | 0.5726 ± 0.0397 | 0.1929 ± 0.0032 | 6.5 | 1.0000 (ns) |
| WebKB | SHGP (10s) | 0.3933 ± 0.0311 | **0.3861 ± 0.0445** | 0.6272 ± 0.0469 | 0.1814 ± 0.0126 | 4.0 | 1.0000 (ns) |
| WebKB | Proj-Louvain (10s) | 0.2558 ± 0.0581 | 0.2430 ± 0.0533 | 0.4712 ± 0.0343 | 0.1699 ± 0.0265 | 3.2 | 0.0416 (*) |
| WebKB | Proj-Leiden (10s) | 0.2631 ± 0.0584 | 0.2461 ± 0.0246 | 0.4735 ± 0.0121 | 0.1805 ± 0.0041 | 3.3 | 0.0479 (*) |
| WebKB | Spectral-CoClus (10s) | **0.4103 ± 0.0005** | 0.3819 ± 0.0015 | **0.6298 ± 0.0009** | 0.1612 ± 0.0001 | 4.0 | 0.1394 (ns) |
| WebKB | COIN / CP-GNN (5s, tham khảo) | 0.1150 / 0.0008 | 0.0857 / 0.0001 | 0.2734 / 0.2511 | 0.0419 / 0.0014 | — | — |
| Wisconsin (K=5) | Attr-BiModGNN-v2 (10s) | 0.3051 ± 0.0448 | 0.2489 ± 0.0457 | 0.4352 ± 0.0369 | 0.2219 ± 0.0084 | 5.0 | — |
| Wisconsin | Attr-BiModGNN-v1 (10s) | 0.3127 ± 0.0566 | 0.2517 ± 0.0602 | 0.4496 ± 0.0480 | 0.2230 ± 0.0069 | 5.0 | 1.0000 (ns) |
| Wisconsin | BiMod-BRIM (K=5, 10s) | 0.3883 ± 0.0073 | 0.4208 ± 0.0057 | 0.5185 ± 0.0072 | **0.2526 ± 0.0003** | 5.0 | 8.7e-05 (thua) |
| Wisconsin | BiMod-Louvain (K tự do, 10s) | 0.4223 ± 0.0265 | 0.4163 ± 0.0278 | 0.4905 ± 0.0310 | 0.2428 ± 0.0060 | 27.4 | 8.7e-05 (thua) |
| Wisconsin | SHGP (10s) | 0.3898 ± 0.0747 | 0.4274 ± 0.1194 | 0.5213 ± 0.0651 | 0.2430 ± 0.0116 | 5.0 | 0.0345 (thua) |
| Wisconsin | Proj-Leiden (10s) | **0.5848 ± 0.0000** | **0.6215 ± 0.0000** | 0.4835 ± 0.0000 | 0.2318 ± 0.0000 | 3.0 | 8.7e-05 (thua) |
| Wisconsin | Spectral-CoClus (10s) | 0.4408 ± 0.0039 | 0.4766 ± 0.0075 | **0.5614 ± 0.0048** | 0.2339 ± 0.0006 | 5.0 | 8.7e-05 (thua) |
| IMDB (K=17) | Attr-BiModGNN-v2 (10s) | 0.2663 ± 0.0219 | 0.1143 ± 0.0236 | 0.2503 ± 0.0232 | 0.2555 ± 0.0063 | 17.0 | — |
| IMDB | Attr-BiModGNN-v1 (10s) | 0.2530 ± 0.0339 | 0.0946 ± 0.0243 | 0.2332 ± 0.0414 | 0.2271 ± 0.0277 | 15.8 | 0.7959 (ns) |
| IMDB | BiMod-BRIM (K=17, 10s) | 0.2345 ± 0.0122 | 0.0886 ± 0.0100 | 0.1823 ± 0.0125 | 0.2834 ± 0.0038 | 13.5 | 0.0008 (*) |
| IMDB | BiMod-Louvain (K tự do, 10s) | **0.3377 ± 0.0199** | 0.1075 ± 0.0131 | 0.1941 ± 0.0248 | **0.2847 ± 0.0080** | 86.7 | 0.0001 (thua) |
| IMDB | SHGP (10s) | 0.2544 ± 0.0206 | 0.0888 ± 0.0161 | 0.2281 ± 0.0168 | 0.1338 ± 0.0107 | 17.0 | 0.7424 (ns) |
| IMDB | Proj-Leiden (10s) | 0.1563 ± 0.0048 | 0.0643 ± 0.0026 | 0.0601 ± 0.0009 | 0.1844 ± 0.0181 | 4.0 | 8.7e-05 (*) |
| IMDB | Spectral-CoClus (10s) | 0.3244 ± 0.0068 | **0.1246 ± 0.0074** | **0.2612 ± 0.0136** | 0.2162 ± 0.0027 | 17.0 | 8.7e-05 (thua) |

*\*Ghi chú: Họ kiểm định Holm–Bonferroni gồm đủ m = 8 đối thủ 10 seeds trên mỗi tập; trên Wisconsin và IMDB, hai dòng w/o Attr và Proj-Louvain đã tính trong họ m = 8 nhưng rút gọn hiển thị do trùng kết quả với V1 và Proj-Leiden.*

![Hình 1: So sánh NMI và Q_bip 10 seeds của các phương pháp trên WebKB, Wisconsin và IMDB](figures/fig1_benchmark_comparison.png)

Từ Bảng 2 và Hình 1 rút ra ba điểm.

Trên IMDB ($K=17$), `BiMod-Louvain` không giới hạn số cụm tách ra trung bình 86.7 vi-cụm với NMI 0.3377 ± 0.0199 (Macro-F1 chỉ 0.1941). Ngược lại, `BiMod-BRIM` ép $K=17$ chỉ giữ 13.5 cụm và đạt NMI 0.2345 ± 0.0122. Việc tách hai biến thể giải thích chênh lệch NMI giữa hai cách cài BiMod: `Attr-BiModGNN-v2` (0.2663, `k_u = 17.0`) vượt có ý nghĩa `BiMod-BRIM (K=17)` (`p_MW-Holm = 0.0008 (*)`) và `Proj-Leiden` (`8.7e-05 (*)`), nhưng thua có ý nghĩa `Spectral-CoClus` (0.3244, `8.7e-05 (thua)`) và `BiMod-Louvain` (0.3377, `0.0001 (thua)`).

Trên WebKB, `Spectral-CoClus` dẫn đầu NMI (0.4103) và Macro-F1 (0.6298), song sau hiệu chỉnh Holm `m = 8` độ chênh với V2 chưa đạt ngưỡng ý nghĩa (`p_MW-Holm = 0.1394`, do phương sai V2 lớn ±0.0652); V2 chỉ vượt có ý nghĩa hai phương pháp chiếu `Proj-Louvain` (`0.0416 (*)`) và `Proj-Leiden` (`0.0479 (*)`). Trên Wisconsin (265 tài liệu), V2 (0.3051) thua có ý nghĩa cả 5 đối thủ ngoài nhóm V1 (8.7e-05 đến 0.0345), cho thấy GNN nhiều tham số hoạt động kém trên đồ thị rất nhỏ.

Hai cài đặt tự triển khai `COIN` và `CP-GNN` chỉ chạy 5 seeds với siêu tham số mặc định trên WebKB nên không đưa vào họ kiểm định chính `m = 8` và chỉ dùng làm mốc tham chiếu cài đặt.

#### 3.4. Kết quả thực nghiệm trên mạng GitHub 21K (Core và Full)

Bảng 3 tổng hợp kết quả **10 seeds (42..51)** trên hai cấu hình mạng GitHub 21,555 kho mã nguồn, tách riêng **`BiMod-BRIM (K=16)`** và **`BiMod-Louvain (K tự do)`**, dùng kiểm định chính duy nhất **Mann–Whitney U hai phía chính xác hiệu chỉnh Holm–Bonferroni** ($m = 7$ phép so sánh với V2 trên mỗi tập).

**Bảng 3: Kết quả thực nghiệm 10 seeds trên mạng GitHub 21K Core và Full (Holm–Bonferroni với m = 7)**

| Tập dữ liệu (21K, 10s) | Phương pháp | Q_bip (mean ± std) | Coherence (Lift) | k_u | p_MW-Holm (vs V2, m=7) | Peak VRAM |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| github_core | Attr-BiModGNN-v2 (Gated) | 0.5056 ± 0.0089 | 0.6043 (+0.0120) | 15.9 | — | 421.8 MB |
| github_core | Attr-BiModGNN-v1 (α=1.0) | 0.1415 ± 0.1410 | 0.5905 (-0.0019) | 13.8 | 7.6e-05 (*) | 261.5 MB |
| github_core | BiModGNN (w/o Attr, lịch V1) | 0.4944 ± 0.0112 | 0.6063 (+0.0140) | 16.0 | 0.0697 (ns) | 232.6 MB |
| github_core | BiMod-BRIM (K=16, CPU) | 0.5153 ± 0.0053 | 0.6303 (+0.0380) | 16.0 | 0.0697 (ns) | CPU |
| github_core | BiMod-Louvain (K tự do, CPU) | **0.5323 ± 0.0453** | **0.6377 (+0.0447)** | 564.4 | 0.0697 (ns) | CPU |
| github_core | Proj-Leiden (CPU) | 0.4116 ± 0.0235 | 0.6000 (+0.0077) | 6.0 | 7.6e-05 (*) | CPU |
| github_core | Proj-Louvain (CPU) | 0.4074 ± 0.0161 | 0.5994 (+0.0070) | 6.1 | 7.6e-05 (*) | CPU |
| github_core | SHGP | 0.3420 ± 0.0311 | 0.6073 (+0.0150) | 16.0 | 7.6e-05 (*) | 234.2 MB |
| github_full | Attr-BiModGNN-v2 (Gated) | **0.5694 ± 0.0102** | 0.5847 (+0.0205) | 15.0 | — | 872.7 MB |
| github_full | Attr-BiModGNN-v1 (α=1.0) | 0.3441 ± 0.0840 | 0.5823 (+0.0181) | 15.2 | 7.6e-05 (*) | 543.4 MB |
| github_full | BiModGNN (w/o Attr, lịch V1) | 0.5456 ± 0.0078 | 0.5854 (+0.0211) | 16.0 | 0.0002 (*) | 483.1 MB |
| github_full | BiMod-BRIM (K=16, CPU) | 0.5527 ± 0.0026 | 0.5861 (+0.0219) | 16.0 | 0.0021 (*) | CPU |
| github_full | BiMod-Louvain (K tự do, CPU) | 0.5634 ± 0.0059 | **0.6177 (+0.0575)** | 4717.7 | 0.1431 (ns) | CPU |
| github_full | Proj-Leiden (CPU) | 0.4469 ± 0.0170 | 0.5978 (+0.0335) | 6.0 | 7.6e-05 (*) | CPU |
| github_full | Proj-Louvain (CPU) | 0.4457 ± 0.0169 | 0.5977 (+0.0334) | 6.0 | 7.6e-05 (*) | CPU |
| github_full | SHGP | 0.4161 ± 0.0137 | 0.5893 (+0.0251) | 16.0 | 7.6e-05 (*) | 429.8 MB |

![Hình 2: So sánh Q_bip và Coherence Lift 10 seeds trên GitHub 21K Core và Full](figures/fig2_github_comparison.png)

Trên `github_core`, theo kiểm định chính `p_MW-Holm`, V2 (0.5056 ± 0.0089) vượt có ý nghĩa `V1`, `Proj-Leiden`, `Proj-Louvain` và `SHGP` (`7.6e-05 (*)`), và không khác biệt có ý nghĩa thống kê với `BiMod-BRIM (K=16)` (0.5153, `p = 0.0697`), `BiMod-Louvain` (0.5323, tách 564.4 cụm, `p = 0.0697`) hay `w/o Attr` (0.4944, `p = 0.0697`).

Trên `github_full` (36,762 chủ đề gồm đuôi dài), V2 (0.5694 ± 0.0102) vượt có ý nghĩa `BiMod-BRIM (K=16)` (0.5527, `p_MW-Holm = 0.0021 (*)`) và `BiModGNN (w/o Attr, lịch V1)` (0.5456, `p_MW-Holm = 0.0002 (*)`), và tương đương `BiMod-Louvain` (0.5634, `p = 0.1431`, tách 4,717.7 vi-cụm). Tuy nhiên, cần chỉ rõ một biến nhiễu thiết kế (confounder) quan trọng: ở Bảng 3 và Bảng 7, `BiModGNN (w/o Attr)` dùng lịch huấn luyện của V1 (không có warm-up MI 40 epochs). Khi tách sạch biến nhiễu này bằng thực nghiệm kiểm toán **10 seeds (42..51) trên Kaggle GPU T4** với bộ sinh ngẫu nhiên cô lập độc lập cho từng `(mô hình, seed)` (cùng lịch V2 `warmup = 40` và `L_col_norm`), biến thể thuần cấu trúc **`V2 SVD-only (w/o MiniLM)`** đạt `Q_bip = 0.5137 ± 0.0077` trên `github_core` (so với `V2 Full = 0.5011 ± 0.0107`, `p_MW_raw = 0.0288`, `p_MW-Holm = 0.0864 ns`) và 0.5697 ± 0.0138 trên `github_full` (so với `V2 Full = 0.5598 ± 0.0192`, `p_MW-Holm = 0.2799 ns`; `BiMod-BRIM (K=16) = 0.5527 ± 0.0026`, `p_MW-Holm = 0.2460 ns`). Kết quả 10 seeds này lý giải nhất quán vì sao ở Bảng 8 (GitHub 25K và Hugging Face), `V2 SVD-only` cũng đạt `Q_bip` ngang bằng hoặc hơi nhỉnh hơn `V2 Full`: **lợi thế `Q_bip` tĩnh của V2 trước `w/o Attr` ở Bảng 3 và 7 đến chủ yếu từ lịch huấn luyện V2 chứ không phải từ tín hiệu văn bản MiniLM**.

Cũng trên lô 10 seeds Kaggle T4 cô lập RNG này, khi đo theo một chuẩn nền duy nhất bảo toàn phân bố kích thước cụm và tách riêng độ nhất quán trên tập kho $U$ (`Lift_U`, không trộn vector từ khóa ngắn $V$), cả `V2 Full` (+0.0335 trên Core → +0.0343 trên Full), `V2 SVD-only` (+0.0339 → +0.0364) lẫn `BiMod-BRIM` (+0.0420 → +0.0419) đều giữ `Lift_U` gần như bất biến. Điều đó xác nhận việc `Lift_UV` giảm nhẹ từ Core (+0.0308) xuống Full (+0.0194) chỉ là hiệu ứng pha loãng khi số nút từ khóa $V$ tăng gấp 8 lần.

**Đối chứng thực nghiệm trực tiếp với BiCoN+GCN (Zhou et al., CIKM 2022) — 10 seeds Kaggle GPU T4:** Nhằm kiểm chứng nhân quả trực tiếp sự cải tiến của tiểu luận so với công trình gần nhất [15], nghiên cứu tái lập nguyên bản kiến trúc `BiCoN+GCN` 2 tầng chia sẻ trọng số (`128 → 64`, `lr = 1e-3`, Eq. 5–7) và hàm mất mát Eq. (10) (có phạt chống sụp cụm chưa chuẩn hóa $2(\sqrt{K}-1) = 6.0$ tại $K = 16$). Để bảo đảm công bằng tuyệt đối và tránh lỗi OOM của ma trận dày trong bài gốc, `BiCoN+GCN` được cấp sẵn phép tính $Q_{\text{bip}}$ thưa $O(|E|\cdot K)$ tương đương toán học. Toàn bộ 10 seeds (`42..51`, cô lập RNG) chạy trên Kaggle GPU T4 (Bảng 3b), đối chiếu cả bản BiCoN gốc (200 và 400 epochs) lẫn các biến thể gắn trực tiếp hai cải tiến chuẩn hóa $\mathcal{L}_{\text{col}}$ (chia $2(\sqrt{K}-1)$) và khử lệch tâm MiniLM lên chính BiCoN.

**Bảng 3b: Đối chứng trực tiếp 10 seeds trên Kaggle GPU T4 giữa BiCoN+GCN (Zhou et al., CIKM 2022) và Attr-BiModGNN trên GitHub 21K Core và Full (Holm–Bonferroni m = 5)**

| Tập dữ liệu (10s T4, K=16) | Phương pháp / Biến thể kiểm chứng | Q_bip (mean ± std) | Intra-Edge | k_u | p_MW-Holm (vs V2, m=5) | p_MW-Holm (vs Min, m=5) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| github_core | BiCoN+GCN (Eq. 10 gốc, lr=1e-3, 200ep) | 0.3095 ± 0.0146 | 0.4363 | 15.9 | 5.4e-05 (*) | 5.4e-05 (*) |
| github_core | BiCoN+GCN (Eq. 10 gốc, lr=1e-3, 400ep) | 0.3463 ± 0.0114 | 0.4439 | 16.0 | 5.4e-05 (*) | 5.4e-05 (*) |
| github_core | BiCoN+GCN + chuẩn hóa L_col (lr=1e-3) | 0.4263 ± 0.0038 | 0.6451 | 14.4 | 5.4e-05 (*) | 5.4e-05 (*) |
| github_core | BiCoN+GCN + L_col_norm + Centering (lr=1e-3) | 0.4603 ± 0.0092 | **0.6902** | 12.0 | 5.4e-05 (*) | 0.0058 (*) |
| github_core | V1_fair + Centering (Tối giản, 200ep) | 0.4894 ± 0.0194 | 0.6276 | 15.3 | 0.2475 (ns) | — |
| github_core | Attr-BiModGNN-v2 (Full, 200ep) | **0.5021 ± 0.0092** | 0.6304 | 15.7 | — | 0.2475 (ns) |
| github_full | BiCoN+GCN (Eq. 10 gốc, lr=1e-3, 200ep) | 0.2840 ± 0.0372 | 0.4261 | 16.0 | 5.4e-05 (*) | 5.4e-05 (*) |
| github_full | BiCoN+GCN (Eq. 10 gốc, lr=1e-3, 400ep) | 0.3335 ± 0.0142 | 0.4357 | 16.0 | 5.4e-05 (*) | 5.4e-05 (*) |
| github_full | BiCoN+GCN + chuẩn hóa L_col (lr=1e-3) | 0.3860 ± 0.0069 | 0.6112 | 16.0 | 5.4e-05 (*) | 5.4e-05 (*) |
| github_full | BiCoN+GCN + L_col_norm + Centering (lr=1e-3) | 0.3787 ± 0.0316 | 0.6381 | 13.1 | 5.4e-05 (*) | 5.4e-05 (*) |
| github_full | V1_fair + Centering (Tối giản, 200ep) | 0.5361 ± 0.0229 | 0.6652 | 15.2 | 0.0115 (*) | — |
| github_full | Attr-BiModGNN-v2 (Full, 200ep) | **0.5600 ± 0.0203** | **0.6783** | 15.0 | — | 0.0115 (*) |

Bảng 3b cung cấp ba bằng chứng nhân quả thuyết phục: (1) ở đúng cấu hình gốc (`lr = 1e-3`), `BiCoN+GCN` không sụp cụm (`k_u = 15.9–16.0`) nhưng bị kìm hãm mạnh tại `Q_bip = 0.3095` (Core) và `0.2840` (Full) — ngay cả khi tăng gấp đôi lên 400 epochs vẫn chỉ đạt `0.3463` và `0.3335`, bác bỏ giả thuyết chưa đủ vòng lặp (trong khi tăng `lr` lên `5e-3` làm `BiCoN+GCN` không có LayerNorm/Residual sụp mạnh về `Q_bip = 0.0003`, `k_u = 2.7` trên Core); (2) riêng phép chuẩn hóa phạt chống sụp cụm chia $2(\sqrt{K}-1)$ lập tức nâng chính `BiCoN+GCN` thêm **`+0.1168`** trên Core (`0.3095 → 0.4263`) và **`+0.1020`** trên Full (`0.2840 → 0.3860`), còn bổ sung khử lệch tâm MiniLM đẩy thêm **`+0.0340`** lên `0.4603` trên Core (nhưng khiến BiCoN thiếu LayerNorm/Residual và $L_{\text{mi}}$ bị tụt còn `12.0–13.1` cụm); và (3) kiến trúc `BipartiteResidualLayer + LayerNorm + MLP head + L_mi` của `V1_fair + Centering` (`0.4894 / 0.5361`) và `Attr-BiModGNN-v2` (`0.5021 / 0.5600`) tiếp tục vượt có ý nghĩa thống kê toàn bộ biến thể BiCoN kể cả bản đã vá ($p_{\text{MW-Holm}} = 5.4\text{e-}05$ đến $0.0058$, vượt gần gấp đôi bản BiCoN gốc trên `github_full`). Lưu ý thêm trên mạng đuôi dài `github_full`, `V2 Full` (`0.5600`) nhỉnh hơn có ý nghĩa so với bản tối giản `V1_fair + Centering` (`0.5361`, $p_{\text{MW-Holm}} = 0.0115$) nhờ warm-up MI và nhánh phổ trên 36,762 chủ đề, trong khi trên `github_core` hai bản tương đương thống kê ($p = 0.2475$).

#### 3.5. Nghiên cứu cắt bỏ có kiểm soát cho V2, kiểm định phương sai cổng và hiệu năng phần cứng

Để giải mã đóng góp thực sự của từng cải tiến trong phiên bản V2, Bảng 4 trình bày kết quả **nghiên cứu cắt bỏ có kiểm soát qua 10 seeds (42..51) trên `github_core` (Kaggle GPU T4)**, dùng nền Coherence bảo toàn phân bố kích thước cụm, kèm hiệu chỉnh **Holm–Bonferroni cho toàn bộ họ $m = 7$ phép so sánh** với `V2_full`. Lưu ý vì Bảng 3 và Bảng 4 chạy trên hai lô tiến trình độc lập có thứ tự gọi bộ sinh ngẫu nhiên PyTorch khác nhau, trung bình `Q_bip` của `V2_full` dao động nhẹ trong phạm vi sai số đa seed (0.5056 ± 0.0089 ở Bảng 3 so với 0.5021 ± 0.0088 ở Bảng 4). Khi cô lập bộ sinh ngẫu nhiên riêng cho từng cặp `(mô hình, seed)` qua 10 seeds trên Kaggle GPU T4, toàn bộ kết luận giữ nguyên hoàn toàn: `V2_full` đạt 0.5011 ± 0.0107, không khác biệt có ý nghĩa so với `V2_fixed_avg` (0.5046 ± 0.0142, `p_MW-Holm = 0.4949`, kiểm định phương sai Brown–Forsythe/Levene `F = 0.1257, p = 0.7270`) hay `V1_fair + Centering` (0.4973 ± 0.0088, `p_MW-Holm = 0.4949`).

**Bảng 4: Nghiên cứu cắt bỏ có kiểm soát cho V2 trên github_core (10 seeds Kaggle T4, Holm–Bonferroni m = 7)**

| Biến thể cắt bỏ (10 seeds trên github_core, T4) | Q_bip (mean ± std) | Coherence Lift | k_u | gate_u (node_std / corr_deg) | p_MW (thô / Holm m=7) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| V1 gốc (α = 1.0, không chuẩn hóa L_col) | 0.1090 ± 0.1278 | +0.0123 | 13.9 | — | 0.0002 / 0.0013 (*) |
| V1 công bằng (α = 1/(√K−1) = 0.333) | 0.4583 ± 0.0249 | +0.0283 | 15.1 | — | 0.0003 / 0.0020 (*) |
| V1 công bằng + Khử lệch tâm (không SVD/Gated) | 0.4926 ± 0.0191 | **+0.0306** | 15.3 | — | 0.4274 / 1.0000 (ns) |
| V2 − Khử lệch tâm văn bản | 0.4959 ± 0.0190 | +0.0299 | 15.5 | 0.537 (0.013 / +0.227) | 0.5708 / 1.0000 (ns) |
| V2 − Cổng sigmoid (cộng cố định 0.5/0.5) | 0.4990 ± 0.0155 | **+0.0306** | 15.7 | 0.500 (0.000 / 0.000) | 0.9698 / 1.0000 (ns) |
| V2 − Warm-up MI (bật MI ngay epoch 0) | 0.4974 ± 0.0081 | +0.0298 | 15.4 | 0.473 (0.012 / +0.725) | 0.1620 / 0.8099 (ns) |
| V2 − Modality Dropout (svd_drop = 0.0) | 0.4922 ± 0.0238 | +0.0294 | 15.4 | 0.477 (0.013 / +0.619) | 0.6232 / 1.0000 (ns) |
| V2 Đầy đủ (Centering + Gated + L_col_norm + Warm-up) | **0.5021 ± 0.0088** | +0.0305 | 15.7 | 0.476 (0.010 / +0.607) | — |

Thí nghiệm cắt bỏ ở Bảng 4 cho bốn kết quả rõ ràng:

1. Trên đồ thị tĩnh, phần cải thiện thực chất đến từ chuẩn hóa thang $\alpha$ và khử lệch tâm văn bản. Hạ $\alpha$ từ 1.0 xuống 0.333 (`V1_fair`) nâng `Q_bip` từ 0.1090 lên 0.4583 (+0.3493). Thêm khử lệch tâm văn bản (`V1_fair + Centering`, không dùng SVD hay cổng) đưa `Q_bip` lên 0.4926 (+0.0343). `V2_full` vượt `V1_fair` (`p_MW-Holm = 0.0020 (*)`), nhưng không khác biệt có ý nghĩa so với biến thể tối giản `V1_fair + Centering` (`p_MW-Holm = 1.0000`).
2. Nhánh SVD, cổng sigmoid và warm-up MI không cải thiện có ý nghĩa `Q_bip` tĩnh hay độ ổn định phương sai. So với cộng cố định 0.5/0.5 (`V2_fixed_avg`), `V2_full` không khác biệt về trung bình (`p_MW-Holm = 1.0000`). Kiểm định phương sai Brown–Forsythe/Levene cho `F = 1.2107, p = 0.2857` (không có ý nghĩa). Dù `gate_u` tương quan dương với `log1p(deg_u)` (`r = +0.6065`), độ lệch chuẩn giữa các nút rất hẹp (`node_std = 0.0102`), cổng gần như hằng số quanh 0.47–0.49.
3. `Modality Dropout` (`svd_drop = 0.2`) chỉ có tác dụng khắc phục sự phụ thuộc nhánh SVD trong Cold-Start của chính V2 (Mục 3.6): tắt `svd_drop` làm Cold-Start của V2 giảm 2.50 lần (0.1699 → 0.0679), nhưng khi đối chứng trực tiếp với kiến trúc tối giản `V1_fair + Centering` (bỏ hẳn nhánh SVD), biến thể tối giản vốn tự chạy Cold-Start mà không cần cơ chế vá `svd_drop`.
4. Ở nhóm điều chuẩn cơ bản từ V1, tắt `L_col` ($\alpha = 0$) làm mô hình sụp còn 2–3 cụm (cụm lớn nhất chiếm 94% nút của `github_full`), còn tắt `L_mi` ($\beta = 0$) làm giảm độ nhất quán cụm.

![Hình 3: Kết quả nghiên cứu cắt bỏ có kiểm soát 10 seeds cho các thành phần V2 trên github_core](figures/fig3_ablation_and_sensitivity.png)

Hình 4 so sánh phép chiếu PCA 2D trên không gian ẩn đầu ra H_U sau 2 tầng GNN của V1 (`Q_bip = 0.14`) và V2 (`Q_bip = 0.51`) trên `github_core`. Hình 5 đối chiếu đường cong hội tụ `soft Q_bip` và `L_total` qua 200 epochs giữa V1 (`α = 1.0`), `V1_fair (α = 0.333)` và V2: V1 gốc bị kẹt phẳng gần 0.00 do lực phạt `L_col` lấn át gradient, còn cả `V1_fair` lẫn V2 đều thoát khỏi điểm yên ngựa ngay trong 20 epochs đầu.

![Hình 4: So sánh PCA 2D không gian ẩn H_U sau GNN giữa V1 và V2 trên GitHub Core](figures/fig4_v2_latent_pca.png)

![Hình 5: Đường cong hội tụ soft Q_bip và hàm mất mát tổng L_total giữa V1, V1-fair và V2](figures/fig5_v1_vs_v2_convergence.png)

Về tài nguyên phần cứng, kỹ thuật phân tích nhân tử thưa O(|E|·K) giữ Peak VRAM trên đồ thị 21K ở mức `421.8 MB` (`github_core`, 8.9 s/seed) và `872.7 MB` (`github_full`, 14.5 s/seed) trên Kaggle GPU Tesla T4, hoàn toàn tương thích với GPU 4 GB phổ thông.

#### 3.6. Đánh giá suy luận quy nạp, Cold-Start không rò rỉ và tác vụ hạ nguồn gợi ý chủ đề

**Phần A — Suy luận quy nạp và Cold-Start không rò rỉ `degree_u` (Bảng 5):**
Bảng 5 đối chứng `Attr-BiModGNN-v2` (áp dụng đúng quy trình che cứng cột 408 `log1p(degree_u) = 0.0` cho Cold-Start ở Mục 2.4) với ba baseline quy nạp nhẹ trên cùng 15% tập kho ẩn (3,233 kho mới của `github_core`, 5 seeds Kaggle T4), dùng nền Coherence bảo toàn phân bố kích thước cụm. Lưu ý rằng cột `NMI vs Full-Graph` đo độ nhất quán giữa nhãn suy luận quy nạp và phân hoạch toàn đồ thị **của chính từng phương pháp** (V2 so với V2 toàn đồ thị; nhóm BiMod/K-Means so với BiMod toàn đồ thị), nên phản ánh độ tự nhất quán nội bộ chứ không so sánh trực tiếp trên cùng một nhãn tham chiếu.

**Bảng 5: Đối chứng suy luận quy nạp và Cold-Start không rò rỉ trên 3,233 kho ẩn của github_core (5 seeds)**

| Chế độ & Phương pháp trên 3,233 kho ẩn (5 seeds) | Thiết bị & Độ trễ | Held-out Q_bip | Intra-Edge Ratio | Coherence Lift | NMI vs Full-Graph* |
| :--- | :---: | :---: | :---: | :---: | :---: |
| *Few-Edge Inductive (kho mới có cạnh chủ đề)* | | | | | |
| Attr-BiModGNN-v2 (Forward pass, x_svd_u = None) | GPU: 2.57 ± 0.15 ms | 0.4821 ± 0.0073 | **0.6055 ± 0.0054** | +0.0061 | 0.5307 ± 0.0415 |
| BiMod-BRIM (K=16) + Topic-Majority Voting | **CPU: 1.29 ± 0.04 ms** | **0.4927 ± 0.0049** | 0.5713 ± 0.0085 | **+0.0098** | **0.7121 ± 0.0293** |
| *Zero-Edge Cold-Start (0 cạnh, che log1p(degree_u) = 0.0)* | | | | | |
| Attr-BiModGNN-v2 (Full, svd_drop = 0.2 — T4) | **GPU: 1.28 ± 0.09 ms** | 0.1699 ± 0.0429 | 0.2287 ± 0.0546 | +0.0232 | 0.2528 ± 0.0263 |
| Attr-BiModGNN-v2 (Ablation: svd_drop = 0.0 — T4) | GPU: 1.28 ms | 0.0679 ± 0.0401 | 0.1175 ± 0.0633 | +0.0163 | 0.1504 ± 0.0398 |
| BiMod-BRIM (K=16) + Text-kNN (k = 5) | GPU: 17.63 ± 7.24 ms | **0.3658 ± 0.0059** | **0.4419 ± 0.0088** | +0.0301 | **0.4226 ± 0.0096** |
| Text K-Means (K = 16, Hungarian-aligned) | CPU: 1.58 ± 0.08 ms | 0.2719 ± 0.0079 | 0.3368 ± 0.0083 | **+0.0377** | 0.3725 ± 0.0044 |
| *Đối chứng kiến trúc tối giản & che toàn bộ siêu dữ liệu (5 seeds cô lập RNG, Kaggle GPU T4)* | | | | | |
| V1 công bằng + Khử lệch tâm (không SVD, deg_u = 0) | GPU T4 | 0.1140 ± 0.0377 | 0.1600 ± 0.0426 | +0.0214 (+0.0257 U) | 0.2240 ± 0.0548 |
| V1 công bằng + Khử lệch tâm (stars = forks = deg_u = 0) | GPU T4 | 0.1250 ± 0.0374 | 0.1747 ± 0.0419 | +0.0218 (+0.0268 U) | 0.2334 ± 0.0551 |
| V2 bỏ nhánh SVD (warmup = 40, deg_u = 0) | GPU T4 | 0.1403 ± 0.1079 | 0.2007 ± 0.1454 | +0.0215 (+0.0267 U) | 0.2468 ± 0.0599 |
| V2 Đầy đủ (svd_drop = 0.2, deg_u = 0 — cô lập RNG) | GPU T4 | 0.1343 ± 0.0386 | 0.1816 ± 0.0471 | +0.0224 (+0.0288 U) | 0.2451 ± 0.0111 |
| V2 Đầy đủ (stars = forks = deg_u = 0 — cô lập RNG) | GPU T4 | 0.1321 ± 0.0395 | 0.1778 ± 0.0488 | +0.0226 (+0.0294 U) | 0.2479 ± 0.0189 |
| V2 − Modality Dropout (svd_drop = 0.0 — cô lập RNG) | GPU T4 | 0.0645 ± 0.0251 | 0.1130 ± 0.0340 | +0.0154 (+0.0151 U) | 0.1320 ± 0.0150 |

*\*Ghi chú: NMI vs Full-Graph sử dụng phân hoạch toàn đồ thị của chính phương pháp tương ứng làm mốc tham chiếu. Giá trị trong ngoặc ở cột Coherence Lift của phần đối chứng là Lift_U tính riêng trên tập kho U (cùng chuẩn nền bảo toàn phân bố kích thước cụm trên Kaggle GPU T4).*

Bảng 5 cho thấy ba kết luận phản biện quan trọng. Thứ nhất, trên cả hai chế độ quy nạp, các heuristic nhẹ dựa trên `BiMod-BRIM` đều vượt rõ rệt các biến thể GNN: `BiMod + Topic-Majority` đạt 0.4927 chỉ trong 1.29 ms CPU (nhỉnh hơn V2 0.4821), còn ở Cold-Start 0 cạnh, `BiMod + Text-kNN` (0.3658, `Lift_U = +0.0462`, `p_MW-Holm = 0.0476 (thua)`) và `Text K-Means` (0.2719, `Lift_U = +0.0645`, độ trễ 1.58 ms CPU, `p_MW-Holm = 0.0476 (thua)`) dẫn đầu ở mọi chỉ số. Thứ hai, đối chứng bổ sung trên cùng phần cứng Kaggle GPU T4 (5 seeds cô lập RNG) với biến thể tối giản **`V1_fair + Centering` (bỏ hẳn nhánh SVD, cổng sigmoid và modality dropout)** giải đáp thẳng câu hỏi về tính cần thiết của cụm Gated Fusion V2: `V1_fair + Centering` đạt Cold-Start `Q_bip = 0.1140 ± 0.0377` (`p_MW = 0.6905`, Holm 1.0000) và `V2 bỏ nhánh SVD` đạt 0.1403 ± 0.1079 (`p_MW = 0.4206`, Holm 1.0000), đều **không khác biệt có ý nghĩa thống kê với `V2 Đầy đủ`** (0.1343 ± 0.0386). Như vậy, sự sụt giảm hơn 2 lần khi tắt `svd_drop` (0.1343 → 0.0645, `p_MW_raw = 0.0317`) chỉ chứng minh `svd_drop` dùng để vá sự phụ thuộc nhánh SVD do chính kiến trúc V2 đưa vào; về mặt tối giản hóa mô hình, **kiến trúc `V1_fair + Centering` (không SVD/Gated Fusion) đã đủ đáp ứng tương đương cả phân cụm tĩnh lẫn Cold-Start**. Thứ ba, khi che đồng thời cả `stars`, `forks` lẫn `degree_u` về 0.0 (loại bỏ nguy cơ rò rỉ gián tiếp từ độ phổ biến của kho), hiệu năng Cold-Start gần như bất biến (`V2`: 0.1343 → 0.1321, `p_MW = 0.8413`, Holm 1.0000; `V1_fair + Centering`: 0.1140 → 0.1250), bác bỏ giả thuyết rò rỉ gián tiếp từ `stars`/`forks`.

**Phần B — Đánh giá tác vụ hạ nguồn: Gợi ý chủ đề / Link Prediction (Bảng 6):**
Để kiểm chứng thực nghiệm liệu **xác suất cộng đồng mềm $C_U, C_V$** hay **vector ẩn $H_U, H_V$** của `Attr-BiModGNN-v2` có mang lại lợi thế ở tác vụ hạ nguồn hay không, nghiên cứu thực hiện bài toán **gợi ý chủ đề (Link Prediction)** trên `github_core`: ẩn ngẫu nhiên 15% cạnh kho–chủ đề (5 seeds 42..46, trên các kho có $\ge 2$ chủ đề), huấn luyện toàn bộ mô hình chỉ trên 85% cạnh còn lại, rồi xếp hạng toàn bộ 4,584 chủ đề chưa quan sát cho từng kho bằng 6 phương pháp và đo **Recall@10** cùng **NDCG@10**.

**Bảng 6: Đánh giá tác vụ hạ nguồn Gợi ý chủ đề (Link Prediction, 15% cạnh ẩn trên `github_core`, 5 seeds Kaggle T4)**

| Phương pháp xếp hạng chủ đề (85% cạnh train / 15% cạnh test) | Recall@10 (mean ± std) | NDCG@10 (mean ± std) | Ghi chú cơ chế tính điểm |
| :--- | :---: | :---: | :--- |
| Popularity (bậc chủ đề toàn cục `d_V_train`) | **0.2111 ± 0.0027** | 0.1384 ± 0.0017 | Baseline phi cá nhân hóa theo độ phổ biến |
| BiMod-BRIM (K=16, top chủ đề trong cụm) | 0.1866 ± 0.0074 | **0.1534 ± 0.0070** | Gợi ý chủ đề có bậc cao nhất cùng cụm với kho |
| Attr-BiModGNN-v2 — Soft $C_U (C_V \odot \log(1+d_V))^T$ | 0.1713 ± 0.0164 | 0.1267 ± 0.0144 | Xác suất mềm đồng cụm nhân trọng số bậc chủ đề |
| TruncatedSVD (128 chiều, $U \Sigma V^T$) | 0.1710 ± 0.0042 | 0.1135 ± 0.0026 | Tích vô hướng xấp xỉ ma trận kề hạng thấp |
| Attr-BiModGNN-v2 — Soft $C_U C_V^T$ (không trọng số bậc) | 0.0561 ± 0.0113 | 0.0302 ± 0.0060 | Không phân biệt chủ đề phổ biến và chủ đề hiếm |
| Attr-BiModGNN-v2 — Latent cosine $H_U H_V^T$ | 0.0013 ± 0.0009 | 0.0007 ± 0.0004 | Hai nhánh $H_U, H_V$ không căn chỉnh cùng không gian |

![Hình 6: Tổng hợp đánh giá phản biện — Gợi ý chủ đề hạ nguồn, Suy luận quy nạp/Cold-Start không rò rỉ và Cắt bỏ có kiểm soát](figures/fig6_v2_evaluation_and_inductive.png)

Kết quả Bảng 6 cung cấp bằng chứng thực nghiệm thẳng thắn cho hai câu hỏi lớn:
- Thứ nhất, **vector ẩn $H_U, H_V$ hoàn toàn thất bại khi tính cosine trực tiếp (`Recall@10 = 0.0013`)** vì hàm mục tiêu $L_{\text{bmod}}$ chỉ căn chỉnh không gian phân hoạch $C_U, C_V$ chứ không có hàm mất mát căn chỉnh trực tiếp giữa hai nhánh chiếu riêng biệt $H_U$ và $H_V$. Do đó, không được giả định $H_U, H_V$ sẵn sàng cho dự đoán liên kết nếu không bổ sung đầu mất mát tương phản/tái tạo cạnh.
- Thứ hai, **xác suất mềm kết hợp trọng số bậc $C_U (C_V \odot \log(1+d_V))^T$** (`Recall@10 = 0.1713`, `NDCG@10 = 0.1267`) vượt `SVD-128` về chất lượng xếp hạng `NDCG@10` (+0.0132) và tương đương `Recall@10` (0.1710), nhưng vẫn thấp hơn rõ rệt so với `BiMod-BRIM (K=16)` (`NDCG@10 = 0.1534`) và `Popularity` (`Recall@10 = 0.2111`).

#### 3.7. Mở rộng quy mô lên 100,024 kho GitHub: Phình đại cạnh chiếu và kiểm định 10 seeds

Để kiểm tra khả năng mở rộng khi dữ liệu tăng gấp ~4.5 lần, nghiên cứu đánh giá trên toàn bộ mạng GitHub thu thập (100,024 kho mã nguồn): `github_100k_core` (14,450 chủ đề, 679,167 cạnh) và `github_100k_full` (97,881 chủ đề, 798,055 cạnh). Cả hai đồ thị đều liên thông hoàn toàn (1 thành phần liên thông — 100% LCC).

Phép đo đại số trên ma trận thưa $A A^T$ cho thấy khi chiếu đầy đủ đồ thị 100,024 kho xuống một phía, số cạnh vô hướng U–U phình từ 679,167 lên **1,055,576,527 cạnh (gấp 1,554.22 lần)** trên Core và **1,055,591,633 cạnh (gấp 1,322.71 lần)** trên Full. Việc dựng đồ thị chiếu đầy đủ không lọc ngưỡng vượt quá giới hạn bộ nhớ trên cấu hình thử nghiệm (ước tính > 40 GB RAM trong `igraph`), khiến `Proj-Louvain` và `Proj-Leiden` bản tiêu chuẩn bị tràn bộ nhớ (OOM). Ngược lại, **mọi phương pháp vận hành trực tiếp trên cạnh hai phía gốc** đều tránh được hiện tượng OOM này: `BiMod-BRIM` chạy ngay trên CPU trong 1.4–1.9 s với bộ nhớ $O(|E|)$, còn `Attr-BiModGNN-v2` tiêu thụ Peak VRAM **`1,744.0 MB` (33.9 s/seed)** trên Core và **`2,916.8 MB` (53.5 s/seed)** trên Full (10 seeds Kaggle GPU Tesla T4).

Bảng 7 tổng hợp kết quả **10 seeds (42..51)** trên cả hai đồ thị 100K, tách bạch **`BiMod-BRIM (K=16)`** và **`BiMod-Louvain (K tự do)`** cùng kiểm định chính **Mann–Whitney U chính xác hiệu chỉnh Holm–Bonferroni** ($m = 6$ phép so sánh với V2 trên mỗi tập).

**Bảng 7: Kết quả mở rộng quy mô 100K GitHub (10 seeds Kaggle T4 / CPU, Holm–Bonferroni m = 6)**

| Tập dữ liệu (100K, 10s) | Phương pháp | Q_bip (mean ± std) | Coherence (Lift) | Seed-Topic NMI | k_u | p_MW-Holm (vs V2, m=6) | VRAM / Thời gian |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 100K Core | Attr-BiModGNN-v2 (Gated) | 0.4745 ± 0.0171 | 0.6116 (+0.0270) | 0.3724 | 15.6 | — | 1744.0 MB / 33.9s |
| 100K Core | Attr-BiModGNN-v1 (α=1.0) | 0.0471 ± 0.0769 | 0.5889 (+0.0043) | 0.0570 | 15.2 | 6.5e-05 (*) | 1059.0 MB / 28.2s |
| 100K Core | BiModGNN (w/o Attr, lịch V1) | 0.4645 ± 0.0091 | 0.6141 (+0.0294) | 0.4362 | 16.0 | 0.1903 (ns) | 1027.6 MB / 26.9s |
| 100K Core | BiMod-BRIM (K=16, CPU) | 0.4976 ± 0.0024 | 0.6293 (+0.0350) | 0.4725 | 16.0 | 0.0032 (thua) | CPU / 1.4s |
| 100K Core | BiMod-Louvain (K tự do, CPU) | **0.5139 ± 0.0205** | **0.6325 (+0.0391)** | 0.4282 | 1813.9 | 0.0032 (thua) | CPU / 15.6s |
| 100K Core | Spectral-CoClus (CPU) | 0.4235 ± 0.0199 | 0.6133 (+0.0286) | **0.4742** | 16.0 | 0.0002 (*) | CPU / 2.8s |
| 100K Core | SHGP (NeurIPS 2022) | 0.2946 ± 0.0425 | 0.6135 (+0.0288) | 0.4237 | 16.0 | 6.5e-05 (*) | 968.3 MB / 19.0s |
| 100K Core | Proj-Louvain / Proj-Leiden | OOM (1.055 tỷ cạnh) | — | — | — | — | >40 GB RAM |
| 100K Full | Attr-BiModGNN-v2 (Gated) | 0.5237 ± 0.0128 | 0.6184 (+0.0237) | 0.4298 | 15.4 | — | 2916.8 MB / 53.5s |
| 100K Full | Attr-BiModGNN-v1 (α=1.0) | 0.2430 ± 0.0998 | 0.6082 (+0.0136) | 0.2192 | 15.0 | 6.5e-05 (*) | 1762.5 MB / 42.1s |
| 100K Full | BiModGNN (w/o Attr, lịch V1) | 0.4901 ± 0.0213 | 0.6180 (+0.0234) | 0.4660 | 16.0 | 0.0015 (*) | 1708.5 MB / 40.5s |
| 100K Full | BiMod-BRIM (K=16, CPU) | 0.5294 ± 0.0052 | 0.6386 (+0.0233) | **0.4933** | 16.0 | 0.2799 (ns) | CPU / 1.9s |
| 100K Full | BiMod-Louvain (K tự do, CPU) | **0.5413 ± 0.0147** | **0.6602 (+0.0421)** | 0.4314 | 12369.6 | 0.0371 (thua) | CPU / 17.8s |
| 100K Full | Spectral-CoClus (CPU) | 0.0435 ± 0.1246 | 0.5958 (+0.0012) | 0.0275 | 16.0 | 6.5e-05 (*) | CPU / 4.9s |
| 100K Full | SHGP (NeurIPS 2022) | 0.3565 ± 0.0235 | 0.6215 (+0.0268) | 0.4648 | 16.0 | 6.5e-05 (*) | 1452.1 MB / 42.4s |
| 100K Full | Proj-Louvain / Proj-Leiden | OOM (1.055 tỷ cạnh) | — | — | — | — | >40 GB RAM |

Trên quy mô 100K, điểm đáng chú ý là dù `github_100k_full` **liên thông hoàn toàn (1 thành phần liên thông — 100% LCC)**, `Spectral-CoClus` vẫn sụp đổ trên 9/10 seeds (`Q_bip = 0.0435 ± 0.1246`, `NMI = 0.0275`) do hiện tượng khu trú phổ (spectral localization) trước 62.09% chủ đề đuôi dài chỉ có bậc 1. Ngược lại, `Attr-BiModGNN-v2` giữ ổn định (0.5237 ± 0.0128, tương đương thống kê với `BiMod-BRIM (K=16)` 0.5294, `p = 0.2799`). Tuy nhiên, trên `100k_core`, V2 thua có ý nghĩa cả `BiMod-BRIM` (0.4976, 1.4 s CPU) lẫn `BiMod-Louvain` (0.5139), và trên cả hai đồ thị 100K, `BiMod-BRIM (K=16)` đạt `Seed-Topic NMI` vượt trội (0.4725 và 0.4933) chỉ trong dưới 2 giây CPU.

![Hình 7: Mở rộng quy mô lên 100,024 kho GitHub: So sánh Q_bip 10 seeds và phình đại cạnh chiếu một phía](figures/fig7_github_100k_scalability.png)

#### 3.8. Kiểm chứng tổng quát hóa liên nền tảng trên GitHub 25K và Hugging Face Hub (Model–Tag)

Để thực hiện hai phép kiểm chứng độc lập — (i) **kiểm chứng độ nhạy quy tắc lọc** khi **không loại chủ đề `python`** trên GitHub, và (ii) **kiểm chứng tổng quát hóa liên nền tảng** khi chuyển sang một hệ sinh thái khác ngoài GitHub — nghiên cứu chạy hai thực nghiệm qua **5 hạt giống (42..46)** trên Google Colab GPU Tesla T4 (cố định `K = 16`, `200 epochs`, cùng siêu tham số ở Bảng 1):
- **Kiểm chứng độ nhạy `GitHub 25K Full-Topic`:** không phải cấp quy mô thứ ba mà là phiên bản giữ nguyên chủ đề `python` và toàn bộ 40,822 chủ đề đuôi dài trên cùng ngưỡng lọc `stars ≥ 50, forks ≥ 10` (25,000 kho, 225,328 cạnh; 1 thành phần liên thông, 64.51% chủ đề bậc 1), nhằm kiểm tra kết quả có phụ thuộc vào việc loại bỏ `python` ở hai cấp quy mô chính 21K và 100K hay không.
- **Hugging Face Hub Model–Tag:** mạng mô hình AI và thẻ công nghệ sau lọc metadata và mã ngôn ngữ ISO (23,872 mô hình, 10,508 thẻ, 176,378 cạnh; 30 thành phần liên thông, LCC chiếm 99.79% mô hình).

Nhằm bảo đảm đối chứng công bằng với phương pháp tối ưu modularity cổ điển, `BiMod-BRIM` trong thực nghiệm này dùng **khởi tạo ngẫu nhiên đa lần (`5× multi-start` mỗi seed)** độc lập hoàn toàn với `Spectral-CoClus`, thay vì kế thừa phân hoạch từ `Spectral-CoClus` (khởi tạo từ phân hoạch phổ suy biến trên Hugging Face làm BRIM kẹt ngay tại 0.0006). Đồng thời, vì Hugging Face có 30 thành phần liên thông, nghiên cứu đo bổ sung `Spectral-CoClus` (5 seeds) riêng trên **thành phần liên thông lớn nhất (LCC: 23,822 mô hình × 10,475 thẻ)** để loại bỏ bất lợi từ các thành phần rời rạc.

**Bảng 8: Kiểm chứng tổng quát hóa liên nền tảng 5 seeds trên GitHub 25K và Hugging Face Hub Model–Tag (Colab T4 GPU, K = 16, Holm–Bonferroni m = 3 cho GitHub 25K và m = 4 cho Hugging Face)**

| Tập dữ liệu (5 seeds) | Phương pháp | Q_bip (mean ± std) | Cụm hoạt động (U/V) | p_MW-Holm (vs V2) | Thời gian TB/seed | Đầu vào văn bản (MiniLM) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| GitHub 25K (25K×40.8K) | Spectral-CoClus (Dhillon 2001) | 0.2480 ± 0.0499 | 16.0 / 16.0 | 0.0238 (*) | 2.06 s | Không |
| GitHub 25K (25K×40.8K) | BiMod-BRIM (Barber 2007, K=16, 5×) | 0.5460 ± 0.0080 | 16.0 / 16.0 | 1.0000 (ns) | 2.38 s | Không |
| GitHub 25K (25K×40.8K) | Attr-BiModGNN-v2 (w/o MiniLM — SVD) | **0.5506 ± 0.0112** | 16.0 / 16.0 | 1.0000 (ns) | 11.15 s | Không |
| GitHub 25K (25K×40.8K) | Attr-BiModGNN-v2 (Full — Đề xuất) | 0.5465 ± 0.0161 | 15.4 / 16.0 | — | 15.21 s | Có (chưa đo riêng Cold-Start) |
| Hugging Face (23.9K×10.5K) | Spectral-CoClus (toàn đồ thị, 30 CCs) | 0.0005 ± 0.0001 | 16.0 / 16.0 | 0.0317 (*) | 1.07 s | Không |
| Hugging Face (LCC 99.8%) | Spectral-CoClus (lọc LCC, 5s bổ sung) | 0.2067 ± 0.0942 | 16.0 / 16.0 | 0.0317 (*) | 1.02 s | Không |
| Hugging Face (23.9K×10.5K) | BiMod-BRIM (Barber 2007, K=16, 5×) | **0.4793 ± 0.0053** | 16.0 / 16.0 | 0.0317 (thua) | 0.89 s | Không |
| Hugging Face (23.9K×10.5K) | Attr-BiModGNN-v2 (w/o MiniLM — SVD) | 0.4280 ± 0.0164 | 16.0 / 16.0 | 0.8413 (ns) | 3.05 s | Không |
| Hugging Face (23.9K×10.5K) | Attr-BiModGNN-v2 (Full — Đề xuất) | 0.4224 ± 0.0112 | 16.0 / 16.0 | — | 3.85 s | Có (chưa đo riêng Cold-Start) |

*\*Ghi chú: Với n = 5 seeds, p_MW_raw tối thiểu hai phía bằng 2/C(10.5) ≈ 0.007937; hiệu chỉnh Holm–Bonferroni cho m = 3 trên GitHub 25K (0.0238) và m = 4 trên Hugging Face (0.0317).*

![Hình 8: Kiểm chứng tổng quát hóa liên nền tảng 5 seeds (Q_bip và thời gian chạy) trên GitHub 25K và Hugging Face Hub](figures/fig8_cross_platform_5seeds.png)

Trên GitHub 25K (1 thành phần liên thông), Attr-BiModGNN-v2 (Full) đạt Q_bip = 0.5465 ± 0.0161, vượt có ý nghĩa Spectral-CoClus (0.2480 ± 0.0499, p_MW-Holm = 0.0238 (*)) và tương đương BiMod-BRIM 5× (0.5460 ± 0.0080, p = 1.0000). Trên Hugging Face Hub, việc tồn tại 29 thành phần rời rạc nhỏ khiến Spectral-CoClus trên toàn đồ thị suy biến xuống 0.0005 ± 0.0001. Khi lọc đúng về **LCC (99.79% mô hình)**, Spectral-CoClus hồi phục lên **0.2067 ± 0.0942** nhưng vẫn thấp hơn gấp đôi so với Attr-BiModGNN-v2 (0.4224 ± 0.0112, p_MW-Holm = 0.0317 (*) với m = 4) và BiMod-BRIM 5× (0.4793 ± 0.0053, vượt có ý nghĩa V2 với p_MW-Holm = 0.0317). Kết quả này xác nhận cả hai nguyên nhân cùng tác động lên phân rã phổ: thành phần rời rạc gây sụp đổ hoàn toàn trên Hugging Face, còn tỷ lệ lớn thẻ bậc 1 (38.65%–64.51%) tiếp tục làm giảm mạnh chất lượng phổ ngay cả trên đồ thị liên thông hoàn toàn.

Nhất quán với kiểm toán biến nhiễu ở Mục 3.4, trên cả hai tập của Bảng 8, bản thuần cấu trúc `Attr-BiModGNN-v2 (w/o MiniLM — SVD)` (dùng chung lịch `warmup = 40`) đạt `Q_bip` ngang bằng hoặc hơi nhỉnh hơn bản `Full` (0.5506 vs 0.5465 trên GitHub 25K; 0.4280 vs 0.4224 trên Hugging Face; đều `p_MW = 0.8413`, không có ý nghĩa). Như vậy, trên phân cụm tĩnh, bổ sung MiniLM không nâng `Q_bip` mà giữ mức đánh đổi nhỏ (~0.004–0.006) để hỗ trợ đầu vào văn bản.

Về ngữ nghĩa các đồng cụm, GitHub 25K tách rõ Web/Mobile (`react`, `flutter`, `vue`, `typescript`, 3,326 kho), Deep Learning cơ bản (`deep-learning`, `pytorch`, `tensorflow`, 3,325 kho), GenAI/Agents (`llm`, `openai`, `mcp`, `ai-agents`, `rag`, 3,227 kho), Cloud/DevOps (`kubernetes`, `docker`, `aws`, 2,312 kho), Thị giác máy tính (`ultralytics`, `yolov5`, `opencv`, 2,245 kho), Suy luận LLM (`ollama`, `llama`, `inference`, 2,095 kho), Tài chính định lượng (`OpenBB`, `TradingAgents`, 942 kho) và An ninh mạng (`mitre-attack`, `incident-response`, 822 kho).

Trên Hugging Face Hub, các cụm lớn gồm nền tảng lõi (`transformers`, `pytorch`, `diffusers`, `sentence-transformers`, 4,464 mô hình), LLM hội thoại/GGUF (`conversational`, `gguf`, `imatrix`, `uncensored`, 4,228 mô hình), sinh văn bản và mã nguồn (`DeepSeek-V3.2`, `Qwen2.5`, `mlx`, `code`, 3,251 mô hình), CLIP và chuỗi thời gian (`chronos-2`, `clip`, 1,387 mô hình), đa phương thức (`Florence-2`, `gemma-4`, 1,259 mô hình), OCR (`Unlimited-OCR`, `GLM-OCR`, 831 mô hình) và tổng hợp giọng nói (`XTTS-v2`, `VieNeu-TTS`, 622 mô hình). Hình 9 (minh họa hạt giống đại diện **seed 42**, $Q_{\text{bip}} = 0.4072$ trong trung bình 5 seeds 0.4224 ± 0.0112) cho thấy ngoài đường chéo chính, hai cột dọc đậm ở Tag Cluster 4 (`transformers`, `pytorch`, `diffusers`) và Tag Cluster 8 (`conversational`, `gguf`, `quantized`) lý giải vì sao `Q_bip` trên Hugging Face (~0.42) thấp hơn GitHub (~0.55): nhiều cụm mô hình chuyên biệt vẫn dùng chung hai nhóm thẻ hạ tầng này.

![Hình 9: Ma trận khối đồng cụm (C_U^T A C_V chuẩn hóa theo hàng) của Attr-BiModGNN-v2 trên Hugging Face Hub (seed 42 đại diện, Q_bip = 0.4072)](figures/fig9_hf_cocluster_matrix.png)

Cuối cùng, kiểm tra định tính bài toán gợi ý thẻ cho mô hình `all-MiniLM-L6-v2` trên Hugging Face củng cố trực tiếp phát hiện của Bảng 6: dùng thuần tích vô hướng xác suất cụm $c_u c_v^\top$ khiến mọi thẻ trong cùng cụm 4 bị bão hòa thành điểm 1.0000 (do đầu ra softmax tiến sát dạng one-hot sau 200 epochs), trong khi Bảng 6 đã chứng minh cosine trên vector ẩn $\cos(H_U, H_V)$ không thể dùng độc lập (`Recall@10 = 0.0013`) vì hai nhánh chiếu không căn chỉnh cùng không gian. Do đó, để xếp hạng thẻ phân tách mịn trên hệ thống thực tế, không nên dùng đơn thuần $c_u c_v^\top$ hay $\cos(H_U, H_V)$ của mô hình phân cụm, mà cần dựa vào tương đồng ngữ nghĩa văn bản (MiniLM) kết hợp độ phổ biến thẻ nội cụm hoặc huấn luyện thêm đầu mất mát tái tạo cạnh / tương phản chéo hai phía.

---

### 4. THẢO LUẬN, HẠN CHẾ VÀ Ý NGHĨA THỰC TIỄN

#### 4.1. Phân tích thẳng thắn nghịch lý thuộc tính văn bản, độ nhất quán ngữ nghĩa và số cụm k_u

Một kết quả xuyên suốt cần nhìn nhận thẳng thắn là: khi loại bỏ biến nhiễu lịch huấn luyện (`warmup = 40`) bằng đối chứng `V2 SVD-only`, bổ sung đặc trưng văn bản MiniLM **không nâng `Q_bip` tĩnh** trên bất kỳ tập GitHub hay Hugging Face nào (ngược lại, `V2 SVD-only` ngang bằng hoặc nhỉnh hơn `V2 Full` trên cả `github_core`, `github_full`, `GitHub 25K` và `Hugging Face`), đồng thời trên chỉ số ngoại sinh **Seed-Topic NMI** (100K), V2 cũng thấp hơn nhóm thuần cấu trúc (`BiMod-BRIM`, `w/o Attr`, `Spectral-CoClus`).

Hiện tượng này gắn với ba yếu tố:
1. **Nhiễu từ vựng giao lĩnh vực trong mô tả kho mã nguồn:** Nhiều kho thuộc các chủ đề hạt giống khác nhau (như `web`, `devops`, `machine-learning`) chia sẻ cùng từ vựng mô tả kỹ thuật (“lightweight library”, “CLI tool”, “open-source framework”), khiến tín hiệu văn bản khi tối ưu chung với phạt cân bằng `L_col_norm` có thể làm mờ ranh giới cộng đồng cấu trúc vốn thể hiện trực tiếp qua cạnh đồng xuất hiện chủ đề.
2. **Hiệu ứng vi-cụm `k_u` và tách riêng `Lift_U`:** Khi tách riêng `BiMod-BRIM (K=16)` và `BiMod-Louvain (K tự do)` ở Bảng 3 và Bảng 7, Coherence Lift của `BiMod-BRIM (K=16)` trên `github_full` (+0.0219) và `100k_full` (+0.0233) gần như ngang bằng V2 (+0.0205 và +0.0237), trong khi `BiMod-Louvain` tăng vọt lên +0.0575 (`k_u = 4,717.7`) và +0.0421 (`k_u = 12,369.6`) do chia nhỏ mạng thành hàng nghìn vi-cụm. Bên cạnh đó, phép đo tách riêng **`Lift_U` trên tập kho $U$** ở Mục 3.4 và 3.6 xác nhận chất lượng ngữ nghĩa nội cụm không phụ thuộc vào việc trộn thêm nút từ khóa $V$.
3. **Tính tự tham chiếu của Q_bip:** Vì cả `BiMod` và `Attr-BiModGNN-v2` đều tối ưu trực tiếp Q_bip, việc dùng Q_bip làm thước đo chính tạo lợi thế cấu trúc trước `SHGP`, `Proj-Louvain` và `Proj-Leiden`. Do đó, đánh giá toàn diện bắt buộc phải đặt NMI ngoại sinh, `Lift_U`, tác vụ hạ nguồn và chi phí tài nguyên ngang hàng với Q_bip.

#### 4.2. Các hạn chế phương pháp luận và hướng phát triển tiếp theo

Nghiên cứu còn bảy giới hạn cần ghi nhận rõ:
- **Tính tối giản kiến trúc (`V1_fair + Centering` so với cụm Gated Fusion V2):** Cả cắt bỏ tĩnh 10 seeds (Bảng 4 và lô cô lập RNG: 0.4973 vs 0.5011, `p_MW-Holm = 0.4949`) lẫn đối chứng Cold-Start 0 cạnh không rò rỉ trên Kaggle T4 (Bảng 5: 0.1140 vs 0.1343, `p_MW = 0.6905`) đều chứng minh kiến trúc tối giản `V1_fair + Centering` (bỏ hẳn nhánh SVD, cổng sigmoid và `svd_drop`) đạt hiệu năng tương đương thống kê với `V2 Đầy đủ`. Vì vậy, trong triển khai thực tế cần ưu tiên biến thể tối giản thay vì giữ cơ chế dung hợp có cổng phức tạp hơn.
- **Hiệu năng trên đồ thị nhỏ (`Wisconsin`):** Với mạng chỉ có 265 nút, các thuật toán cổ điển (`Proj-Leiden`, `Spectral-CoClus`) vượt trội GNN cả về NMI lẫn độ ổn định giữa các hạt giống.
- **Giả định biết trước số cụm K và chuẩn hóa $I(K; L)$:** Các thí nghiệm GitHub và Hugging Face đều cố định `K = 16`, dù trên Hugging Face số nhóm lớn tự nhiên chỉ khoảng 8–11 cụm; ngoài ra khi mở rộng sang $K$ rất lớn cần chuẩn hóa thêm $L_{\text{mi}} / \ln K$.
- **Nguy cơ tương đồng vòng tròn (Feature–Evaluation Circularity):** Dù dùng hai mô hình ngôn ngữ khác nhau (`all-MiniLM-L6-v2` cho đầu vào và `BAAI/bge-small-en-v1.5` cho đánh giá), cả hai vẫn mã hóa cùng trường văn bản mô tả kho.
- **Phạm vi đối chứng các mô hình học sâu và phép chiếu có lọc ngưỡng:** `BiCoN+GCN` [15] đã được tái lập từ toàn văn Eq. (5)–(10) (do chưa tìm thấy kho mã nguồn chính thức) và đối chứng 10 seeds trên GitHub 21K (Bảng 3b), song `COIN` và `CP-GNN` tự cài đặt mới chạy 5 seeds trên WebKB; các công trình liên quan khác như `ABC` [17], `STERLING` [18], `TPO` [19], `BiNE` [8], `BiGI` [9], `LP-BRIM` [10] và phép chiếu có lọc ngưỡng trọng số mới được tổng quan về mặt phương pháp chứ chưa đưa vào bảng đối chứng thực nghiệm. Đối với `BiMod-BRIM`, kết quả trên Hugging Face (0.0006 khi khởi tạo từ Spectral so với 0.4793 ± 0.0053 khi dùng 5× multi-start) cho thấy BRIM rất nhạy với điểm khởi tạo và cần multi-start.
- **Cộng đồng chồng lấp và căn chỉnh không gian ẩn:** Đánh giá phân cụm hiện dùng nhãn cứng argmax thay vì cộng đồng chồng lấp trên $C_U, C_V$. Cả Bảng 6 lẫn kiểm chứng gợi ý thẻ trên Hugging Face đều cho thấy cần bổ sung hàm mất mát tái tạo cạnh hoặc tương phản chéo hai phía nếu muốn khai thác trực tiếp $H_U, H_V$ cho hệ gợi ý mà không bị bão hòa xác suất cụm.
- **Khác biệt chuẩn nền Coherence và cô lập RNG giữa các lô cũ:** Bảng 3 và 7 dùng nền ngẫu nhiên toàn cục từ lô thực nghiệm ban đầu, còn Bảng 4, 5 và lô kiểm toán bổ sung dùng nền hoán vị bảo toàn kích thước cụm kèm cô lập RNG riêng cho từng cặp `(mô hình, seed)` (và mới chạy 5 seeds ở kiểm chứng liên nền tảng Bảng 8).

#### 4.3. Ý nghĩa đối với ứng dụng thực tế và quá trình nghiên cứu của người học

Với bài toán phân cụm tĩnh, suy luận quy nạp và gợi ý chủ đề cơ bản trên mạng hai phía thực tế, `BiMod-BRIM (K=16)` đa khởi tạo trên CPU (0.3–2.4 s) kết hợp `Topic-Majority` (1.29 ms) hoặc `Text-kNN` / `Text K-Means` (1.58 ms, chi phí suy luận $O(|U_{\text{new}}|\cdot d)$) vẫn gọn nhẹ, tránh OOM tự nhiên và hiệu quả hơn `Attr-BiModGNN-v2`.

Hướng tối ưu modularity hai phía khả vi bằng GNN (và đặc biệt là phiên bản tối giản `V1_fair + Centering`) chỉ phù hợp khi hệ thống học sâu đầu – cuối cần tầng phát hiện cộng đồng khả vi trong bộ nhớ thấp (< 3 GB VRAM cho khoảng 200 nghìn nút) để huấn luyện chung với các tác vụ đa nhiệm cần lan truyền ngược gradient, hoặc trên các mạng hai phía có tỷ lệ nút đuôi dài bậc 1 cao nơi phân rã phổ dễ suy biến.

Quá trình tự kiểm toán có hệ thống (phát hiện lỗi thang $\sqrt{K}-1$, tách hai biến thể `BiMod`, che rò rỉ `degree_u` và `stars`/`forks` ở Cold-Start, đối chứng kiến trúc tối giản `V1_fair + Centering`, tách biến nhiễu lịch huấn luyện `SVD-only`, kiểm tra điều kiện LCC trên Hugging Face và đo Link Prediction) cho thấy giá trị của đánh giá phản biện trong việc tránh ngộ nhận từ một chỉ số đơn lẻ.

---

## PHẦN 3: PHẦN KẾT LUẬN

Tiểu luận đã thiết kế, cài đặt và đánh giá phản biện `Attr-BiModGNN` (V1, V2 và biến thể tối giản `V1_fair + Centering`) cho bài toán phát hiện cộng đồng trực tiếp trên đồ thị hai phía có thuộc tính. Tổng hợp thực nghiệm 10 seeds trên 3 benchmark chuẩn và 4 cấu hình GitHub (21K, 100K) cùng kiểm chứng 5 seeds trên GitHub 25K, Hugging Face Hub và các lô kiểm toán bổ sung rút ra năm kết luận chính:

1. **Khả năng mở rộng của họ phương pháp trực tiếp hai phía:** Trên mạng 100,024 kho (798,055 cạnh), phép chiếu đầy đủ $A A^T$ tạo 1.055 tỷ cạnh gây OOM (> 40 GB RAM), trong khi mọi phương pháp trực tiếp hai phía — gồm `BiMod-BRIM` trên CPU (1.4–1.9 s) và `Attr-BiModGNN-v2` (`1.74–2.92 GB` VRAM trên T4) — đều vận hành ổn định. Trên các mạng có tỷ lệ nút đuôi dài bậc 1 rất cao (38.7%–64.5%), V2 duy trì độ ổn định nơi `Spectral-CoClus` suy biến nặng (`github_100k_full` 100% LCC: 0.5237 vs 0.0435; Hugging Face lọc LCC: 0.4224 vs 0.2067).
2. **Đóng góp thực chất, vượt qua BiCoN (CIKM 2022) và tính tối giản kiến trúc:** Đối chứng trực tiếp 10 seeds trên Kaggle GPU T4 (Bảng 3b) xác nhận hai cải tiến cốt lõi của tiểu luận khắc phục trực tiếp nút thắt toán học của `BiCoN+GCN` [15] tại $K=16$: chuẩn hóa phạt chống sụp cụm chia $2(\sqrt{K}-1)$ và khử lệch tâm văn bản nâng chính `BiCoN+GCN` từ `0.3095 → 0.4603` (Core) và `0.2840 → 0.3860` (Full), còn kiến trúc `BipartiteResidualLayer + LayerNorm + MLP + L_mi` của `V1_fair + Centering` (`0.4894 / 0.5361`) và `Attr-BiModGNN-v2` (`0.5021 / 0.5600`) tiếp tục vượt có ý nghĩa toàn bộ biến thể BiCoN ($p_{\text{MW-Holm}} = 5.4\text{e-}05$ đến $0.0058$), đồng thời tránh được lỗi OOM trên 12 GB GPU của `BiCoN+GCN` gốc ở quy mô lớn. Trong nội bộ kiến trúc đề xuất, phần lớn mức tăng $Q_{\text{bip}}$ của V2 so với V1 đến từ chuẩn hóa thang phạt $\alpha/(\sqrt{K}-1)$ (+0.3493) và khử lệch tâm văn bản (+0.0343). Trên Kaggle GPU T4 cô lập RNG, trên `github_core` cả phân cụm tĩnh 10 seeds (0.4973 ± 0.0088 vs 0.5011 ± 0.0107, `p_MW-Holm = 0.4949`; Levene `p = 0.7270`) lẫn Cold-Start 0 cạnh không rò rỉ (0.1140 ± 0.0377 vs 0.1343 ± 0.0386, `p_MW = 0.6905`), kiến trúc tối giản `V1_fair + Centering` đạt hiệu năng tương đương bản V2 đầy đủ (còn trên `github_full` nhiều chủ đề đuôi dài, V2 nhỉnh hơn nhẹ: `0.5600 vs 0.5361`, `p = 0.0115`); `Modality Dropout` chủ yếu khắc phục sự phụ thuộc nhánh SVD do chính V2 đưa vào (0.1343 → 0.0645). Kiểm chứng bổ sung cũng cho thấy chuẩn hóa $L_{\text{mi}} / \ln K$ cho `Q_bip = 0.5100 ± 0.0069` tương đương bản gốc (0.5039 ± 0.0135, `p_MW = 0.6905`).
3. **Đối chứng thẳng thắn với thuật toán cổ điển và biến nhiễu thuộc tính:** Khi tách bạch BiMod-BRIM (K=16) và BiMod-Louvain (K tự do), V2 vượt BiMod-BRIM ở lô Bảng 3 trên `github_full` 21K (0.5694 vs 0.5527, p = 0.0021), song chênh lệch này không còn giữ được ý nghĩa thống kê khi cô lập RNG (0.5598 ± 0.0192, p_MW-Holm = 0.2460); V2 ngang bằng trên GitHub 25K (0.5465 vs 0.5460, p = 1.0) và `100k_full` (0.5237 vs 0.5294, p = 0.28), nhưng thua trên `100k_core` (0.4745 vs 0.4976, p = 0.0032), thua BiMod-BRIM 5× trên Hugging Face (0.4224 vs 0.4793, p_MW-Holm = 0.0317 với m = 4), thua ở Seed-Topic NMI và trên tập nhỏ Wisconsin. Khi loại bỏ biến nhiễu lịch huấn luyện (`warmup = 40`) qua 10 seeds Kaggle T4, biến thể thuần cấu trúc V2 SVD-only đạt Q_bip tĩnh ngang bằng hoặc nhỉnh hơn V2 Full trên cả bốn đồ thị (0.5137 trên Core, 0.5697 trên Full, 0.5506 trên GitHub 25K và 0.4280 trên Hugging Face).
4. **Suy luận quy nạp, Cold-Start không rò rỉ và tác vụ hạ nguồn:** Khi che chặt `degree_u = 0` (và kiểm chứng không rò rỉ gián tiếp từ `stars`/`forks`: 0.1343 → 0.1321, `p_MW = 0.8413`), các heuristic nhẹ dựa trên `BiMod-BRIM` vẫn dẫn đầu cả suy luận có cạnh (`Topic-Majority`: 0.4927 vs 0.4821), Cold-Start (`Text-kNN`: 0.3658, `Text K-Means`: 0.2719 vs 0.1140–0.1699, `p_MW-Holm = 0.0476`) lẫn gợi ý chủ đề hạ nguồn (`BiMod-BRIM`: `NDCG@10 = 0.1534`, `Popularity`: `Recall@10 = 0.2111` vs `V2`: 0.1713 / 0.1267). Đồng thời, cả Bảng 6 (`Recall@10 = 0.0013`) lẫn kiểm chứng trên Hugging Face khẳng định không thể dùng trực tiếp $\cos(H_U, H_V)$ hay $c_u c_v^\top$ bão hòa để gợi ý thẻ mà không có hàm mất mát căn chỉnh cạnh riêng.
5. **Tổng quát hóa liên nền tảng:** Kiểm chứng 5 seeds trên Hugging Face Hub (23,872 mô hình × 10,508 thẻ, `Q_bip = 0.4224 ± 0.0112`, 16.0/16.0 cụm trong 3.85 s/seed) xác nhận khung tối ưu modularity hai phía khả vi hoạt động ổn định ngoài phạm vi GitHub và tách rõ các hệ sinh thái công nghệ AI chính, đồng thời củng cố kết luận thực tiễn rằng `BiMod-BRIM` đa khởi tạo vẫn là lựa chọn mạnh nhất cho phân cụm tĩnh trên CPU.

---

## PHẦN 4: TÀI LIỆU THAM KHẢO

[1]. Michael J. Barber (2007), “Modularity and community detection in bipartite networks”, *Physical Review E*, 76(6), 066102.

[2]. Anton Tsitsulin, John Palowitch, Bryan Perozzi và Emmanuel Müller (2023), “Graph Clustering with Graph Neural Networks (DMoN)”, *Journal of Machine Learning Research (JMLR)*, 24(127), trang 1–21, arXiv:2006.16904.

[3]. Linhao Luo, Yixiang Fang, Xin Cao, Xiaofeng Zhang và Wenjie Zhang (2021), “Detecting Communities from Heterogeneous Graphs: A Context Path-based Graph Neural Network Model (CP-GNN)”, *Proceedings of the 30th ACM International Conference on Information and Knowledge Management (CIKM ’21)*, trang 1170–1180, arXiv:2109.02058.

[4]. Yaming Yang, Ziyu Guan, Zhe Wang, Wei Zhao, Cai Xu, Weigang Lu và Jianbin Huang (2022), “Self-supervised Heterogeneous Graph Pre-training Based on Structural Clustering (SHGP)”, *Advances in Neural Information Processing Systems (NeurIPS 2022)*, arXiv:2210.10462.

[5]. Baoyu Jing, Yuchen Yan, Yada Zhu và Hanghang Tong (2022), “COIN: Co-Cluster Infomax for Bipartite Graphs”, *NeurIPS 2022 GLFrontiers Workshop*, arXiv:2206.00006.

[6]. Inderjit S. Dhillon (2001), “Co-clustering documents and words using bipartite spectral graph partitioning”, *Proceedings of the 7th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD ’01)*, trang 269–274.

[7]. Dongkuan Xu, Wei Cheng, Bo Zong, Jingchao Ni, Dongjin Song, Wenchao Yu, Yuncong Chen, Haifeng Chen và Xiang Zhang (2019), “Deep Co-Clustering”, *Proceedings of the 2019 SIAM International Conference on Data Mining (SDM ’19)*, trang 414–422.

[8]. Ming Gao, Leihui Chen, Xiangnan He và Aoying Zhou (2018), “BiNE: Bipartite Network Embedding”, *Proceedings of the 41st International ACM SIGIR Conference on Research and Development in Information Retrieval (SIGIR ’18)*, trang 715–724.

[9]. Jiangxia Cao, Xixun Lin, Shu Guo, Luchen Liu, Tingwen Liu và Bin Wang (2021), “Bipartite Graph Embedding via Mutual Information Maximization (BiGI)”, *Proceedings of the 14th ACM International Conference on Web Search and Data Mining (WSDM ’21)*, trang 635–643.

[10]. Xin Liu và Tsuyoshi Murata (2010), “An efficient algorithm for optimizing bipartite modularity in bipartite networks”, *Journal of Advanced Computational Intelligence and Intelligent Informatics*, 14(4), trang 408–415.

[11]. Chun Wang, Shirui Pan, Ruiqi Hu, Guodong Long, Jing Jiang và Chengqi Zhang (2019), “Attributed Graph Clustering: A Deep Attentional Embedding Approach (DAEGC)”, *Proceedings of the 28th International Joint Conference on Artificial Intelligence (IJCAI ’19)*, trang 3670–3676.

[12]. Filippo Maria Bianchi, Daniele Grattarola và Cesare Alippi (2020), “Spectral Clustering with Graph Neural Networks for Graph Pooling (MinCutPool)”, *Proceedings of the 37th International Conference on Machine Learning (ICML ’20)*, trang 874–883.

[13]. Kawin Ethayarajh (2019), “How Contextual are Contextualized Word Representations? Comparing the Geometry of BERT, ELMo, and GPT-2 Embeddings”, *Proceedings of EMNLP-IJCNLP 2019*, trang 55–65.

[14]. Jianlin Su, Jiarun Cao, Weijie Liu và Yangwenwen Ou (2021), “Whitening Sentence Representations for Better Semantics and Faster Retrieval”, *arXiv preprint arXiv:2103.15316*.

[15]. Cangqi Zhou, Yuxiang Wang, Jing Zhang, Jiqiong Jiang và Dianming Hu (2022), “End-to-end Modularity-based Community Co-partition in Bipartite Networks”, *Proceedings of the 31st ACM International Conference on Information and Knowledge Management (CIKM ’22)*, trang 2711–2720, doi:10.1145/3511808.3557309.

[16]. Benoît Hurpeau (2026), “Differentiable Tripartite Modularity for Clustering Heterogeneous Graphs”, *arXiv preprint arXiv:2602.09864*.

[17]. Junghoon Kim, Kaiyu Feng, Gao Cong, Diwen Zhu, Wenyuan Yu và Chunyan Miao (2022), “Attributed Bipartite Co-clustering”, *Proceedings of the VLDB Endowment (PVLDB)*, 15(10), trang 2134–2147, doi:10.14778/3547305.3547318.

[18]. Baoyu Jing, Yuchen Yan, Kaize Ding, Chanyoung Park, Yada Zhu, Huan Liu và Hanghang Tong (2024), “STERLING: Synergistic Representation Learning on Bipartite Graphs”, *Proceedings of the AAAI Conference on Artificial Intelligence (AAAI ’24)*, 38(12), trang 12976–12984, doi:10.1609/aaai.v38i12.29195, arXiv:2302.05428.

[19]. Renchi Yang, Yidu Wu, Xiaoyang Lin, Qichen Wang, Tsz Nam Chan và Jieming Shi (2024), “Effective Clustering on Large Attributed Bipartite Graphs”, *Proceedings of the 30th ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD ’24)*, trang 3782–3793, doi:10.1145/3637528.3671764.
