# Phương pháp Nghiên cứu (Methodology v1) — `Attr-BiModGNN`

- **Phiên bản:** `v1.0` (2026-11-22)
- **Trạng thái:** `DRAFT — CHỜ NGƯỜI DÙNG DUYỆT`

---

## 1. Định nghĩa bài toán & Ký hiệu đồ thị
Xét một **đồ thị hai phía vô hướng có thuộc tính** $G = (U, V, E, X_U, X_V)$, trong đó:
- $U$ là tập nút phía thứ nhất (ví dụ: GitHub Repositories, $|U| = n$), mỗi nút $u \in U$ có vector đặc trưng $x_u \in \mathbb{R}^{d_u}$.
- $V$ là tập nút phía thứ hai (ví dụ: GitHub Topics, $|V| = m$), mỗi nút $v \in V$ có vector đặc trưng $x_v \in \mathbb{R}^{d_v}$.
- $E \subseteq U \times V$ là tập cạnh nối giữa $U$ và $V$ (không có cạnh nội bộ trong $U$ hay trong $V$), với ma trận liên kết hai phía thưa $A \in \{0, 1\}^{n \times m}$ và tổng số cạnh $M = |E|$.
- Vector bậc của hai tập nút là $d_U = A \mathbf{1}_m \in \mathbb{R}^n$ và $d_V = A^\top \mathbf{1}_n \in \mathbb{R}^m$.

**Mục tiêu (End-to-End Bipartite Co-Clustering):** Học đồng thời hai ma trận gán cộng đồng mềm:
$$C_U \in [0, 1]^{n \times K}, \quad C_V \in [0, 1]^{m \times K} \quad \left(\sum_{k=1}^K C_{U, u, k} = 1,\; \sum_{k=1}^K C_{V, v, k} = 1\right)$$
để ánh xạ cả hai tập nút $U$ và $V$ vào chung $K$ cộng đồng sao cho mật độ liên kết chéo nội cộng đồng cao hơn kỳ vọng ngẫu nhiên và đồng nhất về ngữ nghĩa thuộc tính. Nhãn cộng đồng cứng thu được bằng $\hat{y}_u = \arg\max_k C_{U, u, k}$ và $\hat{y}_v = \arg\max_k C_{V, v, k}$.

---

## 2. Kiến trúc mô hình đề xuất (`Attr-BiModGNN`)

### 2.1. Mã hóa đặc trưng đầu vào (Offline Feature Encoding)
Để phù hợp với giới hạn **4 GB VRAM (RTX 3050)**, đặc trưng ngữ nghĩa được trích xuất trước và lưu cache:
- **Trên GitHub Repo–Topic:**
  - $X_U$: nối vector ngữ nghĩa từ mô hình nhẹ `all-MiniLM-L6-v2` (384 chiều) của chuỗi `name + description` với các đặc trưng metadata chuẩn hóa (`primary_language` one-hot/top-k, `log1p(stars)`, `log1p(forks)`).
  - $X_V$: vector ngữ nghĩa `all-MiniLM-L6-v2` của tên topic (thay dấu `-` bằng khoảng trắng) + `log1p(degree)`.
- **Trên Benchmark không có thuộc tính gốc (WebKB, Wisconsin, IMDB):**
  - Dùng đặc trưng TF-IDF / SVD (TruncatedSVD 128 chiều trên ma trận $A$ và $A^\top$) hoặc embedding học được, đảm bảo công bằng với các baseline không dùng thông tin ngoài.

### 2.2. Bộ mã hóa Bipartite GNN hai chiều (Bidirectional Bipartite Encoder)
Áp dụng 2 tầng truyền thông điệp hai chiều giữa $U$ và $V$ (kế thừa cơ chế cập nhật 2-hop của COIN và phép chiếu đặc thù theo loại nút của ie-HGCN/SHGP), dùng phép nhân ma trận thưa chuẩn hóa đối xứng $\tilde{A} = D_U^{-1/2} A D_V^{-1/2}$:

1. **Chiếu đầu vào về không gian ẩn chung $d = 128$:**
   $$H_U^{(0)} = \text{LayerNorm}(\text{ReLU}(X_U W_{U,0})), \quad H_V^{(0)} = \text{LayerNorm}(\text{ReLU}(X_V W_{V,0}))$$
2. **Tầng truyền thông điệp thứ $l \in \{1, 2\}$ (có kết nối dư — residual connection để chống over-smoothing):**
   $$H_U^{(l)} = \sigma\!\left(\text{Concat}\!\left[H_U^{(l-1)},\; \tilde{A} H_V^{(l-1)}\right] W_U^{(l)}\right) + H_U^{(l-1)}$$
   $$H_V^{(l)} = \sigma\!\left(\text{Concat}\!\left[H_V^{(l-1)},\; \tilde{A}^\top H_U^{(l-1)}\right] W_V^{(l)}\right) + H_V^{(l-1)}$$
   *(áp dụng Dropout $p = 0.3$ và LayerNorm sau mỗi tầng).*
3. **Đầu phân cụm mềm (Soft Co-Clustering Heads):**
   $$C_U = \text{softmax}\!\left(\frac{f_U(H_U^{(L)})}{\tau}\right) \in \mathbb{R}^{n \times K}, \quad C_V = \text{softmax}\!\left(\frac{f_V(H_V^{(L)})}{\tau}\right) \in \mathbb{R}^{m \times K}$$
   với $f_U, f_V$ là MLP 1–2 tầng và $\tau$ là nhiệt độ softmax (mặc định $\tau = 1.0$).

---

## 3. Hàm mất mát khả vi & Tối ưu độ phức tạp thưa $O(|E|\cdot K)$

### 3.1. Barber's Bipartite Modularity khả vi ($\mathcal{L}_{\text{bmod}}$)
Theo định nghĩa của Barber (2007/2010), modularity hai phía với ma trận $B = A - \frac{d_U d_V^\top}{M}$ là:
$$Q_{\text{bip}}(C_U, C_V) = \frac{1}{M} \operatorname{Tr}\!\left(C_U^\top B C_V\right) = \frac{1}{M} \operatorname{Tr}\!\left(C_U^\top A C_V\right) - \frac{1}{M^2} \left(C_U^\top d_U\right)^\top \left(C_V^\top d_V\right)$$

**Tính toán phân tích nhân tử thưa (không bao giờ cấp phát ma trận dày $n \times m$):**
- Số hạng thứ nhất: $\operatorname{Tr}(C_U^\top A C_V) = \sum_{(u,v) \in E} \sum_{k=1}^K C_{U, u, k} \cdot C_{V, v, k}$ → độ phức tạp **$O(|E| \cdot K)$**.
- Số hạng thứ hai: tính trước 2 vector kích thước $K$ là $s_U = C_U^\top d_U \in \mathbb{R}^K$ và $s_V = C_V^\top d_V \in \mathbb{R}^K$, rồi lấy tích vô hướng $s_U^\top s_V$ → độ phức tạp **$O((n + m) \cdot K)$**.
- Hàm mất mát cần tối thiểu hóa: $\mathcal{L}_{\text{bmod}} = -Q_{\text{bip}}(C_U, C_V)$.

### 3.2. Điều chuẩn chống sụp cụm hai phía ($\mathcal{L}_{\text{col}}$)
Mở rộng Collapse Regularization của DMoN cho cả hai tập nút $U$ và $V$ nhằm ngăn nghiệm tầm thường (mọi nút dồn vào 1 cụm):
$$\mathcal{L}_{\text{col}} = \frac{1}{2}\left[\left(\frac{\sqrt{K}}{n} \left\| \mathbf{1}_n^\top C_U \right\|_F - 1\right) + \left(\frac{\sqrt{K}}{m} \left\| \mathbf{1}_m^\top C_V \right\|_F - 1\right)\right]$$
*(Giá trị $\in [0, \sqrt{K}-1]$, đạt 0 khi phân bố kích thước cụm cân bằng đều).*

### 3.3. Thành phần bổ trợ (Ablation): Co-Cluster Mutual Information ($\mathcal{L}_{\text{mi}}$)
Kế thừa từ **COIN (NeurIPS 2022 Workshop)** để đánh giá sự cộng hưởng giữa Modularity và Lý thuyết thông tin:
$$P_{KL} = \frac{1}{M} C_U^\top A C_V \in \mathbb{R}^{K \times K}, \quad p_U = P_{KL}\mathbf{1}_K, \quad p_V = P_{KL}^\top\mathbf{1}_K$$
$$\mathcal{L}_{\text{mi}} = -I(K; L) = -\sum_{k=1}^K \sum_{l=1}^K P_{KL}(k,l) \log \frac{P_{KL}(k,l) + \epsilon}{p_U(k) p_V(l) + \epsilon}$$
*(Lưu ý: ma trận $P_{KL}$ chỉ có kích thước $K \times K$, tính trực tiếp từ danh sách cạnh thưa trong $O(|E|\cdot K)$).*

### 3.4. Hàm mất mát tổng thể
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{bmod}} + \alpha \mathcal{L}_{\text{col}} + \beta \mathcal{L}_{\text{mi}}$$
Trong đó $\alpha, \beta$ được khảo sát nhạy cảm siêu tham số (ví dụ $\alpha \in \{0.5, 1.0, 2.0\}$, $\beta \in \{0.0, 0.1, 0.5\}$).

---

## 4. Thiết kế Thực nghiệm (Experimental Protocol)

### 4.1. Tiền xử lý đồ thị GitHub Repo–Topic (chỉ đọc từ `data/processed/`)
- Đọc trực tiếp `repositories.csv` và `repo_topics.csv` (không sửa dữ liệu gốc).
- **Lọc nhiễu bậc quá thấp cho thực nghiệm GNN:** Thực hiện đối chiếu trên 2 cấu hình để minh bạch:
  1. *Core graph (chính):* Giữ các topic xuất hiện ở $\ge 5$ repo (loại topic siêu hiếm bậc 1–4 vốn gây cô lập/nhiễu), sau đó giữ thành phần liên thông lớn nhất (LCC). Ghi log đầy đủ số nút $|U|, |V|$, số cạnh $|E|$ trước và sau lọc.
  2. *Full graph (kiểm tra mở rộng):* Toàn bộ thành phần liên thông lớn nhất từ tập clean (21.555 repo, 36.762 topic, 186.200 cạnh) để đo bộ nhớ VRAM và thời gian chạy thực tế trên RTX 3050.

### 4.2. Các phương pháp đối chứng (Baselines)
1. **Nhóm cổ điển (không dùng Học sâu):**
   - `Proj-Louvain` & `Proj-Leiden`: Chiếu xuống đồ thị 1 phía (Repo–Repo và Topic–Topic theo trọng số Jaccard/co-occurrence như pipeline hiện có) rồi chạy Louvain / Leiden.
   - `Spectral-CoClus` (Dhillon 2001 — `scikit-learn` SpectralCoclustering): Đồng phân cụm phổ trực tiếp trên đồ thị hai phía.
   - `Bipartite-Louvain / BiMod` (hoặc Leiden trên đồ thị hai phía trực tiếp): Tối ưu modularity trên đồ thị hai phía không dùng đặc trưng nút.
2. **Nhóm Học sâu (từ các bài hội nghị đã lọc):**
   - `COIN` (NeurIPS 2022 Workshop): Bipartite GNN + Co-Cluster Infomax + InfoNCE (khởi tạo đặc trưng ngẫu nhiên / không thuộc tính).
   - `SHGP` (NeurIPS 2022) hoặc `CP-GNN` (CIKM 2021): Chạy theo mã nguồn/kiến trúc công bố trên đồ thị dị thể (2 loại nút $U, V$) + K-Means.
3. **Mô hình đề xuất & các biến thể Ablation:**
   - `Attr-BiModGNN (Full)`: Đầy đủ thuộc tính + $\mathcal{L}_{\text{bmod}} + \mathcal{L}_{\text{col}} + \mathcal{L}_{\text{mi}}$.
   - `BiModGNN (w/o Attr)`: Bỏ thuộc tính văn bản/metadata (chỉ dùng cấu trúc/SVD) để đo đóng góp của thuộc tính (trả lời RQ2).
   - `Attr-BiModGNN (w/o MI)`: $\beta = 0$ (chỉ dùng Modularity khả vi + Collapse Reg.).
   - `Attr-BiModGNN (w/o Col)`: $\alpha = 0$ (kiểm chứng hiện tượng sụp cụm khi thiếu điều chuẩn).

### 4.3. Bộ chỉ số đánh giá (Evaluation Metrics)
- **Trên Benchmark có nhãn chuẩn (WebKB, Wisconsin, IMDB):**
  - **NMI** (Normalized Mutual Information), **ARI** (Adjusted Rand Index), **Macro-F1** (khớp nhãn tối ưu bằng Hungarian algorithm), và **Barber's Bipartite Modularity ($Q_{\text{bip}}$)**.
- **Trên dữ liệu thực tế không có nhãn chuẩn (GitHub Repo–Topic):**
  - **Chất lượng cấu trúc hai phía:** Barber's Bipartite Modularity $Q_{\text{bip}}$ (tính trên nhãn cứng $\hat{y}_U, \hat{y}_V$ bằng cùng một hàm chuẩn hóa cho mọi thuật toán), tỷ lệ cạnh nội cụm (*Intra-community edge ratio*), Conductance trung bình.
  - **Chất lượng ngữ nghĩa (Semantic Coherence):** Độ tương đồng cosine trung bình nội cụm giữa embedding mô tả các repo trong cùng cộng đồng (và giữa repo với topic cùng cộng đồng), **chỉ tính bằng một encoder độc lập/hoặc ghi rõ tách biệt** để tránh thiên vị.
  - **Độ ổn định & Hiệu năng:** Độ ổn định phân hoạch **ARI / NMI giữa 5 seed ngẫu nhiên** (`seeds = [42, 43, 44, 45, 46]`), thời gian huấn luyện (giây/epoch), đỉnh bộ nhớ **Peak VRAM (MB)** trên RTX 3050.

### 4.4. Tiêu chí nghiệm thu thực nghiệm (Acceptance Criteria)
- Mọi phương pháp được chạy tối thiểu **5 random seeds**, báo cáo `mean ± std` và kiểm định ý nghĩa thống kê (paired t-test hoặc Wilcoxon signed-rank test khi so sánh chính).
- Không rò rỉ dữ liệu, không báo cáo kết quả từ dữ liệu synthetic/demo như dữ liệu thật.
- Mọi kết quả bảng biểu phải xuất tự động từ file log/JSON trong `experiments/outputs/` kèm cấu hình và mã phiên bản.
