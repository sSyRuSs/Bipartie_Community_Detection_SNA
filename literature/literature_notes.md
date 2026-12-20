# Tổng hợp Chuyên sâu 3 Bài báo Hội nghị Cốt lõi (Đề tài 3)

Tài liệu này tóm tắt kỹ thuật trực tiếp từ toàn văn PDF tải qua `literature-search-arxiv` của 3 bài báo hội nghị/workshop nền tảng cho hướng **Phát hiện cộng đồng trên đồ thị hai phía / dị thể bằng Học sâu (GNN)**.

---

## 1. COIN: Co-Cluster Infomax for Bipartite Graphs
- **Tác giả:** Baoyu Jing, Yuchen Yan, Yada Zhu, Hanghang Tong (UIUC & IBM Research)
- **Hội nghị:** NeurIPS 2022 GLFrontiers Workshop (`arXiv:2206.00006v2`)
- **PDF nội bộ:** [COIN_2206.00006v2.pdf](file:///d:/Long/SNA/bipartite_gnn_community_detection/literature/pdfs/COIN_2206.00006v2.pdf)
- **Liên kết arXiv:** https://arxiv.org/abs/2206.00006

### Bài toán & Ý tưởng cốt lõi
- Giải bài toán học tự giám sát và **đồng phân cụm mềm (soft co-clustering)** trực tiếp trên đồ thị hai phía $G = (U, V, E)$.
- Khắc phục nhược điểm của các phương pháp học tương phản chỉ xét từng cặp nút (dễ chọn nhầm cặp nút cùng cụm làm mẫu âm) và các phương pháp ước lượng thông tin tương hỗ (MI) bằng mạng nơ-ron vốn kém ổn định.
- **Đóng góp chính:** Tính **chính xác và khả vi** thông tin tương hỗ giữa hai tập cụm $I(K; L)$ để tối ưu trực tiếp bằng lan truyền ngược (back-propagation).

### Kiến trúc & Hàm mất mát
1. **Bipartite Graph Encoder ($\mathcal{E}$, 2 tầng, $d=128$):** Truyền thông điệp 2 bước (2-hop) giữa $U$ và $V$ dùng ma trận kề chuẩn hóa theo hàng $A_{VU}, A_{UV}$:
   $$\hat{\mathbf{V}}^l = \delta_2([\delta_1(A_{VU}\mathbf{U}^{l-1}W_1^l) \,\|\, \mathbf{V}^{l-1}] W_2^l), \quad \mathbf{U}^l = \delta_2([\delta_1(A_{UV}\hat{\mathbf{V}}^l W_3^l) \,\|\, \mathbf{U}^{l-1}] W_4^l)$$
2. **Cluster Networks ($\mathcal{C}_U, \mathcal{C}_V$):** Xuất phân phối xác suất gán cụm $p(k|\mathbf{u}) \in \mathbb{R}^{N_K}$ và $p(l|\mathbf{v}) \in \mathbb{R}^{N_L}$.
3. **Co-Cluster Mutual Information $I(K; L)$:**
   $$p(k, l) = \sum_{(u,v) \in E} \frac{1}{|E|} p(k|\mathbf{u}) p(l|\mathbf{v}), \quad I(K; L) = \sum_{k,l} p(k,l) \log \frac{p(k,l)}{p(k)p(l)}$$
4. **Instance-Wise Objective ($\mathcal{L}_I$):** InfoNCE kéo cặp cạnh $(u, v) \in E$ lại gần và đẩy mẫu âm $(u, v') \notin E$ ra xa, với hàm đo tương đồng $\mathcal{S}(\mathbf{u}, \mathbf{v})$ là MLP 2 tầng.
5. **Hàm mục tiêu tổng:** $\max \mathcal{L} = \lambda I(K; L) + \mathcal{L}_I$.

### Dữ liệu & Kết quả công bố trong bài (Co-clustering — NMI %)
- **WebKB** ($|U|=4.199, |V|=1.000, |E|=342.882$, 4 lớp): **43.0%** (vượt DeepCC 40.5%, CCMod 40.1%, SCC 31.1%).
- **Wisconsin** ($|U|=265, |V|=1.703, |E|=25.479$, 5 lớp): **49.3%** (vượt DeepCC 46.7%, SCMK 42.9%).
- **IMDB** ($|U|=617, |V|=1.878, |E|=20.156$, 17 lớp): **31.9%** (vượt DeepCC 26.8%, SCC 25.5%).

### Hạn chế / Khoảng trống cần cải tiến
- Khởi tạo đặc trưng nút $\mathbf{U}^0, \mathbf{V}^0$ **ngẫu nhiên**, không khai thác thuộc tính văn bản/metadata sẵn có của nút.
- Cần lấy mẫu âm cho $\mathcal{L}_I$ và dùng MLP scorer; không tối ưu trực tiếp **Bipartite Modularity** (Barber's modularity) hay có cơ chế điều chuẩn chống sụp cụm cho mạng có phân bố bậc lệch mạnh (power-law).

---

## 2. CP-GNN: Detecting Communities from Heterogeneous Graphs: A Context Path-based GNN Model
- **Tác giả:** Linhao Luo, Yixiang Fang, Xin Cao, Xiaofeng Zhang, Wenjie Zhang
- **Hội nghị:** ACM CIKM 2021 (`arXiv:2109.02058v1`, DOI: `10.1145/3459637.3482250`)
- **PDF nội bộ:** [CP-GNN_2109.02058v1.pdf](file:///d:/Long/SNA/bipartite_gnn_community_detection/literature/pdfs/CP-GNN_2109.02058v1.pdf)
- **Liên kết arXiv:** https://arxiv.org/abs/2109.02058 | **Mã nguồn công bố:** `https://github.com/RManLuo/CP-GNN`

### Bài toán & Ý tưởng cốt lõi
- Phát hiện cộng đồng không giám sát cho **một loại nút mục tiêu (primary type $P$)** trên đồ thị dị thể mà **không cần chuyên gia định nghĩa trước meta-path**.
- Thay meta-path bằng **context path** độ dài $0 \dots K$ (nối hai nút chính qua tối đa $K$ nút phụ trợ), dùng GNN nhúng đệ quy toàn bộ thông tin đường đi ngữ cảnh trong thời gian tuyến tính.

### Kiến trúc & Hàm mất mát
1. **Embedding Transformation:** Chỉ học embedding gốc $Z_P$ cho nút chính, biến đổi sang đồ thị phụ trợ qua ma trận kề hai phía: $Z_T = \sigma(A_{ST} Z_S W + B)$.
2. **Relation Attention (Multi-head, $H=8$):** Dùng `NodeDropout` + `Mean` tạo vector tóm tắt đồ thị $h_S^l, h_T^l$, tính trọng số attention $\alpha_{ST}^{h,l}$ giữa các quan hệ.
3. **Context Path Aggregation + GRU:** Tổng hợp thông điệp theo từng quan hệ và cập nhật qua GRU để giảm hiện tượng *over-smoothing* khi $K$ tăng (tối ưu quanh $K=4$).
4. **Hàm mất mát:** Tối đa hóa xác suất đồng xuất hiện của các láng giềng ngữ cảnh ở độ dài $k=0 \dots K$ có trọng số độ dài $\alpha_k$ học được (Context Path Length Attention) kèm negative sampling ($n^+=20, n^-=3$).
5. **Bước phân cụm:** Chạy **K-Means** hậu xử lý trên $Z_P$ sau khi huấn luyện xong.

### Dữ liệu & Kết quả công bố trong bài (F1 / NMI / ARI / Purity)
- **ACM** (12.499 Paper, 3 lớp): F1 `0.8596`, NMI `0.4832`, ARI `0.3924`.
- **DBLP-A** (14.475 Author, 4 lớp): F1 `0.9125`, NMI `0.7089`, ARI `0.7660`.
- **IMDB** (4.275 Movie, 3 lớp): F1 `0.6140`, NMI `0.1225`, ARI `0.1231`.
- **AIFB** (7 loại nút, 104 loại cạnh): F1 `0.7659`, NMI `0.4147`, ARI `0.3898`.

### Hạn chế / Khoảng trống cần cải tiến
- **Quy trình 2 bước (không end-to-end):** Tách rời bước học embedding và bước phân cụm K-Means, nên hàm mất mát không trực tiếp tối ưu cấu trúc cộng đồng/modularity.
- **Chỉ phân cụm 1 loại nút chính** (không đồng phân cụm đồng thời cả hai phía repo và topic).
- Không tận dụng trực tiếp thuộc tính văn bản ban đầu của nút (khởi tạo $Z_P$ ngẫu nhiên).

---

## 3. SHGP: Self-supervised Heterogeneous Graph Pre-training Based on Structural Clustering
- **Tác giả:** Yaming Yang, Ziyu Guan, Zhe Wang, Wei Zhao, Cai Xu, Weigang Lu, Jianbin Huang (Xidian University)
- **Hội nghị:** NeurIPS 2022 (`arXiv:2210.10462v2`)
- **PDF nội bộ:** [SHGP_2210.10462v2.pdf](file:///d:/Long/SNA/bipartite_gnn_community_detection/literature/pdfs/SHGP_2210.10462v2.pdf)
- **Liên kết arXiv:** https://arxiv.org/abs/2210.10462 | **Mã nguồn công bố:** `https://github.com/kepsail/SHGP`

### Bài toán & Ý tưởng cốt lõi
- Tiền huấn luyện tự giám sát trên mạng thông tin dị thể (HIN) **không cần tạo cặp mẫu dương/âm** (khắc phục việc phải thiết kế augmentation thủ công theo từng miền dữ liệu).
- Gồm 2 mô-đun chia sẻ chung bộ trọng số attention: **Att-HGNN** (dùng `ie-HGCN` 2 tầng) và **Att-LPA** (lan truyền nhãn cứng có trọng số attention).

### Kiến trúc & Quy trình huấn luyện
1. **Khởi tạo:** Chạy LPA cổ điển đến khi hội tụ để lấy ma trận nhãn giả one-hot $Y^{[0]} \in \mathbb{R}^{|V|\times K}$, warm-up `Att-HGNN` trong 10–20 epoch.
2. **Vòng lặp luân phiên:**
   - `Att-HGNN` tính embedding $H^{[t]}$ và dự đoán softmax $P^{[t]} = \text{softmax}(H^{[t]} C^{[t-1]})$.
   - `Att-LPA` cập nhật nhãn giả $Y^{[t]}$ bằng đúng trọng số attention $\beta_i^{\psi(i,j)}$ của `Att-HGNN` và phép `one-hot(argmax(...))`.
   - Tối ưu Cross-Entropy giữa $P^{[t]}$ và $Y^{[t]}$ để cập nhật tham số (gồm cả trọng số attention).
3. **Độ phức tạp:** Gần tuyến tính $O(|V| + |E|)$; gộp mọi loại nút vào chung một không gian lớp (phù hợp với đồ thị dạng sao/hai phía nơi các loại nút cùng chia sẻ không gian chủ đề).

### Dữ liệu & Kết quả công bố trong bài (Object Clustering — K-Means trên embedding, NMI / ARI %)
- **MAG** (4 lớp): NMI `90.65%`, ARI `93.00%` (vượt HeCo 79.33/83.16).
- **ACM** (3 lớp): NMI `39.42%`, ARI `32.63%`.
- **DBLP** (4 lớp): NMI `73.30%`, ARI `77.31%` (vượt HeCo 68.81/74.05).
- **IMDB** (4 lớp): NMI `6.33%`, ARI `3.10%`.

### Hạn chế / Khoảng trống cần cải tiến
- Phụ thuộc mạnh vào phân hoạch khởi tạo của **LPA cổ điển**; trên đồ thị hai phía lệch bậc (như GitHub Repo–Topic có các topic rất phổ biến), LPA dễ sụp thành ít cụm lớn và không kiểm soát được số cụm $K$.
- Vẫn cần **K-Means hậu xử lý** khi đánh giá clustering trên embedding đã tiền huấn luyện, không tối ưu trực tiếp một mục tiêu chất lượng cộng đồng toàn cục như Bipartite Modularity.

---

## 4. Bảng so sánh tổng hợp & Khoảng trống nghiên cứu dẫn tới mô hình đề xuất

| Tiêu chí | COIN (NeurIPS'22 W) | CP-GNN (CIKM'21) | SHGP (NeurIPS'22) | **Mô hình đề xuất (`Attr-BiModGNN`)** |
| :--- | :---: | :---: | :---: | :---: |
| Học trực tiếp trên đồ thị hai phía / dị thể | Có (hai phía) | Có (dị thể) | Có (dị thể) | **Có (hai phía có thuộc tính)** |
| Đồng phân cụm 2 phía ($U$ và $V$ cùng lúc) | **Có** | Không (chỉ 1 loại) | Chung không gian (nhãn giả) | **Có (end-to-end $C_U, C_V$)** |
| Phân cụm End-to-End (không cần K-Means sau) | **Có** | Không (dùng K-Means) | Không (dùng K-Means) | **Có** |
| Khai thác thuộc tính văn bản / metadata nút | Không (khởi tạo random) | Không (khởi tạo random) | Có | **Có (text embedding + metadata)** |
| Tối ưu Bipartite Modularity khả vi | Không (dùng $I(K;L)$) | Không (context prob.) | Không (CE với LPA) | **Có ($Q_{\text{bip}}$ khả vi + Collapse Reg.)** |
| Độ phức tạp bộ nhớ/thời gian thân thiện GPU 4GB | Trung bình (InfoNCE + MLP) | Trung bình (sampling $K$-hop) | Tuyến tính $O(|V|+|E|)$ | **Tuyến tính thưa $O(|E|\cdot K)$** |
