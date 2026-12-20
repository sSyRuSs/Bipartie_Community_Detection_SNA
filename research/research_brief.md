# Đề cương Nghiên cứu (Research Brief) — Đề tài 3

- **Ngày khởi tạo:** 2026-11-22
- **Hình thức đầu ra:** Khóa luận tốt nghiệp / Đồ án nghiên cứu
- **Thư mục dự án:** `D:\Long\SNA\bipartite_gnn_community_detection\`
- **Trạng thái:** `IN_PROGRESS` (Chờ người dùng duyệt đề cương và phương pháp trước khi chạy thực nghiệm chính thức)

---

## 1. Tên đề tài dự kiến
- **Tiếng Việt:** *Phát hiện cộng đồng trực tiếp trên đồ thị hai phía có thuộc tính bằng Mạng Nơ-ron Đồ thị tối ưu Bipartite Modularity khả vi*
- **Tiếng Anh:** *End-to-End Community Detection on Attributed Bipartite Graphs via Differentiable Bipartite Modularity GNN (`Attr-BiModGNN`)*

## 2. Đặt vấn đề (Problem Statement)
Trong phân tích mạng xã hội và hệ sinh thái phần mềm mở, nhiều hệ thống có bản chất tự nhiên là **đồ thị hai phía có thuộc tính** $G = (U, V, E, X_U, X_V)$ — ví dụ điển hình là mạng **GitHub Repository – Topic** ($U$: kho mã nguồn kèm mô tả/ngôn ngữ/chỉ số hoạt động; $V$: chủ đề/topic; $E$: liên kết repo gắn topic).

Cách tiếp cận truyền thống thường chiếu đồ thị hai phía xuống đồ thị một phía (unipartite projection: repo–repo hoặc topic–topic) rồi áp dụng các thuật toán cổ điển như Louvain hoặc Leiden. Quy trình này gặp 3 hạn chế lớn:
1. **Mất thông tin và tạo clique giả:** Một topic phổ biến có bậc $d$ tạo ra $d(d-1)/2$ cạnh giả trong đồ thị chiếu, làm nhiễu cấu trúc cộng đồng và tăng mạnh mật độ cạnh.
2. **Bỏ qua thuộc tính ngữ nghĩa của nút:** Thuật toán cấu trúc thuần túy không khai thác nội dung mô tả repo hay ngữ nghĩa tên topic.
3. **Các mô hình học sâu dị thể hiện tại chưa tối ưu trọn vẹn cho bài toán này:** `CP-GNN` (CIKM 2021) và `SHGP` (NeurIPS 2022) vẫn cần bước K-Means hậu xử lý (2 giai đoạn) và không đồng phân cụm theo modularity hai phía; trong khi `COIN` (NeurIPS 2022 Workshop) đồng phân cụm end-to-end nhưng khởi tạo đặc trưng ngẫu nhiên (không dùng thuộc tính) và không tối ưu trực tiếp Barber's Bipartite Modularity.

## 3. Câu hỏi nghiên cứu (Research Questions)
- **RQ1 (Hiệu quả tránh phép chiếu):** So với hướng chiếu một phía + Louvain/Leiden và các phương pháp đồng phân cụm cổ điển, mô hình Bipartite GNN tối ưu trực tiếp Barber's Bipartite Modularity khả vi có nâng cao chất lượng đồng phân cụm trên cả dữ liệu thực tế (GitHub Repo–Topic) và benchmark có nhãn chuẩn hay không?
- **RQ2 (Đóng góp của thuộc tính & thành phần hàm mất mát):** Việc tích hợp thuộc tính ngữ nghĩa của nút ($X_U, X_V$) và kết hợp mục tiêu Bipartite Modularity khả vi với điều chuẩn chống sụp cụm / Co-Cluster Infomax tác động thế nào đến độ chính xác (NMI/ARI), độ nhất quán ngữ nghĩa nội cụm và độ ổn định qua nhiều seed?
- **RQ3 (Khả năng mở rộng trên phần cứng phổ thông):** Công thức tính toán phân tích nhân tử thưa $O(|E|\cdot K)$ có cho phép huấn luyện ổn định trên đồ thị hàng chục nghìn nút và gần 200 nghìn cạnh với GPU phổ thông (NVIDIA RTX 3050 4 GB VRAM) hay không?

## 4. Nguồn dữ liệu & Tính xác thực (Data Provenance)
1. **Dữ liệu thực tế chính (Đọc chỉ-đọc, không sửa dữ liệu gốc):**
   - Nguồn: [manifest.json](file:///d:/Long/SNA/GitHub_Repository_Topic_SNA_Project%20(1)/github_repo_topic_sna/data/processed/manifest.json) từ dự án `GitHub_Repository_Topic_SNA_Project (1)`.
   - Quy mô sau làm sạch (`min_stars=50`, `min_forks=10`, loại topic `"python"`):
     - Tập nút $U$ (Repositories): **21.555** nút (`repositories.csv`)
     - Tập nút $V$ (Topics): **36.762** nút (`topic_frequency.csv`)
     - Tập cạnh $E$ (Repo–Topic links): **186.200** cạnh (`repo_topics.csv`)
   - Lưu ý giới hạn dữ liệu đã ghi nhận: Dữ liệu thu thập phân tầng theo 16 seed topics (2018–2026), không phải mẫu ngẫu nhiên của toàn bộ GitHub; không có nhãn cộng đồng ground-truth tuyệt đối nên sẽ đánh giá bằng nhóm độ đo cấu trúc + ngữ nghĩa + ổn định.
2. **Bộ dữ liệu Benchmark học thuật có nhãn chuẩn (để so sánh NMI/ARI công bằng):**
   - Nhóm đồ thị hai phía Document–Keyword theo chuẩn của bài **COIN (NeurIPS 2022 Workshop)**: **WebKB** ($|U|=4.199, |V|=1.000$, 4 lớp), **Wisconsin** ($|U|=265, |V|=1.703$, 5 lớp), **IMDB** ($|U|=617, |V|=1.878$, 17 lớp).
   - *(Tùy chọn mở rộng)*: Trích xuất đồ thị hai phía Paper–Term / Paper–Author từ **ACM** hoặc **DBLP** (theo CP-GNN/SHGP) để kiểm chứng thêm khả năng tổng quát hóa.

## 5. Ràng buộc phần cứng & Công cụ
- **Phần cứng hiện có:** NVIDIA GeForce RTX 3050 Laptop GPU (**4 GB VRAM**).
- **Ngăn xếp kỹ thuật:** Python, PyTorch, PyTorch Geometric (hoặc sparse matrix PyTorch thuần để tối ưu VRAM), `scikit-learn`, `igraph`/`leidenalg`, `sentence-transformers` (tính sẵn embedding văn bản một lần và lưu cache trên đĩa để không tốn VRAM khi huấn luyện GNN).

## 6. Sản phẩm đầu ra của Khóa luận
1. Bộ tài liệu nghiên cứu chuẩn hóa (`literature_notes.md`, `research_brief.md`, `methodology.md`, báo cáo kết quả).
2. Bộ mã nguồn thực nghiệm tái lập được (reproducible pipeline, cố định seed, lưu log/checkpoint/metrics).
3. So sánh định lượng toàn diện (Baselines cổ điển vs. Baselines học sâu vs. `Attr-BiModGNN`) + nghiên cứu cắt bỏ (*ablation study*) + phân tích trực quan hóa các cộng đồng Repo–Topic thực tế phát hiện được.
