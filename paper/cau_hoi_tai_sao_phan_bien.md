# BỘ CÂU HỎI PHẢN BIỆN "TẠI SAO...?" — ĐỀ TÀI ATTR-BIMODGNN

> Tài liệu ôn tập bảo vệ tiểu luận sau đại học (HUIT) — toàn bộ số liệu, công thức và lập luận bám sát bản chính thức `tieu_luan_attr_bimodgnn.md` (v6 final) và mã nguồn `src/data/features.py`.  
> **Nguyên tắc trả lời trước hội đồng:** Trả lời thẳng vào ý chính trong 15–30 giây → đưa con số/công thức chứng minh → thừa nhận trung thực nếu tham số đó là mặc định kinh nghiệm (chưa grid-search) hoặc đã bị chính nghiên cứu cắt bỏ chỉ ra giới hạn.

---

## PHẦN A — KIẾN TRÚC & SIÊU THAM SỐ ("TẠI SAO CHỌN CON SỐ NÀY?")

### 1. Tại sao phải là `Modality Dropout = 0.2` (không phải `0.0`, `0.5` hay `0.8`)?
- **Trả lời ngắn:** `p_drop = 0.2` là mức mặc định cân bằng để ép nhánh văn bản học cách tự đứng vững khi gặp nút Cold-Start (0 cạnh) mà không làm nhiễu quá mạnh quá trình hội tụ cấu trúc trên nhánh SVD.
- **Phân tích đánh đổi (trade-off):**
  - Nếu **`p_drop = 0.0` (tắt hẳn):** mô hình ỷ lại gần như hoàn toàn vào nhánh cấu trúc `SVD(128)` vì tín hiệu cạnh dự đoán `Q_bip` dễ hơn văn bản. Hậu quả là khi suy luận Cold-Start (không có cạnh, `x_svd_u = None`), `Q_bip` của V2 rớt hơn **2.5 lần** (`0.1699 → 0.0679`; trên lô cô lập RNG: `0.1343 → 0.0645`, `p_MW_raw = 0.0317`).
  - Nếu **`p_drop` quá lớn (0.5–0.8):** nhánh SVD bị tắt quá thường xuyên trong mỗi epoch, làm chậm hội tụ và tăng phương sai phân cụm tĩnh.
  - Ở **`p_drop = 0.2`:** trong 80% bước cập nhật, mô hình tận dụng đầy đủ cả cấu trúc lẫn văn bản để hội tụ mượt; trong 20% bước còn lại, nhánh thuộc tính buộc phải tự căn chỉnh về không gian cụm chung.
- **Điểm cộng phản biện thẳng thắn (nếu thầy cô hỏi đã grid-search chưa):** Em thừa nhận `0.2` là siêu tham số thiết kế ban đầu theo thông lệ dropout nhẹ (chưa quét lưới `0.1 / 0.2 / 0.3 / 0.5`). Quan trọng hơn, thực nghiệm đối chứng ở Bảng 5 cho thấy `svd_drop = 0.2` thực chất chỉ là cơ chế *vá lỗi phụ thuộc nhánh SVD* do chính V2 đưa vào — khi bỏ luôn nhánh SVD để dùng bản tối giản **`V1_fair + Centering`**, mô hình tự chạy Cold-Start đạt `0.1140 ± 0.0377`, tương đương thống kê với V2 đầy đủ (`0.1343 ± 0.0386`, `p_MW = 0.6905`) mà không cần thêm siêu tham số `svd_drop`.

---

### 2. Tại sao ở Bước 1, tập `U` phải mã hóa thành `409` chiều còn tập `V` lại là `385` chiều (và khác chiều như vậy thì GNN xử lý thế nào)?
- **Trả lời ngắn:** `409` và `385` **không phải siêu tham số chọn tùy ý**, mà là **tổng số chiều tự nhiên khi nối các trường thuộc tính sẵn có** của hai loại thực thể khác nhau trên đồ thị hai phía (`U`: `384 + 22 + 3 = 409`; `V`: `384 + 1 = 385`).
- **Phân rã chi tiết từng khối chiều (theo `src/data/features.py`):**
  - **Tập kho mã nguồn / mô hình `U` (`409 = 384 + 22 + 3`):**
    1. **`384` chiều văn bản:** kích thước đầu ra cố định của `all-MiniLM-L6-v2` mã hóa chuỗi `"full_name: description"` (chuẩn hóa L2).
    2. **`22` chiều one-hot phân loại (`Top-20 + Unknown + Other`):** trên GitHub là Top-20 ngôn ngữ lập trình phổ biến cộng thêm 1 cột `Unknown` (thiếu/rỗng) và 1 cột `Other` (gom các ngôn ngữ hiếm để tránh bùng nổ hàng trăm cột thưa). Trên Hugging Face dùng đúng khung 22 chiều này cho Top-20 pipeline/thư viện + `Unknown` + `Other`.
    3. **`3` chiều số liên tục (`log1p` + Z-score):** trên GitHub là `log1p(stars)`, `log1p(forks)` và `log1p(degree_u)` (đặt ở cột cuối `408`); trên Hugging Face là `log1p(likes)`, `log1p(downloads)` và `log1p(degree_u)`. Phải lấy **`log1p` trước `StandardScaler`** vì lượt sao/tải tuân theo phân phối lũy thừa đuôi dài (*power-law* từ hàng chục đến hàng trăm nghìn) — nếu chuẩn hóa tuyến tính trực tiếp sẽ bị vài kho khổng lồ làm bẹt toàn bộ phân bố còn lại.
  - **Tập chủ đề / thẻ `V` (`385 = 384 + 1`):**
    1. **`384` chiều văn bản:** đầu ra `all-MiniLM-L6-v2` mã hóa tên chủ đề sau khi thay gạch nối bằng khoảng trắng (ví dụ `"machine-learning"` → `"machine learning"`).
    2. **`1` chiều số liên tục:** `log1p(deg_v)` chuẩn hóa Z-score phản ánh độ phổ biến của chủ đề trên mạng.
    - *Tại sao `V` không có 22 chiều ngôn ngữ hay `stars/forks`?* Vì một nút chủ đề/thẻ về bản chất không sở hữu ngôn ngữ lập trình hay lượt sao/fork riêng như một kho mã nguồn.
- **Khác chiều (`409` vs `385`) thì truyền thông điệp thế nào?**
  - Mô hình dùng **hai tầng chiếu tuyến tính đầu vào tách biệt** (`Linear(409 → 128)` cho phía `U` và `Linear(385 → 128)` cho phía `V`) kèm `ReLU + LayerNorm`, đưa cả hai loại nút về **cùng không gian ẩn `128` chiều** trước khi bước vào 2 tầng truyền thông điệp hai phía — vừa đúng bản chất dị thể, vừa không cần đệm số 0 (*zero-padding*) vô nghĩa.
- **Chi tiết ghi điểm khi thầy cô hỏi về rò rỉ dữ liệu ở 3 cột số của `U`:**
  - Việc tách rõ cột `408` là `log1p(degree_u)` cho phép khi đánh giá **Cold-Start (0 cạnh)** chỉ cần che cứng cột `408 = 0.0`, và trong kiểm toán phản biện (Bảng 5) còn che luôn cả 3 cột `406..408` (`stars = forks = degree_u = 0.0`) để chứng minh không có rò rỉ gián tiếp (`Q_bip` hầu như bất biến: `0.1343 → 0.1321`, `p = 0.8413`).
  - *Thừa nhận thẳng thắn:* Trên 3 benchmark không có văn bản (`WebKB`, `Wisconsin`, `IMDB`), khung `409d/385d` không áp dụng mà thay bằng `TruncatedSVD(128)` cho cả `U` và `V`.

---

### 3. Tại sao dùng `all-MiniLM-L6-v2` (384 chiều) cho đầu vào, nhưng lại dùng `BAAI/bge-small-en-v1.5` để đo `Coherence`?
- **Trả lời ngắn:** Để giảm tối đa nguy cơ **tự đánh giá vòng tròn** (*circular evaluation*): nếu dùng đúng vector đầu vào của mô hình để chấm điểm độ nhất quán ngữ nghĩa đầu ra thì mô hình có dùng văn bản sẽ được ưu ái giả tạo.
- **Chi tiết kỹ thuật:**
  - `all-MiniLM-L6-v2` (384d) nhẹ, chạy nhanh trên 100K kho GitHub và 23.9K mô hình Hugging Face, có thể mã hóa trước và cache tensor để tiết kiệm VRAM.
  - `BAAI/bge-small-en-v1.5` (384d) là mô hình biểu diễn câu độc lập (kiến trúc và dữ liệu huấn luyện khác hẳn MiniLM) dùng riêng làm thước đo ngoại sinh cho `Semantic Coherence Lift`.
- **Thừa nhận thẳng thắn:** Dù hai mô hình khác nhau, cả hai vẫn đọc cùng trường văn bản mô tả kho — nên em đã ghi rõ đây là một giới hạn còn tồn tại ở Mục 4.2 và luôn đặt `Coherence Lift` song song với `Q_bip`, `Seed-Topic NMI` và tác vụ hạ nguồn `Recall@10 / NDCG@10`.

---

### 4. Tại sao phải khử lệch tâm (`Mean-Centering`) vector MiniLM mà không để nguyên hoặc dùng Whitening (ZCA/PCA)?
- **Trả lời ngắn:** Vì vector Transformer như MiniLM bị **dị hướng (anisotropy)** — bị nén vào một hình nón hẹp do các từ kỹ thuật chung (*"framework", "library", "api"*), làm hai kho ngẫu nhiên không liên quan vẫn có cosine dương mạnh.
- **Bằng chứng số liệu:**
  - Đo trên 10,000 cặp kho ngẫu nhiên: cosine trung bình của MiniLM thô là **`0.1452`** (21K) và **`0.1318`** (100K).
  - Chỉ cần trừ vector trung bình `μ` tính trên tập huấn luyện rồi chuẩn hóa L2 lại, cosine ngẫu nhiên về gần 0 (**`−0.0005`** trên 21K, **`+0.0014`** trên 100K).
  - Trong Bảng 4 (cắt bỏ 10 seeds), thêm đúng bước khử lệch tâm vào `V1_fair` nâng `Q_bip` từ **`0.4583 → 0.4926` (`+0.0343`)**, gần bằng toàn bộ phần chênh còn lại tới `V2 Full` (`0.5021`).
- **Tại sao không dùng Whitening toàn phần:** Whitening yêu cầu phân rã ma trận hiệp phương sai `384 × 384` và khuếch đại nhiễu ở các chiều phương sai nhỏ; `Mean-Centering` chỉ tốn `O(n·d)`, dễ khớp không rò rỉ trên tập train (`μ_train`) và áp dụng trực tiếp cho nút mới Cold-Start.

---

### 5. Tại sao chọn `TruncatedSVD(128)` và chiều ẩn `d = 128` (không phải 32, 64 hay 256)?
- **Trả lời ngắn:** `128` là điểm cân bằng chuẩn giữa độ giàu biểu diễn (đủ lớn hơn nhiều so với `K = 16` để giữ cấu trúc đa cụm lẫn văn bản 384 chiều) và giới hạn VRAM (< 3 GB trên đồ thị 100K nút × 98K chủ đề).
- **Chi tiết:**
  - Nếu `d` quá nhỏ (16–32): nút cổ chai khi nén đồng thời 409 chiều đầu vào của kho và cấu trúc 16 cộng đồng.
  - Nếu `d` quá lớn (256–512): tăng bậc hai số tham số tầng tuyến tính, dễ quá khớp trên đồ thị nhỏ (ngay ở `d = 128`, trên Wisconsin 265 nút GNN đã quá nhiều tham số so với cổ điển) và đẩy Peak VRAM trên `100K Full` vượt ngưỡng GPU 4 GB phổ thông (hiện tại `100K Full` ở `d = 128` tốn `2.92 GB`).
  - `128` cũng là kích thước ẩn tiêu chuẩn được dùng đồng nhất cho các baseline học sâu (`SHGP`, `COIN`, `CP-GNN`, `V1`, `V2`) để đảm bảo công bằng phần cứng (Bảng 1).

---

### 6. Tại sao chỉ dùng 2 tầng `BipartiteResidualLayer` kèm kết nối dư (`Residual`) và `Dropout = 0.3`?
- **Trả lời ngắn:** Trên đồ thị hai phía, **2 bước truyền thông điệp** tương ứng chính xác với **1 bước đi hai phía `U → V → U`** (và đối xứng `V → U → V`), đủ để mỗi kho thu nhận thông tin từ các kho cùng chia sẻ chủ đề mà chưa bị làm mịn quá mức (*over-smoothing*).
- **Giải thích từng chi tiết:**
  - **1 tầng:** nút `U` chỉ nhìn thấy nút `V` trực tiếp, chưa truyền được tương tác giữa hai kho chung chủ đề.
  - **≥ 3–4 tầng:** trên mạng scale-free như GitHub (có các chủ đề bậc rất cao), đường kính hữu hiệu rất nhỏ; tăng số tầng khiến mọi vector ẩn hội tụ về cùng một hướng (*over-smoothing*) và tăng mạnh VRAM.
  - **Kết nối dư (`Residual`) + `LayerNorm`:** giữ lại tín hiệu thuộc tính gốc `h^(0)` (đặc biệt quan trọng cho Cold-Start khi láng giềng = 0) và ổn định biên độ gradient giữa hai phía `U, V`.
  - **`Dropout = 0.3`:** mức điều chuẩn tiêu chuẩn trong GNN (cũng áp dụng giống hệt cho `SHGP` trong Bảng 1) để chống quá khớp trên tập cạnh quan sát.

---

### 7. Tại sao phải chuẩn hóa đối xứng `Ã = D_U^(-1/2) A D_V^(-1/2)` và kẹp bậc `d ≥ 1`?
- **Trả lời ngắn:** Chuẩn hóa đối xứng ngăn các nút siêu bậc (*hub* như `machine-learning` hay kho gắn rất nhiều chủ đề) áp đảo tổng thông điệp và giữ phổ giá trị riêng của `Ã` nằm gọn trong `[−1, 1]`; còn kẹp `d ≥ 1` để tránh chia 0 sinh `NaN` ở nút cô lập.
- **Bằng chứng thực tế trong dữ liệu:**
  - Nếu dùng `A` thô không chuẩn hóa: một chủ đề bậc 4,451 cộng dồn thông điệp lớn gấp hàng nghìn lần chủ đề bậc 1, gây bùng nổ gradient.
  - Nếu không kẹp `d ≥ 1` trước lũy thừa `−0.5`: tập benchmark **Wisconsin** có đúng **77 từ khóa bậc 0** sẽ lập tức tạo `Inf/NaN` ở ngay bước forward đầu tiên.

---

### 8. Tại sao thiết kế cổng Sigmoid `g = σ(W_g[h_svd; h_attr])` — và tại sao thực nghiệm lại cho thấy nó gần như hằng số (`0.476`)?
- **Trả lời ngắn:** Giả thuyết thiết kế ban đầu là nút có bậc cao (nhiều cạnh) nên đặt trọng số lớn hơn vào nhánh phổ `h_svd`, còn nút ít cạnh nên dựa nhiều hơn vào nhánh văn bản `h_attr`. Thực nghiệm phản biện cho thấy giả thuyết này **không tạo lợi ích đáng kể** trên dữ liệu thực tế.
- **Bằng chứng định lượng (Bảng 4):**
  - Đúng là `gate_u` có tương quan dương với `log1p(deg_u)` (`r = +0.607`), chứng tỏ cổng *có học xu hướng bậc*.
  - Tuy nhiên độ phân tán giữa các nút cực hẹp (`node_std = 0.010`, dao động quanh `0.47–0.49`), hiệu năng ngang hệt phép cộng trung bình cố định `0.5 / 0.5` (`p_MW-Holm = 1.0000`) và kiểm định phương sai Brown–Forsythe/Levene cũng không có ý nghĩa (`p = 0.2857`; lô cô lập RNG: `p = 0.7270`).
  - **Lý do kỹ thuật:** Cả hai nhánh `h_svd` và `h_attr` đã qua `LayerNorm` và tầng chiếu tuyến tính tự học biên độ trước khi vào cổng, nên mạng chỉ cần điều chỉnh trọng số bên trong hai phép chiếu tuyến tính thay vì phải mở/đóng cổng mạnh. Đây chính là lý do em khuyến nghị rút gọn sang `V1_fair + Centering`.

---

### 9. Tại sao chọn nhiệt độ Softmax `τ = 1.0`, `Adam (lr = 0.005, weight_decay = 1e-4)` và `200 epochs`?
- **Trả lời ngắn:** Đây là bộ siêu tham số chuẩn lấy theo họ mô hình tối ưu modularity khả vi (`DMoN`) và cố định xuyên suốt mọi đồ thị để tránh tinh chỉnh thiên vị (*cherry-picking*) cho từng tập.
- **Chi tiết kiểm chứng hội tụ:**
  - Hình 5 (đường cong hội tụ `soft Q_bip` và `L_total`) cho thấy với `lr = 0.005`, cả `V1_fair` và `V2` đều thoát khỏi vùng phẳng trong **20 epochs đầu** và bão hòa ổn định trước **200 epochs** trên toàn bộ tập từ 265 nút đến 100,024 nút.
  - **`τ = 1.0`** là mặc định của softmax chuẩn; tuy nhiên thực nghiệm Bảng 6 và Hugging Face cho thấy sau 200 epochs tối ưu `−Q_bip`, logits tăng lớn làm đầu ra softmax tiến sát one-hot (gây bão hòa `c_u · c_v^T = 1.0000` khi gợi ý chủ đề). Điều chỉnh nhiệt độ `τ > 1` hoặc thêm mất mát tái tạo cạnh là hướng cải tiến tự nhiên nếu muốn dùng cho hệ gợi ý.

---

## PHẦN B — HÀM MẤT MÁT & TOÁN HỌC

### 10. Tại sao tối ưu trực tiếp `Q_bip` của Barber mà không chiếu đồ thị xuống một phía rồi chạy Louvain/Leiden?
- **Trả lời ngắn:** Vì phép chiếu một phía `A·A^T` vừa gây **bùng nổ bộ nhớ (OOM)** vừa **xóa nhòa ranh giới cộng đồng** do tạo clique giả quanh các nút bậc cao.
- **Bằng chứng định lượng trong bài:**
  - Riêng một chủ đề phổ biến như `"machine-learning"` nối 4,451 kho đã đẻ ra khoảng **9.9 triệu cặp cạnh** khi chiếu.
  - Trên mạng 100,024 kho GitHub, số cạnh phình từ **798,055 cạnh** lên **1.055 tỷ cạnh vô hướng** (gấp **1,322–1,554 lần**), đòi hỏi > 40 GB RAM và gây OOM ngay lập tức cho `Proj-Louvain / Proj-Leiden`.
  - Ngay cả trên tập nhỏ không bị OOM (`WebKB`, `IMDB`, `GitHub 21K`), `Proj-Louvain / Proj-Leiden` đều thua có ý nghĩa thống kê trước `Attr-BiModGNN-v2` (ví dụ `github_full`: `0.4469` so với `0.5694`, `p = 7.6e-05`).

---

### 11. Tại sao công thức `Q_bip` trong bài chỉ tốn `O(|E|·K)` thay vì `O(n·m)`?
- **Trả lời ngắn:** Nhờ **tách vế ma trận rỗng hạng-1** `(d_U d_V^T) / M` ra khỏi phép nhân ma trận dày `n × m`, chỉ cần tính **đúng 1 phép nhân ma trận thưa** `A_CV = A · C_V`.
- **Biến đổi đại số nhanh trên bảng:**
  - Vế 1 (cạnh nội cụm): `Tr(C_U^T A C_V) = sum(C_U ⊙ (A · C_V))` → tính `A · C_V` tốn `O(|E|·K)`, nhân từng phần tử tốn `O(n·K)`.
  - Vế 2 (mô hình rỗng): `Tr(C_U^T d_U d_V^T C_V) = (d_U^T C_U) · (d_V^T C_V)^T` → chỉ là tích vô hướng của **hai vector `K` chiều**, tốn `O((n + m)·K)`, hoàn toàn không bao giờ tạo ma trận `n × m` (trên 100K × 98K, ma trận dày sẽ tốn gần 40 GB float32!).
  - Hơn nữa, `A_CV` được tái sử dụng luôn để tính ma trận `P_KL = (C_U^T A_CV) / M` cho `L_mi`.

---

### 12. Tại sao phải chia `L_col` cho `(√K − 1)` và đặt `α = 1.0`?
- **Trả lời ngắn:** Vì cực đại lý thuyết của hàm phạt chống sụp cụm `L_col` (từ DMoN) **tăng theo `(√K − 1)`**, nên nếu không chuẩn hóa thì khi tăng `K`, lực phạt chống sụp cụm sẽ đè bẹp lực tối ưu `Q_bip`.
- **Chứng minh cụ thể bằng số:**
  - Khi tất cả nút sụp về 1 cụm, `||1^T C_U||_2 = n`, do đó `L_col = √K − 1`.
  - Với `K = 4` (WebKB): `√4 − 1 = 1.0` (vừa khớp biên độ `L_bmod ∈ [−1, 1]`).
  - Với `K = 16` (GitHub): `√16 − 1 = 3.0` — lực phạt ở V1 bị phóng đại gấp **3 lần**, đẩy mô hình kẹt phẳng ở điểm yên ngựa (`Q_bip = 0.1090`).
  - Chia `L_col` cho `(√K − 1)` đưa `L_col_norm ∈ [0, 1]` ở **mọi `K`**, giữ `α = 1.0` có ý nghĩa nhất quán xuyên suốt từ `K = 4` tới `K = 17`. Trong Bảng 4, riêng phép chuẩn hóa này đã đóng góp **`+0.3493`** điểm `Q_bip` (`0.1090 → 0.4583`).

---

### 13. Tại sao chọn `β = 0.1` cho `L_mi` và tại sao phải đợi `warm-up = 40 epochs` mới bật `L_mi`?
- **Trả lời ngắn:** `L_mi = −I(K; L)` chỉ là số hạng phụ trợ (căn chỉnh sắc nét cặp cụm `U–V`), nên trọng số `β = 0.1` phải nhỏ hơn nhiều so với mục tiêu chính `Q_bip` (`1.0`); còn đợi 40 epochs là vì `I(K; L)` **bất biến theo hoán vị nhãn cụm**.
- **Giải thích bản chất toán học:**
  - `Q_bip` đòi hỏi cụm `k` của `U` phải khớp **đúng đường chéo** với cụm `k` của `V`.
  - Ngược lại, `I(K; L)` vẫn đạt cực đại ngay cả khi cụm 1 của `U` nối vào cụm 5 của `V` (lệch đường chéo!). Nếu bật `L_mi` ngay từ epoch 0 khi phân hoạch còn ngẫu nhiên, nó có thể kéo mô hình vào nghiệm hoán vị chéo xung đột với `Q_bip`.
  - Warm-up 40 epochs (20% tổng 200 epochs — thời điểm `Q_bip` đã thoát vùng phẳng ở Hình 5) để `Q_bip` định hình đường chéo trước, rồi mới bật `L_mi` làm nét biên cụm.
- **Thừa nhận thẳng thắn từ Bảng 4:** Trên `github_core`, tắt warm-up (`bật từ epoch 0`) cho `Q_bip = 0.4974` so với `0.5021` (`p_MW-Holm = 0.8099 ns`), cho thấy tác động thực tế của warm-up là nhẹ trên tập 21K nhưng vẫn là thiết kế toán học an toàn để tránh xung đột hoán vị (và cũng chính `warmup = 40` tạo ra sự khác biệt giữa lịch V1 và lịch V2 khi đối chiếu với `w/o Attr`).

---

### 14. Tại sao trong công thức `I(K; L)` lại cộng `ε = 10⁻¹²` ở CẢ tử số lẫn mẫu số, và tại sao không chia `I(K; L)` cho `ln K` từ đầu?
- **Trả lời ngắn:**
  - **Cộng `ε = 10⁻¹²` ở cả tử và mẫu:** để vừa tránh `log(0) = −∞` khi một ô `P_KL(k, l) = 0`, vừa đảm bảo khi `P_KL = 0` và `P_K P_L = 0` thì tỉ số `(0 + ε)/(0 + ε) = 1 → ln(1) = 0`, không sinh sai số số học hay gradient `NaN`.
  - **Về chuẩn hóa `/ ln K`:** Cực đại của `I(K; L)` tăng chậm theo hàm log (`ln 4 = 1.39` đến `ln 17 = 2.83`), nên với `β = 0.1`, biên độ `β·I(K; L) ∈ [0; 0.28]` luôn nhỏ hơn nhiều so với `L_bmod ∈ [−1, 1]`. Em đã chạy thực nghiệm kiểm chứng bổ sung 5 seeds trên Kaggle T4: chia `/ ln K` đạt `0.5100 ± 0.0069` so với bản gốc `0.5039 ± 0.0135` (`p_MW = 0.6905`, không khác biệt có ý nghĩa, độ lệch chuẩn gọn hơn). Vì vậy các bảng chính giữ nguyên công thức gốc và khuyến nghị dùng `−I(K; L) / ln K` khi mở rộng sang `K` rất lớn (hàng trăm cụm).

---

## PHẦN C — DỮ LIỆU, LÀM SẠCH & THIẾT KẾ THỰC NGHIỆM

### 15. Tại sao lại cố định `K = 16` cho cả GitHub và Hugging Face?
- **Trả lời ngắn:**
  - Trên **GitHub**, bộ dữ liệu được thu thập từ đúng **16 chủ đề hạt giống (`search_topic`)**, nên chọn `K = 16` cho phép vừa đánh giá phân cụm không giám sát vừa đối chiếu ngoại sinh bằng `Seed-Topic NMI`.
  - Trên **Hugging Face**, em giữ cùng `K = 16` để kiểm tra tính chuyển giao nguyên cấu hình siêu tham số (*zero-tuning transfer*) sang một nền tảng hoàn toàn mới.
- **Thừa nhận thẳng thắn:** Ma trận đồng cụm Hình 9 cho thấy trên Hugging Face số nhóm lớn tự nhiên chỉ khoảng 8–11 cụm, nên việc ép cố định `K = 16` là một giới hạn của bài toán đặt trước `K` (đã ghi rõ tại Mục 4.2).

---

### 16. Tại sao GitHub có cả 21K, 100K lẫn 25K — và tại sao lại loại chủ đề `"python"` ở 21K/100K rồi giữ lại ở 25K?
- **Trả lời ngắn:** GitHub thực chất chỉ có **2 cấp quy mô chính** là **21K** (phân tích sâu, cắt bỏ, BiCoN, Cold-Start, gợi ý chủ đề) và **100K** (kiểm chứng mở rộng quy mô & OOM) — cả hai đều áp dụng **thống nhất** quy tắc loại nhãn chủ đề quá chung `"python"`. Còn **GitHub 25K Full-Topic** ở Mục 3.8 **không phải cấp quy mô thứ 3**, mà là **kiểm chứng độ nhạy (*sensitivity check*) giữ nguyên `"python"`** để chứng minh kết luận không bị phụ thuộc vào bước lọc đó.
- **Lý do kỹ thuật:**
  - Ngưỡng `stars ≥ 50, forks ≥ 10` loại các kho rác, bài tập cá nhân và kho bỏ hoang không có cộng đồng rõ ràng.
  - Trên 2 cấp quy mô chính (`21K` và `100K`), nhãn `"python"` chỉ phản ánh ngôn ngữ lập trình (chiếm `35.9%–37.8%` tập dữ liệu, có tới 15,835 cạnh trên 100K và vốn đã nằm sẵn trong 22 chiều one-hot ngôn ngữ) nên loại ra để tránh 1 siêu nút ngôn ngữ kéo dính các mảng công nghệ khác nhau (Web, AI, DevOps).
  - Sau đó, tập kiểm chứng độ nhạy **GitHub 25K Full-Topic** giữ nguyên cả `"python"` lẫn toàn bộ 40,822 chủ đề đuôi dài cho `Q_bip = 0.5465 ± 0.0161` (ngang `BiMod-BRIM 5× = 0.5460`, vượt `Spectral-CoClus = 0.2480`), xác nhận hoàn toàn rằng kết luận không đổi dù giữ hay bỏ `"python"`.

---

### 17. Tại sao trên Hugging Face lại lọc `likes ≥ 2, downloads ≥ 1,000` và loại các thẻ `region:*`, `license:*`, ISO 639-1?
- **Trả lời ngắn:** Để đồ thị phản ánh **cộng đồng công nghệ AI thật sự** thay vì gom cụm theo thẻ hành chính/ngôn ngữ tự nhiên.
- **Chi tiết:**
  - `likes ≥ 2, downloads ≥ 1,000` lọc các checkpoint thử nghiệm cá nhân không có người dùng thực tế trong top 100,000 mô hình tải cao nhất.
  - Các thẻ như `region:us`, `license:apache-2.0`, `safetensors` hay mã ngôn ngữ `en`, `fr`, `zh` gắn lên gần như mọi mô hình bất kể là LLM, Vision hay Audio — nếu giữ lại sẽ biến bài toán phân cụm công nghệ thành phân cụm giấy phép/vùng lưu trữ. Đồng thời em giữ lại 11 từ viết tắt 2 chữ cái mang nghĩa công nghệ thật (`ai`, `cv`, `rl`, `qa`, `tf`,...).

---

### 18. Tại sao chọn kiểm định **Mann–Whitney U hai phía chính xác** + **Holm–Bonferroni** thay vì t-test thông thường (hay chỉ báo cáo mean ± std)?
- **Trả lời ngắn:** Vì hai lý do thống kê chặt chẽ: (1) mẫu cỡ nhỏ `n = 10` (hoặc `5`) seeds không đảm bảo phân phối chuẩn (ví dụ `Spectral-CoClus` trên 100K Full bị lệch cực mạnh do sụp 9/10 seeds), và (2) so sánh 1 mô hình với nhiều đối thủ cùng lúc làm phồng sai lầm loại I nếu không hiệu chỉnh đa kiểm định.
- **Chi tiết thêm:**
  - Tại sao không dùng Wilcoxon ghép cặp (*paired*)? Vì seed `42` của PyTorch GNN và seed `42` của `BiMod-BRIM` trên CPU không tạo cặp quan sát tự nhiên phụ thuộc nhau.
  - Dùng `method='exact'` tránh sai lệch xấp xỉ chuẩn khi cỡ mẫu nhỏ (`n = 5..10`), và **Holm–Bonferroni** chặt hơn/mạnh hơn Bonferroni đơn thuần trên toàn bộ họ `m` đối thủ (`m = 8` ở Bảng 2, `m = 7` ở Bảng 3–4, `m = 6` ở Bảng 7, `m = 3/4` ở Bảng 8).
  - Riêng kiểm định chênh lệch phương sai (so sánh độ ổn định của cổng sigmoid) dùng **Brown–Forsythe/Levene (`center='median'`)** vì bền vững với phân phối lệch chuẩn.

---

### 19. Tại sao phải tách riêng `BiMod-BRIM (K cố định)` và `BiMod-Louvain (K tự do)`? Tại sao BRIM trên Hugging Face phải dùng `5× multi-start`?
- **Trả lời ngắn:** Vì so sánh một thuật toán bị ép đúng `K = 16` cụm với một thuật toán tự do tách thành **4,717 đến 12,369 vi-cụm** là không công bằng về bản chất (càng nhiều vi-cụm nhỏ thì `Coherence` càng cao giả tạo và `NMI` bị biến dạng).
- **Còn về `5× multi-start` trên Hugging Face:**
  - Nếu khởi tạo BRIM từ kết quả của `Spectral-CoClus` (vốn bị suy biến về `0.0005` trên Hugging Face do 29 thành phần rời rạc nhỏ), BRIM bị kẹt ngay ở cực tiểu địa phương `0.0006` — nếu báo cáo số đó để nói "GNN thắng áp đảo BRIM" là **bất công với đối thủ**.
  - Cho BRIM chạy 5 lần khởi tạo ngẫu nhiên độc lập (`5× multi-start`, vẫn chỉ tốn `0.89 s` CPU) khôi phục đúng sức mạnh thật của nó (`0.4793 ± 0.0053`), đảm bảo tinh thần phản biện công bằng.

---

### 20. Tại sao phải đo tách riêng `Lift_U` thay vì chỉ báo cáo `Coherence Lift` gộp `U + V`?
- **Trả lời ngắn:** Để kiểm chứng xem việc `Lift_UV` giảm nhẹ từ `github_core` (`+0.0308`) xuống `github_full` (`+0.0194`) có phải do chất lượng phân cụm kho mã nguồn kém đi hay chỉ do bị pha loãng bởi số lượng từ khóa ngắn `V` tăng gấp 8 lần.
- **Kết quả kiểm toán (Mục 3.4):** Khi tách riêng `Lift_U` (chỉ tính trên tập kho `U`), cả `V2 Full` (`+0.0335 → +0.0343`), `V2 SVD-only` (`+0.0339 → +0.0364`) và `BiMod-BRIM` (`+0.0420 → +0.0419`) đều **gần như bất biến**, chứng minh chất lượng ngữ nghĩa của các cụm kho không hề suy giảm khi thêm chủ đề đuôi dài.

---

## PHẦN D — KẾT QUẢ PHẢN BIỆN, COLD-START & ỨNG DỤNG THỰC TẾ

### 21. Tại sao trên đồ thị tĩnh, thêm văn bản MiniLM lại KHÔNG làm tăng `Q_bip` (thậm chí `V2 SVD-only` còn ngang hoặc nhỉnh hơn `V2 Full`)?
- **Trả lời ngắn:** Vì `Q_bip` là thước đo **thuần cấu trúc cạnh**, còn mô tả văn bản trên GitHub/Hugging Face chứa nhiều từ vựng kỹ thuật giao lĩnh vực (*"CLI tool", "lightweight library", "open-source framework"*), tạo nhiễu nhẹ khi tối ưu trực tiếp một mục tiêu thuần cấu trúc.
- **Bằng chứng tách biến nhiễu (Mục 3.4 & Bảng 8):**
  - Ban đầu ở Bảng 3 và 7, `V2 Full` thắng `BiModGNN (w/o Attr)` vì bản `w/o Attr` dùng lịch huấn luyện cũ của V1 (không có `warmup = 40`).
  - Khi em tự kiểm toán 10 seeds cô lập RNG với cùng lịch V2 (`warmup = 40`), **`V2 SVD-only`** đạt `0.5137` (Core) và `0.5697` (Full) — ngang bằng hoặc nhỉnh hơn `V2 Full` (`0.5011` và `0.5598`), hoàn toàn nhất quán với GitHub 25K (`0.5506 vs 0.5465`) và Hugging Face (`0.4280 vs 0.4224`).
  - **Kết luận trung thực:** Lợi thế `Q_bip` tĩnh đến từ lịch huấn luyện V2 (`L_col_norm + warmup`), còn văn bản MiniLM đổi lấy mức đánh đổi nhỏ (`~0.004–0.006 Q_bip`) để phục vụ khả năng đọc đầu vào văn bản / Cold-Start.

---

### 22. Tại sao trên Wisconsin (265 nút) Attr-BiModGNN lại thua toàn diện các phương pháp cổ điển?
- **Trả lời ngắn:** Vì mạng nơ-ron đồ thị 2 tầng (`d = 128`) có hàng chục nghìn tham số tự do, bị **quá tham số hóa (over-parameterized)** và nhiễu khởi tạo lớn khi chỉ có 265 tài liệu.
- **Số liệu cụ thể (Bảng 2):** Trên Wisconsin (`K = 5`), V2 đạt `NMI = 0.3051 ± 0.0448`, thua có ý nghĩa cả `Proj-Leiden` (`0.5848`), `Spectral-CoClus` (`0.4408`), `BiMod-Louvain` (`0.4223`), `SHGP` (`0.3898`) và `BiMod-BRIM` (`0.3883`). Đây là biên giới áp dụng rõ ràng: không nên dùng GNN phân cụm cho đồ thị vài trăm nút.

---

### 23. Tại sao `Spectral-CoClus` sụp đổ trên `github_100k_full` (100% LCC) và yếu trên Hugging Face, trong khi Attr-BiModGNN lại ổn định?
- **Trả lời ngắn:** Do hai cơ chế riêng biệt đã được kiểm toán tách bạch: (1) **thành phần rời rạc nhỏ** làm tách vector riêng trị riêng bằng 1 (trên Hugging Face có 30 CCs → `0.0005`), và (2) **hiện tượng khu trú phổ (*spectral localization*)** do tỷ lệ khổng lồ nút đuôi dài bậc 1 (`62.09%` trên `100K Full`, `38.65%` trên HF) làm các vector kỳ dị hàng đầu bị hút vào vài cụm lá thay vì cấu trúc cộng đồng toàn cục.
- **Bằng chứng thực nghiệm:**
  - `github_100k_full` đã được kiểm toán **100% liên thông (1 LCC)** nhưng `Spectral-CoClus` vẫn sụp trên 9/10 seeds (`0.0435 ± 0.1246`), trong khi V2 giữ ổn định `0.5237 ± 0.0128`.
  - Trên Hugging Face, sau khi lọc đúng về **LCC (99.79% mô hình)**, `Spectral-CoClus` hồi phục từ `0.0005` lên `0.2067 ± 0.0942` nhưng vẫn thấp hơn gấp đôi so với V2 (`0.4224 ± 0.0112`, `p_MW-Holm = 0.0317`).
  - Lý do GNN không bị sụp: hàm mục tiêu `−Q_bip + L_col_norm` tối ưu trực tiếp mật độ cạnh cộng đồng toàn cục kèm phạt cân bằng kích thước cụm, không phụ thuộc vào vài vector kỳ dị đầu dễ bị nhiễu bởi nút bậc 1.

---

### 24. Tại sao trong Cold-Start phải che cứng `log1p(degree_u) = 0.0` (và kiểm tra che cả `stars = forks = 0`) — và tại sao V2 vẫn thua `BiMod + Text-kNN`?
- **Trả lời ngắn:**
  - **Tại sao phải che `degree_u` (và `stars/forks`):** Một kho Cold-Start thực sự ngoài đời chưa có bất kỳ cạnh chủ đề nào (`degree = 0`). Nếu để nguyên cột 408 `log1p(degree_u)` thật từ tập dữ liệu, mô hình bị **rò rỉ thông tin bậc tương lai**. Em kiểm tra thêm việc che luôn `stars = forks = 0` để loại trừ rò rỉ gián tiếp từ độ phổ biến — kết quả gần như bất biến (`0.1343 → 0.1321`, `p = 0.8413`), xác nhận không có rò rỉ gián tiếp.
  - **Tại sao V2 (`0.1343–0.1699`) thua `BiMod + Text-kNN` (`0.3658`):** Vì khi không có cạnh, nhánh GNN chỉ còn 1 phép chiếu tuyến tính thuần văn bản đã bị kéo về mục tiêu `Q_bip` (vốn bỏ qua chi tiết tương đồng văn bản mịn), trong khi `Text-kNN (k = 5)` tìm trực tiếp 5 kho huấn luyện gần nhất về ngữ nghĩa MiniLM rồi mượn nhãn cụm chất lượng cao của `BiMod-BRIM`.

---

### 25. Tại sao trong gợi ý chủ đề (15% cạnh ẩn), `cos(H_U, H_V)` gần như bằng 0 (`Recall@10 = 0.0013`) còn `C_U C_V^T` lại bị bão hòa `1.0000`?
- **Trả lời ngắn:** Vì hàm mất mát `L_bmod` chỉ căn chỉnh **không gian phân hoạch cụm `C_U, C_V`** (xác suất `K` chiều), chứ **không có bất kỳ ràng buộc nào ép vector ẩn `H_U` và `H_V` nằm cùng một hệ tọa độ**; đồng thời sau 200 epochs, softmax của `C_U, C_V` tiến sát one-hot nên mọi chủ đề trong cùng cụm đều có tích vô hướng `c_u · c_v^T ≈ 1.0000`.
- **Hệ quả kỹ thuật:**
  - Không thể dùng trực tiếp `cos(H_U, H_V)` (`Recall@10 = 0.0013`) hay `C_U C_V^T` thô (`Recall@10 = 0.0561`) cho hệ gợi ý.
  - Khi nhân thêm trọng số độ phổ biến chủ đề `C_U (C_V ⊙ log(1 + d_V))^T`, V2 tăng mạnh lên `Recall@10 = 0.1713 / NDCG@10 = 0.1267` (nhỉnh hơn `SVD-128`), nhưng vẫn thua `Popularity` (`Recall = 0.2111`) và `BiMod-BRIM` (`NDCG = 0.1534`). Muốn dùng GNN cho gợi ý, cần bổ sung đầu mất mát tái tạo cạnh (*link reconstruction*) hoặc tương phản chéo hai phía (*contrastive loss*).

---

### 26. Câu hỏi chốt của hội đồng: *Tại sao nếu `BiMod-BRIM` nhanh hơn, mạnh hơn trên phân cụm tĩnh/Cold-Start và `V1_fair + Centering` đã ngang `V2`, thì đề tài này vẫn có ý nghĩa?*
- **Trả lời ngắn (bình tĩnh, bản lĩnh khoa học):** Giá trị của một nghiên cứu học thuật không nằm ở việc ép mô hình đề xuất "thắng mọi bảng", mà ở việc **tìm ra đúng nguyên nhân toán học, kiểm chứng công bằng giới hạn của nó và đưa ra khuyến nghị triển khai đúng chỗ**.
- **Ba đóng góp thực chất của tiểu luận:**
  1. **Đóng góp kỹ thuật & toán học:** Xây dựng bộ tối ưu modularity hai phía khả vi chạy trong `O(|E|·K)` (< 3 GB VRAM cho ~200K nút), phát hiện và khắc phục chính xác 2 nút thắt cốt lõi của GNN hai phía có thuộc tính — **chuẩn hóa thang phạt `L_col / (√K − 1)` (`+0.3493`)** và **khử lệch tâm văn bản (`+0.0343`)**, đồng thời chứng minh kiến trúc tối giản **`V1_fair + Centering`** là đủ (loại bỏ được phức tạp thừa của SVD + cổng sigmoid).
  2. **Bản đồ áp dụng thực tế rõ ràng:** Cho thấy chính xác khi nào nên dùng `BiMod-BRIM` đa khởi tạo + heuristic (phân cụm tĩnh, Cold-Start/gợi ý nhanh trên CPU), và khi nào cần GNN tối giản `V1_fair + Centering` (khi hệ học sâu đa nhiệm cần tầng cộng đồng khả vi có lan truyền ngược gradient trên mạng đuôi dài lớn).
  3. **Quy trình đánh giá phản biện chặt chẽ:** Tách riêng `BRIM` vs `Louvain`, kiểm toán LCC (giải mã nguyên nhân sụp đổ của `Spectral-CoClus`), cô lập RNG, loại bỏ confounder lịch huấn luyện và che rò rỉ Cold-Start — giúp tránh 5 ngộ nhận phổ biến khi đánh giá GNN phân cụm.

---

### 27. Tại sao đề tài vẫn có giá trị khi đã có các bài báo trực diện như BiCoN — Zhou et al. (CIKM 2022), ABC (PVLDB 2022), STERLING (AAAI 2024), TPO (KDD 2024) và Hurpeau (2026)?
- **Trả lời ngắn:** Em kế thừa rõ ràng khung tối ưu modularity hai phía khả vi đầu–cuối của **BiCoN (Zhou et al., CIKM 2022)** — và **đã đọc toàn văn PDF lẫn chạy đối chứng trực tiếp 10 seeds trên Kaggle GPU T4** để chứng minh hai lỗ hổng kỹ thuật cụ thể của BiCoN (lỗi thang phạt $2(\sqrt{K}-1)=6.0$ ở Eq. 10 và lỗi OOM trên GPU 12 GB ở Mục 5.4/5.7), đồng thời chứng minh `Attr-BiModGNN` vượt BiCoN có ý nghĩa thống kê rất mạnh (`p_MW-Holm = 5.4e-05`).
- **Bằng chứng thực nghiệm trực diện 10 seeds Kaggle GPU T4 (Bảng 3b — `BiCoN+GCN` đã được cấp miễn phí phép tính thưa $O(|E|\cdot K)$ để không OOM):**
  1. **BiCoN+GCN gốc (Eq. 5–7 & Eq. 10, `lr = 1e-3`, 200ep):** chỉ đạt `Q_bip = 0.3095 ± 0.0146` trên `github_core` và `0.2840 ± 0.0372` trên `github_full` (`k_u = 15.9–16.0`). Tăng gấp đôi lên **400 epochs** vẫn chỉ đạt `0.3463` và `0.3335` (chứng minh không phải do chưa đủ epoch; còn tăng `lr = 5e-3` làm BiCoN không có LayerNorm/Residual sụp về `0.0003`, `k_u = 2.7`).
  2. **Áp dụng 2 cải tiến của tiểu luận lên chính BiCoN (`lr = 1e-3`):** chuẩn hóa phạt chia $2(\sqrt{K}-1)$ lập tức cứu BiCoN nhảy lên **`0.4263`** (`+0.1168` trên Core) và **`0.3860`** (`+0.1020` trên Full); thêm khử lệch tâm MiniLM đẩy Core lên **`0.4603`** (`+0.1508` so với BiCoN gốc, nhưng thiếu LayerNorm/Residual/$L_{\text{mi}}$ nên tụt còn `12.0–13.1` cụm).
  3. **Kiến trúc `Attr-BiModGNN` vượt cả BiCoN đã vá:** `V1_fair + Centering` đạt **`0.4894`** (Core) / **`0.5361`** (Full) và `Attr-BiModGNN-v2` đạt **`0.5021`** (Core) / **`0.5600`** (Full) — vượt có ý nghĩa toàn bộ biến thể BiCoN (`p_MW-Holm = 5.4e-05` đến `0.0058`), gấp gần **2 lần** BiCoN gốc trên `github_full`.
  4. **Ưu thế bộ nhớ rõ từ chính bài báo gốc:** `BiCoN+GCN` OOM trên Titan-V 12 GB ở `OGBN-arXiv` (123.7K nút, 601K cạnh — Mục 5.4/5.7), buộc dùng `BiCoN+SAGE` bị sụp NMI (`0.0005–0.0541` ở Bảng 4 bài gốc); trong khi nhân tử hóa thưa $O(|E|\cdot K)$ của bạn chạy full-batch trên `100K Full` (197.9K nút, 798K cạnh) chỉ mất **2.92 GB VRAM**.
  5. **So với ABC (2022), STERLING (2024), TPO (2024), Hurpeau (2026):** Nhóm đó dùng thuật toán rời rạc (ABC), hiệp lực + MI (STERLING), tương đồng đa tỷ lệ (TPO) hoặc mạng 3 phía (Hurpeau), chưa kiểm toán Cold-Start không rò rỉ, gợi ý chủ đề hạ nguồn hay đối chứng thẳng với `BiMod-BRIM`.
- **Thừa nhận thẳng thắn:** `BiCoN+GCN` được tái lập từ toàn văn Eq. (5)–(10) do không có mã nguồn công khai; còn `ABC`, `STERLING`, `TPO` mới tổng quan lý thuyết và là hướng mở rộng thực nghiệm ở Mục 4.2.

---

## PHẦN E — TOP 5 CÂU HỎI XOÁY CHỐT HỘI ĐỒNG (ĐỒNG BỘ SỐ LIỆU CHỐT NB1–NB4, BẢN V7)

> *Ghi chú đồng bộ:* Các câu 1–27 ở trên giữ nguyên lập luận cốt lõi từ bản v6; **5 câu 28–32 dưới đây** cập nhật trọn vẹn theo **số liệu cuối cùng NB1–NB4 (`Tieu_luan_Attr_BiModGNN_HUIT_v7_final_NB1234_r3.docx`)** để bạn dùng trực tiếp làm tài liệu "gối đầu giường" trước giờ bảo vệ.

### 28. Bài của em có cải tiến gì so với bài của nhóm tác giả Zhou et al. (CIKM 2022 — BiCoN)?
- **Mẫu trả lời miệng (~45 giây):**
  > *"Thưa thầy/cô, bài em kế thừa hướng tối ưu Barber's modularity khả vi bằng GNN của Zhou et al. (CIKM 2022), nhưng giải quyết **4 điểm bài gốc còn bỏ ngỏ** (Bảng 3b & Bảng 7):*
  > 1. ***Sửa lỗi thang phạt chống sụp cụm theo $K$:*** *Eq. (10) của BiCoN tăng theo $2(\sqrt{K}-1)$ (lên tới `6.0` tại $K=16$, lấn át $Q_{\text{bip}} \in [-1, 1]$; bài gốc không lộ vì chỉ thử $K \in \{3, 6, 7\}$). Riêng phép chia chuẩn hóa đã nâng **chính BiCoN gốc** từ `0.3076 → 0.4263` (`+0.1187`) trên Core và `0.2839 → 0.3860` (`+0.1021`) trên Full — vượt xa BiCoN chạy 400 epochs (`0.3428 / 0.3380`).*
  > 2. ***Tối ưu modularity thưa $O(|E|\cdot K)$ tránh OOM ở 100K nút:*** *Bài gốc ghi nhận `BiCoN+GCN` OOM trên GPU 12 GB ngay ở 55K–123K nút, buộc hạ sang `BiCoN+SAGE` làm NMI sụp về `0.0005–0.0541`. Nhân tử hóa thưa của em chạy trọn **100.024 kho (~200K nút, 798K cạnh)** chỉ tốn **`1.67–2.73 GB VRAM`**.*
  > 3. ***Xử lý dị hướng văn bản Transformer + nâng cấp kiến trúc:*** *Khử lệch tâm `MiniLM` đưa cosine ngẫu nhiên từ `0.1453 → −0.0004` (đẩy tiếp BiCoN trên Core lên `0.4603`). Kết hợp `BipartiteResidualLayer` + `LayerNorm` + $L_{\text{mi}}$, cả bản tối giản `V1_fair + Centering` (`0.4949 / 0.5340`) lẫn `V2 Full` (`0.5062 / 0.5600`) đều vượt có ý nghĩa toàn bộ biến thể BiCoN ($p_{\text{MW-Holm}} \le 0.0021$) và `SHGP`.*
  > 4. ***Bổ sung khung đánh giá phản biện toàn diện:*** *Bài Zhou chưa so `BiMod-BRIM`, chưa kiểm tra tối giản hóa, Cold-Start 0 cạnh hay gợi ý chủ đề — bài em kiểm chứng thống nhất toàn bộ trên `NB1–NB4` để chỉ rõ biên ứng dụng thực."*

---

### 29. Tại sao em không tìm code hay dataset gốc của Zhou et al. (CIKM 2022) để đối chứng?
- **Mẫu trả lời miệng (~45 giây — tuyệt đối không nói "không kịp thời gian"):**
  > *"Thưa thầy/cô, em xin tách rõ hai vế mã nguồn và dữ liệu:*
  > 1. ***Về mã nguồn:*** *Toàn văn bài báo trên ACM và tìm kiếm công khai đều **không có kho GitHub chính thức của nhóm tác giả**. Thay vì bỏ qua, em tự **tái lập sát Eq. (5)–(10)** của `BiCoN+GCN` (2 tầng phổ chia sẻ chéo trọng số `128 → 64`, Eq. 10, Adam `lr = 1e-3`), chạy kiểm chứng cả **200 và 400 epochs** qua 10 seeds. Bằng chứng bản tái lập hoạt động đúng là khi áp dụng riêng phép chia $2(\sqrt{K}-1)$ lên **ngay đúng bản code đó**, BiCoN tăng ngay từ `0.3076 → 0.4263`.*
  > 2. ***Về dữ liệu:*** *Thứ nhất, em **đã chạy 3 bộ benchmark có nhãn chuẩn quốc tế** (`WebKB`, `Wisconsin`, `IMDB` ở Bảng 2). Thứ hai, các tập có nhãn trong bài Zhou có $K \in \{3, 6, 7\}$ quá nhỏ nên không làm lộ lỗi thang $2(\sqrt{K}-1)$ (ở $K=4$ thì $\sqrt{K}-1 = 1$), còn tập lớn thì chính bài gốc đã xác nhận `BiCoN+GCN` bị OOM. Thứ ba, đối chứng công bằng đòi hỏi chạy cả hai mô hình trên **cùng dữ liệu, cùng 10 seeds và cùng hàm đo**, chứ không chép số từ bảng bài báo khác. Em cũng đã ghi minh bạch điều này ở Mục 4.2 như hướng mở rộng tiếp theo."*

---

### 30. Nếu `BiMod-BRIM` và `Bipartite-Leiden` trên CPU vừa nhanh hơn vừa cao điểm hơn (kể cả trên 100K GitHub), tại sao V2 thua và đề xuất GNN để làm gì?
- **Giải thích trực diện 3 nguyên nhân (khớp Slide 13 & Bảng 3, 7, 8):**
  1. **`BiMod-BRIM` (`0.5309` Core / `0.5594` Full ở 100K, `2.5–2.8s` CPU):** tối ưu trực tiếp $Q_{\text{bip}}$ bằng cập nhật tọa độ rời rạc gán cứng từng nút — không bị ràng buộc bởi phạt điều chuẩn $L_{\text{col,norm}}$, $L_{\text{mi}}$ hay làm mượt softmax như GNN.
  2. **`Bipartite-Leiden` (`0.5433` Core / `0.5704` Full ở 100K):** không bị cố định `K = 16`, tự do chọn số cụm tối ưu (`13.8` cụm tự nhiên trên `100K Core`, `565.2` cụm bám đuôi dài trên `100K Full`).
  3. **`BiModGNN (w/o Attr)` (`0.4976` / `0.5285`):** phân cụm tĩnh chỉ đo theo cạnh nên văn bản mô tả kho gây nhiễu nhẹ so với nhánh thuần cấu trúc.
- **Chốt vai trò của GNN (Khung 2 trụ cột):** Với phân cụm tĩnh/Cold-Start/gợi ý độc lập, **dùng CPU rời rạc + heuristic nhẹ là lựa chọn tốt nhất** (`0.8–2.8s`, tránh OOM và tránh sụp đổ phổ). Hướng GNN khả vi (`V2` hoặc tối giản `V1_fair + Centering`) có lý do tồn tại rõ ràng ở bài toán **hệ học sâu đa nhiệm đầu–cuối cần tầng cộng đồng khả vi để lan truyền ngược gradient trong VRAM thấp (`< 3 GB`)** — nơi `BiMod-BRIM` rời rạc không ghép vào được.

---

### 31. Tại sao thêm văn bản `MiniLM` mà KHÔNG làm tăng $Q_{\text{bip}}$ trên phân cụm tĩnh?
- **Trả lời ngắn (đồng bộ NB1–NB4):** Vì $Q_{\text{bip}}$ là thước đo **thuần mật độ cạnh**, còn mô tả văn bản kho mã nguồn/mô hình AI có nhiều từ vựng kỹ thuật giao lĩnh vực (*"api", "framework", "library", "open-source"*), tạo nhiễu nhẹ cho mục tiêu phân tách cạnh.
- **Số liệu kiểm chứng thống nhất trên cả 4 quy mô:**
  - `GitHub 21K`: `w/o Attr` (`0.5166` Core, $p = 0.0232$; `0.5635` Full, $p = 0.3527$) và `V2 SVD-only` (`0.5117` / `0.5649`, $p_{\text{raw}} = 0.2799$) ngang hoặc nhỉnh hơn `V2 Full` (`0.5062` / `0.5600`).
  - `GitHub 100K`: `w/o Attr` (`0.4976` / `0.5285`) vượt nhẹ `V2 Full` (`0.4750` / `0.5140`).
  - `NB4 (5 seeds)`: `GitHub 25K` (`0.5293` vs `0.5409`, $p_{\text{Holm}} = 0.4444$) và `Hugging Face` (`0.4223` vs `0.4063`, $p_{\text{Holm}} = 0.0952$) đều không khác biệt có ý nghĩa.
  - Đổi lại, `Lift_U` của V2 giữ ổn định giữa Core và Full (`+0.0336 → +0.0343`) và giữ đường dẫn đọc văn bản cho suy luận nút mới.

---

### 32. Tại sao chọn `svd_drop = 0.2`, `warmup = 40`, và vì sao không dùng trực tiếp `cos(H_U, H_V)` hay `C_U C_Vᵀ` để gợi ý chủ đề?
- **`svd_drop = 0.2`:** Chống việc nhánh `SVD(128)` áp đảo hoàn toàn nhánh văn bản; tắt đi (`svd_drop = 0.0`) làm Cold-Start 0 cạnh của V2 rớt hơn một nửa từ `0.1504 → 0.0662` (Bảng 5). Tuy nhiên, bản tối giản `V1_fair + Centering` (bỏ hẳn nhánh SVD) tự đạt `0.1103` (tương đương thống kê với V2 ở $n=5$, $p_{\text{Holm}} = 1.0000$) mà không cần siêu tham số `svd_drop`.
- **`warmup = 40` cho $L_{\text{mi}}$:** Vì thông tin tương hỗ $I(K; L)$ **bất biến theo hoán vị nhãn cụm** (cụm 1 của $U$ nối mạnh với cụm 7 của $V$ vẫn cho $I(K; L)$ lớn dù $Q_{\text{bip}}$ âm), nên cần 40 epochs đầu để $L_{\text{bmod}}$ định hình đường chéo đồng cụm trước khi bật $L_{\text{mi}}$. Tắt warm-up làm `Q_bip` giảm từ `0.5062 → 0.4938` (Bảng 4).
- **Vì sao không dùng `cos(H_U, H_V)` hay `C_U C_Vᵀ` để gợi ý thẻ (Bảng 6):**
  - `cos(H_U, H_V)` thất bại hoàn toàn (**`Recall@10 = 0.0015`**, `NDCG@10 = 0.0006`) vì $L_{\text{bmod}}$ chỉ căn chỉnh không gian phân hoạch $C_U, C_V$, không ép $H_U$ và $H_V$ nằm cùng hệ tọa độ.
  - `C_U C_Vᵀ` thô chỉ đạt `Recall@10 = 0.0658` và bão hòa thành `1.0000` cho mọi thẻ trong cùng cụm trên Hugging Face do softmax tiến sát one-hot sau 200 epochs.
  - Phải nhân thêm trọng số bậc `C_U (C_V ⊙ log(1 + d_V))ᵀ` mới lên `Recall@10 = 0.1738 / NDCG@10 = 0.1231` (vượt `SVD-128` về NDCG@10, nhưng vẫn thua `BiMod-BRIM` `0.2219 / 0.1752` và `Popularity` `0.2381 / 0.1465`). Muốn gợi ý mịn bằng GNN, cần thêm hàm mất mát tái tạo cạnh hoặc tương phản chéo hai phía.

---

## PHẦN F — GIẢI THÍCH NHANH CÁC THUẬT NGỮ HAY GẶP KHI THUYẾT TRÌNH

> Dùng để tra nhanh trong 3 giây nếu thầy/cô hoặc người nghe hỏi *"Khái niệm X trên slide nghĩa là gì?"*.

1. **`Core` (`github_core`, `github_100k_core`):**
   - Là bản **đồ thị lõi**, chỉ giữ các **chủ đề (topic) phổ biến xuất hiện ở ít nhất 5 kho trở lên** (bậc chủ đề $\ge 5$), cắt bỏ các chủ đề quá hiếm.
   - Trong bài: `21K Core` có 21.555 kho × **4.584 chủ đề** (141.041 cạnh); `100K Core` có 100.024 kho × **14.450 chủ đề** (679.167 cạnh). Dùng để đo mô hình trong điều kiện mạng sạch, ít nhiễu.

2. **`Full` (`github_full`, `github_100k_full`) — và lưu ý phân biệt với `V2 (Full)`:**
   - **Trên dữ liệu:** Là bản **đồ thị đầy đủ**, giữ nguyên toàn bộ chủ đề kể cả những chủ đề cực hiếm chỉ nối với đúng **1 kho duy nhất** (mạng "đuôi dài" — *long-tail*, chiếm **62–65%** tổng số chủ đề). `21K Full` có **36.762 chủ đề** (64.97% bậc 1); `100K Full` có **97.881 chủ đề** (62.09% bậc 1). Dùng để thử độ bền thuật toán ngoài thực tế (đây là chỗ `Spectral-CoClus` sụp xuống `0.1110`, còn V2 giữ `0.5140`).
   - **Trên tên mô hình (`Attr-BiModGNN-v2 (Full)`):** Ở đây chữ `Full` nghĩa là **bản V2 đầy đủ mọi thành phần** (khử lệch tâm + nhánh SVD + cổng sigmoid + `svd_drop` + warm-up), khác với bản rút gọn `V1_fair + Centering`.

3. **`Epochs` (và mốc 200 epochs, warm-up 40 epochs):**
   - **1 epoch** là **1 lượt mô hình học qua toàn bộ đồ thị một lần**: đưa dữ liệu vào → tính sai số `L_total` → cập nhật toàn bộ trọng số mạng bằng bộ tối ưu `Adam`.
   - Huấn luyện **200 epochs** nghĩa là lặp 200 vòng tự chỉnh trọng số liên tiếp. Bản V1 học đủ 200 epochs vẫn kẹt ở `0.04` (lỗi hàm phạt, không phải thiếu thời gian); bản V2 tách cụm ngay trong **20 epochs đầu**, đến **epoch 40** mới bật thêm `L_mi` (*warm-up*) rồi hội tụ ổn định.

4. **`Seeds` (10 seeds / 5 seeds) và `mean ± std`:**
   - **Seed (hạt giống ngẫu nhiên)** cố định cách khởi tạo trọng số ban đầu của mạng nơ-ron. Chạy **10 seeds** nghĩa là huấn luyện lặp lại 10 lần độc lập rồi lấy **trung bình (`mean`) ± độ lệch chuẩn (`std`)**. `std` càng nhỏ chứng tỏ mô hình càng ổn định (V1 dao động rất mạnh `± 0.1197`, còn V2 chỉ `± 0.0087`).

5. **`Q_bip` (Bipartite Modularity của Barber, 2007):**
   - Thước đo chất lượng phân cụm trực tiếp trên mạng hai phía (không cần chiếu một phía), giá trị trong `[-1, 1]`, **càng cao càng tốt**. `Q_bip` cao nghĩa là các cạnh nối kho–chủ đề tập trung dày đặc bên trong từng cặp cụm tương ứng nhiều hơn hẳn so với nối ngẫu nhiên.

6. **`L_col`, `L_col,norm` và `L_mi`:**
   - **`L_col` (Collapse Regularization):** Thành phần phạt ngăn mạng dồn hết tất cả nút vào 1 cụm duy nhất. Ở V1, cực đại của `L_col` phình theo `(\sqrt{K} - 1)` (= `3.0` tại `K=16`) nên đè bẹp `Q_bip`; sang V2 chia cho `(\sqrt{K} - 1)` thành **`L_col,norm ∈ [0, 1]`**.
   - **`L_mi` (Mutual Information Loss):** Thành phần khuyến khích cụm kho $U$ và cụm chủ đề $V$ khớp cặp đồng cụm chặt hơn (bật sau 40 epochs warm-up).

7. **`Anisotropy` (Lệch tâm vector văn bản) & `Centering`:**
   - **Anisotropy:** Hiện tượng các vector văn bản sinh ra bởi Transformer (`MiniLM`) bị dồn vào một góc hẹp thay vì trải đều, khiến hai kho mã nguồn ngẫu nhiên không liên quan vẫn có độ tương đồng cosine cao (`0.1453` trên 21K) do dùng chung từ kỹ thuật (`api`, `framework`, `library`).
   - **Centering (Khử lệch tâm):** Trừ đi vector trung bình `μ` (tính trên tập train) rồi chuẩn hóa L2 lại, kéo cosine cặp ngẫu nhiên về `≈ 0` (`-0.0004`) để GNN dễ tách cụm.

8. **`OOM`, `VRAM` và phép nhân thưa `sparse.mm` $O(|E|\cdot K)$:**
   - **VRAM:** Bộ nhớ trên card đồ họa GPU (Kaggle Tesla T4 có 15–16 GB VRAM).
   - **OOM (Out of Memory):** Lỗi tràn bộ nhớ khiến chương trình dừng đột ngột (xảy ra khi chiếu 100K GitHub ra 1,055 tỷ cạnh tốn > 40 GB RAM, hoặc `BiCoN+GCN` dựng ma trận dày trên GPU 12 GB).
   - **Nhân thưa `sparse.mm`:** Chỉ tính trên các cạnh thực sự tồn tại `|E|` thay vì toàn bộ ma trận `n × m` đầy số 0, giúp 100K kho chỉ tốn `1.67–2.73 GB VRAM`.

9. **`LCC` (Largest Connected Component — Thành phần liên thông lớn nhất):**
   - Khối đồ thị con lớn nhất mà từ bất kỳ nút nào cũng đi tới được nút khác qua các cạnh. GitHub 21K và 100K có **100% LCC** (1 khối liên thông duy nhất); Hugging Face có **30 thành phần rời nhau** (LCC chiếm 99.79% mô hình), làm `Spectral-CoClus` trên toàn mạng bị sụp xuống `0.0005`.

10. **`Cold-Start (0 cạnh)` vs `Few-Edge Inductive` (Suy luận quy nạp):**
    - **Inductive (Quy nạp):** Đưa các kho mã nguồn hoàn toàn mới (chưa từng có lúc huấn luyện — 15% kho ẩn) vào mô hình đã học để gán cụm ngay mà không cần huấn luyện lại.
    - **Few-Edge:** Kho mới đã có vài cạnh nối tới các chủ đề cũ.
    - **Cold-Start (0 cạnh):** Kho mới chưa gắn chủ đề nào (0 cạnh), buộc mô hình chỉ được nhìn vào mô tả văn bản và siêu dữ liệu (đã che cứng `degree_u = 0` để tránh rò rỉ dữ liệu).

11. **`Lift_U` vs `Lift_UV` (Độ nhất quán ngữ nghĩa):**
    - Đo xem hai nút được xếp **cùng cụm** có giống nhau về nội dung văn bản hơn hai nút **ngẫu nhiên** bao nhiêu (`cosine trong cụm − cosine toàn đồ thị`, càng dương càng tốt).
    - Tách riêng **`Lift_U`** (chỉ đo trên các kho mã nguồn $U$) để tránh bị pha loãng bởi hàng chục nghìn chủ đề đuôi dài như khi tính gộp **`Lift_UV`** (cả $U$ và $V$).

12. **`p_MW-Holm` (Mann–Whitney U + Holm–Bonferroni) & `Brown–Forsythe`:**
    - **`Mann–Whitney U`:** Kiểm định phi tham số xem sự chênh lệch giữa hai mô hình qua 10/5 seeds có phải do ngẫu nhiên không (không cần giả định phân phối chuẩn).
    - **`Holm–Bonferroni`:** Hiệu chỉnh ngưỡng `p` khi so sánh nhiều mô hình cùng lúc để tránh kết luận "thắng giả". Thường `p < 0.05` mới gọi là khác biệt có ý nghĩa thống kê (`ns` = *not significant*, coi như ngang nhau).
    - **`Brown–Forsythe`:** Kiểm định xem độ ổn định (phương sai giữa các seed) giữa hai cấu hình có khác nhau thật hay không.

13. **Các chỉ số đánh giá có nhãn & gợi ý:**
    - **`NMI` / `ARI` / `Macro-F1`:** Đo mức độ khớp giữa cụm mô hình tìm ra với nhãn thật trên 3 bộ benchmark (`WebKB`, `Wisconsin`, `IMDB`); đều càng cao càng tốt (tối đa `1.0`).
    - **`Recall@10` / `NDCG@10`:** Dùng cho bài toán gợi ý chủ đề (ẩn 15% cạnh). `Recall@10` đo tỷ lệ chủ đề đúng lọt vào top 10 gợi ý; `NDCG@10` thưởng cao hơn nếu chủ đề đúng nằm sát top 1–2.
