# Kịch bản thuyết trình (Speaker Script) cho bộ slide Attr-BiModGNN (NB1-NB4, HUIT)

- Google Slides: https://docs.google.com/presentation/d/1Lf3XgVHtkONL8UAym29hX5T7X0gq_LCI3d9XtyI2ah0/edit
- Thời lượng dự kiến: 13 đến 15 phút (18 slide)
- Ghi chú: Toàn bộ lời đọc dưới đây đã được cập nhật đồng bộ vào mục Speaker Notes của từng slide trên Google Slides.

## Slide 01: Trang bìa và giới thiệu đề tài

Chào thầy và các anh chị học viên. Nhóm em gồm Bùi Lê Thanh Ngân, Nguyễn Đức Huy và Nguyễn Thành Long, do TS. Phạm Nguyễn Huy Phương hướng dẫn. Hôm nay nhóm xin trình bày đề tài "Phát hiện cộng đồng trực tiếp trên đồ thị hai phía có thuộc tính bằng mạng nơ-ron đồ thị tối ưu Bipartite Modularity khả vi (Attr-BiModGNN): Thiết kế và đánh giá phản biện".

Trong bài này, nhóm đi qua trọn vẹn một vòng thiết kế và kiểm chứng: dựng phiên bản đầu tiên V1, chỉ rõ những chỗ V1 chạy chưa ổn, thiết kế V2 để xử lý đúng các lỗi đó, rồi đối chiếu sòng phẳng với cả mô hình học sâu đi trước lẫn thuật toán rời rạc cổ điển để biết rõ khi nào nên dùng GNN và khi nào nên dùng thuật toán cổ điển.

## Slide 02: Mục lục và cấu trúc 4 phần

Bài trình bày chia làm 4 phần:

Phần 1 nói về bài toán mạng hai phía, hai trở ngại kỹ thuật chính và tóm tắt các công trình đi trước kèm trích nguồn.

Phần 2 giải thích chi tiết từng bước thực thi của mô hình, kết quả bản V1 làm được gì, bị kẹt ở đâu, và bản V2 sửa những lỗi nào.

Phần 3 trình bày kết quả thực nghiệm chạy thống nhất trên 4 notebook Kaggle GPU Tesla T4 (NB1 đến NB4) cùng 9 biểu đồ đối chứng.

Phần 4 đi vào đánh giá phản biện ở bài toán nút mới (Cold-Start), gợi ý chủ đề và chốt lại khuyến nghị sử dụng thực tế.

## Slide 03: Đồ thị hai phía và hai vấn đề của cách làm cũ

Trước hết, đồ thị hai phía G = (U, V, E) có hai nhóm nút khác loại và cạnh chỉ nối chéo giữa hai nhóm. Ví dụ quen thuộc là mạng GitHub nối giữa kho mã nguồn (U) và chủ đề (V), hoặc mạng Hugging Face nối giữa mô hình AI (U) và thẻ công nghệ (V). Ngoài cấu trúc cạnh, các nút này còn có văn bản mô tả và các thuộc tính đi kèm.

Cách làm phổ biến trước đây là chiếu đồ thị hai phía về một phía bằng phép nhân ma trận A nhân A chuyển vị, sau đó chạy Louvain hoặc Leiden. Cách này gặp vấn đề rất nặng về bộ nhớ. Trên tập 100 nghìn kho GitHub của nhóm, mạng gốc chỉ có 798 nghìn cạnh hai phía, nhưng khi chiếu xuống một phía thì số cạnh phình lên hơn 1,055 tỷ cạnh, tốn hơn 40 GB RAM và tràn bộ nhớ (OOM) ngay lập tức. Ngoài ra, các chủ đề lớn nối rất nhiều kho lại với nhau thành các cụm dày, làm nhòe ranh giới cộng đồng.

Ở hướng khác, các thuật toán tối ưu trực tiếp trên mạng hai phía như BiMod-BRIM của Barber chạy rất nhanh trên CPU và tránh được OOM. Nhược điểm của chúng là chạy tối ưu rời rạc từng bước, không khả vi nên không thể truyền ngược gradient để ghép vào các hệ thống học sâu đa nhiệm đầu-cuối, cũng không nhận trực tiếp đầu vào văn bản. Vì vậy nhóm đi theo hướng dùng mạng nơ-ron đồ thị (GNN) tối ưu trực tiếp Barber's modularity khả vi với chi phí thưa O(|E|·K).

## Slide 04: Tổng quan các công trình nghiên cứu trước

Trước khi vào kiến trúc đề xuất, nhóm điểm nhanh 3 nhóm nghiên cứu trước có liên quan trực tiếp.

Nhóm đầu tiên là các thuật toán cổ điển thuần cấu trúc, gồm Spectral Co-Clustering của Dhillon (KDD 2001), độ đo Bipartite Modularity cùng thuật toán BRIM của Barber (PRE 2007), và LP-BRIM của Liu và Murata (2010). Nhóm này chạy nhanh trên CPU nhưng mang tính tĩnh, không dùng văn bản, và riêng phân rã phổ dễ hỏng khi mạng có quá nhiều nút bậc 1.

Nhóm thứ hai là các mô hình học sâu đồ thị và phân cụm có thuộc tính: DMoN của Tsitsulin và cộng sự (JMLR 2023) cho đồ thị một phía; COIN (NeurIPS Workshop 2022) cùng bản nâng cấp STERLING (AAAI 2024) tối ưu thông tin tương hỗ đồng cụm; SHGP (NeurIPS 2022) cho đồ thị dị thể; cùng hai phương pháp quy mô lớn là ABC (PVLDB 2022) và TPO (KDD 2024). Các công trình này giải quyết tốt biểu diễn nút nhưng chưa tối ưu trực tiếp Barber's modularity trong một mạng GNN đầu-cuối.

Nhóm thứ ba là công trình gần nhất mà nhóm kế thừa trực tiếp: BiCoN+GCN của Zhou và cộng sự (CIKM 2022), và gần đây là mở rộng sang đồ thị ba phía của Hurpeau (2026). Khi đọc kỹ bài của Zhou, nhóm thấy 3 điểm hạn chế rõ rệt: thứ nhất, số hạng phạt chống sụp cụm ở phương trình Eq. (10) tăng theo 2(√K - 1), nên khi K = 16 giá trị phạt lên tới 6.0 và đè mất Q_bip; thứ hai, vì không rút gọn phép nhân thưa nên BiCoN+GCN bị OOM trên GPU 12 GB ngay ở mức 55K đến 123K nút; thứ ba, bài gốc chưa xử lý lỗi lệch tâm của vector văn bản Transformer và chưa so sánh với BiMod-BRIM hay Cold-Start.

## Slide 05: Tổng quan các bước thực thi của mô hình Attr-BiModGNN

Ở slide này nhóm trình bày tổng quan 4 bước thực thi của mô hình Attr-BiModGNN từ lúc nhận dữ liệu cho tới khi xuất nhãn cộng đồng.

Bước 1 là mã hóa dữ liệu đầu vào. Mỗi kho mã nguồn phía U được biểu diễn bằng một vector 409 chiều gồm 384 chiều văn bản từ all-MiniLM-L6-v2, 22 chiều one-hot ngôn ngữ lập trình và 3 cột số là stars, forks, bậc nút sau khi lấy log1p và chuẩn hóa. Mỗi chủ đề phía V là một vector 385 chiều gồm 384 chiều tên chủ đề và 1 cột bậc nút. Toàn bộ đặc trưng được trích xuất sẵn và lưu cache dạng tensor trước khi huấn luyện để tiết kiệm VRAM.

Bước 2 là chiếu đặc trưng hai phía về chung một không gian ẩn 128 chiều. Ở thiết kế cơ sở ban đầu (bản V1), hai ma trận X_U và X_V đi thẳng qua tầng tuyến tính, hàm kích hoạt ReLU và LayerNorm.

Bước 3 là truyền thông điệp qua 2 tầng BipartiteResidualLayer. Hai phía U và V trao đổi thông tin qua ma trận kề chuẩn hóa đối xứng, kèm kết nối dư và LayerNorm, rồi đi qua hai đầu MLP và Softmax để xuất ra ma trận xác suất phân cụm mềm C_U và C_V (với K = 16).

Bước 4 là tối ưu trong 200 epochs bằng Adam (lr = 0.005). Hàm mất mát gồm trừ Q_bip, cộng phạt chống sụp cụm L_col và mất mát thông tin tương hỗ L_mi. Điểm cốt lõi là Q_bip được tính thưa qua duy nhất một phép nhân sparse.mm(A, C_V), giúp bộ nhớ chỉ tốn O(|E| + (n+m)K) thay vì dựng ma trận dày n nhân m. Sau khi học xong, nhãn cứng lấy bằng argmax từng hàng.

Bây giờ nhóm chạy thử nghiệm phiên bản đầu tiên V1 theo đúng 4 bước này để xem thực tế hoạt động ra sao.

## Slide 06: Thực nghiệm bản V1: Kết quả và hai vấn đề gốc

Nhóm chạy thực nghiệm bản V1 đầu tiên trên 10 seeds trên Kaggle GPU Tesla T4 với cả hai quy mô GitHub 21K và 100K (Core và Full), giữ K = 16 và huấn luyện 200 epochs. Kết quả cho thấy rất rõ cả mặt được lẫn mặt chưa đạt của V1.

Về ưu điểm, thiết kế nhân thưa phát huy tác dụng ngay: kể cả khi chạy trên 100K kho GitHub, V1 chỉ tốn 1.1 đến 1.8 GB VRAM nên tránh hoàn toàn lỗi tràn bộ nhớ OOM. Nhờ có thành phần phạt L_col, mô hình cũng không bị gom hết vào một cụm mà giữ được 14 đến 15 cụm.

Tuy nhiên nhược điểm của V1 rất nghiêm trọng: chất lượng phân cụm Q_bip rất thấp và dao động mạnh giữa các hạt giống. Trên GitHub 21K Core, V1 chỉ đạt 0.1010 ± 0.1197, trong đó seed 42 kẹt phẳng quanh 0.04 suốt 200 epochs. Trên 21K Full chỉ đạt 0.3362 ± 0.1306, còn sang 100K Core tụt xuống 0.0522 ± 0.0873 và 100K Full là 0.2374 ± 0.1553.

Kiểm tra lại quá trình học, nhóm tìm ra đúng hai nguyên nhân gốc khiến V1 bị kẹt:
Vấn đề thứ nhất nằm ở thang đo của phạt chống sụp cụm L_col. Giá trị cực đại của L_col phình theo (√K - 1), nên tại K = 16 lực phạt lên tới 3.0, gấp 3 lần biên độ của Q_bip trong đoạn [-1, 1]. Khi V1 giữ nguyên hệ số α = 1.0, gradient của lực phạt đè bẹp gradient modularity, làm mô hình chỉ lo chia đều số lượng nút vào các cụm mà không gom được cạnh.
Vấn đề thứ hai là lỗi lệch tâm văn bản MiniLM (anisotropy). Khi đo 10.000 cặp kho ngẫu nhiên, độ tương đồng cosine trung bình lên tới 0.1453 trên tập 21K và 0.1319 trên tập 100K vì mô tả kho GitHub dùng chung rất nhiều từ kỹ thuật như api, framework, library. Các vector dồn vào một góc hẹp khiến không gian ẩn bị nén đặc thành một đám và GNN rất khó tách cụm.

Từ hai lỗi gốc này, yêu cầu đặt ra cho bản cải tiến V2 là phải xử lý dứt điểm thang phạt L_col và lỗi lệch tâm MiniLM, trong khi vẫn giữ nguyên phép nhân thưa nhẹ VRAM và tính khả vi đầu-cuối.

## Slide 07: Cải tiến sang bản V2: Giải quyết từng lỗi của V1

Để giải quyết đúng hai vấn đề vừa chỉ ra ở V1, nhóm thiết kế bản cải tiến V2 với ba điều chỉnh cụ thể, đi kèm một biến thể tối giản để tự kiểm chứng.

Điều chỉnh thứ nhất sửa thẳng lỗi thang phạt L_col: nhóm chia L_col cho (√K - 1) để kéo giá trị phạt về đúng đoạn [0, 1], cùng thang đo với Q_bip. Chỉ riêng bước chuẩn hóa này (tức biến thể V1_fair) đã giải phóng gradient modularity và kéo Q_bip trên GitHub 21K Core từ 0.1010 nhảy vọt lên 0.4509, tăng thêm +0.3499.

Điều chỉnh thứ hai sửa lỗi lệch tâm văn bản MiniLM: nhóm trừ đi vector trung bình μ (chỉ ước lượng trên tập train để không rò rỉ dữ liệu) rồi chuẩn hóa L2 lại. Sau bước này, cosine trung bình của cặp kho ngẫu nhiên hạ từ 0.1453 xuống còn -0.0004, dàn đều các vector ra xung quanh và kéo Q_bip tăng tiếp từ 0.4509 lên 0.4949 (+0.0440).

Điều chỉnh thứ ba hỗ trợ cấu trúc và ổn định tốc độ hội tụ: ở Bước 2, nhóm bổ sung nhánh phổ TruncatedSVD(128) trộn với nhánh văn bản qua cổng sigmoid kèm Modality Dropout (svd_drop = 0.2) để ép mô hình không ỷ lại vào riêng SVD; đồng thời trễ 40 epochs đầu mới bật L_mi (warm-up) để mạng tập trung tách cụm ngay trong 20 epochs đầu. Nhờ vậy bản V2 đầy đủ đạt 0.5062 trên 21K Core và 0.5600 trên 21K Full.

Ngoài ra, nhóm cố ý giữ thêm biến thể tối giản V1_fair + Centering (chỉ lấy 2 sửa lỗi đầu, bỏ hoàn toàn SVD, cổng sigmoid và svd_drop) để sang phần cắt bỏ kiểm chứng công bằng xem thành phần nào thực sự tạo ra hiệu quả.

## Slide 08: Quy trình thực nghiệm thống nhất cho V2 và đối chứng (NB1 đến NB4)

Sau khi chốt thiết kế V2 và biến thể tối giản, nhóm triển khai quy trình thực nghiệm thống nhất trên 4 notebook Kaggle GPU Tesla T4 (NB1 đến NB4) với cùng phiên bản PyTorch 2.11.0+cu130 và cô lập bộ sinh ngẫu nhiên RNG riêng cho từng cặp mô hình và seed để đánh giá V2 công bằng với V1 lẫn các phương pháp cũ.

Bốn notebook đi theo đúng trình tự:
Notebook 1 chạy toàn bộ các phương pháp cũ (Proj-Louvain, Proj-Leiden, Spectral-CoClus, BiMod-BRIM, Bipartite-Leiden, SHGP và BiCoN+GCN gốc).
Notebook 2 chạy V1 gốc, bản thuần cấu trúc w/o Attr và bản tối giản V1_fair + Centering.
Notebook 3 chạy V2 đầy đủ, cắt bỏ từng thành phần V2, lắp thử trực tiếp hai cải tiến lên BiCoN+GCN, rồi kiểm chứng nút mới (Cold-Start) và gợi ý chủ đề.
Notebook 4 kiểm chứng chéo trên hai cơ sở dữ liệu độc lập là GitHub 25K (giữ nguyên chủ đề "python") và Hugging Face Hub (23.872 mô hình AI và 10.508 thẻ).

Tổng cộng nhóm thử nghiệm trên 9 đồ thị: 3 tập benchmark có nhãn (WebKB, Wisconsin, IMDB) và 4 tập GitHub 21K/100K chạy 10 seeds; bài toán quy nạp, gợi ý chủ đề và 2 tập ở NB4 chạy 5 seeds. Mọi so sánh đều kiểm định bằng Mann-Whitney U hai phía chính xác có hiệu chỉnh Holm-Bonferroni, và đo tách riêng độ nhất quán ngữ nghĩa trên tập kho (Lift_U) so với bản gộp (Lift_UV).

## Slide 09: Kết quả trên 3 bộ Benchmark có nhãn (Hình 1)

Trên 3 bộ dữ liệu chuẩn có nhãn thật ở Hình 1 (chạy 10 seeds), hiệu năng của GNN phụ thuộc khá rõ vào quy mô đồ thị.

Trên WebKB (4.199 tài liệu, K = 4), V2 đạt NMI 0.3857 và dẫn đầu Macro-F1 ở mức 0.6327. Kết quả này vượt có ý nghĩa hai phương pháp chiếu một phía (p = 0.0006) và ngang bằng thống kê với Spectral-CoClus, BiMod-BRIM, Bipartite-Leiden và SHGP (p = 1.0).

Trên IMDB (4.278 phim, K = 17), V2 giữ đủ 17 cụm, đạt NMI 0.2701. V2 vượt có ý nghĩa cả chiếu một phía lẫn Bipartite-Leiden (do Leiden gom lại còn 7.2 cụm, p = 0.0447), ngang BiMod-BRIM và SHGP, nhưng vẫn thua Spectral-CoClus (0.3244).

Riêng trên Wisconsin chỉ có 265 tài liệu, các thuật toán cổ điển thắng hoàn toàn: Proj-Leiden đạt 0.5848 và BiMod-BRIM đạt 0.4757, trong khi V2 chỉ đạt 0.3572 (p = 8.7e-5). Với đồ thị vài trăm nút, GNN có quá nhiều tham số nên học không ổn định bằng thuật toán cổ điển.

## Slide 10: Kết quả trên mạng GitHub 21K Core và Full (Hình 2)

Sang mạng thực tế GitHub 21.555 kho ở Hình 2, sự chênh lệch giữa V1 và V2 thể hiện rất rõ.

Bản V1 gốc chỉ đạt Q_bip 0.1010 trên Core và 0.3362 trên Full, kèm độ lệch chuẩn rất lớn (trên 0.10). Sau khi V2 sửa hai lỗi thang phạt và lệch tâm văn bản, điểm nhảy lên 0.5062 trên Core và 0.5600 trên Full, độ lệch chuẩn giảm xuống dưới 0.01. Ở mức này, V2 vượt có ý nghĩa toàn bộ nhóm học sâu cũ (V1, SHGP 0.3864/0.3947), Spectral-CoClus và hai thuật toán chiếu một phía (vốn mất hơn 300 giây CPU cho Proj-Leiden), tất cả đều đạt p = 8.7e-5.

Tuy nhiên, nhóm cũng báo cáo thẳng phần V2 chưa làm tốt hơn được thuật toán cổ điển trên CPU: BiMod-BRIM đạt 0.5346 trên Core và 0.5737 trên Full chỉ trong dưới 1 giây, còn Bipartite-Leiden (tự do số cụm) đạt 0.5763 và 0.6217. Ngoài ra, bản thuần cấu trúc BiModGNN w/o Attr đạt 0.5166 và 0.5635, ngang hoặc nhỉnh hơn V2 Full. Điều này cho thấy khi chỉ chấm theo cấu trúc cạnh trên đồ thị tĩnh, văn bản MiniLM không giúp tăng Q_bip. Về ngữ nghĩa, chỉ số Lift_U của V2 giữ ổn định từ Core sang Full (+0.0336 sang +0.0343), chứng tỏ chất lượng gom cụm kho không bị giảm khi thêm các chủ đề đuôi dài.

## Slide 11: Đối chứng nhân quả với BiCoN+GCN (CIKM 2022)

Bảng 3b kiểm chứng trực tiếp cải tiến của nhóm so với mô hình kế thừa gần nhất là BiCoN+GCN của Zhou và cộng sự (CIKM 2022), chạy cùng 10 seeds trên GitHub 21K.

Ở cấu hình gốc theo phương trình Eq. (10), BiCoN không bị sụp cụm nhưng bị kẹt ở mức Q_bip 0.3076 trên Core và 0.2839 trên Full. Nhóm thử chạy gấp đôi lên 400 epochs nhưng điểm cũng chỉ nhích lên 0.3428 và 0.3380, chứng tỏ BiCoN bị kìm bởi hàm phạt chứ không phải do thiếu thời gian huấn luyện.

Khi nhóm lắp đúng bước chuẩn hóa phạt chống sụp cụm chia cho 2(√K - 1) vào ngay mã nguồn BiCoN gốc, điểm của BiCoN tăng lập tức thêm +0.1187 lên 0.4263 trên Core và thêm +0.1021 lên 0.3860 trên Full. Nếu lắp thêm bước khử lệch tâm MiniLM, BiCoN trên Core tăng tiếp lên 0.4603, nhưng trên Full lại giảm nhẹ về 0.3786 và tụt còn 13.2 cụm vì kiến trúc gốc của BiCoN không có LayerNorm, kết nối dư và L_mi.

Cuối cùng, khi dùng khung BipartiteResidualLayer kết hợp LayerNorm và L_mi, cả bản tối giản V1_fair + Centering (0.4949 trên Core, 0.5340 trên Full) lẫn V2 Full (0.5062 và 0.5600) đều vượt có ý nghĩa toàn bộ các biến thể BiCoN (p ≤ 0.0021). So riêng hai bản của nhóm, trên Core chúng tương đương thống kê (p = 0.2475, m = 5), còn trên tập đuôi dài Full thì V2 nhỉnh hơn có ý nghĩa (p = 0.0021).

## Slide 12: Nghiên cứu cắt bỏ để xem V2 thực sự ăn điểm ở đâu (Hình 3)

Sau khi thấy V2 tăng vọt so với V1, nhóm tiến hành cắt bỏ từng thành phần trên GitHub Core (10 seeds, Hình 3) để kiểm tra xem thành phần nào thực sự cần thiết và thành phần nào thừa.

Nhìn từ trái sang phải ở biểu đồ (a): V1 gốc đứng ở 0.1010. Nếu tắt hẳn phạt chống sụp cụm L_col (α = 0, chạy 5 seeds ở NB2), mô hình sụp còn trung bình 2.2 cụm dù Q_bip là 0.4241. Khi giữ L_col nhưng chuẩn hóa lại hệ số α = 1/(√K - 1) (tức là V1_fair), Q_bip bật tăng ngay +0.3499 lên 0.4509. Thêm bước khử lệch tâm văn bản (V1_fair + Centering) kéo tiếp +0.0440 lên 0.4949.

Điểm đáng lưu ý nằm ở phần còn lại: khi thêm cả cụm SVD, cổng sigmoid và svd_drop để thành V2 đầy đủ (0.5062), mức chênh so với bản tối giản V1_fair + Centering (0.4949) không có ý nghĩa thống kê trên github_core (p_Holm = 0.7424, m = 7). Tương tự ở biểu đồ (b), thay cổng sigmoid bằng phép cộng cố định 0.5/0.5 (0.5026) hay tắt svd_drop (0.5030) đều cho p = 1.0; kiểm định phương sai Brown-Forsythe giữa có cổng và không cổng cũng không có ý nghĩa (F = 2.06, p = 0.1683). Nói ngắn gọn: phần lớn sức mạnh của V2 đến từ 2 bước sửa lỗi thang phạt và khử lệch tâm; nhánh SVD và cổng sigmoid chỉ giúp thêm chút lợi thế trên mạng đuôi dài Full.

## Slide 13: Nhìn trực tiếp không gian ẩn và đường cong học của V1 và V2 (Hình 4 và Hình 5)

Hình 4 và Hình 5 minh họa trực tiếp lý do V1 thất bại và V2 khắc phục được ở seed 42 trên GitHub Core.

Ở Hình 4 phía trên, nhóm chiếu PCA 2D không gian ẩn đầu ra H_U sau 2 tầng GNN. Bên trái là V1 (Q_bip = 0.04): các điểm kho mã nguồn bị nén thành một đám đặc, các màu cụm trộn lẫn nhau do vector MiniLM bị lệch tâm và lực phạt L_col kéo lệch gradient. Bên phải là V2 (Q_bip = 0.49): các cụm tách ra thành từng vùng màu riêng khá rõ.

Ở Hình 5 phía dưới là quá trình huấn luyện qua 200 epochs. Đường màu đỏ của V1 gốc nằm bẹt gần 0.00 từ đầu tới cuối vì lực phạt quá lớn khóa chặt mô hình. Đường đứt nét màu cam của V1_fair (đã sửa thang phạt nhưng chưa khử lệch tâm và chưa có SVD) thoát được vùng kẹt, nhưng mất tới khoảng epoch 90 mới bắt đầu đi lên. Đường màu xanh đậm của V2 bứt lên ngay trong 20 epochs đầu nhờ đã khử lệch tâm văn bản và có thêm nhánh phổ, sau đó tăng đều và ổn định sau mốc bật L_mi ở epoch 40.

## Slide 14: Kiểm chứng nút mới (Cold-Start) và gợi ý chủ đề (Hình 6)

Vì phân cụm tĩnh V2 vẫn thua BiMod-BRIM, nhóm kiểm tra tiếp hai bài toán thực tế xem GNN có bù lại được ưu thế không: gán cụm cho 3.233 kho mới (quy nạp và Cold-Start 0 cạnh) và gợi ý chủ đề (ẩn 15% cạnh). Kết quả ở Hình 6 (5 seeds) cho thấy những giới hạn rất rõ của V2.

Thứ nhất, khi kho mới đã có vài cạnh chủ đề (Few-Edge), phương pháp đơn giản nhất là lấy kết quả BiMod-BRIM rồi bỏ phiếu đa số theo chủ đề (Topic-Majority) đạt 0.5092 chỉ trong 0.83 ms trên CPU, vượt V2 (0.4513, p = 0.0079).

Thứ hai, ở chế độ Cold-Start 0 cạnh không rò rỉ (che cứng cột bậc nút degree_u về 0), V2 chỉ đạt 0.1504, còn bản tối giản V1_fair + Centering đạt 0.1103. Nhóm kiểm tra thêm bằng cách che luôn cả stars và forks về 0, kết quả V2 giữ nguyên 0.1527 nên không có rò rỉ dữ liệu. Tuy vậy, cả hai cách dùng văn bản trực tiếp là BiMod + Text-kNN (0.3933) và Text K-Means (0.2574) đều thắng V2 trên cả 5/5 seeds. Lý do nằm ngay trong kiến trúc BipartiteResidualLayer: lúc huấn luyện, phần thông điệp láng giềng luôn khác 0, nhưng sang Cold-Start nó đột ngột bị ép về 0, gây lệch phân phối mạnh ở đầu ra.

Thứ ba, trên bài toán gợi ý chủ đề (Bảng 6), dùng xác suất cụm có trọng số bậc của V2 (Recall@10 = 0.1738, NDCG@10 = 0.1231) nhỉnh hơn TruncatedSVD-128 về NDCG@10 nhưng vẫn thua Popularity (Recall@10 = 0.2381) và BiMod-BRIM (NDCG@10 = 0.1752). Nếu lấy trực tiếp cosine giữa vector ẩn H_U và H_V để xếp hạng thì gần như hỏng hoàn toàn (Recall@10 = 0.0015), vì hàm mất mát chỉ căn chỉnh ma trận phân hoạch C_U và C_V chứ không ép H_U và H_V nằm chung một không gian.

## Slide 15: Mở rộng quy mô lên 100.024 kho GitHub (Hình 7)

Khi đưa quy mô lên 100.024 kho GitHub với gần 800 nghìn cạnh và 97.881 chủ đề đuôi dài (Hình 7, 10 seeds), điểm mạnh về bộ nhớ và độ ổn định của thiết kế thưa hiện ra rất rõ.

Phép chiếu một phía phình lên hơn 1,055 tỷ cạnh, tốn trên 40 GB RAM và tràn bộ nhớ. Ngược lại, V2 chỉ dùng 1.67 GB VRAM trên 100K Core (32.5 giây/seed) và 2.73 GB VRAM trên 100K Full (50.4 giây/seed), giải quyết dứt điểm lỗi OOM mà BiCoN+GCN gặp phải ở quy mô tương đương.

Trên tập 100K Full (100% liên thông nhưng có 62.09% chủ đề chỉ nối 1 kho), Spectral-CoClus sụp đổ xuống 0.1110 ± 0.1731. V2 vẫn giữ ổn định ở 0.5140 ± 0.0179 (p = 6.5e-5), vượt xa cả V1 gốc (0.2374) và SHGP (0.3517).

Nhìn trên biểu đồ, vẫn có 3 thuật toán đạt Q_bip cao hơn V2 là Bipartite-Leiden, BiMod-BRIM và BiModGNN w/o Attr. Nguyên nhân nằm ở 3 điểm cụ thể:
1. BiMod-BRIM (0.5309 trên Core, 0.5594 trên Full, chạy 2.5 đến 2.8 giây CPU) tối ưu trực tiếp Q_bip bằng cập nhật gán cứng từng nút, không phải chia sức cho phạt cân bằng L_col,norm, L_mi hay độ trơn softmax như GNN.
2. Bipartite-Leiden (0.5433 trên Core, 0.5704 trên Full) không bị khóa cứng K = 16 mà được tự chọn số cụm: gom gọn còn 13.8 cụm trên Core và tách nhỏ tới 565.2 cụm trên Full để bám sát đuôi dài bậc 1.
3. BiModGNN w/o Attr (0.4976 và 0.5285) nhỉnh nhẹ hơn V2 vì bài toán tĩnh chỉ đo theo cạnh; văn bản mô tả kho chứa nhiều từ kỹ thuật dùng chung giữa nhiều lĩnh vực nên gây nhiễu nhẹ khi trộn vào nhánh cấu trúc. Đổi lại, V2 giữ được nhánh văn bản và khả năng lan truyền ngược gradient cho hệ thống học sâu đa nhiệm.

## Slide 16: Kiểm chứng độ nhạy GitHub 25K và tổng quát hóa Hugging Face (Hình 8 và Hình 9)

Ở notebook cuối cùng NB4 trên cùng Kaggle T4, nhóm chạy 2 kiểm chứng 5 seeds để xem kết quả có phụ thuộc vào cách lọc dữ liệu hay vào riêng GitHub không.

Kiểm chứng đầu tiên là GitHub 25K giữ nguyên chủ đề "python" (không loại bỏ như ở tập 21K và 100K). V2 đạt Q_bip 0.5409 ± 0.0116, tương đương thống kê với BiMod-BRIM 5 lần khởi tạo (0.5460, p = 0.5476) và vượt xa Spectral-CoClus (0.2480, p = 0.0238). Như vậy quy tắc loại hay giữ chủ đề "python" không làm đảo ngược kết luận.

Kiểm chứng thứ hai chuyển hẳn sang nền tảng Hugging Face Hub (23.872 mô hình AI và 10.508 thẻ). Vì mạng này có 30 thành phần liên thông, Spectral-CoClus trên toàn đồ thị sụp về 0.0005. Khi nhóm lọc đúng về thành phần liên thông lớn nhất LCC (chiếm 99.8% số mô hình), Spectral cũng chỉ lên được 0.1423. V2 đạt 0.4063, vượt gần gấp 3 lần Spectral trên LCC (p = 0.0317), còn BiMod-BRIM đa khởi tạo tiếp tục đứng đầu trên CPU (0.4793 trong 0.72 giây).

Hình 9 bên phải vẽ ma trận khối đồng cụm của V2 trên Hugging Face (seed 42, Q_bip = 0.4200). Ngoài đường chéo chính, có vài cột dọc rất đậm ở các cụm thẻ 4, 5, 8 và 13. Đó là các thẻ hạ tầng dùng chung xuyên suốt hầu hết các dòng mô hình như transformers, pytorch hay gguf, giải thích vì sao Q_bip trên Hugging Face (khoảng 0.41) thấp hơn GitHub (khoảng 0.54).

## Slide 17: Thảo luận phản biện và ranh giới ứng dụng thực tế

Từ kết quả trên cả 9 đồ thị, nhóm tách rõ hai trường hợp ứng dụng để tránh dùng sai công cụ.

Trường hợp 1: Nếu hệ thống thực tế chỉ cần phân cụm tĩnh, gán cụm nút mới độc lập hoặc gợi ý chủ đề, nên dùng BiMod-BRIM đa khởi tạo hoặc Bipartite-Leiden trên CPU kết hợp heuristic nhẹ như Topic-Majority hay Text-kNN. Cách này chạy dưới 3 giây, không cần GPU, tự tránh được OOM lẫn lỗi suy biến phổ, và đạt Q_bip lẫn Recall@10 cao hơn GNN.

Trường hợp 2: Chỉ nên chọn Attr-BiModGNN (V2 hoặc bản rút gọn V1_fair + Centering) khi hệ thống học sâu đa nhiệm đầu-cuối cần một tầng phân cụm hai phía khả vi để truyền ngược gradient chung với các tác vụ khác trong giới hạn VRAM thấp (dưới 3 GB cho khoảng 200K nút). Trong đúng phạm vi họ GNN khả vi này, các cải tiến của nhóm vượt rõ rệt các mô hình đi trước như BiCoN+GCN và SHGP.

Về hạn chế ở Mục 4.2, nhóm ghi nhận 3 điểm để làm tiếp: hiện bài mới gán cụm cứng argmax chứ chưa đánh giá cộng đồng chồng lấp; ở hai thí nghiệm phụ của NB3 (Bảng 5 và Bảng 6), cột bậc nút trong tensor đầu vào vẫn kế thừa từ bước tiền xử lý toàn đồ thị (tuy không làm lệch kết luận vì V2 vốn vẫn thua BRIM và Popularity); và bản BiCoN+GCN được tái lập từ công thức Eq. (5) đến Eq. (10) do nhóm tác giả gốc không công bố mã nguồn.

## Slide 18: Kết luận và cảm ơn

Nhóm xin tóm gọn lại 3 kết quả chính sau toàn bộ quá trình thực thi từ V1 sang V2 và kiểm chứng trên 4 notebook Kaggle T4:

Thứ nhất, rút gọn hàm modularity hai phía về phép nhân thưa O(|E|·K) giúp tránh hoàn toàn lỗi tràn bộ nhớ từ 1,055 tỷ cạnh chiếu (100K kho chỉ tốn 1.67 đến 2.73 GB VRAM) và giữ ổn định trên mạng đuôi dài nơi Spectral-CoClus bị sụp đổ.

Thứ hai, nhóm xác định đúng hai lỗi gốc khiến V1 và BiCoN+GCN (CIKM 2022) bị kẹt là thang phạt chống sụp cụm tăng theo (√K - 1) và độ lệch tâm văn bản MiniLM. Hai bước sửa này nâng trực tiếp cả BiCoN gốc (0.3076 lên 0.4263 và 0.4603) lẫn đưa Attr-BiModGNN lên 0.5062 trên Core và 0.5600 trên Full, vượt có ý nghĩa toàn bộ biến thể BiCoN và SHGP.

Thứ ba, qua cắt bỏ có kiểm soát và đối chứng công bằng trên 9 đồ thị, nhóm chỉ rõ giới hạn thật của GNN trước BiMod-BRIM, Bipartite-Leiden và các heuristic nhẹ trên CPU, từ đó xác định đúng bài toán phù hợp cho GNN khả vi.

Nhóm em cảm ơn TS. Phạm Nguyễn Huy Phương và các anh chị đã lắng nghe. Nhóm rất mong nhận được các câu hỏi và góp ý để hoàn thiện bài tốt hơn.
