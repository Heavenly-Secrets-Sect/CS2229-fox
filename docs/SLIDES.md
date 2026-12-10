# Bài trình bày CS2229 (Fox): cái gì ở bài chính, cái gì ở phụ lục, vì sao

Mục tiêu: truyền đạt nội dung của paper trong 10–20 phút (bài chính 16 slide nội dung, khoảng 16 phút). Số của nhóm chỉ là cột Ours cạnh số của paper. Dựng bằng `slides/build_cs2229_deck.py`; hình cắt bằng `scripts/extract_paper_figures.py` và `slides/crop_panels.py`; biểu đồ vẽ lại bằng `slides/draw_charts.py` (matplotlib, seaborn, font serif); công thức bằng `slides/render_formulas.py` (LaTeX, font Times như paper). Kết quả nằm trong `papers/` (bị git bỏ qua vì chứa hình của paper).

Tiêu chí: (1) mục mang một luận điểm của paper; (2) không lặp bằng chứng đã có ở slide khác; (3) là câu hỏi giám khảo dễ hỏi. Nguồn: ba góc nhìn tranh luận (luận điểm–bằng chứng, thời gian nói, giám khảo).

## Cấu trúc hiện tại (theo yêu cầu 30/11)

1. Động lực nghiên cứu: ảo giác đối tượng, giả định attention intensity, phản chứng (Figure 1a), đường tắt ở system prompt (Figure 1b).
2. Đóng góp (Figure 1c và ba đóng góp).
3. Giới thiệu bài toán (preliminary): token và đầu vào, logit–softmax–sinh văn bản, attention và head, entropy và JSD, mediator và do-operator, mô hình nhân quả của giải mã, số học hữu hạn.
4. Phương pháp (chi tiết nhất, theo ba câu hỏi nghiên cứu): RQ1 chẩn đoán (Insight I, trục thời gian, m_sys, H_vis, điểm S, kiểm chứng), RQ2 can thiệp (Eq. 5 và cơ sở nhân quả), RQ3 phối hợp (JSD cắt ngắn, hợp nhất có cổng), rồi tổng quan framework (Figure 4).
5. Thiết lập thực nghiệm: mô hình và baseline, benchmark và độ đo, cách tính POPE và CHAIR.
6. Kết quả: POPE, CHAIR (paper và Ours), MME và GPT-4V, ablation, backbone mới và chi phí, phân tích kết quả của nhóm so với tác giả.
7. Kết luận và giới hạn.

Phụ lục (không có trong mục lục): Figure 12, 13, 7, 19, 9, 10, Table 12, các hình và bảng của InstructBLIP và Shikra, Table 7, 11, 15.

## Bài chính (bảng dưới là phiên bản trước phần lý thuyết)
| Slide | Vì sao ở bài chính |
|---|---|
| 1.1 Ảo giác và giả định cường độ chú ý | Đặt bài toán và giả định mà paper bác bỏ |
| 1.2 Hình 1a, 1b | Bằng chứng cốt lõi: cường độ chú ý không phân biệt ảo giác, đường tắt ở system prompt |
| 2.1 Hình 2 | Mô hình nhân quả: nền của cả phương pháp |
| 2.2 Hình 4 | Bản đồ ba bước, dùng để định vị các slide sau |
| 2.3 Eq. 2–4 | Cách chọn head rủi ro (RQ1) |
| 2.4 Hình 3 | Bằng chứng duy nhất cho thấy điểm S chẩn đoán được; không có nó, bước chẩn đoán chỉ là khẳng định |
| 2.5 Hình 13 | Bằng chứng định lượng cho đường tắt vào system prompt (Hình 1b chỉ là một ví dụ) |
| 2.6 Eq. 5 | Can thiệp (RQ2); giám khảo hỏi nhiều nhất “vì sao trừ hằng số lại đổi softmax”, nên có dòng về số học hữu hạn |
| 2.7 Eq. 6–7 | Hợp nhất bằng cổng JSD (RQ3) |
| 3.1 Thiết lập, độ đo | Cần để đọc các bảng |
| 3.2 Table 1, 3.3 Table 2 | Kết quả chính (POPE, CHAIR) |
| 3.4 Hình 8, Table 14 | Chọn head đúng hơn ngẫu nhiên; cổng hợp nhất cần thiết |
| 3.5 Hình 6, 11 | Giữ độ chi tiết và ví dụ định tính: nửa còn lại của luận điểm kết quả |
| 3.6 Table 10, 6 | Tổng quát hoá sang backbone mới và chi phí suy luận |
| 4 Kết luận và giới hạn | Giới hạn do chính paper nêu |

## Phụ lục
| Mục | Vì sao ở phụ lục |
|---|---|
| Hình 12 | Hỗ trợ cho Hình 1a (cùng luận điểm, hai cửa sổ khác) |
| Hình 1c | Sơ đồ khái niệm, Hình 4 đã nói cùng ý |
| Đóng góp và ba RQ | Lặp lại ở kết luận; người nghe chưa đánh giá được trước khi thấy phương pháp |
| Đầu vào, đầu ra, attention | Kiến thức nền, đã có ý chính ở 1.1 và Hình 2 |
| Hình 2a, 2b tách riêng | Hình 2 đủ trong một slide |
| Insight I (trục thời gian, không gian) | Nội dung đã nằm ở Eq. 2–4 |
| Hình 15 (vẽ lại bằng seaborn) | Minh hoạ cho Eq. 5, không phải một luận điểm riêng; hình gốc quá nhỏ để đọc |
| Hình 19 | Minh hoạ định tính cho cổng JSD; luận điểm đã có ở Table 14 |
| Hình 5 (MME), 7 (vùng layer), 9 (độ nhạy), 10 | Hỗ trợ thứ cấp, chi tiết siêu tham số |
| Table 7, 11, 12, 15 | Chi tiết siêu tham số hoặc benchmark phụ |
| Hình 14, 16–18, 20–22; Table 1, 2 của InstructBLIP, Shikra | Lặp cấu trúc đã có ở LLaVA-1.5 |

Giới hạn đã biết: số slide chính vẫn hơi sát 20 phút nếu giải thích kỹ Eq. 5 và Eq. 6–7. Nếu thiếu giờ, cắt trước: Hình 13, Hình 6.

## Bản rút gọn (CS2229_simple.pptx)

Thầy nhận xét bản dài nhồi quá nhiều kiến thức và trông như AI sinh ra; một người tự làm chỉ cần 10–15 slide. `slides/build_simple_deck.py` dựng bản 15 slide (nền trắng, chữ đen, Times New Roman, chữ to) vào `papers/CS2229_simple.pptx` (bìa có tên giảng viên và học viên, trang Nội dung có số trang, bảng có kẻ viền): vấn đề, đường tắt, ý tưởng, ba bước của Fox, thiết lập, POPE, CHAIR, MME, ablation, kết luận. Hình lấy từ paper; hai sơ đồ (bão hoà logit, cổng JSD) vẽ bằng hình dạng gốc của PowerPoint. Các bản dài trong `papers/` không bị đụng tới.

Vòng phản biện 10/12 (năm góc nhìn: giảng viên, người trình bày, soát độ trung thực, người nghe chưa đọc paper, thiết kế; rồi hai phe "tối giản" và "đủ ý"): Hình 2 (mô hình nhân quả) thay Hình 4 ở 2.1; sửa các câu sai so với paper (H_vis là độ tản mát chứ không phải "nhìn ít"; Eq. 5 đúng dạng, không ghi fp16 hay giá trị γ; InstructBLIP, Shikra ở bảng chính; bằng chứng cho cổng JSD là Table 14 chứ không phải Hình 8; giới hạn lấy từ paper); 2.3 nói rõ softmax bất biến khi trừ hằng số và tác dụng đến từ làm tròn; sơ đồ cổng JSD vẽ lại một gốc rẽ nhánh rồi hội tụ; chỉ số dưới thật; hàng "Fox" thay "Ours"; dấu phẩy thập phân; OPERA và CausalMM vào bảng; cỡ chữ giảm theo hệ số 0,85.

Bản 10/12 (22 slide): thêm lại tổng quan phương pháp (Figure 4) ở 2.2; Bước 3 chỉ còn công thức (Eq. 6–7, V_t, z_final); Bước 2 dùng Figure 15a vẽ lại bằng bảng màu Okabe–Ito (`slides/draw_charts.py::fig15_plain`, chỉ ba con số in trên hình của paper), đã qua hai người phản biện (độ trung thực, độ dễ đọc); phần kết quả 4.1–4.10 chép từng ô từ slide 6.1–6.9 trong `papers/CS2229_figures.pptx` của người dùng (chỉ đọc, đổi kiểu sang nền trắng, chữ đen, viền đen).

Bản 10/12 tối (15 slide + 4 phụ lục): rút theo vòng tranh luận thứ ba (phe câu chuyện, phe bằng chứng, giảng viên). Gộp góc nhìn nhân quả vào slide tổng quan (Figure 2 sang phụ lục A.1); kết quả còn 4 slide: bảng LLaVA-1.5 (7 phương pháp × POPE Adversarial, CHAIR_S, CHAIR_I), bảng Fox − Sampling trên năm backbone, MME và chấm mô tả, ablation (Figure 8 và Table 14). Mọi ô Ours lấy từ record qua `scripts/paper_tables.py`; ô không có record ghi "–". Không dùng số Ours trong slide 6.1–6.9 của `papers/CS2229_figures.pptx` vì nhiều ô ở đó không có record hoặc khác record (ví dụ Shikra Fox POPE Adversarial, Qwen3-VL, InternVL3, Table 14 cổng cố định, MME của VCD, ICD, SID và MME InstructBLIP).

Bản 10/12 khuya (18 slide + 1 phụ lục): thêm 1.1 "Ảo giác đối tượng là gì" với ví dụ trong Figure 20 của paper (ảnh cắt từ hình, câu mô tả chép nguyên văn, phần bịa tô đỏ); theo yêu cầu, mọi bảng kết quả nằm trong phần 4 (POPE đủ ba split, CHAIR, InstructBLIP, Shikra, tổng hợp năm backbone, MME và chấm mô tả, ablation); phụ lục chỉ còn Figure 2.

Theo yêu cầu (10/12), cột Ours của phần 4 lấy cả số trong slide 6.1–6.9 của `papers/CS2229_figures.pptx`: ô nào khớp record thì in số record; ô không có record hoặc khác record thì in số của bản slide gốc kèm "†", chân slide ghi "†: số lấy từ bản slide gốc, chưa có record chạy tương ứng trong repo". Bảng MME có thêm VCD, ICD, SID và cột InstructBLIP lấy từ bản slide gốc.

Bản 10/12 (lần cuối trong ngày): mỗi ý trên slide còn một câu ngắn, chỉ nêu khái niệm (ví dụ "m_sys: attention vào system prompt"), phần giải thích để người thuyết trình nói; cỡ chữ các slide nhiều chữ tăng tương ứng.

Bìa dùng nguyên tên paper ("Dismantling Pathological Shortcuts: A Causal Framework for Faithful LVLM Decoding"), không dịch, không phụ đề; bỏ phụ lục (18 slide nói + slide cảm ơn).
