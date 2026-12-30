# Nguồn và phạm vi sử dụng

ViEnThenic dùng cho bài tập nghiên cứu và giáo dục phi thương mại. Mỗi nguồn giữ điều kiện riêng. Việc có thể tải tệp công khai không xác nhận quyền phân phối lại toàn bộ nội dung. Khi dùng ngoài phạm vi nghiên cứu của nhóm, hãy kiểm tra điều kiện với chủ sở hữu từng nguồn. Không dùng bản dịch làm căn cứ y tế.

## Dữ liệu bàn giao

Từ điển và Parquet chứa cùng 107.878 cặp chính của tập train v3. Nhóm đã chuẩn hóa Unicode NFC, khoảng trắng và dấu câu tiếng Việt, lọc trùng và rủi ro, phân loại tác vụ, chia lại 26 mã và lập chỉ mục. Dùng chính tệp v3_train.parquet để xác định thành viên tập train v3. Cột split có thể phản ánh cách chia cũ. Không ghép với test của phiên bản cũ để báo cáo kết quả mới.

| Nguồn | Cặp | Điều kiện và ghi công |
|---|---:|---|
| [LacViet-MT](https://huggingface.co/datasets/HeyDunaX/LacViet-MT), Nhan D. Tran | 30.372 | [Ghi công](NOTICE.md) và [điều kiện từng nguồn](LICENSE_SUMMARY.md). Nối id với [bảng nguồn](attribution.csv) để lấy trang gốc, gồm DOI từng tài liệu Thái Yo và trang tác giả Wiktionary. |
| [ViKhoMT](ViKhoMT-master/README.md), Tram Truong, Vinh Nguyen, Dang Van Thin và Ngan Luu-Thuy Nguyen | 7.251 | Nghiên cứu và giáo dục phi thương mại. Xem mục License và Citation của tác giả. |
| [BARTBahnar](https://github.com/ura-hcmut/BARTBahnar), Long S. T. Nguyen và cộng sự | 70.255 | [Tài liệu](BARTBahnar-main/README.md) và [Apache 2.0 của kho mã](BARTBahnar-main/LICENSE). NOASSERTION cho biết quyền với từng văn bản chưa được xác minh. |

Giữ nguyên giấy phép theo dòng trong trường `license_spdx` của Parquet và `license` của SQLite, kể cả yêu cầu chia sẻ cùng điều kiện cho bản phái sinh. Trong LacViet-MT có 16.071 dòng CC BY-SA 4.0, 13.805 dòng CC BY-NC 4.0, 402 dòng CC BY-NC-SA 2.5 và 94 dòng LicenseRef-OHCHR-UDHR có điều kiện phân phối chưa rõ. Các số liệu trong tài liệu gốc mô tả nguồn trước khi lọc.

## Mô hình

Nhóm tinh chỉnh [Google ByT5-small](https://huggingface.co/google/byt5-small) từ bản `68377bdc18a2ffec8a0533fef03b1c513a4dd49d`, theo [Apache 2.0](BARTBahnar-main/LICENSE). Trọng số đã thay đổi qua 7.500 bước huấn luyện với dữ liệu chính và bổ sung ví dụ dịch ngược Ba Na của BARTBahnar từ Wikipedia tiếng Việt. Tệp train kèm theo chỉ gồm phần chính. Xem [manifest](../../models/ViEnThenic-ByT5-small/trace.json) để biết cấu hình và lượt lấy mẫu. Giấy phép mô hình nền không thay thế điều kiện dữ liệu.

[GemmaX2](https://huggingface.co/xiaomi-research/GemmaX2-28-2B-v0.1) có điều khoản riêng. Nếu dùng bản tải từ nguồn, giữ LICENSE và NOTICE kèm theo.
