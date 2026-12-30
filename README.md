# ViEnThenic · Phase 6.1

[Hướng dẫn tích hợp Python](vienthenic/README.md) · [Mã ngôn ngữ](vienthenic/languages.json) · [Nguồn dữ liệu](vienthenic/sources/README.md)

Dịch Anh ↔ Việt qua GemmaX2 của ứng dụng, Việt ↔ ngôn ngữ dân tộc qua [ByT5-small bước 7.500](models/ViEnThenic-ByT5-small/) và [từ điển SQLite](data/vienthenic.sqlite3). Từ điển chứa 107.878 cặp từ [tập train v3](data/raw/trace_ethnic_v3/v3_train.parquet).

**35 mã có thể nhận yêu cầu xử lý câu.** 24 mã có dữ liệu câu. Với 11 mã còn lại, ứng dụng nhận gợi ý từ điển kèm những phần chưa dịch. Bản nháp zero-shot cần người duyệt. Chỉ dùng trường `output` khi trạng thái là `translated`.

## Kiểm tra bản bàn giao

Từ gốc bản clone của nhánh `branch-ViEnthenic`, dùng Python 3.11 và Git LFS. Các lệnh sau không tải mô hình vào bộ nhớ GPU.

```sh
git lfs pull
git lfs fsck
python -m vienthenic.assets --verify
python -m unittest discover -s tests -p test_vienthenic.py
```

## Bố cục

| Thư mục | Nội dung |
|---|---|
| [vienthenic](vienthenic/) | API, định tuyến, từ điển và cấu hình mô hình |
| [models](models/) và [data](data/) | Trọng số, tokenizer, SQLite, Parquet |
| [tests](tests/) | Kiểm thử không chạy suy luận |
| [experiments/en_vi](experiments/en_vi/) | Thực nghiệm Anh–Việt E1–E5 và demo cũ. Chạy lệnh cũ sau khi chuyển vào thư mục này. |

Với bản clone cũ, dữ liệu tải thêm của E1–E5 có thể còn ở thư mục gốc. Kiểm tra và trỏ lại đường dẫn cục bộ trước khi tái lập các thực nghiệm. Không cần chạy demo hay huấn luyện lại để tích hợp ViEnThenic.
