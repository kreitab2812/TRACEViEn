# Tích hợp ViEnThenic vào hệ thống dịch

Module Python chạy cục bộ. Dùng GemmaX2 cho Anh ↔ Việt và ByT5-small bước 7.500 cho Việt ↔ ngôn ngữ dân tộc. Khi hai đầu đều khác tiếng Việt, bộ định tuyến trả cả câu trung gian tiếng Việt. Ứng dụng có thể sửa câu này và chỉ gọi lại chặng sau.

## 1. Lấy mã, trọng số và dữ liệu

Cài [Git LFS](https://git-lfs.com/) và Python 3.11. Dùng thư mục mới để tránh đè lên mô hình đang có. Chạy từ gốc bản clone.

```sh
git lfs install
git clone --single-branch --branch branch-ViEnthenic https://github.com/kreitab2812/TRACEViEnThnic.git ViEnThenic
cd ViEnThenic
git lfs pull
git lfs fsck
python -m vienthenic.assets --verify
python -m unittest discover -s tests -p test_vienthenic.py
```

Kết quả xác minh mong đợi là `OK · ViEnThenic ByT5-small · bước 7500 · 35 mã · 107878 cặp`. Các bước này chỉ kiểm tra tệp, SQLite và logic bằng hàm giả lập. Tránh dùng Download ZIP vì có thể chỉ nhận tệp trỏ LFS.

| Thành phần | Đường dẫn |
|---|---|
| Checkpoint, tokenizer và cấu hình | [models/ViEnThenic-ByT5-small](../models/ViEnThenic-ByT5-small/) |
| Từ điển chỉ đọc | [data/vienthenic.sqlite3](../data/vienthenic.sqlite3) |
| Dữ liệu chính xác dùng để lập từ điển | [v3_train.parquet](../data/raw/trace_ethnic_v3/v3_train.parquet) |
| Mã, tên và số mẫu theo tác vụ | [languages.json](languages.json) |
| Nguồn, ghi công và giới hạn sử dụng | [sources](sources/README.md) |

Giữ nguyên cây thư mục. Khi tách mã khỏi dữ liệu, đặt biến môi trường `VIENTHENIC_HOME` trỏ tới thư mục chứa cả `models/` và `data/` trước khi import. Thêm thư mục cha của `vienthenic/` vào đường dẫn import của ứng dụng. Muốn tạo lại SQLite từ Parquet, cài `pyarrow==21.0.0` và chạy `python -m vienthenic.dictionary`. Lệnh này thay thế SQLite sau khi xác minh bản mới.

## 2. Kiểm tra kết nối với ứng dụng

```python
from vienthenic import ViEnThenic

service = ViEnThenic()
print(service.status()["languages"]["muong"])
print(service.plan("en", "muong"))  # ['en', 'vi', 'muong']
page = service.lookup("muong", "nước", reverse=True, task="word")
print([x["meaning"] for x in page["items"] if x["rank"] == 0])  # co "nác"
```

Tra cứu mặc định từ tiếng dân tộc về tiếng Việt. Đặt `reverse=True` cho chiều ngược lại. Mỗi trang tối đa 15 mục. Nếu `more` là true, lần kế tiếp dùng `offset=page["offset"] + page["page"]`. Mỗi mục có `id, task, term, meaning, dataset, license, rank`. Hạng 0 khớp toàn bộ, 1 khớp đầu chuỗi, 2 khớp chuỗi con. Mục `sentence` là ví dụ song ngữ.

## 3. Xử lý câu cho 35 mã

`plan` trả đường đi cho 1.332 cặp có hướng giữa 37 mã khác nhau, kể cả `vi` và `en`. Đường đi có thể cần người dùng duyệt. Ứng dụng chỉ nên hiển thị bản dịch hoàn chỉnh khi `status == "translated"`.

| Trạng thái | Cách xử lý |
|---|---|
| `translated` | Dùng `output` và cho phép kiểm tra `pivot` nếu có. |
| `suggestions` | Hiển thị `hints` của từng chặng cùng với `warnings`. Không ghép nghĩa các từ thành một câu dịch. |
| `review` | Xem `warnings`, các gợi ý còn dùng được và bản nháp `candidate` nếu có. Chờ người dùng kiểm tra. |

Ví dụ chạy được ngay khi có SQLite, không cần cài PyTorch.

```python
from vienthenic import ViEnThenic

service = ViEnThenic()
r = service.translate("Rooml seuc banz laail, xyz!", "giay", "vi")
h = r["hints"][0]
assert r["status"] == "suggestions" and r["output"] is None
assert h["coverage"] == 0.8 and h["unknown"] == ["xyz"]
print(h["segments"][0]["options"][0]["meaning"])  # Tích tiểu thành đại
```

- `status()["sentence_trained"]` liệt kê 24 mã có câu trong train. Khi bật GPU, hệ thống gọi ByT5 và gửi kèm bằng chứng từ điển. Khi chưa bật GPU, chặng Việt ↔ dân tộc vẫn có thể trả gợi ý. Chặng Anh ↔ Việt cần GemmaX2 hoặc hàm dịch của ứng dụng.
- `status()["dictionary_first"]` liệt kê 11 mã thiếu câu gồm `choro, chut, giay, gie_trieng, hmong_do, khang, ma, ma_lieng, san_chay, thai_trang, tho`. Mặc định chặng này dừng ở từ điển. Nếu đi từ tiếng Anh, dịch sang tiếng Việt trước rồi tra tiếng Việt. Nếu đi vào tiếng Anh, cần duyệt và truyền lại `pivot` tiếng Việt trước khi gọi GemmaX2.
- `hints` có một phần tử cho mỗi chặng đã tra. `examples` chứa câu khớp toàn bộ trong tập train. Với từ và cụm, hệ thống duyệt từ trái sang phải, chọn đoạn dài nhất khớp từ điển và trả tối đa 5 nghĩa khác nhau. `start` và `end` là chỉ số Python trên chuỗi NFC đã chuẩn hóa `h["text"]`, không gồm vị trí kết thúc. Không đảo ngược mục giải nghĩa.
- `coverage = matched / total` là tỉ lệ đơn vị văn bản khớp từ hoặc cụm, chưa tính câu ví dụ. Dấu câu không tính vào mẫu số. Chữ viết không phân tách bằng khoảng trắng có thể bị tách chưa tốt. Tỉ lệ này không đo độ chính xác bản dịch.
- `zero_shot=True` chỉ bật khi gọi `translate` trên máy đã cấu hình GPU. Với 11 mã thiếu câu, ByT5 thử sinh bản nháp nếu đã học từ theo chiều đó. Dù qua kiểm tra, bản nháp chỉ nằm ở `candidate`, trạng thái vẫn là `review`, `output` vẫn là `None`. Không tự động dùng bản nháp làm câu trung gian. Ví dụ sau khi người dùng duyệt tiếng Việt, gọi lại `service.translate(text, "giay", "en", pivot=approved_vi)`.
- Muốn dùng chính sách cũ, truyền `hybrid=False` cho cả `plan` và `translate`. Các tác vụ `word`, `phrase`, `gloss` vẫn kiểm tra dữ liệu huấn luyện như trước.

## 4. Bật dịch trên máy NVIDIA của bên tích hợp

Dùng môi trường Python riêng. [requirements-gpu.txt](requirements-gpu.txt) theo phiên bản CUDA 12.8 của dự án. Nếu máy đã có PyTorch CUDA tương thích, giữ bản đang dùng và cài các thư viện còn lại.

```sh
python -m pip install -r vienthenic/requirements-gpu.txt
```

**Đã có GemmaX2** — Truyền hàm đồng bộ `en_vi(text, src, dst) -> str`. Hàm nhận `en` và `vi` theo đúng chiều và chỉ trả phần dịch. Nếu hệ thống có hàm nhận `(text, direction)`, có thể dùng như sau.

```python
from vienthenic import ViEnThenic

def integrate(translate_gemma):
    return ViEnThenic(
        enable_gpu=True,
        en_vi=lambda text, src, dst: translate_gemma(text, f"{src}-{dst}"),
    )
```

**Chưa có GemmaX2** — Trọng số GemmaX2 lấy riêng từ [nguồn của Xiaomi](https://huggingface.co/xiaomi-research/GemmaX2-28-2B-v0.1) theo [bản cố định](gemmax2.json). Xem điều khoản nguồn trước khi tải. Chạy hai lệnh sau trên máy tích hợp có curl, rồi dùng `service = ViEnThenic(enable_gpu=True)`.

```sh
python -m vienthenic.assets --gemma
python -m vienthenic.assets --verify-gemma
```

**Gọi dịch** — Dùng chung một instance cho mỗi tiến trình. Chỉ gọi đoạn dưới sau khi đã cấu hình một trong hai cách trên.

```python
from vienthenic.router import Unavailable

def translate_for_app(service, text, src, dst, pivot=None):
    try:
        result = service.translate(text, src, dst, task="sentence", pivot=pivot)
    except ValueError as error:
        return {"status": "invalid", "message": str(error)}
    except Unavailable as error:
        return {"status": "unavailable", "message": str(error)}
    return result
```

- Với `status="translated"`, đọc `output`. Trường `route`, `pivot` và `steps` mô tả đường dịch và số lần thử ở từng chặng. Để sửa câu trung gian, gọi lại cùng tham số với `pivot="câu tiếng Việt đã sửa"`.
- Với `status="review"`, `output` là `None`. Hiển thị `warnings` và cho phép sửa đầu vào. Hệ thống dừng nếu sinh rỗng, lặp liên tiếp, đổi chữ số, lỗi ký tự hoặc thiếu dấu kết thúc. ByT5 thử lại tối đa một lần với beam 3. Bộ lọc có thể bỏ sót lỗi nghĩa hoặc chặn câu đúng.
- Mặc định tắt dịch. Khi bật, mô hình nội bộ chỉ nạp lúc cần trên CUDA 0. Mỗi instance tuần tự hóa các yêu cầu và giữ tối đa một mô hình do nó quản lý. Việc chuyển mô hình có thể tăng độ trễ. Với GemmaX2 do ứng dụng quản lý, ứng dụng tự quản lý VRAM và vòng đời của nó. Gọi `service.close()` khi dừng tiến trình.
- Đầu vào tối đa 1.500 ký tự. ByT5 giới hạn 512 token tính cả tiền tố, nên câu nhiều dấu có thể chạm giới hạn sớm. Tách câu theo ngữ nghĩa trước khi gửi. Lỗi thiết bị hoặc lỗi trong hàm bên ngoài được chuyển cho ứng dụng xử lý.

## Phạm vi chất lượng

35 mã đều tra cứu được. Có dữ liệu câu cho 24 mã, từ cho 33, cụm từ cho 26 và giải nghĩa cho 19. Dùng `plan(src, dst, task)` để kiểm tra từng yêu cầu. Tiếng Anh chỉ nhận `sentence`. `gloss` chỉ đi vào tiếng Việt. Với từ và cụm từ, cả hai mã phải có dữ liệu cùng tác vụ. Nên ưu tiên tra cứu khi số mẫu ít.

Từ điển có 63.028 cặp câu, 35.218 mục từ, 9.461 cụm từ và 171 mục giải nghĩa. Mường có 957 cặp, trong đó 38 cặp câu. Tập này không gồm validation, test v3 hay các câu dịch ngược bổ sung.

Kết quả Kaggle lưu sẵn của ByT5 bước 7.500 đạt chrF++ trung bình 19,49 trên 8 chiều giữa tiếng Việt và Ba Na, Ê Đê, Hrê, K’Ho. Có 4.379 trong 10.516 lượt test lõi chạm giới hạn hoặc lặp cụm 2–12 từ ít nhất ba lần. Các số liệu này chưa đo chất lượng dịch qua hai chặng hoặc hiệu quả thử lại. Cần người đọc thạo ngôn ngữ kiểm tra bản dịch quan trọng.
