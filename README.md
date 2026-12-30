# ViEnThenic · Dịch đa ngôn ngữ qua tiếng Việt

[Hướng dẫn tích hợp](vienthenic/README.md) · [Dataset v3](data/raw/trace_ethnic_v3/) · [Input Kaggle](data/kaggle/vienthenic-v3-kaggle-input.zip) · [Notebook T4](notebooks/t4/vienthenic-v3-byt5-small-t4.ipynb) · [Checkpoint 7.500](models/ViEnThenic-ByT5-small/) · [Nguồn và điều kiện sử dụng](vienthenic/sources/README.md)

ViEnThenic là dự án môn Xử lý ngôn ngữ tự nhiên về dịch giữa tiếng Anh, tiếng Việt và **35 mã ngôn ngữ dân tộc**. Hệ thống dùng tiếng Việt làm ngôn ngữ trung gian và trả kèm bằng chứng từ điển để người dùng kiểm tra bản dịch.

**Phạm vi của bản 6.1** · Cả 35 mã đều có dữ liệu tra cứu. Có 24 mã có câu trong tập train, trong đó 12 mã chỉ có từ 1 đến 6 cặp câu. Với 11 mã còn lại, hệ thống mặc định dừng ở gợi ý từ điển. Kết quả đánh giá chính chỉ bao phủ 8 chiều dịch của 4 ngôn ngữ.

| Mục tiêu | Bắt đầu từ đâu |
|---|---|
| Tra cứu dữ liệu và tích hợp vào ứng dụng | [Cài đặt và kiểm tra](#1-cài-đặt-và-kiểm-tra) |
| Chọn đường dịch và xử lý kết quả | [Kiến trúc và API](#2-kiến-trúc-và-api) |
| Phân tích, lọc hoặc chia tập dữ liệu | [Dataset v3](#3-dataset-v3) |
| Tái lập phiên huấn luyện | [Huấn luyện trên Kaggle](#4-huấn-luyện-trên-kaggle) |
| Đọc điểm số và hạn chế | [Kết quả và giới hạn](#5-kết-quả-và-giới-hạn) |

## 1. Cài đặt và kiểm tra

Dùng Python 3.11 và [Git LFS](https://git-lfs.com/). Nhánh bàn giao là `branch-ViEnthenic`. Các lệnh bên dưới tải trọng số ByT5-small và từ điển SQLite, xác minh tệp và kiểm thử logic bằng hàm giả lập. Không cần PyTorch hay GPU ở bước này.

```sh
git lfs install
git clone --single-branch --branch branch-ViEnthenic https://github.com/kreitab2812/TRACEViEnThnic.git ViEnThenic
cd ViEnThenic
git lfs pull
git lfs fsck
python -m vienthenic.assets --verify
python -m unittest discover -s tests -p test_vienthenic.py
```

Kết quả xác minh mong đợi là `OK · ViEnThenic ByT5-small · bước 7500 · 35 mã · 107878 cặp`. Nếu tệp trọng số chỉ khoảng 135 byte, hãy kiểm tra Git LFS và chạy lại `git lfs pull`. Với Bash, có thể dùng [check.sh](check.sh) để kiểm tra thêm cú pháp các script E1–E5.

### Tra cứu thử ngay trên máy

```python
from vienthenic import ViEnThenic

service = ViEnThenic()
print(service.plan("en", "muong"))  # ['en', 'vi', 'muong']
page = service.lookup("muong", "nước", reverse=True, task="word")
print([x["meaning"] for x in page["items"] if x["rank"] == 0])  # ['nác']

result = service.translate("Rooml seuc banz laail, xyz!", "giay", "vi")
hint = result["hints"][0]
print(result["status"], hint["coverage"], hint["unknown"])
# suggestions 0.8 ['xyz']
```

## 2. Kiến trúc và API

```mermaid
flowchart LR
    EN[Tiếng Anh] <-->|GemmaX2| VI[Tiếng Việt]
    VI <-->|ByT5-small| X[24 mã có câu train]
    VI <-->|Tra từ và cụm| Y[11 mã thiếu câu train]
    DB[(SQLite)] --> X
    DB --> Y
    Y --> Z[Người dùng duyệt bản nháp]
```

Mỗi chặng có một đầu là tiếng Việt. Ví dụ, Anh → Mường đi qua Anh → Việt → Mường. Khi hai đầu đều là ngôn ngữ dân tộc, cả hai chặng đều dùng phần xử lý Việt ↔ dân tộc. Với 37 mã, bộ định tuyến có 1.332 đường đi có hướng giữa hai mã khác nhau. Một đường đi có thể dừng để chờ người dùng duyệt.

| Thành phần | Trách nhiệm |
|---|---|
| [Bộ định tuyến](vienthenic/router.py) | Kiểm tra tác vụ, chọn chặng, nhận câu trung gian đã sửa và dừng khi có lỗi |
| [Mô hình](vienthenic/runtime.py) | Dùng GemmaX2 cho Anh ↔ Việt và ByT5-small cho chặng có ngôn ngữ dân tộc |
| [Từ điển](vienthenic/dictionary.py) và [phân đoạn](vienthenic/hybrid.py) | Tra hai chiều, ưu tiên đoạn khớp dài nhất, giữ nguồn và liệt kê phần chưa khớp |
| [Danh mục](vienthenic/languages.json) | Công bố tên, mã và số mẫu theo từng nhiệm vụ để ứng dụng chọn chức năng phù hợp |

### Tích hợp vào dịch vụ của nhóm

Mặc định tắt suy luận. Trên máy NVIDIA của bên tích hợp, xem [thư viện GPU](vienthenic/requirements-gpu.txt) và [hướng dẫn nạp mô hình](vienthenic/README.md). Có thể truyền hàm đồng bộ `en_vi(text, src, dst) -> str` của hệ thống đang có vào `ViEnThenic(enable_gpu=True, en_vi=...)`. Nếu chưa có GemmaX2, tải riêng theo [phiên bản đã ghim](vienthenic/gemmax2.json). Repo chứa trọng số ByT5 đã tinh chỉnh. Trọng số GemmaX2 được cung cấp riêng bởi tác giả.

| `status` | Ứng dụng nên làm gì |
|---|---|
| `translated` | Hiển thị `output`, cho phép kiểm tra `pivot` và các chặng trong `steps` |
| `suggestions` | Hiển thị `hints`, các nghĩa khả dĩ và `unknown`. Giữ `output=None` |
| `review` | Hiển thị `warnings` và `candidate` nếu có, chờ người dùng kiểm tra |

`coverage` đo tỷ lệ đơn vị văn bản khớp từ hoặc cụm. Không dùng giá trị này làm điểm chính xác bản dịch. Bật `zero_shot=True` để thử sinh nháp cho 11 mã thiếu câu trên máy đã cấu hình GPU. Bản nháp không được tự chuyển sang chặng tiếp. Người dùng có thể duyệt tiếng Việt và gọi lại với `pivot=approved_vi`.

## 3. Dataset v3

Bản `trace-v3-35` có **407.224 ID duy nhất** từ ba nguồn. Mỗi ID có một vai trò trong v3. Bảng tổng, chỉ mục và các tệp con cùng mô tả những ID này. Không cộng số dòng của các tệp hoặc ghép tất cả rồi dùng để train.

| Tệp | Số dòng | Mục đích |
|---|---:|---|
| [TRACE_Ethnic_v3.parquet](data/raw/trace_ethnic_v3/TRACE_Ethnic_v3.parquet) | 407.224 | Bảng tổng, gồm văn bản, xuất xứ, giấy phép, cờ chất lượng, vai trò và tác vụ v3 |
| [v3_index.parquet](data/raw/trace_ethnic_v3/v3_index.parquet) | 407.224 | Tra theo ID, ngôn ngữ, tác vụ, vai trò và lý do phân loại |
| [v3_train.parquet](data/raw/trace_ethnic_v3/v3_train.parquet) | 107.878 | Tập chính dùng để huấn luyện và tạo từ điển |
| [v3_synthetic.parquet](data/raw/trace_ethnic_v3/v3_synthetic.parquet) | 261.622 | Kho dữ liệu dịch ngược Ba Na, được lấy mẫu bổ sung theo lịch B6 |
| [v3_extra_validation.parquet](data/raw/trace_ethnic_v3/v3_extra_validation.parquet) | 1.283 | Đánh giá mở rộng trên validation |
| [v3_extra_test.parquet](data/raw/trace_ethnic_v3/v3_extra_test.parquet) | 1.121 | Đánh giá mở rộng sau khi chốt mô hình |
| [trace_v3.json](data/raw/trace_ethnic_v3/trace_v3.json) | — | Phiên bản, SHA-256, số dòng, danh sách mã chia lại và thống kê từng ngôn ngữ |

Ba nhóm còn lại trong bảng tổng gồm **5.056** dòng `validation`, **5.258** dòng `test` và **25.006** dòng `review`. Hai nhóm đầu giữ vai trò đánh giá lõi từ v2. Nhóm cuối dành cho rà soát và nằm ngoài tập huấn luyện.

### Cách chọn dữ liệu đúng

- Dùng `v3_role` ở bảng tổng hoặc `role` ở chỉ mục. Cột `split` có thể phản ánh cách chia cũ vì 26 mã được chia lại. Đối chiếu bằng `id` trước khi so sánh với baseline v2.
- Dùng `v3_train.parquet` khi cần chính xác văn bản đã xử lý cho train. Có 63.028 cặp câu, 35.218 mục từ, 9.461 cụm từ và 171 mục giải nghĩa. Ví dụ, Mường có 957 cặp chính, trong đó có 38 câu.
- Học hai chiều cho `sentence`, `phrase`, `word`. Chỉ học chiều về tiếng Việt cho `gloss` và dữ liệu tổng hợp. Không đưa validation, test hay review vào từ điển.

Ví dụ kiểm tra phân bố với PyArrow, chỉ đọc ba cột cần thiết.

```python
from pathlib import Path
import pyarrow.parquet as pq

root = Path("data/raw/trace_ethnic_v3")
rows = pq.read_table(root / "TRACE_Ethnic_v3.parquet",
                     columns=["id", "language", "v3_role"])
print(rows.group_by("v3_role").aggregate([("id", "count")]))
print(rows.group_by("language").aggregate([("id", "count")]))
```

## 4. Huấn luyện trên Kaggle

Để huấn luyện lại ByT5-small, dùng hai tệp sau từ cùng một bản clone của nhánh `branch-ViEnthenic`. Nếu chỉ cần chạy checkpoint 7.500, xem mục 1 và 2.

| Tệp | Thao tác trên Kaggle |
|---|---|
| [vienthenic-v3-kaggle-input.zip](data/kaggle/vienthenic-v3-kaggle-input.zip) | Tạo **Dataset** riêng tư, tải nguyên tệp ZIP lên |
| [vienthenic-v3-byt5-small-t4.ipynb](notebooks/t4/vienthenic-v3-byt5-small-t4.ipynb) | Tạo **Notebook**, chọn **Import Notebook** và nhập tệp này |

Gói ZIP chứa đầy đủ dữ liệu đầu vào của phiên B6, bao gồm baseline v2 để đối chiếu và đánh giá lõi. Notebook vẫn cần Internet để lấy thư viện và mô hình nền. Hai tệp này được lưu trực tiếp trong Git. Khi chỉ cần huấn luyện, có thể bỏ qua tải trọng số và SQLite bằng lệnh sau trên Bash.

```sh
GIT_LFS_SKIP_SMUDGE=1 git clone --single-branch --branch branch-ViEnthenic https://github.com/kreitab2812/TRACEViEnThnic.git ViEnThenic
cd ViEnThenic
python -c "import hashlib,pathlib; print(hashlib.sha256(pathlib.Path('data/kaggle/vienthenic-v3-kaggle-input.zip').read_bytes()).hexdigest())"
```

SHA-256 của ZIP gốc là `6f685c67229ad85b0d7b69f8eb3120164055f371e17caa0866808310e28a8fb5`. Để dùng chức năng dịch cục bộ sau này, chạy `git lfs pull` rồi làm theo mục 1.

### Chuẩn bị đầu vào và chạy

1. Gắn **một** Dataset qua **Add Input**. Notebook nhận ZIP tên mới, tên cũ `TRACE_T4_v3_PRIVATE.zip` hoặc bộ dữ liệu đã giải nén. Nếu đã có Dataset cũ đúng phiên bản, có thể dùng lại. Không gắn thêm các tệp Parquet rời từ thư mục `data/raw/`.
2. Chọn **GPU T4 ×2** và bật Internet. Kiểm tra hạn mức phiên trước khi chạy. Ngân sách mềm mặc định là 680 phút.
3. Chọn **Save Version → Save & Run All**. Notebook kiểm tra manifest và SHA-256, chạy thử 3 bước, huấn luyện rồi chọn ứng viên bằng validation. Thư mục `development/` chứa 7 tệp. Hai bảng trong `reserved_test/` chỉ được đưa vào thư mục làm việc sau khi khóa lựa chọn.
4. Kiểm tra `STATUS.json`. Nếu trạng thái là `PAUSED`, giữ toàn bộ Output, gắn đúng một Output cũ cùng dữ liệu gốc rồi chạy lại với cùng cấu hình. Khi `COMPLETE`, đối chiếu `decision_t4.json`, `final_t4.json` và `TRACE_B6_candidate.zip`.

Giữ nguyên các tên tệp nội bộ, bao gồm `trace_v2.json` và `trace_v3.json`, để đối chiếu với phiên T4 Final R2. Xem `SOURCES.md` và `licenses/` trong ZIP trước khi sử dụng hoặc chia sẻ dữ liệu.

| Tham số | Cấu hình của phiên B6 |
|---|---|
| Mô hình nền | [google/byt5-small](https://huggingface.co/google/byt5-small) |
| Seed, bước và batch toàn cục | 42, 8.000 bước, 32 lượt mỗi bước |
| Lịch lấy mẫu | 256.000 lượt, gồm 32.000 lượt tổng hợp. Một cặp có thể được lấy nhiều lần |
| Tốc độ học ban đầu | 0,0003 |
| Chọn checkpoint | Mỗi 500 bước, chấm 320 lượt validation cố định. Chọn macro chrF++ cao nhất trong các checkpoint đủ 35 mã |
| Bản bàn giao | [Bước 7.500](models/ViEnThenic-ByT5-small/trace.json), tương ứng 240.000 lượt đã học |

## 5. Kết quả và giới hạn

Kết quả lưu từ phiên Kaggle B6, đo **trực tiếp giữa tiếng Việt và bốn ngôn ngữ lõi**. Cột số cặp tính theo một chiều. Mỗi cặp được chấm cả hai chiều.

| Ngôn ngữ X | Cặp test | chrF++ X → Việt | chrF++ Việt → X |
|---|---:|---:|---:|
| Ba Na | 1.905 | 15,92 | 10,77 |
| Ê Đê | 643 | 22,37 | 18,56 |
| Hrê | 1.688 | 22,41 | 21,05 |
| K’Ho | 1.022 | 24,96 | 19,85 |

Trung bình không trọng số của tám chiều là **19,49 chrF++**. Trong 10.516 lượt dịch, 4.379 lượt (41,64%) chạm giới hạn sinh hoặc lặp liên tiếp một cụm 2–12 từ ít nhất ba lần. Chỉ báo này giúp chọn mẫu cần đọc lại. Nó không đo đầy đủ lỗi nghĩa.

Các số liệu trên chưa đánh giá đường dịch qua tiếng Anh, chế độ zero-shot, hiệu quả thử lại của bộ định tuyến hoặc chất lượng cho cả 35 mã. Cần người thông thạo từng ngôn ngữ kiểm tra trước khi dùng bản dịch quan trọng.

## 6. Nguồn và tổ chức repo

Bảng tổng gồm 36.511 dòng LacViet-MT, 10.027 dòng ViKhoMT và 360.686 dòng BARTBahnar. Phạm vi dự án là nghiên cứu, giáo dục phi thương mại. Giữ thông tin ghi công và kiểm tra `license_spdx` cùng `source_url` theo từng dòng. Quyền phân phối lại một số văn bản chưa được xác minh. Xem [điều kiện và ghi công theo nguồn](vienthenic/sources/README.md).

| Đường dẫn | Nội dung |
|---|---|
| [vienthenic/](vienthenic/) | API Python, bộ định tuyến, từ điển, mã tải và kiểm tra mô hình |
| [models/](models/) | Trọng số, tokenizer, cấu hình và lịch sử lấy mẫu của checkpoint |
| [data/](data/) | Dataset v3, [Input Kaggle](data/kaggle/vienthenic-v3-kaggle-input.zip) và [từ điển SQLite](data/vienthenic.sqlite3) |
| [notebooks/t4/](notebooks/t4/) | Notebook huấn luyện và đánh giá cuối |
| [tests/](tests/) | Kiểm thử logic, dữ liệu và định tuyến bằng hàm giả lập |
| [experiments/en_vi/](experiments/en_vi/) | Các thực nghiệm Anh–Việt E1–E5 và demo cũ. Chuyển vào thư mục này trước khi chạy các lệnh cũ |

`Archive/` chỉ lưu ở máy nhóm. Bản clone đã có dữ liệu cần thiết cho cả tích hợp và huấn luyện lại trên Kaggle.
