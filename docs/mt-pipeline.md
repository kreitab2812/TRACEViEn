# Dịch máy Anh–Việt (thư mục `mt/`)

Khung thí nghiệm theo gợi ý của anh Khôi: lấy mẫu MTet, train Transformer from scratch với kiến trúc vanilla và kiến trúc hiện đại hơn, rồi so với các mô hình có sẵn trên FLORES bằng spBLEU, chrF++ và COMET.

Máy cá nhân không có GPU chỉ đủ để chạy thử luồng. Train thật nên chạy trên Colab hoặc Kaggle bằng [`notebooks/MT_Kaggle_Colab.ipynb`](../notebooks/MT_Kaggle_Colab.ipynb): notebook clone nhánh chứa `mt/`, chạy ba bước dưới đây, tự chạy tiếp khi phiên bị ngắt và gom điểm của mọi hệ dịch vào một bảng.

## Cài đặt

```bash
python -m pip install -r requirements.txt -r requirements-mt.txt
python -m pip install "unbabel-comet>=2.2"   # chỉ cần khi chấm COMET
```

## 1. Chuẩn bị dữ liệu

```bash
python -m mt.prepare_data --out data_mt --n-train 500000
```

Lệnh này làm bốn việc:

- Đọc luồng [`phongmt184172/mtet`](https://huggingface.co/datasets/phongmt184172/mtet) (8,3 triệu dòng, hai chiều dịch trộn lẫn) và đưa mỗi dòng về một cặp `{"en": ..., "vi": ...}`. Chiều dịch được suy ra từ câu lệnh trong trường `prompt`.
- Lọc cặp rỗng, cặp hai vế giống nhau, câu dài hơn 100 từ, cặp lệch độ dài quá 3 lần, và cặp trùng lặp.
- Bỏ mọi cặp có một vế trùng với câu trong FLORES dev/devtest, để tập đánh giá không lọt vào train.
- Train một SentencePiece BPE 16.000 token dùng chung cho hai ngôn ngữ.

Kết quả nằm trong `data_mt/` (Git bỏ qua): `train.jsonl`, `valid.jsonl`, `spm.model`, `meta.json` và thư mục `flores/`. Tập valid lấy từ split `validation` của MTet.

Lấy mẫu dùng chế độ streaming có xáo trộn với seed cố định, nên mẫu đến từ một số shard đầu tiên sau khi xáo thứ tự shard chứ không trải đều trên cả 8,3 triệu dòng.

## 2. Huấn luyện

```bash
python -m mt.train --data data_mt --out runs/vanilla --arch vanilla --amp
python -m mt.train --data data_mt --out runs/modern  --arch modern  --amp
```

Một mô hình dịch cả hai chiều: câu nguồn được gắn thẻ `<2vi>` hoặc `<2en>` ở đầu để báo ngôn ngữ đích. Dùng `--direction en-vi` hoặc `vi-en` nếu chỉ muốn một chiều.

| Thành phần | `vanilla` | `modern` | Cờ để ablation |
|---|---|---|---|
| Vị trí chuẩn hóa | sau khối con | trước khối con | `--pre-norm` / `--no-pre-norm` |
| Lớp chuẩn hóa | LayerNorm | RMSNorm | `--norm` |
| Thông tin vị trí | sinusoidal cộng vào embedding | RoPE trong self-attention | `--pos` |
| Feed-forward | ReLU | SwiGLU | `--ffn` |

Hai cấu hình mặc định cùng cỡ base (d_model 512, 6+6 tầng) và cùng 52,3 triệu tham số với từ vựng 16.000, nên chênh lệch điểm không đến từ số tham số. Encoder sâu – decoder nông thử bằng `--enc-layers 10 --dec-layers 2` (48,1 triệu tham số).

Mặc định: AdamW (β = 0,9 / 0,98), learning rate đỉnh 7e-4, warmup 4.000 bước rồi giảm theo 1/√bước, label smoothing 0,1, batch 4.096 token, 100.000 bước. Mỗi `--eval-every` bước script tính loss trên valid, lưu `last.pt` và cập nhật `best.pt` nếu loss giảm. Phiên bị ngắt thì chạy lại đúng lệnh cũ kèm `--resume`.

`run.json` trong thư mục checkpoint ghi toàn bộ tham số dòng lệnh, cấu hình mô hình, số tham số và lịch sử valid loss.

## 3. Đánh giá

```bash
python -m mt.evaluate --system ckpt:runs/vanilla --direction en-vi --comet
python -m mt.evaluate --system ckpt:runs/modern  --direction en-vi --comet
python -m mt.evaluate --system envit5            --direction en-vi --comet
python -m mt.evaluate --system vinai             --direction en-vi --comet
python -m mt.evaluate --system hf-chat:<model id của Qwen> --direction en-vi --comet
```

Mỗi lệnh dịch FLORES-200 `devtest` (1.012 câu), chấm điểm và ghi `reports/mt/<hệ>.<chiều>.<split>.json` gồm điểm, chữ ký sacreBLEU và toàn bộ câu dịch. Đổi `--direction vi-en` cho chiều ngược lại. Dùng `--split dev` khi chọn cấu hình, chỉ báo cáo trên `devtest`.

| Độ đo | Cách tính |
|---|---|
| spBLEU | sacreBLEU với `tokenize="flores200"` |
| chrF++ | sacreBLEU `CHRF(word_order=2)` |
| COMET | [`Unbabel/wmt22-comet-da`](https://huggingface.co/Unbabel/wmt22-comet-da), nhân 100 |

Lưu ý về các hệ có sẵn:

- `vinai` cần `huggingface-cli login` và chấp nhận điều khoản trên trang mô hình. Đoạn gọi mô hình này viết theo trí nhớ về model card và chưa được chạy thử.
- `envit5` được train trên MTet và PhoMT, tức là cùng nguồn dữ liệu với mô hình của nhóm nhưng nhiều hơn hẳn.
- `hf-chat:<model id>` dịch zero-shot bằng một LLM hội thoại bất kỳ. Cần điền đúng tên mô hình Qwen muốn so.
- `copy` chép nguyên câu nguồn, dùng để kiểm tra luồng chấm.

## Tình trạng kiểm thử

- `python -m unittest discover -s tests` kiểm tra: nhận đúng chiều dịch từ sáu mẫu câu lệnh của MTet, gom batch không vượt ngân sách token, RoPE chỉ phụ thuộc khoảng cách, decoder không nhìn thấy token tương lai, thêm đệm không đổi kết quả, và mô hình nhỏ học thuộc bài chép rồi beam search sinh lại đúng.
- Đã chạy thử cả luồng trên CPU với 4.000 cặp câu và mô hình 0,3 triệu tham số trong 80 bước. Chưa có lần train thật nào, nên chưa có số liệu để báo cáo.

## Chưa làm

- Cách train ngoài autoregressive (ví dụ Mask-Predict/CMLM, Levenshtein Transformer). `mt/model.py` hiện chỉ có decoder nhân quả.
- Cải tiến attention ngoài RoPE.
- Cache key/value khi giải mã; beam search hiện chạy lại decoder trên cả tiền tố ở mỗi bước.
- Trung bình checkpoint, back-translation, nhiều seed.
