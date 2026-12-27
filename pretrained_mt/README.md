# Dịch máy Anh–Việt với model có sẵn (GemmaX2, Hunyuan-MT)

Phần dùng chung và E1/E2 trong roadmap. Chạy mọi lệnh từ thư mục này.

Hai chiều: `en-vi` và `vi-en`. Cả nhóm dùng chung test set và cách chấm trong thư mục này.

## Cài đặt (Windows, GPU NVIDIA)

```powershell
uv venv --python 3.12 .venv-btl
uv pip install --python .venv-btl/Scripts/python.exe --index-strategy unsafe-best-match -r requirements.txt
```

Tải model vào `models/` (GemmaX2 ~6,4GB, COMET ~2,3GB):

```powershell
.venv-btl/Scripts/hf.exe download xiaomi-research/GemmaX2-28-2B-v0.1 --local-dir models/GemmaX2-28-2B-v0.1
```

```powershell
.venv-btl/Scripts/hf.exe download Unbabel/wmt22-comet-da --local-dir models/wmt22-comet-da
```

Hunyuan-MT-7B (~16GB, chỉ cần nếu chạy lại phần này):

```powershell
.venv-btl/Scripts/hf.exe download tencent/Hunyuan-MT-7B --local-dir models/Hunyuan-MT-7B
```

Phiên bản chính xác đã chạy được: `requirements.lock.txt` (để đối chiếu).

## Kết quả E1 (FLORES-200 devtest, 1.012 câu)

| Chiều | Model | spBLEU | chrF++ | COMET |
|---|---|---:|---:|---:|
| en-vi | GemmaX2-28-2B (bf16) | 44,56 | 60,76 | 89,45 |
| en-vi | Hunyuan-MT-7B (4-bit NF4) | 33,20 | 55,65 | 89,78 |
| vi-en | GemmaX2-28-2B (bf16) | 42,07 | 61,48 | 87,80 |
| vi-en | Hunyuan-MT-7B (4-bit NF4) | 32,17 | 57,48 | 87,20 |

- Greedy, batch 32, RTX 5060 Laptop 8GB. VRAM đỉnh khoảng 5,5GB cho cả hai. Số liệu: `results/e1_flores.csv`.
- Hunyuan chạy 4-bit do giới hạn VRAM và không dùng sampling như model card khuyến nghị, nên so sánh chưa hoàn toàn ngang bằng.
- Bản dịch của Hunyuan dài hơn đáp án khoảng 13% và diễn đạt tự do hơn, nên spBLEU thấp dù COMET gần bằng GemmaX2.
- Tốc độ trong `.meta.json` không dùng được cho E4: xung GPU dao động mạnh giữa các lần chạy.
- Chưa chạy: test phụ OPUS, `--adapter`.

## Dữ liệu

Repo **không chứa câu dữ liệu** vì OPUS-100 không ghi rõ giấy phép (metadata trên Hugging Face là `unknown`). Mỗi người tự tạo, khoảng 85MB tải về:

```powershell
.venv-btl/Scripts/python.exe download_data.py
```

```powershell
.venv-btl/Scripts/python.exe prepare_data.py
```

Sau đó chạy `git diff data/stats.json`: không có khác biệt nghĩa là dữ liệu giống hệt bản của nhóm (file có SHA-256 từng tập).

| File | Số cặp | Dùng để |
|---|---|---|
| `test.flores.jsonl` | 1.012 | **Test chính** (FLORES-200 devtest) |
| `test.opus.jsonl` | 2.000 | Test phụ (OPUS-100 test, giữ nguyên bản gốc) |
| `dev.flores.jsonl` | 997 | Chọn prompt/cấu hình, không báo cáo làm kết quả cuối |
| `train.jsonl` | 20.000 | Train, đã trộn: lấy N dòng đầu nếu cần ít hơn |
| `val.jsonl` | 821 | Chọn checkpoint |
| `sft.train.jsonl`, `sft.val.jsonl` | 40.000 / 1.642 mẫu | Như trên, đủ hai chiều, theo prompt GemmaX2 |

Mỗi dòng có `id`, `en`, `vi`. Riêng file `sft.*` có `prompt`, `completion`, `direction`.

- Chia tập theo cặp câu trước, đảo chiều sau. Không cặp train/val nào có câu Anh hoặc câu Việt trùng với test (so sau khi bỏ hoa/thường và dấu câu).
- OPUS-100 en-vi phần lớn là phụ đề phim. Bộ lọc theo luật (độ dài, ngôn ngữ, chữ số, số câu) **không bắt được hết cặp lệch nghĩa**; test OPUS cũng nhiễu, nên kết luận chính dựa trên FLORES.
- Thống kê lọc: `data/stats.json`.

## Dịch

```powershell
.venv-btl/Scripts/python.exe translate.py --model gemmax2-2b --direction en-vi --test data/test.flores.jsonl
```

Đổi `--direction vi-en` cho chiều ngược lại. Với GPU 8GB, chạy Hunyuan bằng `--model hunyuan-7b --load-in-4bit --batch-size 32`. Tuỳ chọn hay dùng: `--limit 20`, `--batch-size`, `--load-in-4bit`, `--adapter`, `--attn`.
Kết quả vào `outputs/*.jsonl`, kèm `.meta.json` ghi cấu hình, tốc độ, VRAM.

- Mặc định greedy để tái lập được. Model card Hunyuan-MT khuyến nghị sampling, cần ghi khác biệt này trong báo cáo.
- GemmaX2 (kiến trúc Gemma 2) mặc định `--attn eager`: `sdpa` bỏ qua attention logit softcapping, nên đầu ra có thể khác. **TV2 cần lưu ý khi so sánh attention.**

## Chấm điểm

```powershell
.venv-btl/Scripts/python.exe evaluate.py outputs/*.jsonl
```

spBLEU (sacreBLEU, tokenizer `flores200`, cùng cấu hình với `mt/`), chrF++ (`word_order=2`), COMET (`wmt22-comet-da`, nhân 100). Bảng tổng hợp: `results/metrics.csv`.
Không so điểm giữa hai chiều với nhau vì khác ngôn ngữ đích.

**TV3:** muốn dùng chung `evaluate.py`, ghi đầu ra dạng JSONL với các trường `id`, `direction`, `src`, `ref`, `hyp`.
