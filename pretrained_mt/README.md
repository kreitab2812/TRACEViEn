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
- Chưa chạy: test phụ OPUS.

## Kết quả E2: fine-tune GemmaX2 bằng LoRA trên MTet

Cùng cách dịch và chấm như E1 (bf16, greedy, batch 32). KTC 95% của E2 − E1: bootstrap theo cặp câu.

| Chiều | Chỉ số | E1 | E2 | KTC 95% của E2 − E1 |
|---|---|---:|---:|---|
| en-vi | spBLEU | **44,56** | 43,10 | [−1,92; −1,01] |
| en-vi | chrF++ | **60,76** | 59,77 | [−1,34; −0,66] |
| en-vi | COMET | **89,45** | 88,38 | [−1,30; −0,85] |
| vi-en | spBLEU | 42,07 | **42,67** | [+0,04; +1,18] |
| vi-en | chrF++ | 61,48 | **61,92** | [+0,08; +0,82] |
| vi-en | COMET | 87,80 | 87,82 | [−0,11; +0,16] |

- **Fine-tune không cải thiện model**: en-vi kém đi ở cả ba chỉ số; vi-en nhỉnh hơn chút về spBLEU/chrF++, COMET coi như hòa.
- Loss trên MTet validation giảm (1,095 → 1,034) nhưng loss trên FLORES dev tăng (0,775 → 0,797). Log: `results/e2_train_log.jsonl`, điểm: `results/e2_flores.csv`.
- Checkpoint được chấm là bước 250/2.500: loss FLORES dev thấp nhất trong các bước đã train (0,786), nhưng vẫn cao hơn model gốc.
- Mới chạy một seed và một cấu hình, nên chưa kết luận được cho mọi cách fine-tune.

Cấu hình: một adapter cho cả hai chiều, 20.000 cặp MTet × 2 chiều, rank 16, alpha 32, dropout 0,05, learning rate 1e-4, batch 16, 1 epoch, seed 42.
Lần chạy này bị hết VRAM sau bước 250 nên chạy tiếp với `--micro-batch 8` (cộng dồn gradient, batch hiệu dụng vẫn là 16). Cột `minutes` và `examples_per_s` trong log bị ảnh hưởng bởi đoạn đầu chạy chậm.

Chạy lại (cần khoảng 7GB VRAM trống; chạy hai lệnh dữ liệu ở mục dưới trước):

```powershell
.venv-btl/Scripts/python.exe download_data.py --mtet
```

```powershell
.venv-btl/Scripts/python.exe prepare_mtet.py
```

```powershell
.venv-btl/Scripts/python.exe finetune.py --out runs/e2-mtet
```

Bị ngắt thì thêm `--resume`: chạy tiếp từ lần đánh giá gần nhất (mỗi 250 bước). Sau đó dịch bằng `translate.py --adapter runs/e2-mtet/best`. `run_e2.sh` (Git Bash) chạy cả chuỗi train, dịch, chấm.

`prepare_mtet.py` lọc theo luật rồi bỏ 20% cặp có NLL cao nhất theo GemmaX2 gốc. Điểm NLL có thể lệch nhẹ giữa các GPU, nên tập lọc có thể khác vài câu; đối chiếu SHA-256 trong `data/stats.mtet.json`. MTet không ghi giấy phép nên repo không chứa câu dữ liệu.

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
`sft.*` tạo trước bản này có dấu cách thừa ở đầu `completion` (GemmaX2 gốc không sinh dấu cách đó): hãy chạy lại `prepare_data.py`. E1 không bị ảnh hưởng.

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
