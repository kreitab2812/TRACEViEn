# Dịch máy Anh–Việt với model có sẵn (GemmaX2, Hunyuan-MT)

Phần dùng chung và E1/E2/E3/E4 trong roadmap. Chạy mọi lệnh từ thư mục này.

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

## Kết quả E2: fine-tune GemmaX2 bằng LoRA

Tóm tắt trên FLORES devtest (spBLEU / chrF++ / COMET):

| Hệ | en-vi | vi-en |
|---|---|---|
| E1: GemmaX2 gốc | 44,56 / 60,76 / 89,45 | 42,07 / 61,48 / 87,80 |
| E2a: 20.000 cặp MTet | 43,10 / 59,77 / 88,38 | 42,67 / 61,92 / 87,82 |
| E2b: 2.685 cặp người dịch | 44,53 / 60,79 / 89,47 | 42,58 / 61,65 / 87,78 |

**E2a kém E1 ở en-vi. E2b ngang E1**: trong sáu khoảng tin cậy 95% của E2b − E1, năm khoảng chứa 0; riêng vi-en spBLEU ở sát ranh giới ([+0,01; +1,06] với 2.000 mẫu bootstrap, [−0,04; +1,11] với 1.000 mẫu). Chưa cấu hình E2 nào vượt model gốc một cách đáng tin; xem E3.

### E2a: MTet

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

### E2b: dữ liệu người dịch và tìm cấu hình trên dev

Các biến thể được so trên FLORES **dev** (997 câu mỗi chiều). Tiêu chí chốt trước: COMET trung bình hai chiều cao nhất, tính cả model gốc. Chỉ cấu hình được chọn mới chấm trên test. Số đầy đủ: `results/e2_dev.csv`.

| Cấu hình | en-vi (spBLEU / COMET) | vi-en (spBLEU / COMET) | COMET trung bình |
|---|---|---|---:|
| **Người dịch, lr 1e-4, bước 200 (được chọn)** | 46,96 / 90,33 | 43,08 / 88,03 | **89,18** |
| Model gốc | 47,19 / 90,15 | 42,98 / 88,13 | 89,14 |
| Người dịch, lr 2e-5, bước cuối | 47,13 / 90,31 | 43,03 / 87,95 | 89,13 |
| Người dịch, lr 2e-5, bước 200 (*) | 47,31 / 90,24 | 43,14 / 87,97 | 89,11 |
| E2a bước cuối, cường độ adapter 0,25 | 47,04 / 90,04 | 43,30 / 88,12 | 89,08 |
| E2a bước 250, cường độ 0,5 | 46,77 / 89,87 | 43,23 / 88,06 | 88,97 |
| E2a bước cuối, cường độ 0,5 | 46,47 / 89,78 | 43,35 / 88,08 | 88,93 |
| Người dịch, lr 1e-4, bước cuối | 45,84 / 90,20 | 41,88 / 87,55 | 88,88 |
| MTet 10.000 cặp, lr 2e-5 | 45,92 / 89,38 | 43,58 / 88,10 | 88,74 |
| MTet 10.000 cặp lọc chặt, lr 2e-5 | 45,66 / 89,17 | 43,92 / 88,16 | 88,67 |

(*) Thêm sau khi đã xem các số còn lại; không làm đổi lựa chọn.

- Cấu hình được chọn chỉ hơn model gốc 0,04 COMET trên dev, có thể do ngẫu nhiên.
- KTC 95% của E2b − E1 trên test: en-vi spBLEU [−0,38; +0,36], chrF++ [−0,23; +0,29], COMET [−0,10; +0,14]; vi-en spBLEU [−0,04; +1,11], chrF++ [−0,20; +0,58], COMET [−0,16; +0,14].
- Với lr 1e-4, train quá một epoch thì học thuộc: loss train giảm, loss dev tăng (0,770 → 0,823).
- Dữ liệu: NTREX-128 (CC BY-SA 4.0) và WMT24++ en-vi (Apache 2.0). **Hai bộ này vốn là tập đánh giá, nhóm không được dùng để chấm điểm nữa.** WMT24++ có mã canary, nên phải ghi rõ khi công bố adapter hay kết quả.
- Mỗi cấu hình mới chạy một seed.

Chạy lại (sau khi có E2a, vì các dòng "cường độ adapter" dùng lại adapter đó):

```powershell
.venv-btl/Scripts/python.exe download_data.py --human
```

```powershell
.venv-btl/Scripts/python.exe prepare_human.py
```

Rồi chạy `bash run_e2_search.sh` (Git Bash, khoảng 2,5 giờ). Log train: `results/e2_logs/`.

### Cấu hình và cách chạy lại E2a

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

## Kết quả E3: SFT và CPO trên dữ liệu ưu tiên

FLORES devtest, 1.012 câu mỗi chiều. MetricX-24 là điểm lỗi, **thấp là tốt**.

| Chiều | Hệ | spBLEU | chrF++ | COMET | MetricX ↓ | Độ dài so với đáp án |
|---|---|---:|---:|---:|---:|---:|
| en-vi | GemmaX2 gốc (E1) | 44,56 | 60,76 | 89,45 | 1,79 | 0,98 |
| en-vi | SFT trên chosen | **44,85** | **61,05** | 89,66 | 1,76 | 1,00 |
| en-vi | CPO | 42,64 | 59,83 | **89,98** | **1,57** | 1,03 |
| vi-en | GemmaX2 gốc (E1) | 42,07 | 61,48 | 87,80 | 2,24 | 0,99 |
| vi-en | SFT trên chosen | **42,44** | 61,82 | 88,02 | 2,08 | 1,00 |
| vi-en | CPO | 41,45 | **62,05** | **88,08** | **1,93** | 1,05 |

Hiệu điểm và KTC 95% (bootstrap theo cặp câu, 2.000 mẫu). In đậm: khoảng không chứa 0.

| Chiều | So sánh | spBLEU | chrF++ | COMET |
|---|---|---|---|---|
| en-vi | SFT − gốc | +0,29 [−0,06; +0,65] | **+0,29 [+0,04; +0,55]** | **+0,21 [+0,11; +0,30]** |
| en-vi | CPO − gốc | **−1,92 [−2,53; −1,34]** | **−0,93 [−1,32; −0,54]** | **+0,53 [+0,38; +0,67]** |
| en-vi | CPO − SFT | **−2,21 [−2,78; −1,65]** | **−1,21 [−1,57; −0,87]** | **+0,32 [+0,19; +0,45]** |
| vi-en | SFT − gốc | +0,37 [−0,03; +0,75] | **+0,34 [+0,07; +0,62]** | **+0,22 [+0,10; +0,36]** |
| vi-en | CPO − gốc | −0,62 [−1,26; +0,03] | **+0,57 [+0,20; +0,97]** | **+0,28 [+0,13; +0,45]** |
| vi-en | CPO − SFT | **−0,99 [−1,57; −0,42]** | +0,22 [−0,11; +0,55] | +0,06 [−0,05; +0,18] |

Tỉ lệ thắng theo COMET từng câu (thắng / thua / hòa), "win-rate" trong roadmap nhưng do metric chấm, không phải người chấm:

| So sánh | en-vi | vi-en |
|---|---|---|
| CPO với gốc | 523 / 384 / 105 | 452 / 383 / 177 |
| SFT với gốc | 366 / 257 / 389 | 320 / 258 / 434 |
| CPO với SFT | 469 / 386 / 157 | 388 / 358 / 266 |

- **SFT trên chosen là cải thiện an toàn nhất**: COMET và chrF++ tăng đáng tin ở cả hai chiều, spBLEU không giảm. Mức tăng nhỏ (khoảng 0,2 COMET).
- **CPO có COMET cao nhất nhưng đánh đổi spBLEU.** So với SFT cùng dữ liệu, phần ưu tiên chỉ thêm COMET đáng tin ở en-vi; ở vi-en thì hòa.
- Đọc mẫu: CPO dịch đầy đủ, tự nhiên hơn nhưng dài hơn và đôi khi thêm ý không có trong câu gốc. Nên có người chấm mù một mẫu trước khi kết luận CPO tốt hơn.
- MetricX đã được dùng để chọn cặp train, nên điểm MetricX của E3 **không phải bằng chứng độc lập**. COMET là metric khác, nhưng hai metric học từ dữ liệu người chấm gần giống nhau nên vẫn có thể cùng thiên lệch.
- Mỗi cấu hình chạy một seed; KTC chỉ phản ánh dao động theo câu, không phản ánh dao động giữa các lần train.

### Cách làm

1. **Ứng viên**: với 2.885 cặp người dịch của E2b (train + val), mỗi chiều lấy bản dịch người, 1 bản greedy và 3 bản sinh ngẫu nhiên (temperature 1,0, top-p 0,9) của GemmaX2 gốc.
2. **Chọn cặp**: MetricX-24 không dùng tham chiếu; tốt nhất là chosen, kém nhất là rejected, bỏ cặp chênh dưới 0,5 điểm. Còn 4.855 cặp train, 362 cặp val. Bản dịch người là rejected ở 1.413 cặp, chosen ở 956 cặp. Thống kê: `data/stats.cpo.json`.
3. **Loss CPO** (Xu và cộng sự, 2024): NLL(chosen) − log σ(β·(logP chosen − logP rejected)), β = 0,1. Nhánh SFT dùng đúng dữ liệu đó, bỏ phần ưu tiên (`--pref-weight 0`).
4. LoRA như E2, train từ model gốc, batch 16 cặp, 1 epoch (304 bước, khoảng 16 phút).

**Không dùng bản dịch của Hunyuan-MT làm dữ liệu train**: licence của Hunyuan (mục 5b) cấm dùng đầu ra để cải thiện model khác.

Mốc được chọn theo COMET trung bình hai chiều trên FLORES **dev**, mỗi phương pháp một mốc. Số đầy đủ: `results/e3_dev.csv`.

| Cấu hình | Bước 100 | Bước 200 | Bước 300 | Bước 304 |
|---|---:|---:|---:|---:|
| CPO, lr 1e-4 | 89,39 | **89,49** | 89,46 | 89,47 |
| CPO, lr 2e-5 | 89,42 | 89,40 | 89,43 | 89,43 |
| SFT trên chosen, lr 1e-4 | 89,25 | **89,35** | 89,31 | 89,30 |
| Model gốc | 89,14 | | | |

Loss trên FLORES dev tăng ở mọi lượt E3 dù COMET tăng, nên không dùng loss đó để chọn mốc E3.

### Chạy lại E3

Cần dữ liệu E2b (`download_data.py --human`, `prepare_human.py`) và MetricX-24 (~4,9GB, Apache 2.0):

```powershell
.venv-btl/Scripts/hf.exe download google/metricx-24-hybrid-large-v2p6 --revision 51e875ba5c525c81627cfd135ee10f43c87dce00 --local-dir models/metricx-24-large
```

```powershell
.venv-btl/Scripts/hf.exe download google/mt5-large spiece.model --revision 50b7223e98fcd124b0cabb1ec81bc6324c7df107 --local-dir models/mt5-large-tokenizer
```

Rồi trong Git Bash: `bash run_e3_candidates.sh` (45 phút), `.venv-btl/Scripts/python.exe prepare_cpo.py` (7 phút), `bash run_e3.sh` (khoảng 2,5 giờ). Các bản sinh ngẫu nhiên có thể khác giữa các GPU, nên tập cặp có thể không giống hệt. So hai hệ bất kỳ: `compare.py`.

## Kết quả E4: FlashAttention-4 và attention mặc định

**Đổi so với roadmap:** FlashAttention-3 bắt buộc GPU H100/H800, không chạy được trên RTX 5060 Laptop. E4 dùng FlashAttention-4 (`flash-attn-4` 4.0.0b45, cùng nhóm tác giả, **bản beta**), có nhân tính toán riêng cho dòng GPU này và chạy được trên Windows. Kết quả này không suy ra được tốc độ của FA3 trên H100.

Bốn loại attention trên cùng GemmaX2 (bf16), cùng input:

| Tên | Là gì | Softcap của Gemma 2 |
|---|---|---|
| `eager` | Mặc định cho Gemma 2 trong E1–E3 | có |
| `sdpa` | SDPA của Transformers. Trên Windows rơi về nhân `math` khi không có mask | không |
| `sdpa_eff` | SDPA ép dùng nhân tiết kiệm bộ nhớ (`fa4.py`), mốc so công bằng hơn cho FA4 | không |
| `fa4` | FlashAttention-4 | có |

**Kết luận**
- **Ngữ cảnh dài: FA4 có lợi rõ.** Đọc 4.000 token nhanh hơn eager 1,75 lần, phần VRAM tăng thêm giảm từ 1.793 xuống 692 MB.
- **Dịch từng câu: FA4 không giúp.** Ở batch 32, FA4 chậm hơn eager khoảng 10%, vì câu ngắn nên attention chiếm ít thời gian, còn việc gói lại batch có đệm thì tốn thêm. Ở batch 1, FA4 nhanh hơn eager 7% nhưng vẫn chậm hơn `sdpa_eff`.
- **Phần lớn lợi ích đến từ việc bỏ eager.** So với `sdpa_eff`, FA4 chỉ nhanh hơn 4–11% khi đọc 1.000–4.000 token, và VRAM gần như bằng nhau.
- **Chất lượng dịch không đổi** ở mọi loại attention đã chấm.

### Latency đọc prompt (GemmaX2, batch 1), mili giây

| Token | eager | sdpa | sdpa_eff | FA4 | FA4 so với eager | FA4 so với sdpa_eff | VRAM thêm: eager (MB) | sdpa_eff | FA4 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 42,2 | 42,9 | 39,1 | 38,6 | 1,08× | 1,01× | 12 | 12 | 12 |
| 256 | 58,1 | 60,5 | 55,4 | 54,4 | 1,07× | 1,02× | 47 | 46 | 46 |
| 1.024 | 189 | 224 | 170 | 163 | 1,16× | 1,04× | 224 | 187 | 185 |
| 2.048 | 477 | 598 | 362 | 339 | 1,41× | 1,07× | 613 | 366 | 364 |
| 4.000 | 1.268 | 1.725 | 805 | 726 | 1,75× | 1,11× | 1.793 | 694 | 692 |

VRAM thêm gồm cả bộ nhớ KV; model chiếm sẵn 4,88 GB.

### Throughput khi sinh, token mới mỗi giây

| Phép đo | eager | sdpa | sdpa_eff | FA4 | FA4 so với eager | FA4 so với sdpa_eff |
|---|---:|---:|---:|---:|---:|---:|
| Dịch FLORES, batch 1 | 24,4 | 26,4 | 29,6 | 26,1 | 1,07× | 0,87× |
| Dịch FLORES, batch 32 | 508,7 | 504,9 | 506,4 | 454,6 | 0,90× | 0,90× |
| Sinh tiếp sau ngữ cảnh 3.000 token | 17,8 | 15,1 | 21,1 | 22,2 | 1,24× | 1,05× |

Mỗi câu sinh đúng 48 token để mọi loại làm cùng lượng việc. Batch 1 đo trên 4 câu, batch 32 trên 32 câu.

### Riêng phép attention (một lớp, 8 đầu, 4 nhóm KV), mili giây

| Token | eager | sdpa | sdpa_eff | FA4 | FA4 so với eager | FA4 so với sdpa_eff | VRAM thêm: eager (MB) | sdpa_eff | FA4 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 0,25 | 0,32 | 0,08 | 0,22 | 1,12× | 0,36× | 2 | 2 | <1 |
| 512 | 0,30 | 0,63 | 0,17 | 0,24 | 1,27× | 0,74× | 24 | 10 | 2 |
| 1.024 | 1,22 | 2,63 | 0,51 | 0,26 | 4,83× | 2,01× | 88 | 20 | 4 |
| 2.048 | 6,17 | 10,8 | 1,75 | 0,79 | 7,88× | 2,22× | 336 | 40 | 8 |
| 4.096 | 28,2 | 45,1 | 5,97 | 2,82 | 9,99× | 2,12× | 1.312 | 80 | 16 |

Phép attention nhanh gần 10 lần ở 4.096 token nhưng cả model chỉ nhanh 1,75 lần, vì phần còn lại (MLP, chuẩn hóa...) không đổi. Ở 128 và 512 token, `sdpa_eff` nhanh hơn FA4.

### Chất lượng (FLORES devtest, spBLEU / chrF++ / COMET)

| Attention | en-vi | vi-en |
|---|---|---|
| eager (E1) | 44,56 / 60,76 / 89,45 | 42,07 / 61,48 / 87,80 |
| sdpa | 44,62 / 60,82 / 89,43 | 42,11 / 61,51 / 87,78 |
| FA4 | 44,64 / 60,83 / 89,45 | 42,08 / 61,45 / 87,79 |

Mọi khoảng tin cậy 95% của hiệu điểm đều chứa 0 (`results/e4_quality.json`). Khoảng 15% câu có chữ khác eager do làm tròn bf16: logit của FA4 lệch 0,044 so với eager, bằng mức lệch khi chỉ đổi cỡ batch của eager. Bỏ softcap (`sdpa`) cũng không làm điểm đổi đáng kể.

### Cách đo và giới hạn

- 9 vòng, mỗi vòng chạy đủ bốn loại và đảo thứ tự ở vòng sau; lấy trung vị, tỉ lệ tính trong từng vòng. Xung GPU khi đo 2.707–2.752 MHz (p10–p90). Số từng vòng: `results/e4_bench.json`.
- Một máy, một model, chỉ đo suy luận; chưa đo train. Ngữ cảnh tối đa 4.096 token vì GemmaX2 dùng cửa sổ trượt từ đó.
- `fa4.py` thay hai thư viện không có trên Windows (`fcntl`, `triton`) bằng bản rỗng vì attention không cần tới. Chỉ chạy một tiến trình FA4 cùng lúc.
- Trên Linux, SDPA có sẵn nhân flash nên kết quả của `sdpa` có thể khác hẳn.
- Chưa làm NSA (Native Sparse Attention): kiến trúc này phải train cùng model từ đầu, không thay thẳng vào GemmaX2 được.

### Chạy lại E4

```powershell
uv venv --python 3.12 .venv-e4
```

```powershell
uv pip install --python .venv-e4/Scripts/python.exe --index-strategy unsafe-best-match -r requirements.txt -r requirements-e4.txt
```

Rồi `bash run_e4.sh` (Git Bash, khoảng 25 phút, cần đầu ra E1 và MetricX-24). Dịch bằng FA4: thêm `--attn fa4` vào `translate.py`.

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
- GemmaX2 (kiến trúc Gemma 2) mặc định `--attn eager`: `sdpa` bỏ qua attention logit softcapping, nên đầu ra có thể khác chút ít (xem E4).

## Chấm điểm

```powershell
.venv-btl/Scripts/python.exe evaluate.py outputs/*.jsonl
```

spBLEU (sacreBLEU, tokenizer `flores200`, cùng cấu hình với `mt/`), chrF++ (`word_order=2`), COMET (`wmt22-comet-da`, nhân 100). Bảng tổng hợp: `results/metrics.csv`.
Không so điểm giữa hai chiều với nhau vì khác ngôn ngữ đích.

**TV3:** muốn dùng chung `evaluate.py`, ghi đầu ra dạng JSONL với các trường `id`, `direction`, `src`, `ref`, `hyp`.
