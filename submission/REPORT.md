# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: Manh03717 (Nguyễn Hoàng Văn Tiến Mạnh - 2A202603717) · Máy: Windows 11 x64, CPU AMD Ryzen 5 5600H, RAM 13.86 GB, NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM) · Engine + phiên bản: llama.cpp b12977 (1.1.1-dev, commit `1579b0254`)
Model: Qwen3-1.7B (weights Task 1: `Qwen3-1.7B-Q4_K_M.gguf`) · Ngày đo: 08/12/2026

## Khuyến nghị

Khuyến nghị dùng llama.cpp b12977 với `Qwen3-1.7B-Q4_K_M.gguf` và một slot (`-np 1`). Tại knee với offered rate 3.647 req/s, goodput đạt 2.610 req/s, TTFT p95 là 1.74 s và ITL p50 khoảng 10 ms. Bản này qua Quality Gate và đạt 121.4 ± 0.4 token/s trong benchmark decode.

|                         | Giá trị                       | Lấy từ               |
| ----------------------- | ----------------------------- | -------------------- |
| Bản quant khuyến nghị   | `Qwen3-1.7B-Q4_K_M.gguf`      | `results/quant.json` |
| Số slot (-np)           | 1                             | `results/sweep.json` |
| Knee dưới SLO (req/s)   | 3.647 (offered rate)          | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 2 s · ITL ≤ 100 ms |                      |

## 1 · KV calculator

Với `-c 4096`, dung lượng KV cache (MiB) = bytes/token × 4096 / 1024². Bytes/token = 2 × num_hidden_layers × num_key_value_heads × head_dim × bytes/element, với hệ số 2 cho K và V. Mỗi phần tử dùng 2 byte ở `f16`, (32 + 2)/32 = 1.0625 byte ở `q8_0` và (16 + 2)/32 = 0.5625 byte ở `q4_0`. Hai kiểu lượng tử hóa đều dùng thêm 2 byte cho hệ số scale trên mỗi block 32 phần tử.

Kết quả tính FP16 từ năm config trong `results/kv.json`:

- Qwen3-0.6B và Qwen3-1.7B đều dùng 114688 bytes/token (448 MiB). Cả hai có 28 layer, 8 KV head và head dim 128.
- Qwen3-4B và Qwen3-8B đều dùng 147456 bytes/token (576 MiB). Cả hai có 36 layer, 8 KV head và head dim 128.
- Qwen3-14B dùng 163840 bytes/token (640 MiB), với 40 layer, 8 KV head và head dim 128.

Đối chiếu với `llama-server` trên Qwen3-1.7B ở cùng `-c 4096`:

- `f16` dùng 114688 bytes/token, tính được 448.00 MiB và server báo 448.0 MiB.
- `q8_0` dùng 60928 bytes/token, tính được 238.00 MiB và server báo 238.0 MiB. Mức giảm so với `f16` là 210 MiB (46.875%).
- `q4_0` dùng 32256 bytes/token, tính được 126.00 MiB và server báo 126.0 MiB. Mức giảm so với `f16` là 322 MiB (71.875%).

Sai lệch lớn nhất là 0.00%, đạt ngưỡng ≤ 2%. Server cấp đúng 4096 ô KV và dung lượng báo cáo khớp với công thức đã tính cả hệ số scale. Các số trên chỉ phản ánh dung lượng KV cache.

## 2 · Thứ tự prompt

Đo với llama.cpp b12977, `Qwen3-1.7B-Q4_K_M.gguf`, một slot (`-np 1`) và `-c 8192`. Mỗi biến thể có 20 lượt đo, tổng cộng 60 lượt.

| Biến thể      | TTFT trung vị (ms) | `prompt_n` trung vị | `cache_n` trung vị |
| ------------- | -----------------: | ------------------: | -----------------: |
| A · reuse 0   |                 24 |                42.5 |               2990 |
| B · reuse 0   |                827 |              3018.5 |                 14 |
| B · reuse 256 |                777 |              3018.5 |                 14 |

TTFT được làm tròn đến ms như khi script in kết quả. Script hiển thị `prompt_n` dưới dạng số nguyên (42 và 3018). Bảng giữ giá trị trung vị gốc từ `results/prompt_order.json`.

Dự đoán trước khi đo: B có TTFT trung vị cao hơn A khoảng 10 lần do timestamp thay đổi ở đầu prompt làm giảm khả năng tái sử dụng common prefix. Với cache-reuse 256, dự đoán có thể tái sử dụng lại một phần đáng kể KV Cache, giúp giảm TTFT của B. Mức cải thiện thực tế sẽ được xác định sau khi benchmark.

Kết quả đúng hướng dự đoán, nhưng TTFT trung vị của B với reuse 0 cao gấp khoảng 34.46 lần A (827/24 theo số làm tròn), so với dự đoán khoảng 10 lần. A đặt system prompt và tool definitions cố định ở đầu, tái sử dụng trung vị 2990 token và chỉ prefill 42.5 token. B đặt timestamp thay đổi ở đầu, làm tiền tố chung ngắn hơn và phải prefill trung vị 3018.5 token.

Với reuse 256, TTFT trung vị của B giảm từ 827 xuống 777 ms (6.05% theo số làm tròn). Ở cả hai mức reuse của B, `cache_n` trung vị là 14 và `prompt_n` trung vị là 3018.5. Hai chỉ số này chưa cho thấy lượng token tái sử dụng tăng như dự đoán. Chưa đủ bằng chứng để quy toàn bộ mức giảm TTFT cho cache reuse.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng (đã ghi trong `submission/gate.json` trước khi đo): Mean KLD ≤ 0.05, same-top ≥ 90% và mức giảm điểm tiếng Việt so với baseline BF16 ≤ 5 điểm phần trăm. Giới hạn sai lệch phân phối, duy trì tính nhất quán khi dự đoán token và hạn chế suy giảm chất lượng tiếng Việt.

Đo Qwen3-1.7B với llama.cpp b12977. Benchmark pp512 và tg128 lặp 3 lần mỗi bản. Baseline logits tự tạo từ BF16 vì chưa có file KLD do giảng viên cung cấp. KLD dùng 8 chunk, context 512 token. Mỗi bản làm 30 task LogiX tiếng Việt.

| Model             |  GiB | tg128 (token/s, mean ± stddev) | pp512 (token/s) | Mean KLD | Same-top (%) | VN /30 | Gate |
| ----------------- | ---: | -----------------------------: | --------------: | -------: | -----------: | -----: | ---- |
| Qwen3-1.7B-Q4_K_M | 1.03 |                    121.4 ± 0.4 |            5034 |   0.0201 |       90.343 |  21/30 | QUA  |
| Qwen3-1.7B-Q8_0   | 1.71 |                     87.4 ± 0.1 |            5428 |  0.00125 |         97.5 |  22/30 | QUA  |
| Qwen3-1.7B-BF16   | 3.21 |                     49.3 ± 0.1 |            3773 |      0.0 |        100.0 |  21/30 | QUA  |

Q4_K_M decode nhanh gấp 1.39 lần Q8_0 (+38.90%) và 2.46 lần BF16. Từ Q8_0 xuống Q4_K_M, prefill giảm khoảng 7.27% (5428 xuống 5034 token/s), còn cả hai bản đều prefill nhanh hơn BF16. Kết quả phù hợp với đặc điểm decode thường bị giới hạn bởi băng thông bộ nhớ, còn prefill có đặc điểm tính toán khác. Phép đo chỉ ghi nhận tốc độ, chưa xác định trực tiếp điểm nghẽn phần cứng.

Q4_K_M có Mean KLD cao hơn và same-top thấp hơn Q8_0, nhưng vẫn qua gate. Same-top của Q4_K_M chỉ cao hơn ngưỡng 0.343 điểm phần trăm. Q4_K_M và BF16 cùng đạt 21/30 (70%), còn Q8_0 đạt 22/30 (73.33%). Chênh lệch một câu trên tập này chưa đủ để kết luận về chất lượng tổng quát. Cả ba bản qua các cửa bắt buộc. Cửa 2 về context dài chưa thực hiện.

Q4_K_M là ứng viên cho Task 4 vì decode nhanh nhất, dung lượng nhỏ nhất và qua gate. Khuyến nghị triển khai cần kết quả sweep và knee.

![Quant ladder](../results/quant.svg)

## 4 · Knee

Sweep dùng `Qwen3-1.7B-Q4_K_M.gguf` với tải open-loop Poisson, seed 22, burstiness 1.0 và shared prefix. Mỗi mức tải gửi 20 request, sinh 32 token/request với `ignore_eos=true`. Mỗi slot có context 4096 token, tương ứng tổng context 4096, 8192 và 16384 token cho `-np 1/2/4`. SLO là TTFT p95 ≤ 2 s và ITL ≤ 100 ms.

| Offered rate (req/s) | TTFT p95, -np 1 (s) | TTFT p95, -np 2 (s) | TTFT p95, -np 4 (s) |
| -------------------: | ------------------: | ------------------: | ------------------: |
|                0.750 |                0.55 |                0.38 |                0.59 |
|                1.000 |                0.69 |                0.67 |                0.69 |
|                1.459 |                0.68 |                0.85 |                1.50 |
|                2.188 |                0.75 |                1.21 |                3.51 |
|                2.918 |                1.05 |                1.98 |                4.99 |
|                3.647 |                1.74 |                2.37 |                6.14 |
|                4.377 |                2.27 |                3.20 |                   — |
|                5.836 |                3.24 |                   — |                   — |

Dấu — là mức tải chưa đo do script dừng sớm khi quá tải.

| -np | Số mức rate | Knee (req/s) | TTFT p95 tại knee (s) | ITL p50 tại knee (ms) | Goodput tại knee (req/s) |
| --: | ----------: | -----------: | --------------------: | --------------------: | -----------------------: |
|   1 |           8 |        3.647 |                  1.74 |                    10 |                    2.610 |
|   2 |           7 |        2.918 |                  1.98 |                    13 |                    2.184 |
|   4 |           6 |        1.459 |                  1.50 |                    62 |                    1.260 |

Knee là offered rate cao nhất trong dãy liên tiếp từ tải thấp có TTFT p95 đạt SLO, ổn định và không có lỗi. Goodput tính theo TTFT và ITL trung bình của từng request.

Một slot đạt knee cao nhất. Knee giảm khoảng 20% với hai slot và 60% với bốn slot. Tại cùng offered rate 1.459 req/s, ITL p50 lần lượt khoảng 10, 13 và 62 ms. Trong cấu hình đã đo, thêm slot làm tăng ITL và giảm capacity dưới SLO. Tổng context lớn hơn làm tăng nhu cầu KV cache. Dữ liệu hiện có chưa xác định được vai trò của áp lực VRAM hay CPU offloading trong mức giảm hiệu năng.

![Knee](../results/sweep.svg)

## Giới hạn

- Lab dùng Qwen3-1.7B thay cho Qwen3-8B. Kết quả đo trên RTX 3050 Laptop 4 GB VRAM và RAM 13.86 GB phụ thuộc vào phần cứng, nhiệt độ GPU và ứng dụng dùng chung tài nguyên.
- Benchmark quant lặp 3 lần. KLD dùng 8 chunk × 512 token và bộ LogiX tiếng Việt có 30 câu. Same-top của Q4_K_M vượt ngưỡng 0.343 điểm phần trăm. Cửa context dài chưa thực hiện.
- Sweep chỉ có 20 request mỗi mức tải, một seed, shared prefix và 32 token đầu ra mỗi request. Workload dài hơn, unique prefix hoặc tải dồn có thể cho kết quả khác. Tiêu chí stable và knee của lab chưa xác nhận được capacity duy trì dài hạn trong production.
- Log KLD và tiếng Việt thiếu số layer offload lên GPU. Lệnh sweep trong artifact không có tham số offload tường minh, và log sweep chỉ xác nhận số slot cùng context mỗi slot. Chưa xác định được số layer chạy trên CPU và GPU.
