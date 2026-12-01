# Báo cáo Day 17

Số ảnh train: `n_train = 55000`, chạy trên `cpu` (PyTorch `2.15.0`).

## 1. MLP và CNN

| Model | Tham số | val_acc qua 3 seed |
|---|---:|---:|
| raw_mlp | 50,890 | 95.23% ± 0.41% |
| cnn w8-flatten | 9,098 | 98.17% ± 0.20% |

CNN dùng ít tham số hơn `raw_mlp` khoảng 5,6 lần (9,098 so với 50,890) nhưng đạt `val_acc` cao hơn (+2,94 điểm phần trăm) nhờ **weight sharing**: cùng một kernel $3\times 3$ trượt qua mọi vị trí để học các đặc trưng cục bộ (cạnh, nét cong) thay vì học trọng số riêng cho từng pixel như MLP.

## 2. Xáo pixel ở seed 0

| Model | val_acc ảnh gốc | val_acc ảnh xáo | Chênh lệch (điểm phần trăm) |
|---|---:|---:|---:|
| raw_mlp | 94.82% | 95.28% | +0.46 |
| cnn | 98.38% | 94.60% | -3.78 |

Khi xáo cố định các pixel (`--permute`), `raw_mlp` gần như không bị ảnh hưởng (+0,46 điểm phần trăm) vì lớp tuyến tính đầu tiên kết nối mọi pixel độc lập, không giả định cấu trúc không gian 2D. Ngược lại, `cnn` giảm mạnh (-3,78 điểm phần trăm) vì các pixel lân cận không còn nằm trong cùng ô $3\times 3$, khiến phép tích chập mất đi cấu trúc hình học cục bộ.

## 3. Thử nghiệm ở seed 0

| Model | Config | val_acc | val_shift4 | params | p95_ms | train_s |
|---|---|---:|---:|---:|---:|---:|
| cnn | w8-flatten | 98.38% | 61.38% | 9,098 | 0.150 | 9.8 |
| cnn | w8-flatten-aug2 | 98.04% | 90.94% | 9,098 | 0.163 | 10.4 |
| cnn | w8-flatten-bn | 98.14% | 63.80% | 9,146 | 0.197 | 11.0 |
| cnn_attn | default | 97.94% | 85.00% | 15,306 | 2.291 | 20.5 |
| gru | default | 97.14% | 52.64% | 22,762 | 0.251 | 6.3 |
| lstm | default | 97.08% | 49.88% | 24,714 | 0.239 | 6.2 |
| mamba | default | 96.26% | 39.96% | 18,474 | 3.270 | 274.2 |
| vit | default | 93.42% | 52.92% | 19,594 | 0.383 | 13.3 |
| rnn | default | 92.42% | 47.86% | 13,066 | 0.170 | 3.3 |

* **Lọc theo ngưỡng `val_acc`:** CNN gốc đạt `98.38%`, nên ngưỡng tối thiểu (giảm tối đa 0,5 điểm phần trăm) là `97.88%`. Ba cấu hình đạt ngưỡng là `cnn w8-flatten-aug2` (`98.04%`), `cnn w8-flatten-bn` (`98.14%`) và `cnn_attn` (`97.94%`).
* **So sánh các kiến trúc khác với CNN gốc và sự đánh đổi:**
  * `cnn_attn` kết hợp conv stem với self-attention (cùng GAP) nên chịu dịch rất tốt ngay cả khi chưa augment (`val_shift4 = 85.00%`), nhưng phải đánh đổi số tham số lớn hơn (`15,306` so với `9,098`), thời gian train gấp đôi (`20.5s`) và độ trễ `p95_ms` cao gấp ~15 lần (`2.291 ms` so với `0.150 ms`).
  * Nhóm đọc tuần tự từng hàng (`gru`, `lstm`, `rnn`) train nhanh (`3.3s–6.3s`), nhưng `val_acc` (`92.42%–97.14%`) và `val_shift4` (`47.86%–52.64%`) đều thấp hơn CNN gốc. `mamba` đạt `96.26%` nhưng chậm nhất (`274.2s` train, `3.270 ms` p95) do vòng lặp scan viết bằng Python. `vit` (`93.42%`) chưa hội tụ tốt chỉ trong 2 epoch trên dữ liệu nhỏ.
  * `cnn w8-flatten-aug2` giữ nguyên số tham số và độ trễ tương đương CNN gốc (`0.163 ms`), train `10.4s`, và đạt `val_shift4` cao nhất (`90.94%`).

## 4. Cấu hình đề xuất

* **Model và config chọn:** `cnn` với cấu hình `w8-flatten-aug2` (`--augment 2`).
* **Lý do chọn:** Ở `seed 0`, cấu hình này vượt ngưỡng `val_acc` (`98.04% ≥ 97.88%`) và đạt `val_shift4` cao nhất (`90.94%`, vượt trội so với `63.80%` của `w8-flatten-bn` và `61.38%` của CNN gốc).
* **Kết quả qua 3 seed (0, 1, 2):**

| Model & Config | val_acc | val_shift4 | test_acc |
|---|---:|---:|---:|
| `cnn w8-flatten` (gốc) | 98.17% ± 0.20% | 60.53% ± 1.44% | 98.48% ± 0.08% |
| `cnn w8-flatten-aug2` (chọn) | 97.95% ± 0.09% | 90.10% ± 0.74% | 98.52% ± 0.04% |

  Cấu hình chọn giữ `test_acc` tương đương (thậm chí nhỉnh hơn nhẹ: `98.52%` so với `98.48%`) đồng thời cải thiện mạnh khả năng nhận diện chữ số bị dịch (`val_shift4` tăng ~29,57 điểm phần trăm, độ lệch chuẩn giảm còn `0.74%`).
* **Rủi ro khi dùng thực tế:** Mô hình mới chỉ được tăng cường dữ liệu bằng phép dịch tịnh tiến nhỏ (`±2` pixel), nên vẫn dễ giảm độ chính xác nếu gặp chữ số bị dịch lớn hơn, xoay nghiêng, thay đổi tỉ lệ (phóng to/thu nhỏ), hoặc có nhiễu nền phức tạp ngoài phân phối MNIST.

## 5. Bonus · Diffusion (DDIM, `eta=1`)

Huấn luyện `TinyUNet` (`349,633` tham số) trong 3 epoch trên `mps` (`train_s = 110.2s`, `n_train = 55000`) và sinh 64 ảnh mẫu với số bước gọi mạng khác nhau:

| Số lần gọi mạng | Thời gian sinh 64 ảnh (`seconds_for_64`) | Thời gian mỗi lần gọi (`ms_per_call`) | Chất lượng ảnh quan sát |
|---:|---:|---:|---|
| 200 | 2.64 s | 13.2 ms | Nét chữ sắc nét, hình dạng các chữ số rõ ràng nhất. |
| 20 | 0.26 s | 12.9 ms | Nhanh hơn ~10 lần; chất lượng gần tương đương 200 bước, vẫn đọc rõ chữ số. |
| 5 | 0.07 s | 13.0 ms | Nhanh hơn ~37,7 lần, nhưng nét bị mờ/nhòe và nhiều mẫu biến dạng khó nhận diện. |

**Nhận xét:** Mỗi lần gọi mạng mất khoảng `13 ms` gần như cố định, nên tổng thời gian sinh ảnh tỉ lệ tuyến tính với số bước lấy mẫu (`2.64s` → `0.26s` → `0.07s`). Dùng DDIM `20` bước cho điểm cân bằng tốt giữa tốc độ và chất lượng, trong khi giảm xuống `5` bước khiến quá trình khử nhiễu quá thô nên mất chi tiết nét chữ.
