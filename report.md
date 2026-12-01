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

Thêm một dòng cho mỗi cấu hình thử ở Bước 3. So ít nhất một kiến trúc khác với CNN gốc và nêu sự đánh đổi.

## 4. Cấu hình đề xuất

- Ghi model, config và lý do chọn dựa trên `val_acc` và `val_shift4` ở seed 0.
- Ghi trung bình ± độ lệch chuẩn qua ba seed cho CNN gốc và cấu hình đề xuất. Dùng `val_acc`, `val_shift4` và `test_acc`.
- Nêu một rủi ro khi dùng cấu hình này ngoài thực tế.
