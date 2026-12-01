# Bonus · bằng chứng

Số liệu dưới đây chép từ `results/bonus/`. Phần **giải thích**: TỰ VIẾT.

## 1. Tự cài driver, CUDA, PyTorch trên GPU local (+1)

Máy: Windows 11 · RTX 5060 8 GB (`sm_120`) · driver 617.42 · torch 2.11.0+cu128 (xem `results/env.json`).

Chạy trên máy Windows:

    python submission/bonus/gpu_ladder.py > results/bonus/gpu_ladder.txt

Các bậc kiểm tra: driver → CUDA tối đa driver hỗ trợ → wheel PyTorch và CUDA runtime → thấy thiết bị → wheel có kernel cho `sm_120` → cuDNN → matmul fp16 đúng → conv cuDNN.

Các bước đã cài và lỗi gặp phải: <!-- TỰ VIẾT -->

## 2. Python 3.14t free-threaded, W1 với threads (+1)

Lệnh (3.14t cài bằng `uv python install 3.14t`):

    python -m submission.bonus.ft_w1
    python3.14t -m submission.bonus.ft_w1
    python3.14t submission/bonus/ft_probe_import_vs_copy.py

W1, 16 task, median của 3 lần chạy, speed-up so với chạy tuần tự:

| n | 3.13 GIL threads | 3.13 GIL processes | 3.14t threads | 3.14t processes |
|---:|---:|---:|---:|---:|
| 2 | 1.08 | 1.73 | 1.46 | 1.50 |
| 4 | 1.09 | 2.81 | 0.84 | 2.04 |
| 8 | 1.09 | 3.38 | 0.33 | 1.68 |

Probe (`ft_probe_import_vs_copy.txt`), threads trên 3.14t:

| n | `w1_route_cost` import từ `lab.s2.workloads` | cùng thân hàm, compile lại bằng `exec` |
|---:|---:|---:|
| 2 | 1.42 | 1.79 |
| 4 | 0.89 | 3.69 |
| 8 | 0.33 | 4.10 |

`sys._is_gil_enabled()` vẫn là `False` sau khi import. Chạy với `-B` (không dùng .pyc) vẫn chậm.

Giải thích: <!-- TỰ VIẾT -->

## 3. gloo all-reduce so với công thức ring (+2)

    python -m submission.bonus.gloo_allreduce

Laptop Mac, CPU, loopback. B đo bằng send/recv 2 rank: 2.1 / 7.9 / 6.9 / 7.0 GB/s cho tensor 1 / 4 / 16 / 64 MB. Mô hình: `t = 2(N−1)/N · S / B`.

| S | N | đo (ms) | mô hình (ms) | đo / mô hình |
|---:|---:|---:|---:|---:|
| 1 MB | 2 | 1.50 | 0.50 | 2.97 |
| 4 MB | 2 | 1.26 | 0.53 | 2.35 |
| 16 MB | 2 | 4.97 | 2.44 | 2.03 |
| 64 MB | 2 | 19.94 | 9.55 | 2.09 |
| 1 MB | 3 | 2.19 | 0.67 | 3.27 |
| 4 MB | 3 | 2.27 | 0.71 | 3.18 |
| 16 MB | 3 | 10.35 | 3.26 | 3.18 |
| 64 MB | 3 | 50.86 | 12.73 | 3.99 |
| 1 MB | 4 | 1.90 | 0.76 | 2.52 |
| 4 MB | 4 | 3.25 | 0.80 | 4.06 |
| 16 MB | 4 | 14.34 | 3.67 | 3.91 |
| 64 MB | 4 | 83.17 | 14.32 | 5.81 |

Giải thích: <!-- TỰ VIẾT -->
