# Bonus · bằng chứng

Số liệu lấy từ [kết quả bonus](../../results/bonus/).

## 1. Tự cài driver, CUDA, PyTorch trên GPU local (+1)

Máy: Windows 11 · RTX 5060 8 GB (`sm_120`) · driver 617.42 · torch 2.11.0+cu128 (xem `results/env.json`).

Chạy trên máy Windows:

    python submission/bonus/gpu_ladder.py > results/bonus/gpu_ladder.txt

Các bậc kiểm tra: driver → CUDA tối đa driver hỗ trợ → wheel PyTorch và CUDA runtime → thấy thiết bị → wheel có kernel cho `sm_120` → cuDNN → matmul fp16 đúng → conv cuDNN.

**Các bước đã cài và lỗi gặp phải.** Trên Windows 11, môi trường dùng driver NVIDIA 617.42, Python 3.14.2 và wheel `torch 2.11.0+cu128` có CUDA runtime 12.8. Trình tự kiểm tra là chạy `nvidia-smi` để xác nhận driver nhận RTX 5060, kiểm tra phiên bản wheel và runtime từ Python, rồi chạy `gpu_ladder.py` để thử phép tính trên thiết bị. Log trong repo ghi cấu hình cuối đã qua 8/8 bậc. Lệnh cài driver và wheel, phiên bản Toolkit cài riêng nếu có, và lỗi trong quá trình cài đặt chưa được ghi lại. [Môi trường S1](../../results/env.json) · [Log kiểm tra GPU](../../results/bonus/gpu_ladder.txt)

**Giải thích.** `nvidia-smi` báo CUDA 13.4 là mức CUDA tối đa driver hỗ trợ, còn `torch.version.cuda` báo 12.8 là bản dùng để build wheel PyTorch. Wheel có `sm_120`, khớp RTX 5060. Bài kiểm tra đi tiếp từ nhận diện thiết bị đến chạy phép tính thật. Matmul FP16 kích thước 4096² đạt 7,6 TFLOP/s trong lượt đo và sai số tuyệt đối lớn nhất là 0,063 trên khối 64 × 64 được so với FP32. Bước convolution trên CUDA trả tensor kích thước `(8, 64, 62, 62)`, với cuDNN khả dụng trong môi trường. [Phiên bản CUDA do driver báo](https://docs.nvidia.com/datacenter/tesla/drivers/latest/cuda-toolkit-driver-and-architecture-matrix.html) · [Mã kiểm tra](gpu_ladder.py)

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

`sys._is_gil_enabled()` vẫn là `False` sau khi import. Lượt chạy với `-B` vẫn chậm. Cờ này ngăn ghi tệp `.pyc` khi import. [Tài liệu CPython](https://docs.python.org/3.14/using/cmdline.html#cmdoption-B)

**Giải thích.** W1 thực hiện vòng lặp Python thuần. Trên Python 3.13, GIL giới hạn thực thi bytecode đồng thời, nên tăng từ 2 lên 8 thread vẫn chỉ vào khoảng 1,08–1,09×, trong khi 8 process đạt 3,38×. Trên 3.14t, bản import đạt 1,46× ở 2 thread rồi giảm còn 0,33× ở 8 thread dù GIL vẫn tắt. Probe cho thấy cả `ThreadPoolExecutor.map` trực tiếp lẫn `executors.run_threads` đều chậm với hàm import. Khi biên dịch lại cùng thân hàm trong tiến trình, 8 thread đạt 4,10×. Khác biệt đi cùng cách hàm được nạp trong probe, nhưng số đo hiện có chưa xác định cơ chế bên trong interpreter. Mỗi speed-up dùng mốc tuần tự của chính cấu hình đó. [Tài liệu free-threading](https://docs.python.org/3.14/howto/free-threading-python.html) · [Đo với GIL](../../results/bonus/ft_w1_gil.json) · [Đo free-threaded](../../results/bonus/ft_w1_ft.json) · [Log probe](../../results/bonus/ft_probe_import_vs_copy.txt)

## 3. gloo all-reduce so với công thức ring (+2)

    python -m submission.bonus.gloo_allreduce

Phép đo chạy trên CPU của Mac qua loopback. B đo bằng send/recv giữa 2 rank, lần lượt là 2,1 / 7,9 / 6,9 / 7,0 GB/s cho tensor 1 / 4 / 16 / 64 MiB. Mô hình dùng `t = 2(N−1)/N · S / B`.

| S (MiB) | N | đo (ms) | mô hình (ms) | đo / mô hình |
|---:|---:|---:|---:|---:|
| 1 | 2 | 1.50 | 0.50 | 2.97 |
| 4 | 2 | 1.26 | 0.53 | 2.35 |
| 16 | 2 | 4.97 | 2.44 | 2.03 |
| 64 | 2 | 19.94 | 9.55 | 2.09 |
| 1 | 3 | 2.19 | 0.67 | 3.27 |
| 4 | 3 | 2.27 | 0.71 | 3.18 |
| 16 | 3 | 10.35 | 3.26 | 3.18 |
| 64 | 3 | 50.86 | 12.73 | 3.99 |
| 1 | 4 | 1.90 | 0.76 | 2.52 |
| 4 | 4 | 3.25 | 0.80 | 4.06 |
| 16 | 4 | 14.34 | 3.67 | 3.91 |
| 64 | 4 | 83.17 | 14.32 | 5.81 |

**Giải thích.** Ring chia tensor kích thước `S` thành `N` phần. Mỗi rank chuyển `N−1` phần trong reduce-scatter, rồi `N−1` phần trong all-gather. Chia tổng số byte mỗi rank truyền cho băng thông `B` cho mô hình `2(N−1)S/(NB)`. Phép đo dùng median 10 lần ở rank 0 sau warm-up và bắt đầu tính giờ sau barrier. Với tensor 64 MiB, tăng từ 2 lên 4 rank làm thời gian đo tăng từ 19,94 lên 83,17 ms, trong khi mô hình tăng từ 9,55 lên 14,32 ms. B đến từ phép gửi/nhận giữa hai rank. Khi nhiều rank cùng chạy qua loopback trên một máy, chi phí xử lý phép cộng, sao chép bộ đệm và tranh chấp CPU hoặc băng thông bộ nhớ có thể làm thời gian vượt mô hình. Kết quả gộp chưa tách được từng chi phí hoặc xác nhận thuật toán Gloo chọn trong mỗi lượt. [Mô hình ring](https://www.cs.fsu.edu/~xyuan/paper/09jpdc.pdf) · [Mã đo](gloo_allreduce.py) · [Kết quả thô](../../results/bonus/gloo_allreduce.json)
