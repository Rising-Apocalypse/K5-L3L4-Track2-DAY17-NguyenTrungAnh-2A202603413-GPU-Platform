# OPTIMISE · S1

Số đo bên dưới được làm tròn từ [các benchmark S1](../../results/s1/) và [profile baseline](../../results/s1/profile_baseline_summary.json).

| tag | batch | workers | train img/s | loss tail | infer img/s | p50 ms | p95 ms | cold s | agreement |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 16 | 0 | 412 | 1.830 | 3202 | 2.02 | 4.77 | 0.276 | 1.000 |
| workers4 | 16 | 4 | 494 | 1.869 | 1650 | 2.72 | 5.00 | 11.315 | 1.000 |
| gpu_preproc | 16 | 0 | 700 | 1.915 | 5128 | 2.20 | 5.03 | 0.128 | 0.9965 |
| batch128 | 128 | 0 | 2242 | 1.790 | 20309 | 4.70 | 4.81 | 0.109 | 0.999 |
| nosync | 128 | 0 | 2292 | 1.790 | 20280 | 4.68 | 4.79 | 0.134 | 0.999 |
| **amp** (export) | 128 | 0 | 2679 | 1.747 | 28012 | 2.84 | 3.26 | 0.122 | 0.9965 |
| amp_nocl | 128 | 0 | 1449 | 1.747 | 26611 | 3.10 | 5.97 | 0.147 | 0.9965 |

## Phân tích từng lượt

### baseline

Bản gốc resize và chuẩn hóa từng ảnh trên CPU, dùng batch 16 và gọi `loss.item()` ở mỗi bước train. Profile ghi 3,03 ms chờ batch và 13,54 ms cho phần chuyển dữ liệu cộng tính toán. Phần gộp chiếm khoảng 82% tổng hai khoảng đo. Vì vậy, phép thử đầu tiên nhắm vào thời gian cấp batch dễ đo và các phép thử tiếp theo giảm lượng dữ liệu chuyển, tăng batch và thay đổi cách tính trên GPU.

### workers4

Tăng `NUM_WORKERS` từ 0 lên 4 để thử chuẩn bị ảnh song song. Train tăng 20% (412 → 494 ảnh/s). Inference giảm 48% (3.202 → 1.650 ảnh/s) và cold start tăng từ 0,276 lên 11,315 s. Với lượt inference ngắn, thời gian khởi tạo worker trên Windows và chuyển batch giữa các process có thể lấn át lợi ích từ việc chuẩn bị ảnh song song.
### gpu_preproc

Giữ batch 16 và 0 worker như baseline, rồi chuyển resize và chuẩn hóa sang GPU. Với ảnh RGB, đầu vào chuyển lên GPU giảm từ 48 KiB mỗi ảnh ở dạng `64 × 64 × 3` `float32` xuống 3 KiB ở dạng `32 × 32 × 3` `uint8`. Đây là kích thước tensor tính theo hình dạng và kiểu dữ liệu. Train tăng 70% và inference tăng 60%, trong khi p95 mỗi batch tăng từ 4,77 lên 5,03 ms. Phép đo p95 bao gồm bước tiền xử lý khi chạy trong `infer_step`, còn throughput phản ánh thời gian của cả lượt. Agreement là 99,65%.

### batch128

Sau `gpu_preproc`, tăng batch train và inference từ 16 lên 128 để phân bổ chi phí cố định mỗi batch cho nhiều ảnh hơn. Train tăng từ 700 lên 2.242 ảnh/s và inference từ 5.128 lên 20.309 ảnh/s. Batch chứa gấp 8 lần số ảnh, còn p50 mỗi batch tăng từ 2,20 lên 4,70 ms. Với dịch vụ online, thời gian gom batch cũng tính vào độ trễ của yêu cầu.

### nosync

`loss.item()` đọc một scalar từ GPU nên tạo một điểm đồng bộ mỗi bước train. Lượt `nosync` gom loss đã `detach` và chuyển về CPU cuối epoch. Train tăng 2,2% (2.242 → 2.292 ảnh/s) và loss tail giữ nguyên ở độ chính xác trong bảng. Inference chỉ lệch 0,15% throughput, phù hợp với phạm vi thay đổi ở vòng train.

### amp

Thử tăng tốc convolution với autocast FP16, `GradScaler` khi train và layout `channels_last`. So với `nosync`, cấu hình kết hợp này tăng throughput train 16,8% lên 2.679 ảnh/s, tăng inference 38,1% lên 28.012 ảnh/s và hạ p95 batch từ 4,79 xuống 3,26 ms. Agreement đạt 99,65% so với dự đoán tham chiếu, loss tail là 1,747 so với 1,830 ở baseline. Đây là tag được export với speed-up 6,51× train và 8,75× inference so với baseline. [Bản export](../../results/s1.json)

### amp_nocl

Lượt `amp_nocl` thử giữ AMP và quay về layout mặc định để xem có thể bỏ bước chuyển layout hay không. So với `amp`, train giảm 45,9%, inference giảm 5,0% và p95 tăng từ 3,26 lên 5,97 ms. Ở cùng batch và agreement, số đo nghiêng về `channels_last` cho cấu hình FP16 này. Cần đo lặp hai cấu hình để biết mức dao động giữa các lượt.

## Thay đổi không giúp gì

`workers4` không giúp inference trên máy đo. Throughput chỉ còn 51,5% baseline và cold start tăng khoảng 41 lần. Với dịch vụ cần khởi động nhanh, kết quả này giải thích vì sao cấu hình export giữ `NUM_WORKERS = 0`, dù 4 worker vẫn có lợi cho lượt train ở batch 16.

## Ghi chú nguồn dữ liệu và giới hạn

- Dữ liệu benchmark là tập con CIFAR-10, 10.000 ảnh train và 2.000 ảnh test. Theo ghi chú chuẩn bị, file NPZ được dựng từ mirror Hugging Face. Repo không lưu URL hoặc revision của mirror. Mã chuẩn bị chuẩn của lab quy định lấy mẫu cân bằng lớp với seed 17. [Nguồn CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) · [Mã chuẩn bị dữ liệu](../../lab/s1/prepare_data.py)
- Chỉ baseline có profile lưu lại. Cơ chế nêu cho các tag về sau là diễn giải từ mã, thông số và số benchmark. JSON giữ `pipeline_sha` từng lượt, còn lịch sử Git hiện chỉ lưu bản starter và mã export `amp` trong commit `37a2f4f`. Các chỉnh sửa trung gian được mô tả theo tên tag và cấu hình ghi lại.
- `amp` trong bảng dùng lượt đo lại cuối cùng. Mỗi hàng là một lượt benchmark. Throughput tính trên cả lượt inference. P95 tính từ thời gian `infer_step` đã đồng bộ, gồm tiền xử lý chạy trong hàm và bắt đầu sau khi chuyển đầu vào lên GPU. Với ít hơn 20 batch, harness dùng thời gian batch lớn nhất cho cột p95. Cold start bắt đầu khi dựng model từ state đã đọc và kết thúc sau batch đầu. [Mã benchmark](../../lab/s1/bench.py)
