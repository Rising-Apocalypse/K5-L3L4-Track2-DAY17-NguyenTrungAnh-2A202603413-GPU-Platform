# FINDINGS · S2

## 1. Dự đoán so với đo ở 8 worker

Commit `3673960` lưu dự đoán trước phép đo. Bảng đối chiếu với matrix trong commit `96a9091`. Speed-up bằng thời gian tuần tự chia cho thời gian của từng chế độ trên cùng workload. Mốc tuần tự của W1, W2 và W3 lần lượt là 2,147 s, 1,654 s và 5,979 s. Cột nhận xét dùng ngưỡng sai lệch 10%, tính theo `(đo − dự đoán) / dự đoán`. [Dự đoán](predictions.yaml) · [Matrix đủ 12 ô](../../results/s2/matrix.json)

| Ô | Dự đoán | Đo | Lệch | Nhận xét |
|---|---:|---:|---:|---|
| W1 threads | 0,95× | 0,93× | −2,0% | Gần. Vòng lặp giữ GIL và thêm chi phí điều phối thread. |
| W1 processes | 4,00× | 1,33× | −66,8% | Ước lượng cao. Chỉ có 16 tác vụ, nên thời gian mở pool và phân việc có thể chiếm phần đáng kể. |
| W1 async | 1,00× | 0,87× | −12,8% | Ước lượng cao. Chạy các hàm CPU đồng bộ qua coroutine thêm chi phí điều phối mà vẫn chỉ có một luồng tính. |
| W2 threads | 4,50× | 4,10× | −8,9% | Gần. Hàm SHA-256 nhả GIL khi băm khối lớn. |
| W2 processes | 3,50× | 1,22× | −65,1% | Ước lượng cao. Lượt đo gồm thời gian `spawn` và gửi 16 tác vụ sang các process con. |
| W2 async | 1,00× | 1,30× | +29,6% | Đo cao hơn dự đoán. Hàm băm chạy đồng bộ trên event loop, nên cần đo lặp để kiểm tra chênh lệch thời gian. |
| W3 threads | 7,00× | 7,77× | +11,1% | Ước lượng thấp. Kết quả gần mốc 8× của mô hình chồng thời gian chờ, cao hơn mức 7× đã dự trù chi phí. |
| W3 processes | 6,00× | 6,08× | +1,3% | Gần. Nhiều process cùng chờ socket, trong khi thời gian mở pool vẫn tính vào lượt đo. |
| W3 async | 7,40× | 7,65× | +3,4% | Gần. `Semaphore(8)` cho phép tối đa tám yêu cầu chờ cùng lúc trên một event loop. |

Bốn ô nằm trong ngưỡng 10%. Hai lệch lớn nhất là `processes` trên W1 và W2. Cả hai có 16 tác vụ, nên dự đoán ban đầu đã đánh giá thấp phần chi phí cố định của một lượt pool ngắn. Matrix chỉ ghi tổng thời gian, nên cần đo riêng thời gian khởi tạo và xử lý để biết mỗi phần đóng góp bao nhiêu. Ô W2 `async` mất 1,276 s so với 1,654 s tuần tự, dù hai đường đều gọi hàm băm đồng bộ trên một luồng. Chênh lệch này cần đo lặp, có thể đảo thứ tự chạy để kiểm tra ảnh hưởng của điều kiện đo. Với W3, cả `threads` và `async` đều chồng thời gian chờ giữa các socket. `threads` đạt 7,77×, nhanh hơn `async` khoảng 12 ms trong lượt này. [Runner](../../lab/s2/executors.py) · [Mã đo](../../lab/s2/measure.py)

## 2. Amdahl cho W1 với processes

| Process | Thời gian (s) | Speed-up S(n) | Hiệu suất S(n)/n |
|---:|---:|---:|---:|
| 1 | 2,37 | 1,00× | 100% |
| 2 | 1,30 | 1,82× | 91% |
| 4 | 0,74 | 3,20× | 80% |
| 8 | 0,63 | 3,76× | 47% |

Fit Amdahl bằng bình phương tối thiểu trên thời gian chuẩn hóa `T(n)/T(1) = 1/n + s(1−1/n)`, dùng thời gian chưa làm tròn ở các mốc 2, 4 và 8 process. Với `x = 1−1/n` và `y = T(n)/T(1)−1/n`, hệ số `s = Σxy/Σx² ≈ 0,124`. [Kết quả scaling](../../results/s2/scale_w1_processes.json)

Hệ số 12,4% mô tả phần thời gian mà mô hình xem là khó giảm bằng cách thêm process. Với phép đo này, hệ số có thể phản ánh cả chi phí khởi tạo và chia việc. Giới hạn lý thuyết của đường fit là khoảng `1/s ≈ 8,1×`. Trong số đo thực tế, tăng từ 4 lên 8 process chỉ rút được 0,110 s và hiệu suất giảm từ 80% còn 47%. Thí nghiệm scaling dùng thời gian của một process làm mốc, còn matrix dùng thời gian của hàm tuần tự ở một lượt đo riêng.

## 3. Policy CPU và policy queue

Hai policy dùng chung seed `1927`, cùng cold start `0,121823 s` lấy từ S1 và xử lý đủ 2.294 tác vụ. Các giá trị dưới đây là kết quả replay mô phỏng. [Policy CPU](../../results/s2/autoscale_cpu_sim.json) · [Policy queue](../../results/s2/autoscale_queue_sim.json)

| Policy | P95 chờ (s) | Worker-giây | Tỷ lệ chờ quá 2 s | Chi phí mô phỏng |
|---|---:|---:|---:|---:|
| CPU | 204,0 | 290 | 95,6% | 46.676,8 |
| Queue | 0,0 | 520 | 0,0% | 520,0 |

Trong mô phỏng, worker I/O bận tối đa chỉ dùng 15% CPU, thấp hơn mục tiêu 60%. Vì vậy policy CPU giữ 1 worker dù hàng đợi lên đến 1.682 tác vụ. Policy queue dựa vào tải ước lượng và lượng việc chờ để tính thêm công suất. Nó tính cả worker đang khởi động khi xác định số worker hiện có và chờ 10 s trước khi giảm số lượng. Trên trace này, policy đổi số worker 12 lần, có tối đa 11 worker Ready và giữ hàng đợi tối đa ở 31 tác vụ. [Policy](../../lab/s2/policy.py) · [Mô phỏng](../../lab/s2/sim.py)

Policy queue dùng thêm 230 worker-giây (+79,3%) và giảm chi phí 98,9% trên trace này. Công thức chấm cộng 0,2 đơn vị cho mỗi giây tác vụ chờ quá SLO, nên phần phạt của CPU là `0,2 × 231.934 = 46.386,8` và queue có phần phạt bằng 0. Kết quả p95 bằng 0 là theo bước mô phỏng 1 s và chỉ đo thời gian chờ bắt đầu xử lý. [Bản tổng hợp S2](../../results/s2.json)
