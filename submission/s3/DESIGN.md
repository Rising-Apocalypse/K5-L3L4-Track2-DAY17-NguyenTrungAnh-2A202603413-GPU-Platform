# LogiX-VN · phân loại ảnh kiện hàng tại 100 trạm

## 1. Ứng dụng và tải

Nhân viên tại băng chuyền dùng nhãn gợi ý từ ảnh crop để phân luồng kiện. Một yêu cầu gồm ảnh JPEG, mã trạm, mã kiện và số thứ tự ảnh. Gateway xác thực, chặn ảnh quá lớn, kiểm khóa chống xử lý lặp và giải mã ảnh. Classifier resize, chuẩn hóa và chạy ResNet-18. Kết quả confidence thấp cần người vận hành xác nhận.

Thiết kế mở rộng từ cấu hình benchmark một máy lên 100 trạm. Giả định mỗi trạm gửi đến 3 ảnh/s trong 4 giờ cao điểm khi xe vào kho, cho đỉnh 300 request/s. Ngoài cao điểm giả định tổng 30 request/s trong 20 giờ, tương đương trung bình ngày 75 request/s và tỷ lệ đỉnh/trung bình 4×. SLO là p95 ≤ 200 ms từ lúc hệ thống nhận ảnh đến lúc trả nhãn để người vận hành còn thời gian xử lý. Theo dõi riêng tỷ lệ từ chối và quá hạn để số p95 của các request thành công phản ánh đúng chất lượng dịch vụ.

## 2. Nút thắt và bằng chứng

Ảnh đi qua ba loại công việc. Upload và chờ phản hồi là I/O. Giải mã JPEG và xác thực là CPU. Tiền xử lý theo batch và convolution là GPU. S1 cho thấy chuyển tiền xử lý lên GPU tăng inference từ 3.202 lên 5.128 ảnh/s ở batch 16. Cấu hình export AMP đạt 28.012 ảnh/s và 3,26 ms p95 mỗi batch trong benchmark cục bộ. Đây là bằng chứng cho việc tách bước CPU khỏi model và kiểm tra batching. Ảnh CIFAR-10 trong lab đại diện cho đường tính toán. Độ chính xác trên kiện hàng thật cần kiểm bằng ảnh đã gán nhãn tại kho. [S1 export](../../results/s1.json) · [Phân tích S1](../s1/OPTIMISE.md)

Ở replay S2, policy CPU có p95 chờ 204 s, còn policy queue có p95 chờ 0 s trên cùng trace. Matrix W3 cũng cho thấy threads và async đạt 7,62× và 7,33× khi chồng thời gian chờ socket. Gateway có thể xử lý I/O đồng thời, còn tăng replica classifier dựa vào hàng đợi và tốc độ ảnh đến. Các số mô phỏng S2 dùng để chọn tín hiệu theo dõi cho thiết kế. [S2 export](../../results/s2.json) · [Phân tích S2](../s2/FINDINGS.md)

## 3. Sizing

Một request hợp lệ ứng với một ảnh và đi qua cả hai tầng. Tải sizing là 300 request/s, `share = 1` cho mỗi tầng. `X` là công suất của một replica và `W` là thời gian trung bình ở tầng đó, gồm cả thời gian chờ thuộc tầng.

| Tầng | Cách đặt X | Mức sử dụng đích | Replica ở đỉnh | Little tại đỉnh |
|---|---|---:|---:|---:|
| Gateway CPU | Giả định 150 req/s cho 1 vCPU, tương đương 6,7 ms CPU/ảnh | 65% | ⌈300/(150 × 0,65)⌉ = 4 | 300 × 0,020 = 6 yêu cầu |
| Classifier GPU | Lấy 28.012/128 ≈ 219 batch-equivalent/s từ S1, giả định một ảnh mỗi lượt dispatch có chi phí như một batch đầy, rồi làm tròn xuống 200 req/s để lập kế hoạch | 70% | ⌈300/(200 × 0,70)⌉ = 3 | 300 × 0,050 = 15 yêu cầu |

Công suất gateway và các giá trị W là giả định. Công suất classifier 200 req/s là điểm khởi đầu cho phép thử có JPEG thật, HTTP và tải biến động. Nếu load test chỉ đạt 150 req/s/GPU trong SLO, sizing ở 70% sẽ tăng thành 3 GPU tại 300 req/s và đạt giới hạn 4 GPU ở 420 req/s. Nếu chỉ đạt 120 req/s/GPU, cần 4 GPU ngay ở tải thiết kế. [Thông số thiết kế](design.yaml)

Cold start S1 là 0,121823 s, tương ứng khoảng 37 ảnh đến trong khoảng đó ở đỉnh. Cho vận hành, giả định 0,5 s để gateway Ready và 8 s để classifier Ready trên node đã có image. Nếu cả tầng dừng phục vụ trong các khoảng đó thì có lần lượt 150 và 2.400 ảnh đến. Đây là số ảnh tới trong thời gian cold start, không phải kích thước hàng đợi cần cấp phát. Giữ ít nhất 2 replica Ready mỗi tầng, làm nóng replica thứ ba trước cao điểm và giới hạn 8 ảnh chờ mỗi gateway. Nếu tải tăng gấp ba lên 900 req/s, cả mức trần 4 GPU × 200 req/s cũng thiếu công suất. Gateway sẽ trả 429 cho yêu cầu vượt giới hạn hoặc bỏ crop đã cũ theo deadline.

## 4. Kiến trúc và autoscale

```mermaid
flowchart LR
  A["100 trạm · tải JPEG"] --> B["Gateway Deployment<br/>xác thực · giải mã · giới hạn tải"]
  B --> Q["Hàng đợi giới hạn<br/>tối đa 8 ảnh mỗi gateway"]
  Q --> S["ClusterIP Service"]
  S --> G["Classifier Deployment<br/>GPU · batch tối đa 16 · chờ tối đa 10 ms"]
  G --> B
  B --> D["Nhãn gợi ý hoặc kiểm thủ công"]
  B -. "CPU" .-> C["HPA gateway"]
  C -. "2–4 replica" .-> B
  Q -. "backlog và tốc độ ảnh đến" .-> H["HPA classifier"]
  H -. "2–4 replica" .-> G
```

Gateway scale theo CPU vì giải mã là phần tính toán của tầng này. HPA của classifier dùng tổng ảnh chờ, mục tiêu 5 ảnh mỗi replica, và tốc độ yêu cầu hợp lệ, mục tiêu 140 req/s mỗi replica. HPA lấy số replica cao nhất do hai tín hiệu đề xuất và giữ cửa sổ giảm 120 s để tránh co lại ngay giữa các đợt dồn ảnh. Lịch cao điểm làm nóng trước vì lấy mẫu metric và tạo pod cần thời gian. Model nạp trọng số, chạy ảnh kiểm tra và warm-up thành công rồi mới trả HTTP 200 từ `/readyz`. [Kubernetes HPA](https://kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/) · [Readiness probe](https://kubernetes.io/docs/concepts/workloads/pods/probes/)

## 5. GPU và phân bổ tài nguyên

Dùng RTX 5060 8 GB làm mốc vì S1 đo trên GPU này. Chọn một GPU vật lý dành riêng cho mỗi pod, sàn 2 GPU, 3 GPU ở đỉnh danh định và quota 4 GPU cho đột biến. Kiểm tra thiết bị, VRAM và SLO trên GPU thực tế trước khi chuyển sang loại khác. Bố trí replica trên các node khác nhau khi cụm đủ node để một lỗi node ảnh hưởng ít replica hơn. Cấu hình dedicated tránh nhiễu độ trễ do chia thời gian GPU. Phương án chia sẻ chỉ đáng xem xét sau phép thử đồng tải. [Kubernetes GPU scheduling](https://kubernetes.io/docs/tasks/manage-gpus/scheduling-gpus/)

Pool này phục vụ inference. ResourceQuota giới hạn namespace `logix-serving` ở 4 GPU. Nếu thêm team train, tách workload train sang node pool và namespace riêng. Khi có hàng đợi batch train liên nhóm, Kueue có thể quản quota batch riêng với quota inference.

## 6. Manifest

- Deployment và Service yêu cầu một GPU mỗi pod, expose cổng nội bộ và kiểm readiness sau khi load model. [classifier.yaml](manifests/classifier.yaml)
- HPA giữ 2–4 replica và scale theo hai external metric do gateway xuất và metrics adapter tổng hợp. [autoscaler.yaml](manifests/autoscaler.yaml)
- Namespace, quota GPU và PodDisruptionBudget cho gián đoạn tự nguyện. [quota-and-budget.yaml](manifests/quota-and-budget.yaml)

Đây là manifest thiết kế cho tầng thiết yếu. Triển khai cần image serving chứa model, ứng dụng triển khai contract của `/readyz`, NVIDIA device plugin, node có nhãn phù hợp và adapter xuất metric. Gateway và hệ thống theo dõi được mô tả trong kiến trúc. Kiểm tra trực tiếp trên cluster thuộc bước triển khai thử.

## 7. Hỏng hóc và phản ứng

| Hỏng hóc | Phát hiện | Phản ứng |
|---|---|---|
| Đồng loạt dồn ảnh từ nhiều trạm | P95 tuổi ảnh chờ trên 40 ms, hoặc tỷ lệ 429 trên 1% | Scale theo backlog, điều tiết gửi theo trạm, giữ ảnh mới nhất của cùng kiện và bỏ ảnh hết hạn. |
| Model mới làm GPU OOM hoặc trả nhãn sai trên ảnh kiểm tra | Theo dõi CUDA OOM, số pod Ready và lỗi ảnh kiểm tra lúc startup | Giữ pod lỗi ngoài Service, rollback model và giảm batch tối đa nếu OOM lặp lại. |
| Ánh sáng hoặc góc camera thay đổi | Tỷ lệ ảnh confidence thấp hoặc sai nhãn qua kiểm mẫu tăng theo trạm và ca | Chuyển ca thiếu chắc chắn qua kiểm thủ công, chỉnh lại camera và dùng ảnh có nhãn để đánh giá lại. |
| Mạng chập chờn khiến trạm gửi lại ảnh | Tỷ lệ khóa trùng và ảnh quá hạn tăng | Dùng khóa trạm, mã kiện và số thứ tự ảnh để trả lại kết quả đã lưu ngắn hạn hoặc gạt ảnh quá hạn. |

## 8. Chi phí và phương án rẻ hơn

Giả định 0,50 USD/GPU-giờ để lập ngân sách. Sàn 2 GPU suốt ngày là 48 GPU-giờ, đỉnh 3 GPU suốt ngày là 72 GPU-giờ. Với lịch 4 giờ đỉnh và 20 giờ thấp điểm, cần `3 × 4 + 2 × 20 = 52` GPU-giờ/ngày, tương đương 26 USD. Mẫu tải cho 6.480.000 request/ngày, tương đương khoảng **0,00401 USD/1.000 request** tiền GPU. Ước tính tính theo giờ GPU cấp cho pod, giả định hạ tầng có thể thu hồi GPU dư. Chi phí CPU, lưu trữ, mạng và GPU dự phòng trả phí riêng.

Phương án giảm sàn xuống 1 GPU ngoài cao điểm và bật 3 GPU theo lịch dùng `3 × 4 + 1 × 20 = 32` GPU-giờ, rẻ hơn khoảng 38,5% trong mẫu tải. Tải 30 req/s vẫn dưới công suất dự kiến của một GPU, nhưng lỗi node hoặc cold start ngoài lịch có thể làm mất toàn bộ phục vụ tự động. Khi đó trạm cần chuyển sang phân loại thủ công đến khi có pod Ready.
