# Báo cáo cá nhân · Lab 17

## 1. Thông tin học viên

| Mục | Thông tin |
|---|---|
| Họ và tên | Nguyen Trung Anh |
| MSSV | 2A202603413 |
| Lớp | K5 · L3/L4 · Track 2. Cần xác nhận mã lớp trên LMS nếu có. |
| Email học viên | Cần xác nhận email dùng để nộp bài. |
| Repo bài nộp | [K5-L3L4-Track2-DAY17-NguyenTrungAnh-2A202603413-GPU-Platform](https://github.com/Rising-Apocalypse/K5-L3L4-Track2-DAY17-NguyenTrungAnh-2A202603413-GPU-Platform) |
| Ngày học Day17 | Cần đối chiếu lịch lớp hoặc LMS. Các lượt đo và commit trong repo ghi ngày 01/12/2026 theo giờ Việt Nam. |
| Môi trường S1 | Windows 11, RTX 5060 8 GB, Python 3.14.2, PyTorch 2.11.0+cu128. [GPU env](../../results/env.json) |
| Môi trường S2 | macOS arm64, 8 CPU logic, Python 3.13.5. [Laptop env](../../results/local.json) |
| Nguồn S1 | Benchmark CUDA trên RTX 5060, hợp lệ theo harness. [S1 export](../../results/s1.json) |

## 2. Tóm tắt cách làm

Lab bắt đầu bằng việc đo thời gian chuẩn bị batch và xử lý trên RTX 5060. Sau khi chọn cấu hình GPU dựa trên throughput, độ trễ và agreement, phần S2 đo cách chạy phù hợp cho ba loại tác vụ và thử autoscale khi công việc chủ yếu chờ I/O. Phần S3 dùng các kết quả đó để đặt mức công suất ban đầu và chọn tín hiệu scale cho dịch vụ phân loại ảnh kiện hàng.

Bằng chứng CP1–CP4 đã có trong repo. CP5 đã có thiết kế và manifest kiểm tra được bằng script. Các giả định tải, công suất và độ trễ triển khai của S3 cần load test với ảnh kiện hàng thật. Bằng chứng mã S1 theo Git có bản starter và bản export `amp`, còn các tag trung gian có JSON benchmark và dấu vân tay source.

## 3. Kết quả và bằng chứng

### S1 · Một GPU

Baseline đạt 412 ảnh/s train và 3.202 ảnh/s inference. Profile ghi trung bình 3,03 ms chờ dữ liệu và 13,54 ms cho chuyển dữ liệu cộng tính toán mỗi bước. So với baseline, `amp` đạt 6,51× train và 8,75× inference, với agreement 99,65%, loss tail 1,747 và cold start 0,122 s. `workers4` tăng throughput train nhưng giảm throughput inference từ 3.202 còn 1.650 ảnh/s và tăng cold start từ 0,276 lên 11,315 s. [Stack](../../submission/s1/STACK.md) · [Phân tích tối ưu](../../submission/s1/OPTIMISE.md) · [S1 export](../../results/s1.json)

- [Profile baseline](../../results/s1/profile_baseline_summary.json) và [benchmark baseline](../../results/s1/bench_baseline.json).
- Benchmark từng cấu hình. [workers4](../../results/s1/bench_workers4.json) · [gpu_preproc](../../results/s1/bench_gpu_preproc.json) · [batch128](../../results/s1/bench_batch128.json) · [nosync](../../results/s1/bench_nosync.json) · [amp](../../results/s1/bench_amp.json) · [amp_nocl](../../results/s1/bench_amp_nocl.json).
- Mã của bản được export nằm trong commit `37a2f4f`. SHA của pipeline trong workspace khớp `bench_amp.json`. [Pipeline](../../lab/s1/pipeline.py)

### S2 · Cụm worker

Commit `3673960` lưu dự đoán cho 8 worker trước khi đo. Commit `96a9091` lưu matrix đủ 12/12 ô và bản export S2. Trong lượt này, chế độ nhanh nhất của W1 là processes (1,33×), của W2 là threads (4,10×) và của W3 là threads (7,77×), sát với async (7,65×). Dự đoán cho processes quá cao ở W1 và W2, còn ở W3 kết quả 6,08× gần với dự đoán 6,00×. Fit Amdahl từ thí nghiệm scaling riêng của W1 cho `s ≈ 0,124`. [Dự đoán](../../submission/s2/predictions.yaml) · [Matrix](../../results/s2/matrix.json) · [Scaling W1](../../results/s2/scale_w1_processes.json) · [FINDINGS](../../submission/s2/FINDINGS.md)

`python run.py s2 spawn` chạy thành công và trả tám giá trị bình phương theo thứ tự. Shard xử lý đủ 6.000 kiện đúng một lần trên 4 process, imbalance 1,023×. Hai policy mô phỏng dùng cùng seed `1927`. Queue tăng từ 290 lên 520 worker-giây nhưng giảm p95 chờ từ 204 xuống 0 s và giảm chi phí mô phỏng từ 46.676,8 còn 520,0. [Mã demo spawn](../../lab/s2/demo_spawn.py) · [Shard](../../results/s2/shard.json) · [Policy CPU](../../results/s2/autoscale_cpu_sim.json) · [Policy queue](../../results/s2/autoscale_queue_sim.json) · [S2 export](../../results/s2.json)

### S3 · Thiết kế scale

LogiX-VN là thiết kế phân loại ảnh kiện hàng cho 100 trạm, giả định đỉnh 300 request/s và p95 ≤ 200 ms. Tính ở đỉnh cần 4 replica gateway và 3 replica GPU. Thiết kế gồm tám mục về tải, nút thắt, sizing, kiến trúc, GPU, manifest, hỏng hóc và chi phí. [Design YAML](../../submission/s3/design.yaml) · [Thiết kế và sơ đồ](../../submission/s3/DESIGN.md)

- [Deployment và Service](../../submission/s3/manifests/classifier.yaml)
- [HPA](../../submission/s3/manifests/autoscaler.yaml)
- [Namespace, quota và disruption budget](../../submission/s3/manifests/quota-and-budget.yaml)

## 4. Quyết định kỹ thuật

- Chọn `amp` cho export vì có throughput cao nhất trong các lượt và p95 3,26 ms, với agreement cao hơn ngưỡng 98%. Dùng batch 128 để đo throughput cục bộ. Trong dịch vụ S3, chọn batch tối đa 16 và flush sau 10 ms để tránh đợi một batch lớn khi lưu lượng thấp. [Phân tích S1](../../submission/s1/OPTIMISE.md) · [Thiết kế S3](../../submission/s3/DESIGN.md)
- Giữ start method `spawn`, bảo vệ entry point bằng `if __name__ == "__main__"` và đưa hàm xử lý process lên cấp module để có thể pickle. Dùng semaphore cho I/O async và chọn tín hiệu backlog cho policy mô phỏng. Các thay đổi S2 nằm trong commit `3584083`. [Executor](../../lab/s2/executors.py) · [Policy](../../lab/s2/policy.py)
- Giá trị **15 yêu cầu trung bình trong tầng classifier ở giờ đỉnh** dùng định luật Little `L = λW = 300 request/s × 0,05 s`. Cả lưu lượng 300 request/s và thời gian lưu lại 50 ms đều là giả định thiết kế. Giữ nguyên lưu lượng và tăng thời gian trung bình lên 100 ms cho kết quả 30 yêu cầu trong tầng. Khi đo trên hệ thống thật, cần đo đồng thời độ trễ và tỷ lệ loại yêu cầu vì hàng đợi có giới hạn. [Sizing S3](../../submission/s3/DESIGN.md#3-sizing)

## 5. Khó khăn và cách xử lý

- Với `spawn`, process con import lại module. Hàm lồng hoặc lambda của runner không phù hợp để gửi cho worker bằng pickle, còn tạo pool ở cấp module dẫn đến vấn đề khởi tạo khi import. Sau khi chuyển callable lên cấp module và bảo vệ entry point, demo hoàn thành.
- Lượt matrix thử trong sandbox trả `PermissionError` ở W3 vì socket localhost bị hạn chế. Khi môi trường cho phép mở socket cục bộ, W3 chạy được cả bốn chế độ. Lượt lưu trong `96a9091` đạt đủ 12 ô và có dấu vân tay dự đoán khớp file trong `3673960`. [Matrix](../../results/s2/matrix.json)
- S1 dùng tập con CIFAR-10 từ bản mirror theo ghi chú chuẩn bị. Repo thiếu URL hoặc revision của mirror và chỉ lưu profile baseline. Số đo S1 phản ánh pipeline benchmark trên RTX 5060. [Giới hạn dữ liệu và benchmark](../../submission/s1/OPTIMISE.md#ghi-chú-nguồn-dữ-liệu-và-giới-hạn)

## 6. Tự đánh giá và khai báo AI

| Checkpoint | Kết quả tự kiểm |
|---|---|
| CP1 | Tệp MSSV và bằng chứng môi trường GPU/laptop có trong repo. Báo cáo môi trường xác nhận CUDA, spawn và IO đạt. |
| CP2 | Có 1 baseline và 6 lượt tối ưu hợp lệ, profile baseline và bản export `amp`. Git chỉ có bản starter và cấu hình export, chưa có commit mã từng tag. |
| CP3 | Dự đoán có commit trước matrix, matrix 12/12, demo spawn chạy được và đã fit Amdahl. |
| CP4 | Shard đủ và cân bằng, có hai replay policy và export S2. Kết quả seed ẩn để bộ chấm chính thức kiểm. |
| CP5 | Có tám phần thiết kế, ba manifest và checker 19/19. Công suất, SLO và cấu hình cluster cần kiểm thử triển khai. |

`python run.py status` báo 14/14. `python run.py grade` báo 67/67 điểm script công khai. Các ngưỡng GPU đang ở mức tạm thời, phần TA và vấn đáp do lớp chấm. [Score công khai](../../results/score_public.json) · [Rubric](../../RUBRIC.md)

**Khai báo AI.** Git ghi Claude Opus 5.5 là đồng tác giả các commit `37a2f4f` (S1), `3584083` (mã S2) và `96a9091` (kết quả S2). OpenAI Codex hỗ trợ soạn dự đoán S2, chạy thử matrix bằng CLI, tính speed-up và hệ số Amdahl từ JSON, soạn phần diễn giải S1/S2, đề xuất thiết kế và manifest S3 và biên tập bản nháp báo cáo này. Các bước kiểm tra trong phiên hỗ trợ gồm đối chiếu số đo và dấu vân tay dự đoán với JSON, chạy `s2 spawn`, `s3 check`, `status` và `grade`. Người nộp cần xác nhận phần đã tự kiểm chứng trước khi nộp.

## 7. Tài liệu tham khảo

- Đề, quy định và hướng dẫn tại repo. [Checkpoint](../../CHECKPOINTS.md) · [S1](../../docs/s1-gpu.md) · [S2](../../docs/s2-cluster.md) · [S3](../../docs/s3-design.md)
- CIFAR-10 gốc và quy cách dựng tập con của lab. [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) · [Mã chuẩn bị](../../lab/s1/prepare_data.py)
- Mã lỗi tương thích runtime/driver và khả năng chạy cubin/PTX trên Blackwell. [CUDA Runtime API](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__TYPES.html) · [Blackwell Compatibility Guide](https://docs.nvidia.com/cuda/blackwell-compatibility-guide/)
- GPU resource, readiness probe và autoscale bằng external metric. [GPU scheduling](https://kubernetes.io/docs/tasks/manage-gpus/scheduling-gpus/) · [Probes](https://kubernetes.io/docs/concepts/workloads/pods/probes/) · [HPA](https://kubernetes.io/docs/concepts/workloads/autoscaling/horizontal-pod-autoscale/)
