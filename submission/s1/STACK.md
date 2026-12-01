# STACK · máy đo S1

Lượt kiểm tra môi trường S1 xác nhận PyTorch nhận RTX 5060 qua CUDA. Bảng dưới đây ghi các phiên bản của đúng máy dùng để đo S1. [Kết quả kiểm tra môi trường](../../results/env.json)

| Tầng | Giá trị trên máy của tôi |
|---|---|
| Phần cứng GPU | NVIDIA GeForce RTX 5060, 8151 MiB, compute capability 12.0 (`sm_120`) |
| CPU / OS | AMD64, 12 CPU logic · Windows 11 |
| Driver NVIDIA | 617.42 |
| CUDA runtime (trong wheel PyTorch) | 12.8 |
| cuDNN | 91900 |
| Framework | torch 2.11.0+cu128 · Python 3.14.2 |

## Từ phần cứng đến PyTorch

```mermaid
flowchart BT
  GPU["RTX 5060 · sm_120 · 8151 MiB"] --> Driver["NVIDIA driver 617.42 · Windows 11"]
  Driver --> Runtime["CUDA runtime 12.8 · bản đi kèm wheel"]
  Runtime --> cuDNN["cuDNN · mã phiên bản 91900"]
  cuDNN --> Torch["PyTorch 2.11.0+cu128 · Python 3.14.2"]
```

Khi ResNet-18 chạy convolution, PyTorch có thể gọi cuDNN để thực hiện phép tính. CUDA runtime gửi lệnh thực thi kernel qua driver NVIDIA của Windows. Driver giao tiếp với RTX 5060, có đích kiến trúc `sm_120` tương ứng compute capability 12.0.

## Câu 1 · Wheel PyTorch build cho CUDA mới hơn mức driver hỗ trợ báo lỗi gì, ở tầng nào?

Lỗi nằm ở giao diện giữa CUDA runtime đi cùng wheel và driver NVIDIA cài trên máy. Nếu driver dưới mức runtime hỗ trợ, lúc khởi tạo CUDA có thể trả `cudaErrorInsufficientDriver` với thông báo `CUDA driver version is insufficient for CUDA runtime version`. PyTorch có thể báo lỗi khởi tạo hoặc cho thấy CUDA không khả dụng. Có thể cập nhật driver hoặc dùng wheel có runtime tương thích với cả driver lẫn GPU. [CUDA Runtime API](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__TYPES.html)

## Câu 2 · Image chỉ build cho `sm_90` chạy trên GPU của tôi (`sm_120`) sẽ ra sao?

Nếu image chỉ chứa cubin `sm_90`, lần gọi kernel đó trên `sm_120` có thể báo `no kernel image is available for execution on the device`. Cubin đòi hỏi cùng phiên bản chính của compute capability, trong khi hai đích lần lượt là 9.0 và 12.0. Nếu image có thêm PTX thông thường như `compute_90`, driver có thể biên dịch JIT cho `sm_120`. Khi build lại image, có thể đóng gói cả cubin `sm_120` và PTX tương thích. [NVIDIA Blackwell Compatibility Guide](https://docs.nvidia.com/cuda/blackwell-compatibility-guide/)
