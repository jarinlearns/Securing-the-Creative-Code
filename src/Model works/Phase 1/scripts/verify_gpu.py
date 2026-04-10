# scripts/verify_gpu.py
import torch

if torch.cuda.is_available():
    gpu_name = torch.cuda.get_device_name(0)
    print(f"✅ Success! PyTorch can see your GPU.")
    print(f"GPU Name: {gpu_name}")
else:
    print("❌ Error: PyTorch cannot detect your GPU.")
    print("Please ensure your NVIDIA drivers and the correct CUDA Toolkit are installed.")