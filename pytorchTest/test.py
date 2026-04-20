import torch

print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"CUDA version: {torch.version.cuda}")
print(f"cuDNN version: {torch.backends.cudnn.version()}")
print(f"GPU count: {torch.cuda.device_count()}")

for i in range(torch.cuda.device_count()):
    print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
    print(f"    Compute capability: {torch.cuda.get_device_capability(i)}")
    print(f"    Memory: {torch.cuda.get_device_properties(i).total_memory / 1e9:.1f} GB")

# Actually run a tensor op on GPU to confirm it works end-to-end
if torch.cuda.is_available():
    x = torch.rand(5000, 5000, device="cuda")
    y = torch.rand(5000, 5000, device="cuda")
    z = x @ y
    torch.cuda.synchronize()
    print(f"\nMatmul result shape: {z.shape}, device: {z.device}")
    print("GPU compute: OK")