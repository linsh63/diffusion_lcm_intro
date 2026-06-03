import sys
import torch
import diffusers
import transformers
import accelerate
import peft

def gb(x):
    return x / 1024**3

print("Python:", sys.version)
print("PyTorch:", torch.__version__)
print("Torch CUDA runtime:", torch.version.cuda)
print("Diffusers:", diffusers.__version__)
print("Transformers:", transformers.__version__)
print("Accelerate:", accelerate.__version__)
print("PEFT:", peft.__version__)

print("CUDA available:", torch.cuda.is_available())
print("GPU count:", torch.cuda.device_count())

if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available. Check PyTorch CUDA wheel and NVIDIA driver.")

for i in range(torch.cuda.device_count()):
    prop = torch.cuda.get_device_properties(i)
    print(f"[GPU {i}] {prop.name}, capability={prop.major}.{prop.minor}, memory={gb(prop.total_memory):.2f} GB")

    with torch.cuda.device(i):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        x = torch.randn((1024, 1024), device="cuda", dtype=torch.float16)
        y = x @ x
        torch.cuda.synchronize()
        print(f"  matmul ok, mean={y.float().mean().item():.4f}, peak={gb(torch.cuda.max_memory_allocated(i)):.4f} GB")

print("Environment check passed.")