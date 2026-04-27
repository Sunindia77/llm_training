"""
Verify the LLM training environment: libraries, device availability, and a quick smoke test.
"""
import sys

def check(label, fn):
    try:
        result = fn()
        print(f"  [OK] {label}: {result}")
        return True
    except Exception as e:
        print(f"  [FAIL] {label}: {e}")
        return False

print("=" * 60)
print("LLM Training Environment Verification")
print("=" * 60)

print(f"\nPython: {sys.version}")

print("\n--- Library versions ---")
check("torch",        lambda: __import__("torch").__version__)
check("torchvision",  lambda: __import__("torchvision").__version__)
check("transformers", lambda: __import__("transformers").__version__)
check("datasets",     lambda: __import__("datasets").__version__)
check("tokenizers",   lambda: __import__("tokenizers").__version__)
check("numpy",        lambda: __import__("numpy").__version__)
check("matplotlib",   lambda: __import__("matplotlib").__version__)
check("tqdm",         lambda: __import__("tqdm").__version__)
check("accelerate",   lambda: __import__("accelerate").__version__)

print("\n--- Device detection ---")
import torch

cuda_available = torch.cuda.is_available()
print(f"  CUDA available : {cuda_available}")
if cuda_available:
    print(f"  CUDA version   : {torch.version.cuda}")
    print(f"  GPU count      : {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        print(f"  GPU {i}          : {props.name}  ({props.total_memory // 1024**2} MB)")
else:
    print("  NOTE: CUDA not available. Your GPU is AMD Radeon (requires NVIDIA for CUDA).")
    print("  Running on CPU. For AMD GPU acceleration install torch-directml once it")
    print("  supports Python 3.14, or consider cloud GPUs (Colab, Kaggle, Lambda).")

# Detect DirectML if present
try:
    import torch_directml
    dml_device = torch_directml.device()
    print(f"  DirectML device: {dml_device}  (AMD GPU acceleration active)")
except ImportError:
    print("  DirectML       : not installed (torch-directml unsupported on Python 3.14 yet)")

device = torch.device("cuda" if cuda_available else "cpu")
print(f"\n  Active device  : {device}")

print("\n--- Smoke test: matrix multiply on", device, "---")
a = torch.randn(512, 512, device=device)
b = torch.randn(512, 512, device=device)
c = torch.mm(a, b)
print(f"  Input shape    : {a.shape}")
print(f"  Output shape   : {c.shape}  [OK]")

print("\n--- Transformers tokenizer smoke test ---")
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("gpt2")
tokens = tok("Hello, LLM world!", return_tensors="pt")
print(f"  Token IDs      : {tokens['input_ids']}  [OK]")

print("\n" + "=" * 60)
print("Setup verification complete.")
print("=" * 60)
