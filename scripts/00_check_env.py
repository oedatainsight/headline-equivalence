"""Step 0 check: confirm Python, key libraries and the Apple GPU (MPS) are ready."""
import platform, sys

print(f"Python      {sys.version.split()[0]}  ({platform.machine()})")
assert sys.version_info[:2] >= (3, 12), "Need Python 3.12 or newer"

import numpy, pandas, sklearn, torch, transformers, fastapi, mlflow
for m in (numpy, pandas, sklearn, torch, transformers, fastapi, mlflow):
    print(f"{m.__name__:<12}{m.__version__}")

mps = torch.backends.mps.is_available()
print(f"Apple GPU (MPS) available: {mps}")
if mps:
    x = torch.ones(3, device="mps")
    print("MPS test tensor:", (x * 2).tolist())
print("\nStep 0 OK" if mps else "\nStep 0 OK (CPU only: training will be slow)")
