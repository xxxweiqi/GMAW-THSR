"""Use python -s -B -m mbgn_real.thermal_v4.<entry> from repository root."""
import sys
import os
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
# Load torch before opening the fallback path. Never import d2l binary wheels.
import torch
import torchvision

_fallback = Path(sys.prefix).parent / 'd2l/Lib/site-packages'
if sys.version_info[:2] == (3, 8) and _fallback.exists():
    sys.path.append(str(_fallback))
    try:
        import six, dateutil, yaml, pandas
    finally:
        sys.path.pop()
