#!/usr/bin/env python3
import sys
from pathlib import Path

# Allow both `python scripts/check_gpu.py` and installer invocation.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from whisper_factory.gpu import assert_gpu_compatible


if __name__ == "__main__":
    import json

    print(json.dumps(assert_gpu_compatible(), ensure_ascii=False, indent=2))