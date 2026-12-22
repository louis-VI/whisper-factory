#!/usr/bin/env bash
set -Eeuo pipefail
PORT="${PORT:-7860}"
/root/miniconda3/bin/python - <<PY
import json, urllib.request
with urllib.request.urlopen('http://127.0.0.1:$PORT/api/health', timeout=5) as response:
    print(json.dumps(json.load(response), ensure_ascii=False, indent=2))
PY
