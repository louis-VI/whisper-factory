#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-/root/miniconda3/bin/python}"
PORT="${PORT:-6008}"
PUBLIC_URL="${PUBLIC_URL:-https://uu661606-dmt0dxw4vwtzt6wtss2etpe5hqzw4vpa-7966e824316e.weste.seetacloud.com:8443}"
PID_FILE="${PID_FILE:-$ROOT/webui-public.pid}"
CHECK_PUBLIC="${CHECK_PUBLIC:-1}"
[[ -f "$PID_FILE" ]] && echo "PID=$(cat "$PID_FILE")" || echo "PID 文件不存在"
"$PYTHON" - "$PORT" "$PUBLIC_URL" "$CHECK_PUBLIC" <<'PY'
import json, sys, urllib.request
port, public_url, check_public = sys.argv[1:]
with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=5) as response:
    print("LOCAL=" + json.dumps(json.load(response), ensure_ascii=False))
if check_public == "1":
    with urllib.request.urlopen(public_url.rstrip("/") + "/api/health", timeout=15) as response:
        print("PUBLIC=" + json.dumps(json.load(response), ensure_ascii=False))
print("PUBLIC_URL=" + public_url)
PY
