#!/usr/bin/env bash
set -Eeuo pipefail

# SeetaCloud/AutoDL custom service: public HTTPS :8443 -> container :6008.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-/root/miniconda3/bin/python}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-6008}"
PUBLIC_URL="${PUBLIC_URL:-https://uu661606-dmt0dxw4vwtzt6wtss2etpe5hqzw4vpa-7966e824316e.weste.seetacloud.com:8443}"
PID_FILE="${PID_FILE:-$ROOT/webui-public.pid}"
LOG_FILE="${LOG_FILE:-$ROOT/logs/webui-public.log}"
CHECK_PUBLIC="${CHECK_PUBLIC:-1}"
START_TIMEOUT="${START_TIMEOUT:-60}"

mkdir -p "$ROOT/logs" "$(dirname "$PID_FILE")"
[[ -x "$PYTHON" ]] || { echo "Python 不存在或不可执行：$PYTHON" >&2; exit 1; }

pid_is_ours() {
  local pid="$1" cmd cwd
  [[ "$pid" =~ ^[0-9]+$ ]] || return 1
  kill -0 "$pid" 2>/dev/null || return 1
  cwd="$(readlink -f "/proc/$pid/cwd" 2>/dev/null || true)"
  [[ "$cwd" == "$ROOT" ]] || return 1
  cmd="$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null || true)"
  [[ "$cmd" == *"uvicorn app:app"* && "$cmd" == *"--port $PORT"* ]]
}

local_health() {
  "$PYTHON" - "$PORT" <<'PY' >/dev/null 2>&1
import json, sys, urllib.request
with urllib.request.urlopen(f"http://127.0.0.1:{sys.argv[1]}/api/health", timeout=3) as response:
    payload = json.load(response)
assert response.status == 200 and payload.get("status") in {"ok", "ready", "healthy"}
PY
}

public_health() {
  [[ "$CHECK_PUBLIC" == "1" ]] || return 0
  "$PYTHON" - "$PUBLIC_URL" <<'PY'
import json, sys, urllib.request
url = sys.argv[1].rstrip("/") + "/api/health"
request = urllib.request.Request(url, headers={"User-Agent": "whisper-factory-healthcheck/1.0"})
with urllib.request.urlopen(request, timeout=15) as response:
    payload = json.load(response)
assert response.status == 200 and payload.get("status") in {"ok", "ready", "healthy"}
print("公网健康检查通过：" + url)
PY
}

if [[ -f "$PID_FILE" ]]; then
  PID="$(cat "$PID_FILE")"
  if pid_is_ours "$PID"; then
    local_health || { echo "进程 $PID 存活但健康检查失败，请查看 $LOG_FILE" >&2; exit 1; }
    echo "Whisper Factory 公网服务已运行：http://127.0.0.1:$PORT PID=$PID"
    public_health
    echo "公网地址：$PUBLIC_URL"
    exit 0
  fi
  echo "清理失效或不属于本服务的 PID 文件：$PID_FILE"
  rm -f "$PID_FILE"
fi

cd "$ROOT"
echo "启动 Whisper Factory：0.0.0.0:$PORT"
nohup env PYTHONUNBUFFERED=1 GRADIO_ANALYTICS_ENABLED=False \
  "$PYTHON" -m uvicorn app:app --host "$HOST" --port "$PORT" --workers 1 \
  >> "$LOG_FILE" 2>&1 &
PID=$!
echo "$PID" > "$PID_FILE"

for ((elapsed=1; elapsed<=START_TIMEOUT; elapsed++)); do
  if ! kill -0 "$PID" 2>/dev/null; then
    rm -f "$PID_FILE"
    echo "启动失败，最近日志：" >&2
    tail -80 "$LOG_FILE" >&2
    exit 1
  fi
  if local_health; then
    echo "本地健康检查通过：http://127.0.0.1:$PORT/api/health PID=$PID"
    if ! public_health; then
      echo "本地服务正常，但公网验证失败。请确认平台自定义服务端口为 $PORT；服务保留运行以便排查。" >&2
      exit 1
    fi
    echo "Whisper Factory 公网启动成功：$PUBLIC_URL"
    echo "API 文档：$PUBLIC_URL/docs"
    exit 0
  fi
  sleep 1
done

echo "启动超时（${START_TIMEOUT}s），最近日志：" >&2
tail -80 "$LOG_FILE" >&2
exit 1
