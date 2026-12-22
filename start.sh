#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
PYTHON="${PYTHON:-/root/miniconda3/bin/python}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8860}"
mkdir -p "$ROOT/logs"
if [[ -f "$ROOT/webui.pid" ]] && kill -0 "$(cat "$ROOT/webui.pid")" 2>/dev/null; then
  echo "Whisper Factory 已运行：http://127.0.0.1:$PORT PID=$(cat "$ROOT/webui.pid")"
  exit 0
fi
cd "$ROOT"
nohup "$PYTHON" -m uvicorn app:app --host "$HOST" --port "$PORT" --workers 1 >> logs/webui.log 2>&1 &
PID=$!
echo "$PID" > webui.pid
for _ in $(seq 1 60); do
  if ! kill -0 "$PID" 2>/dev/null; then
    echo "启动失败，最近日志：" >&2; tail -80 logs/webui.log >&2; exit 1
  fi
  if "$PYTHON" -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:$PORT/api/health', timeout=2)" >/dev/null 2>&1; then
    echo "Whisper Factory 启动成功：http://127.0.0.1:$PORT PID=$PID"
    echo "API 文档：http://127.0.0.1:$PORT/docs"
    exit 0
  fi
  sleep 1
done
echo "启动超时，最近日志：" >&2; tail -80 logs/webui.log >&2; exit 1
