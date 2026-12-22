#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PORT="${PORT:-6008}"
PID_FILE="${PID_FILE:-$ROOT/webui-public.pid}"
if [[ ! -f "$PID_FILE" ]]; then echo "公网服务 PID 文件不存在，无需停止"; exit 0; fi
PID="$(cat "$PID_FILE")"
if kill -0 "$PID" 2>/dev/null; then
  CWD="$(readlink -f "/proc/$PID/cwd" 2>/dev/null || true)"
  CMD="$(tr '\0' ' ' < "/proc/$PID/cmdline" 2>/dev/null || true)"
  if [[ "$CWD" != "$ROOT" || "$CMD" != *"uvicorn app:app"* || "$CMD" != *"--port $PORT"* ]]; then
    echo "PID $PID 不属于本项目的 $PORT 公网服务，拒绝停止" >&2; exit 1
  fi
  kill "$PID"
  for _ in $(seq 1 20); do kill -0 "$PID" 2>/dev/null || break; sleep 1; done
  if kill -0 "$PID" 2>/dev/null; then echo "进程 $PID 未在 20 秒内退出，未强制终止" >&2; exit 1; fi
fi
rm -f "$PID_FILE"
echo "Whisper Factory 公网服务已停止"
