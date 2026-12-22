#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
if [[ ! -f "$ROOT/webui.pid" ]]; then echo "没有 PID 文件"; exit 0; fi
PID="$(cat "$ROOT/webui.pid")"
if kill -0 "$PID" 2>/dev/null; then
  CMD="$(tr '\0' ' ' < "/proc/$PID/cmdline")"
  if [[ "$CMD" != *"uvicorn app:app"* ]]; then echo "PID 不属于 Whisper Factory，拒绝停止" >&2; exit 1; fi
  kill "$PID"
  for _ in $(seq 1 20); do kill -0 "$PID" 2>/dev/null || break; sleep 1; done
fi
rm -f "$ROOT/webui.pid"
echo "Whisper Factory 已停止"
