#requires -Version 5.1
# 停止 Windows 上的 Whisper Factory（不会停止独立训练任务）。
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$PidFile = Join-Path $Root "webui.pid"
if (-not (Test-Path $PidFile)) { Write-Host "没有 PID 文件"; exit 0 }
$procId = [int](Get-Content $PidFile)
$process = Get-Process -Id $procId -ErrorAction SilentlyContinue
if ($process) {
    $cmdline = (Get-CimInstance Win32_Process -Filter "ProcessId=$procId").CommandLine
    if ($cmdline -notmatch "uvicorn app:app") {
        Write-Host "PID 不属于 Whisper Factory，拒绝停止" -ForegroundColor Red
        exit 1
    }
    Stop-Process -Id $procId -Force
    $process.WaitForExit(20000) | Out-Null
}
Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
Write-Host "Whisper Factory 已停止"
