#requires -Version 5.1
# 查询 Whisper Factory 健康状态（GPU、活动训练任务、推理引擎）。
$Port = if ($env:PORT) { $env:PORT } else { "7860" }
try {
    $response = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/api/health" -TimeoutSec 5
    $response | ConvertTo-Json -Depth 5
} catch {
    Write-Host "Whisper Factory 未运行或不可达：$($_.Exception.Message)" -ForegroundColor Red
    exit 1
}
