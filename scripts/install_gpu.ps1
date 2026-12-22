#requires -Version 5.1
# 安装支持 RTX 40 系（sm_89）及更新架构的 CUDA 12.8 PyTorch，并做 GPU/BF16 自检。
# 用法：powershell -ExecutionPolicy Bypass -File scripts\install_gpu.ps1
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Python = if ($env:PYTHON) { $env:PYTHON } else { "python" }

Write-Host "==> 安装 CUDA 12.6 版 PyTorch (torch 2.7.1+cu126，包含 sm_89/Ada 内核) ..."
& $Python -m pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.7.1 torchvision==0.22.1
if ($LASTEXITCODE -ne 0) { throw "torch 安装失败" }

Write-Host "==> 安装其余依赖 ..."
& $Python -m pip install -r (Join-Path $Root "requirements.txt")
if ($LASTEXITCODE -ne 0) { throw "依赖安装失败" }

Write-Host "==> GPU / BF16 自检 ..."
& $Python (Join-Path $Root "scripts\check_gpu.py")
if ($LASTEXITCODE -ne 0) { throw "GPU 自检失败" }
Write-Host "==> 完成，可以运行 start.ps1 启动平台。"
