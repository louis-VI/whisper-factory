# 测试报告

最终验收日期：2026-12-16（Asia/Shanghai）  
生产环境：SeetaCloud、NVIDIA RTX 6000D（sm_120）、PyTorch 2.7.1+cu128、faster-whisper/CTranslate2、Gradio 5.50.0。  
公网映射：HTTPS `:8443` → 容器 `0.0.0.0:6006`，单一 Uvicorn 进程。

## 1. 最终运行状态

```bash
cd /root/model/ug-whisper-test-train/service
bash start_public.sh   # 幂等启动
bash status_public.sh  # 本地与公网状态
bash stop_public.sh    # 停止本脚本管理的服务
```

最终服务 PID 为 `22478`，本地和公网 `/health` 均为 `ready`，设备为 CUDA，后端为 `faster-whisper`，最大音频 1800 秒。重复执行 `start_public.sh` 不创建第二个进程。当前服务日志中的 `Traceback`、`ERROR` 和启动失败标记均为 0。

入口：

- 庭审识别：<https://u661606-dlwqfl5ioxfqglmujtouiddeu2wxkvr9-7966e824316e.weste.seetacloud.com:8443/>
- 训练台：<https://u661606-dlwqfl5ioxfqglmujtouiddeu2wxkvr9-7966e824316e.weste.seetacloud.com:8443/train>

## 2. 自动化与真实 GPU 回归

| 验收项 | 最终结果 |
|---|---|
| ASR 单元/集成测试 | **22 passed，1 skipped**；跳过项为按需启用的 GPU 集成测试 |
| Whisper Factory 全量测试 | **25 passed**，报告 `artifacts/latest.json` |
| 真实全参数 BF16 训练 | `smoke-20261216-181825`，状态 `completed`，耗时 11.963 秒 |
| 训练后评测链路 | 1 条合成样本，CER 14.7368%，WER 36.3636%；仅验证链路，不代表真实庭审质量 |
| 公网短音频同步识别 | HTTP 成功，文本 151 字 |
| 公网短音频流式识别 | `start → segment → done`，文本 151 字 |
| 公网 1800 秒流式识别 | **63/63 段，1 start、1 done、0 error**，总耗时 45.286 秒 |
| 浏览器交互 | 上传、Canvas 波形、分段进度、结果展示、复制和下载已验收；复制内容与 151 字结果完全一致 |

ASR 测试命令：

```bash
cd /root/model/ug-whisper-test-train/service
export PYTHONPATH=/root/asr-runtime/gpu-py312-cu128:/root/asr-runtime/python-py312
/root/miniconda3/bin/python -m pytest -q \
  test_backends.py test_streaming.py test_public_launcher.py test_ui.py test_runtime_layout.py
```

训练与公网验收命令：

```bash
cd /root/whisper-factory
/root/miniconda3/bin/python scripts/run_tests.py
/root/miniconda3/bin/python scripts/model_smoke.py --no-save-final

cd /root/model/ug-whisper-test-train/service
set -a && source .env && set +a
export UG_ASR_BASE_URL=https://u661606-dlwqfl5ioxfqglmujtouiddeu2wxkvr9-7966e824316e.weste.seetacloud.com:8443
export EXPECTED_ASR_BACKEND=faster-whisper
/root/miniconda3/bin/python test_api.py
/root/miniconda3/bin/python test_long_audio.py
```

机器报告：`/root/whisper-factory/artifacts/latest.json`、`/root/model/ug-whisper-test-train/service/logs/api_test.json`、`logs/long_stream_test.json`。

## 3. 页面与接口验收

- `/`、`/asr` 返回原 30 分钟庭审流式识别工作台；`/train` 返回训练台。
- `/app.css`、`/app.js`、训练台和鉴权健康检查均由启动脚本自动检查。
- 未鉴权健康检查返回 401；合法请求返回 CUDA/RTX 6000D 和后端信息。
- 同步与 NDJSON 流式 API 均返回非空识别结果。
- 30 秒窗口、1 秒重叠、1800 秒上限及 63 段事件顺序均通过验证。
- 公网 `/train` 使用相对重定向 `/train/`，保留 HTTPS 和 `:8443`。

## 4. 本轮缺陷与红—绿记录

1. **GPU 运行环境**：通过 compute capability、CUDA arch list 和实际 BF16 矩阵计算检测，不按显卡名称写死；启动脚本可自动恢复缺失或不兼容的运行包。
2. **离线模型准备**：启动前检查 CT2 模型、离线 tokenizer、whisper.cpp 可执行文件及共享库，缺失时自动准备，避免启动后才下载 tokenizer。
3. **页面交互**：修复 Canvas 波形、流式状态、复制和下载；真实浏览器确认复制文本与识别结果完全一致。
4. **公网 `/train` 重定向**：最终重启时发现 Gradio/Starlette 生成绝对 HTTP 重定向并丢失 `:8443`。新增 `test_train_redirect_preserves_the_public_origin`，先确认失败，再将 `/train` 显式改为相对 `307 /train/`；专项测试及全量回归通过。

## 5. 结论与限制

自动启动、公网映射、原庭审页面、双后端运行环境、训练台、短音频和完整 30 分钟流式链路均已完成最终验收。测试中的长音频由法律合成音频循环生成，只用于验证链路、分段和性能，不能作为识别准确率或真实庭审压力测试结论。`/dev/shm` 在实例重启后会清空，再次执行 `start_public.sh` 会自动恢复所需运行包和转换模型。
