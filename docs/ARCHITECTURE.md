# 架构与开发记录

## 技术选型

LLaMA-Factory 的 WebUI 使用 Gradio，因此本平台采用相同的低耦合 Python WebUI 路线，而不是另写前端。Whisper 训练继续使用 `WhisperForConditionalGeneration + Seq2SeqTrainer`。whisper.cpp 面向 GGML/GGUF 推理，不能替代该训练后端。

```text
SeetaCloud HTTPS :8443 → container :6006 → one Uvicorn process
  ├── /, /asr                 → original streaming court ASR page
  ├── /train                  → Gradio Whisper Factory
  │     ├── Train / Jobs ──> JobManager ──> train_worker subprocess
  │     │                                      ├── WhisperForConditionalGeneration
  │     │                                      ├── Seq2SeqTrainer / PyTorch / CUDA
  │     │                                      └── MetricsCallback → JSONL/CSV/PNG
  │     ├── Evaluate ──────> WhisperEngine → CER/WER + predictions
  │     └── Inference ─────> WhisperEngine → transcript
  ├── /v1/transcribe*         → original sync / NDJSON ASR APIs
  └── /api/*, /docs           → training JobManager / WhisperEngine / Swagger
```

生产环境不启动独立 `7860` 服务。`server.py` 将训练 Router 和 Gradio ASGI 应用组合进原 ASR FastAPI，保持原识别 API 路径不变；`/` 与 `/asr` 均保留原庭审页面，`/train` 通过相对重定向进入训练台，避免公网协议或端口丢失。Gradio 遥测默认关闭。

## 关键设计

1. **训练隔离**：Uvicorn/Gradio 只管理任务，训练在独立进程执行，避免 GPU 训练和音频解码阻塞 WebUI。
2. **指标事实源**：`MetricsCallback.on_log` 接收 Trainer 原始日志，统一导出 JSONL/CSV/PNG，页面只读取文件。
3. **故障可诊断**：worker 异常同时写入 `training.log` 和 `worker_result.json`；任务状态保存在 `job.json`。
4. **推理懒加载**：模型首次使用时加载，模型/语言/设备变化时重新加载。
5. **资源保护**：单训练任务、单 worker、checkpoint 默认保留 1 份；训练期间推理返回明确提示。

## 开发流程

1. 从现有 `src/train.py`、`src/speech.py`、`src/train_lora.py` 提取通用 Whisper 训练与指标逻辑。
2. 先编写配置、数据、指标、任务、API、WebUI 测试并确认空项目失败。
3. 实现核心模块并运行单元测试。
4. 实现训练 worker、推理引擎、FastAPI 和 Gradio。
5. 使用指定模型执行真实 1-step BF16 全参数训练，保存并重新加载 `final` 推理。
6. 启动平台，检查 /api/health、/docs 和 Gradio 页面，记录测试报告。
7. 组合到原 ASR 的单端口应用，执行公网 CUDA 同步/流式冒烟和真实浏览器验收。

