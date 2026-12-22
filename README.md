<div align="center">
  <img src="docs/assets/logo.png" alt="Whisper Factory Logo" width="128">
  <h1>Whisper Factory</h1>
  <p>Whisper 语音识别模型可视化微调、评测与推理平台</p>
  <p><b>简体中文</b> | <a href="README_EN.md">English</a></p>
</div>
参考 LLaMA-Factory 的 Whisper 可视化训练、评测与推理平台。训练后端为 **PyTorch + Hugging Face Transformers `Seq2SeqTrainer`**，界面为 **Gradio**，推理同时提供 **FastAPI**。

## 功能

- Whisper Encoder–Decoder 全参数微调；BF16、梯度累积、梯度检查点、恢复训练。
- JSONL 数据校验与预览；支持 `none/latin/arabic` 文字体系。
- 独立训练子进程；启动、停止、历史任务与完整日志。
- 实时 Train/Eval Loss、CER、WER、LR、Gradient Norm 曲线；JSONL/CSV/PNG 持久化。
- 固定验证集 CER/WER 和逐条预测；网页音频上传/录音推理。
- FastAPI 健康检查、任务查询、停止和音频转写；Swagger 文档。
- 单元测试、API 测试、界面构建测试、后台任务测试和真实 GPU 模型冒烟测试。

## SeetaCloud 公网集成

生产集成入口为 `/root/model/ug-whisper-test-train/service/server.py`。容器 `6008` 同时提供：

- `/`：Whisper Factory 可视化训练、日志/Loss 曲线、评测和推理；
- `/asr`：30 分钟流式庭审识别页面；
- `/v1/transcribe`、`/v1/transcribe/stream`：原 ASR API；
- `/api/health`、`/api/jobs`、`/docs`：训练平台 API 和文档。

公网地址由 SeetaCloud 映射到 `0.0.0.0:6008`，无需再暴露 `7860`。

## Windows 一键启动（本机 GPU 训练）

前置：Windows 11 + NVIDIA 驱动（RTX 4060 Ti 及以上）+ Python 3.12。

```powershell
cd D:\WST\whisper-factory
powershell -ExecutionPolicy Bypass -File scripts\install_gpu.ps1   # 安装 CUDA 12.8 版 PyTorch 并自检
powershell -ExecutionPolicy Bypass -File start.ps1                 # 后台启动，默认 7860 端口
powershell -ExecutionPolicy Bypass -File status.ps1                # 查看 GPU / 活动任务状态
powershell -ExecutionPolicy Bypass -File stop.ps1                  # 停止平台（不影响独立训练任务）
```

打开 `http://127.0.0.1:7860`。默认基础模型为本机 `D:\WST\ModelHub\asr_model\ug_asr`，可用环境变量覆盖：`WHISPER_FACTORY_MODEL`、`WHISPER_FACTORY_OUTPUT`、`WHISPER_FACTORY_TRAIN_MANIFEST`、`WHISPER_FACTORY_EVAL_MANIFEST`。
## 一键启动

```bash
cd /root/whisper-factory
bash start.sh
```

打开 `http://服务器地址:7860`。AutoDL 可将实例的 `7860` 端口配置为自定义服务或 SSH 转发：

```bash
ssh -p <SSH端口> -L 7860:127.0.0.1:7860 root@<主机>
```

然后访问 `http://127.0.0.1:7860`。API 文档为 `/docs`，健康检查为 `/api/health`。

```bash
bash status.sh  # 状态
bash stop.sh    # 停止平台，不会停止独立训练任务
bash start.sh   # 再次启动后可恢复查看任务
```

## 数据格式

每行一个 JSON 对象：

```json
{"id":"sample-001","audio_path":"/absolute/path/audio.wav","text":"参考文本","duration":8.3,"domain":"my_dataset"}
```

要求：`audio_path` 和 `text` 必填；音频可被 librosa/soundfile 解码；训练使用 `[0.5, 30)` 秒样本。建议预先划分 train/dev/test，禁止训练集与测试集音频泄漏。

## 页面使用

1. **训练 Train**：模型目录默认 `/root/model/ug-whisper-test-train3`，填写 train/eval manifest，先校验数据，再启动。
2. **实时输出**：选择任务，页面每 3 秒刷新日志和曲线。
3. **评测 Evaluate**：将模型目录改为 `outputs/<任务>/final`，计算 CER/WER 并查看预测。
4. **推理 Inference**：上传或录音，查看文本、耗时和设备。训练运行时暂停 GPU 推理，防止 OOM。

Whisper 没有原生 Uyghur Token 时沿用基线的 `uzbek`，这只是语言控制 Token，不会把文字转换成乌兹别克语。法律合成数据指标不能宣称为真实庭审指标。

## 训练输出

```text
outputs/<run_name>/
├── run_config.json
├── job.json
├── training.log
├── data_validation.json
├── metrics.jsonl
├── metrics.csv
├── curves.png
├── trainer_state.json
├── run_summary.json
├── checkpoints/
└── final/
```

## API 示例

```bash
curl http://127.0.0.1:7860/api/health
curl -F 'file=@/path/audio.wav' -F 'model_path=/root/model/ug-whisper-test-train3' \
  http://127.0.0.1:7860/api/v1/transcribe
```

可选设置 `WHISPER_FACTORY_API_KEY`；设置后，停止任务和转写 API 需要 `X-API-Key`。

## 测试

```bash
cd /root/whisper-factory
/root/miniconda3/bin/python scripts/run_tests.py
# 真实模型：1 step 全参数 BF16 训练、保存 final、加载 final 并推理评测
/root/miniconda3/bin/python scripts/run_tests.py --model-smoke
```

报告在 `artifacts/latest.json`，详细验收见 `docs/TEST_REPORT.md`。模型冒烟测试会写入约 1 GB 最终模型，请预留磁盘。

## 与 whisper.cpp 的边界

whisper.cpp 是 GGML/GGUF 推理项目，不提供本流程所需的 Transformers 全参数训练。本平台保留 PyTorch 训练和 FastAPI 推理，不把 whisper.cpp 强行加入关键链路；后续可独立增加 GGUF 转换与 whisper.cpp 基准测试。

## 当前实例公网一键启动（6008）

```bash
cd /root/whisper-factory
bash start_public.sh
```

公网地址：https://uu661606-dmt0dxw4vwtzt6wtss2etpe5hqzw4vpa-7966e824316e.weste.seetacloud.com:8443

状态与停止分别使用 `bash status_public.sh`、`bash stop_public.sh`。详细说明见 [docs/PUBLIC_STARTUP.md](docs/PUBLIC_STARTUP.md)，验收记录见 [docs/PUBLIC_TEST_REPORT.md](docs/PUBLIC_TEST_REPORT.md)。
