# 需求规格

## 目标

为当前维吾尔语/庭审 Whisper 工程提供类似 LLaMA-Factory 的可视化训练工作流，解决命令行训练无法直观查看 Loss、验证指标和推理效果的问题。

## 功能需求

| 编号 | 需求 | 验收方式 |
|---|---|---|
| FR-01 | 配置模型、train/eval JSONL、语言和文字体系 | 无效路径和空数据被阻止 |
| FR-02 | 配置全参数 Seq2Seq 训练超参数 | 配置持久化且 worker 使用相同值 |
| FR-03 | 启动/停止独立训练任务 | 页面不阻塞；任务状态落盘 |
| FR-04 | 实时查看日志和 Loss/CER/WER/LR/梯度 | JSONL、CSV、PNG 同步生成 |
| FR-05 | 固定清单评测和预测明细 | 返回百分制 CER/WER |
| FR-06 | 网页音频推理 | 返回文本、耗时和设备 |
| FR-07 | FastAPI 推理与任务接口 | `/docs` 可用，健康检查通过 |
| FR-08 | 自动化与真实模型测试 | 单元测试和 GPU smoke 均通过 |
| FR-09 | 通过 SeetaCloud 6006 端口公网渲染 | `/` 恢复原庭审页，`/train` 为训练台，`/v1/transcribe*` 保持可用 |

## 非功能需求

- 默认模型 `/root/model/ug-whisper-test-train3`；不修改原训练算法，ASR 服务仅调整页面挂载与路由组合。
- 训练使用 PyTorch，禁止 BF16 不可用时静默回退 CPU。
- 单 GPU 同时只允许一个训练任务；训练期间限制页面/API 推理，降低 OOM 风险。
- 密钥不写入源码；API Key 只从环境变量读取。
- 每轮训练配置、日志、指标和模型可追踪。

## 当前边界

当前聚焦单 GPU 全参数微调，不包含多机 DDP 和 LoRA 配置编辑器。ASR 支持 faster-whisper GPU 后端与 whisper.cpp CPU 后备后端；训练仍使用 PyTorch/Transformers。

## 公网集成设计

采用单 Uvicorn 进程组合：训练 API Router 和 Gradio Blocks 挂载到原 ASR 应用；容器 `6006` 对外服务，`/` 与 `/asr` 为原庭审识别页，`/train` 为训练 GUI，原识别 API 路径不变。`/train` 使用相对斜杠重定向，避免公网 HTTPS 和端口丢失。Gradio 遥测默认关闭。


# 2026-12-16 增量需求：原页面、公网启动与 GPU 修复

| 编号 | 需求 | 开发对应 | 验收方式 |
|---|---|---|---|
| FR-11 | 公网首页恢复原 30 分钟庭审 UI，训练台仍可访问 | `/`、`/asr` 使用原 `static/`；训练台移至 `/train` | 路由测试、真实浏览器布局/静态资源检查 |
| FR-12 | 固定公网地址一键、幂等启动和停止 | `start_public.sh`、`status_public.sh`、`stop_public.sh`，容器 6006 | 模拟进程完整生命周期、真实本地/公网健康检查 |
| FR-13 | 修复 RTX 6000D step 0 训练失败 | 统一 GPU 预检；cu128 torch/torchvision 安装器 | sm_120 实际 BF16 计算、1 step 全参数训练及推理 |
| FR-14 | 适配 4060/4090/5090 等设备且不按名称写死 | compute capability 与 arch list 检测 | sm_89/sm_120 单元测试；实机结果如实记录 |
| FR-15 | 系统盘不足不删除既有模型/训练产物 | 可配置 GPU 包和 pip 临时目录；启动时自动恢复 | 安装器模拟红绿测试、真实 `/dev/shm` 安装 |
| FR-16 | 30 分钟流式能力完整回归 | 保持 30 秒窗口/1 秒重叠和 NDJSON | 1800 秒、63 段、start/segment/done、0 error |
