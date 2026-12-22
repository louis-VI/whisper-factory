# Whisper Factory 项目规则

## 项目概览

- 训练后端：PyTorch + Hugging Face Transformers `Seq2SeqTrainer`（Whisper 全参数微调）
- 界面：Gradio（`whisper_factory/webui.py`），API：FastAPI（`whisper_factory/api.py`）
- 语言：Python 3.12；平台：Windows 11 + Linux（SeetaCloud/AutoDL）双平台，禁止引入仅 Linux 可用的 API（如 `os.killpg`、`/proc`、`start_new_session` 无条件使用）

## Design System Rules（训练界面）

### 设计令牌

- 颜色、圆角、字号一律使用 `webui.py` CSS 中的 `--wf-*` 变量：
  - `--wf-primary` `#4f46e5`、`--wf-primary-dark` `#3730a3`（品牌靛蓝）
  - `--wf-success` `#059669`、`--wf-danger` `#dc2626`、`--wf-warning` `#d97706`（状态语义色）
  - `--wf-bg-soft` `#f5f7fb`、`--wf-border` `#e2e8f0`、`--wf-text` `#0f172a`、`--wf-muted` `#64748b`
  - `--wf-radius` `12px`
- 主题由 `build_theme()` 统一构造（`gr.themes.Soft`，indigo/sky/slate，Inter + Microsoft YaHei，JetBrains Mono/Consolas 等宽字体）；新增页面不得绕过 `build_theme()`
- IMPORTANT: 禁止在组件里硬编码十六进制颜色；语义状态（可用/失败/告警）必须使用 `--wf-success/danger/warning`

### 组件与布局

- 页头统一为 `#wf-header`（渐变品牌条 + `.wf-badge` 徽章），版本号取自 `whisper_factory.__version__`
- 运行环境卡片由 `environment_html()` 渲染（`.wf-env`），GPU 状态必须实时来自 `torch.cuda`，禁止写死
- 任务状态面板使用 `.wf-status-card` + Markdown 表格；日志框 `lines=20, max_lines=30, autoscroll=True`
- 区块标题用 `.wf-section-title`，辅助说明用 `.wf-hint`

### 不可破坏的契约（有测试守护）

- 训练表单 21 个输入组件的顺序必须与 `start_training` 的 `keys` 一致（`base_model ... resume_from_checkpoint`），`config_submission_js` 依赖该顺序
- 必须保留组件标签：`Max Steps`、`Learning Rate`、`当前/历史训练任务`
- 必须保留回调函数名：`job_table`、`choices`、`render_job`、`start_training`、`stop_training`、`validate_data`、`load_model`、`transcribe`、`evaluate`
- `GRADIO_ANALYTICS_ENABLED=False` 必须在 import gradio 之前设置

## 默认路径与环境变量

- 所有默认路径集中在 `whisper_factory/defaults.py`：`WHISPER_FACTORY_MODEL` / `WHISPER_FACTORY_OUTPUT` / `WHISPER_FACTORY_TRAIN_MANIFEST` / `WHISPER_FACTORY_EVAL_MANIFEST`
- Windows 默认基础模型：`D:\WST\ModelHub\asr_model\ug_asr`；Linux 服务器路径保持 `/root/...` 不变
- IMPORTANT: 新增路径默认值必须放进 `defaults.py` 并提供环境变量覆盖，禁止散落的硬编码路径

## 跨平台进程管理

- 训练子进程启动参数用 `jobs._spawn_kwargs()`（Windows: `CREATE_NEW_PROCESS_GROUP|CREATE_NO_WINDOW`；Linux: `start_new_session`）
- 停止训练用 `jobs._terminate_tree()`（Windows: `taskkill /T /F`；Linux: `killpg` TERM→KILL）
- 存活探测用 `JobManager._pid_running()`（Windows: `os.kill(pid, 0)` + CIM 命令行；Linux: `/proc/<pid>/cmdline`）

## GPU 规则

- GPU 自检统一走 `whisper_factory/gpu.py::assert_gpu_compatible()`（架构白名单 + BF16 实算自检）
- CUDA 不可用时训练必须拒绝并显式报错，禁止静默回退 CPU
- Windows 安装脚本：`scripts/install_gpu.ps1`（torch 2.7.1+cu128）；Linux：`scripts/install_gpu.sh`

## 测试

- 改动后运行 `python -m pytest`（`pytest.ini` 管理）；UI 改动必须保证 `tests/test_webui.py` 全绿
- 新功能按 需求→开发→测试 闭环：先写/改测试，再实现，最后真实 GPU 冒烟（`scripts/model_smoke.py`）
