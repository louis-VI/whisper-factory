"""Design-system driven Gradio UI for Whisper Factory.

设计约定见项目根目录 AGENTS.md《Design System Rules》：
- 设计令牌集中在 CSS 变量（--wf-*），组件禁止硬编码色值；
- 训练页保持 config_inputs 的 21 个参数与顺序不变（测试与 API 依赖该契约）；
- 所有状态徽章使用 .wf-badge 体系，曲线、日志、任务表复用统一卡片样式。
"""
import json
import os
from datetime import datetime
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr

from . import __version__
from .config import TrainConfig
from .data import validate_manifest
from .defaults import (default_base_model, default_eval_manifest,
                       default_train_manifest)
from .metrics import load_metric_rows, plot_metrics

DEFAULT_MODEL = default_base_model()
DEFAULT_TRAIN = default_train_manifest()
DEFAULT_EVAL = default_eval_manifest()
JOB_HEADERS = ["任务", "状态", "PID", "开始时间", "结束时间", "错误"]
LANGUAGES = ["uzbek", "uyghur", "chinese", "english", "auto"]
SCRIPTS = ["latin", "arabic", "none"]

CSS = """
:root {
  --wf-primary: #4f46e5;
  --wf-primary-dark: #3730a3;
  --wf-bg-soft: #f5f7fb;
  --wf-border: #e2e8f0;
  --wf-text: #0f172a;
  --wf-muted: #64748b;
  --wf-success: #059669;
  --wf-danger: #dc2626;
  --wf-warning: #d97706;
  --wf-radius: 12px;
}
#wf-header {
  display: flex; align-items: center; justify-content: space-between;
  gap: 16px; padding: 20px 28px; margin-bottom: 14px;
  background: linear-gradient(120deg, #1e1b4b 0%, #3730a3 55%, #4f46e5 100%);
  border-radius: var(--wf-radius); color: #fff;
  box-shadow: 0 8px 24px rgba(49, 46, 129, 0.25);
}
#wf-header h1 { font-size: 26px; margin: 0; letter-spacing: 0.5px; color: #fff; }
#wf-header .wf-subtitle { color: #c7d2fe; margin: 6px 0 0; font-size: 13px; }
#wf-header .wf-badges { display: flex; gap: 8px; flex-wrap: wrap; justify-content: flex-end; }
.wf-badge {
  display: inline-block; padding: 4px 12px; border-radius: 999px;
  font-size: 12px; font-weight: 600; line-height: 1.6;
  background: rgba(255, 255, 255, 0.14); color: #e0e7ff;
  border: 1px solid rgba(255, 255, 255, 0.25); white-space: nowrap;
}
.wf-env { padding: 12px 16px; border: 1px solid var(--wf-border); border-radius: var(--wf-radius);
  background: var(--wf-bg-soft); font-size: 13px; color: var(--wf-text); }
.wf-env b { color: var(--wf-primary-dark); }
.wf-status-card { border: 1px solid var(--wf-border); border-radius: var(--wf-radius);
  padding: 14px 16px; background: #fff; }
.wf-status-card table { width: 100%; border-collapse: collapse; font-size: 13px; }
.wf-status-card td { padding: 4px 8px; border-bottom: 1px solid var(--wf-bg-soft); }
.wf-status-card td:first-child { color: var(--wf-muted); width: 40%; }
.wf-section-title { font-size: 15px; font-weight: 700; color: var(--wf-text);
  margin: 4px 0 2px; letter-spacing: 0.3px; }
.wf-hint { font-size: 12px; color: var(--wf-muted); }
footer { display: none !important; }
"""


def build_theme():
    return gr.themes.Soft(
        primary_hue=gr.themes.colors.indigo,
        secondary_hue=gr.themes.colors.sky,
        neutral_hue=gr.themes.colors.slate,
        radius_size=gr.themes.sizes.radius_md,
        text_size=gr.themes.sizes.text_md,
        font=[gr.themes.GoogleFont("Inter"), "Microsoft YaHei", "system-ui", "sans-serif"],
        font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "Consolas", "monospace"],
    )


def environment_html():
    """渲染运行环境卡片：GPU / PyTorch / CUDA / 默认模型。"""
    try:
        import torch
        if torch.cuda.is_available():
            gpu = torch.cuda.get_device_name(0)
            capability = ".".join(str(p) for p in torch.cuda.get_device_capability(0))
            vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            cuda_text = f"{gpu} · sm_{capability.replace('.', '')} · {vram:.0f} GB VRAM"
            cuda_badge = "<span style='color:#059669;font-weight:700'>● GPU 可用</span>"
        else:
            cuda_text = "未检测到 CUDA 设备，训练将被拒绝（不会静默回退 CPU）"
            cuda_badge = "<span style='color:#dc2626;font-weight:700'>● 仅 CPU</span>"
        torch_text = f"PyTorch {torch.__version__} / CUDA {torch.version.cuda or 'N/A'}"
    except Exception as exc:  # pragma: no cover - torch 未安装时的兜底
        cuda_text, cuda_badge, torch_text = str(exc), "<span style='color:#dc2626;font-weight:700'>● 异常</span>", "-"
    return (
        "<div class='wf-env'>"
        f"<b>运行环境</b>　{cuda_badge}<br>"
        f"GPU：<code>{cuda_text}</code><br>"
        f"框架：<code>{torch_text}</code><br>"
        f"默认模型：<code>{DEFAULT_MODEL}</code>"
        "</div>"
    )


def config_submission_js(components):
    """Submit the current DOM values, including the input edited immediately before clicking."""
    input_indexes = {
        str(component._id): index
        for index, component in enumerate(components)
        if isinstance(component, (gr.Textbox, gr.Number))
    }
    # Gradio snapshots input values before running this hook. Return an updated
    # snapshot instead of merely blurring the field after the old one was made.
    return f"""(...args) => {{
        const active = document.activeElement;
        if (active instanceof HTMLElement) active.blur();
        const inputIndexes = {json.dumps(input_indexes)};
        for (const [componentId, index] of Object.entries(inputIndexes)) {{
            const root = document.getElementById(`component-${{componentId}}`);
            const field = root?.querySelector("input, textarea");
            if (!field) continue;
            if (field.type === "number") {{
                args[index] = field.value === "" ? null : Number(field.value);
            }} else {{
                args[index] = field.value;
            }}
        }}
        return args;
    }}"""


def create_webui(manager, engine):
    def job_table():
        return [[row["run_name"], row["status"], row.get("pid"), row["started_at"],
                 row.get("ended_at") or "", row.get("error", "")] for row in manager.list()]

    def choices(value=None):
        names = [row["run_name"] for row in manager.list()]
        run_selector.choices = [(name, name) for name in names]
        return gr.update(choices=names, value=value if value in names else (names[0] if names else None))

    def render_job(run_name):
        jobs = manager.list()
        if not run_name and jobs:
            run_name = jobs[0]["run_name"]
        if not run_name:
            return "### 暂无训练任务\n请先配置并启动训练。", "日志尚未生成。", plot_metrics([])
        try:
            job = manager.get(run_name)
            rows = load_metric_rows(job["output_dir"] / "metrics.jsonl")
            latest = rows[-1] if rows else {}
            status = (f"### {run_name} · `{job['status']}`\n\n"
                      f"| 指标 | 值 | 指标 | 值 |\n|---|---|---|---|\n"
                      f"| PID | `{job.get('pid')}` | 当前 Step | `{latest.get('step', '-')}` |\n"
                      f"| Train Loss | `{latest.get('loss', '-')}` | Eval Loss | `{latest.get('eval_loss', '-')}` |\n"
                      f"| Eval CER | `{latest.get('eval_cer', '-')}` | Eval WER | `{latest.get('eval_wer', '-')}` |\n"
                      f"| Learning Rate | `{latest.get('learning_rate', '-')}` | Grad Norm | `{latest.get('grad_norm', '-')}` |\n\n"
                      f"输出目录：`{job['output_dir']}`\n"
                      + (f"\n**错误：** {job['error']}" if job.get("error") else ""))
            return status, manager.logs(run_name), plot_metrics(rows)
        except Exception as exc:
            return f"读取任务失败：{exc}", "", plot_metrics([])

    def start_training(*values):
        keys = ["base_model", "train_manifest", "eval_manifest", "run_name", "language", "text_script",
                "max_steps", "batch_size", "eval_batch_size", "gradient_accumulation", "learning_rate",
                "warmup_steps", "logging_steps", "eval_steps", "save_steps", "num_beams", "workers", "seed",
                "bf16", "gradient_checkpointing", "resume_from_checkpoint"]
        submitted = ""
        try:
            config = TrainConfig(**dict(zip(keys, values)))
            submitted = f"本次提交参数：Max Steps={config.max_steps}，Learning Rate={config.learning_rate}。"
            job = manager.start(config)
            return (f"✅ 训练已启动：`{config.run_name}`，PID=`{job['pid']}`。\n\n"
                    f"{submitted}下方会自动刷新日志和曲线。", choices(config.run_name))
        except Exception as exc:
            return f"❌ 启动失败：{exc}\n\n{submitted}", choices()

    def stop_training(run_name):
        if not run_name:
            return "请先选择任务。"
        try:
            job = manager.stop(run_name)
            return f"任务 `{run_name}` 当前状态：`{job['status']}`"
        except Exception as exc:
            return f"停止失败：{exc}"

    def validate_data(train_path, eval_path):
        train = validate_manifest(train_path)
        evaluation = validate_manifest(eval_path)
        preview = train["preview"]
        return {"train": train, "eval": evaluation}, preview

    def load_model(model_path, language, device, bf16):
        try:
            return engine.load(model_path, language, "transcribe", device, bf16)
        except Exception as exc:
            return {"loaded": False, "error": str(exc)}

    def transcribe(audio_path, model_path, language, beams, device, bf16):
        if not audio_path:
            return "请先上传或录制音频。", {}
        if manager.active_job():
            return "训练正在运行，为避免 GPU 显存不足，请训练完成后再推理。", {}
        try:
            result = engine.transcribe(audio_path, model_path, language, "transcribe", int(beams), device, bf16)
            return result["text"], result
        except Exception as exc:
            return f"推理失败：{exc}", {"error": str(exc)}

    def evaluate(manifest, model_path, language, script, limit, beams, device, bf16):
        if manager.active_job():
            return {"error": "训练正在运行，请训练完成后再评测"}, []
        try:
            result = engine.evaluate(manifest, model_path, language, "transcribe", script,
                                     int(limit), int(beams), device, bf16)
            return result["metrics"], result["predictions"]
        except Exception as exc:
            return {"error": str(exc)}, []

    with gr.Blocks(title="Whisper Factory", css=CSS, theme=build_theme()) as demo:
        gr.HTML(f"""<div id='wf-header'>
          <div>
            <h1>🎙️ Whisper Factory</h1>
            <p class='wf-subtitle'>可视化 Whisper 全参数微调 · 实时 Loss / CER / WER · GPU 训练 · FastAPI 推理</p>
          </div>
          <div class='wf-badges'>
            <span class='wf-badge'>v{__version__}</span>
            <span class='wf-badge'>PyTorch Seq2Seq</span>
            <span class='wf-badge'>BF16</span>
          </div>
        </div>""")
        with gr.Tabs():
            with gr.Tab("🚀 训练 Train"):
                with gr.Row():
                    with gr.Column(scale=5):
                        env_panel = gr.HTML(environment_html)
                        gr.Markdown("<div class='wf-section-title'>模型与数据</div>", elem_classes=["wf-section-title"])
                        base_model = gr.Textbox(DEFAULT_MODEL, label="基础模型目录")
                        train_manifest = gr.Textbox(DEFAULT_TRAIN, label="训练集 JSONL")
                        eval_manifest = gr.Textbox(DEFAULT_EVAL, label="验证集 JSONL")
                        validate_button = gr.Button("校验数据并预览", variant="secondary")
                        run_name = gr.Textbox("run-" + datetime.now().strftime("%Y%m%d-%H%M%S"), label="任务名称")
                        with gr.Row():
                            language = gr.Dropdown(LANGUAGES, value="uzbek", label="Whisper Language Token")
                            text_script = gr.Dropdown(SCRIPTS, value="latin", label="训练文字体系")
                        gr.Markdown("<div class='wf-section-title'>训练参数</div>", elem_classes=["wf-section-title"])
                        with gr.Row():
                            max_steps = gr.Number(30, minimum=1, precision=0, label="Max Steps")
                            learning_rate = gr.Number(0.00001, label="Learning Rate")
                            warmup_steps = gr.Number(2, minimum=0, precision=0, label="Warmup Steps")
                        with gr.Row():
                            batch_size = gr.Number(1, minimum=1, precision=0, label="Train Batch Size")
                            eval_batch_size = gr.Number(1, minimum=1, precision=0, label="Eval Batch Size")
                            gradient_accumulation = gr.Number(4, minimum=1, precision=0, label="Gradient Accumulation")
                        with gr.Row():
                            bf16 = gr.Checkbox(True, label="BF16")
                            gradient_checkpointing = gr.Checkbox(True, label="Gradient Checkpointing")
                        with gr.Accordion("日志、评测与高级参数", open=False):
                            with gr.Row():
                                logging_steps = gr.Number(1, minimum=1, precision=0, label="Logging Steps")
                                eval_steps = gr.Number(10, minimum=1, precision=0, label="Eval Steps")
                                save_steps = gr.Number(10, minimum=1, precision=0, label="Save Steps")
                            with gr.Row():
                                num_beams = gr.Number(1, minimum=1, precision=0, label="Eval Num Beams")
                                workers = gr.Number(0, minimum=0, precision=0, label="DataLoader Workers")
                                seed = gr.Number(42, precision=0, label="Seed")
                            resume_from_checkpoint = gr.Textbox("", label="Resume Checkpoint（可选）")
                        with gr.Row():
                            start_button = gr.Button("▶ 开始训练", variant="primary", size="lg")
                            stop_button = gr.Button("■ 停止任务", variant="stop", size="lg")
                        gr.Markdown("<span class='wf-hint'>提示：先「校验数据并预览」，再启动训练；训练期间推理与评测自动暂停以保护显存。</span>",
                                    elem_classes=["wf-hint"])
                    with gr.Column(scale=7):
                        train_status = gr.Markdown("准备就绪。", elem_classes=["wf-status-card"])
                        with gr.Row():
                            run_selector = gr.Dropdown([], label="当前/历史训练任务", scale=4)
                            refresh_button = gr.Button("🔄 刷新日志与曲线", scale=1, min_width=140)
                        curve_plot = gr.Plot(label="实时训练曲线")
                        logs = gr.Textbox(label="训练日志", lines=20, max_lines=30, autoscroll=True)
                        with gr.Accordion("数据校验结果", open=False):
                            validation_json = gr.JSON()
                            validation_preview = gr.Dataframe(label="训练集预览")
                config_inputs = [base_model, train_manifest, eval_manifest, run_name, language, text_script,
                                 max_steps, batch_size, eval_batch_size, gradient_accumulation, learning_rate,
                                 warmup_steps, logging_steps, eval_steps, save_steps, num_beams, workers, seed,
                                 bf16, gradient_checkpointing, resume_from_checkpoint]
                start_button.click(start_training, config_inputs, [train_status, run_selector],
                                   js=config_submission_js(config_inputs))
                stop_button.click(stop_training, run_selector, train_status)
                validate_button.click(validate_data, [train_manifest, eval_manifest], [validation_json, validation_preview])
                refresh_button.click(render_job, run_selector, [train_status, logs, curve_plot])
                run_selector.change(render_job, run_selector, [train_status, logs, curve_plot])
            with gr.Tab("📊 评测 Evaluate"):
                gr.Markdown("在固定 JSONL 清单上计算 CER/WER，并展示每条参考文本和预测文本。建议在训练结束后执行。")
                with gr.Row():
                    with gr.Column():
                        eval_model = gr.Textbox(DEFAULT_MODEL, label="模型目录（可填写训练输出 final）")
                        eval_manifest_input = gr.Textbox(DEFAULT_EVAL, label="评测集 JSONL")
                        with gr.Row():
                            eval_language = gr.Dropdown(LANGUAGES, value="uzbek", label="Language")
                            eval_script = gr.Dropdown(SCRIPTS, value="latin", label="参考文本转换")
                        with gr.Row():
                            eval_limit = gr.Number(10, minimum=1, precision=0, label="最多评测条数")
                            eval_beams = gr.Number(1, minimum=1, precision=0, label="Num Beams")
                        with gr.Row():
                            eval_device = gr.Dropdown(["auto", "cuda", "cpu"], value="auto", label="设备")
                            eval_bf16 = gr.Checkbox(True, label="BF16 推理")
                        eval_button = gr.Button("开始评测", variant="primary")
                    with gr.Column():
                        eval_metrics = gr.JSON(label="CER / WER 指标")
                        eval_predictions = gr.Dataframe(label="预测明细", wrap=True)
                eval_button.click(evaluate, [eval_manifest_input, eval_model, eval_language, eval_script,
                                             eval_limit, eval_beams, eval_device, eval_bf16], [eval_metrics, eval_predictions])
            with gr.Tab("🎧 推理 Inference"):
                with gr.Row():
                    with gr.Column():
                        infer_model = gr.Textbox(DEFAULT_MODEL, label="模型目录")
                        with gr.Row():
                            infer_language = gr.Dropdown(LANGUAGES, value="uzbek", label="Language")
                            infer_device = gr.Dropdown(["auto", "cuda", "cpu"], value="auto", label="设备")
                        with gr.Row():
                            infer_beams = gr.Number(1, minimum=1, precision=0, label="Num Beams")
                            infer_bf16 = gr.Checkbox(True, label="BF16 推理")
                        load_button = gr.Button("加载模型")
                        model_info = gr.JSON(label="模型状态")
                        audio = gr.Audio(sources=["upload", "microphone"], type="filepath", label="上传或录制音频")
                        infer_button = gr.Button("开始识别", variant="primary")
                    with gr.Column():
                        transcript = gr.Textbox(label="识别文本", lines=8)
                        infer_info = gr.JSON(label="推理耗时与设备")
                load_button.click(load_model, [infer_model, infer_language, infer_device, infer_bf16], model_info)
                infer_button.click(transcribe, [audio, infer_model, infer_language, infer_beams, infer_device, infer_bf16], [transcript, infer_info])
            with gr.Tab("🗂️ 任务 Jobs"):
                jobs_refresh = gr.Button("刷新任务列表")
                jobs_table = gr.Dataframe(headers=JOB_HEADERS, label="训练任务", value=job_table)
                gr.Markdown("每个任务目录包含 `run_config.json`、`training.log`、`metrics.jsonl`、`metrics.csv`、`curves.png`、`trainer_state.json` 和 `final/`。")
                jobs_refresh.click(job_table, outputs=jobs_table)
            with gr.Tab("📖 关于 About"):
                gr.Markdown("""## 技术架构
- **训练**：PyTorch + Transformers `Seq2SeqTrainer`，Whisper 全参数微调，支持 BF16、梯度累积、恢复训练。
- **界面**：Gradio，参考 LLaMA-Factory 的参数化训练工作流；设计令牌与组件约定见 `AGENTS.md`。
- **推理**：共享 WhisperEngine，同时提供页面推理与 FastAPI `/api/v1/transcribe`。
- **whisper.cpp**：适合 GGML/GGUF 推理部署，不负责 Transformers 训练，因此本版本不将其放进训练链路。
- **指标**：训练 Loss、Eval Loss、CER、WER、Learning Rate、Gradient Norm。

API 文档：`/docs`；健康检查：`/api/health`。Whisper 没有原生 Uyghur Token 时沿用基线 `uzbek`，文字体系转换不会改变模型结构。""")
        timer = gr.Timer(3)
        timer.tick(render_job, run_selector, [train_status, logs, curve_plot])
        demo.load(choices, outputs=run_selector)
        demo.load(lambda: environment_html(), outputs=env_panel)
    return demo
