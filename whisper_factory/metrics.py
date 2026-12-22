import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import jiwer
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from transformers import TrainerCallback

from .data import normalize_text


def cer_wer(references, hypotheses):
    pairs = [(normalize_text(ref), normalize_text(hyp)) for ref, hyp in zip(references, hypotheses)]
    pairs = [(ref, hyp) for ref, hyp in pairs if ref]
    if not pairs:
        raise ValueError("没有非空参考文本，无法计算 CER/WER")
    refs, hyps = zip(*pairs)
    return {"cer": 100 * float(jiwer.cer(list(refs), list(hyps))),
            "wer": 100 * float(jiwer.wer(list(refs), list(hyps)))}


def load_metric_rows(path):
    path = Path(path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def export_metrics(rows, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "metrics.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with (output_dir / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def plot_metrics(rows):
    figure, (loss_axis, metric_axis) = plt.subplots(1, 2, figsize=(14, 5))
    figure.suptitle("Whisper Factory Training Metrics", fontsize=15, fontweight="bold")
    loss_axis.set_title("Loss / Learning rate / Gradient norm")
    loss_axis.set_xlabel("Step")
    loss_axis.grid(alpha=0.25)
    metric_axis.set_title("Evaluation CER / WER (%)")
    metric_axis.set_xlabel("Step")
    metric_axis.grid(alpha=0.25)
    for key, label, color in (("loss", "Train loss", "#2563eb"), ("eval_loss", "Eval loss", "#dc2626"),
                              ("learning_rate", "Learning rate", "#7c3aed"), ("grad_norm", "Gradient norm", "#059669")):
        points = [(row.get("step"), row[key]) for row in rows if row.get("step") is not None and key in row]
        if points:
            loss_axis.plot(*zip(*points), marker="o", markersize=3, label=label, color=color)
    for key, label, color in (("eval_cer", "CER", "#ea580c"), ("eval_wer", "WER", "#0891b2")):
        points = [(row.get("step"), row[key]) for row in rows if row.get("step") is not None and key in row]
        if points:
            metric_axis.plot(*zip(*points), marker="o", markersize=4, label=label, color=color)
    if loss_axis.lines:
        loss_axis.legend(fontsize=9)
    else:
        loss_axis.text(0.5, 0.5, "Waiting for training logs...", ha="center", va="center", transform=loss_axis.transAxes)
    if metric_axis.lines:
        metric_axis.legend(fontsize=9)
    else:
        metric_axis.text(0.5, 0.5, "Waiting for evaluation logs...", ha="center", va="center", transform=metric_axis.transAxes)
    figure.tight_layout()
    return figure


class MetricsCallback(TrainerCallback):
    def __init__(self, output_dir):
        self.output_dir = Path(output_dir)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        row = {"timestamp": datetime.now(timezone.utc).isoformat(), "step": state.global_step, **logs}
        history = load_metric_rows(self.output_dir / "metrics.jsonl")
        history.append(row)
        export_metrics(history, self.output_dir)
        figure = plot_metrics(history)
        figure.savefig(self.output_dir / "curves.png", dpi=140, bbox_inches="tight")
        plt.close(figure)


def make_compute_metrics(processor):
    def compute(pred):
        predictions = pred.predictions
        if isinstance(predictions, tuple):
            predictions = predictions[0]
        labels = np.where(pred.label_ids == -100, processor.tokenizer.pad_token_id, pred.label_ids)
        hypotheses = processor.batch_decode(predictions, skip_special_tokens=True)
        references = processor.batch_decode(labels, skip_special_tokens=True)
        return cer_wer(references, hypotheses)
    return compute
