import json
from whisper_factory.metrics import cer_wer, export_metrics, load_metric_rows, plot_metrics


def test_cer_wer_returns_percentages():
    result = cer_wer(["salam dunyo"], ["salam dunia"])
    assert result["cer"] > 0
    assert result["wer"] == 50.0


def test_empty_references_are_ignored():
    result = cer_wer(["", "salam"], ["ignored", "salam"])
    assert result == {"cer": 0.0, "wer": 0.0}


def test_metrics_export_and_plot(tmp_path):
    rows = [
        {"step": 1, "loss": 2.0, "learning_rate": 1e-5, "epoch": 0.1},
        {"step": 2, "loss": 1.0, "learning_rate": 5e-6, "eval_cer": 12.5},
    ]
    export_metrics(rows, tmp_path)
    assert len(load_metric_rows(tmp_path / "metrics.jsonl")) == 2
    assert "loss" in (tmp_path / "metrics.csv").read_text(encoding="utf-8-sig")
    figure = plot_metrics(rows)
    assert len(figure.axes) == 2
    figure.savefig(tmp_path / "curves.png")
    assert (tmp_path / "curves.png").stat().st_size > 1000
