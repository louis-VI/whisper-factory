import json

import gradio as gr
from whisper_factory.inference import WhisperEngine
from whisper_factory.jobs import JobManager
from whisper_factory.webui import create_webui


def test_webui_builds(tmp_path):
    app = create_webui(JobManager(tmp_path / "runs"), WhisperEngine())
    assert isinstance(app, gr.Blocks)
    assert app.analytics_enabled is False
    app.close()


def test_jobs_table_uses_scalar_cells(tmp_path):
    manager = JobManager(tmp_path / "runs")
    output_dir = manager.output_root / "run-1"
    output_dir.mkdir()
    (output_dir / "job.json").write_text(json.dumps({
        "run_name": "run-1",
        "status": "completed",
        "pid": 123,
        "output_dir": str(output_dir),
        "started_at": "2026-12-15T00:00:00+00:00",
        "ended_at": "2026-12-15T00:01:00+00:00",
        "returncode": 0,
        "error": "",
        "command": ["python", "-m", "whisper_factory.train_worker"],
    }), encoding="utf-8")

    app = create_webui(manager, WhisperEngine())
    try:
        job_tables = [item.fn for item in app.fns.values() if item.fn.__name__ == "job_table"]
        assert job_tables
        expected = [[
            "run-1", "completed", 123,
            "2026-12-15T00:00:00+00:00",
            "2026-12-15T00:01:00+00:00", "",
        ]]
        assert all(job_table() == expected for job_table in job_tables)
    finally:
        app.close()


def test_run_selector_accepts_dynamically_loaded_job(tmp_path):
    manager = JobManager(tmp_path / "runs")
    app = create_webui(manager, WhisperEngine())
    output_dir = manager.output_root / "run-1"
    output_dir.mkdir()
    (output_dir / "job.json").write_text(json.dumps({
        "run_name": "run-1",
        "status": "completed",
        "pid": 123,
        "output_dir": str(output_dir),
        "started_at": "2026-12-15T00:00:00+00:00",
        "ended_at": "2026-12-15T00:01:00+00:00",
        "returncode": 0,
        "error": "",
        "command": ["python", "-m", "whisper_factory.train_worker"],
    }), encoding="utf-8")

    try:
        selector = next(block for block in app.blocks.values()
                        if isinstance(block, gr.Dropdown) and block.label == "当前/历史训练任务")
        load_choices = next(item.fn for item in app.fns.values() if item.fn.__name__ == "choices")
        load_choices()
        assert selector.preprocess("run-1") == "run-1"
    finally:
        app.close()

class RecordingManager:
    def __init__(self, error=None):
        self.configs = []
        self.error = error

    def list(self):
        return []

    def start(self, config):
        self.configs.append(config)
        if self.error:
            raise self.error
        return {"pid": 12345}


def start_training_fn(app):
    return next(item.fn for item in app.fns.values() if item.fn.__name__ == "start_training")


def config_values(run_name, max_steps, learning_rate):
    return [
        "/model", "/train", "/eval", run_name, "uzbek", "latin",
        max_steps, 1, 1, 4, learning_rate, 2, 1, 10, 10, 1, 0, 42,
        True, True, "",
    ]


def test_start_training_uses_latest_values_without_rebuild(tmp_path):
    manager = RecordingManager()
    app = create_webui(manager, WhisperEngine())
    try:
        start = start_training_fn(app)
        start(*config_values("run-30", 30, 1e-5))
        status, _ = start(*config_values("run-100", 100, 2e-6))

        assert [(item.run_name, item.max_steps, item.learning_rate) for item in manager.configs] == [
            ("run-30", 30, 1e-5),
            ("run-100", 100, 2e-6),
        ]
        assert "run-100" in status
        assert "Max Steps=100" in status
        assert "Learning Rate=2e-06" in status
    finally:
        app.close()


def test_start_training_rejection_also_echoes_submitted_values(tmp_path):
    manager = RecordingManager(FileExistsError("任务已存在"))
    app = create_webui(manager, WhisperEngine())
    try:
        status, _ = start_training_fn(app)(*config_values("duplicate", 100, 2e-6))
        assert "任务已存在" in status
        assert "Max Steps=100" in status
        assert "Learning Rate=2e-06" in status
    finally:
        app.close()


def test_start_click_synchronizes_dom_values_before_submitting(tmp_path):
    app = create_webui(RecordingManager(), WhisperEngine())
    try:
        dependency = next(dep for dep in app.config["dependencies"] if dep.get("api_name") == "start_training")
        js = dependency["js"]
        assert js is not None
        assert "document.activeElement" in js
        assert ".blur()" in js
        assert 'querySelector("input, textarea")' in js
        assert "Number(field.value)" in js
        assert "args[index] = field.value" in js
        assert "return args" in js

        max_steps = next(block for block in app.blocks.values()
                         if isinstance(block, gr.Number) and block.label == "Max Steps")
        learning_rate = next(block for block in app.blocks.values()
                             if isinstance(block, gr.Number) and block.label == "Learning Rate")
        assert f'"{max_steps._id}": 6' in js
        assert f'"{learning_rate._id}": 10' in js
    finally:
        app.close()
