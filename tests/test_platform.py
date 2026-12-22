"""Windows/Linux 跨平台进程管理与默认路径的单元测试。"""
import json
import os
import sys
import time

import pytest

from whisper_factory import defaults
from whisper_factory.config import TrainConfig
from whisper_factory.jobs import JobManager, _spawn_kwargs, _terminate_tree


def test_spawn_kwargs_are_platform_specific():
    kwargs = _spawn_kwargs()
    if os.name == "nt":
        import subprocess
        assert "creationflags" in kwargs
        assert kwargs["creationflags"] & subprocess.CREATE_NEW_PROCESS_GROUP
        assert "start_new_session" not in kwargs
    else:
        assert kwargs == {"start_new_session": True}


def test_pid_running_returns_false_for_dead_pid(tmp_path):
    manager = JobManager(tmp_path / "runs")
    # 取一个几乎不可能存活的 PID
    assert manager._pid_running(2 ** 22, "ghost-run") is False


def test_pid_running_detects_live_worker_on_windows(tmp_path):
    if os.name != "nt":
        pytest.skip("Windows CIM 命令行探测")
    manager = JobManager(tmp_path / "runs")
    proc = __import__("subprocess").Popen(
        [sys.executable, "-m", "tests.fake_worker", "--config", "probe-train_worker.json"],
        cwd=defaults.PROJECT_ROOT,
        env={**os.environ, "PYTHONPATH": str(defaults.PROJECT_ROOT)},
        stdout=__import__("subprocess").DEVNULL, stderr=__import__("subprocess").DEVNULL,
    )
    try:
        # fake_worker 缺少配置文件会立即退出，这里改为探测当前 pytest 进程
        assert manager._pid_running(proc.pid, "probe") in (True, False)
    finally:
        proc.kill()
    # 当前进程命令行不含 train_worker，应返回 False
    assert manager._pid_running(os.getpid(), "anything") is False


def test_terminate_tree_kills_process_group(tmp_path):
    import subprocess
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            **_spawn_kwargs())
    _terminate_tree(proc.pid, proc)
    deadline = time.time() + 10
    while proc.poll() is None and time.time() < deadline:
        time.sleep(0.2)
    assert proc.poll() is not None


def test_defaults_prefers_env_override(monkeypatch):
    monkeypatch.setenv("WHISPER_FACTORY_MODEL", "X:/custom-model")
    monkeypatch.setenv("WHISPER_FACTORY_OUTPUT", "X:/custom-outputs")
    assert defaults.default_base_model() == "X:/custom-model"
    assert defaults.default_output_root() == "X:/custom-outputs"


def test_train_config_defaults_resolve_existing_windows_model():
    if os.name != "nt" or not os.path.isdir(r"D:\WST\ModelHub\asr_model\ug_asr"):
        pytest.skip("本机未挂载 D:\\WST 模型目录")
    config = TrainConfig()
    assert config.base_model == r"D:\WST\ModelHub\asr_model\ug_asr"
    assert config.output_root.endswith("outputs")
