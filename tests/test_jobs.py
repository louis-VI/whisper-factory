import time
from whisper_factory.config import TrainConfig
from whisper_factory.jobs import JobManager


def wait_for(manager, name, targets, timeout=10):
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = manager.get(name)
        if job["status"] in targets:
            return job
        time.sleep(0.1)
    raise AssertionError(f"job did not reach {targets}: {job}")


def test_fake_training_job_writes_metrics(tmp_path, project_files):
    manager = JobManager(tmp_path / "runs", worker_module="tests.fake_worker")
    config = TrainConfig(
        base_model=str(project_files["model"]), train_manifest=str(project_files["train"]),
        eval_manifest=str(project_files["eval"]), output_root=str(tmp_path / "runs"),
        run_name="fake-job", max_steps=1, bf16=False,
    )
    started = manager.start(config)
    assert started["status"] == "running"
    done = wait_for(manager, "fake-job", {"completed"})
    assert done["pid"] > 0
    assert (done["output_dir"] / "metrics.jsonl").exists()
    assert "fake worker completed" in manager.logs("fake-job")


def test_running_job_can_be_stopped(tmp_path, project_files):
    manager = JobManager(tmp_path / "runs", worker_module="tests.fake_worker")
    config = TrainConfig(
        base_model=str(project_files["model"]), train_manifest=str(project_files["train"]),
        eval_manifest=str(project_files["eval"]), output_root=str(tmp_path / "runs"),
        run_name="stop-job", max_steps=100, bf16=False,
    )
    manager.start(config)
    stopped = manager.stop("stop-job")
    assert stopped["status"] == "stopped"
