import pytest

from whisper_factory import train_worker
from whisper_factory.config import TrainConfig


def test_gpu_compatibility_covers_4060_4090_and_blackwell():
    from whisper_factory.gpu import compatibility_error

    architectures = ["sm_70", "sm_75", "sm_80", "sm_86", "sm_89", "sm_90", "sm_120"]
    for capability in ((8, 6), (8, 9), (12, 0)):
        assert compatibility_error(capability, architectures) is None


def test_gpu_compatibility_reports_missing_blackwell_kernel():
    from whisper_factory.gpu import compatibility_error

    message = compatibility_error((12, 0), ["sm_50", "sm_86", "sm_90"])

    assert "sm_120" in message
    assert "install_gpu.sh" in message


def test_training_rejects_incompatible_gpu_before_model_loading(project_files, monkeypatch):
    config = TrainConfig(
        base_model=str(project_files["model"]),
        train_manifest=str(project_files["train"]),
        eval_manifest=str(project_files["eval"]),
        output_root=str(project_files["model"].parent / "outputs"),
        run_name="gpu-preflight",
        bf16=True,
    )

    def reject_incompatible_gpu():
        raise RuntimeError("GPU 不兼容：缺少 sm_120，请运行 install_gpu.sh")

    monkeypatch.setattr(train_worker, "assert_gpu_compatible", reject_incompatible_gpu, raising=False)
    monkeypatch.setattr(train_worker.torch.cuda, "is_available", lambda: True)

    with pytest.raises(RuntimeError, match="GPU 不兼容"):
        train_worker.run_training(config)
