"""Platform-aware default paths for Whisper Factory.

优先级：环境变量 > 本机已存在的候选路径 > 项目内置目录。
所有默认值都可以在运行前用环境变量覆盖，Linux 服务器部署行为保持不变。
"""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

LINUX_BASE_MODEL = "/root/model/ug-whisper-test-train3"
LINUX_TRAIN_MANIFEST = "/root/Documents/Trae-CN/default/ug-whisper-court/data/manifests/train.jsonl"
LINUX_EVAL_MANIFEST = "/root/Documents/Trae-CN/default/ug-whisper-court/data/manifests/legal_dev.jsonl"
LINUX_OUTPUT_ROOT = "/root/whisper-factory/outputs"

WINDOWS_BASE_MODEL = r"D:\WST\ModelHub\asr_model\ug_asr"


def _env(name):
    return os.getenv(name, "").strip()


def _first_existing(candidates, fallback):
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return str(candidate)
    return fallback


def default_base_model():
    """默认基础模型目录，可用 WHISPER_FACTORY_MODEL 覆盖。"""
    return _env("WHISPER_FACTORY_MODEL") or _first_existing(
        [WINDOWS_BASE_MODEL, LINUX_BASE_MODEL], LINUX_BASE_MODEL)


def default_output_root():
    """默认训练输出根目录，可用 WHISPER_FACTORY_OUTPUT 覆盖。"""
    return _env("WHISPER_FACTORY_OUTPUT") or _first_existing(
        [str(PROJECT_ROOT / "outputs"), LINUX_OUTPUT_ROOT], LINUX_OUTPUT_ROOT)


def default_train_manifest():
    """默认训练清单，可用 WHISPER_FACTORY_TRAIN_MANIFEST 覆盖。"""
    return _env("WHISPER_FACTORY_TRAIN_MANIFEST") or _first_existing(
        [LINUX_TRAIN_MANIFEST, str(PROJECT_ROOT / "data" / "win_smoke" / "train.jsonl"), str(PROJECT_ROOT / "data" / "smoke_train.jsonl")],
        str(PROJECT_ROOT / "data" / "smoke_train.jsonl"))


def default_eval_manifest():
    """默认验证清单，可用 WHISPER_FACTORY_EVAL_MANIFEST 覆盖。"""
    return _env("WHISPER_FACTORY_EVAL_MANIFEST") or _first_existing(
        [LINUX_EVAL_MANIFEST, str(PROJECT_ROOT / "data" / "win_smoke" / "eval.jsonl"), str(PROJECT_ROOT / "data" / "smoke_eval.jsonl")],
        str(PROJECT_ROOT / "data" / "smoke_eval.jsonl"))
