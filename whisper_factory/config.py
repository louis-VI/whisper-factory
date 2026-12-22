import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .defaults import (default_base_model, default_eval_manifest,
                       default_output_root, default_train_manifest)


@dataclass
class TrainConfig:
    base_model: str = field(default_factory=default_base_model)
    train_manifest: str = field(default_factory=default_train_manifest)
    eval_manifest: str = field(default_factory=default_eval_manifest)
    output_root: str = field(default_factory=default_output_root)
    run_name: str = "whisper-run"
    language: str = "uzbek"
    task: str = "transcribe"
    text_script: str = "latin"
    max_steps: int = 30
    batch_size: int = 1
    eval_batch_size: int = 1
    gradient_accumulation: int = 4
    learning_rate: float = 1e-5
    warmup_steps: int = 2
    logging_steps: int = 1
    eval_steps: int = 10
    save_steps: int = 10
    num_beams: int = 1
    workers: int = 0
    seed: int = 42
    bf16: bool = True
    gradient_checkpointing: bool = True
    save_total_limit: int = 1
    resume_from_checkpoint: str = ""
    save_final: bool = True

    @property
    def output_dir(self) -> Path:
        return Path(self.output_root) / self.run_name

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, values):
        allowed = cls.__dataclass_fields__
        return cls(**{key: value for key, value in values.items() if key in allowed})

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    def validate(self):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", self.run_name):
            raise ValueError("run_name 必须以字母或数字开头，只能包含字母、数字、点、下划线和连字符")
        model = Path(self.base_model)
        if not model.is_dir():
            raise ValueError(f"模型目录不存在：{model}")
        for name in ("config.json", "preprocessor_config.json", "tokenizer_config.json"):
            if not (model / name).is_file():
                raise ValueError(f"模型目录缺少 {name}：{model}")
        for label, value in (("train_manifest", self.train_manifest), ("eval_manifest", self.eval_manifest)):
            if not Path(value).is_file():
                raise ValueError(f"{label} 文件不存在：{value}")
        for name in ("max_steps", "batch_size", "eval_batch_size", "gradient_accumulation", "logging_steps", "eval_steps", "save_steps", "num_beams", "save_total_limit"):
            if int(getattr(self, name)) <= 0:
                raise ValueError(f"{name} 必须大于 0")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate 必须大于 0")
        if self.warmup_steps < 0 or self.workers < 0:
            raise ValueError("warmup_steps 和 workers 不能小于 0")
        if self.task not in ("transcribe", "translate"):
            raise ValueError("task 只能是 transcribe 或 translate")
        if self.text_script not in ("none", "latin", "arabic"):
            raise ValueError("text_script 只能是 none、latin 或 arabic")
        if self.resume_from_checkpoint and not Path(self.resume_from_checkpoint).is_dir():
            raise ValueError("恢复训练 checkpoint 目录不存在")
        return self
