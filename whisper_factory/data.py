import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from torch.utils.data import Dataset


def normalize_text(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(text))).strip()


def read_jsonl(path, limit=None):
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}: line {line_number}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}: line {line_number}: 每行必须是 JSON 对象")
            rows.append(row)
            if limit and len(rows) >= limit:
                break
    return rows


def validate_manifest(path, check_audio=True):
    report = {"path": str(path), "valid": True, "samples": 0, "trainable_samples": 0,
              "duration_seconds": 0.0, "duration_hours": 0.0, "errors": [], "warnings": [], "preview": []}
    try:
        handle = Path(path).open(encoding="utf-8")
    except OSError as exc:
        report["valid"] = False
        report["errors"].append(str(exc))
        return report
    durations = []
    with handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("必须是 JSON 对象")
            except (json.JSONDecodeError, ValueError) as exc:
                report["errors"].append(f"line {line_number}: {exc}")
                continue
            report["samples"] += 1
            if len(report["preview"]) < 5:
                report["preview"].append({"id": row.get("id", line_number), "audio_path": row.get("audio_path", ""), "text": row.get("text", ""), "duration": row.get("duration")})
            audio_path = row.get("audio_path")
            if not audio_path:
                report["errors"].append(f"line {line_number}: 缺少 audio_path")
            elif check_audio and not Path(audio_path).is_file():
                report["errors"].append(f"line {line_number}: audio 文件不存在：{audio_path}")
            if not normalize_text(row.get("text", "")):
                report["errors"].append(f"line {line_number}: text 为空")
            try:
                duration = float(row["duration"])
            except (KeyError, TypeError, ValueError):
                if audio_path and Path(audio_path).is_file():
                    try:
                        with sf.SoundFile(audio_path) as audio:
                            duration = len(audio) / audio.samplerate
                    except Exception as exc:
                        report["errors"].append(f"line {line_number}: 无法读取 audio duration：{exc}")
                        continue
                else:
                    report["errors"].append(f"line {line_number}: 缺少有效 duration")
                    continue
            durations.append(duration)
            if 0.5 <= duration < 30:
                report["trainable_samples"] += 1
            else:
                report["warnings"].append(f"line {line_number}: duration={duration} 不在 [0.5, 30) 秒，训练时跳过")
    report["errors"] = report["errors"][:100]
    report["warnings"] = report["warnings"][:100]
    report["duration_seconds"] = round(sum(durations), 6)
    report["duration_hours"] = round(sum(durations) / 3600, 8)
    report["valid"] = not report["errors"] and report["trainable_samples"] > 0
    if report["samples"] and not report["trainable_samples"]:
        report["errors"].append("没有符合时长要求的训练样本")
    return report


def convert_text(text, script):
    text = normalize_text(text)
    if script == "none":
        return text
    from umsc import UgMultiScriptConverter
    directions = {"latin": ("UAS", "ULS"), "arabic": ("ULS", "UAS")}
    source, target = directions[script]
    return normalize_text(UgMultiScriptConverter(source, target)(text))


class ManifestDataset(Dataset):
    def __init__(self, manifest, processor, text_script="latin"):
        self.records = [row for row in read_jsonl(manifest) if 0.5 <= float(row["duration"]) < 30]
        self.processor = processor
        self.text_script = text_script
        if not self.records:
            raise ValueError(f"数据清单没有可训练样本：{manifest}")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        audio, _ = librosa.load(record["audio_path"], sr=16000, mono=True)
        features = self.processor.feature_extractor(audio, sampling_rate=16000, return_tensors="np").input_features[0]
        labels = self.processor.tokenizer(convert_text(record["text"], self.text_script)).input_ids
        return {"input_features": features.astype(np.float32), "labels": labels}


@dataclass
class SpeechCollator:
    processor: object

    def __call__(self, features):
        inputs = self.processor.feature_extractor.pad(
            [{"input_features": row["input_features"]} for row in features], return_tensors="pt"
        )
        labels = self.processor.tokenizer.pad(
            [{"input_ids": row["labels"]} for row in features], return_tensors="pt"
        )
        label_ids = labels["input_ids"].masked_fill(labels["attention_mask"].ne(1), -100)
        if label_ids.shape[1] > 0 and (label_ids[:, 0] == self.processor.tokenizer.bos_token_id).all():
            label_ids = label_ids[:, 1:]
        inputs["labels"] = label_ids
        return inputs
