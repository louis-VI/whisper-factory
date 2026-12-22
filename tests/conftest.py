import json
from pathlib import Path
import pytest

@pytest.fixture
def project_files(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    for name in ("config.json", "generation_config.json", "preprocessor_config.json", "tokenizer_config.json"):
        (model / name).write_text("{}", encoding="utf-8")
    audio = tmp_path / "sample.wav"
    audio.write_bytes(b"RIFF-test")
    rows = [{"id": "sample-1", "audio_path": str(audio), "text": "biz bazargha barduq", "duration": 2.0}]
    manifests = {}
    for split in ("train", "eval"):
        path = tmp_path / f"{split}.jsonl"
        path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
        manifests[split] = path
    return {"model": model, "audio": audio, "train": manifests["train"], "eval": manifests["eval"]}
