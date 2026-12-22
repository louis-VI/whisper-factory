import json
from whisper_factory.data import read_jsonl, validate_manifest


def test_read_and_validate_manifest(project_files):
    rows = read_jsonl(project_files["train"])
    assert rows[0]["id"] == "sample-1"
    report = validate_manifest(project_files["train"])
    assert report["valid"] is True
    assert report["samples"] == 1
    assert report["trainable_samples"] == 1
    assert report["errors"] == []


def test_missing_audio_is_an_error(project_files):
    row = {"audio_path": "/does/not/exist.wav", "text": "test", "duration": 2}
    project_files["train"].write_text(json.dumps(row) + "\n", encoding="utf-8")
    report = validate_manifest(project_files["train"])
    assert report["valid"] is False
    assert "audio" in report["errors"][0]


def test_invalid_json_reports_line_number(project_files):
    project_files["train"].write_text('{bad json}\n', encoding="utf-8")
    report = validate_manifest(project_files["train"])
    assert report["valid"] is False
    assert "line 1" in report["errors"][0]
