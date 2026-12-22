import pytest
from whisper_factory.config import TrainConfig


def make_config(files, **changes):
    values = dict(
        base_model=str(files["model"]),
        train_manifest=str(files["train"]),
        eval_manifest=str(files["eval"]),
        run_name="unit-test",
    )
    values.update(changes)
    return TrainConfig(**values)


def test_valid_config_serializes(project_files):
    config = make_config(project_files, max_steps=2, bf16=False)
    config.validate()
    restored = TrainConfig.from_dict(config.to_dict())
    assert restored.max_steps == 2
    assert restored.output_dir.name == "unit-test"


def test_invalid_run_name_is_rejected(project_files):
    with pytest.raises(ValueError, match="run_name"):
        make_config(project_files, run_name="../escape").validate()


def test_training_values_are_validated(project_files):
    with pytest.raises(ValueError, match="max_steps"):
        make_config(project_files, max_steps=0).validate()
    with pytest.raises(ValueError, match="eval_steps"):
        make_config(project_files, eval_steps=0).validate()
