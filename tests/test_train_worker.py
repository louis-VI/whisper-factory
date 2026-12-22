from dataclasses import dataclass
from whisper_factory.train_worker import trainer_state_dict


def test_trainer_state_dict_supports_dataclass_state():
    @dataclass
    class State:
        global_step: int
        log_history: list

    state = State(global_step=1, log_history=[{"loss": 3.25}])
    assert trainer_state_dict(state) == {"global_step": 1, "log_history": [{"loss": 3.25}]}
