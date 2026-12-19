import json
from pathlib import Path

import pytest

from jingshe.config import load_config

EXAMPLE = Path(__file__).resolve().parents[1] / "jingshe_config.example.json"


def write(tmp_path, payload):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_example_config_loads():
    config = load_config(EXAMPLE)
    assert config.version == 1
    assert config.model_names() == ["qwen3"]
    assert config.models[0].device == "NPU"
    assert config.models[0].max_context == 8192


def test_alias_defaults_to_file_stem(tmp_path):
    config = load_config(write(tmp_path, {"models": [{"model": "models/my-model"}]}))
    assert config.model_names() == ["my-model"]


def test_kebab_case_aliases_map_to_snake_case_fields(tmp_path):
    config = load_config(
        write(tmp_path, {"models": [{"model": "m", "max-context": 128, "device-id": 1}], "log-level": "debug"})
    )
    assert config.models[0].max_context == 128
    assert config.models[0].device_id == 1
    assert config.log_level == "debug"


def test_unknown_field_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="invalid configuration"):
        load_config(write(tmp_path, {"models": [{"model": "m", "oops": 1}]}))


