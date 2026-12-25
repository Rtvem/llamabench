"""Tests [CRITIC] de fuzzing boucle 5 : 30+ payloads manifestes malformés ou hostiles."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from llamabench.config import ConfigError, load_manifest, parse_manifest_dict

_BAD_MANIFEST_DICTS: list[Any] = [
    None,
    [],
    "not a dict",
    42,
    {},
    {"models": []},
    {"models": "oops"},
    {"models": [None]},
    {"models": [{}]},
    {"models": [{"id": "", "model_path": "a"}]},
    {"models": [{"id": "a", "model_path": ""}]},
    {"models": [{"id": "a\x00", "model_path": "x"}]},
    {"models": [{"id": "a", "model_path": "x\ny"}]},
    {"models": [{"id": "a", "model_path": "x", "backend": "unknown"}]},
    {"models": [{"id": "a", "model_path": "x", "lora_path": ""}]},
    {"models": [{"id": "a", "model_path": "x", "lora_path": "l.gguf", "lora_scale": -1.0}]},
    {"models": [{"id": "a", "model_path": "x", "lora_path": "l.gguf", "lora_scale": True}]},
    {"models": [{"id": "a", "model_path": "x", "loras": [123]}]},
    {"models": [{"id": "a", "model_path": "x", "loras": [{"path": "l.gguf", "bad": 1}]}]},
    {"models": [{"id": "a", "model_path": "x", "llama_flags": "--ctx-size"}]},
    {"models": [{"id": "a", "model_path": "x", "llama_flags": [123]}]},
    {"models": [{"id": "a", "model_path": "x", "runtime": {"startup_timeout_s": 0}}]},
    {"models": [{"id": "a", "model_path": "x", "runtime": {"request_timeout_s": -5}}]},
    {"models": [{"id": "a", "model_path": "x", "runtime": {"warmup_requests": True}}]},
    {"models": [{"id": "a", "model_path": "x", "runtime": {"port": 70000}}]},
    {"models": [{"id": "a", "model_path": "x", "runtime": {"bad_field": 1}}]},
    {"models": [{"id": "a", "model_path": "x"}], "tasks": []},
    {"models": [{"id": "a", "model_path": "x"}], "tasks": ["nonexistent_task"]},
    {"models": [{"id": "a", "model_path": "x"}], "tasks": ["math_reasoning", "math_reasoning"]},
    {"models": [{"id": "a", "model_path": "x"}], "tasks": [{"name": "math_reasoning", "max_items": 0}]},
    {"models": [{"id": "a", "model_path": "x"}], "tasks": [{"name": "math_reasoning", "strict_format": "yes"}]},
    {"models": [{"id": "a", "model_path": "x"}], "unknown_root": True},
    {"models": [{"id": "a", "model_path": "x", "unknown_model_key": 1}]},
]


@pytest.mark.parametrize("payload", _BAD_MANIFEST_DICTS)
def test_fuzz_rejects_bad_manifest_dicts(payload: Any) -> None:
    with pytest.raises(ConfigError):
        parse_manifest_dict(payload)


def test_rejects_bad_files(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="introuvable"):
        load_manifest(tmp_path / "missing.yaml")

    bad_ext = tmp_path / "m.json"
    bad_ext.write_text("{}", encoding="utf-8")
    with pytest.raises(ConfigError, match="Extension"):
        load_manifest(bad_ext)

    null_file = tmp_path / "null.yaml"
    null_file.write_bytes(b"name: ok\x00bad\n")
    with pytest.raises(ConfigError, match="NUL"):
        load_manifest(null_file)

    bad_utf8 = tmp_path / "bad.toml"
    bad_utf8.write_bytes(b"\xff\xfe\x00")
    with pytest.raises(ConfigError):
        load_manifest(bad_utf8)

    bad_toml = tmp_path / "broken.toml"
    bad_toml.write_text("models = [unclosed", encoding="utf-8")
    with pytest.raises(ConfigError, match="TOML"):
        load_manifest(bad_toml)
