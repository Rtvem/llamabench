"""Tests [CRITIC] des boucles 3-5 : validation config, env interpolation, LoRA, commandes llama.cpp."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from llamabench.config import (
    ConfigError,
    build_llama_cli_cmd,
    build_llama_server_cmd,
    diff_model_configs,
    load_manifest,
    parse_manifest_dict,
)


def _base_manifest() -> dict[str, Any]:
    return {
        "name": "test",
        "models": [
            {
                "id": "m1",
                "model_path": "/models/m1.gguf",
                "backend": "llama_server",
            }
        ],
    }


def test_rejects_duplicate_ids_and_invalid_sampling() -> None:
    d = _base_manifest()
    d["models"].append({"id": "m1", "model_path": "/models/m2.gguf"})
    with pytest.raises(ConfigError, match="dupliqué"):
        parse_manifest_dict(d)

    for bad_sampling in (
        {"temperature": -0.1},
        {"top_p": 1.5},
        {"top_p": 0.0},
        {"seed": True},
        {"max_tokens": False},
        {"max_tokens": 10.5},
        {"unknown_key": 1},
    ):
        d2 = _base_manifest()
        d2["models"][0]["sampling"] = bad_sampling
        with pytest.raises(ConfigError):
            parse_manifest_dict(d2)


def test_rejects_reserved_and_dangerous_llama_flags() -> None:
    for bad_flag in ("--port", "--model=/x", "-m", "-ngl", "--lora", "a;rm -rf /", "a$(id)", "x\ny"):
        d = _base_manifest()
        d["models"][0]["llama_flags"] = [bad_flag]
        with pytest.raises(ConfigError):
            parse_manifest_dict(d)


def test_env_interpolation_and_recursion_guard() -> None:
    d = _base_manifest()
    d["models"][0]["model_path"] = "${DIR}/m1.gguf"
    d["models"][0]["metadata"] = {"note": "$${LITERAL}-${MISSING:-fallback}"}
    m = parse_manifest_dict(d, env={"DIR": "/data"})
    assert m.models[0].model_path == "/data/m1.gguf"
    assert dict(m.models[0].metadata)["note"] == "${LITERAL}-fallback"

    with pytest.raises(ConfigError, match="manquante"):
        parse_manifest_dict(d, env={})

    with pytest.raises(ConfigError, match="Récursion"):
        parse_manifest_dict(d, env={"DIR": "${A}", "A": "${DIR}"})

    d_unclosed = _base_manifest()
    d_unclosed["models"][0]["model_path"] = "${DIR}/${BAD"
    with pytest.raises(ConfigError, match="Syntaxe"):
        parse_manifest_dict(d_unclosed, env={"DIR": "/data"})


def test_defaults_override_multi_lora_and_command_builders() -> None:
    d: dict[str, Any] = {
        "name": "lora-test",
        "defaults": {
            "backend": "llama_server",
            "sampling": {"temperature": 0.2, "seed": 99},
            "runtime": {"ctx_size": 2048, "n_gpu_layers": 16, "threads": 4},
        },
        "models": [
            {
                "id": "m1",
                "model_path": "/models/base.gguf",
                "loras": [
                    {"path": "/loras/a.gguf", "scale": 1.0},
                    {"path": "/loras/b.gguf", "scale": 0.5},
                ],
                "llama_flags": ["--flash-attn"],
                "sampling": {"temperature": 0.0},
            },
            {
                "id": "m2",
                "model_path": "/models/base.gguf",
            },
        ],
    }
    manifest = parse_manifest_dict(d)
    m1, m2 = manifest.models
    assert m1.sampling.temperature == 0.0
    assert m1.sampling.seed == 99
    assert m2.sampling.temperature == 0.2

    srv_cmd = build_llama_server_cmd(m1, host="127.0.0.1", port=8123)
    assert srv_cmd[0] == "llama-server"
    assert "--lora" in srv_cmd and "/loras/a.gguf" in srv_cmd
    assert "--lora-scaled" in srv_cmd and "0.5" in srv_cmd
    assert "--flash-attn" in srv_cmd

    cli_cmd = build_llama_cli_cmd(m1, "bonjour")
    assert cli_cmd[0] == "llama-cli"
    assert "-p" in cli_cmd and "bonjour" in cli_cmd
    assert "--no-display-prompt" in cli_cmd

    diffs = diff_model_configs(m1, m2)
    assert "sampling.temperature" in diffs
    assert "loras" in diffs


def test_yaml_toml_parity_and_real_example() -> None:
    root = Path(__file__).resolve().parent.parent
    yaml_m = load_manifest(root / "examples" / "mock_benchmark.yaml")
    toml_m = load_manifest(root / "examples" / "mock_benchmark.toml")
    assert yaml_m.config_fingerprint == toml_m.config_fingerprint
    assert len(yaml_m.models) == 4
    assert len(yaml_m.tasks) == 4

    real_m = load_manifest(root / "examples" / "real_llama_cpp.yaml", env={})
    assert len(real_m.models) == 2
    assert real_m.models[1].loras[0].scale == pytest.approx(0.75)
