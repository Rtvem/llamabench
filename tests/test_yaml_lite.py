"""Tests [CRITIC] de la boucle 2 : attaques YAML 1.2, problème Norvège, bombes et clés dupliquées."""

from __future__ import annotations

import math

import pytest

from llamabench.yaml_lite import YamlParseError, load_yaml, loads_yaml_lite


def test_norway_problem_keeps_strings() -> None:
    doc = """
country: NO
toggle_on: ON
toggle_off: OFF
confirm: yes
deny: no
real_true: true
real_false: false
empty_val: null
tilde_val: ~
"""
    data = load_yaml(doc)
    assert data["country"] == "NO"
    assert data["toggle_on"] == "ON"
    assert data["toggle_off"] == "OFF"
    assert data["confirm"] == "yes"
    assert data["deny"] == "no"
    assert data["real_true"] is True
    assert data["real_false"] is False
    assert data["empty_val"] is None
    assert data["tilde_val"] is None


def test_nested_structures_paths_and_hashes() -> None:
    doc = """\ufeff---
# commentaire principal
name: "bench #1"
models:
  - id: q4
    model_path: "/models/c:drive/model#1.gguf"
    flags: ["--ctx-size", "4096", '--lora-scaled']
    sampling: {temperature: 0.0, top_p: 0.95, seed: 42}
  - id: q8
    model_path: /models/model.gguf # commentaire fin de ligne
    notes: |
      ligne 1
      ligne 2
    summary: >-
      bonjour
      le monde
"""
    data = load_yaml(doc.replace("\n", "\r\n"))
    assert data["name"] == "bench #1"
    assert len(data["models"]) == 2
    assert data["models"][0]["model_path"] == "/models/c:drive/model#1.gguf"
    assert data["models"][0]["flags"] == ["--ctx-size", "4096", "--lora-scaled"]
    assert data["models"][0]["sampling"] == {"temperature": 0.0, "top_p": 0.95, "seed": 42}
    assert data["models"][1]["model_path"] == "/models/model.gguf"
    assert data["models"][1]["notes"] == "ligne 1\nligne 2\n"
    assert data["models"][1]["summary"] == "bonjour le monde"


def test_rejects_tabs_duplicate_keys_null_byte_and_recursion_bomb() -> None:
    with pytest.raises(YamlParseError, match="tabulation"):
        loads_yaml_lite("a:\n\tb: 1\n")

    with pytest.raises(YamlParseError, match="dupliquée"):
        loads_yaml_lite("a: 1\na: 2\n")

    with pytest.raises(YamlParseError, match="dupliquée"):
        loads_yaml_lite("m: {a: 1, a: 2}\n")

    with pytest.raises(YamlParseError, match="NUL"):
        loads_yaml_lite("a: hello\x00world\n")

    deep = "[" * 80 + "]" * 80
    with pytest.raises(YamlParseError, match="profondeur"):
        loads_yaml_lite(f"x: {deep}\n")


def test_special_numbers_and_quotes() -> None:
    doc = """
hex: 0x10
oct: 0o10
flt: 1.5e-2
pinf: .inf
ninf: -.inf
nanv: .nan
sq: 'it''s ok'
dq: "a\\nb\\t\\"c\\""
seq:
- a
- b
"""
    data = load_yaml(doc)
    assert data["hex"] == 16
    assert data["oct"] == 8
    assert data["flt"] == pytest.approx(0.015)
    assert math.isinf(data["pinf"]) and data["pinf"] > 0
    assert math.isinf(data["ninf"]) and data["ninf"] < 0
    assert math.isnan(data["nanv"])
    assert data["sq"] == "it's ok"
    assert data["dq"] == 'a\nb\t"c"'
    assert data["seq"] == ["a", "b"]


def test_unclosed_quote_and_invalid_escape() -> None:
    with pytest.raises(YamlParseError):
        load_yaml('a: "unclosed\n')
    with pytest.raises(YamlParseError):
        load_yaml('a: "bad\\z"\n')
    with pytest.raises(YamlParseError):
        load_yaml("a: [1, 2\n")
    with pytest.raises(YamlParseError):
        load_yaml("a: 1\n  b: 2\n")
