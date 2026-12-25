"""Tests [CRITIC] des boucles 25-26 : JSON Schema strict, bool≠int, uniqueItems, Decimal, formats et fuzz."""

from __future__ import annotations

import pytest

from llamabench.tasks.format_compliance import evaluate_format_output


def test_bool_is_not_int_and_unique_items_distinguishes_them() -> None:
    schema_int = {"type": "integer"}
    assert not evaluate_format_output("true", schema_int).passed
    assert not evaluate_format_output("false", schema_int).passed
    assert not evaluate_format_output("true", {"type": "number"}).passed
    assert not evaluate_format_output("1", {"type": "boolean"}).passed
    assert evaluate_format_output("42", schema_int).passed

    schema_unique = {"type": "array", "uniqueItems": True}
    assert evaluate_format_output("[1, true, 0, false]", schema_unique).passed
    assert not evaluate_format_output("[1, 1.0]", schema_unique).passed
    assert not evaluate_format_output("[true, true]", schema_unique).passed


def test_duplicate_keys_nan_trailing_text_and_markdown_mode() -> None:
    schema = {"type": "object", "required": ["a"], "properties": {"a": {"type": "integer"}}}
    assert not evaluate_format_output('{"a": 1, "a": 2}', schema).passed
    assert not evaluate_format_output('{"a": NaN}', schema).passed
    assert not evaluate_format_output('{"a": Infinity}', schema).passed
    assert not evaluate_format_output('{"a": 1} extra', schema).passed
    fenced = '```json\n{"a": 1}\n```'
    assert not evaluate_format_output(fenced, schema, strict_mode=True).passed
    assert evaluate_format_output(fenced, schema, strict_mode=False).passed


def test_decimal_multiple_of_formats_and_combinators() -> None:
    assert evaluate_format_output("19.99", {"type": "number", "multipleOf": 0.01}).passed
    assert not evaluate_format_output("19.995", {"type": "number", "multipleOf": 0.01}).passed
    assert evaluate_format_output('"2026-12-24"', {"type": "string", "format": "date"}).passed
    assert not evaluate_format_output('"2025-02-30"', {"type": "string", "format": "date"}).passed
    assert evaluate_format_output('"alice@example.com"', {"type": "string", "format": "email"}).passed
    assert not evaluate_format_output('"alice@"', {"type": "string", "format": "email"}).passed
    assert evaluate_format_output('"2026-12-24T12:00:00Z"', {"type": "string", "format": "date-time"}).passed
    assert not evaluate_format_output('"2026-12-24"', {"type": "string", "format": "date-time"}).passed

    one_of_schema = {"oneOf": [{"type": "integer", "minimum": 0}, {"type": "integer", "maximum": 10}]}
    # 5 satisfait les DEUX sous-schémas => oneOf DOIT échouer.
    assert not evaluate_format_output("5", one_of_schema).passed
    assert evaluate_format_output("20", one_of_schema).passed

    assert evaluate_format_output("7", {"allOf": [{"type": "integer"}, {"minimum": 5}]}).passed
    assert not evaluate_format_output("7", {"not": {"type": "integer"}}).passed


@pytest.mark.parametrize(
    "bad_output",
    [
        "",
        "{" * 120 + "}" * 120,
        '{"unterminated": [1, 2',
        '{"x": "\x00"}',
        "```json\n{\"a\": 1}",
    ],
)
def test_fuzz_extreme_json_inputs(bad_output: str) -> None:
    res = evaluate_format_output(bad_output, {"type": "object"})
    assert not res.passed
    assert res.errors
