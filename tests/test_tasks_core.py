"""Tests [CRITIC] de la boucle 12 : chargeur JSONL strict et registre des tâches."""

from __future__ import annotations

from pathlib import Path

import pytest

from llamabench.tasks import DATA_DIR, DatasetError, list_builtin_tasks, load_jsonl_dataset


def test_builtin_datasets_load_cleanly() -> None:
    expected_counts = {
        "math_reasoning": ("math_reasoning.jsonl", 15),
        "code_gen": ("code_gen.jsonl", 12),
        "perplexity": ("perplexity_corpus.jsonl", 10),
        "format_compliance": ("format_compliance.jsonl", 12),
    }
    assert set(list_builtin_tasks()) == set(expected_counts)
    for task_name, (filename, count) in expected_counts.items():
        items, digest = load_jsonl_dataset(DATA_DIR / filename, task_name)
        assert len(items) == count
        assert len(digest) == 64


def test_jsonl_rejects_corrupt_duplicate_empty_and_bom(tmp_path: Path) -> None:
    dup = tmp_path / "dup.jsonl"
    dup.write_text('{"id":"1","prompt":"a"}\n{"id":"1","prompt":"b"}\n', encoding="utf-8")
    with pytest.raises(DatasetError, match="dupliqué"):
        load_jsonl_dataset(dup, "t")

    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"id":"1","prompt":"a"}\n{broken json\n', encoding="utf-8")
    with pytest.raises(DatasetError, match="ligne 2"):
        load_jsonl_dataset(bad, "t")

    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n   \n", encoding="utf-8")
    with pytest.raises(DatasetError, match="vide"):
        load_jsonl_dataset(empty, "t")

    missing = tmp_path / "missing.jsonl"
    missing.write_text('{"id":"1"}\n', encoding="utf-8")
    with pytest.raises(DatasetError, match="prompt"):
        load_jsonl_dataset(missing, "t")

    bom = tmp_path / "bom.jsonl"
    bom.write_bytes('\ufeff{"id":"1","prompt":"hi","expected":42}\n{"id":"2","prompt":"yo"}\n'.encode())
    items, _ = load_jsonl_dataset(bom, "t", max_items=1)
    assert len(items) == 1 and items[0].item_id == "1"
