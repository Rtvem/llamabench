"""Registre des tâches, protocole ``BaseTask`` et chargeur JSONL strict avec hash SHA-256."""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from pathlib import Path

from llamabench.types import (
    EvaluationResult,
    InferenceRunner,
    SamplingParams,
    TaskItem,
    TaskSelection,
)

DATA_DIR = Path(__file__).resolve().parent / "data"


class DatasetError(ValueError):
    """Erreur de chargement ou validation d'un fichier JSONL d'évaluation."""


def load_jsonl_dataset(
    path: str | Path,
    task_name: str,
    *,
    required_fields: tuple[str, ...] = ("id", "prompt"),
    max_items: int | None = None,
) -> tuple[list[TaskItem], str]:
    """Charge strictement un JSONL (UTF-8/BOM, IDs uniques, rapport ligne exacte) et son SHA-256."""
    p = Path(path)
    if not p.is_file():
        raise DatasetError(f"Jeu de données introuvable pour {task_name}: {p}")
    raw_bytes = p.read_bytes()
    if b"\x00" in raw_bytes:
        raise DatasetError(f"Octet NUL détecté dans le jeu de données: {p}")
    dataset_hash = hashlib.sha256(raw_bytes).hexdigest()
    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DatasetError(f"Encodage UTF-8 invalide dans {p}: {exc}") from exc

    items: list[TaskItem] = []
    seen_ids: set[str] = set()
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DatasetError(f"JSON invalide dans {p} ligne {line_no}: {exc}") from exc
        if not isinstance(obj, dict):
            raise DatasetError(f"Objet JSON attendu dans {p} ligne {line_no}")
        for field_name in required_fields:
            if field_name not in obj:
                raise DatasetError(f"Champ requis {field_name!r} manquant dans {p} ligne {line_no}")
        item_id = obj["id"]
        if not isinstance(item_id, str) or not item_id.strip():
            raise DatasetError(f"Champ 'id' invalide dans {p} ligne {line_no}")
        if item_id in seen_ids:
            raise DatasetError(f"ID dupliqué {item_id!r} dans {p} ligne {line_no}")
        seen_ids.add(item_id)
        prompt = obj["prompt"]
        if not isinstance(prompt, str) or not prompt:
            raise DatasetError(f"Champ 'prompt' invalide dans {p} ligne {line_no}")
        meta = obj.get("metadata", {})
        if not isinstance(meta, dict):
            raise DatasetError(f"Champ 'metadata' doit être un objet dans {p} ligne {line_no}")
        items.append(
            TaskItem(
                item_id=item_id,
                task_name=task_name,
                prompt=prompt,
                expected=obj.get("expected"),
                metadata=dict(meta),
            )
        )

    if not items:
        raise DatasetError(f"Jeu de données vide: {p}")
    if max_items is not None:
        items = items[:max_items]
    return items, dataset_hash


class BaseTask(ABC):
    """Interface abstraite d'une suite d'évaluation llamabench."""

    name: str
    default_dataset: Path

    def load_items(self, selection: TaskSelection) -> tuple[list[TaskItem], str]:
        ds_path = Path(selection.dataset_path) if selection.dataset_path else self.default_dataset
        return load_jsonl_dataset(ds_path, self.name, max_items=selection.max_items)

    @abstractmethod
    async def evaluate_item(
        self,
        runner: InferenceRunner,
        item: TaskItem,
        *,
        sampling: SamplingParams,
        selection: TaskSelection,
    ) -> EvaluationResult:
        """Exécute et note un item unique contre le runner fourni."""


def build_task(name: str) -> BaseTask:
    """Instancie une tâche intégrée par son nom."""
    if name == "math_reasoning":
        from llamabench.tasks.math_reasoning import MathReasoningTask

        return MathReasoningTask()
    if name == "code_gen":
        from llamabench.tasks.code_gen import CodeGenTask

        return CodeGenTask()
    if name == "perplexity":
        from llamabench.tasks.perplexity import PerplexityTask

        return PerplexityTask()
    if name == "format_compliance":
        from llamabench.tasks.format_compliance import FormatComplianceTask

        return FormatComplianceTask()
    raise DatasetError(f"Tâche inconnue: {name!r}")


def list_builtin_tasks() -> tuple[str, ...]:
    return ("math_reasoning", "code_gen", "perplexity", "format_compliance")
