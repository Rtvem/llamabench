"""Suite D : validation JSON stricte et validateur JSON Schema pur Python (zéro dépendance)."""

from __future__ import annotations

import datetime as dt
import json
import math
import re
import uuid
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any
from urllib.parse import urlparse

from llamabench.tasks import DATA_DIR, BaseTask
from llamabench.types import (
    ErrorCategory,
    EvaluationResult,
    InferenceRunner,
    ItemStatus,
    SamplingParams,
    TaskItem,
    TaskSelection,
)

MAX_JSON_DEPTH = 64

_EMAIL_RE = re.compile(r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)+$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_DATETIME_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}[Tt]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:[Zz]|[+-]\d{2}:\d{2})$"
)
_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*\n(.*?)\n```", re.DOTALL | re.IGNORECASE)


class StrictJsonError(ValueError):
    """Erreur de parsing JSON strict (clés dupliquées, NaN/Inf, texte parasite, profondeur)."""


@dataclass(frozen=True, slots=True)
class FormatValidationResult:
    passed: bool
    score: float
    errors: tuple[str, ...]
    wrapped_in_markdown: bool
    parse_error: str


def _reject_constant(token: str) -> Any:
    raise StrictJsonError(f"Constante JSON non standard interdite: {token}")


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for k, v in pairs:
        if k in obj:
            raise StrictJsonError(f"Clé JSON dupliquée interdite: {k!r}")
        obj[k] = v
    return obj


def _check_depth(value: Any, depth: int = 0) -> None:
    if depth > MAX_JSON_DEPTH:
        raise StrictJsonError(f"Profondeur JSON excessive (> {MAX_JSON_DEPTH})")
    if isinstance(value, dict):
        for v in value.values():
            _check_depth(v, depth + 1)
    elif isinstance(value, list):
        for item in value:
            _check_depth(item, depth + 1)


def parse_strict_json(text: str, *, strict_mode: bool = True) -> tuple[Any, bool]:
    """Parse strictement du JSON (rejet clés dupliquées, NaN/Infinity, contrôle et texte parasite)."""
    if not text or not text.strip():
        raise StrictJsonError("Sortie vide")
    stripped = text.strip()
    wrapped = False
    candidate = stripped

    if stripped.startswith("```"):
        wrapped = True
        if strict_mode:
            raise StrictJsonError("Sortie encadrée par des balises Markdown ```json (interdit en mode strict)")
        m = _FENCED_JSON_RE.fullmatch(stripped)
        if not m:
            raise StrictJsonError("Bloc Markdown JSON invalide ou tronqué")
        candidate = m.group(1).strip()

    if "\x00" in candidate:
        raise StrictJsonError("Caractère NUL interdit dans la sortie JSON")

    try:
        parsed = json.loads(
            candidate,
            parse_constant=_reject_constant,
            object_pairs_hook=_no_duplicate_keys,
        )
    except RecursionError as exc:
        raise StrictJsonError("Profondeur de récursion JSON excessive") from exc
    except json.JSONDecodeError as exc:
        raise StrictJsonError(f"JSON malformé: {exc}") from exc

    _check_depth(parsed, 0)
    return parsed, wrapped


def _json_type_matches(value: Any, expected_type: str) -> bool:
    if expected_type == "null":
        return value is None
    if expected_type == "boolean":
        return isinstance(value, bool)
    if expected_type == "integer":
        # CRITIQUE : en Python bool hérite de int, exclure bool impérativement.
        return isinstance(value, int) and not isinstance(value, bool)
    if expected_type == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))
    if expected_type == "string":
        return isinstance(value, str)
    if expected_type == "array":
        return isinstance(value, list)
    if expected_type == "object":
        return isinstance(value, dict)
    return False


def _canonical_json_key(value: Any) -> str:
    """Clé canonique préservant la distinction ``1`` vs ``True`` vs ``1.0`` pour ``uniqueItems``."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return f"bool:{value}"
    if isinstance(value, int):
        return f"int:{value}"
    if isinstance(value, float):
        # JSON Schema traite 1 et 1.0 comme égaux mais distingue toujours bool de int/float.
        if value.is_integer():
            return f"int:{int(value)}"
        return f"float:{value!r}"
    if isinstance(value, str):
        return f"str:{json.dumps(value)}"
    if isinstance(value, list):
        return "arr:[" + ",".join(_canonical_json_key(x) for x in value) + "]"
    if isinstance(value, dict):
        items = sorted((k, _canonical_json_key(v)) for k, v in value.items())
        return "obj:{" + ",".join(f"{json.dumps(k)}:{v}" for k, v in items) + "}"
    return f"other:{value!r}"


def _json_equal(a: Any, b: Any) -> bool:
    return _canonical_json_key(a) == _canonical_json_key(b)


def _check_format(value: str, fmt: str) -> bool:
    if fmt == "email":
        return bool(_EMAIL_RE.fullmatch(value))
    if fmt == "date":
        if not _DATE_RE.fullmatch(value):
            return False
        try:
            dt.date.fromisoformat(value)
            return True
        except ValueError:
            return False
    if fmt == "date-time":
        if not _DATETIME_RE.fullmatch(value):
            return False
        norm = value[:-1] + "+00:00" if value.endswith(("Z", "z")) else value
        try:
            dt.datetime.fromisoformat(norm)
            return True
        except ValueError:
            return False
    if fmt == "uuid":
        try:
            parsed = uuid.UUID(value)
            return str(parsed).lower() == value.lower()
        except ValueError:
            return False
    if fmt == "uri":
        if any(ch.isspace() for ch in value):
            return False
        parsed_u = urlparse(value)
        return bool(parsed_u.scheme and (parsed_u.netloc or parsed_u.path))
    return True


def validate_json_schema(value: Any, schema: dict[str, Any], path: str = "$", *, depth: int = 0) -> list[str]:
    """Valide récursivement ``value`` contre ``schema`` et retourne des erreurs avec chemins JSONPath."""
    if depth > MAX_JSON_DEPTH:
        return [f"{path}: profondeur de validation maximale dépassée"]
    errors: list[str] = []

    if "type" in schema:
        expected_types = schema["type"]
        if isinstance(expected_types, str):
            if not _json_type_matches(value, expected_types):
                errors.append(f"{path}: type attendu {expected_types!r}, reçu {type(value).__name__} ({value!r})")
                return errors
        elif isinstance(expected_types, list) and not any(_json_type_matches(value, str(t)) for t in expected_types):
            errors.append(f"{path}: type attendu parmi {expected_types!r}, reçu {type(value).__name__}")
            return errors

    if "const" in schema and not _json_equal(value, schema["const"]):
        errors.append(f"{path}: valeur constante attendue {schema['const']!r}, reçu {value!r}")

    if "enum" in schema and isinstance(schema["enum"], list) and not any(_json_equal(value, opt) for opt in schema["enum"]):
        errors.append(f"{path}: valeur {value!r} absente de l'enum {schema['enum']!r}")

    if isinstance(value, str):
        if "minLength" in schema and len(value) < int(schema["minLength"]):
            errors.append(f"{path}: longueur {len(value)} < minLength {schema['minLength']}")
        if "maxLength" in schema and len(value) > int(schema["maxLength"]):
            errors.append(f"{path}: longueur {len(value)} > maxLength {schema['maxLength']}")
        if "pattern" in schema:
            try:
                if re.search(str(schema["pattern"]), value) is None:
                    errors.append(f"{path}: ne correspond pas au pattern {schema['pattern']!r}")
            except re.error as exc:
                errors.append(f"{path}: regex invalide dans le schéma ({exc})")
        if "format" in schema and not _check_format(value, str(schema["format"])):
            errors.append(f"{path}: format invalide pour {schema['format']!r}: {value!r}")

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        fval = float(value)
        if not math.isfinite(fval):
            errors.append(f"{path}: nombre non fini")
        else:
            if "minimum" in schema and fval < float(schema["minimum"]):
                errors.append(f"{path}: valeur {value} < minimum {schema['minimum']}")
            if "maximum" in schema and fval > float(schema["maximum"]):
                errors.append(f"{path}: valeur {value} > maximum {schema['maximum']}")
            if "exclusiveMinimum" in schema and fval <= float(schema["exclusiveMinimum"]):
                errors.append(f"{path}: valeur {value} <= exclusiveMinimum {schema['exclusiveMinimum']}")
            if "exclusiveMaximum" in schema and fval >= float(schema["exclusiveMaximum"]):
                errors.append(f"{path}: valeur {value} >= exclusiveMaximum {schema['exclusiveMaximum']}")
            if "multipleOf" in schema:
                try:
                    d_val = Decimal(str(value))
                    d_mul = Decimal(str(schema["multipleOf"]))
                    if d_mul <= 0 or (d_val % d_mul) != 0:
                        errors.append(f"{path}: {value} n'est pas un multiple exact de {schema['multipleOf']}")
                except InvalidOperation:
                    errors.append(f"{path}: multipleOf invalide")

    if isinstance(value, list):
        if "minItems" in schema and len(value) < int(schema["minItems"]):
            errors.append(f"{path}: taille {len(value)} < minItems {schema['minItems']}")
        if "maxItems" in schema and len(value) > int(schema["maxItems"]):
            errors.append(f"{path}: taille {len(value)} > maxItems {schema['maxItems']}")
        if schema.get("uniqueItems") is True:
            seen: set[str] = set()
            for idx, item in enumerate(value):
                key = _canonical_json_key(item)
                if key in seen:
                    errors.append(f"{path}[{idx}]: élément dupliqué (uniqueItems violé): {item!r}")
                seen.add(key)
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for idx, item in enumerate(value):
                errors.extend(validate_json_schema(item, item_schema, f"{path}[{idx}]", depth=depth + 1))

    if isinstance(value, dict):
        req = schema.get("required", [])
        if isinstance(req, list):
            for key in req:
                if key not in value:
                    errors.append(f"{path}: clé requise manquante {key!r}")
        if "minProperties" in schema and len(value) < int(schema["minProperties"]):
            errors.append(f"{path}: {len(value)} clés < minProperties {schema['minProperties']}")
        if "maxProperties" in schema and len(value) > int(schema["maxProperties"]):
            errors.append(f"{path}: {len(value)} clés > maxProperties {schema['maxProperties']}")
        props = schema.get("properties", {})
        add_props = schema.get("additionalProperties", True)
        for k, v in value.items():
            child_path = f"{path}.{k}"
            if isinstance(props, dict) and k in props and isinstance(props[k], dict):
                errors.extend(validate_json_schema(v, props[k], child_path, depth=depth + 1))
            elif add_props is False:
                errors.append(f"{child_path}: propriété additionnelle interdite")
            elif isinstance(add_props, dict):
                errors.extend(validate_json_schema(v, add_props, child_path, depth=depth + 1))

    if "allOf" in schema and isinstance(schema["allOf"], list):
        for idx, sub in enumerate(schema["allOf"]):
            if isinstance(sub, dict):
                errors.extend(validate_json_schema(value, sub, f"{path}<allOf[{idx}]>", depth=depth + 1))

    if (
        "anyOf" in schema
        and isinstance(schema["anyOf"], list)
        and not any(
            isinstance(sub, dict) and not validate_json_schema(value, sub, path, depth=depth + 1)
            for sub in schema["anyOf"]
        )
    ):
        errors.append(f"{path}: ne satisfait aucun sous-schéma anyOf")

    if "oneOf" in schema and isinstance(schema["oneOf"], list):
        matches = sum(
            1 for sub in schema["oneOf"] if isinstance(sub, dict) and not validate_json_schema(value, sub, path, depth=depth + 1)
        )
        if matches != 1:
            errors.append(f"{path}: oneOf attendu exactement 1 correspondance, trouvé {matches}")

    if "not" in schema and isinstance(schema["not"], dict) and not validate_json_schema(value, schema["not"], path, depth=depth + 1):
        errors.append(f"{path}: ne doit pas satisfaire le sous-schéma 'not'")

    return errors


def evaluate_format_output(
    output: str,
    schema: dict[str, Any],
    *,
    strict_mode: bool = True,
) -> FormatValidationResult:
    """Parse et valide une sortie JSON face à un schéma, avec score partiel diagnostic."""
    try:
        parsed, wrapped = parse_strict_json(output, strict_mode=strict_mode)
    except StrictJsonError as exc:
        wrapped_flag = output.strip().startswith("```")
        return FormatValidationResult(
            passed=False,
            score=0.0,
            errors=(str(exc),),
            wrapped_in_markdown=wrapped_flag,
            parse_error=str(exc),
        )
    errs = validate_json_schema(parsed, schema)
    if not errs:
        return FormatValidationResult(True, 1.0, (), wrapped, "")
    # Score partiel borné (JSON valide mais violations schéma).
    partial = max(0.0, 0.5 - 0.1 * len(errs))
    return FormatValidationResult(False, round(partial, 3), tuple(errs[:20]), wrapped, "")


class FormatComplianceTask(BaseTask):
    """Suite D : respect strict de contraintes JSON Schema."""

    name = "format_compliance"
    default_dataset = DATA_DIR / "format_compliance.jsonl"

    async def evaluate_item(
        self,
        runner: InferenceRunner,
        item: TaskItem,
        *,
        sampling: SamplingParams,
        selection: TaskSelection,
    ) -> EvaluationResult:
        resp = await runner.chat_complete(
            item.prompt,
            system_prompt="Output ONLY valid raw JSON matching the schema. No markdown fences, no commentary.",
            sampling=sampling,
            stream=True,
            item_id=item.item_id,
            task_name=self.name,
        )
        schema = item.expected if isinstance(item.expected, dict) else {}
        expected_str = json.dumps(schema, ensure_ascii=False, sort_keys=True)
        if resp.status != ItemStatus.COMPLETED:
            return EvaluationResult(
                item_id=item.item_id,
                task_name=self.name,
                prompt=item.prompt,
                expected=expected_str,
                output=resp.text,
                passed=False,
                score=0.0,
                status=resp.status,
                error_category=resp.error_category,
                error_message=resp.error_message,
                timings=resp.timings,
                diagnostics={"mismatch_reason": f"runner_{resp.error_category.value}"},
            )
        verdict = evaluate_format_output(resp.text, schema, strict_mode=selection.strict_format)
        return EvaluationResult(
            item_id=item.item_id,
            task_name=self.name,
            prompt=item.prompt,
            expected=expected_str,
            output=resp.text,
            passed=verdict.passed,
            score=verdict.score,
            status=ItemStatus.COMPLETED,
            error_category=ErrorCategory.NONE,
            timings=resp.timings,
            diagnostics={
                "errors": list(verdict.errors),
                "wrapped_in_markdown": verdict.wrapped_in_markdown,
                "parse_error": verdict.parse_error,
                "strict_mode": selection.strict_format,
                "category": item.metadata.get("category", "general"),
            },
        )
