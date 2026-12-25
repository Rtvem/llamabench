"""Chargement YAML/TOML, validation stricte, interpolation env, fingerprint SHA-256 et commandes llama.cpp."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tomllib
from pathlib import Path
from typing import Any

from llamabench.types import (
    BackendType,
    BenchmarkManifest,
    LoraAdapter,
    ModelConfig,
    RuntimeConfig,
    SamplingParams,
    TaskSelection,
    ensure_strict_int,
    require_finite_float,
)
from llamabench.yaml_lite import YamlParseError, load_yaml

DEFAULT_TASKS: tuple[str, ...] = (
    "math_reasoning",
    "code_gen",
    "perplexity",
    "format_compliance",
)

# Flags réservés gérés directement par llamabench (refusés dans llama_flags pour éviter les collisions).
_RESERVED_SERVER_FLAGS = frozenset(
    {
        "-m",
        "--model",
        "--host",
        "--port",
        "--lora",
        "--lora-scaled",
        "-c",
        "--ctx-size",
        "-ngl",
        "--n-gpu-layers",
        "-t",
        "--threads",
    }
)

_FORBIDDEN_FLAG_CHARS = ("\x00", "\n", "\r")
_ENV_TOKEN_RE = re.compile(r"\$\$|\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


class ConfigError(ValueError):
    """Erreur de validation ou de chargement d'un manifeste llamabench."""


def _interpolate_env_str(value: str, env: dict[str, str], *, depth: int = 0) -> str:
    """Interpole ``${VAR}``, ``${VAR:-default}`` et ``$$`` (sans récursion infinie)."""
    if depth > 8:
        raise ConfigError(f"Récursion excessive lors de l'interpolation env de {value!r}")

    def _replace(match: re.Match[str]) -> str:
        token = match.group(0)
        if token == "$$":
            return "\x01DOLLAR\x01"
        var_name = match.group(1)
        default_val = match.group(2)
        if var_name in env:
            resolved = env[var_name]
            if "${" in resolved or "$$" in resolved:
                return _interpolate_env_str(resolved, env, depth=depth + 1)
            return resolved
        if default_val is not None:
            return default_val
        raise ConfigError(f"Variable d'environnement manquante: {var_name}")

    replaced = _ENV_TOKEN_RE.sub(_replace, value)
    if "${" in replaced:
        raise ConfigError(f"Syntaxe d'interpolation env invalide dans {value!r}")
    return replaced.replace("\x01DOLLAR\x01", "$")


def _interpolate_obj(obj: Any, env: dict[str, str]) -> Any:
    if isinstance(obj, str):
        return _interpolate_env_str(obj, env)
    if isinstance(obj, list):
        return [_interpolate_obj(item, env) for item in obj]
    if isinstance(obj, dict):
        return {k: _interpolate_obj(v, env) for k, v in obj.items()}
    return obj


def _require_mapping(obj: Any, ctx: str) -> dict[str, Any]:
    if not isinstance(obj, dict):
        raise ConfigError(f"{ctx} doit être un mapping/objet, reçu {type(obj).__name__}")
    for key in obj:
        if not isinstance(key, str):
            raise ConfigError(f"Clé non-chaîne dans {ctx}: {key!r}")
    return obj


def _require_str(value: Any, ctx: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise ConfigError(f"{ctx} doit être une chaîne, reçu {type(value).__name__}")
    if "\x00" in value:
        raise ConfigError(f"{ctx} contient un caractère NUL interdit")
    if not allow_empty and not value.strip():
        raise ConfigError(f"{ctx} ne peut pas être vide")
    return value


def _require_bool(value: Any, ctx: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"{ctx} doit être un booléen, reçu {type(value).__name__}")
    return value


def _require_str_list(value: Any, ctx: str) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise ConfigError(f"{ctx} doit être une liste de chaînes, reçu {type(value).__name__}")
    out: list[str] = []
    for idx, item in enumerate(value):
        s = _require_str(item, f"{ctx}[{idx}]")
        if any(ch in s for ch in _FORBIDDEN_FLAG_CHARS):
            raise ConfigError(f"{ctx}[{idx}] contient un caractère de contrôle interdit")
        out.append(s)
    return tuple(out)


def _validate_llama_flags(flags: tuple[str, ...], model_id: str) -> tuple[str, ...]:
    for idx, flag in enumerate(flags):
        if any(ch in flag for ch in _FORBIDDEN_FLAG_CHARS):
            raise ConfigError(f"llama_flags[{idx}] invalide pour {model_id}: caractère de contrôle interdit")
        if any(ch in flag for ch in (";", "|", "`", "$(")):
            raise ConfigError(f"llama_flags[{idx}] suspect pour {model_id}: métacaractère shell interdit ({flag!r})")
        flag_name = flag.split("=", 1)[0]
        if flag_name in _RESERVED_SERVER_FLAGS:
            raise ConfigError(
                f"Flag réservé {flag_name!r} interdit dans llama_flags pour {model_id}; "
                "utilisez le champ dédié dans le manifeste."
            )
    return flags


def _merge_dicts(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = dict(base)
    for key, val in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(val, dict):
            merged[key] = _merge_dicts(merged[key], val)
        else:
            merged[key] = val
    return merged


def _parse_sampling(raw: Any, ctx: str) -> SamplingParams:
    if raw is None:
        return SamplingParams()
    data = _require_mapping(raw, ctx)
    allowed = {"temperature", "top_p", "top_k", "seed", "max_tokens", "stop"}
    unknown = set(data) - allowed
    if unknown:
        raise ConfigError(f"Clés inconnues dans {ctx}: {sorted(unknown)}")
    stop_val = _require_str_list(data["stop"], f"{ctx}.stop") if "stop" in data else ()
    try:
        raw_temp = data.get("temperature", 0.0)
        raw_top_p = data.get("top_p", 1.0)
        return SamplingParams(
            temperature=raw_temp if isinstance(raw_temp, bool) else float(raw_temp),
            top_p=raw_top_p if isinstance(raw_top_p, bool) else float(raw_top_p),
            top_k=data.get("top_k"),
            seed=data.get("seed", 42),
            max_tokens=data.get("max_tokens", 512),
            stop=stop_val,
        )
    except (ValueError, TypeError) as exc:
        raise ConfigError(f"Paramètres d'échantillonnage invalides ({ctx}): {exc}") from exc


def _parse_runtime(raw: Any, ctx: str) -> RuntimeConfig:
    if raw is None:
        return RuntimeConfig()
    data = _require_mapping(raw, ctx)
    allowed = {
        "host",
        "port",
        "ctx_size",
        "n_gpu_layers",
        "threads",
        "startup_timeout_s",
        "request_timeout_s",
        "stream_idle_timeout_s",
        "shutdown_timeout_s",
        "warmup_requests",
        "max_retries",
        "max_server_restarts",
        "health_poll_interval_s",
        "max_response_bytes",
        "perplexity_stride",
        "perplexity_window",
        "code_timeout_s",
        "code_memory_limit_mb",
    }
    unknown = set(data) - allowed
    if unknown:
        raise ConfigError(f"Clés inconnues dans {ctx}: {sorted(unknown)}")
    try:
        return RuntimeConfig(**data)
    except (ValueError, TypeError) as exc:
        raise ConfigError(f"Configuration runtime invalide ({ctx}): {exc}") from exc


def _parse_loras(raw: dict[str, Any], ctx: str) -> tuple[LoraAdapter, ...]:
    adapters: list[LoraAdapter] = []
    if "lora_path" in raw and raw["lora_path"] is not None:
        scale_raw = raw.get("lora_scale", 1.0)
        try:
            scale = require_finite_float(scale_raw, f"{ctx}.lora_scale")
            adapters.append(LoraAdapter(path=_require_str(raw["lora_path"], f"{ctx}.lora_path"), scale=scale))
        except ValueError as exc:
            raise ConfigError(f"LoRA invalide ({ctx}): {exc}") from exc
    if "loras" in raw and raw["loras"] is not None:
        loras_raw = raw["loras"]
        if not isinstance(loras_raw, list):
            raise ConfigError(f"{ctx}.loras doit être une liste")
        for idx, entry in enumerate(loras_raw):
            if isinstance(entry, str):
                adapters.append(LoraAdapter(path=_require_str(entry, f"{ctx}.loras[{idx}]"), scale=1.0))
            elif isinstance(entry, dict):
                entry_map = _require_mapping(entry, f"{ctx}.loras[{idx}]")
                unknown = set(entry_map) - {"path", "scale"}
                if unknown:
                    raise ConfigError(f"Clés inconnues dans {ctx}.loras[{idx}]: {sorted(unknown)}")
                path = _require_str(entry_map.get("path"), f"{ctx}.loras[{idx}].path")
                try:
                    scale = require_finite_float(entry_map.get("scale", 1.0), f"{ctx}.loras[{idx}].scale")
                    adapters.append(LoraAdapter(path=path, scale=scale))
                except ValueError as exc:
                    raise ConfigError(f"LoRA invalide ({ctx}.loras[{idx}]): {exc}") from exc
            else:
                raise ConfigError(f"{ctx}.loras[{idx}] doit être une chaîne ou un objet")
    return tuple(adapters)


def _parse_tasks(raw: Any) -> tuple[TaskSelection, ...]:
    if raw is None:
        return tuple(TaskSelection(name=t) for t in DEFAULT_TASKS)
    if not isinstance(raw, list) or not raw:
        raise ConfigError("tasks doit être une liste non vide")
    seen: set[str] = set()
    tasks: list[TaskSelection] = []
    for idx, entry in enumerate(raw):
        if isinstance(entry, str):
            sel = TaskSelection(name=_require_str(entry, f"tasks[{idx}]"))
        elif isinstance(entry, dict):
            mapping = _require_mapping(entry, f"tasks[{idx}]")
            unknown = set(mapping) - {"name", "dataset_path", "max_items", "strict_format"}
            if unknown:
                raise ConfigError(f"Clés inconnues dans tasks[{idx}]: {sorted(unknown)}")
            name = _require_str(mapping.get("name"), f"tasks[{idx}].name")
            ds_path = (
                _require_str(mapping["dataset_path"], f"tasks[{idx}].dataset_path")
                if mapping.get("dataset_path") is not None
                else None
            )
            try:
                max_items = (
                    ensure_strict_int(mapping["max_items"], f"tasks[{idx}].max_items", min_value=1)
                    if mapping.get("max_items") is not None
                    else None
                )
                strict_fmt = (
                    _require_bool(mapping["strict_format"], f"tasks[{idx}].strict_format")
                    if "strict_format" in mapping
                    else True
                )
                sel = TaskSelection(name=name, dataset_path=ds_path, max_items=max_items, strict_format=strict_fmt)
            except ValueError as exc:
                raise ConfigError(f"Tâche invalide (tasks[{idx}]): {exc}") from exc
        else:
            raise ConfigError(f"tasks[{idx}] doit être une chaîne ou un objet")
        if sel.name in seen:
            raise ConfigError(f"Tâche dupliquée dans le manifeste: {sel.name!r}")
        if sel.name not in DEFAULT_TASKS and sel.dataset_path is None:
            raise ConfigError(f"Tâche inconnue sans dataset_path: {sel.name!r}")
        seen.add(sel.name)
        tasks.append(sel)
    return tuple(tasks)


def compute_config_fingerprint(manifest_dict: dict[str, Any]) -> str:
    """Calcule un hash SHA-256 canonique (indépendant de YAML vs TOML et chemins relatifs)."""
    canonical = {
        "name": manifest_dict.get("name"),
        "models": manifest_dict.get("models", []),
        "tasks": manifest_dict.get("tasks", []),
    }
    payload = json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def parse_manifest_dict(
    raw: Any,
    *,
    env: dict[str, str] | None = None,
    source_path: str | None = None,
) -> BenchmarkManifest:
    """Valide et construit un ``BenchmarkManifest`` à partir d'un dict YAML/TOML."""
    resolved_env = dict(os.environ) if env is None else dict(env)
    root = _require_mapping(_interpolate_obj(raw, resolved_env), "manifest")
    allowed_root = {"name", "db_path", "report_path", "defaults", "models", "tasks"}
    unknown_root = set(root) - allowed_root
    if unknown_root:
        raise ConfigError(f"Clés inconnues à la racine du manifeste: {sorted(unknown_root)}")

    name = _require_str(root.get("name", "llamabench-run"), "name")
    db_path = _require_str(root.get("db_path", "reports/llamabench.sqlite"), "db_path")
    report_path = _require_str(root.get("report_path", "reports/llamabench_report.html"), "report_path")
    defaults = _require_mapping(root.get("defaults", {}), "defaults")
    tasks = _parse_tasks(root.get("tasks"))

    raw_models = root.get("models")
    if not isinstance(raw_models, list) or not raw_models:
        raise ConfigError("models doit être une liste non vide")

    models: list[ModelConfig] = []
    seen_ids: set[str] = set()
    allowed_model_keys = {
        "id",
        "model_path",
        "backend",
        "binary_path",
        "quantization",
        "lora_path",
        "lora_scale",
        "loras",
        "llama_flags",
        "mock_profile",
        "mock_args",
        "sampling",
        "runtime",
        "metadata",
    }
    for idx, entry in enumerate(raw_models):
        entry_map = _require_mapping(entry, f"models[{idx}]")
        merged = _merge_dicts(defaults, entry_map)
        unknown_m = set(merged) - allowed_model_keys
        if unknown_m:
            raise ConfigError(f"Clés inconnues dans models[{idx}]: {sorted(unknown_m)}")
        model_id = _require_str(merged.get("id"), f"models[{idx}].id")
        if model_id in seen_ids:
            raise ConfigError(f"ID de modèle dupliqué: {model_id!r}")
        seen_ids.add(model_id)

        model_path = _require_str(merged.get("model_path"), f"models[{idx}].model_path")
        backend_raw = _require_str(merged.get("backend", BackendType.MOCK.value), f"models[{idx}].backend")
        try:
            backend = BackendType(backend_raw)
        except ValueError as exc:
            valid = ", ".join(b.value for b in BackendType)
            raise ConfigError(f"Backend inconnu {backend_raw!r} (valides: {valid})") from exc

        binary_path = (
            _require_str(merged["binary_path"], f"models[{idx}].binary_path")
            if merged.get("binary_path") is not None
            else None
        )
        quantization = _require_str(merged.get("quantization", "unknown"), f"models[{idx}].quantization")
        loras = _parse_loras(merged, f"models[{idx}]")
        llama_flags = _validate_llama_flags(
            _require_str_list(merged.get("llama_flags", []), f"models[{idx}].llama_flags"),
            model_id,
        )
        mock_profile = _require_str(merged.get("mock_profile", "q6_balanced"), f"models[{idx}].mock_profile")
        mock_args = _require_str_list(merged.get("mock_args", []), f"models[{idx}].mock_args")
        sampling = _parse_sampling(merged.get("sampling"), f"models[{idx}].sampling")
        runtime = _parse_runtime(merged.get("runtime"), f"models[{idx}].runtime")

        meta_raw = _require_mapping(merged.get("metadata", {}), f"models[{idx}].metadata")
        meta_pairs = tuple(sorted((k, str(v)) for k, v in meta_raw.items()))

        try:
            models.append(
                ModelConfig(
                    id=model_id,
                    model_path=model_path,
                    backend=backend,
                    binary_path=binary_path,
                    quantization=quantization,
                    loras=loras,
                    llama_flags=llama_flags,
                    mock_profile=mock_profile,
                    mock_args=mock_args,
                    sampling=sampling,
                    runtime=runtime,
                    metadata=meta_pairs,
                )
            )
        except ValueError as exc:
            raise ConfigError(f"Modèle invalide ({model_id}): {exc}") from exc

    tmp = BenchmarkManifest(
        name=name,
        models=tuple(models),
        tasks=tasks,
        db_path=db_path,
        report_path=report_path,
        config_fingerprint="",
        source_path=source_path,
    )
    fingerprint = compute_config_fingerprint(tmp.to_dict())
    return BenchmarkManifest(
        name=name,
        models=tuple(models),
        tasks=tasks,
        db_path=db_path,
        report_path=report_path,
        config_fingerprint=fingerprint,
        source_path=source_path,
    )


def load_manifest(path: str | Path, *, env: dict[str, str] | None = None) -> BenchmarkManifest:
    """Charge un manifeste depuis un fichier ``.yaml``, ``.yml`` ou ``.toml``."""
    p = Path(path)
    if not p.is_file():
        raise ConfigError(f"Manifeste introuvable: {p}")
    raw_bytes = p.read_bytes()
    if b"\x00" in raw_bytes:
        raise ConfigError(f"Manifeste invalide (octet NUL détecté): {p}")
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ConfigError(f"Encodage UTF-8 invalide dans {p}: {exc}") from exc

    suffix = p.suffix.lower()
    if suffix in (".yaml", ".yml"):
        try:
            data = load_yaml(text)
        except YamlParseError as exc:
            raise ConfigError(str(exc)) from exc
    elif suffix == ".toml":
        try:
            data = tomllib.loads(text)
        except tomllib.TOMLDecodeError as exc:
            raise ConfigError(f"Erreur TOML dans {p}: {exc}") from exc
    else:
        raise ConfigError(f"Extension de manifeste non supportée: {suffix!r} (attendu .yaml/.yml/.toml)")

    return parse_manifest_dict(data, env=env, source_path=str(p))


def build_llama_server_cmd(
    model: ModelConfig,
    *,
    host: str,
    port: int,
    binary: str | None = None,
) -> list[str]:
    """Construit la ligne de commande ``llama-server`` (liste d'arguments, jamais shell=True)."""
    exe = binary or model.binary_path or "llama-server"
    cmd: list[str] = [
        exe,
        "--model",
        model.model_path,
        "--host",
        host,
        "--port",
        str(port),
        "--ctx-size",
        str(model.runtime.ctx_size),
        "--n-gpu-layers",
        str(model.runtime.n_gpu_layers),
    ]
    if model.runtime.threads is not None:
        cmd.extend(["--threads", str(model.runtime.threads)])
    for lora in model.loras:
        if lora.scale == 1.0:
            cmd.extend(["--lora", lora.path])
        else:
            cmd.extend(["--lora-scaled", lora.path, f"{lora.scale:g}"])
    cmd.extend(model.llama_flags)
    return cmd


def build_llama_cli_cmd(
    model: ModelConfig,
    prompt: str,
    *,
    sampling: SamplingParams | None = None,
    binary: str | None = None,
) -> list[str]:
    """Construit la ligne de commande ``llama-cli`` (one-shot sans shell)."""
    exe = binary or model.binary_path or "llama-cli"
    sp = sampling or model.sampling
    cmd: list[str] = [
        exe,
        "--model",
        model.model_path,
        "--ctx-size",
        str(model.runtime.ctx_size),
        "--n-gpu-layers",
        str(model.runtime.n_gpu_layers),
        "--temp",
        f"{sp.temperature:g}",
        "--top-p",
        f"{sp.top_p:g}",
        "--seed",
        str(sp.seed),
        "-n",
        str(sp.max_tokens),
        "--no-display-prompt",
        "-p",
        prompt,
    ]
    if sp.top_k is not None:
        cmd.extend(["--top-k", str(sp.top_k)])
    if model.runtime.threads is not None:
        cmd.extend(["--threads", str(model.runtime.threads)])
    for lora in model.loras:
        if lora.scale == 1.0:
            cmd.extend(["--lora", lora.path])
        else:
            cmd.extend(["--lora-scaled", lora.path, f"{lora.scale:g}"])
    cmd.extend(model.llama_flags)
    return cmd


def diff_model_configs(a: ModelConfig, b: ModelConfig) -> dict[str, tuple[Any, Any]]:
    """Retourne les champs divergents entre deux configurations de modèle."""
    da = a.to_dict()
    db = b.to_dict()
    diffs: dict[str, tuple[Any, Any]] = {}
    for key in sorted(set(da) | set(db)):
        va = da.get(key)
        vb = db.get(key)
        if va != vb:
            if isinstance(va, dict) and isinstance(vb, dict):
                for subk in sorted(set(va) | set(vb)):
                    if va.get(subk) != vb.get(subk):
                        diffs[f"{key}.{subk}"] = (va.get(subk), vb.get(subk))
            else:
                diffs[key] = (va, vb)
    return diffs
