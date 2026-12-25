"""Types stricts, énumérations, dataclasses gelées et gardes numériques de llamabench."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol


class BackendType(StrEnum):
    """Backend d'exécution supporté."""

    LLAMA_SERVER = "llama_server"
    LLAMA_CLI = "llama_cli"
    MOCK = "mock"


class RunStatus(StrEnum):
    """Statut global d'un run de benchmark."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    INTERRUPTED = "interrupted"
    FAILED = "failed"


class ItemStatus(StrEnum):
    """Statut d'exécution d'un item individuel."""

    COMPLETED = "completed"
    ERROR = "error"
    TIMEOUT = "timeout"
    TRUNCATED = "truncated"
    SKIPPED = "skipped"


class ErrorCategory(StrEnum):
    """Classification fine des échecs techniques."""

    NONE = "none"
    STARTUP_FAILED = "startup_failed"
    SERVER_CRASH = "server_crash"
    TIMEOUT = "timeout"
    STREAM_TRUNCATED = "stream_truncated"
    MALFORMED_RESPONSE = "malformed_response"
    HTTP_ERROR = "http_error"
    CONNECTION_ERROR = "connection_error"
    BAD_LOGPROBS = "bad_logprobs"
    CANCELLED = "cancelled"
    INTERNAL = "internal"


def ensure_finite_float(value: float | int | None, name: str, *, allow_none: bool = True) -> float | None:
    """Valide qu'un nombre est fini (ni bool, ni NaN, ni Inf)."""
    if value is None:
        if allow_none:
            return None
        raise ValueError(f"{name} ne peut pas être None")
    if isinstance(value, bool):
        raise ValueError(f"{name} ne peut pas être un booléen ({value!r})")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} doit être un nombre fini, reçu {value!r}")
    return result


def require_finite_float(value: float | int, name: str) -> float:
    """Comme ``ensure_finite_float`` mais interdit None."""
    result = ensure_finite_float(value, name, allow_none=False)
    assert result is not None
    return result


def ensure_non_negative_float(value: float | int | None, name: str, *, allow_none: bool = True) -> float | None:
    """Valide un flottant fini >= 0."""
    result = ensure_finite_float(value, name, allow_none=allow_none)
    if result is not None and result < 0.0:
        raise ValueError(f"{name} doit être >= 0, reçu {result!r}")
    return result


def ensure_strict_int(value: Any, name: str, *, min_value: int | None = None, max_value: int | None = None) -> int:
    """Valide un entier strict (rejette bool et float)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} doit être un entier strict, reçu {type(value).__name__} ({value!r})")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} doit être >= {min_value}, reçu {value}")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} doit être <= {max_value}, reçu {value}")
    return value


def sanitize_json_value(value: Any) -> Any:
    """Convertit récursivement une structure pour JSON strict (NaN/Inf -> None)."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_json_value(v) for v in value]
    if isinstance(value, StrEnum):
        return value.value
    return str(value)


def sanitize_json_dict(value: dict[str, Any]) -> dict[str, Any]:
    """Sanitise un dictionnaire JSON tout en préservant le type de retour."""
    return {str(k): sanitize_json_value(v) for k, v in value.items()}


@dataclass(frozen=True, slots=True)
class SamplingParams:
    """Paramètres d'échantillonnage envoyés au modèle."""

    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int | None = None
    seed: int = 42
    max_tokens: int = 512
    stop: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        temp = require_finite_float(self.temperature, "temperature")
        if temp < 0.0 or temp > 10.0:
            raise ValueError(f"temperature doit être dans [0, 10], reçu {temp}")
        tp = require_finite_float(self.top_p, "top_p")
        if tp <= 0.0 or tp > 1.0:
            raise ValueError(f"top_p doit être dans (0, 1], reçu {tp}")
        if self.top_k is not None:
            ensure_strict_int(self.top_k, "top_k", min_value=0, max_value=100_000)
        ensure_strict_int(self.seed, "seed", min_value=0)
        ensure_strict_int(self.max_tokens, "max_tokens", min_value=1, max_value=1_048_576)
        object.__setattr__(self, "temperature", temp)
        object.__setattr__(self, "top_p", tp)
        object.__setattr__(self, "stop", tuple(self.stop))

    def to_dict(self) -> dict[str, Any]:
        return {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "seed": self.seed,
            "max_tokens": self.max_tokens,
            "stop": list(self.stop),
        }


@dataclass(frozen=True, slots=True)
class LoraAdapter:
    """Adaptateur LoRA optionnel avec échelle."""

    path: str
    scale: float = 1.0

    def __post_init__(self) -> None:
        if not self.path or "\x00" in self.path or "\n" in self.path or "\r" in self.path:
            raise ValueError(f"Chemin LoRA invalide: {self.path!r}")
        scale = require_finite_float(self.scale, "lora.scale")
        if scale <= 0.0 or scale > 10.0:
            raise ValueError(f"lora.scale doit être dans (0, 10], reçu {scale}")
        object.__setattr__(self, "scale", scale)

    def to_dict(self) -> dict[str, Any]:
        return {"path": self.path, "scale": self.scale}


@dataclass(frozen=True, slots=True)
class RuntimeConfig:
    """Paramètres d'exécution et garde-fous système par modèle."""

    host: str = "127.0.0.1"
    port: int | None = None
    ctx_size: int = 4096
    n_gpu_layers: int = 0
    threads: int | None = None
    startup_timeout_s: float = 30.0
    request_timeout_s: float = 30.0
    stream_idle_timeout_s: float = 10.0
    shutdown_timeout_s: float = 5.0
    warmup_requests: int = 1
    max_retries: int = 2
    max_server_restarts: int = 1
    health_poll_interval_s: float = 0.05
    max_response_bytes: int = 16 * 1024 * 1024
    perplexity_stride: int = 128
    perplexity_window: int = 512
    code_timeout_s: float = 3.0
    code_memory_limit_mb: int = 512

    def __post_init__(self) -> None:
        if not self.host or "\x00" in self.host or any(c.isspace() for c in self.host):
            raise ValueError(f"host invalide: {self.host!r}")
        if self.port is not None:
            ensure_strict_int(self.port, "port", min_value=1, max_value=65535)
        ensure_strict_int(self.ctx_size, "ctx_size", min_value=64, max_value=1_048_576)
        ensure_strict_int(self.n_gpu_layers, "n_gpu_layers", min_value=-1, max_value=1000)
        if self.threads is not None:
            ensure_strict_int(self.threads, "threads", min_value=1, max_value=1024)
        for field_name in (
            "startup_timeout_s",
            "request_timeout_s",
            "stream_idle_timeout_s",
            "shutdown_timeout_s",
            "health_poll_interval_s",
            "code_timeout_s",
        ):
            val = require_finite_float(getattr(self, field_name), field_name)
            if val <= 0.0:
                raise ValueError(f"{field_name} doit être > 0, reçu {val}")
            object.__setattr__(self, field_name, val)
        ensure_strict_int(self.warmup_requests, "warmup_requests", min_value=0, max_value=20)
        ensure_strict_int(self.max_retries, "max_retries", min_value=0, max_value=20)
        ensure_strict_int(self.max_server_restarts, "max_server_restarts", min_value=0, max_value=10)
        ensure_strict_int(self.max_response_bytes, "max_response_bytes", min_value=1024, max_value=256 * 1024 * 1024)
        ensure_strict_int(self.perplexity_stride, "perplexity_stride", min_value=1, max_value=65536)
        ensure_strict_int(self.perplexity_window, "perplexity_window", min_value=2, max_value=65536)
        if self.perplexity_stride > self.perplexity_window:
            raise ValueError("perplexity_stride doit être <= perplexity_window")
        ensure_strict_int(self.code_memory_limit_mb, "code_memory_limit_mb", min_value=64, max_value=16384)

    def to_dict(self) -> dict[str, Any]:
        return {
            "host": self.host,
            "port": self.port,
            "ctx_size": self.ctx_size,
            "n_gpu_layers": self.n_gpu_layers,
            "threads": self.threads,
            "startup_timeout_s": self.startup_timeout_s,
            "request_timeout_s": self.request_timeout_s,
            "stream_idle_timeout_s": self.stream_idle_timeout_s,
            "shutdown_timeout_s": self.shutdown_timeout_s,
            "warmup_requests": self.warmup_requests,
            "max_retries": self.max_retries,
            "max_server_restarts": self.max_server_restarts,
            "health_poll_interval_s": self.health_poll_interval_s,
            "max_response_bytes": self.max_response_bytes,
            "perplexity_stride": self.perplexity_stride,
            "perplexity_window": self.perplexity_window,
            "code_timeout_s": self.code_timeout_s,
            "code_memory_limit_mb": self.code_memory_limit_mb,
        }


@dataclass(frozen=True, slots=True)
class ModelConfig:
    """Configuration complète d'un checkpoint GGUF/LoRA ou profil mock."""

    id: str
    model_path: str
    backend: BackendType = BackendType.MOCK
    binary_path: str | None = None
    quantization: str = "unknown"
    loras: tuple[LoraAdapter, ...] = ()
    llama_flags: tuple[str, ...] = ()
    mock_profile: str = "q6_balanced"
    mock_args: tuple[str, ...] = ()
    sampling: SamplingParams = field(default_factory=SamplingParams)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    metadata: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if not self.id or "\x00" in self.id or "\n" in self.id or "\r" in self.id:
            raise ValueError(f"model id invalide: {self.id!r}")
        if not self.model_path or "\x00" in self.model_path or "\n" in self.model_path or "\r" in self.model_path:
            raise ValueError(f"model_path invalide pour {self.id}: {self.model_path!r}")
        if self.binary_path is not None and ("\x00" in self.binary_path or "\n" in self.binary_path):
            raise ValueError(f"binary_path invalide pour {self.id}")
        object.__setattr__(self, "loras", tuple(self.loras))
        object.__setattr__(self, "llama_flags", tuple(self.llama_flags))
        object.__setattr__(self, "mock_args", tuple(self.mock_args))
        object.__setattr__(self, "metadata", tuple(sorted(self.metadata)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "model_path": self.model_path,
            "backend": self.backend.value,
            "binary_path": self.binary_path,
            "quantization": self.quantization,
            "loras": [lora.to_dict() for lora in self.loras],
            "llama_flags": list(self.llama_flags),
            "mock_profile": self.mock_profile,
            "mock_args": list(self.mock_args),
            "sampling": self.sampling.to_dict(),
            "runtime": self.runtime.to_dict(),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True, slots=True)
class TaskSelection:
    """Configuration d'une suite d'évaluation dans le manifeste."""

    name: str
    dataset_path: str | None = None
    max_items: int | None = None
    strict_format: bool = True

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("TaskSelection.name ne peut pas être vide")
        if self.max_items is not None:
            ensure_strict_int(self.max_items, "task.max_items", min_value=1, max_value=100_000)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "dataset_path": self.dataset_path,
            "max_items": self.max_items,
            "strict_format": self.strict_format,
        }


@dataclass(frozen=True, slots=True)
class BenchmarkManifest:
    """Manifeste complet d'une campagne de benchmark."""

    name: str
    models: tuple[ModelConfig, ...]
    tasks: tuple[TaskSelection, ...]
    db_path: str = "reports/llamabench.sqlite"
    report_path: str = "reports/llamabench_report.html"
    config_fingerprint: str = ""
    source_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "models": [m.to_dict() for m in self.models],
            "tasks": [t.to_dict() for t in self.tasks],
            "db_path": self.db_path,
            "report_path": self.report_path,
            "config_fingerprint": self.config_fingerprint,
        }


@dataclass(frozen=True, slots=True)
class TimingMetrics:
    """Métriques de latence et débit pour une requête individuelle."""

    ttft_ms: float | None = None
    total_ms: float | None = None
    prompt_eval_ms: float | None = None
    generation_ms: float | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    prompt_tok_s: float | None = None
    gen_tok_s: float | None = None
    inter_token_latencies_ms: tuple[float, ...] = ()
    timing_source: str = "client_monotonic"

    def __post_init__(self) -> None:
        object.__setattr__(self, "ttft_ms", ensure_non_negative_float(self.ttft_ms, "ttft_ms"))
        object.__setattr__(self, "total_ms", ensure_non_negative_float(self.total_ms, "total_ms"))
        object.__setattr__(self, "prompt_eval_ms", ensure_non_negative_float(self.prompt_eval_ms, "prompt_eval_ms"))
        object.__setattr__(self, "generation_ms", ensure_non_negative_float(self.generation_ms, "generation_ms"))
        ensure_strict_int(self.prompt_tokens, "prompt_tokens", min_value=0)
        ensure_strict_int(self.completion_tokens, "completion_tokens", min_value=0)
        object.__setattr__(self, "prompt_tok_s", ensure_non_negative_float(self.prompt_tok_s, "prompt_tok_s"))
        object.__setattr__(self, "gen_tok_s", ensure_non_negative_float(self.gen_tok_s, "gen_tok_s"))
        cleaned_itl = tuple(
            v for v in self.inter_token_latencies_ms if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v >= 0.0
        )
        object.__setattr__(self, "inter_token_latencies_ms", cleaned_itl)

    def to_dict(self) -> dict[str, Any]:
        return sanitize_json_dict(
            {
                "ttft_ms": self.ttft_ms,
                "total_ms": self.total_ms,
                "prompt_eval_ms": self.prompt_eval_ms,
                "generation_ms": self.generation_ms,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "prompt_tok_s": self.prompt_tok_s,
                "gen_tok_s": self.gen_tok_s,
                "inter_token_latencies_ms": list(self.inter_token_latencies_ms),
                "timing_source": self.timing_source,
            }
        )


@dataclass(frozen=True, slots=True)
class ResourceSnapshot:
    """Instant ou pic de consommation mémoire système/GPU."""

    peak_ram_mb: float | None = None
    peak_vram_mb: float | None = None
    ram_source: str = "unavailable"
    vram_source: str = "unavailable"
    samples: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "peak_ram_mb", ensure_non_negative_float(self.peak_ram_mb, "peak_ram_mb"))
        object.__setattr__(self, "peak_vram_mb", ensure_non_negative_float(self.peak_vram_mb, "peak_vram_mb"))
        ensure_strict_int(self.samples, "samples", min_value=0)

    def to_dict(self) -> dict[str, Any]:
        return sanitize_json_dict(
            {
                "peak_ram_mb": self.peak_ram_mb,
                "peak_vram_mb": self.peak_vram_mb,
                "ram_source": self.ram_source,
                "vram_source": self.vram_source,
                "samples": self.samples,
            }
        )


@dataclass(frozen=True, slots=True)
class CompletionResponse:
    """Réponse unifiée d'une inférence chat ou completion."""

    text: str
    timings: TimingMetrics
    finish_reason: str = "stop"
    status: ItemStatus = ItemStatus.COMPLETED
    error_category: ErrorCategory = ErrorCategory.NONE
    error_message: str = ""
    token_logprobs: tuple[float | None, ...] = ()
    tokens: tuple[str, ...] = ()
    truncated: bool = False
    http_status: int = 200
    raw_timings: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return sanitize_json_dict(
            {
                "text": self.text,
                "timings": self.timings.to_dict(),
                "finish_reason": self.finish_reason,
                "status": self.status.value,
                "error_category": self.error_category.value,
                "error_message": self.error_message,
                "token_logprobs": list(self.token_logprobs),
                "tokens": list(self.tokens),
                "truncated": self.truncated,
                "http_status": self.http_status,
                "raw_timings": self.raw_timings,
            }
        )


@dataclass(frozen=True, slots=True)
class TaskItem:
    """Item chargé depuis un fichier JSONL d'évaluation."""

    item_id: str
    task_name: str
    prompt: str
    expected: Any
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    """Verdict d'évaluation déterministe sur un item."""

    item_id: str
    task_name: str
    prompt: str
    expected: str
    output: str
    passed: bool
    score: float
    status: ItemStatus = ItemStatus.COMPLETED
    error_category: ErrorCategory = ErrorCategory.NONE
    error_message: str = ""
    timings: TimingMetrics = field(default_factory=TimingMetrics)
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        sc = require_finite_float(self.score, "score")
        if sc < 0.0 or sc > 1.0:
            raise ValueError(f"score doit être dans [0, 1], reçu {sc}")
        object.__setattr__(self, "score", sc)

    def to_dict(self) -> dict[str, Any]:
        return sanitize_json_dict(
            {
                "item_id": self.item_id,
                "task_name": self.task_name,
                "prompt": self.prompt,
                "expected": self.expected,
                "output": self.output,
                "passed": self.passed,
                "score": self.score,
                "status": self.status.value,
                "error_category": self.error_category.value,
                "error_message": self.error_message,
                "timings": self.timings.to_dict(),
                "diagnostics": self.diagnostics,
            }
        )


@dataclass(frozen=True, slots=True)
class DistributionStats:
    """Statistiques robustes sur une distribution numérique."""

    count: int
    mean: float | None = None
    std: float | None = None
    min: float | None = None
    max: float | None = None
    p10: float | None = None
    p25: float | None = None
    p50: float | None = None
    p75: float | None = None
    p90: float | None = None
    p95: float | None = None
    p99: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return sanitize_json_dict(
            {
                "count": self.count,
                "mean": self.mean,
                "std": self.std,
                "min": self.min,
                "max": self.max,
                "p10": self.p10,
                "p25": self.p25,
                "p50": self.p50,
                "p75": self.p75,
                "p90": self.p90,
                "p95": self.p95,
                "p99": self.p99,
            }
        )


class InferenceRunner(Protocol):
    """Protocole minimal partagé par les runners serveur/CLI et doubles de test."""

    async def chat_complete(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        sampling: SamplingParams | None = None,
        stream: bool = True,
        item_id: str | None = None,
        task_name: str | None = None,
    ) -> CompletionResponse:
        ...

    async def completion_logprobs(
        self,
        prompt: str,
        *,
        item_id: str | None = None,
        use_native_endpoint: bool = False,
    ) -> CompletionResponse:
        ...
