"""Suite C : perplexité / logprobs exacte pondérée par nombre de tokens avec fenêtre glissante."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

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

MAX_NLL_EXP = 700.0  # Évite OverflowError sur math.exp(>709).


@dataclass(frozen=True, slots=True)
class PerplexityStats:
    nll_sum: float
    token_count: int
    mean_nll: float
    perplexity: float
    normalized_score: float


class LogprobsError(ValueError):
    """Erreur lorsque les logprobs renvoyés sont absents, positifs, NaN ou incohérents."""


def validate_and_sum_logprobs(
    logprobs: tuple[float | None, ...] | list[float | None],
    *,
    skip_first: int = 0,
) -> tuple[float, int]:
    """Valide une séquence de logprobs et somme les NLL (``-logprob``) à partir de ``skip_first``."""
    if skip_first < 0:
        raise LogprobsError("skip_first doit être >= 0")
    if not logprobs:
        raise LogprobsError("Liste token_logprobs vide")
    nll_sum = 0.0
    scored = 0
    for idx, val in enumerate(logprobs):
        if idx < skip_first:
            continue
        if val is None:
            # Le BOS (index 0) peut légitimement être None; ailleurs None est suspect si majoritaire.
            if idx == 0:
                continue
            raise LogprobsError(f"logprob manquant (None) à l'index {idx}")
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise LogprobsError(f"Type de logprob invalide à l'index {idx}: {type(val).__name__}")
        fval = float(val)
        if not math.isfinite(fval):
            raise LogprobsError(f"logprob non fini ({fval!r}) à l'index {idx}")
        if fval > 1e-6:
            raise LogprobsError(f"logprob positif impossible ({fval}) à l'index {idx}")
        nll_sum += -min(0.0, fval)
        scored += 1
    if scored == 0:
        raise LogprobsError("Aucun token évaluable (0 logprob valide après filtrage BOS/stride)")
    return nll_sum, scored


def compute_weighted_perplexity(window_nll_and_counts: list[tuple[float, int]]) -> PerplexityStats:
    """Calcule la perplexité exacte pondérée par tokens : ``exp(sum(NLL) / sum(tokens))``."""
    total_nll = 0.0
    total_tokens = 0
    for nll_sum, count in window_nll_and_counts:
        if isinstance(count, bool) or count < 0:
            raise LogprobsError(f"Nombre de tokens invalide: {count!r}")
        if not math.isfinite(nll_sum) or nll_sum < 0.0:
            raise LogprobsError(f"NLL invalide: {nll_sum!r}")
        total_nll += nll_sum
        total_tokens += count
    if total_tokens <= 0:
        raise LogprobsError("Total de tokens nul pour calcul de perplexité")
    mean_nll = total_nll / total_tokens
    capped = min(MAX_NLL_EXP, mean_nll)
    ppl = math.exp(capped)
    # Score normalisé monotone dans (0, 1] pour comparaison Pareto (1.0 => PPL=1, 0.25 => PPL=4...).
    # La perplexité brute reste conservée comme métrique primaire dans diagnostics.
    norm_score = max(0.0, min(1.0, 1.0 / (1.0 + math.log(max(1.0, ppl)))))
    return PerplexityStats(
        nll_sum=total_nll,
        token_count=total_tokens,
        mean_nll=mean_nll,
        perplexity=ppl,
        normalized_score=norm_score,
    )


def plan_sliding_windows(text: str, *, window_chars: int = 512, stride_chars: int = 128) -> list[tuple[str, int]]:
    """Découpe un texte long en fenêtres chevauchées ``(chunk, overlap_chars)`` sans double-comptage."""
    if stride_chars <= 0:
        raise ValueError("stride_chars doit être > 0")
    if window_chars <= 0 or stride_chars > window_chars:
        raise ValueError("window_chars doit être >= stride_chars > 0")
    if len(text) <= window_chars:
        return [(text, 0)]
    windows: list[tuple[str, int]] = []
    start = 0
    prev_end = 0
    while start < len(text):
        end = min(len(text), start + window_chars)
        chunk = text[start:end]
        overlap = max(0, prev_end - start) if windows else 0
        windows.append((chunk, overlap))
        if end >= len(text):
            break
        prev_end = end
        start += stride_chars
    return windows


def _tokens_covering_overlap(tokens: tuple[str, ...], overlap_chars: int) -> int:
    """Estime le nombre de tokens couvrant exactement la zone de chevauchement (queue scorée seule)."""
    if overlap_chars <= 0:
        return 0
    chars_seen = 0
    for idx, tok in enumerate(tokens):
        chars_seen += len(tok)
        if chars_seen >= overlap_chars:
            return idx + 1
    return len(tokens)


class PerplexityTask(BaseTask):
    """Suite C : évaluation de perplexité sur corpus de référence."""

    name = "perplexity"
    default_dataset = DATA_DIR / "perplexity_corpus.jsonl"

    def __init__(self, *, window_chars: int = 512, stride_chars: int = 128, use_native_endpoint: bool = False) -> None:
        self.window_chars = window_chars
        self.stride_chars = stride_chars
        self.use_native_endpoint = use_native_endpoint

    async def evaluate_item(
        self,
        runner: InferenceRunner,
        item: TaskItem,
        *,
        sampling: SamplingParams,
        selection: TaskSelection,
    ) -> EvaluationResult:
        del sampling, selection
        windows = plan_sliding_windows(
            item.prompt, window_chars=self.window_chars, stride_chars=self.stride_chars
        )
        pairs: list[tuple[float, int]] = []
        total_ms = 0.0
        total_prompt_tok = 0
        last_timing_src = "client_monotonic"
        last_prompt_tok_s: float | None = None

        for w_idx, (chunk, overlap_chars) in enumerate(windows):
            resp = await runner.completion_logprobs(
                chunk,
                item_id=item.item_id,
                use_native_endpoint=self.use_native_endpoint,
            )
            if resp.timings.total_ms is not None:
                total_ms += resp.timings.total_ms
            total_prompt_tok += resp.timings.prompt_tokens
            last_timing_src = resp.timings.timing_source
            if resp.timings.prompt_tok_s is not None:
                last_prompt_tok_s = resp.timings.prompt_tok_s

            if resp.status != ItemStatus.COMPLETED:
                return EvaluationResult(
                    item_id=item.item_id,
                    task_name=self.name,
                    prompt=item.prompt,
                    expected="finite_logprobs",
                    output="",
                    passed=False,
                    score=0.0,
                    status=resp.status,
                    error_category=resp.error_category,
                    error_message=resp.error_message,
                    timings=resp.timings,
                    diagnostics={"window_index": w_idx, "mismatch_reason": f"runner_{resp.error_category.value}"},
                )
            skip_n = _tokens_covering_overlap(resp.tokens, overlap_chars) if w_idx > 0 else 0
            # Vérifie cohérence longueur tokens vs logprobs.
            if resp.tokens and len(resp.tokens) != len(resp.token_logprobs):
                return EvaluationResult(
                    item_id=item.item_id,
                    task_name=self.name,
                    prompt=item.prompt,
                    expected="matching_tokens_logprobs",
                    output="",
                    passed=False,
                    score=0.0,
                    status=ItemStatus.ERROR,
                    error_category=ErrorCategory.BAD_LOGPROBS,
                    error_message=f"Longueur incohérente tokens ({len(resp.tokens)}) vs logprobs ({len(resp.token_logprobs)})",
                    timings=resp.timings,
                    diagnostics={"mismatch_reason": "truncated_logprobs"},
                )
            try:
                nll_sum, count = validate_and_sum_logprobs(resp.token_logprobs, skip_first=skip_n)
            except LogprobsError as exc:
                return EvaluationResult(
                    item_id=item.item_id,
                    task_name=self.name,
                    prompt=item.prompt,
                    expected="valid_logprobs",
                    output="",
                    passed=False,
                    score=0.0,
                    status=ItemStatus.ERROR,
                    error_category=ErrorCategory.BAD_LOGPROBS,
                    error_message=str(exc),
                    timings=resp.timings,
                    diagnostics={"mismatch_reason": "invalid_logprobs"},
                )
            pairs.append((nll_sum, count))

        stats = compute_weighted_perplexity(pairs)
        from llamabench.types import TimingMetrics

        timings = TimingMetrics(
            ttft_ms=total_ms,
            total_ms=total_ms,
            prompt_eval_ms=total_ms,
            prompt_tokens=total_prompt_tok,
            prompt_tok_s=last_prompt_tok_s,
            timing_source=last_timing_src,
        )
        diags: dict[str, Any] = {
            "perplexity": round(stats.perplexity, 6),
            "mean_nll": round(stats.mean_nll, 6),
            "nll_sum": round(stats.nll_sum, 6),
            "scored_tokens": stats.token_count,
            "windows": len(windows),
            "domain": item.metadata.get("domain", "general"),
        }
        return EvaluationResult(
            item_id=item.item_id,
            task_name=self.name,
            prompt=item.prompt,
            expected="low_perplexity",
            output=f"PPL={stats.perplexity:.4f} (NLL={stats.mean_nll:.4f}, tokens={stats.token_count})",
            passed=True,
            score=stats.normalized_score,
            status=ItemStatus.COMPLETED,
            error_category=ErrorCategory.NONE,
            timings=timings,
            diagnostics=diags,
        )
