"""Suite A : raisonnement mathématique déterministe (extracteur anti-faux-positifs + vérificateur symbolique sûr sans eval())."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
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

MAX_EXPR_LEN = 300
MAX_EXPR_DEPTH = 24
MAX_ABS_EXPONENT = 100

# Polynôme sparse : dict[exponant -> Fraction] (uniquement variable symbolique x/y/z/t/n).
Poly = dict[int, Fraction]


@dataclass(frozen=True, slots=True)
class ExtractionResult:
    answer: str | None
    method: str


@dataclass(frozen=True, slots=True)
class MathCheckResult:
    passed: bool
    extraction_method: str
    raw_extracted: str | None
    normalized_extracted: str
    normalized_expected: str
    mismatch_reason: str


def _extract_last_boxed(text: str) -> str | None:
    """Extrait le contenu du dernier ``\\boxed{...}`` en équilibrant les accolades imbriquées."""
    marker = "\\boxed"
    idx = 0
    last_content: str | None = None
    while True:
        found = text.find(marker, idx)
        if found < 0:
            break
        pos = found + len(marker)
        while pos < len(text) and text[pos].isspace():
            pos += 1
        if pos >= len(text) or text[pos] != "{":
            idx = pos
            continue
        depth = 0
        start = pos + 1
        cur = pos
        while cur < len(text):
            ch = text[cur]
            if ch == "\\" and cur + 1 < len(text):
                cur += 2
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    last_content = text[start:cur].strip()
                    idx = cur + 1
                    break
            cur += 1
        else:
            break
    return last_content


_TAG_ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.IGNORECASE | re.DOTALL)
_HASH_ANSWER_RE = re.compile(r"####\s*([^\n]+)")
_FINAL_ANSWER_RE = re.compile(
    r"(?:final\s+answer|réponse\s+finale|answer)\s*(?:is|est)?\s*[:=]\s*([^\n.]+(?:\.[0-9]+)?)",
    re.IGNORECASE,
)


def extract_final_answer(text: str) -> ExtractionResult:
    """Extraction déterministe ordonnée qui évite les faux positifs sur nombres intermédiaires."""
    if not text or not text.strip():
        return ExtractionResult(None, "empty")
    boxed = _extract_last_boxed(text)
    if boxed is not None and boxed.strip():
        return ExtractionResult(boxed.strip(), "boxed")
    tags = _TAG_ANSWER_RE.findall(text)
    if tags:
        val = tags[-1].strip()
        if val:
            return ExtractionResult(val, "answer_tag")
    hashes = _HASH_ANSWER_RE.findall(text)
    if hashes:
        val = hashes[-1].strip()
        if val:
            return ExtractionResult(val, "hash_marker")
    finals = _FINAL_ANSWER_RE.findall(text)
    if finals:
        val = finals[-1].strip().rstrip(".")
        if val:
            return ExtractionResult(val, "final_answer_label")
    # Repli très strict : uniquement si la sortie entière (ou dernière ligne courte) est une réponse pure.
    last_line = text.strip().splitlines()[-1].strip()
    if re.fullmatch(r"[\s\$\\\{\}\(\)\+\-\*/\^0-9a-zA-Z,\._%]+", last_line) and len(last_line) <= 64 and len(text.strip().splitlines()) == 1:
        return ExtractionResult(last_line, "single_line")
    return ExtractionResult(None, "none")


def _clean_latex_expr(raw: str) -> str:
    s = raw.strip()
    # Retire délimiteurs math et texte décoratif.
    s = s.replace("\\$", "").replace("$", "").replace("\\%", "%")
    s = re.sub(r"\\(?:text|mathrm|mathbf)\s*\{([^{}]*)\}", r"\1", s)
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\{", "{").replace("\\}", "}")
    s = s.replace("\\cdot", "*").replace("\\times", "*").replace("\u00d7", "*").replace("\u2212", "-")
    s = s.replace("\\div", "/").replace("÷", "/")
    s = s.replace(",", "") if re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?%?", s.strip()) else s
    # Convertit séparateurs de milliers dans des nombres entourés d'espaces/opérateurs.
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)
    # Normalise `\frac{a}{b}` et `\dfrac{a}{b}` (supporte imbrication simple par itération).
    for _ in range(8):
        new_s = re.sub(r"\\d?frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"((\1)/(\2))", s)
        if new_s == s:
            break
        s = new_s
    s = re.sub(r"\\sqrt\s*\{([^{}]+)\}", r"sqrt(\1)", s)
    s = re.sub(r"\\sqrt\s+([0-9a-zA-Z]+)", r"sqrt(\1)", s)
    s = s.replace("^", "**")
    s = s.strip().rstrip(".")
    # Retire préfixes type `x = ` uniquement si RHS seul reste une valeur attendue.
    return s


def _split_top_level_commas(inner: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    start = 0
    for i, ch in enumerate(inner):
        if ch in "({[":
            depth += 1
        elif ch in ")}]":
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append(inner[start:i].strip())
            start = i + 1
    tail = inner[start:].strip()
    if tail:
        parts.append(tail)
    return parts


class _SafeMathParser:
    """Parseur descendant récursif sûr (zéro eval, bornes profondeur & exposants)."""

    def __init__(self, expr: str) -> None:
        self.tokens = self._tokenize(expr)
        self.pos = 0
        self.depth = 0

    @staticmethod
    def _tokenize(expr: str) -> list[tuple[str, str]]:
        if len(expr) > MAX_EXPR_LEN:
            raise ValueError("Expression trop longue")
        tokens: list[tuple[str, str]] = []
        i = 0
        n = len(expr)
        while i < n:
            ch = expr[i]
            if ch.isspace():
                i += 1
                continue
            if ch.isdigit() or ch == ".":
                j = i
                seen_dot = False
                while j < n and (expr[j].isdigit() or (expr[j] == "." and not seen_dot)):
                    if expr[j] == ".":
                        seen_dot = True
                    j += 1
                # Notation scientifique ex: 1.5e-3
                if j < n and expr[j] in ("e", "E"):
                    k = j + 1
                    if k < n and expr[k] in ("+", "-"):
                        k += 1
                    if k < n and expr[k].isdigit():
                        while k < n and expr[k].isdigit():
                            k += 1
                        j = k
                tokens.append(("NUM", expr[i:j]))
                i = j
                continue
            if ch.isalpha():
                j = i
                while j < n and expr[j].isalpha():
                    j += 1
                word = expr[i:j]
                if word in ("sqrt", "pi"):
                    tokens.append(("FUNC" if word == "sqrt" else "VAR", word))
                elif len(word) == 1:
                    tokens.append(("VAR", word))
                else:
                    # Multiplication implicite de variables simples interdite sauf sqrt/pi.
                    raise ValueError(f"Symbole inconnu: {word!r}")
                i = j
                continue
            if ch == "*" and i + 1 < n and expr[i + 1] == "*":
                tokens.append(("OP", "**"))
                i += 2
                continue
            if ch in "+-*/()%":
                tokens.append(("OP", ch))
                i += 1
                continue
            raise ValueError(f"Caractère interdit dans expression mathématique: {ch!r}")

        # Injection multiplication implicite : `2x`, `2sqrt(2)`, `)(`, `x(`, `2(`.
        out: list[tuple[str, str]] = []
        for tok in tokens:
            if out:
                prev_t, prev_v = out[-1]
                cur_t, cur_v = tok
                prev_val = prev_t in ("NUM", "VAR") or (prev_t == "OP" and prev_v in (")", "%"))
                cur_val = cur_t in ("VAR", "FUNC") or (cur_t == "OP" and cur_v == "(")
                if prev_val and cur_val:
                    out.append(("OP", "*"))
            out.append(tok)
        return out

    def _peek(self) -> tuple[str, str] | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def _eat(self) -> tuple[str, str]:
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def parse_poly(self) -> Poly:
        val = self._parse_add_poly()
        if self._peek() is not None:
            raise ValueError("Tokens résiduels dans expression polynomiale")
        return val

    def parse_numeric(self) -> float:
        val = self._parse_add_num()
        if self._peek() is not None:
            raise ValueError("Tokens résiduels dans expression numérique")
        if not math.isfinite(val):
            raise ValueError("Résultat non fini")
        return val

    def _enter(self) -> None:
        self.depth += 1
        if self.depth > MAX_EXPR_DEPTH:
            raise ValueError("Profondeur de parenthèses excessive")

    def _exit(self) -> None:
        self.depth -= 1

    # --- Évaluation polynomiale exacte (variable unique x/y/z/t/n) ---
    @staticmethod
    def _poly_clean(p: Poly) -> Poly:
        return {deg: coef for deg, coef in p.items() if coef != 0}

    @staticmethod
    def _poly_add(a: Poly, b: Poly, sign: int = 1) -> Poly:
        out = dict(a)
        for deg, coef in b.items():
            out[deg] = out.get(deg, Fraction(0)) + sign * coef
        return _SafeMathParser._poly_clean(out)

    @staticmethod
    def _poly_mul(a: Poly, b: Poly) -> Poly:
        out: Poly = {}
        for d1, c1 in a.items():
            for d2, c2 in b.items():
                if d1 + d2 > 32:
                    raise ValueError("Degré polynomial trop élevé")
                out[d1 + d2] = out.get(d1 + d2, Fraction(0)) + c1 * c2
        return _SafeMathParser._poly_clean(out)

    @staticmethod
    def _poly_pow(a: Poly, exp_p: Poly) -> Poly:
        if any(deg != 0 for deg in exp_p):
            raise ValueError("Exposant symbolique non supporté")
        exp_frac = exp_p.get(0, Fraction(0))
        if exp_frac.denominator != 1:
            raise ValueError("Exposant fractionnaire non polynomial")
        e = int(exp_frac.numerator)
        if e < 0 or e > 16:
            raise ValueError("Exposant polynomial hors bornes")
        res: Poly = {0: Fraction(1)}
        base = a
        while e > 0:
            if e & 1:
                res = _SafeMathParser._poly_mul(res, base)
            e >>= 1
            if e:
                base = _SafeMathParser._poly_mul(base, base)
        return res

    @staticmethod
    def _to_fraction(num_str: str) -> Fraction:
        try:
            d = Decimal(num_str)
        except InvalidOperation as exc:
            raise ValueError(f"Nombre invalide: {num_str!r}") from exc
        if abs(d.adjusted()) > 40:
            raise ValueError("Grandeur numérique hors bornes")
        return Fraction(d)

    def _parse_add_poly(self) -> Poly:
        left = self._parse_mul_poly()
        while (tok := self._peek()) is not None and tok[0] == "OP" and tok[1] in ("+", "-"):
            op = self._eat()[1]
            right = self._parse_mul_poly()
            left = self._poly_add(left, right, 1 if op == "+" else -1)
        return left

    def _parse_mul_poly(self) -> Poly:
        left = self._parse_unary_poly()
        while (tok := self._peek()) is not None and tok[0] == "OP" and tok[1] in ("*", "/"):
            op = self._eat()[1]
            right = self._parse_unary_poly()
            if op == "*":
                left = self._poly_mul(left, right)
            else:
                if any(deg != 0 for deg in right):
                    raise ValueError("Division par polynôme non supportée en mode exact")
                denom = right.get(0, Fraction(0))
                if denom == 0:
                    raise ValueError("Division par zéro")
                left = _SafeMathParser._poly_clean({d: c / denom for d, c in left.items()})
        return left

    def _parse_unary_poly(self) -> Poly:
        tok = self._peek()
        if tok is not None and tok[0] == "OP" and tok[1] in ("+", "-"):
            op = self._eat()[1]
            val = self._parse_unary_poly()
            return val if op == "+" else {d: -c for d, c in val.items()}
        return self._parse_pow_poly()

    def _parse_pow_poly(self) -> Poly:
        base = self._parse_primary_poly()
        tok = self._peek()
        if tok is not None and tok[0] == "OP" and tok[1] == "**":
            self._eat()
            exp_val = self._parse_unary_poly()
            return self._poly_pow(base, exp_val)
        return base

    def _parse_primary_poly(self) -> Poly:
        tok = self._peek()
        if tok is None:
            raise ValueError("Expression incomplète")
        kind, val = tok
        if kind == "NUM":
            self._eat()
            res: Poly = {0: self._to_fraction(val)}
            if (nxt := self._peek()) is not None and nxt == ("OP", "%"):
                self._eat()
                res = {0: res[0] / Fraction(100)}
            return res
        if kind == "VAR":
            if val == "pi":
                raise ValueError("pi non polynomial")
            self._eat()
            return {1: Fraction(1)}
        if kind == "OP" and val == "(":
            self._eat()
            self._enter()
            try:
                inner = self._parse_add_poly()
            finally:
                self._exit()
            close = self._peek()
            if close != ("OP", ")"):
                raise ValueError("Parenthèse fermante manquante")
            self._eat()
            if (nxt := self._peek()) is not None and nxt == ("OP", "%"):
                self._eat()
                inner = {d: c / Fraction(100) for d, c in inner.items()}
            return inner
        raise ValueError(f"Token inattendu en mode polynomial: {tok!r}")

    # --- Évaluation numérique bornée (avec sqrt et pi) ---
    def _parse_add_num(self) -> float:
        left = self._parse_mul_num()
        while (tok := self._peek()) is not None and tok[0] == "OP" and tok[1] in ("+", "-"):
            op = self._eat()[1]
            right = self._parse_mul_num()
            left = left + right if op == "+" else left - right
        return left

    def _parse_mul_num(self) -> float:
        left = self._parse_unary_num()
        while (tok := self._peek()) is not None and tok[0] == "OP" and tok[1] in ("*", "/"):
            op = self._eat()[1]
            right = self._parse_unary_num()
            if op == "*":
                left *= right
            else:
                if right == 0.0:
                    raise ValueError("Division par zéro")
                left /= right
        return left

    def _parse_unary_num(self) -> float:
        tok = self._peek()
        if tok is not None and tok[0] == "OP" and tok[1] in ("+", "-"):
            op = self._eat()[1]
            val = self._parse_unary_num()
            return val if op == "+" else -val
        return self._parse_pow_num()

    def _parse_pow_num(self) -> float:
        base = self._parse_primary_num()
        tok = self._peek()
        if tok is not None and tok[0] == "OP" and tok[1] == "**":
            self._eat()
            exp_val = self._parse_unary_num()
            if not math.isfinite(exp_val) or abs(exp_val) > MAX_ABS_EXPONENT:
                raise ValueError("Exposant hors bornes anti-DoS")
            if base == 0.0 and exp_val < 0.0:
                raise ValueError("Puissance négative de zéro")
            if base < 0.0 and not float(exp_val).is_integer():
                raise ValueError("Racine complexe non supportée")
            if abs(base) > 1.0 and abs(exp_val) > 0.0 and abs(exp_val) * math.log10(abs(base)) > 200:
                raise ValueError("Magnitude de puissance excessive anti-DoS")
            try:
                res = float(base**exp_val)
            except OverflowError as exc:
                raise ValueError("Débordement de puissance") from exc
            if not math.isfinite(res):
                raise ValueError("Résultat non fini")
            return res
        return base

    def _parse_primary_num(self) -> float:
        tok = self._peek()
        if tok is None:
            raise ValueError("Expression numérique incomplète")
        kind, val = tok
        if kind == "NUM":
            self._eat()
            num = float(val)
            if (nxt := self._peek()) is not None and nxt == ("OP", "%"):
                self._eat()
                num /= 100.0
            return num
        if kind == "VAR" and val == "pi":
            self._eat()
            return math.pi
        if kind == "FUNC" and val == "sqrt":
            self._eat()
            if self._peek() != ("OP", "("):
                raise ValueError("Parenthèse attendue après sqrt")
            self._eat()
            self._enter()
            try:
                inner = self._parse_add_num()
            finally:
                self._exit()
            if self._peek() != ("OP", ")"):
                raise ValueError("Parenthèse fermante manquante après sqrt")
            self._eat()
            if inner < 0.0:
                raise ValueError("Racine carrée négative")
            return math.sqrt(inner)
        if kind == "OP" and val == "(":
            self._eat()
            self._enter()
            try:
                inner = self._parse_add_num()
            finally:
                self._exit()
            if self._peek() != ("OP", ")"):
                raise ValueError("Parenthèse fermante manquante")
            self._eat()
            if (nxt := self._peek()) is not None and nxt == ("OP", "%"):
                self._eat()
                inner /= 100.0
            return inner
        raise ValueError(f"Token numérique inattendu: {tok!r}")


def _extract_variables(expr: str) -> set[str]:
    found: set[str] = set()
    for word in re.findall(r"[a-zA-Z]+", expr):
        if word not in ("sqrt", "pi"):
            found.add(word)
    return found


def _format_poly(p: Poly) -> str:
    if not p:
        return "0"
    parts: list[str] = []
    for deg in sorted(p, reverse=True):
        c = p[deg]
        c_str = str(c.numerator) if c.denominator == 1 else f"{c.numerator}/{c.denominator}"
        if deg == 0:
            parts.append(c_str)
        elif deg == 1:
            parts.append("x" if c == 1 else ("-x" if c == -1 else f"{c_str}*x"))
        else:
            parts.append(f"x^{deg}" if c == 1 else (f"-x^{deg}" if c == -1 else f"{c_str}*x^{deg}"))
    return " + ".join(parts).replace("+ -", "- ")


def _are_values_equal(got_raw: str, exp_raw: str) -> tuple[bool, str, str, str]:
    """Compare exactement/symboliquement deux réponses mathématiques nettoyées."""
    got = _clean_latex_expr(got_raw)
    exp = _clean_latex_expr(exp_raw)

    # Normalise assignation du type `x = 12` uniquement si l'attendu n'est pas une équation.
    if "=" not in exp and re.fullmatch(r"[a-zA-Z]\s*=\s*.+", got):
        got = got.split("=", 1)[1].strip()

    # 1. Comparaison d'ensembles `{a, b}` == `{b, a}`.
    if exp.startswith("{") and exp.endswith("}"):
        if not (got.startswith("{") and got.endswith("}")):
            return False, got, exp, "expected_set_not_set"
        exp_elems = _split_top_level_commas(exp[1:-1])
        got_elems = _split_top_level_commas(got[1:-1])
        if len(exp_elems) != len(got_elems):
            return False, got, exp, "set_cardinality_mismatch"
        unmatched = list(got_elems)
        for ee in exp_elems:
            match_idx = -1
            for j, ge in enumerate(unmatched):
                ok, _, _, _ = _are_values_equal(ge, ee)
                if ok:
                    match_idx = j
                    break
            if match_idx < 0:
                return False, got, exp, "set_element_mismatch"
            unmatched.pop(match_idx)
        return True, f"{{{', '.join(sorted(got_elems))}}}", f"{{{', '.join(sorted(exp_elems))}}}", ""

    # 2. Comparaison polynomiale exacte (uniquement variable unique).
    exp_vars = _extract_variables(exp)
    got_vars = _extract_variables(got)
    if (exp_vars or got_vars) and len(exp_vars | got_vars) == 1:
        try:
            exp_poly = _SafeMathParser(exp).parse_poly()
            got_poly = _SafeMathParser(got).parse_poly()
            return (
                exp_poly == got_poly,
                _format_poly(got_poly),
                _format_poly(exp_poly),
                ("" if exp_poly == got_poly else "polynomial_mismatch"),
            )
        except ValueError:
            pass

    # 3. Comparaison rationnelle exacte si purement arithmétique sans sqrt/pi.
    if not exp_vars and not got_vars and "sqrt" not in exp and "sqrt" not in got and "pi" not in exp and "pi" not in got:
        try:
            ep = _SafeMathParser(exp).parse_poly()
            gp = _SafeMathParser(got).parse_poly()
            ef = ep.get(0, Fraction(0))
            gf = gp.get(0, Fraction(0))
            norm_e = str(ef.numerator) if ef.denominator == 1 else f"{ef.numerator}/{ef.denominator}"
            norm_g = str(gf.numerator) if gf.denominator == 1 else f"{gf.numerator}/{gf.denominator}"
            return (ef == gf, norm_g, norm_e, ("" if ef == gf else "exact_value_mismatch"))
        except ValueError as exc:
            return False, got, exp, f"parse_error:{exc}"

    # 4. Comparaison numérique bornée (radicaux `6\sqrt{2}` == `\sqrt{72}`, pi).
    if not exp_vars and not got_vars:
        try:
            ev = _SafeMathParser(exp).parse_numeric()
            gv = _SafeMathParser(got).parse_numeric()
            ok = math.isclose(gv, ev, rel_tol=1e-9, abs_tol=1e-9)
            return ok, f"{gv:.10g}", f"{ev:.10g}", ("" if ok else "numeric_mismatch")
        except ValueError as exc:
            return False, got, exp, f"parse_error:{exc}"

    # 5. Repli texte normalisé (sans sous-chaîne permissive!).
    norm_g = re.sub(r"\s+", "", got)
    norm_e = re.sub(r"\s+", "", exp)
    return norm_g == norm_e, norm_g, norm_e, ("" if norm_g == norm_e else "symbolic_mismatch")


def check_math_answer(output: str, expected: str) -> MathCheckResult:
    """Extrait puis vérifie de manière déterministe la réponse finale d'un modèle."""
    ext = extract_final_answer(output)
    if ext.answer is None:
        return MathCheckResult(
            passed=False,
            extraction_method=ext.method,
            raw_extracted=None,
            normalized_extracted="",
            normalized_expected=_clean_latex_expr(expected),
            mismatch_reason="no_final_answer_extracted",
        )
    ok, norm_g, norm_e, reason = _are_values_equal(ext.answer, expected)
    return MathCheckResult(
        passed=ok,
        extraction_method=ext.method,
        raw_extracted=ext.answer,
        normalized_extracted=norm_g,
        normalized_expected=norm_e,
        mismatch_reason=reason,
    )


class MathReasoningTask(BaseTask):
    """Suite A : raisonnement & mathématiques déterministes."""

    name = "math_reasoning"
    default_dataset = DATA_DIR / "math_reasoning.jsonl"

    async def evaluate_item(
        self,
        runner: InferenceRunner,
        item: TaskItem,
        *,
        sampling: SamplingParams,
        selection: TaskSelection,
    ) -> EvaluationResult:
        del selection
        resp = await runner.chat_complete(
            item.prompt,
            system_prompt="Solve carefully and place ONLY the final answer inside \\boxed{}.",
            sampling=sampling,
            stream=True,
            item_id=item.item_id,
            task_name=self.name,
        )
        expected_str = str(item.expected)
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
        check = check_math_answer(resp.text, expected_str)
        diags: dict[str, Any] = {
            "extraction_method": check.extraction_method,
            "raw_extracted": check.raw_extracted,
            "normalized_extracted": check.normalized_extracted,
            "normalized_expected": check.normalized_expected,
            "mismatch_reason": check.mismatch_reason,
            "category": item.metadata.get("category", "general"),
        }
        return EvaluationResult(
            item_id=item.item_id,
            task_name=self.name,
            prompt=item.prompt,
            expected=expected_str,
            output=resp.text,
            passed=check.passed,
            score=1.0 if check.passed else 0.0,
            status=ItemStatus.COMPLETED,
            error_category=ErrorCategory.NONE,
            timings=resp.timings,
            diagnostics=diags,
        )
