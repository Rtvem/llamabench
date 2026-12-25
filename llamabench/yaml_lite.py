"""Parseur YAML 1.2 minimal pur Python (zéro dépendance) avec erreurs ligne/colonne.

Supporte mappings imbriqués, séquences (bloc & flow), flow mappings, chaînes quotées
avec échappements, blocs littéraux/pliés (``|``, ``>``), commentaires et scalaires YAML 1.2
(``NO`` / ``OFF`` / ``YES`` / ``ON`` restent des chaînes, évitant le piège YAML 1.1).
Si PyYAML est installé, ``load_yaml`` peut l'utiliser ou retomber sur le parseur pur Python.
"""

from __future__ import annotations

import math
import re
from typing import Any

MAX_DEPTH = 64

_INT_RE = re.compile(r"^[+-]?(?:0|[1-9][0-9]*)$")
_HEX_RE = re.compile(r"^0x[0-9a-fA-F]+$")
_OCT_RE = re.compile(r"^0o[0-7]+$")
_FLOAT_RE = re.compile(r"^[+-]?(?:[0-9]+\.[0-9]*|\.[0-9]+|[0-9]+[eE][+-]?[0-9]+|[0-9]+\.[0-9]*[eE][+-]?[0-9]+)$")


class YamlParseError(ValueError):
    """Erreur de syntaxe YAML avec numéro de ligne et de colonne (1-indexés)."""

    def __init__(self, message: str, line: int = 1, column: int = 1) -> None:
        self.line = line
        self.column = column
        super().__init__(f"Erreur YAML (ligne {line}, col {column}) : {message}")


def _strip_comment(text: str) -> str:
    """Retire un commentaire ``# ...`` en dehors des guillemets."""
    in_single = False
    in_double = False
    i = 0
    length = len(text)
    while i < length:
        ch = text[i]
        if in_double:
            if ch == "\\":
                i += 2
                continue
            if ch == '"':
                in_double = False
        elif in_single:
            if ch == "'":
                if i + 1 < length and text[i + 1] == "'":
                    i += 2
                    continue
                in_single = False
        else:
            if ch == '"':
                in_double = True
            elif ch == "'":
                in_single = True
            elif ch == "#" and (i == 0 or text[i - 1] in (" ", "\t")):
                return text[:i].rstrip()
        i += 1
    return text.rstrip()


def _find_key_sep(text: str, line_no: int) -> int | None:
    """Trouve l'index du séparateur ``:`` de clé (hors guillemets et flow)."""
    in_single = False
    in_double = False
    brace_depth = 0
    bracket_depth = 0
    i = 0
    length = len(text)
    while i < length:
        ch = text[i]
        if in_double:
            if ch == "\\":
                i += 2
                continue
            if ch == '"':
                in_double = False
        elif in_single:
            if ch == "'":
                if i + 1 < length and text[i + 1] == "'":
                    i += 2
                    continue
                in_single = False
        else:
            if ch == '"':
                in_double = True
            elif ch == "'":
                in_single = True
            elif ch == "{":
                brace_depth += 1
            elif ch == "}":
                brace_depth -= 1
            elif ch == "[":
                bracket_depth += 1
            elif ch == "]":
                bracket_depth -= 1
            elif (
                ch == ":"
                and brace_depth == 0
                and bracket_depth == 0
                and (i + 1 == length or text[i + 1] in (" ", "\t"))
            ):
                return i
        i += 1
    if in_single or in_double:
        raise YamlParseError("chaîne non fermée", line_no, 1)
    return None


def _unescape_double(raw: str, line_no: int, col: int) -> str:
    """Décode les séquences d'échappement d'une chaîne entre guillemets doubles."""
    out: list[str] = []
    i = 0
    length = len(raw)
    escapes = {
        "n": "\n",
        "r": "\r",
        "t": "\t",
        "\\": "\\",
        '"': '"',
        "/": "/",
        "0": "\x00",
        "b": "\b",
        "f": "\f",
    }
    while i < length:
        ch = raw[i]
        if ch == "\\":
            if i + 1 >= length:
                raise YamlParseError("échappement incomplet", line_no, col + i)
            nxt = raw[i + 1]
            if nxt in escapes:
                out.append(escapes[nxt])
                i += 2
            elif nxt == "x" and i + 3 < length:
                try:
                    out.append(chr(int(raw[i + 2 : i + 4], 16)))
                except ValueError as exc:
                    raise YamlParseError("séquence \\x invalide", line_no, col + i) from exc
                i += 4
            elif nxt == "u" and i + 5 < length:
                try:
                    out.append(chr(int(raw[i + 2 : i + 6], 16)))
                except ValueError as exc:
                    raise YamlParseError("séquence \\u invalide", line_no, col + i) from exc
                i += 6
            else:
                raise YamlParseError(f"échappement inconnu \\{nxt}", line_no, col + i)
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _parse_scalar(raw: str, line_no: int, col: int, *, depth: int) -> Any:
    """Parse un scalaire YAML 1.2 ou une collection flow ``[...]`` / ``{...}``."""
    if depth > MAX_DEPTH:
        raise YamlParseError("profondeur de récursion maximale dépassée", line_no, col)
    s = raw.strip()
    if s == "":
        return None
    if s.startswith('"'):
        if len(s) < 2 or not s.endswith('"'):
            raise YamlParseError("guillemet double non fermé", line_no, col)
        # Vérifie qu'il n'y a pas de texte parasite après le guillemet fermant.
        end_idx = _find_closing_double(s, line_no, col)
        if end_idx != len(s) - 1:
            raise YamlParseError("caractères inattendus après guillemet double", line_no, col + end_idx + 1)
        return _unescape_double(s[1:-1], line_no, col + 1)
    if s.startswith("'"):
        end_idx = _find_closing_single(s, line_no, col)
        if end_idx != len(s) - 1:
            raise YamlParseError("caractères inattendus après guillemet simple", line_no, col + end_idx + 1)
        return s[1:-1].replace("''", "'")
    if s.startswith("["):
        return _parse_flow_seq(s, line_no, col, depth=depth + 1)
    if s.startswith("{"):
        return _parse_flow_map(s, line_no, col, depth=depth + 1)

    # YAML 1.2 Core Schema : uniquement null/~, true/false (jamais yes/no/on/off).
    if s in ("null", "Null", "NULL", "~"):
        return None
    if s in ("true", "True", "TRUE"):
        return True
    if s in ("false", "False", "FALSE"):
        return False
    if s in (".nan", ".NaN", ".NAN"):
        return math.nan
    if s in (".inf", ".Inf", ".INF", "+.inf", "+.Inf", "+.INF"):
        return math.inf
    if s in ("-.inf", "-.Inf", "-.INF"):
        return -math.inf
    if _INT_RE.match(s):
        return int(s)
    if _HEX_RE.match(s):
        return int(s, 16)
    if _OCT_RE.match(s):
        return int(s, 8)
    if _FLOAT_RE.match(s):
        return float(s)
    return s


def _find_closing_double(s: str, line_no: int, col: int) -> int:
    i = 1
    while i < len(s):
        if s[i] == "\\":
            i += 2
            continue
        if s[i] == '"':
            return i
        i += 1
    raise YamlParseError("guillemet double non fermé", line_no, col)


def _find_closing_single(s: str, line_no: int, col: int) -> int:
    i = 1
    while i < len(s):
        if s[i] == "'":
            if i + 1 < len(s) and s[i + 1] == "'":
                i += 2
                continue
            return i
        i += 1
    raise YamlParseError("guillemet simple non fermé", line_no, col)


def _split_flow_items(inner: str, line_no: int, col: int) -> list[str]:
    """Découpe les éléments séparés par des virgules en respectant guillemets et imbrication."""
    items: list[str] = []
    start = 0
    in_single = False
    in_double = False
    depth = 0
    i = 0
    while i < len(inner):
        ch = inner[i]
        if in_double:
            if ch == "\\":
                i += 2
                continue
            if ch == '"':
                in_double = False
        elif in_single:
            if ch == "'":
                if i + 1 < len(inner) and inner[i + 1] == "'":
                    i += 2
                    continue
                in_single = False
        else:
            if ch == '"':
                in_double = True
            elif ch == "'":
                in_single = True
            elif ch in "[{":
                depth += 1
                if depth > MAX_DEPTH:
                    raise YamlParseError("profondeur flow excessive", line_no, col + i)
            elif ch in "]}":
                depth -= 1
                if depth < 0:
                    raise YamlParseError(f"caractère de fermeture inattendu '{ch}'", line_no, col + i)
            elif ch == "," and depth == 0:
                piece = inner[start:i].strip()
                if piece:
                    items.append(piece)
                start = i + 1
        i += 1
    if in_single or in_double:
        raise YamlParseError("chaîne non fermée dans expression flow", line_no, col)
    if depth != 0:
        raise YamlParseError("crochets ou accolades non fermés", line_no, col)
    tail = inner[start:].strip()
    if tail:
        items.append(tail)
    return items


def _parse_flow_seq(s: str, line_no: int, col: int, *, depth: int) -> list[Any]:
    if not s.endswith("]"):
        raise YamlParseError("crochet ']' manquant", line_no, col)
    inner = s[1:-1].strip()
    if not inner:
        return []
    return [_parse_scalar(part, line_no, col + 1, depth=depth) for part in _split_flow_items(inner, line_no, col + 1)]


def _parse_flow_map(s: str, line_no: int, col: int, *, depth: int) -> dict[Any, Any]:
    if not s.endswith("}"):
        raise YamlParseError("accolade '}' manquante", line_no, col)
    inner = s[1:-1].strip()
    if not inner:
        return {}
    result: dict[Any, Any] = {}
    for part in _split_flow_items(inner, line_no, col + 1):
        sep = _find_key_sep(part, line_no)
        if sep is None:
            raise YamlParseError(f"paire clé:valeur attendue dans flow map ({part!r})", line_no, col + 1)
        key_raw = part[:sep].strip()
        val_raw = part[sep + 1 :].strip()
        key = _parse_scalar(key_raw, line_no, col + 1, depth=depth)
        if key in result:
            raise YamlParseError(f"clé dupliquée {key!r}", line_no, col + 1)
        result[key] = _parse_scalar(val_raw, line_no, col + sep + 2, depth=depth)
    return result


class _Parser:
    def __init__(self, lines: list[tuple[int, str]]) -> None:
        self.lines = lines
        self.pos = 0

    def _peek(self) -> tuple[int, str, int, str] | None:
        while self.pos < len(self.lines):
            line_no, raw = self.lines[self.pos]
            if "\t" in raw[: len(raw) - len(raw.lstrip(" \t"))]:
                raise YamlParseError("indentation par tabulation interdite en YAML", line_no, 1)
            stripped_comment = _strip_comment(raw)
            if not stripped_comment.strip():
                self.pos += 1
                continue
            indent = len(stripped_comment) - len(stripped_comment.lstrip(" "))
            return line_no, stripped_comment, indent, stripped_comment[indent:]
        return None

    def _parse_block_scalar(self, header: str, parent_indent: int, start_line: int) -> str:
        folded = header.startswith(">")
        chomp = ""
        rest = header[1:].strip()
        if rest in ("-", "+"):
            chomp = rest
        elif rest != "":
            raise YamlParseError(f"modificateur de bloc invalide: {header!r}", start_line, parent_indent + 1)
        collected: list[tuple[int, str]] = []
        block_indent: int | None = None
        while self.pos < len(self.lines):
            line_no, raw = self.lines[self.pos]
            if not raw.strip():
                collected.append((line_no, ""))
                self.pos += 1
                continue
            lead_spaces = len(raw) - len(raw.lstrip(" "))
            if lead_spaces <= parent_indent:
                break
            if block_indent is None:
                block_indent = lead_spaces
            elif lead_spaces < block_indent:
                raise YamlParseError("indentation incohérente dans bloc scalaire", line_no, lead_spaces + 1)
            collected.append((line_no, raw[block_indent:]))
            self.pos += 1

        # Retire les lignes vides de fin si chomp != '+'
        trailing_blanks = 0
        while collected and collected[-1][1] == "":
            collected.pop()
            trailing_blanks += 1
        body_lines = [text for _, text in collected]
        if not body_lines:
            return "\n" * trailing_blanks if chomp == "+" else ""
        if folded:
            paragraphs: list[str] = []
            buf: list[str] = []
            for text in body_lines:
                if text == "":
                    paragraphs.append(" ".join(buf))
                    buf = []
                else:
                    buf.append(text.strip())
            if buf:
                paragraphs.append(" ".join(buf))
            result = "\n".join(paragraphs)
        else:
            result = "\n".join(body_lines)
        if chomp == "-":
            return result
        if chomp == "+":
            return result + "\n" * (1 + trailing_blanks)
        return result + "\n"

    def parse_node(self, min_indent: int, *, depth: int = 0) -> Any:
        if depth > MAX_DEPTH:
            nxt = self._peek()
            line_no = nxt[0] if nxt else 1
            raise YamlParseError("profondeur d'imbrication maximale dépassée", line_no, 1)
        nxt = self._peek()
        if nxt is None:
            return None
        line_no, _raw, indent, content = nxt
        if indent < min_indent:
            return None
        if content == "-" or content.startswith("- "):
            return self._parse_sequence(indent, depth=depth)
        sep = _find_key_sep(content, line_no)
        if sep is not None:
            return self._parse_mapping(indent, depth=depth)
        self.pos += 1
        return _parse_scalar(content, line_no, indent + 1, depth=depth)

    def _parse_sequence(self, seq_indent: int, *, depth: int) -> list[Any]:
        result: list[Any] = []
        while True:
            nxt = self._peek()
            if nxt is None:
                break
            line_no, _raw, indent, content = nxt
            if indent < seq_indent:
                break
            if indent > seq_indent:
                raise YamlParseError("indentation inattendue dans une liste", line_no, indent + 1)
            if not (content == "-" or content.startswith("- ")):
                break
            self.pos += 1
            after_dash = content[1:].lstrip(" ") if len(content) > 1 else ""
            if after_dash == "":
                result.append(self.parse_node(seq_indent + 1, depth=depth + 1))
            elif after_dash in ("|", "|-", "|+", ">", ">-", ">+"):
                result.append(self._parse_block_scalar(after_dash, seq_indent, line_no))
            else:
                sep = _find_key_sep(after_dash, line_no)
                if sep is not None:
                    # Entrée mapping en ligne après `- ` : ex. `- id: foo`
                    inline_indent = indent + (len(content) - len(after_dash))
                    mapping = self._parse_mapping_entry_and_rest(
                        after_dash, sep, line_no, inline_indent, depth=depth + 1
                    )
                    result.append(mapping)
                else:
                    result.append(_parse_scalar(after_dash, line_no, indent + 3, depth=depth + 1))
        return result

    def _parse_mapping_entry_and_rest(
        self, first_content: str, sep: int, line_no: int, map_indent: int, *, depth: int
    ) -> dict[Any, Any]:
        result: dict[Any, Any] = {}
        key_raw = first_content[:sep].strip()
        val_raw = first_content[sep + 1 :].strip()
        key = _parse_scalar(key_raw, line_no, map_indent + 1, depth=depth)
        result[key] = self._parse_mapping_value(val_raw, map_indent, line_no, depth=depth)
        self._continue_mapping(result, map_indent, depth=depth)
        return result

    def _parse_mapping(self, map_indent: int, *, depth: int) -> dict[Any, Any]:
        result: dict[Any, Any] = {}
        self._continue_mapping(result, map_indent, depth=depth)
        return result

    def _continue_mapping(self, target: dict[Any, Any], map_indent: int, *, depth: int) -> None:
        while True:
            nxt = self._peek()
            if nxt is None:
                break
            line_no, _raw, indent, content = nxt
            if indent < map_indent:
                break
            if indent > map_indent:
                raise YamlParseError("indentation inattendue dans un mapping", line_no, indent + 1)
            if content == "-" or content.startswith("- "):
                break
            sep = _find_key_sep(content, line_no)
            if sep is None:
                raise YamlParseError("séparateur ':' attendu dans un mapping", line_no, indent + 1)
            self.pos += 1
            key_raw = content[:sep].strip()
            val_raw = content[sep + 1 :].strip()
            key = _parse_scalar(key_raw, line_no, indent + 1, depth=depth + 1)
            if key in target:
                raise YamlParseError(f"clé dupliquée {key!r}", line_no, indent + 1)
            target[key] = self._parse_mapping_value(val_raw, map_indent, line_no, depth=depth + 1)

    def _parse_mapping_value(self, val_raw: str, parent_indent: int, line_no: int, *, depth: int) -> Any:
        if val_raw in ("|", "|-", "|+", ">", ">-", ">+"):
            return self._parse_block_scalar(val_raw, parent_indent, line_no)
        if val_raw == "":
            nxt = self._peek()
            if nxt is None or nxt[2] <= parent_indent:
                if nxt is not None and nxt[2] == parent_indent and (nxt[3] == "-" or nxt[3].startswith("- ")):
                    return self.parse_node(parent_indent, depth=depth)
                return None
            return self.parse_node(parent_indent + 1, depth=depth)
        return _parse_scalar(val_raw, line_no, parent_indent + 1, depth=depth)


def loads_yaml_lite(text: str) -> Any:
    """Parse une chaîne YAML 1.2 (sous-ensemble sûr, zéro dépendance)."""
    if "\x00" in text:
        raise YamlParseError("caractère NUL interdit", 1, 1)
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    if normalized.startswith("\ufeff"):
        normalized = normalized[1:]
    raw_lines = normalized.split("\n")
    lines: list[tuple[int, str]] = []
    for idx, line in enumerate(raw_lines, start=1):
        stripped = line.strip()
        if stripped in ("---", "..."):
            continue
        lines.append((idx, line))
    parser = _Parser(lines)
    value = parser.parse_node(0, depth=0)
    trailing = parser._peek()
    if trailing is not None:
        raise YamlParseError("contenu inattendu en fin de document", trailing[0], trailing[2] + 1)
    return value


def load_yaml(text: str) -> Any:
    """Parse du YAML en utilisant ``yaml_lite`` (strict YAML 1.2, clés uniques)."""
    return loads_yaml_lite(text)
