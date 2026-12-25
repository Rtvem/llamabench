//! Parseur YAML 1.2 pur Rust (zéro dépendance, anti-problème Norvège, clés uniques, erreurs ligne/colonne).

use crate::json::JsonValue;
use crate::sys_asm::simd_has_nul;
use std::collections::BTreeMap;
use std::fmt;

const MAX_DEPTH: usize = 64;

#[derive(Debug, Clone)]
pub struct YamlError {
    pub message: String,
    pub line: usize,
    pub column: usize,
}

impl fmt::Display for YamlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Erreur YAML (ligne {}, col {}) : {}",
            self.line, self.column, self.message
        )
    }
}

impl std::error::Error for YamlError {}

fn err(msg: impl Into<String>, line: usize, column: usize) -> YamlError {
    YamlError {
        message: msg.into(),
        line,
        column,
    }
}

fn strip_comment(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut in_single = false;
    let mut in_double = false;
    let mut i = 0;
    while i < bytes.len() {
        let ch = bytes[i];
        if in_double {
            if ch == b'\\' {
                i += 2;
                continue;
            }
            if ch == b'"' {
                in_double = false;
            }
        } else if in_single {
            if ch == b'\'' {
                if i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
                    i += 2;
                    continue;
                }
                in_single = false;
            }
        } else if ch == b'"' {
            in_double = true;
        } else if ch == b'\'' {
            in_single = true;
        } else if ch == b'#' && (i == 0 || bytes[i - 1] == b' ' || bytes[i - 1] == b'\t') {
            return text[..i].trim_end().to_string();
        }
        i += 1;
    }
    text.trim_end().to_string()
}

fn find_key_sep(text: &str, line_no: usize) -> Result<Option<usize>, YamlError> {
    let bytes = text.as_bytes();
    let mut in_single = false;
    let mut in_double = false;
    let mut brace = 0usize;
    let mut bracket = 0usize;
    let mut i = 0;
    while i < bytes.len() {
        let ch = bytes[i];
        if in_double {
            if ch == b'\\' {
                i += 2;
                continue;
            }
            if ch == b'"' {
                in_double = false;
            }
        } else if in_single {
            if ch == b'\'' {
                if i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
                    i += 2;
                    continue;
                }
                in_single = false;
            }
        } else {
            match ch {
                b'"' => in_double = true,
                b'\'' => in_single = true,
                b'{' => brace += 1,
                b'}' => brace = brace.saturating_sub(1),
                b'[' => bracket += 1,
                b']' => bracket = bracket.saturating_sub(1),
                b':' if brace == 0
                    && bracket == 0
                    && (i + 1 == bytes.len() || bytes[i + 1] == b' ' || bytes[i + 1] == b'\t') =>
                {
                    return Ok(Some(i));
                }
                _ => {}
            }
        }
        i += 1;
    }
    if in_single || in_double {
        return Err(err("chaîne non fermée", line_no, 1));
    }
    Ok(None)
}

fn find_closing_double(s: &str, line_no: usize, col: usize) -> Result<usize, YamlError> {
    let bytes = s.as_bytes();
    let mut i = 1;
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            i += 2;
            continue;
        }
        if bytes[i] == b'"' {
            return Ok(i);
        }
        i += 1;
    }
    Err(err("guillemet double non fermé", line_no, col))
}

fn find_closing_single(s: &str, line_no: usize, col: usize) -> Result<usize, YamlError> {
    let bytes = s.as_bytes();
    let mut i = 1;
    while i < bytes.len() {
        if bytes[i] == b'\'' {
            if i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
                i += 2;
                continue;
            }
            return Ok(i);
        }
        i += 1;
    }
    Err(err("guillemet simple non fermé", line_no, col))
}

fn unescape_double(raw: &str, line_no: usize, col: usize) -> Result<String, YamlError> {
    let mut out = String::new();
    let mut chars = raw.char_indices();
    while let Some((i, ch)) = chars.next() {
        if ch == '\\' {
            let (_, nxt) = chars
                .next()
                .ok_or_else(|| err("échappement incomplet", line_no, col + i))?;
            match nxt {
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                '\\' => out.push('\\'),
                '"' => out.push('"'),
                '/' => out.push('/'),
                '0' => return Err(err("caractère NUL interdit", line_no, col + i)),
                'b' => out.push('\x08'),
                'f' => out.push('\x0c'),
                'u' => {
                    let mut hex = String::with_capacity(4);
                    for _ in 0..4 {
                        let (_, h) = chars
                            .next()
                            .ok_or_else(|| err("séquence \\u invalide", line_no, col + i))?;
                        hex.push(h);
                    }
                    let cp = u32::from_str_radix(&hex, 16)
                        .map_err(|_| err("séquence \\u invalide", line_no, col + i))?;
                    let c = char::from_u32(cp)
                        .ok_or_else(|| err("codepoint Unicode invalide", line_no, col + i))?;
                    out.push(c);
                }
                _ => {
                    return Err(err(
                        format!("échappement inconnu \\{nxt}"),
                        line_no,
                        col + i,
                    ))
                }
            }
        } else {
            out.push(ch);
        }
    }
    Ok(out)
}

fn split_flow_items(inner: &str, line_no: usize, col: usize) -> Result<Vec<String>, YamlError> {
    let bytes = inner.as_bytes();
    let mut items = Vec::new();
    let mut start = 0usize;
    let mut in_single = false;
    let mut in_double = false;
    let mut depth = 0i32;
    let mut i = 0;
    while i < bytes.len() {
        let ch = bytes[i];
        if in_double {
            if ch == b'\\' {
                i += 2;
                continue;
            }
            if ch == b'"' {
                in_double = false;
            }
        } else if in_single {
            if ch == b'\'' {
                if i + 1 < bytes.len() && bytes[i + 1] == b'\'' {
                    i += 2;
                    continue;
                }
                in_single = false;
            }
        } else {
            match ch {
                b'"' => in_double = true,
                b'\'' => in_single = true,
                b'[' | b'{' => {
                    depth += 1;
                    if depth as usize > MAX_DEPTH {
                        return Err(err("profondeur flow excessive", line_no, col + i));
                    }
                }
                b']' | b'}' => {
                    depth -= 1;
                    if depth < 0 {
                        return Err(err(
                            format!("fermeture inattendue '{}'", ch as char),
                            line_no,
                            col + i,
                        ));
                    }
                }
                b',' if depth == 0 => {
                    let piece = inner[start..i].trim();
                    if !piece.is_empty() {
                        items.push(piece.to_string());
                    }
                    start = i + 1;
                }
                _ => {}
            }
        }
        i += 1;
    }
    if in_single || in_double {
        return Err(err("chaîne non fermée dans expression flow", line_no, col));
    }
    if depth != 0 {
        return Err(err("crochets ou accolades non fermés", line_no, col));
    }
    let tail = inner[start..].trim();
    if !tail.is_empty() {
        items.push(tail.to_string());
    }
    Ok(items)
}

fn parse_scalar(
    raw: &str,
    line_no: usize,
    col: usize,
    depth: usize,
) -> Result<JsonValue, YamlError> {
    if depth > MAX_DEPTH {
        return Err(err("profondeur maximale dépassée", line_no, col));
    }
    let s = raw.trim();
    if s.is_empty() {
        return Ok(JsonValue::Null);
    }
    if s.starts_with('"') {
        let end = find_closing_double(s, line_no, col)?;
        if end != s.len() - 1 {
            return Err(err(
                "caractères inattendus après guillemet double",
                line_no,
                col + end + 1,
            ));
        }
        return Ok(JsonValue::Str(unescape_double(
            &s[1..end],
            line_no,
            col + 1,
        )?));
    }
    if s.starts_with('\'') {
        let end = find_closing_single(s, line_no, col)?;
        if end != s.len() - 1 {
            return Err(err(
                "caractères inattendus après guillemet simple",
                line_no,
                col + end + 1,
            ));
        }
        return Ok(JsonValue::Str(s[1..end].replace("''", "'")));
    }
    if s.starts_with('[') {
        if !s.ends_with(']') {
            return Err(err("crochet ']' manquant", line_no, col));
        }
        let inner = s[1..s.len() - 1].trim();
        if inner.is_empty() {
            return Ok(JsonValue::Array(Vec::new()));
        }
        let mut out = Vec::new();
        for part in split_flow_items(inner, line_no, col + 1)? {
            out.push(parse_scalar(&part, line_no, col + 1, depth + 1)?);
        }
        return Ok(JsonValue::Array(out));
    }
    if s.starts_with('{') {
        if !s.ends_with('}') {
            return Err(err("accolade '}' manquante", line_no, col));
        }
        let inner = s[1..s.len() - 1].trim();
        if inner.is_empty() {
            return Ok(JsonValue::Object(BTreeMap::new()));
        }
        let mut map = BTreeMap::new();
        for part in split_flow_items(inner, line_no, col + 1)? {
            let sep = find_key_sep(&part, line_no)?.ok_or_else(|| {
                err(
                    format!("paire clé:valeur attendue ({part:?})"),
                    line_no,
                    col,
                )
            })?;
            let k = match parse_scalar(&part[..sep], line_no, col + 1, depth + 1)? {
                JsonValue::Str(ks) => ks,
                other => other.to_json_string(),
            };
            let v = parse_scalar(&part[sep + 1..], line_no, col + sep + 2, depth + 1)?;
            if map.insert(k.clone(), v).is_some() {
                return Err(err(format!("clé dupliquée {k:?}"), line_no, col + 1));
            }
        }
        return Ok(JsonValue::Object(map));
    }

    // YAML 1.2 Core Schema strict : NO/OFF/YES/ON restent des chaînes.
    match s {
        "null" | "Null" | "NULL" | "~" => return Ok(JsonValue::Null),
        "true" | "True" | "TRUE" => return Ok(JsonValue::Bool(true)),
        "false" | "False" | "FALSE" => return Ok(JsonValue::Bool(false)),
        ".nan" | ".NaN" | ".NAN" => return Ok(JsonValue::Float(f64::NAN)),
        ".inf" | ".Inf" | ".INF" | "+.inf" | "+.Inf" | "+.INF" => {
            return Ok(JsonValue::Float(f64::INFINITY));
        }
        "-.inf" | "-.Inf" | "-.INF" => return Ok(JsonValue::Float(f64::NEG_INFINITY)),
        _ => {}
    }
    if let Some(hex) = s.strip_prefix("0x") {
        if !hex.is_empty() && hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            if let Ok(v) = i64::from_str_radix(hex, 16) {
                return Ok(JsonValue::Int(v));
            }
        }
    }
    if let Some(oct) = s.strip_prefix("0o") {
        if !oct.is_empty() && oct.bytes().all(|b| (b'0'..=b'7').contains(&b)) {
            if let Ok(v) = i64::from_str_radix(oct, 8) {
                return Ok(JsonValue::Int(v));
            }
        }
    }
    if is_strict_int(s) {
        if let Ok(v) = s.parse::<i64>() {
            return Ok(JsonValue::Int(v));
        }
    }
    if is_strict_float(s) {
        if let Ok(v) = s.parse::<f64>() {
            return Ok(JsonValue::Float(v));
        }
    }
    Ok(JsonValue::Str(s.to_string()))
}

fn is_strict_int(s: &str) -> bool {
    let body = s
        .strip_prefix('+')
        .or_else(|| s.strip_prefix('-'))
        .unwrap_or(s);
    if body.is_empty() {
        return false;
    }
    if body == "0" {
        return true;
    }
    let bytes = body.as_bytes();
    (b'1'..=b'9').contains(&bytes[0]) && bytes[1..].iter().all(|b| b.is_ascii_digit())
}

fn is_strict_float(s: &str) -> bool {
    let body = s
        .strip_prefix('+')
        .or_else(|| s.strip_prefix('-'))
        .unwrap_or(s);
    if body.is_empty() || (!body.contains('.') && !body.contains('e') && !body.contains('E')) {
        return false;
    }
    let (mant, exp_opt) = if let Some(idx) = body.find(['e', 'E']) {
        (&body[..idx], Some(&body[idx + 1..]))
    } else {
        (body, None)
    };
    let mant_ok = if let Some(dot) = mant.find('.') {
        let left = &mant[..dot];
        let right = &mant[dot + 1..];
        if right.contains('.') {
            return false;
        }
        (!left.is_empty() || !right.is_empty())
            && left.bytes().all(|b| b.is_ascii_digit())
            && right.bytes().all(|b| b.is_ascii_digit())
    } else {
        !mant.is_empty() && mant.bytes().all(|b| b.is_ascii_digit())
    };
    if !mant_ok {
        return false;
    }
    if let Some(exp) = exp_opt {
        let eb = exp
            .strip_prefix('+')
            .or_else(|| exp.strip_prefix('-'))
            .unwrap_or(exp);
        !eb.is_empty() && eb.bytes().all(|b| b.is_ascii_digit())
    } else {
        true
    }
}

struct YamlParser {
    lines: Vec<(usize, String)>,
    pos: usize,
}

impl YamlParser {
    fn peek(&mut self) -> Result<Option<(usize, String, usize, String)>, YamlError> {
        while self.pos < self.lines.len() {
            let (line_no, raw) = &self.lines[self.pos];
            let leading_len = raw.len() - raw.trim_start_matches([' ', '\t']).len();
            if raw[..leading_len].contains('\t') {
                return Err(err(
                    "indentation par tabulation interdite en YAML",
                    *line_no,
                    1,
                ));
            }
            let stripped = strip_comment(raw);
            if stripped.trim().is_empty() {
                self.pos += 1;
                continue;
            }
            let indent = stripped.len() - stripped.trim_start_matches(' ').len();
            let content = stripped[indent..].to_string();
            return Ok(Some((*line_no, stripped, indent, content)));
        }
        Ok(None)
    }

    fn parse_block_scalar(
        &mut self,
        header: &str,
        parent_indent: usize,
        start_line: usize,
    ) -> Result<String, YamlError> {
        let folded = header.starts_with('>');
        let chomp = header[1..].trim();
        if !matches!(chomp, "" | "-" | "+") {
            return Err(err(
                format!("modificateur de bloc invalide: {header:?}"),
                start_line,
                parent_indent + 1,
            ));
        }
        let mut collected: Vec<String> = Vec::new();
        let mut block_indent: Option<usize> = None;
        while self.pos < self.lines.len() {
            let (line_no, raw) = &self.lines[self.pos];
            if raw.trim().is_empty() {
                collected.push(String::new());
                self.pos += 1;
                continue;
            }
            let lead = raw.len() - raw.trim_start_matches(' ').len();
            if lead <= parent_indent {
                break;
            }
            let bi = match block_indent {
                Some(b) => b,
                None => {
                    block_indent = Some(lead);
                    lead
                }
            };
            if lead < bi {
                return Err(err(
                    "indentation incohérente dans bloc scalaire",
                    *line_no,
                    lead + 1,
                ));
            }
            collected.push(raw[bi..].to_string());
            self.pos += 1;
        }
        let mut trailing_blanks = 0usize;
        while collected.last().is_some_and(|s| s.is_empty()) {
            collected.pop();
            trailing_blanks += 1;
        }
        if collected.is_empty() {
            return Ok(if chomp == "+" {
                "\n".repeat(trailing_blanks)
            } else {
                String::new()
            });
        }
        let body = if folded {
            let mut paras = Vec::new();
            let mut buf = Vec::new();
            for line in collected {
                if line.is_empty() {
                    paras.push(buf.join(" "));
                    buf.clear();
                } else {
                    buf.push(line.trim().to_string());
                }
            }
            if !buf.is_empty() {
                paras.push(buf.join(" "));
            }
            paras.join("\n")
        } else {
            collected.join("\n")
        };
        Ok(match chomp {
            "-" => body,
            "+" => format!("{body}{}", "\n".repeat(1 + trailing_blanks)),
            _ => format!("{body}\n"),
        })
    }

    fn parse_node(&mut self, min_indent: usize, depth: usize) -> Result<JsonValue, YamlError> {
        if depth > MAX_DEPTH {
            let line = self.peek()?.map(|x| x.0).unwrap_or(1);
            return Err(err("profondeur d'imbrication maximale dépassée", line, 1));
        }
        let Some((line_no, _raw, indent, content)) = self.peek()? else {
            return Ok(JsonValue::Null);
        };
        if indent < min_indent {
            return Ok(JsonValue::Null);
        }
        if content == "-" || content.starts_with("- ") {
            return self.parse_sequence(indent, depth);
        }
        if find_key_sep(&content, line_no)?.is_some() {
            return self.parse_mapping(indent, depth);
        }
        self.pos += 1;
        parse_scalar(&content, line_no, indent + 1, depth)
    }

    fn parse_sequence(&mut self, seq_indent: usize, depth: usize) -> Result<JsonValue, YamlError> {
        let mut out = Vec::new();
        while let Some((line_no, _raw, indent, content)) = self.peek()? {
            if indent < seq_indent {
                break;
            }
            if indent > seq_indent {
                return Err(err(
                    "indentation inattendue dans une liste",
                    line_no,
                    indent + 1,
                ));
            }
            if !(content == "-" || content.starts_with("- ")) {
                break;
            }
            self.pos += 1;
            let after_dash = if content.len() > 1 {
                content[1..].trim_start_matches(' ')
            } else {
                ""
            };
            if after_dash.is_empty() {
                out.push(self.parse_node(seq_indent + 1, depth + 1)?);
            } else if matches!(after_dash, "|" | "|-" | "|+" | ">" | ">-" | ">+") {
                out.push(JsonValue::Str(
                    self.parse_block_scalar(after_dash, seq_indent, line_no)?,
                ));
            } else if let Some(sep) = find_key_sep(after_dash, line_no)? {
                let inline_indent = indent + (content.len() - after_dash.len());
                let mut map = BTreeMap::new();
                let k = match parse_scalar(
                    &after_dash[..sep],
                    line_no,
                    inline_indent + 1,
                    depth + 1,
                )? {
                    JsonValue::Str(ks) => ks,
                    other => other.to_json_string(),
                };
                let val_raw = after_dash[sep + 1..].trim();
                let v = self.parse_mapping_value(val_raw, inline_indent, line_no, depth + 1)?;
                map.insert(k, v);
                self.continue_mapping(&mut map, inline_indent, depth + 1)?;
                out.push(JsonValue::Object(map));
            } else {
                out.push(parse_scalar(after_dash, line_no, indent + 3, depth + 1)?);
            }
        }
        Ok(JsonValue::Array(out))
    }

    fn parse_mapping(&mut self, map_indent: usize, depth: usize) -> Result<JsonValue, YamlError> {
        let mut map = BTreeMap::new();
        self.continue_mapping(&mut map, map_indent, depth)?;
        Ok(JsonValue::Object(map))
    }

    fn continue_mapping(
        &mut self,
        target: &mut BTreeMap<String, JsonValue>,
        map_indent: usize,
        depth: usize,
    ) -> Result<(), YamlError> {
        while let Some((line_no, _raw, indent, content)) = self.peek()? {
            if indent < map_indent {
                break;
            }
            if indent > map_indent {
                return Err(err(
                    "indentation inattendue dans un mapping",
                    line_no,
                    indent + 1,
                ));
            }
            if content == "-" || content.starts_with("- ") {
                break;
            }
            let sep = find_key_sep(&content, line_no)?.ok_or_else(|| {
                err(
                    "séparateur ':' attendu dans un mapping",
                    line_no,
                    indent + 1,
                )
            })?;
            self.pos += 1;
            let key = match parse_scalar(&content[..sep], line_no, indent + 1, depth + 1)? {
                JsonValue::Str(ks) => ks,
                other => other.to_json_string(),
            };
            let val_raw = content[sep + 1..].trim();
            let val = self.parse_mapping_value(val_raw, map_indent, line_no, depth + 1)?;
            if target.insert(key.clone(), val).is_some() {
                return Err(err(format!("clé dupliquée {key:?}"), line_no, indent + 1));
            }
        }
        Ok(())
    }

    fn parse_mapping_value(
        &mut self,
        val_raw: &str,
        parent_indent: usize,
        line_no: usize,
        depth: usize,
    ) -> Result<JsonValue, YamlError> {
        if matches!(val_raw, "|" | "|-" | "|+" | ">" | ">-" | ">+") {
            return Ok(JsonValue::Str(self.parse_block_scalar(
                val_raw,
                parent_indent,
                line_no,
            )?));
        }
        if val_raw.is_empty() {
            let nxt = self.peek()?;
            match nxt {
                None => return Ok(JsonValue::Null),
                Some((_, _, n_ind, n_content)) => {
                    if n_ind < parent_indent {
                        return Ok(JsonValue::Null);
                    }
                    if n_ind == parent_indent {
                        if n_content == "-" || n_content.starts_with("- ") {
                            return self.parse_node(parent_indent, depth);
                        }
                        return Ok(JsonValue::Null);
                    }
                    return self.parse_node(parent_indent + 1, depth);
                }
            }
        }
        parse_scalar(val_raw, line_no, parent_indent + 1, depth)
    }
}

pub fn load_yaml(text: &str) -> Result<JsonValue, YamlError> {
    if simd_has_nul(text.as_bytes()) {
        return Err(err("caractère NUL interdit", 1, 1));
    }
    let normalized = text.replace("\r\n", "\n").replace('\r', "\n");
    let stripped = normalized.strip_prefix('\u{feff}').unwrap_or(&normalized);
    let mut lines = Vec::new();
    for (idx, line) in stripped.split('\n').enumerate() {
        let t = line.trim();
        if t == "---" || t == "..." {
            continue;
        }
        lines.push((idx + 1, line.to_string()));
    }
    let mut parser = YamlParser { lines, pos: 0 };
    let val = parser.parse_node(0, 0)?;
    if let Some((ln, _, ind, _)) = parser.peek()? {
        return Err(err("contenu inattendu en fin de document", ln, ind + 1));
    }
    Ok(val)
}
