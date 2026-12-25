//! Parseur TOML 1.0 pur Rust (zéro dépendance) : sections, tables imbriquées, `[[array]]`, tableaux et inline tables.

use crate::json::JsonValue;
use crate::sys_asm::simd_has_nul;
use std::collections::BTreeMap;
use std::fmt;

#[derive(Debug, Clone)]
pub struct TomlError {
    pub message: String,
    pub line: usize,
}

impl fmt::Display for TomlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Erreur TOML (ligne {}) : {}", self.line, self.message)
    }
}

impl std::error::Error for TomlError {}

fn err(msg: impl Into<String>, line: usize) -> TomlError {
    TomlError {
        message: msg.into(),
        line,
    }
}

fn strip_comment(line: &str) -> String {
    let bytes = line.as_bytes();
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
                in_single = false;
            }
        } else if ch == b'"' {
            in_double = true;
        } else if ch == b'\'' {
            in_single = true;
        } else if ch == b'#' {
            return line[..i].trim().to_string();
        }
        i += 1;
    }
    line.trim().to_string()
}

fn parse_key_path(raw: &str, line_no: usize) -> Result<Vec<String>, TomlError> {
    let mut parts = Vec::new();
    let mut cur = String::new();
    let mut in_double = false;
    let mut in_single = false;
    let mut chars = raw.trim().chars();
    while let Some(ch) = chars.next() {
        if in_double {
            if ch == '\\' {
                let nxt = chars
                    .next()
                    .ok_or_else(|| err("échappement incomplet dans clé", line_no))?;
                cur.push(nxt);
            } else if ch == '"' {
                in_double = false;
            } else {
                cur.push(ch);
            }
        } else if in_single {
            if ch == '\'' {
                in_single = false;
            } else {
                cur.push(ch);
            }
        } else if ch == '"' {
            in_double = true;
        } else if ch == '\'' {
            in_single = true;
        } else if ch == '.' {
            let trimmed = cur.trim();
            if trimmed.is_empty() {
                return Err(err("segment de clé vide", line_no));
            }
            parts.push(trimmed.to_string());
            cur.clear();
        } else {
            cur.push(ch);
        }
    }
    if in_double || in_single {
        return Err(err("guillemet non fermé dans clé TOML", line_no));
    }
    let last = cur.trim();
    if last.is_empty() {
        return Err(err("clé TOML vide", line_no));
    }
    parts.push(last.to_string());
    Ok(parts)
}

fn find_top_level_eq(line: &str) -> Option<usize> {
    let bytes = line.as_bytes();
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
                in_single = false;
            }
        } else if ch == b'"' {
            in_double = true;
        } else if ch == b'\'' {
            in_single = true;
        } else if ch == b'=' {
            return Some(i);
        }
        i += 1;
    }
    None
}

fn parse_double_str(raw: &str, line_no: usize) -> Result<(String, usize), TomlError> {
    let mut out = String::new();
    let mut chars = raw.char_indices();
    chars.next(); // skip opening '"'
    while let Some((i, ch)) = chars.next() {
        if ch == '\\' {
            let (_, nxt) = chars
                .next()
                .ok_or_else(|| err("échappement incomplet", line_no))?;
            match nxt {
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                '\\' => out.push('\\'),
                '"' => out.push('"'),
                'b' => out.push('\x08'),
                'f' => out.push('\x0c'),
                'u' => {
                    let mut hex = String::with_capacity(4);
                    for _ in 0..4 {
                        let (_, h) = chars
                            .next()
                            .ok_or_else(|| err("séquence \\u invalide", line_no))?;
                        hex.push(h);
                    }
                    let cp = u32::from_str_radix(&hex, 16)
                        .map_err(|_| err("séquence \\u invalide", line_no))?;
                    out.push(char::from_u32(cp).ok_or_else(|| err("codepoint invalide", line_no))?);
                }
                _ => return Err(err(format!("échappement inconnu \\{nxt}"), line_no)),
            }
        } else if ch == '"' {
            return Ok((out, i + 1));
        } else {
            out.push(ch);
        }
    }
    Err(err("guillemet double non fermé", line_no))
}

fn split_csv(inner: &str, line_no: usize) -> Result<Vec<String>, TomlError> {
    let bytes = inner.as_bytes();
    let mut parts = Vec::new();
    let mut start = 0;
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
                in_single = false;
            }
        } else {
            match ch {
                b'"' => in_double = true,
                b'\'' => in_single = true,
                b'[' | b'{' => depth += 1,
                b']' | b'}' => {
                    depth -= 1;
                    if depth < 0 {
                        return Err(err("fermeture inattendue", line_no));
                    }
                }
                b',' if depth == 0 => {
                    let s = inner[start..i].trim();
                    if !s.is_empty() {
                        parts.push(s.to_string());
                    }
                    start = i + 1;
                }
                _ => {}
            }
        }
        i += 1;
    }
    if in_single || in_double || depth != 0 {
        return Err(err("tableau ou table inline non fermé(e)", line_no));
    }
    let tail = inner[start..].trim();
    if !tail.is_empty() {
        parts.push(tail.to_string());
    }
    Ok(parts)
}

fn parse_value(raw: &str, line_no: usize) -> Result<JsonValue, TomlError> {
    let s = raw.trim();
    if s.is_empty() {
        return Err(err("valeur TOML manquante", line_no));
    }
    if s.starts_with('"') {
        let (st, end) = parse_double_str(s, line_no)?;
        if end != s.len() {
            return Err(err("caractères inattendus après chaîne", line_no));
        }
        return Ok(JsonValue::Str(st));
    }
    if s.starts_with('\'') {
        if s.len() < 2 || !s.ends_with('\'') {
            return Err(err("chaîne littérale non fermée", line_no));
        }
        let inner = &s[1..s.len() - 1];
        if inner.contains('\'') {
            return Err(err("apostrophe inattendue dans chaîne littérale", line_no));
        }
        return Ok(JsonValue::Str(inner.to_string()));
    }
    if s.starts_with('[') {
        if !s.ends_with(']') {
            return Err(err("crochet ']' manquant", line_no));
        }
        let inner = s[1..s.len() - 1].trim();
        if inner.is_empty() {
            return Ok(JsonValue::Array(Vec::new()));
        }
        let mut arr = Vec::new();
        for part in split_csv(inner, line_no)? {
            arr.push(parse_value(&part, line_no)?);
        }
        return Ok(JsonValue::Array(arr));
    }
    if s.starts_with('{') {
        if !s.ends_with('}') {
            return Err(err("accolade '}' manquante", line_no));
        }
        let inner = s[1..s.len() - 1].trim();
        if inner.is_empty() {
            return Ok(JsonValue::Object(BTreeMap::new()));
        }
        let mut map = BTreeMap::new();
        for part in split_csv(inner, line_no)? {
            let eq = find_top_level_eq(&part)
                .ok_or_else(|| err("'=' attendu dans table inline", line_no))?;
            let key_path = parse_key_path(&part[..eq], line_no)?;
            let val = parse_value(&part[eq + 1..], line_no)?;
            insert_dotted(&mut map, &key_path, val, line_no)?;
        }
        return Ok(JsonValue::Object(map));
    }
    match s {
        "true" => return Ok(JsonValue::Bool(true)),
        "false" => return Ok(JsonValue::Bool(false)),
        "nan" | "+nan" | "-nan" => return Ok(JsonValue::Float(f64::NAN)),
        "inf" | "+inf" => return Ok(JsonValue::Float(f64::INFINITY)),
        "-inf" => return Ok(JsonValue::Float(f64::NEG_INFINITY)),
        _ => {}
    }
    let clean = s.replace('_', "");
    if let Some(hex) = clean.strip_prefix("0x") {
        let v = i64::from_str_radix(hex, 16)
            .map_err(|_| err(format!("entier hex invalide: {s}"), line_no))?;
        return Ok(JsonValue::Int(v));
    }
    if clean.contains('.') || clean.contains('e') || clean.contains('E') {
        let f: f64 = clean
            .parse()
            .map_err(|_| err(format!("flottant invalide: {s}"), line_no))?;
        return Ok(JsonValue::Float(f));
    }
    let i: i64 = clean
        .parse()
        .map_err(|_| err(format!("valeur TOML invalide: {s}"), line_no))?;
    Ok(JsonValue::Int(i))
}

fn insert_dotted(
    root: &mut BTreeMap<String, JsonValue>,
    path: &[String],
    val: JsonValue,
    line_no: usize,
) -> Result<(), TomlError> {
    if path.is_empty() {
        return Err(err("chemin de clé vide", line_no));
    }
    let mut cur = root;
    for seg in &path[..path.len() - 1] {
        let entry = cur
            .entry(seg.clone())
            .or_insert_with(|| JsonValue::Object(BTreeMap::new()));
        match entry {
            JsonValue::Object(m) => cur = m,
            _ => {
                return Err(err(
                    format!("conflit de clé sur {seg:?} (déjà défini comme scalaire)"),
                    line_no,
                ));
            }
        }
    }
    let leaf = path.last().expect("non-empty").clone();
    if cur.insert(leaf.clone(), val).is_some() {
        return Err(err(format!("clé TOML dupliquée: {leaf:?}"), line_no));
    }
    Ok(())
}

/// Navigue vers la table active (en suivant le dernier élément si un segment est un `[[array]]`).
fn ensure_active_table<'a>(
    root: &'a mut BTreeMap<String, JsonValue>,
    path: &[String],
    is_array_elem: bool,
    line_no: usize,
) -> Result<&'a mut BTreeMap<String, JsonValue>, TomlError> {
    let mut cur = root;
    for (idx, seg) in path.iter().enumerate() {
        let is_last = idx + 1 == path.len();
        if is_last && is_array_elem {
            let entry = cur
                .entry(seg.clone())
                .or_insert_with(|| JsonValue::Array(Vec::new()));
            let arr = match entry {
                JsonValue::Array(a) => a,
                _ => {
                    return Err(err(format!("conflit de type sur [[{seg}]]"), line_no));
                }
            };
            arr.push(JsonValue::Object(BTreeMap::new()));
            return match arr.last_mut() {
                Some(JsonValue::Object(m)) => Ok(m),
                _ => unreachable!(),
            };
        }
        let entry = cur
            .entry(seg.clone())
            .or_insert_with(|| JsonValue::Object(BTreeMap::new()));
        cur = match entry {
            JsonValue::Object(m) => m,
            JsonValue::Array(a) => match a.last_mut() {
                Some(JsonValue::Object(m)) => m,
                _ => {
                    return Err(err(format!("tableau {seg:?} sans objet courant"), line_no));
                }
            },
            _ => {
                return Err(err(format!("conflit de table sur {seg:?}"), line_no));
            }
        };
    }
    Ok(cur)
}

pub fn load_toml(text: &str) -> Result<JsonValue, TomlError> {
    if simd_has_nul(text.as_bytes()) {
        return Err(err("caractère NUL interdit", 1));
    }
    let normalized = text.replace("\r\n", "\n").replace('\r', "\n");
    let stripped = normalized.strip_prefix('\u{feff}').unwrap_or(&normalized);
    let mut root = BTreeMap::new();
    let mut active_path: Vec<String> = Vec::new();
    let raw_lines: Vec<&str> = stripped.split('\n').collect();
    let mut idx = 0usize;

    while idx < raw_lines.len() {
        let line_no = idx + 1;
        let line = strip_comment(raw_lines[idx]);
        idx += 1;
        if line.is_empty() {
            continue;
        }
        if line.starts_with("[[") && line.ends_with("]]") {
            let path = parse_key_path(&line[2..line.len() - 2], line_no)?;
            let _ = ensure_active_table(&mut root, &path, true, line_no)?;
            active_path = path;
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            let path = parse_key_path(&line[1..line.len() - 1], line_no)?;
            let _ = ensure_active_table(&mut root, &path, false, line_no)?;
            active_path = path;
            continue;
        }
        let eq = find_top_level_eq(&line).ok_or_else(|| err("'=' attendu", line_no))?;
        let key_path = parse_key_path(&line[..eq], line_no)?;
        let mut val_str = line[eq + 1..].trim().to_string();

        // Gère les tableaux multi-lignes simples `[ ... \n ... ]`.
        if val_str.starts_with('[') && !val_str.ends_with(']') {
            while idx < raw_lines.len() {
                let cont = strip_comment(raw_lines[idx]);
                idx += 1;
                if cont.is_empty() {
                    continue;
                }
                val_str.push(' ');
                val_str.push_str(&cont);
                if val_str.ends_with(']') {
                    break;
                }
            }
        }
        let val = parse_value(&val_str, line_no)?;
        let target = if active_path.is_empty() {
            &mut root
        } else {
            ensure_active_table(&mut root, &active_path, false, line_no)?
        };
        insert_dotted(target, &key_path, val, line_no)?;
    }

    Ok(JsonValue::Object(root))
}
