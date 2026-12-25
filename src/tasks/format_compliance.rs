//! Suite D : validation JSON stricte et validateur JSON Schema pur Rust (zéro dépendance).

use crate::json::{self, JsonValue, MAX_JSON_DEPTH};
use crate::types::{
    ErrorCategory, EvaluationResult, InferenceRunner, ItemStatus, SamplingParams, TaskItem,
};
use std::collections::{BTreeMap, HashSet};

#[derive(Debug, Clone)]
pub struct FormatValidationResult {
    pub passed: bool,
    pub score: f64,
    pub errors: Vec<String>,
    pub wrapped_in_markdown: bool,
    pub parse_error: String,
}

fn parse_strict_output(text: &str, strict_mode: bool) -> Result<(JsonValue, bool), String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err("Sortie vide".into());
    }
    let mut wrapped = false;
    let candidate = if let Some(after) = trimmed.strip_prefix("```") {
        wrapped = true;
        if strict_mode {
            return Err(
                "Sortie encadrée par des balises Markdown ```json (interdit en mode strict)".into(),
            );
        }
        let Some(nl) = after.find('\n') else {
            return Err("Bloc Markdown JSON invalide".into());
        };
        let inner = &after[nl + 1..];
        let Some(end) = inner.rfind("```") else {
            return Err("Bloc Markdown JSON tronqué".into());
        };
        inner[..end].trim()
    } else {
        trimmed
    };
    let parsed = json::parse_strict(candidate).map_err(|e| e.to_string())?;
    Ok((parsed, wrapped))
}

fn json_type_matches(value: &JsonValue, expected: &str) -> bool {
    match expected {
        "null" => matches!(value, JsonValue::Null),
        "boolean" => matches!(value, JsonValue::Bool(_)),
        "integer" => matches!(value, JsonValue::Int(_)),
        "number" => match value {
            JsonValue::Int(_) => true,
            JsonValue::Float(f) => f.is_finite(),
            _ => false,
        },
        "string" => matches!(value, JsonValue::Str(_)),
        "array" => matches!(value, JsonValue::Array(_)),
        "object" => matches!(value, JsonValue::Object(_)),
        _ => false,
    }
}

fn canonical_key_into(value: &JsonValue, out: &mut String) {
    use std::fmt::Write;
    match value {
        JsonValue::Null => out.push_str("null"),
        JsonValue::Bool(b) => out.push_str(if *b { "bool:true" } else { "bool:false" }),
        JsonValue::Int(i) => {
            let _ = write!(out, "int:{i}");
        }
        JsonValue::Float(f) => {
            if f.fract() == 0.0 && f.is_finite() && f.abs() < (i64::MAX as f64) {
                let _ = write!(out, "int:{}", *f as i64);
            } else {
                let _ = write!(out, "float:{f:?}");
            }
        }
        JsonValue::Str(s) => {
            let _ = write!(out, "str:{}:{s}", s.len());
        }
        JsonValue::Array(arr) => {
            out.push_str("arr:[");
            for (i, v) in arr.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                canonical_key_into(v, out);
            }
            out.push(']');
        }
        JsonValue::Object(map) => {
            out.push_str("obj:{");
            for (i, (k, v)) in map.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                let _ = write!(out, "{}:{k}:", k.len());
                canonical_key_into(v, out);
            }
            out.push('}');
        }
    }
}

fn json_equal(a: &JsonValue, b: &JsonValue) -> bool {
    match (a, b) {
        (JsonValue::Null, JsonValue::Null) => true,
        (JsonValue::Bool(x), JsonValue::Bool(y)) => x == y,
        (JsonValue::Int(x), JsonValue::Int(y)) => x == y,
        (JsonValue::Float(x), JsonValue::Float(y)) => {
            if x.fract() == 0.0
                && y.fract() == 0.0
                && x.is_finite()
                && y.is_finite()
                && x.abs() < (i64::MAX as f64)
                && y.abs() < (i64::MAX as f64)
            {
                (*x as i64) == (*y as i64)
            } else {
                x.to_bits() == y.to_bits() || (*x == 0.0 && *y == 0.0)
            }
        }
        (JsonValue::Int(i), JsonValue::Float(f)) | (JsonValue::Float(f), JsonValue::Int(i)) => {
            f.fract() == 0.0 && f.is_finite() && f.abs() < (i64::MAX as f64) && (*f as i64) == *i
        }
        (JsonValue::Str(x), JsonValue::Str(y)) => x == y,
        (JsonValue::Array(x), JsonValue::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y.iter()).all(|(a, b)| json_equal(a, b))
        }
        (JsonValue::Object(x), JsonValue::Object(y)) => {
            x.len() == y.len()
                && x.iter()
                    .zip(y.iter())
                    .all(|((kx, vx), (ky, vy))| kx == ky && json_equal(vx, vy))
        }
        _ => false,
    }
}

fn is_leap_year(y: i32) -> bool {
    (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0)
}

fn check_date(s: &str) -> bool {
    let b = s.as_bytes();
    if b.len() != 10 || b[4] != b'-' || b[7] != b'-' {
        return false;
    }
    let Ok(y) = s[0..4].parse::<i32>() else {
        return false;
    };
    let Ok(m) = s[5..7].parse::<u32>() else {
        return false;
    };
    let Ok(d) = s[8..10].parse::<u32>() else {
        return false;
    };
    if !(1..=12).contains(&m) || d == 0 {
        return false;
    }
    let max_d = match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(y) {
                29
            } else {
                28
            }
        }
        _ => return false,
    };
    d <= max_d
}

fn check_datetime(s: &str) -> bool {
    if s.len() < 20 {
        return false;
    }
    if !check_date(&s[..10]) {
        return false;
    }
    let sep = s.as_bytes()[10];
    if sep != b'T' && sep != b't' {
        return false;
    }
    let rest = &s[11..];
    if rest.len() < 9 {
        return false;
    }
    let (hh, mm, ss) = (&rest[0..2], &rest[3..5], &rest[6..8]);
    if rest.as_bytes()[2] != b':' || rest.as_bytes()[5] != b':' {
        return false;
    }
    let Ok(h) = hh.parse::<u32>() else {
        return false;
    };
    let Ok(mi) = mm.parse::<u32>() else {
        return false;
    };
    let Ok(sec) = ss.parse::<u32>() else {
        return false;
    };
    if h > 23 || mi > 59 || sec > 59 {
        return false;
    }
    let mut tz = &rest[8..];
    if let Some(after_dot) = tz.strip_prefix('.') {
        let digits = after_dot.bytes().take_while(u8::is_ascii_digit).count();
        if digits == 0 {
            return false;
        }
        tz = &after_dot[digits..];
    }
    if tz == "Z" || tz == "z" {
        return true;
    }
    if tz.len() == 6 && matches!(tz.as_bytes()[0], b'+' | b'-') && tz.as_bytes()[3] == b':' {
        if let (Ok(th), Ok(tm)) = (tz[1..3].parse::<u32>(), tz[4..6].parse::<u32>()) {
            return th <= 23 && tm <= 59;
        }
    }
    false
}

fn check_uuid(s: &str) -> bool {
    let b = s.as_bytes();
    if b.len() != 36 {
        return false;
    }
    for (i, &ch) in b.iter().enumerate() {
        if matches!(i, 8 | 13 | 18 | 23) {
            if ch != b'-' {
                return false;
            }
        } else if !ch.is_ascii_hexdigit() {
            return false;
        }
    }
    true
}

fn check_email(s: &str) -> bool {
    let Some((local, domain)) = s.split_once('@') else {
        return false;
    };
    if local.is_empty() || domain.is_empty() || domain.contains('@') || !domain.contains('.') {
        return false;
    }
    if domain.starts_with('.') || domain.ends_with('.') || domain.contains("..") {
        return false;
    }
    let ok_local = local
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b".!#$%&'*+/=?^_`{|}~-".contains(&b));
    let ok_domain = domain
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'.');
    ok_local && ok_domain
}

fn check_uri(s: &str) -> bool {
    if s.is_empty() || s.chars().any(char::is_whitespace) {
        return false;
    }
    let Some((scheme, rest)) = s.split_once(':') else {
        return false;
    };
    if scheme.is_empty()
        || !scheme.as_bytes()[0].is_ascii_alphabetic()
        || !scheme
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"+-.".contains(&b))
    {
        return false;
    }
    !rest.is_empty()
}

fn check_format(val: &str, fmt: &str) -> bool {
    match fmt {
        "email" => check_email(val),
        "date" => check_date(val),
        "date-time" => check_datetime(val),
        "uuid" => check_uuid(val),
        "uri" => check_uri(val),
        _ => true,
    }
}

/// Moteur de correspondance regex léger pur Rust (supporte `^`, `$`, classes `[A-Z]`, `{n}`, `{n,m}`, `+`, `*`, `?`, `.`, échappements).
fn match_simple_regex(pattern: &str, text: &str) -> bool {
    let anchored_start = pattern.starts_with('^');
    let anchored_end = pattern.ends_with('$') && !pattern.ends_with("\\$");
    let mut pat = pattern;
    if anchored_start {
        pat = &pat[1..];
    }
    if anchored_end {
        pat = &pat[..pat.len() - 1];
    }
    let atoms = compile_regex_atoms(pat);
    let chars: Vec<char> = text.chars().collect();
    if anchored_start {
        match_atoms_at(&atoms, &chars, 0, anchored_end)
    } else {
        (0..=chars.len()).any(|start| match_atoms_at(&atoms, &chars, start, anchored_end))
    }
}

#[derive(Clone)]
enum AtomKind {
    Any,
    Lit(char),
    Class(Vec<(char, char)>, bool),
}

#[derive(Clone)]
struct Atom {
    kind: AtomKind,
    min: usize,
    max: Option<usize>,
}

fn compile_regex_atoms(pat: &str) -> Vec<Atom> {
    let chars: Vec<char> = pat.chars().collect();
    let mut i = 0;
    let mut atoms = Vec::new();
    while i < chars.len() {
        let kind = match chars[i] {
            '\\' if i + 1 < chars.len() => {
                i += 1;
                match chars[i] {
                    'd' => AtomKind::Class(vec![('0', '9')], false),
                    'w' => {
                        AtomKind::Class(vec![('a', 'z'), ('A', 'Z'), ('0', '9'), ('_', '_')], false)
                    }
                    c => AtomKind::Lit(c),
                }
            }
            '.' => AtomKind::Any,
            '[' => {
                i += 1;
                let neg = i < chars.len() && chars[i] == '^';
                if neg {
                    i += 1;
                }
                let mut ranges = Vec::new();
                while i < chars.len() && chars[i] != ']' {
                    let c1 = chars[i];
                    if i + 2 < chars.len() && chars[i + 1] == '-' && chars[i + 2] != ']' {
                        ranges.push((c1, chars[i + 2]));
                        i += 3;
                    } else {
                        ranges.push((c1, c1));
                        i += 1;
                    }
                }
                AtomKind::Class(ranges, neg)
            }
            c => AtomKind::Lit(c),
        };
        i += 1;
        let (min, max) = if i < chars.len() {
            match chars[i] {
                '*' => {
                    i += 1;
                    (0, None)
                }
                '+' => {
                    i += 1;
                    (1, None)
                }
                '?' => {
                    i += 1;
                    (0, Some(1))
                }
                '{' => {
                    if let Some(close_rel) = chars[i + 1..].iter().position(|&c| c == '}') {
                        let inner: String = chars[i + 1..i + 1 + close_rel].iter().collect();
                        i += close_rel + 2;
                        if let Some((a, b)) = inner.split_once(',') {
                            let lo = a.trim().parse().unwrap_or(0);
                            let hi = if b.trim().is_empty() {
                                None
                            } else {
                                b.trim().parse().ok()
                            };
                            (lo, hi)
                        } else {
                            let n = inner.trim().parse().unwrap_or(1);
                            (n, Some(n))
                        }
                    } else {
                        (1, Some(1))
                    }
                }
                _ => (1, Some(1)),
            }
        } else {
            (1, Some(1))
        };
        atoms.push(Atom { kind, min, max });
    }
    atoms
}

fn atom_matches(kind: &AtomKind, c: char) -> bool {
    match kind {
        AtomKind::Any => c != '\n',
        AtomKind::Lit(l) => c == *l,
        AtomKind::Class(ranges, neg) => {
            let hit = ranges.iter().any(|&(lo, hi)| c >= lo && c <= hi);
            if *neg {
                !hit
            } else {
                hit
            }
        }
    }
}

fn match_atoms_at(atoms: &[Atom], chars: &[char], pos: usize, anchored_end: bool) -> bool {
    if atoms.is_empty() {
        return !anchored_end || pos == chars.len();
    }
    let atom = &atoms[0];
    let rest = &atoms[1..];
    let max_possible = match atom.max {
        Some(m) => m.min(chars.len().saturating_sub(pos)),
        None => chars.len().saturating_sub(pos),
    };
    let mut matched = 0usize;
    while matched < max_possible && atom_matches(&atom.kind, chars[pos + matched]) {
        matched += 1;
    }
    if matched < atom.min {
        return false;
    }
    for take in (atom.min..=matched).rev() {
        if match_atoms_at(rest, chars, pos + take, anchored_end) {
            return true;
        }
    }
    false
}

/// Vérifie exactement `val % mul == 0` en virgule fixe (échelle 1e9) pour éviter les artefacts IEEE-754 (`19.99 % 0.01`).
fn is_multiple_of_exact(val: f64, mul: f64) -> bool {
    if !val.is_finite() || !mul.is_finite() || mul <= 0.0 {
        return false;
    }
    let scale = 1_000_000_000.0;
    let sv = (val * scale).round();
    let sm = (mul * scale).round();
    if sm.abs() < 1.0 || sv.abs() > (i128::MAX as f64 / 2.0) {
        return (val / mul - (val / mul).round()).abs() < 1e-9;
    }
    let iv = sv as i128;
    let im = sm as i128;
    im != 0 && (iv % im) == 0
}

pub fn validate_json_schema(
    value: &JsonValue,
    schema: &BTreeMap<String, JsonValue>,
    path: &str,
    depth: usize,
) -> Vec<String> {
    if depth > MAX_JSON_DEPTH {
        return vec![format!(
            "{path}: profondeur de validation maximale dépassée"
        )];
    }
    let mut errors = Vec::new();

    if let Some(t) = schema.get("type") {
        match t {
            JsonValue::Str(expected) => {
                if !json_type_matches(value, expected) {
                    errors.push(format!(
                        "{path}: type attendu {expected:?}, reçu {}",
                        value.type_name()
                    ));
                    return errors;
                }
            }
            JsonValue::Array(list) => {
                let ok = list
                    .iter()
                    .filter_map(JsonValue::as_str)
                    .any(|et| json_type_matches(value, et));
                if !ok {
                    errors.push(format!("{path}: type non autorisé ({})", value.type_name()));
                    return errors;
                }
            }
            _ => {}
        }
    }

    if let Some(c) = schema.get("const") {
        if !json_equal(value, c) {
            errors.push(format!(
                "{path}: constante attendue {}, reçu {}",
                c.to_json_string(),
                value.to_json_string()
            ));
        }
    }

    if let Some(JsonValue::Array(en)) = schema.get("enum") {
        if !en.iter().any(|opt| json_equal(value, opt)) {
            errors.push(format!(
                "{path}: valeur {} absente de l'enum",
                value.to_json_string()
            ));
        }
    }

    if let JsonValue::Str(s) = value {
        let len = s.chars().count();
        if let Some(min_l) = schema.get("minLength").and_then(JsonValue::as_i64) {
            if (len as i64) < min_l {
                errors.push(format!("{path}: longueur {len} < minLength {min_l}"));
            }
        }
        if let Some(max_l) = schema.get("maxLength").and_then(JsonValue::as_i64) {
            if (len as i64) > max_l {
                errors.push(format!("{path}: longueur {len} > maxLength {max_l}"));
            }
        }
        if let Some(pat) = schema.get("pattern").and_then(JsonValue::as_str) {
            if !match_simple_regex(pat, s) {
                errors.push(format!("{path}: ne correspond pas au pattern {pat:?}"));
            }
        }
        if let Some(fmt) = schema.get("format").and_then(JsonValue::as_str) {
            if !check_format(s, fmt) {
                errors.push(format!("{path}: format invalide pour {fmt:?}: {s:?}"));
            }
        }
    }

    if let Some(fv) = match value {
        JsonValue::Int(i) => Some(*i as f64),
        JsonValue::Float(f) => Some(*f),
        _ => None,
    } {
        if !fv.is_finite() {
            errors.push(format!("{path}: nombre non fini"));
        } else {
            if let Some(min_v) = schema.get("minimum").and_then(JsonValue::as_f64) {
                if fv < min_v {
                    errors.push(format!("{path}: valeur {fv} < minimum {min_v}"));
                }
            }
            if let Some(max_v) = schema.get("maximum").and_then(JsonValue::as_f64) {
                if fv > max_v {
                    errors.push(format!("{path}: valeur {fv} > maximum {max_v}"));
                }
            }
            if let Some(emin) = schema.get("exclusiveMinimum").and_then(JsonValue::as_f64) {
                if fv <= emin {
                    errors.push(format!("{path}: valeur {fv} <= exclusiveMinimum {emin}"));
                }
            }
            if let Some(emax) = schema.get("exclusiveMaximum").and_then(JsonValue::as_f64) {
                if fv >= emax {
                    errors.push(format!("{path}: valeur {fv} >= exclusiveMaximum {emax}"));
                }
            }
            if let Some(mul) = schema.get("multipleOf").and_then(JsonValue::as_f64) {
                if !is_multiple_of_exact(fv, mul) {
                    errors.push(format!("{path}: {fv} n'est pas multiple exact de {mul}"));
                }
            }
        }
    }

    if let JsonValue::Array(arr) = value {
        if let Some(mi) = schema.get("minItems").and_then(JsonValue::as_i64) {
            if (arr.len() as i64) < mi {
                errors.push(format!("{path}: taille {} < minItems {mi}", arr.len()));
            }
        }
        if let Some(ma) = schema.get("maxItems").and_then(JsonValue::as_i64) {
            if (arr.len() as i64) > ma {
                errors.push(format!("{path}: taille {} > maxItems {ma}", arr.len()));
            }
        }
        if schema.get("uniqueItems").and_then(JsonValue::as_bool) == Some(true) {
            if arr.len() <= 16 {
                for (idx, item) in arr.iter().enumerate() {
                    if arr[..idx].iter().any(|prev| json_equal(prev, item)) {
                        errors.push(format!(
                            "{path}[{idx}]: élément dupliqué (uniqueItems violé)"
                        ));
                    }
                }
            } else {
                let mut seen: HashSet<String> = HashSet::with_capacity(arr.len());
                let mut key_buf = String::with_capacity(64);
                for (idx, item) in arr.iter().enumerate() {
                    key_buf.clear();
                    canonical_key_into(item, &mut key_buf);
                    if !seen.contains(key_buf.as_str()) {
                        seen.insert(key_buf.clone());
                    } else {
                        errors.push(format!(
                            "{path}[{idx}]: élément dupliqué (uniqueItems violé)"
                        ));
                    }
                }
            }
        }
        if let Some(JsonValue::Object(item_s)) = schema.get("items") {
            for (idx, item) in arr.iter().enumerate() {
                errors.extend(validate_json_schema(
                    item,
                    item_s,
                    &format!("{path}[{idx}]"),
                    depth + 1,
                ));
            }
        }
    }

    if let JsonValue::Object(map) = value {
        if let Some(JsonValue::Array(req)) = schema.get("required") {
            for r in req {
                if let Some(k) = r.as_str() {
                    if !map.contains_key(k) {
                        errors.push(format!("{path}: clé requise manquante {k:?}"));
                    }
                }
            }
        }
        if let Some(mp) = schema.get("minProperties").and_then(JsonValue::as_i64) {
            if (map.len() as i64) < mp {
                errors.push(format!("{path}: {} clés < minProperties {mp}", map.len()));
            }
        }
        if let Some(mp) = schema.get("maxProperties").and_then(JsonValue::as_i64) {
            if (map.len() as i64) > mp {
                errors.push(format!("{path}: {} clés > maxProperties {mp}", map.len()));
            }
        }
        let props = schema.get("properties").and_then(JsonValue::as_object);
        let add_props = schema.get("additionalProperties");
        for (k, v) in map {
            let cp = format!("{path}.{k}");
            if let Some(JsonValue::Object(sub_s)) = props.and_then(|p| p.get(k)) {
                errors.extend(validate_json_schema(v, sub_s, &cp, depth + 1));
            } else if matches!(add_props, Some(JsonValue::Bool(false))) {
                errors.push(format!("{cp}: propriété additionnelle interdite"));
            } else if let Some(JsonValue::Object(sub_s)) = add_props {
                errors.extend(validate_json_schema(v, sub_s, &cp, depth + 1));
            }
        }
    }

    if let Some(JsonValue::Array(all_of)) = schema.get("allOf") {
        for (i, sub) in all_of.iter().enumerate() {
            if let Some(sm) = sub.as_object() {
                errors.extend(validate_json_schema(
                    value,
                    sm,
                    &format!("{path}<allOf[{i}]>"),
                    depth + 1,
                ));
            }
        }
    }
    if let Some(JsonValue::Array(any_of)) = schema.get("anyOf") {
        let ok = any_of
            .iter()
            .filter_map(JsonValue::as_object)
            .any(|sm| validate_json_schema(value, sm, path, depth + 1).is_empty());
        if !ok {
            errors.push(format!("{path}: ne satisfait aucun sous-schéma anyOf"));
        }
    }
    if let Some(JsonValue::Array(one_of)) = schema.get("oneOf") {
        let matches = one_of
            .iter()
            .filter_map(JsonValue::as_object)
            .filter(|sm| validate_json_schema(value, sm, path, depth + 1).is_empty())
            .count();
        if matches != 1 {
            errors.push(format!(
                "{path}: oneOf attendu 1 correspondance, trouvé {matches}"
            ));
        }
    }
    if let Some(JsonValue::Object(not_s)) = schema.get("not") {
        if validate_json_schema(value, not_s, path, depth + 1).is_empty() {
            errors.push(format!(
                "{path}: ne doit pas satisfaire le sous-schéma 'not'"
            ));
        }
    }
    errors
}

pub fn evaluate_format_output(
    output: &str,
    schema: &BTreeMap<String, JsonValue>,
    strict_mode: bool,
) -> FormatValidationResult {
    let (parsed, wrapped) = match parse_strict_output(output, strict_mode) {
        Ok(ok) => ok,
        Err(e) => {
            return FormatValidationResult {
                passed: false,
                score: 0.0,
                errors: vec![e.clone()],
                wrapped_in_markdown: output.trim().starts_with("```"),
                parse_error: e,
            };
        }
    };
    let mut errs = validate_json_schema(&parsed, schema, "$", 0);
    if errs.is_empty() {
        return FormatValidationResult {
            passed: true,
            score: 1.0,
            errors: Vec::new(),
            wrapped_in_markdown: wrapped,
            parse_error: String::new(),
        };
    }
    let partial = (0.5 - 0.1 * errs.len() as f64).max(0.0);
    errs.truncate(20);
    FormatValidationResult {
        passed: false,
        score: (partial * 1000.0).round() / 1000.0,
        errors: errs,
        wrapped_in_markdown: wrapped,
        parse_error: String::new(),
    }
}

pub fn evaluate_item(
    runner: &mut dyn InferenceRunner,
    item: &TaskItem,
    sampling: &SamplingParams,
    strict_mode: bool,
) -> EvaluationResult {
    let resp = runner.chat_complete(
        &item.prompt,
        Some("Output ONLY valid raw JSON matching the schema. No markdown fences, no commentary."),
        Some(sampling),
        true,
        Some(&item.item_id),
        Some("format_compliance"),
    );
    let expected_s = item.expected.to_json_string();
    if resp.status != ItemStatus::Completed {
        let mut d = BTreeMap::new();
        d.insert(
            "mismatch_reason".into(),
            JsonValue::Str(format!("runner_{}", resp.error_category.as_str())),
        );
        return EvaluationResult {
            item_id: item.item_id.clone(),
            task_name: "format_compliance".into(),
            prompt: item.prompt.clone(),
            expected: expected_s,
            output: resp.text,
            passed: false,
            score: 0.0,
            status: resp.status,
            error_category: resp.error_category,
            error_message: resp.error_message,
            timings: resp.timings,
            diagnostics: d,
        };
    }
    let empty = BTreeMap::new();
    let schema = item.expected.as_object().unwrap_or(&empty);
    let verdict = evaluate_format_output(&resp.text, schema, strict_mode);
    let mut diags = BTreeMap::new();
    diags.insert(
        "errors".into(),
        JsonValue::Array(verdict.errors.into_iter().map(JsonValue::Str).collect()),
    );
    diags.insert(
        "wrapped_in_markdown".into(),
        JsonValue::Bool(verdict.wrapped_in_markdown),
    );
    diags.insert("parse_error".into(), JsonValue::Str(verdict.parse_error));
    diags.insert("strict_mode".into(), JsonValue::Bool(strict_mode));
    if let Some(cat) = item.metadata.get("category") {
        diags.insert("category".into(), cat.clone());
    }
    EvaluationResult {
        item_id: item.item_id.clone(),
        task_name: "format_compliance".into(),
        prompt: item.prompt.clone(),
        expected: expected_s,
        output: resp.text,
        passed: verdict.passed,
        score: verdict.score,
        status: ItemStatus::Completed,
        error_category: ErrorCategory::None,
        error_message: String::new(),
        timings: resp.timings,
        diagnostics: diags,
    }
}
