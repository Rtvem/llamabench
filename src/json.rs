//! Parseur et sérialiseur JSON strict pur Rust (rejet clés dupliquées, NaN/Inf, NUL via SSE2 ASM, profondeur > 64).

use crate::sys_asm::simd_has_nul;
use std::collections::BTreeMap;
use std::fmt;

pub const MAX_JSON_DEPTH: usize = 64;

#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            JsonValue::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            JsonValue::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            JsonValue::Int(i) => Some(*i),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            JsonValue::Int(i) => Some(*i as f64),
            JsonValue::Float(f) => Some(*f),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            JsonValue::Array(a) => Some(a.as_slice()),
            _ => None,
        }
    }

    pub fn as_object(&self) -> Option<&BTreeMap<String, JsonValue>> {
        match self {
            JsonValue::Object(o) => Some(o),
            _ => None,
        }
    }

    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        self.as_object().and_then(|o| o.get(key))
    }

    pub fn is_null(&self) -> bool {
        matches!(self, JsonValue::Null)
    }

    pub fn type_name(&self) -> &'static str {
        match self {
            JsonValue::Null => "null",
            JsonValue::Bool(_) => "boolean",
            JsonValue::Int(_) => "integer",
            JsonValue::Float(_) => "number",
            JsonValue::Str(_) => "string",
            JsonValue::Array(_) => "array",
            JsonValue::Object(_) => "object",
        }
    }

    /// Sérialisation JSON compacte canonique (clés triées via `BTreeMap`, NaN/Inf -> `null`).
    pub fn to_json_string(&self) -> String {
        let cap = match self {
            JsonValue::Object(m) => m.len().saturating_mul(24).max(64),
            JsonValue::Array(a) => a.len().saturating_mul(8).max(32),
            JsonValue::Str(s) => s.len() + 2,
            _ => 16,
        };
        let mut out = String::with_capacity(cap);
        self.write_compact(&mut out, false);
        out
    }

    /// Sérialisation JSON autorisant NaN/Infinity (uniquement pour tests chaos mock_server).
    pub fn to_json_string_allow_nonfinite(&self) -> String {
        let mut out = String::with_capacity(128);
        self.write_compact(&mut out, true);
        out
    }

    /// Sérialisation JSON indentée (2 espaces).
    pub fn to_json_pretty(&self) -> String {
        let mut out = String::with_capacity(128);
        self.write_pretty(&mut out, 0);
        out
    }

    fn write_compact(&self, out: &mut String, allow_nonfinite: bool) {
        match self {
            JsonValue::Null => out.push_str("null"),
            JsonValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            JsonValue::Int(i) => write_i64_stack(*i, out),
            JsonValue::Float(f) => {
                if f.is_finite() {
                    format_json_float(*f, out);
                } else if allow_nonfinite {
                    if f.is_nan() {
                        out.push_str("NaN");
                    } else if *f > 0.0 {
                        out.push_str("Infinity");
                    } else {
                        out.push_str("-Infinity");
                    }
                } else {
                    out.push_str("null");
                }
            }
            JsonValue::Str(s) => write_json_str(s, out),
            JsonValue::Array(arr) => {
                out.push('[');
                for (i, item) in arr.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write_compact(out, allow_nonfinite);
                }
                out.push(']');
            }
            JsonValue::Object(map) => {
                out.push('{');
                for (i, (k, v)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_json_str(k, out);
                    out.push(':');
                    v.write_compact(out, allow_nonfinite);
                }
                out.push('}');
            }
        }
    }

    fn write_pretty(&self, out: &mut String, indent: usize) {
        match self {
            JsonValue::Array(arr) if !arr.is_empty() => {
                out.push_str("[\n");
                for (i, item) in arr.iter().enumerate() {
                    push_indent(out, indent + 2);
                    item.write_pretty(out, indent + 2);
                    if i + 1 < arr.len() {
                        out.push(',');
                    }
                    out.push('\n');
                }
                push_indent(out, indent);
                out.push(']');
            }
            JsonValue::Object(map) if !map.is_empty() => {
                out.push_str("{\n");
                let len = map.len();
                for (i, (k, v)) in map.iter().enumerate() {
                    push_indent(out, indent + 2);
                    write_json_str(k, out);
                    out.push_str(": ");
                    v.write_pretty(out, indent + 2);
                    if i + 1 < len {
                        out.push(',');
                    }
                    out.push('\n');
                }
                push_indent(out, indent);
                out.push('}');
            }
            _ => self.write_compact(out, false),
        }
    }

    /// Sérialisation JSON sûre pour balise `<script>` HTML (échappe `<`, `>`, `&`, U+2028, U+2029).
    pub fn to_html_safe_json(&self) -> String {
        let raw = self.to_json_string();
        let bytes = raw.as_bytes();
        if crate::sys_asm::simd_find_byte(bytes, b'<').is_none()
            && crate::sys_asm::simd_find_byte(bytes, b'>').is_none()
            && crate::sys_asm::simd_find_byte(bytes, b'&').is_none()
            && crate::sys_asm::simd_find_byte(bytes, 0xE2).is_none()
        {
            return raw;
        }
        let mut out = String::with_capacity(raw.len() + 16);
        for ch in raw.chars() {
            match ch {
                '<' => out.push_str("\\u003c"),
                '>' => out.push_str("\\u003e"),
                '&' => out.push_str("\\u0026"),
                '\u{2028}' => out.push_str("\\u2028"),
                '\u{2029}' => out.push_str("\\u2029"),
                _ => out.push(ch),
            }
        }
        out
    }
}

#[inline]
fn write_i64_stack(v: i64, out: &mut String) {
    const DIGIT_PAIRS: &[u8; 200] = b"0001020304050607080910111213141516171819\
2021222324252627282930313233343536373839\
4041424344454647484950515253545556575859\
6061626364656667686970717273747576777879\
8081828384858687888990919293949596979899";
    let mut buf = [0u8; 24];
    let mut pos = buf.len();
    let neg = v < 0;
    let mut n = v.unsigned_abs();
    if n == 0 {
        out.push('0');
        return;
    }
    while n >= 100 {
        let idx = ((n % 100) * 2) as usize;
        n /= 100;
        pos -= 2;
        buf[pos] = DIGIT_PAIRS[idx];
        buf[pos + 1] = DIGIT_PAIRS[idx + 1];
    }
    if n >= 10 {
        let idx = (n * 2) as usize;
        pos -= 2;
        buf[pos] = DIGIT_PAIRS[idx];
        buf[pos + 1] = DIGIT_PAIRS[idx + 1];
    } else {
        pos -= 1;
        buf[pos] = b'0' + n as u8;
    }
    if neg {
        pos -= 1;
        buf[pos] = b'-';
    }
    // SAFETY: buf[pos..] contient uniquement '-' et des chiffres ASCII.
    let s = unsafe { std::str::from_utf8_unchecked(&buf[pos..]) };
    out.push_str(s);
}

fn push_indent(out: &mut String, n: usize) {
    const SPACES: &str = "                                ";
    let mut rem = n;
    while rem > 0 {
        let take = rem.min(SPACES.len());
        out.push_str(&SPACES[..take]);
        rem -= take;
    }
}

#[inline]
fn format_json_float(f: f64, out: &mut String) {
    use std::fmt::Write;
    if f == 0.0 {
        out.push_str("0.0");
        return;
    }
    let start = out.len();
    let _ = write!(out, "{f}");
    let written = &out.as_bytes()[start..];
    if !written.iter().any(|&b| matches!(b, b'.' | b'e' | b'E')) {
        out.push_str(".0");
    }
}

pub fn write_json_str(s: &str, out: &mut String) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let bytes = s.as_bytes();
    out.reserve(bytes.len() + 2);
    out.push('"');
    let mut pos = 0usize;
    while pos < bytes.len() {
        let rem = &bytes[pos..];
        let rel = if rem.len() < 16 {
            let mut k = 0usize;
            while k < rem.len() {
                let b = rem[k];
                if b < 0x20 || b == b'"' || b == b'\\' {
                    break;
                }
                k += 1;
            }
            k
        } else {
            crate::sys_asm::simd_find_json_special(rem)
        };
        if rel > 0 {
            // SAFETY: rel s'arrête sur un octet ASCII (< 0x80) ou en fin de chaîne, donc frontière UTF-8 valide.
            out.push_str(unsafe { std::str::from_utf8_unchecked(&bytes[pos..pos + rel]) });
            pos += rel;
        }
        if pos >= bytes.len() {
            break;
        }
        let b = bytes[pos];
        pos += 1;
        match b {
            b'"' => out.push_str("\\\""),
            b'\\' => out.push_str("\\\\"),
            0x08 => out.push_str("\\b"),
            0x0c => out.push_str("\\f"),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            b'\t' => out.push_str("\\t"),
            c => {
                let esc = [
                    b'\\',
                    b'u',
                    b'0',
                    b'0',
                    HEX[(c >> 4) as usize],
                    HEX[(c & 0x0f) as usize],
                ];
                // SAFETY: esc est purement ASCII.
                out.push_str(unsafe { std::str::from_utf8_unchecked(&esc) });
            }
        }
    }
    out.push('"');
}

#[derive(Debug, Clone)]
pub struct JsonError {
    pub message: String,
    pub position: usize,
}

impl fmt::Display for JsonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "JSON error at byte {}: {}", self.position, self.message)
    }
}

impl std::error::Error for JsonError {}

/// Parse JSON strict : rejette NUL (SSE2/AVX2), clés dupliquées, NaN/Infinity, trailing garbage, profondeur > 64.
pub fn parse_strict(input: &str) -> Result<JsonValue, JsonError> {
    parse_impl(input, false)
}

/// Parse JSON autorisant `NaN`/`Infinity`/`-Infinity` (pour détecter explicitement `--bad-logprobs nan`).
pub fn parse_allow_nonfinite(input: &str) -> Result<JsonValue, JsonError> {
    parse_impl(input, true)
}

fn parse_impl(input: &str, allow_nonfinite: bool) -> Result<JsonValue, JsonError> {
    let bytes = input.as_bytes();
    if simd_has_nul(bytes) {
        return Err(JsonError {
            message: "Caractère NUL interdit dans JSON".into(),
            position: 0,
        });
    }
    let mut p = Parser {
        bytes,
        pos: 0,
        allow_nonfinite,
    };
    p.skip_ws();
    if p.pos >= p.bytes.len() {
        return Err(JsonError {
            message: "Sortie vide".into(),
            position: 0,
        });
    }
    let val = p.parse_value(0)?;
    p.skip_ws();
    if p.pos != p.bytes.len() {
        return Err(JsonError {
            message: "Caractères parasites après la valeur JSON".into(),
            position: p.pos,
        });
    }
    Ok(val)
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
    allow_nonfinite: bool,
}

impl<'a> Parser<'a> {
    fn err(&self, msg: impl Into<String>) -> JsonError {
        JsonError {
            message: msg.into(),
            position: self.pos,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\n' | b'\r' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonValue, JsonError> {
        if depth > MAX_JSON_DEPTH {
            return Err(self.err(format!("Profondeur JSON excessive (> {MAX_JSON_DEPTH})")));
        }
        self.skip_ws();
        let b = *self
            .bytes
            .get(self.pos)
            .ok_or_else(|| self.err("Fin inattendue"))?;
        match b {
            b'{' => self.parse_object(depth + 1),
            b'[' => self.parse_array(depth + 1),
            b'"' => Ok(JsonValue::Str(self.parse_string()?)),
            b't' => self.parse_literal(b"true", JsonValue::Bool(true)),
            b'f' => self.parse_literal(b"false", JsonValue::Bool(false)),
            b'n' => self.parse_literal(b"null", JsonValue::Null),
            b'N' => {
                if self.allow_nonfinite && self.bytes[self.pos..].starts_with(b"NaN") {
                    self.pos += 3;
                    Ok(JsonValue::Float(f64::NAN))
                } else {
                    Err(self.err("Constante JSON non standard interdite: NaN"))
                }
            }
            b'I' => {
                if self.allow_nonfinite && self.bytes[self.pos..].starts_with(b"Infinity") {
                    self.pos += 8;
                    Ok(JsonValue::Float(f64::INFINITY))
                } else {
                    Err(self.err("Constante JSON non standard interdite: Infinity"))
                }
            }
            b'-' if self.bytes[self.pos..].starts_with(b"-Infinity") => {
                if self.allow_nonfinite {
                    self.pos += 9;
                    Ok(JsonValue::Float(f64::NEG_INFINITY))
                } else {
                    Err(self.err("Constante JSON non standard interdite: -Infinity"))
                }
            }
            b'-' | b'0'..=b'9' => self.parse_number(),
            _ => Err(self.err(format!("Octet inattendu: 0x{b:02x}"))),
        }
    }

    fn parse_literal(&mut self, lit: &[u8], val: JsonValue) -> Result<JsonValue, JsonError> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(self.err("Littéral JSON invalide"))
        }
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonValue, JsonError> {
        if depth > MAX_JSON_DEPTH {
            return Err(self.err(format!("Profondeur JSON excessive (> {MAX_JSON_DEPTH})")));
        }
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.bytes.get(self.pos) == Some(&b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value(depth)?);
            self.skip_ws();
            match self.bytes.get(self.pos) {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => return Err(self.err("',' ou ']' attendu dans le tableau JSON")),
            }
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonValue, JsonError> {
        if depth > MAX_JSON_DEPTH {
            return Err(self.err(format!("Profondeur JSON excessive (> {MAX_JSON_DEPTH})")));
        }
        self.pos += 1; // '{'
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.bytes.get(self.pos) == Some(&b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            if self.bytes.get(self.pos) != Some(&b'"') {
                return Err(self.err("Clé chaîne attendue dans l'objet JSON"));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.bytes.get(self.pos) != Some(&b':') {
                return Err(self.err("':' attendu après la clé JSON"));
            }
            self.pos += 1;
            let val = self.parse_value(depth)?;
            match map.entry(key) {
                std::collections::btree_map::Entry::Occupied(e) => {
                    return Err(self.err(format!("Clé JSON dupliquée interdite: {:?}", e.key())));
                }
                std::collections::btree_map::Entry::Vacant(e) => {
                    e.insert(val);
                }
            }
            self.skip_ws();
            match self.bytes.get(self.pos) {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(map));
                }
                _ => return Err(self.err("',' ou '}' attendu dans l'objet JSON")),
            }
        }
    }

    fn parse_string(&mut self) -> Result<String, JsonError> {
        self.pos += 1; // '"'
        let len = self.bytes.len();
        // Inline fast scan for short strings (<= 16 bytes) to skip ASM call overhead.
        let inline_end = (self.pos + 16).min(len);
        let mut scan = self.pos;
        while scan < inline_end {
            let b = self.bytes[scan];
            if b == b'"' {
                // SAFETY: `self.bytes` vient d'un `&str` valide et `self.pos`/`scan` sont sur des octets ASCII (< 0x80).
                let chunk = unsafe { std::str::from_utf8_unchecked(&self.bytes[self.pos..scan]) };
                self.pos = scan + 1;
                return Ok(chunk.to_owned());
            }
            if b == b'\\' {
                break;
            }
            if b < 0x20 {
                self.pos = scan;
                return Err(self.err("Caractère de contrôle non échappé dans chaîne JSON"));
            }
            scan += 1;
        }
        let hit_pos = if scan < inline_end {
            scan
        } else {
            let rel = crate::sys_asm::simd_find_json_special(&self.bytes[scan..]);
            scan + rel
        };
        let first_b = *self
            .bytes
            .get(hit_pos)
            .ok_or_else(|| self.err("Chaîne JSON non fermée"))?;
        if first_b == b'"' {
            // SAFETY: `self.bytes` vient d'un `&str` valide et les bornes sont sur des octets ASCII.
            let chunk = unsafe { std::str::from_utf8_unchecked(&self.bytes[self.pos..hit_pos]) };
            self.pos = hit_pos + 1;
            return Ok(chunk.to_owned());
        }
        if first_b < 0x20 {
            self.pos = hit_pos;
            return Err(self.err("Caractère de contrôle non échappé dans chaîne JSON"));
        }

        // Slow path: au moins un échappement '\\'.
        let prefix_len = hit_pos - self.pos;
        let mut out = String::with_capacity(prefix_len + 16);
        if prefix_len > 0 {
            // SAFETY: `self.bytes` vient d'un `&str` valide et les bornes sont sur des octets ASCII.
            let chunk = unsafe { std::str::from_utf8_unchecked(&self.bytes[self.pos..hit_pos]) };
            out.push_str(chunk);
        }
        self.pos = hit_pos;

        while self.pos < self.bytes.len() {
            let rem = &self.bytes[self.pos..];
            let rel = if rem.len() < 16 {
                let mut k = 0usize;
                while k < rem.len() {
                    let b = rem[k];
                    if b < 0x20 || b == b'"' || b == b'\\' {
                        break;
                    }
                    k += 1;
                }
                k
            } else {
                crate::sys_asm::simd_find_json_special(rem)
            };
            let stop = self.pos + rel;
            if rel > 0 {
                // SAFETY: `self.bytes` vient d'un `&str` valide et les bornes sont sur des octets ASCII.
                let chunk = unsafe { std::str::from_utf8_unchecked(&self.bytes[self.pos..stop]) };
                out.push_str(chunk);
                self.pos = stop;
            }
            let b = *self
                .bytes
                .get(self.pos)
                .ok_or_else(|| self.err("Chaîne JSON non fermée"))?;
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b < 0x20 {
                return Err(self.err("Caractère de contrôle non échappé dans chaîne JSON"));
            }
            self.pos += 1; // '\\'
            let esc = *self
                .bytes
                .get(self.pos)
                .ok_or_else(|| self.err("Séquence d'échappement tronquée"))?;
            self.pos += 1;
            match esc {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                b'b' => out.push('\x08'),
                b'f' => out.push('\x0c'),
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'u' => {
                    let cp = self.parse_hex4()?;
                    if (0xD800..=0xDBFF).contains(&cp) {
                        if !self.bytes[self.pos..].starts_with(b"\\u") {
                            return Err(self.err("Paire de surrogates UTF-16 incomplète"));
                        }
                        self.pos += 2;
                        let low = self.parse_hex4()?;
                        if !(0xDC00..=0xDFFF).contains(&low) {
                            return Err(self.err("Low surrogate UTF-16 invalide"));
                        }
                        let combined =
                            0x10000 + (((cp - 0xD800) as u32) << 10) + ((low - 0xDC00) as u32);
                        let ch = char::from_u32(combined)
                            .ok_or_else(|| self.err("Point de code Unicode invalide"))?;
                        out.push(ch);
                    } else if (0xDC00..=0xDFFF).contains(&cp) {
                        return Err(self.err("Low surrogate UTF-16 isolé interdit"));
                    } else {
                        let ch = char::from_u32(cp as u32)
                            .ok_or_else(|| self.err("Point de code Unicode invalide"))?;
                        out.push(ch);
                    }
                }
                _ => return Err(self.err(format!("Échappement JSON inconnu: \\{}", esc as char))),
            }
        }
        Err(self.err("Chaîne JSON non fermée"))
    }

    #[inline]
    fn parse_hex4(&mut self) -> Result<u16, JsonError> {
        if self.pos + 4 > self.bytes.len() {
            return Err(self.err("Séquence \\uXXXX incomplète"));
        }
        let mut val: u16 = 0;
        for &b in &self.bytes[self.pos..self.pos + 4] {
            let nib = match b {
                b'0'..=b'9' => (b - b'0') as u16,
                b'a'..=b'f' => (b - b'a' + 10) as u16,
                b'A'..=b'F' => (b - b'A' + 10) as u16,
                _ => return Err(self.err("Hexadécimal invalide")),
            };
            val = (val << 4) | nib;
        }
        self.pos += 4;
        Ok(val)
    }

    fn parse_number(&mut self) -> Result<JsonValue, JsonError> {
        let start = self.pos;
        let neg = if self.bytes.get(self.pos) == Some(&b'-') {
            self.pos += 1;
            true
        } else {
            false
        };
        let mut int_acc: i64 = 0;
        let mut int_digits: usize;
        match self.bytes.get(self.pos) {
            Some(b'0') => {
                self.pos += 1;
                int_digits = 1;
            }
            Some(d @ b'1'..=b'9') => {
                int_acc = (d - b'0') as i64;
                int_digits = 1;
                self.pos += 1;
                while let Some(d @ b'0'..=b'9') = self.bytes.get(self.pos) {
                    if int_digits < 18 {
                        int_acc = int_acc * 10 + (d - b'0') as i64;
                    }
                    int_digits += 1;
                    self.pos += 1;
                }
            }
            _ => return Err(self.err("Nombre JSON invalide")),
        }
        let mut is_float = false;
        if self.bytes.get(self.pos) == Some(&b'.') {
            is_float = true;
            self.pos += 1;
            if !matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                return Err(self.err("Chiffre attendu après '.'"));
            }
            while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if matches!(self.bytes.get(self.pos), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.bytes.get(self.pos), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                return Err(self.err("Chiffre attendu dans l'exposant"));
            }
            while matches!(self.bytes.get(self.pos), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        if !is_float && int_digits <= 18 {
            return Ok(JsonValue::Int(if neg { -int_acc } else { int_acc }));
        }
        // SAFETY: start..self.pos ne contient que des caractères ASCII numériques/signe/exposant.
        let slice = unsafe { std::str::from_utf8_unchecked(&self.bytes[start..self.pos]) };
        if is_float {
            let f: f64 = slice
                .parse()
                .map_err(|_| self.err(format!("Flottant invalide: {slice}")))?;
            if !f.is_finite() && !self.allow_nonfinite {
                return Err(self.err("Flottant non fini interdit"));
            }
            Ok(JsonValue::Float(f))
        } else if let Ok(i) = slice.parse::<i64>() {
            Ok(JsonValue::Int(i))
        } else {
            let f: f64 = slice
                .parse()
                .map_err(|_| self.err(format!("Entier hors bornes: {slice}")))?;
            if !f.is_finite() && !self.allow_nonfinite {
                return Err(self.err("Nombre non fini interdit"));
            }
            Ok(JsonValue::Float(f))
        }
    }
}
