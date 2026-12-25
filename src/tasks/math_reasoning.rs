//! Suite A : raisonnement mathématique déterministe (extracteur anti-faux-positifs + vérificateur exact/polynomial/numérique sans eval).

use crate::json::JsonValue;
use crate::types::{
    ErrorCategory, EvaluationResult, InferenceRunner, ItemStatus, SamplingParams, TaskItem,
};
use std::collections::{BTreeMap, BTreeSet};

const MAX_EXPR_LEN: usize = 300;
const MAX_EXPR_DEPTH: usize = 24;
const MAX_ABS_EXPONENT: f64 = 100.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Frac {
    num: i128,
    den: i128,
}

fn gcd_i128(a: i128, b: i128) -> i128 {
    let mut u = a.unsigned_abs();
    let mut v = b.unsigned_abs();
    if u == 0 {
        return if v == 0 { 1 } else { v as i128 };
    }
    if v == 0 {
        return u as i128;
    }
    let shift = (u | v).trailing_zeros();
    u >>= u.trailing_zeros();
    loop {
        v >>= v.trailing_zeros();
        if u > v {
            std::mem::swap(&mut u, &mut v);
        }
        v -= u;
        if v == 0 {
            break;
        }
    }
    (u << shift) as i128
}

impl Frac {
    fn new(num: i128, den: i128) -> Result<Self, String> {
        if den == 0 {
            return Err("Division par zéro".into());
        }
        if num == 0 {
            return Ok(Frac { num: 0, den: 1 });
        }
        let sign = if den < 0 { -1 } else { 1 };
        let g = gcd_i128(num, den);
        Ok(Frac {
            num: (num / g) * sign,
            den: (den / g).abs(),
        })
    }

    fn zero() -> Self {
        Frac { num: 0, den: 1 }
    }

    fn one() -> Self {
        Frac { num: 1, den: 1 }
    }

    fn add(self, o: Self) -> Result<Self, String> {
        let n = self
            .num
            .checked_mul(o.den)
            .and_then(|a| o.num.checked_mul(self.den).and_then(|b| a.checked_add(b)))
            .ok_or_else(|| "Débordement fraction".to_string())?;
        let d = self
            .den
            .checked_mul(o.den)
            .ok_or_else(|| "Débordement fraction".to_string())?;
        Self::new(n, d)
    }

    fn mul(self, o: Self) -> Result<Self, String> {
        let n = self
            .num
            .checked_mul(o.num)
            .ok_or_else(|| "Débordement fraction".to_string())?;
        let d = self
            .den
            .checked_mul(o.den)
            .ok_or_else(|| "Débordement fraction".to_string())?;
        Self::new(n, d)
    }

    fn div(self, o: Self) -> Result<Self, String> {
        if o.num == 0 {
            return Err("Division par zéro".into());
        }
        let n = self
            .num
            .checked_mul(o.den)
            .ok_or_else(|| "Débordement fraction".to_string())?;
        let d = self
            .den
            .checked_mul(o.num)
            .ok_or_else(|| "Débordement fraction".to_string())?;
        Self::new(n, d)
    }

    fn neg(self) -> Self {
        Frac {
            num: -self.num,
            den: self.den,
        }
    }

    fn from_decimal_str(s: &str) -> Result<Self, String> {
        let (mant, exp10): (&str, i32) = if let Some(idx) = s.find(['e', 'E']) {
            let e: i32 = s[idx + 1..].parse().map_err(|_| "Exposant invalide")?;
            (&s[..idx], e)
        } else {
            (s, 0)
        };
        if exp10.abs() > 24 {
            return Err("Grandeur numérique hors bornes".into());
        }
        let (int_part, frac_part) = if let Some(dot) = mant.find('.') {
            (&mant[..dot], &mant[dot + 1..])
        } else {
            (mant, "")
        };
        let digits = format!("{int_part}{frac_part}");
        let raw_num: i128 = digits
            .parse()
            .map_err(|_| format!("Nombre invalide: {s:?}"))?;
        let shift = exp10 - frac_part.len() as i32;
        if shift >= 0 {
            let mul = 10i128
                .checked_pow(shift as u32)
                .ok_or_else(|| "Puissance 10 hors bornes".to_string())?;
            let n = raw_num
                .checked_mul(mul)
                .ok_or_else(|| "Débordement".to_string())?;
            Self::new(n, 1)
        } else {
            let den = 10i128
                .checked_pow((-shift) as u32)
                .ok_or_else(|| "Puissance 10 hors bornes".to_string())?;
            Self::new(raw_num, den)
        }
    }

    fn fmt_str(self) -> String {
        if self.den == 1 {
            self.num.to_string()
        } else {
            format!("{}/{}", self.num, self.den)
        }
    }
}

type Poly = BTreeMap<usize, Frac>;

fn poly_clean(p: Poly) -> Poly {
    p.into_iter().filter(|(_, c)| c.num != 0).collect()
}

fn poly_add(a: &Poly, b: &Poly, sign: i128) -> Result<Poly, String> {
    let mut out = a.clone();
    for (&deg, &coef) in b {
        let cur = out.get(&deg).copied().unwrap_or_else(Frac::zero);
        let term = if sign >= 0 { coef } else { coef.neg() };
        let sum = cur.add(term)?;
        if sum.num == 0 {
            out.remove(&deg);
        } else {
            out.insert(deg, sum);
        }
    }
    Ok(poly_clean(out))
}

fn poly_mul(a: &Poly, b: &Poly) -> Result<Poly, String> {
    let mut out: Poly = BTreeMap::new();
    for (&d1, &c1) in a {
        for (&d2, &c2) in b {
            if d1 + d2 > 32 {
                return Err("Degré polynomial trop élevé".into());
            }
            let prod = c1.mul(c2)?;
            let cur = out.get(&(d1 + d2)).copied().unwrap_or_else(Frac::zero);
            let sum = cur.add(prod)?;
            if sum.num == 0 {
                out.remove(&(d1 + d2));
            } else {
                out.insert(d1 + d2, sum);
            }
        }
    }
    Ok(poly_clean(out))
}

fn poly_pow(a: &Poly, exp_p: &Poly) -> Result<Poly, String> {
    if exp_p.keys().any(|&d| d != 0) {
        return Err("Exposant symbolique non supporté".into());
    }
    let ef = exp_p.get(&0).copied().unwrap_or_else(Frac::zero);
    if ef.den != 1 || ef.num < 0 || ef.num > 16 {
        return Err("Exposant polynomial hors bornes".into());
    }
    let mut e = ef.num as u32;
    let mut res = BTreeMap::new();
    res.insert(0, Frac::one());
    let mut base = a.clone();
    while e > 0 {
        if e & 1 == 1 {
            res = poly_mul(&res, &base)?;
        }
        e >>= 1;
        if e > 0 {
            base = poly_mul(&base, &base)?;
        }
    }
    Ok(res)
}

fn fmt_poly(p: &Poly) -> String {
    if p.is_empty() {
        return "0".to_string();
    }
    let mut parts = Vec::new();
    for (&deg, &c) in p.iter().rev() {
        let cs = c.fmt_str();
        let part = if deg == 0 {
            cs
        } else if deg == 1 {
            if c.num == 1 && c.den == 1 {
                "x".into()
            } else if c.num == -1 && c.den == 1 {
                "-x".into()
            } else {
                format!("{cs}*x")
            }
        } else if c.num == 1 && c.den == 1 {
            format!("x^{deg}")
        } else if c.num == -1 && c.den == 1 {
            format!("-x^{deg}")
        } else {
            format!("{cs}*x^{deg}")
        };
        parts.push(part);
    }
    parts.join(" + ").replace("+ -", "- ")
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MathCheckResult {
    pub passed: bool,
    pub extraction_method: String,
    pub raw_extracted: Option<String>,
    pub normalized_extracted: String,
    pub normalized_expected: String,
    pub mismatch_reason: String,
}

fn extract_last_boxed(text: &str) -> Option<String> {
    let marker = "\\boxed";
    let mut idx = 0usize;
    let mut last: Option<String> = None;
    while let Some(rel) = text[idx..].find(marker) {
        let mut pos = idx + rel + marker.len();
        let bytes = text.as_bytes();
        while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if bytes.get(pos) != Some(&b'{') {
            idx = pos;
            continue;
        }
        let start = pos + 1;
        let mut depth = 0i32;
        let mut cur = pos;
        let mut closed = false;
        while cur < bytes.len() {
            let ch = bytes[cur];
            if ch == b'\\' && cur + 1 < bytes.len() {
                cur += 2;
                continue;
            }
            if ch == b'{' {
                depth += 1;
            } else if ch == b'}' {
                depth -= 1;
                if depth == 0 {
                    last = Some(text[start..cur].trim().to_string());
                    idx = cur + 1;
                    closed = true;
                    break;
                }
            }
            cur += 1;
        }
        if !closed {
            break;
        }
    }
    last
}

pub fn extract_final_answer(text: &str) -> (Option<String>, &'static str) {
    if text.trim().is_empty() {
        return (None, "empty");
    }
    if let Some(b) = extract_last_boxed(text) {
        if !b.trim().is_empty() {
            return (Some(b), "boxed");
        }
    }
    // <answer>...</answer>
    let low = text.to_ascii_lowercase();
    if let Some(start) = low.rfind("<answer>") {
        let inner_start = start + "<answer>".len();
        if let Some(end_rel) = low[inner_start..].find("</answer>") {
            let val = text[inner_start..inner_start + end_rel].trim();
            if !val.is_empty() {
                return (Some(val.to_string()), "answer_tag");
            }
        }
    }
    // #### ...
    if let Some(idx) = text.rfind("####") {
        let rest = text[idx + 4..].lines().next().unwrap_or("").trim();
        if !rest.is_empty() {
            return (Some(rest.to_string()), "hash_marker");
        }
    }
    // Final Answer: ...
    for label in [
        "final answer:",
        "réponse finale:",
        "final answer is",
        "answer:",
    ] {
        if let Some(idx) = low.rfind(label) {
            let rest = text[idx + label.len()..]
                .lines()
                .next()
                .unwrap_or("")
                .trim()
                .trim_end_matches('.');
            if !rest.is_empty() {
                return (Some(rest.to_string()), "final_answer_label");
            }
        }
    }
    // Repli strict : uniquement une seule ligne courte sans prose.
    let trimmed = text.trim();
    if !trimmed.contains('\n')
        && trimmed.len() <= 64
        && trimmed
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b" $\\{}()+-*/^,._%".contains(&b))
        && !trimmed.contains(' ')
    {
        return (Some(trimmed.to_string()), "single_line");
    }
    (None, "none")
}

fn replace_latex_command_1arg(s: &str, cmd: &str, wrap: fn(&str) -> String) -> String {
    let mut cur = s.to_string();
    for _ in 0..8 {
        let Some(idx) = cur.find(cmd) else { break };
        let mut pos = idx + cmd.len();
        let bytes = cur.as_bytes();
        while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if bytes.get(pos) != Some(&b'{') {
            break;
        }
        if let Some(close) = find_matching_brace(&cur, pos) {
            let inner = &cur[pos + 1..close];
            let repl = wrap(inner);
            cur = format!("{}{}{}", &cur[..idx], repl, &cur[close + 1..]);
        } else {
            break;
        }
    }
    cur
}

fn find_matching_brace(s: &str, open_pos: usize) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut depth = 0i32;
    let mut i = open_pos;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 1 < bytes.len() {
            i += 2;
            continue;
        }
        if bytes[i] == b'{' {
            depth += 1;
        } else if bytes[i] == b'}' {
            depth -= 1;
            if depth == 0 {
                return Some(i);
            }
        }
        i += 1;
    }
    None
}

fn replace_frac(s: &str) -> String {
    let mut cur = s.to_string();
    for _ in 0..8 {
        let pos_opt = cur.find("\\dfrac").or_else(|| cur.find("\\frac"));
        let Some(idx) = pos_opt else { break };
        let cmd_len = if cur[idx..].starts_with("\\dfrac") {
            6
        } else {
            5
        };
        let mut p1 = idx + cmd_len;
        let bytes = cur.as_bytes();
        while p1 < bytes.len() && bytes[p1].is_ascii_whitespace() {
            p1 += 1;
        }
        if bytes.get(p1) != Some(&b'{') {
            break;
        }
        let Some(c1) = find_matching_brace(&cur, p1) else {
            break;
        };
        let mut p2 = c1 + 1;
        while p2 < bytes.len() && bytes[p2].is_ascii_whitespace() {
            p2 += 1;
        }
        if bytes.get(p2) != Some(&b'{') {
            break;
        }
        let Some(c2) = find_matching_brace(&cur, p2) else {
            break;
        };
        let num = &cur[p1 + 1..c1];
        let den = &cur[p2 + 1..c2];
        cur = format!("{}(({num})/({den})){}", &cur[..idx], &cur[c2 + 1..]);
    }
    cur
}

fn clean_latex_expr(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_ascii()
        && !trimmed.ends_with('.')
        && !trimmed
            .bytes()
            .any(|b| matches!(b, b'\\' | b'$' | b'%' | b',' | b'^'))
    {
        return trimmed.to_string();
    }
    let mut s = trimmed.to_string();
    if s.contains('$') {
        s = s.replace("\\$", "").replace('$', "");
    }
    if s.contains("\\%") {
        s = s.replace("\\%", "%");
    }
    if s.contains('\\') {
        for cmd in ["\\text", "\\mathrm", "\\mathbf"] {
            if s.contains(cmd) {
                s = replace_latex_command_1arg(&s, cmd, |x| x.to_string());
            }
        }
        for (pat, rep) in [
            ("\\left", ""),
            ("\\right", ""),
            ("\\{", "{"),
            ("\\}", "}"),
            ("\\cdot", "*"),
            ("\\times", "*"),
            ("\\div", "/"),
        ] {
            if s.contains(pat) {
                s = s.replace(pat, rep);
            }
        }
    }
    if !s.is_ascii() {
        for (pat, rep) in [('\u{00d7}', "*"), ('\u{2212}', "-"), ('\u{00f7}', "/")] {
            if s.contains(pat) {
                s = s.replace(pat, rep);
            }
        }
    }
    if s.contains(',') {
        s = strip_thousands_commas(&s);
    }
    if s.contains("\\frac") || s.contains("\\dfrac") {
        s = replace_frac(&s);
    }
    if s.contains("\\sqrt") {
        s = replace_latex_command_1arg(&s, "\\sqrt", |x| format!("sqrt({x})"));
    }
    if s.contains('^') {
        s = s.replace('^', "**");
    }
    let clean = s.trim().trim_end_matches('.');
    if clean.len() == s.len() {
        s
    } else {
        clean.to_string()
    }
}

fn strip_thousands_commas(s: &str) -> String {
    // Retire uniquement les virgules entre 1..3 chiffres et exactement 3 chiffres (ex. 1,023), sans casser les ensembles `{2, 3}`.
    if s.starts_with('{') && s.ends_with('}') {
        return s.to_string();
    }
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b','
            && i > 0
            && bytes[i - 1].is_ascii_digit()
            && i + 3 < bytes.len()
            && bytes[i + 1].is_ascii_digit()
            && bytes[i + 2].is_ascii_digit()
            && bytes[i + 3].is_ascii_digit()
            && !bytes.get(i + 4).is_some_and(u8::is_ascii_digit)
        {
            i += 1;
            continue;
        }
        let ch = s[i..].chars().next().expect("utf8");
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Tok {
    Num(String),
    Var(String),
    FuncSqrt,
    Op(String),
}

struct MathParser {
    tokens: Vec<Tok>,
    pos: usize,
    depth: usize,
}

impl MathParser {
    fn new(expr: &str) -> Result<Self, String> {
        if expr.len() > MAX_EXPR_LEN {
            return Err("Expression trop longue".into());
        }
        let bytes = expr.as_bytes();
        let mut raw = Vec::new();
        let mut i = 0;
        while i < bytes.len() {
            let b = bytes[i];
            if b.is_ascii_whitespace() {
                i += 1;
                continue;
            }
            if b.is_ascii_digit() || b == b'.' {
                let start = i;
                let mut seen_dot = false;
                while i < bytes.len()
                    && (bytes[i].is_ascii_digit() || (bytes[i] == b'.' && !seen_dot))
                {
                    if bytes[i] == b'.' {
                        seen_dot = true;
                    }
                    i += 1;
                }
                if i < bytes.len() && matches!(bytes[i], b'e' | b'E') {
                    let mut k = i + 1;
                    if k < bytes.len() && matches!(bytes[k], b'+' | b'-') {
                        k += 1;
                    }
                    if k < bytes.len() && bytes[k].is_ascii_digit() {
                        while k < bytes.len() && bytes[k].is_ascii_digit() {
                            k += 1;
                        }
                        i = k;
                    }
                }
                raw.push(Tok::Num(expr[start..i].to_string()));
                continue;
            }
            if b.is_ascii_alphabetic() {
                let start = i;
                while i < bytes.len() && bytes[i].is_ascii_alphabetic() {
                    i += 1;
                }
                let word = &expr[start..i];
                if word == "sqrt" {
                    raw.push(Tok::FuncSqrt);
                } else if word == "pi" || word.len() == 1 {
                    raw.push(Tok::Var(word.to_string()));
                } else {
                    return Err(format!("Symbole inconnu: {word:?}"));
                }
                continue;
            }
            if b == b'*' && bytes.get(i + 1) == Some(&b'*') {
                raw.push(Tok::Op("**".into()));
                i += 2;
                continue;
            }
            if b"+-*/()%".contains(&b) {
                raw.push(Tok::Op((b as char).to_string()));
                i += 1;
                continue;
            }
            return Err(format!("Caractère interdit: {:?}", b as char));
        }

        // Injection multiplication implicite : `2x`, `2sqrt(2)`, `)(`, `2(`.
        let mut tokens = Vec::with_capacity(raw.len());
        for tok in raw {
            if let Some(prev) = tokens.last() {
                let prev_val = matches!(prev, Tok::Num(_) | Tok::Var(_))
                    || matches!(prev, Tok::Op(s) if s == ")" || s == "%");
                let cur_val = matches!(tok, Tok::Var(_) | Tok::FuncSqrt)
                    || matches!(&tok, Tok::Op(s) if s == "(");
                if prev_val && cur_val {
                    tokens.push(Tok::Op("*".into()));
                }
            }
            tokens.push(tok);
        }
        Ok(Self {
            tokens,
            pos: 0,
            depth: 0,
        })
    }

    fn peek(&self) -> Option<&Tok> {
        self.tokens.get(self.pos)
    }

    fn eat(&mut self) -> Option<Tok> {
        if self.pos < self.tokens.len() {
            let t = self.tokens[self.pos].clone();
            self.pos += 1;
            Some(t)
        } else {
            None
        }
    }

    fn parse_poly(&mut self) -> Result<Poly, String> {
        let v = self.parse_add_poly()?;
        if self.peek().is_some() {
            return Err("Tokens résiduels".into());
        }
        Ok(v)
    }

    fn parse_numeric(&mut self) -> Result<f64, String> {
        let v = self.parse_add_num()?;
        if self.peek().is_some() {
            return Err("Tokens résiduels".into());
        }
        if !v.is_finite() {
            return Err("Résultat non fini".into());
        }
        Ok(v)
    }

    fn parse_add_poly(&mut self) -> Result<Poly, String> {
        let mut left = self.parse_mul_poly()?;
        while let Some(Tok::Op(op)) = self.peek() {
            if op != "+" && op != "-" {
                break;
            }
            let sign = if op == "+" { 1 } else { -1 };
            self.eat();
            let right = self.parse_mul_poly()?;
            left = poly_add(&left, &right, sign)?;
        }
        Ok(left)
    }

    fn parse_mul_poly(&mut self) -> Result<Poly, String> {
        let mut left = self.parse_unary_poly()?;
        while let Some(Tok::Op(op)) = self.peek() {
            if op != "*" && op != "/" {
                break;
            }
            let is_mul = op == "*";
            self.eat();
            let right = self.parse_unary_poly()?;
            if is_mul {
                left = poly_mul(&left, &right)?;
            } else {
                if right.keys().any(|&d| d != 0) {
                    return Err("Division par polynôme non supportée".into());
                }
                let denom = right.get(&0).copied().unwrap_or_else(Frac::zero);
                if denom.num == 0 {
                    return Err("Division par zéro".into());
                }
                let mut out = BTreeMap::new();
                for (d, c) in left {
                    let q = c.div(denom)?;
                    if q.num != 0 {
                        out.insert(d, q);
                    }
                }
                left = out;
            }
        }
        Ok(left)
    }

    fn parse_unary_poly(&mut self) -> Result<Poly, String> {
        if let Some(Tok::Op(op)) = self.peek() {
            if op == "+" || op == "-" {
                let is_neg = op == "-";
                self.eat();
                let v = self.parse_unary_poly()?;
                return Ok(if is_neg {
                    v.into_iter().map(|(d, c)| (d, c.neg())).collect()
                } else {
                    v
                });
            }
        }
        self.parse_pow_poly()
    }

    fn parse_pow_poly(&mut self) -> Result<Poly, String> {
        let base = self.parse_primary_poly()?;
        if matches!(self.peek(), Some(Tok::Op(op)) if op == "**") {
            self.eat();
            let exp = self.parse_unary_poly()?;
            return poly_pow(&base, &exp);
        }
        Ok(base)
    }

    fn parse_primary_poly(&mut self) -> Result<Poly, String> {
        let tok = self
            .eat()
            .ok_or_else(|| "Expression incomplète".to_string())?;
        match tok {
            Tok::Num(ns) => {
                let mut f = Frac::from_decimal_str(&ns)?;
                if matches!(self.peek(), Some(Tok::Op(op)) if op == "%") {
                    self.eat();
                    f = f.div(Frac::new(100, 1)?)?;
                }
                let mut p = BTreeMap::new();
                if f.num != 0 {
                    p.insert(0, f);
                }
                Ok(p)
            }
            Tok::Var(v) => {
                if v == "pi" {
                    return Err("pi non polynomial".into());
                }
                let mut p = BTreeMap::new();
                p.insert(1, Frac::one());
                Ok(p)
            }
            Tok::Op(op) if op == "(" => {
                self.depth += 1;
                if self.depth > MAX_EXPR_DEPTH {
                    return Err("Profondeur de parenthèses excessive".into());
                }
                let mut inner = self.parse_add_poly()?;
                self.depth -= 1;
                if !matches!(self.eat(), Some(Tok::Op(c)) if c == ")") {
                    return Err("Parenthèse fermante manquante".into());
                }
                if matches!(self.peek(), Some(Tok::Op(o)) if o == "%") {
                    self.eat();
                    let hundred = Frac::new(100, 1)?;
                    inner = inner
                        .into_iter()
                        .map(|(d, c)| c.div(hundred).map(|q| (d, q)))
                        .collect::<Result<Poly, String>>()?;
                }
                Ok(inner)
            }
            other => Err(format!("Token inattendu: {other:?}")),
        }
    }

    fn parse_add_num(&mut self) -> Result<f64, String> {
        let mut left = self.parse_mul_num()?;
        while let Some(Tok::Op(op)) = self.peek() {
            if op != "+" && op != "-" {
                break;
            }
            let is_add = op == "+";
            self.eat();
            let right = self.parse_mul_num()?;
            left = if is_add { left + right } else { left - right };
        }
        Ok(left)
    }

    fn parse_mul_num(&mut self) -> Result<f64, String> {
        let mut left = self.parse_unary_num()?;
        while let Some(Tok::Op(op)) = self.peek() {
            if op != "*" && op != "/" {
                break;
            }
            let is_mul = op == "*";
            self.eat();
            let right = self.parse_unary_num()?;
            if is_mul {
                left *= right;
            } else {
                if right == 0.0 {
                    return Err("Division par zéro".into());
                }
                left /= right;
            }
        }
        Ok(left)
    }

    fn parse_unary_num(&mut self) -> Result<f64, String> {
        if let Some(Tok::Op(op)) = self.peek() {
            if op == "+" || op == "-" {
                let is_neg = op == "-";
                self.eat();
                let v = self.parse_unary_num()?;
                return Ok(if is_neg { -v } else { v });
            }
        }
        self.parse_pow_num()
    }

    fn parse_pow_num(&mut self) -> Result<f64, String> {
        let base = self.parse_primary_num()?;
        if matches!(self.peek(), Some(Tok::Op(op)) if op == "**") {
            self.eat();
            let exp = self.parse_unary_num()?;
            if !exp.is_finite() || exp.abs() > MAX_ABS_EXPONENT {
                return Err("Exposant hors bornes anti-DoS".into());
            }
            if base == 0.0 && exp < 0.0 {
                return Err("Puissance négative de zéro".into());
            }
            if base < 0.0 && exp.fract() != 0.0 {
                return Err("Racine complexe non supportée".into());
            }
            if base.abs() > 1.0 && exp.abs() * base.abs().log10() > 200.0 {
                return Err("Magnitude de puissance excessive".into());
            }
            let res = base.powf(exp);
            if !res.is_finite() {
                return Err("Résultat non fini".into());
            }
            return Ok(res);
        }
        Ok(base)
    }

    fn parse_primary_num(&mut self) -> Result<f64, String> {
        let tok = self
            .eat()
            .ok_or_else(|| "Expression numérique incomplète".to_string())?;
        match tok {
            Tok::Num(ns) => {
                let mut v: f64 = ns.parse().map_err(|_| "Nombre invalide")?;
                if matches!(self.peek(), Some(Tok::Op(o)) if o == "%") {
                    self.eat();
                    v /= 100.0;
                }
                Ok(v)
            }
            Tok::Var(v) if v == "pi" => Ok(std::f64::consts::PI),
            Tok::FuncSqrt => {
                if !matches!(self.eat(), Some(Tok::Op(o)) if o == "(") {
                    return Err("Parenthèse attendue après sqrt".into());
                }
                self.depth += 1;
                if self.depth > MAX_EXPR_DEPTH {
                    return Err("Profondeur excessive".into());
                }
                let inner = self.parse_add_num()?;
                self.depth -= 1;
                if !matches!(self.eat(), Some(Tok::Op(o)) if o == ")") {
                    return Err("Parenthèse fermante manquante après sqrt".into());
                }
                if inner < 0.0 {
                    return Err("Racine carrée négative".into());
                }
                Ok(inner.sqrt())
            }
            Tok::Op(o) if o == "(" => {
                self.depth += 1;
                if self.depth > MAX_EXPR_DEPTH {
                    return Err("Profondeur excessive".into());
                }
                let mut inner = self.parse_add_num()?;
                self.depth -= 1;
                if !matches!(self.eat(), Some(Tok::Op(c)) if c == ")") {
                    return Err("Parenthèse fermante manquante".into());
                }
                if matches!(self.peek(), Some(Tok::Op(p)) if p == "%") {
                    self.eat();
                    inner /= 100.0;
                }
                Ok(inner)
            }
            other => Err(format!("Token numérique inattendu: {other:?}")),
        }
    }
}

fn extract_vars(expr: &str) -> BTreeSet<String> {
    let mut vars = BTreeSet::new();
    let mut cur = String::new();
    for ch in expr.chars() {
        if ch.is_ascii_alphabetic() {
            cur.push(ch);
        } else if !cur.is_empty() {
            if cur != "sqrt" && cur != "pi" {
                vars.insert(std::mem::take(&mut cur));
            } else {
                cur.clear();
            }
        }
    }
    if !cur.is_empty() && cur != "sqrt" && cur != "pi" {
        vars.insert(cur);
    }
    vars
}

fn split_top_level_commas(inner: &str) -> Vec<String> {
    let mut parts = Vec::new();
    let mut depth = 0i32;
    let mut start = 0usize;
    for (i, ch) in inner.char_indices() {
        match ch {
            '(' | '{' | '[' => depth += 1,
            ')' | '}' | ']' => depth -= 1,
            ',' if depth == 0 => {
                let s = inner[start..i].trim();
                if !s.is_empty() {
                    parts.push(s.to_string());
                }
                start = i + 1;
            }
            _ => {}
        }
    }
    let tail = inner[start..].trim();
    if !tail.is_empty() {
        parts.push(tail.to_string());
    }
    parts
}

fn are_values_equal(got_raw: &str, exp_raw: &str) -> (bool, String, String, String) {
    let mut got = clean_latex_expr(got_raw);
    let exp = clean_latex_expr(exp_raw);

    if !exp.contains('=') {
        if let Some((lhs, rhs)) = got.split_once('=') {
            if lhs.trim().len() == 1 && lhs.trim().bytes().all(|b| b.is_ascii_alphabetic()) {
                got = rhs.trim().to_string();
            }
        }
    }

    if exp.starts_with('{') && exp.ends_with('}') {
        if !(got.starts_with('{') && got.ends_with('}')) {
            return (false, got, exp, "expected_set_not_set".into());
        }
        let exp_elems = split_top_level_commas(&exp[1..exp.len() - 1]);
        let got_elems = split_top_level_commas(&got[1..got.len() - 1]);
        if exp_elems.len() != got_elems.len() {
            return (false, got, exp, "set_cardinality_mismatch".into());
        }
        let mut unmatched = got_elems.clone();
        for ee in &exp_elems {
            let mut match_idx = None;
            for (j, ge) in unmatched.iter().enumerate() {
                if are_values_equal(ge, ee).0 {
                    match_idx = Some(j);
                    break;
                }
            }
            if let Some(j) = match_idx {
                unmatched.remove(j);
            } else {
                return (false, got, exp, "set_element_mismatch".into());
            }
        }
        let mut gs = got_elems;
        let mut es = exp_elems;
        gs.sort();
        es.sort();
        return (
            true,
            format!("{{{}}}", gs.join(", ")),
            format!("{{{}}}", es.join(", ")),
            String::new(),
        );
    }

    let exp_vars = extract_vars(&exp);
    let got_vars = extract_vars(&got);
    let union_len = exp_vars.union(&got_vars).count();
    if (!exp_vars.is_empty() || !got_vars.is_empty()) && union_len == 1 {
        if let (Ok(mut ep), Ok(mut gp)) = (MathParser::new(&exp), MathParser::new(&got)) {
            if let (Ok(epv), Ok(gpv)) = (ep.parse_poly(), gp.parse_poly()) {
                let ok = epv == gpv;
                return (
                    ok,
                    fmt_poly(&gpv),
                    fmt_poly(&epv),
                    if ok {
                        String::new()
                    } else {
                        "polynomial_mismatch".into()
                    },
                );
            }
        }
    }

    if exp_vars.is_empty()
        && got_vars.is_empty()
        && !exp.contains("sqrt")
        && !got.contains("sqrt")
        && !exp.contains("pi")
        && !got.contains("pi")
    {
        let e_res = MathParser::new(&exp).and_then(|mut p| p.parse_poly());
        let g_res = MathParser::new(&got).and_then(|mut p| p.parse_poly());
        match (e_res, g_res) {
            (Ok(ep), Ok(gp)) => {
                let ef = ep.get(&0).copied().unwrap_or_else(Frac::zero);
                let gf = gp.get(&0).copied().unwrap_or_else(Frac::zero);
                let ok = ef == gf;
                return (
                    ok,
                    gf.fmt_str(),
                    ef.fmt_str(),
                    if ok {
                        String::new()
                    } else {
                        "exact_value_mismatch".into()
                    },
                );
            }
            (_, Err(e)) | (Err(e), _) => {
                return (false, got, exp, format!("parse_error:{e}"));
            }
        }
    }

    if exp_vars.is_empty() && got_vars.is_empty() {
        let e_res = MathParser::new(&exp).and_then(|mut p| p.parse_numeric());
        let g_res = MathParser::new(&got).and_then(|mut p| p.parse_numeric());
        match (e_res, g_res) {
            (Ok(ev), Ok(gv)) => {
                let diff = (gv - ev).abs();
                let tol = 1e-9 * ev.abs().max(gv.abs()).max(1.0);
                let ok = diff <= tol;
                return (
                    ok,
                    format!("{gv:.10}"),
                    format!("{ev:.10}"),
                    if ok {
                        String::new()
                    } else {
                        "numeric_mismatch".into()
                    },
                );
            }
            (_, Err(e)) | (Err(e), _) => {
                return (false, got, exp, format!("parse_error:{e}"));
            }
        }
    }

    let ng: String = got.chars().filter(|c| !c.is_whitespace()).collect();
    let ne: String = exp.chars().filter(|c| !c.is_whitespace()).collect();
    let ok = ng == ne;
    (
        ok,
        ng,
        ne,
        if ok {
            String::new()
        } else {
            "symbolic_mismatch".into()
        },
    )
}

pub fn check_math_answer(output: &str, expected: &str) -> MathCheckResult {
    let (ext, method) = extract_final_answer(output);
    let Some(ans) = ext else {
        return MathCheckResult {
            passed: false,
            extraction_method: method.into(),
            raw_extracted: None,
            normalized_extracted: String::new(),
            normalized_expected: clean_latex_expr(expected),
            mismatch_reason: "no_final_answer_extracted".into(),
        };
    };
    let (ok, ng, ne, reason) = are_values_equal(&ans, expected);
    MathCheckResult {
        passed: ok,
        extraction_method: method.into(),
        raw_extracted: Some(ans),
        normalized_extracted: ng,
        normalized_expected: ne,
        mismatch_reason: reason,
    }
}

pub fn evaluate_item(
    runner: &mut dyn InferenceRunner,
    item: &TaskItem,
    sampling: &SamplingParams,
) -> EvaluationResult {
    let resp = runner.chat_complete(
        &item.prompt,
        Some("Solve carefully and place ONLY the final answer inside \\boxed{}."),
        Some(sampling),
        true,
        Some(&item.item_id),
        Some("math_reasoning"),
    );
    let expected_s = match &item.expected {
        JsonValue::Str(s) => s.clone(),
        other => other.to_json_string(),
    };
    if resp.status != ItemStatus::Completed {
        let mut d = BTreeMap::new();
        d.insert(
            "mismatch_reason".into(),
            JsonValue::Str(format!("runner_{}", resp.error_category.as_str())),
        );
        return EvaluationResult {
            item_id: item.item_id.clone(),
            task_name: "math_reasoning".into(),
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
    let check = check_math_answer(&resp.text, &expected_s);
    let mut diags = BTreeMap::new();
    diags.insert(
        "extraction_method".into(),
        JsonValue::Str(check.extraction_method),
    );
    diags.insert(
        "raw_extracted".into(),
        check
            .raw_extracted
            .map(JsonValue::Str)
            .unwrap_or(JsonValue::Null),
    );
    diags.insert(
        "normalized_extracted".into(),
        JsonValue::Str(check.normalized_extracted),
    );
    diags.insert(
        "normalized_expected".into(),
        JsonValue::Str(check.normalized_expected),
    );
    diags.insert(
        "mismatch_reason".into(),
        JsonValue::Str(check.mismatch_reason),
    );
    if let Some(cat) = item.metadata.get("category") {
        diags.insert("category".into(), cat.clone());
    }
    EvaluationResult {
        item_id: item.item_id.clone(),
        task_name: "math_reasoning".into(),
        prompt: item.prompt.clone(),
        expected: expected_s,
        output: resp.text,
        passed: check.passed,
        score: if check.passed { 1.0 } else { 0.0 },
        status: ItemStatus::Completed,
        error_category: ErrorCategory::None,
        error_message: String::new(),
        timings: resp.timings,
        diagnostics: diags,
    }
}
