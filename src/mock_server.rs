//! Serveur HTTP mock OpenAI/llama.cpp compatible en Rust natif (zéro dépendance, hooks d'injection de pannes).

use crate::http_client::find_double_crlf;
use crate::json::{self, JsonValue};
use crate::sys_asm::{
    exit_immediate, fnv1a64, install_stop_signal_handlers, poll_fd, stop_requested,
};
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::unix::io::AsRawFd;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

#[derive(Debug, Clone)]
pub struct MockConfig {
    pub host: String,
    pub port: u16,
    pub profile: String,
    pub startup_delay_ms: u64,
    pub health_503_count: u64,
    pub cold_start_extra_ms: u64,
    pub fail_after_n: u64,
    pub truncate_sse: bool,
    pub stall_after_tokens: usize,
    pub stall_ms: u64,
    pub malformed_json: bool,
    pub http_error_code: u16,
    pub spawn_helper_child: bool,
    pub bad_logprobs: String,
    pub token_delay_scale: f64,
    pub stderr_spam_kb: usize,
    pub exit_immediately: Option<i32>,
}

impl Default for MockConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".into(),
            port: 8080,
            profile: "q6_balanced".into(),
            startup_delay_ms: 0,
            health_503_count: 0,
            cold_start_extra_ms: 0,
            fail_after_n: 0,
            truncate_sse: false,
            stall_after_tokens: 0,
            stall_ms: 1200,
            malformed_json: false,
            http_error_code: 0,
            spawn_helper_child: false,
            bad_logprobs: String::new(),
            token_delay_scale: 1.0,
            stderr_spam_kb: 0,
            exit_immediately: None,
        }
    }
}

struct ProfileParams {
    ttft_ms: f64,
    tok_ms: f64,
    base_nll: f64,
}

fn profile_params(profile: &str) -> ProfileParams {
    match profile {
        "q4_fast" => ProfileParams {
            ttft_ms: 18.0,
            tok_ms: 4.5,
            base_nll: 1.65,
        },
        "q6_balanced" => ProfileParams {
            ttft_ms: 30.0,
            tok_ms: 7.5,
            base_nll: 1.18,
        },
        "q8_accurate" => ProfileParams {
            ttft_ms: 46.0,
            tok_ms: 12.0,
            base_nll: 0.82,
        },
        "lora_coder" => ProfileParams {
            ttft_ms: 38.0,
            tok_ms: 9.5,
            base_nll: 0.96,
        },
        "fp16_slow" => ProfileParams {
            ttft_ms: 80.0,
            tok_ms: 22.0,
            base_nll: 0.72,
        },
        "flaky_broken" => ProfileParams {
            ttft_ms: 25.0,
            tok_ms: 6.0,
            base_nll: 2.40,
        },
        _ => ProfileParams {
            ttft_ms: 30.0,
            tok_ms: 7.5,
            base_nll: 1.18,
        },
    }
}

fn math_correct(key: &str) -> &'static str {
    match key {
        "math-01" => "17 * 23 = 391, then 391 + 14 = 405.\nFinal: \\boxed{405}",
        "math-02" => {
            "3/4 = 9/12, 5/6 = 10/12, 1/2 = 6/12 => (9+10-6)/12 = 13/12.\n\\boxed{\\frac{13}{12}}"
        }
        "math-03" => "3x - 2x = 5 + 7 => x = 12.\n\\boxed{12}",
        "math-04" => "180 / 2.5 = 72 km/h.\n\\boxed{72}",
        "math-05" => "0.15 * 240 = 36.\n\\boxed{36}",
        "math-06" => "sqrt(72) = sqrt(36*2) = 6 sqrt(2).\n\\boxed{6\\sqrt{2}}",
        "math-07" => "(x-3)(x+3) = x^2 - 9.\n\\boxed{x^2 - 9}",
        "math-08" => "20 * 21 / 2 = 210.\n\\boxed{210}",
        "math-09" => "x^2 - 5x + 6 = (x-2)(x-3) = 0.\n\\boxed{\\{3, 2\\}}",
        "math-10" => "(32 * 9) / 16 = 2 * 9 = 18.\n\\boxed{18}",
        "math-11" => "width = 34/2 - 10 = 7, area = 7 * 10 = 70.\n\\boxed{70}",
        "math-12" => "0.125 * 64 = 8, plus 2.5 = 10.5.\n\\boxed{10.5}",
        "math-13" => "C(7, 3) = (7*6*5)/6 = 35.\n\\boxed{35}",
        "math-14" => "2^10 = 1024, minus 1 = 1023.\n\\boxed{1,023}",
        "math-15" => "Adding: 2x = 14 => x = 7.\n\\boxed{7}",
        _ => "\\boxed{0}",
    }
}

fn math_wrong(key: &str) -> &'static str {
    match key {
        "math-01" => "17 * 23 = 381, + 14 = 395.\n\\boxed{395}",
        "math-02" => "3/4 + 5/6 - 1/2 = 7/6.\n\\boxed{7/6}",
        "math-03" => "x = 120? Wait: \\boxed{120}",
        "math-04" => "180 / 2 = 90.\n\\boxed{90}",
        "math-05" => "15% of 240 is 34.\n\\boxed{34}",
        "math-06" => "\\boxed{4\\sqrt{3}}",
        "math-07" => "\\boxed{x^2 + 9}",
        "math-08" => "20 * 20 / 2 = 200.\n\\boxed{200}",
        "math-09" => "\\boxed{{1, 6}}",
        "math-10" => "\\boxed{16}",
        "math-11" => "\\boxed{170}",
        "math-12" => "\\boxed{11.5}",
        "math-13" => "\\boxed{210}",
        "math-14" => "\\boxed{1024}",
        "math-15" => "\\boxed{4}",
        _ => "\\boxed{-1}",
    }
}

fn code_solution(key: &str) -> &'static str {
    match key {
        "code-01" => "```python\ndef fibonacci(n: int) -> int:\n    if n < 0:\n        raise ValueError('n must be >= 0')\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n```",
        "code-02" => "```python\ndef is_palindrome(s: str) -> bool:\n    cleaned = ''.join(ch.lower() for ch in s if ch.isalnum())\n    return cleaned == cleaned[::-1]\n```",
        "code-03" => "```python\ndef merge_intervals(intervals: list[list[int]]) -> list[list[int]]:\n    if not intervals:\n        return []\n    pts = sorted([list(x) for x in intervals], key=lambda p: (p[0], p[1]))\n    out = [pts[0]]\n    for s, e in pts[1:]:\n        if s <= out[-1][1]:\n            out[-1][1] = max(out[-1][1], e)\n        else:\n            out.append([s, e])\n    return out\n```",
        "code-04" => "```python\ndef two_sum(nums: list[int], target: int) -> tuple[int, int]:\n    seen: dict[int, int] = {}\n    for i, val in enumerate(nums):\n        need = target - val\n        if need in seen:\n            return (seen[need], i)\n        seen[val] = i\n    raise ValueError('no solution')\n```",
        "code-05" => "```python\ndef flatten(nested: list) -> list:\n    out: list = []\n    for item in nested:\n        if isinstance(item, list):\n            out.extend(flatten(item))\n        else:\n            out.append(item)\n    return out\n```",
        "code-06" => "```python\nimport math\ndef gcd_list(nums: list[int]) -> int:\n    acc = abs(nums[0])\n    for x in nums[1:]:\n        acc = math.gcd(acc, abs(x))\n    return acc\n```",
        "code-07" => "```python\ndef balanced_brackets(s: str) -> bool:\n    pairs = {')': '(', ']': '[', '}': '{'}\n    stack: list[str] = []\n    for ch in s:\n        if ch in '([{':\n            stack.append(ch)\n        elif ch in pairs:\n            if not stack or stack.pop() != pairs[ch]:\n                return False\n    return not stack\n```",
        "code-08" => "```python\ndef rle_encode(s: str) -> str:\n    if not s:\n        return ''\n    out: list[str] = []\n    cur, count = s[0], 1\n    for ch in s[1:]:\n        if ch == cur:\n            count += 1\n        else:\n            out.append(f'{cur}{count}')\n            cur, count = ch, 1\n    out.append(f'{cur}{count}')\n    return ''.join(out)\n```",
        "code-09" => "```python\ndef binary_search(nums: list[int], target: int) -> int:\n    lo, hi = 0, len(nums) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if nums[mid] == target:\n            return mid\n        if nums[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n```",
        "code-10" => "```python\ndef unique_preserve_order(items: list) -> list:\n    seen: set = set()\n    out: list = []\n    for item in items:\n        if item not in seen:\n            seen.add(item)\n            out.append(item)\n    return out\n```",
        "code-11" => "```python\ndef chunk_list(items: list, size: int) -> list[list]:\n    if size <= 0:\n        raise ValueError('size must be > 0')\n    return [items[i:i+size] for i in range(0, len(items), size)]\n```",
        "code-12" => "```python\ndef safe_div(a: float, b: float, default: float = 0.0) -> float:\n    return default if b == 0 else a / b\n```",
        _ => "```python\npass\n```",
    }
}

fn code_buggy(key: &str) -> Option<&'static str> {
    Some(match key {
        "code-01" => "```python\ndef fibonacci(n: int) -> int:\n    return 0 if n <= 0 else (1 if n == 1 else fibonacci(n-1)+fibonacci(n-2))\n```",
        "code-03" => "```python\ndef merge_intervals(intervals: list[list[int]]) -> list[list[int]]:\n    return sorted(intervals)\n```",
        "code-05" => "```python\ndef flatten(nested: list) -> list:\n    out: list = []\n    for item in nested:\n        if isinstance(item, (list, tuple)):\n            out.extend(flatten(list(item)))\n        else:\n            out.append(item)\n    return out\n```",
        "code-06" => "```python\nimport math\ndef gcd_list(nums: list[int]) -> int:\n    return math.gcd(*nums)\n```",
        "code-07" => "```python\ndef balanced_brackets(s: str) -> bool:\n    return s.count('(') == s.count(')')\n```",
        "code-08" => "```python\ndef rle_encode(s: str) -> str:\n    return ''.join(f'{c}1' for c in s)\n```",
        "code-09" => "```python\ndef binary_search(nums: list[int], target: int) -> int:\n    for i, x in enumerate(nums):\n        if x == target:\n            return i\n    return 0\n```",
        "code-11" => "```python\ndef chunk_list(items: list, size: int) -> list[list]:\n    return [items[i:i+size] for i in range(0, len(items), size)]\n```",
        _ => return None,
    })
}

fn format_correct(key: &str) -> &'static str {
    match key {
        "fmt-01" => r#"{"name":"Alice","age":30,"active":true}"#,
        "fmt-02" => {
            r#"{"id":"123e4567-e89b-12d3-a456-426614174000","date":"2026-12-24","total":19.99}"#
        }
        "fmt-03" => r#"{"tags":["python","cli"]}"#,
        "fmt-04" => r#"{"status":"ok","code":200}"#,
        "fmt-05" => r#"{"contact":"alice@example.com","website":"https://example.com"}"#,
        "fmt-06" => r#"{"items":[{"sku":"AB-123","qty":2}]}"#,
        "fmt-07" => r#"{"mode":"strict","retries":2}"#,
        "fmt-08" => r#"{"value":"abc"}"#,
        "fmt-09" => r#"{"created_at":"2026-12-24T12:00:00Z","score":0.875}"#,
        "fmt-10" => r#"{"user":{"id":7,"role":"admin","bio":null}}"#,
        "fmt-11" => "[1, true, 0]",
        "fmt-12" => r#"{"config":{"alpha":0.5}}"#,
        _ => "{}",
    }
}

fn format_bad(key: &str) -> &'static str {
    match key {
        "fmt-01" => r#"{"name":"Alice","age":"30","active":true,"extra":1}"#,
        "fmt-02" => r#"{"id":"not-a-uuid","date":"2026-02-30","total":19.999}"#,
        "fmt-03" => r#"{"tags":["python","python"]}"#,
        "fmt-04" => r#"{"status":"ok","code":true}"#,
        "fmt-05" => r#"{"contact":"not-an-email","website":"example.com"}"#,
        "fmt-06" => r#"{"items":[{"sku":"ab-123","qty":0}]}"#,
        "fmt-07" => r#"{"mode":"loose","retries":2}"#,
        "fmt-08" => r#"{"value":"abcd"}"#,
        "fmt-09" => r#"{"created_at":"2026-12-24","score":1.5}"#,
        "fmt-10" => r#"{"user":{"id":7,"role":"superadmin","bio":123}}"#,
        "fmt-11" => "[1, 1, 0]",
        "fmt-12" => r#"{"config":{}}"#,
        _ => "{",
    }
}

fn identify_item(prompt: &str, item_id: Option<&str>) -> String {
    if let Some(id) = item_id {
        if !id.is_empty() {
            return id.to_string();
        }
    }
    let low = prompt.to_ascii_lowercase();
    let checks: &[(&str, &str)] = &[
        ("17 * 23 + 14", "math-01"),
        ("3/4 + 5/6 - 1/2", "math-02"),
        ("3x - 7 = 2x + 5", "math-03"),
        ("180 km in 2.5", "math-04"),
        ("15% of 240", "math-05"),
        ("\\sqrt{72}", "math-06"),
        ("(x - 3)(x + 3)", "math-07"),
        ("first 20 positive", "math-08"),
        ("x^2 - 5x + 6", "math-09"),
        ("(2^5 * 3^2) / 16", "math-10"),
        ("perimeter 34", "math-11"),
        ("0.125 * 64", "math-12"),
        ("3 books be chosen from 7", "math-13"),
        ("2^10 - 1", "math-14"),
        ("x + y = 11", "math-15"),
        ("`fibonacci(", "code-01"),
        ("`is_palindrome(", "code-02"),
        ("`merge_intervals(", "code-03"),
        ("`two_sum(", "code-04"),
        ("`flatten(", "code-05"),
        ("`gcd_list(", "code-06"),
        ("`balanced_brackets(", "code-07"),
        ("`rle_encode(", "code-08"),
        ("`binary_search(", "code-09"),
        ("`unique_preserve_order(", "code-10"),
        ("`chunk_list(", "code-11"),
        ("`safe_div(", "code-12"),
        ("alice, 30, true", "fmt-01"),
        ("123e4567-e89b-12d3", "fmt-02"),
        ("tags python and cli", "fmt-03"),
        ("status (enum: ok", "fmt-04"),
        ("alice@example.com", "fmt-05"),
        ("ab-123 qty 2", "fmt-06"),
        ("constant 'strict'", "fmt-07"),
        ("oneof: integer >= 10", "fmt-08"),
        ("2026-12-24t12:00:00z", "fmt-09"),
        ("bio null", "fmt-10"),
        ("[1, true, 0]", "fmt-11"),
        ("{\"alpha\": 0.5}", "fmt-12"),
    ];
    for (needle, key) in checks {
        if low.contains(needle) {
            return (*key).to_string();
        }
    }
    String::new()
}

fn generate_answer(profile: &str, prompt: &str, item_id: Option<&str>) -> String {
    let key = identify_item(prompt, item_id);
    if let Some(rest) = key.strip_prefix("math-") {
        let idx: u32 = rest.parse().unwrap_or(0);
        return match profile {
            "q8_accurate" | "fp16_slow" => math_correct(&key).to_string(),
            "lora_coder" => if matches!(idx, 6 | 9 | 13) {
                math_wrong(&key)
            } else {
                math_correct(&key)
            }
            .to_string(),
            "q6_balanced" => if matches!(idx, 2 | 6 | 7 | 9 | 13) {
                math_wrong(&key)
            } else {
                math_correct(&key)
            }
            .to_string(),
            "q4_fast" => if matches!(idx, 1 | 2 | 3 | 5 | 6 | 7 | 9 | 11 | 13) {
                math_wrong(&key)
            } else {
                math_correct(&key)
            }
            .to_string(),
            _ => math_wrong(&key).to_string(),
        };
    }
    if let Some(rest) = key.strip_prefix("code-") {
        let idx: u32 = rest.parse().unwrap_or(0);
        if profile == "flaky_broken" {
            return if idx == 1 {
                "```python\ndef fibonacci(n: int) -> int:\n    while True:\n        pass\n```"
                    .to_string()
            } else {
                "```python\ndef broken(:\n    pass\n```".to_string()
            };
        }
        return match profile {
            "lora_coder" | "fp16_slow" => code_solution(&key).to_string(),
            "q8_accurate" => if idx == 5 {
                code_buggy(&key).unwrap_or_else(|| code_solution(&key))
            } else {
                code_solution(&key)
            }
            .to_string(),
            "q6_balanced" => if matches!(idx, 3 | 5 | 7) {
                code_buggy(&key).unwrap_or_else(|| code_solution(&key))
            } else {
                code_solution(&key)
            }
            .to_string(),
            "q4_fast" => if matches!(idx, 1 | 3 | 5 | 7 | 8 | 9 | 11) {
                code_buggy(&key).unwrap_or_else(|| code_solution(&key))
            } else {
                code_solution(&key)
            }
            .to_string(),
            _ => code_solution(&key).to_string(),
        };
    }
    if let Some(rest) = key.strip_prefix("fmt-") {
        let idx: u32 = rest.parse().unwrap_or(0);
        if profile == "flaky_broken" {
            return "{\"broken\": [1, 2".to_string();
        }
        return match profile {
            "q8_accurate" | "fp16_slow" => format_correct(&key).to_string(),
            "lora_coder" => if idx == 11 {
                format_bad(&key)
            } else {
                format_correct(&key)
            }
            .to_string(),
            "q6_balanced" => {
                if matches!(idx, 2 | 5) {
                    format!("```json\n{}\n```", format_correct(&key))
                } else if idx == 8 {
                    format_bad(&key).to_string()
                } else {
                    format_correct(&key).to_string()
                }
            }
            "q4_fast" => if matches!(idx, 1 | 2 | 3 | 4 | 6 | 7 | 11) {
                format_bad(&key)
            } else {
                format_correct(&key)
            }
            .to_string(),
            _ => format_correct(&key).to_string(),
        };
    }
    "OK".to_string()
}

fn tokenize_simple(text: &str) -> Vec<String> {
    if text.is_empty() {
        return vec![" ".to_string()];
    }
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut cur_chars = 0usize;
    for ch in text.chars() {
        cur.push(ch);
        cur_chars += 1;
        if matches!(ch, ' ' | '\n' | ',' | '.' | ':' | ';') || cur_chars >= 6 {
            out.push(std::mem::take(&mut cur));
            cur_chars = 0;
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

struct MockState {
    cfg: MockConfig,
    counters: Mutex<(u64, u64, bool)>, // (health_calls, inference_calls, first_request)
}

impl MockState {
    fn next_health_is_503(&self) -> bool {
        let mut g = self.counters.lock().expect("lock");
        g.0 += 1;
        g.0 <= self.cfg.health_503_count
    }

    fn record_inference(&self) -> (u64, bool) {
        let mut g = self.counters.lock().expect("lock");
        g.1 += 1;
        let is_first = g.2;
        g.2 = false;
        (g.1, is_first)
    }
}

fn send_json_ka(
    stream: &mut TcpStream,
    status: u16,
    payload: &JsonValue,
    allow_nonfinite: bool,
    keep_alive: bool,
) -> bool {
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        _ => "Status",
    };
    let body = if allow_nonfinite {
        payload.to_json_string_allow_nonfinite()
    } else {
        payload.to_json_string()
    };
    let ka_eff = keep_alive && status < 500;
    let conn = if ka_eff { "keep-alive" } else { "close" };
    let head = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: {conn}\r\n\r\n",
        body.len()
    );
    if stream.write_all(head.as_bytes()).is_err() {
        return false;
    }
    if stream.write_all(body.as_bytes()).is_err() {
        return false;
    }
    let _ = stream.flush();
    ka_eff
}

fn compute_logprobs(
    cfg: &MockConfig,
    prompt: &str,
    mode_override: &str,
) -> (Vec<String>, Vec<Option<f64>>) {
    let prof = profile_params(&cfg.profile);
    let mut tokens = tokenize_simple(prompt);
    let mut lps: Vec<Option<f64>> = Vec::with_capacity(tokens.len());
    for (idx, tok) in tokens.iter().enumerate() {
        if idx == 0 {
            lps.push(None);
            continue;
        }
        let seed = format!("{}:{idx}:{tok}", cfg.profile);
        let h = fnv1a64(seed.as_bytes());
        let jitter = ((h % 1000) as f64 / 1000.0 - 0.5) * 0.6;
        let nll = (prof.base_nll + jitter).max(0.05);
        lps.push(Some(-((nll * 1_000_000.0).round() / 1_000_000.0)));
    }
    let mode = if mode_override.is_empty() {
        cfg.bad_logprobs.as_str()
    } else {
        mode_override
    };
    if mode == "nan" {
        tokens = if tokens.len() >= 3 {
            tokens[..3].to_vec()
        } else {
            vec!["a".into(), "b".into(), "c".into()]
        };
        lps = vec![None, Some(f64::NAN), Some(-0.5)];
    } else if mode == "positive" {
        tokens = if tokens.len() >= 3 {
            tokens[..3].to_vec()
        } else {
            vec!["a".into(), "b".into(), "c".into()]
        };
        lps = vec![None, Some(0.42), Some(-0.5)];
    } else if mode == "truncated" {
        let half = (lps.len() / 2).max(1);
        lps.truncate(half);
    }
    (tokens, lps)
}

type ParsedHttpRequest = (String, String, BTreeMap<String, String>, Vec<u8>);

fn read_http_request_buf(stream: &mut TcpStream, buf: &mut Vec<u8>) -> Option<ParsedHttpRequest> {
    let mut tmp = [0u8; 4096];
    let sep = loop {
        if let Some(p) = find_double_crlf(buf) {
            break p;
        }
        if buf.len() > 65536 {
            return None;
        }
        let n = stream.read(&mut tmp).ok()?;
        if n == 0 {
            return None;
        }
        buf.extend_from_slice(&tmp[..n]);
    };
    let head = String::from_utf8_lossy(&buf[..sep]).into_owned();
    let mut lines = head.split("\r\n");
    let req_line = lines.next()?;
    let mut parts = req_line.split_whitespace();
    let method = parts.next()?.to_string();
    let path = parts.next()?.to_string();
    let mut headers = BTreeMap::new();
    for line in lines {
        if let Some(c) = line.find(':') {
            headers.insert(
                line[..c].trim().to_ascii_lowercase(),
                line[c + 1..].trim().to_string(),
            );
        }
    }
    let cl: usize = headers
        .get("content-length")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    if cl > 4 * 1024 * 1024 {
        return None;
    }
    let body_start = sep + 4;
    let total_needed = body_start + cl;
    while buf.len() < total_needed {
        let want = (total_needed - buf.len()).min(tmp.len());
        let n = stream.read(&mut tmp[..want]).ok()?;
        if n == 0 {
            return None;
        }
        buf.extend_from_slice(&tmp[..n]);
    }
    let body = buf[body_start..total_needed].to_vec();
    if total_needed == buf.len() {
        buf.clear();
    } else {
        let rem = buf.len() - total_needed;
        buf.copy_within(total_needed.., 0);
        buf.truncate(rem);
    }
    Some((method, path, headers, body))
}

fn handle_client(mut stream: TcpStream, state: Arc<MockState>) {
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let mut buf = Vec::with_capacity(2048);
    while !stop_requested() {
        let Some((method, path, headers, body_bytes)) =
            read_http_request_buf(&mut stream, &mut buf)
        else {
            break;
        };
        let keep_alive = !headers
            .get("connection")
            .is_some_and(|v| v.to_ascii_lowercase().contains("close"));
        if !handle_single_request(
            &mut stream,
            &state,
            &method,
            &path,
            &headers,
            &body_bytes,
            keep_alive,
        ) {
            break;
        }
    }
}

fn handle_single_request(
    stream: &mut TcpStream,
    state: &Arc<MockState>,
    method: &str,
    path: &str,
    headers: &BTreeMap<String, String>,
    body_bytes: &[u8],
    keep_alive: bool,
) -> bool {
    let hdr = |name: &str| -> String {
        headers
            .get(&format!("x-mock-{}", name.to_ascii_lowercase()))
            .cloned()
            .unwrap_or_default()
    };

    if method == "GET" {
        if path.starts_with("/health") {
            let mut m = BTreeMap::new();
            if state.next_health_is_503() {
                m.insert("status".into(), JsonValue::Str("loading model".into()));
                return send_json_ka(stream, 503, &JsonValue::Object(m), false, keep_alive);
            } else {
                m.insert("status".into(), JsonValue::Str("ok".into()));
                m.insert("profile".into(), JsonValue::Str(state.cfg.profile.clone()));
                return send_json_ka(stream, 200, &JsonValue::Object(m), false, keep_alive);
            }
        }
        if path.starts_with("/v1/models") {
            let mut entry = BTreeMap::new();
            entry.insert("id".into(), JsonValue::Str(state.cfg.profile.clone()));
            entry.insert("object".into(), JsonValue::Str("model".into()));
            let mut m = BTreeMap::new();
            m.insert("object".into(), JsonValue::Str("list".into()));
            m.insert(
                "data".into(),
                JsonValue::Array(vec![JsonValue::Object(entry)]),
            );
            return send_json_ka(stream, 200, &JsonValue::Object(m), false, keep_alive);
        }
        let mut m = BTreeMap::new();
        m.insert("error".into(), JsonValue::Str("not found".into()));
        return send_json_ka(stream, 404, &JsonValue::Object(m), false, keep_alive);
    }

    if method != "POST" {
        let mut m = BTreeMap::new();
        m.insert("error".into(), JsonValue::Str("method not allowed".into()));
        return send_json_ka(stream, 404, &JsonValue::Object(m), false, keep_alive);
    }

    let (req_num, is_first) = state.record_inference();
    if state.cfg.fail_after_n > 0 && req_num >= state.cfg.fail_after_n {
        // Simulation crash brutal via syscall ASM exit_group(137).
        exit_immediate(137);
    }

    let err_hdr = hdr("http-error");
    let err_code: u16 = if !err_hdr.is_empty() {
        err_hdr.parse().unwrap_or(0)
    } else {
        state.cfg.http_error_code
    };
    if err_code >= 400 {
        let mut m = BTreeMap::new();
        m.insert(
            "error".into(),
            JsonValue::Str(format!("injected http {err_code}")),
        );
        return send_json_ka(stream, err_code, &JsonValue::Object(m), false, false);
    }

    if state.cfg.malformed_json || hdr("malformed-json") == "1" {
        let raw = b"{\"choices\": [broken json";
        let head = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            raw.len()
        );
        let _ = stream.write_all(head.as_bytes());
        let _ = stream.write_all(raw);
        let _ = stream.flush();
        return false;
    }

    let body_str = String::from_utf8_lossy(body_bytes);
    let Ok(body) = json::parse_strict(&body_str) else {
        let mut m = BTreeMap::new();
        m.insert(
            "error".into(),
            JsonValue::Str("invalid json request".into()),
        );
        return send_json_ka(stream, 400, &JsonValue::Object(m), false, false);
    };

    let prof = profile_params(&state.cfg.profile);
    let extra_cold = if is_first {
        state.cfg.cold_start_extra_ms as f64
    } else {
        0.0
    };
    let ttft_ms = prof.ttft_ms * state.cfg.token_delay_scale + extra_cold;
    let tok_ms = prof.tok_ms * state.cfg.token_delay_scale;

    if path.starts_with("/v1/chat/completions") {
        let mut prompt = String::new();
        if let Some(msgs) = body.get("messages").and_then(JsonValue::as_array) {
            for msg in msgs.iter().rev() {
                if msg.get("role").and_then(JsonValue::as_str) == Some("user") {
                    prompt = msg
                        .get("content")
                        .and_then(JsonValue::as_str)
                        .unwrap_or("")
                        .to_string();
                    break;
                }
            }
        }
        let item_id_s = hdr("item-id");
        let item_id = if item_id_s.is_empty() {
            None
        } else {
            Some(item_id_s.as_str())
        };
        let mut answer = generate_answer(&state.cfg.profile, &prompt, item_id);
        if let Some(stops) = body.get("stop").and_then(JsonValue::as_array) {
            for st in stops {
                if let Some(ss) = st.as_str() {
                    if !ss.is_empty() {
                        if let Some(idx) = answer.find(ss) {
                            answer.truncate(idx);
                        }
                    }
                }
            }
        }
        let mut chunks = tokenize_simple(&answer);
        let mut finish_reason = "stop";
        if let Some(max_tok) = body.get("max_tokens").and_then(JsonValue::as_i64) {
            if max_tok > 0 && chunks.len() > max_tok as usize {
                chunks.truncate(max_tok as usize);
                finish_reason = "length";
            }
        }
        let prompt_tokens = tokenize_simple(&prompt).len().max(1);
        let prompt_ms = (prompt_tokens as f64 * 0.4).max(2.0);
        let gen_ms = (chunks.len() as f64 * tok_ms).max(1.0);

        let mut timings = BTreeMap::new();
        timings.insert("prompt_n".into(), JsonValue::Int(prompt_tokens as i64));
        timings.insert("prompt_ms".into(), JsonValue::Float(prompt_ms));
        timings.insert(
            "prompt_per_second".into(),
            JsonValue::Float(prompt_tokens as f64 / (prompt_ms / 1000.0)),
        );
        timings.insert("predicted_n".into(), JsonValue::Int(chunks.len() as i64));
        timings.insert("predicted_ms".into(), JsonValue::Float(gen_ms));
        timings.insert(
            "predicted_per_second".into(),
            JsonValue::Float(chunks.len() as f64 / (gen_ms / 1000.0)),
        );

        let mut usage = BTreeMap::new();
        usage.insert("prompt_tokens".into(), JsonValue::Int(prompt_tokens as i64));
        usage.insert(
            "completion_tokens".into(),
            JsonValue::Int(chunks.len() as i64),
        );
        usage.insert(
            "total_tokens".into(),
            JsonValue::Int((prompt_tokens + chunks.len()) as i64),
        );

        let stream_mode = body
            .get("stream")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
        let truncate = state.cfg.truncate_sse || hdr("truncate-sse") == "1";
        let stall_after: usize = {
            let sh = hdr("stall-after");
            if !sh.is_empty() {
                sh.parse().unwrap_or(0)
            } else {
                state.cfg.stall_after_tokens
            }
        };

        if !stream_mode {
            thread::sleep(Duration::from_secs_f64(
                ((ttft_ms + gen_ms * 0.15) / 1000.0).max(0.0),
            ));
            let mut msg = BTreeMap::new();
            msg.insert("role".into(), JsonValue::Str("assistant".into()));
            msg.insert("content".into(), JsonValue::Str(chunks.join("")));
            let mut ch = BTreeMap::new();
            ch.insert("index".into(), JsonValue::Int(0));
            ch.insert("message".into(), JsonValue::Object(msg));
            ch.insert("finish_reason".into(), JsonValue::Str(finish_reason.into()));
            let mut resp = BTreeMap::new();
            resp.insert("id".into(), JsonValue::Str("chatcmpl-mock".into()));
            resp.insert("object".into(), JsonValue::Str("chat.completion".into()));
            resp.insert("model".into(), JsonValue::Str(state.cfg.profile.clone()));
            resp.insert(
                "choices".into(),
                JsonValue::Array(vec![JsonValue::Object(ch)]),
            );
            resp.insert("usage".into(), JsonValue::Object(usage));
            resp.insert("timings".into(), JsonValue::Object(timings));
            return send_json_ka(stream, 200, &JsonValue::Object(resp), false, keep_alive);
        }

        let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
        if stream.write_all(head.as_bytes()).is_err() {
            return false;
        }
        let _ = stream.flush();
        thread::sleep(Duration::from_secs_f64((ttft_ms / 1000.0).max(0.0)));
        let half = (chunks.len() / 2).max(1);
        for (idx, tok) in chunks.iter().enumerate() {
            let mut delta = BTreeMap::new();
            delta.insert("content".into(), JsonValue::Str(tok.clone()));
            let mut ch = BTreeMap::new();
            ch.insert("index".into(), JsonValue::Int(0));
            ch.insert("delta".into(), JsonValue::Object(delta));
            ch.insert("finish_reason".into(), JsonValue::Null);
            let mut ev = BTreeMap::new();
            ev.insert("id".into(), JsonValue::Str("chatcmpl-mock".into()));
            ev.insert(
                "choices".into(),
                JsonValue::Array(vec![JsonValue::Object(ch)]),
            );
            let line = format!("data: {}\n\n", JsonValue::Object(ev).to_json_string());
            if stream.write_all(line.as_bytes()).is_err() || stream.flush().is_err() {
                return false;
            }
            if stall_after > 0 && idx + 1 >= stall_after {
                thread::sleep(Duration::from_millis(state.cfg.stall_ms));
            }
            if truncate && idx + 1 >= half {
                return false;
            }
            let step_ms = tok_ms.min(15.0);
            if step_ms > 0.0 {
                thread::sleep(Duration::from_secs_f64(step_ms / 1000.0));
            }
        }
        let mut ch = BTreeMap::new();
        ch.insert("index".into(), JsonValue::Int(0));
        ch.insert("delta".into(), JsonValue::Object(BTreeMap::new()));
        ch.insert("finish_reason".into(), JsonValue::Str(finish_reason.into()));
        let mut final_ev = BTreeMap::new();
        final_ev.insert("id".into(), JsonValue::Str("chatcmpl-mock".into()));
        final_ev.insert(
            "choices".into(),
            JsonValue::Array(vec![JsonValue::Object(ch)]),
        );
        final_ev.insert("usage".into(), JsonValue::Object(usage));
        final_ev.insert("timings".into(), JsonValue::Object(timings));
        let line = format!(
            "data: {}\n\ndata: [DONE]\n\n",
            JsonValue::Object(final_ev).to_json_string()
        );
        let _ = stream.write_all(line.as_bytes());
        let _ = stream.flush();
        return false;
    }

    if path.starts_with("/v1/completions") {
        let prompt = body.get("prompt").and_then(JsonValue::as_str).unwrap_or("");
        thread::sleep(Duration::from_secs_f64(
            (ttft_ms.min(80.0) / 1000.0).max(0.0),
        ));
        let mode = hdr("bad-logprobs");
        let eff_mode = if mode.is_empty() {
            state.cfg.bad_logprobs.as_str()
        } else {
            mode.as_str()
        };
        let (tokens, out_lp) = compute_logprobs(&state.cfg, prompt, eff_mode);
        let mut ch = BTreeMap::new();
        ch.insert("index".into(), JsonValue::Int(0));
        ch.insert(
            "text".into(),
            JsonValue::Str(
                if body.get("echo").and_then(JsonValue::as_bool) == Some(true) {
                    prompt.to_string()
                } else {
                    "ok".to_string()
                },
            ),
        );
        ch.insert("finish_reason".into(), JsonValue::Str("stop".into()));
        if eff_mode != "missing" {
            let mut lpo = BTreeMap::new();
            lpo.insert(
                "tokens".into(),
                JsonValue::Array(tokens.iter().map(|t| JsonValue::Str(t.clone())).collect()),
            );
            lpo.insert(
                "token_logprobs".into(),
                JsonValue::Array(
                    out_lp
                        .iter()
                        .map(|v| match v {
                            Some(f) => JsonValue::Float(*f),
                            None => JsonValue::Null,
                        })
                        .collect(),
                ),
            );
            ch.insert("logprobs".into(), JsonValue::Object(lpo));
        }
        let mut timings = BTreeMap::new();
        timings.insert("prompt_n".into(), JsonValue::Int(tokens.len() as i64));
        timings.insert(
            "prompt_ms".into(),
            JsonValue::Float((tokens.len() as f64 * 0.5).max(1.0)),
        );
        timings.insert("predicted_n".into(), JsonValue::Int(0));
        timings.insert("predicted_ms".into(), JsonValue::Float(0.0));
        let mut resp = BTreeMap::new();
        resp.insert("id".into(), JsonValue::Str("cmpl-mock".into()));
        resp.insert("object".into(), JsonValue::Str("text_completion".into()));
        resp.insert("model".into(), JsonValue::Str(state.cfg.profile.clone()));
        resp.insert(
            "choices".into(),
            JsonValue::Array(vec![JsonValue::Object(ch)]),
        );
        resp.insert("timings".into(), JsonValue::Object(timings));
        return send_json_ka(stream, 200, &JsonValue::Object(resp), true, keep_alive);
    }

    if path.starts_with("/completion") {
        let prompt = body.get("prompt").and_then(JsonValue::as_str).unwrap_or("");
        thread::sleep(Duration::from_secs_f64(
            (ttft_ms.min(80.0) / 1000.0).max(0.0),
        ));
        let mode = hdr("bad-logprobs");
        let (tokens, out_lp) = compute_logprobs(&state.cfg, prompt, &mode);
        let mut cp = Vec::new();
        for (tok, lp) in tokens.iter().zip(out_lp.iter()) {
            let p = match lp {
                Some(v) if v.is_finite() => v.min(0.0).exp(),
                _ => 0.0,
            };
            let mut pr = BTreeMap::new();
            pr.insert("tok_str".into(), JsonValue::Str(tok.clone()));
            pr.insert("prob".into(), JsonValue::Float(p));
            let mut entry = BTreeMap::new();
            entry.insert("tok_str".into(), JsonValue::Str(tok.clone()));
            entry.insert(
                "probs".into(),
                JsonValue::Array(vec![JsonValue::Object(pr)]),
            );
            cp.push(JsonValue::Object(entry));
        }
        let mut timings = BTreeMap::new();
        timings.insert("prompt_n".into(), JsonValue::Int(tokens.len() as i64));
        timings.insert(
            "prompt_ms".into(),
            JsonValue::Float((tokens.len() as f64 * 0.5).max(1.0)),
        );
        let mut resp = BTreeMap::new();
        resp.insert("content".into(), JsonValue::Str(String::new()));
        resp.insert("stop".into(), JsonValue::Bool(true));
        resp.insert("completion_probabilities".into(), JsonValue::Array(cp));
        resp.insert("timings".into(), JsonValue::Object(timings));
        return send_json_ka(stream, 200, &JsonValue::Object(resp), false, keep_alive);
    }

    let mut m = BTreeMap::new();
    m.insert("error".into(), JsonValue::Str("unknown endpoint".into()));
    send_json_ka(stream, 404, &JsonValue::Object(m), false, keep_alive)
}

pub fn parse_mock_args(args: &[String]) -> Result<MockConfig, String> {
    let mut cfg = MockConfig::default();
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        let next_val = |i: &mut usize, name: &str| -> Result<String, String> {
            *i += 1;
            args.get(*i)
                .cloned()
                .ok_or_else(|| format!("Valeur manquante pour {name}"))
        };
        match flag {
            "--host" => cfg.host = next_val(&mut i, flag)?,
            "--port" => {
                cfg.port = next_val(&mut i, flag)?
                    .parse()
                    .map_err(|_| "port invalide")?
            }
            "--profile" => cfg.profile = next_val(&mut i, flag)?,
            "--startup-delay-ms" => {
                cfg.startup_delay_ms = next_val(&mut i, flag)?
                    .parse()
                    .map_err(|_| "startup-delay-ms invalide")?
            }
            "--health-503-count" => {
                cfg.health_503_count = next_val(&mut i, flag)?
                    .parse()
                    .map_err(|_| "health-503-count invalide")?
            }
            "--cold-start-extra-ms" => {
                cfg.cold_start_extra_ms = next_val(&mut i, flag)?
                    .parse()
                    .map_err(|_| "cold-start-extra-ms invalide")?
            }
            "--fail-after-n" => {
                cfg.fail_after_n = next_val(&mut i, flag)?
                    .parse()
                    .map_err(|_| "fail-after-n invalide")?
            }
            "--truncate-sse" => cfg.truncate_sse = true,
            "--stall-after-tokens" => {
                cfg.stall_after_tokens = next_val(&mut i, flag)?
                    .parse()
                    .map_err(|_| "stall-after-tokens invalide")?
            }
            "--stall-ms" => {
                cfg.stall_ms = next_val(&mut i, flag)?
                    .parse()
                    .map_err(|_| "stall-ms invalide")?
            }
            "--malformed-json" => cfg.malformed_json = true,
            "--http-error-code" => {
                cfg.http_error_code = next_val(&mut i, flag)?
                    .parse()
                    .map_err(|_| "http-error-code invalide")?
            }
            "--spawn-helper-child" => cfg.spawn_helper_child = true,
            "--bad-logprobs" => cfg.bad_logprobs = next_val(&mut i, flag)?,
            "--token-delay-scale" => {
                cfg.token_delay_scale = next_val(&mut i, flag)?
                    .parse::<f64>()
                    .map_err(|_| "token-delay-scale invalide")?
                    .max(0.01)
            }
            "--stderr-spam-kb" => {
                cfg.stderr_spam_kb = next_val(&mut i, flag)?
                    .parse()
                    .map_err(|_| "stderr-spam-kb invalide")?
            }
            "--exit-immediately" => {
                cfg.exit_immediately = Some(
                    next_val(&mut i, flag)?
                        .parse()
                        .map_err(|_| "exit-immediately invalide")?,
                )
            }
            "--model" | "--ctx-size" | "--n-gpu-layers" => {
                let _ = next_val(&mut i, flag)?;
            }
            other => return Err(format!("Argument mock-server inconnu: {other}")),
        }
        i += 1;
    }
    Ok(cfg)
}

pub fn run_mock_server_cli(args: &[String]) -> i32 {
    let cfg = match parse_mock_args(args) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("mock-server: {e}");
            return 2;
        }
    };
    if let Some(code) = cfg.exit_immediately {
        eprintln!("mock_server: simulated immediate crash");
        return code;
    }
    if cfg.stderr_spam_kb > 0 {
        let line = "L".repeat(1023);
        let stderr = std::io::stderr();
        let mut h = stderr.lock();
        for _ in 0..cfg.stderr_spam_kb {
            let _ = writeln!(h, "{line}");
        }
        let _ = h.flush();
    }

    install_stop_signal_handlers();
    let mut helper_child: Option<Child> = None;
    if cfg.spawn_helper_child {
        if let Ok(ch) = Command::new("sleep")
            .arg("120")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
        {
            eprintln!("HELPER_PID={}", ch.id());
            helper_child = Some(ch);
        }
    }

    if cfg.startup_delay_ms > 0 {
        thread::sleep(Duration::from_millis(cfg.startup_delay_ms));
    }

    let listener = match TcpListener::bind((cfg.host.as_str(), cfg.port)) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("mock_server bind failed on {}:{}: {e}", cfg.host, cfg.port);
            return 1;
        }
    };
    let actual_port = listener.local_addr().map(|a| a.port()).unwrap_or(cfg.port);
    let _ = listener.set_nonblocking(true);
    let listen_fd = listener.as_raw_fd();
    println!("MOCK_READY port={actual_port} profile={}", cfg.profile);
    let _ = std::io::stdout().flush();

    let state = Arc::new(MockState {
        cfg,
        counters: Mutex::new((0, 0, true)),
    });

    while !stop_requested() {
        let ready = poll_fd(listen_fd, 50);
        if ready > 0 {
            loop {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let st = Arc::clone(&state);
                        thread::spawn(move || handle_client(stream, st));
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => break,
                    Err(_) => break,
                }
            }
        }
    }

    if let Some(mut ch) = helper_child {
        let _ = ch.kill();
        let _ = ch.wait();
    }
    0
}
