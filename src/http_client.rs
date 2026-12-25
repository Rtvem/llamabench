//! Client HTTP/1.1 + SSE pur std avec Keep-Alive (`HttpConnPool`), `TCP_NODELAY`,
//! horodatage vDSO `CLOCK_MONOTONIC` + `RDTSCP`, et scan AVX2/SSE2 `\n`.

use crate::json::{self, JsonValue};
use crate::sys_asm::{monotonic_ns, rdtscp, simd_find_byte};
use std::collections::BTreeMap;
use std::fmt::Write as FmtWrite;
use std::io::{Read, Write};
use std::net::{IpAddr, SocketAddr, TcpStream, ToSocketAddrs};
use std::time::Duration;

#[derive(Debug, Clone)]
pub enum HttpError {
    Timeout(String),
    TooLarge(String),
    Malformed(String),
    Connection(String),
}

impl std::fmt::Display for HttpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            HttpError::Timeout(s) => write!(f, "Timeout HTTP: {s}"),
            HttpError::TooLarge(s) => write!(f, "Réponse trop volumineuse: {s}"),
            HttpError::Malformed(s) => write!(f, "Réponse HTTP malformée: {s}"),
            HttpError::Connection(s) => write!(f, "Erreur connexion HTTP: {s}"),
        }
    }
}

impl std::error::Error for HttpError {}

#[derive(Debug, Clone)]
pub struct HttpResponse {
    pub status: u16,
    pub headers: BTreeMap<String, String>,
    pub body: Vec<u8>,
    pub elapsed_ms: f64,
    pub rdtscp_cycles: u64,
}

#[derive(Debug, Clone)]
pub struct SseStreamResult {
    pub status: u16,
    pub headers: BTreeMap<String, String>,
    pub events: Vec<JsonValue>,
    pub raw_error: String,
    pub done_received: bool,
    pub truncated: bool,
    pub ttft_ms: Option<f64>,
    pub total_ms: f64,
    pub inter_token_latencies_ms: Vec<f64>,
    pub rdtscp_cycles: u64,
}

fn validate_crlf(s: &str, label: &str) -> Result<(), HttpError> {
    if simd_find_byte(s.as_bytes(), b'\r').is_some()
        || simd_find_byte(s.as_bytes(), b'\n').is_some()
        || simd_find_byte(s.as_bytes(), 0).is_some()
    {
        return Err(HttpError::Malformed(format!(
            "CRLF/NUL interdit dans {label}"
        )));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn encode_request(
    method: &str,
    path: &str,
    host: &str,
    port: u16,
    keep_alive: bool,
    accept: &str,
    extra_headers: &[(String, String)],
    body: Option<&[u8]>,
) -> Result<Vec<u8>, HttpError> {
    validate_crlf(method, "méthode HTTP")?;
    validate_crlf(path, "chemin HTTP")?;
    let body_len = body.map_or(0, <[u8]>::len);
    let mut head = String::with_capacity(160 + extra_headers.len() * 40 + body_len);
    let conn_hdr = if keep_alive { "keep-alive" } else { "close" };
    let _ = write!(
        head,
        "{method} {path} HTTP/1.1\r\nHost: {host}:{port}\r\nConnection: {conn_hdr}\r\nAccept: {accept}\r\n"
    );
    if let Some(b) = body {
        let _ = write!(
            head,
            "Content-Type: application/json\r\nContent-Length: {}\r\n",
            b.len()
        );
    }
    for (k, v) in extra_headers {
        validate_crlf(k, "clé en-tête")?;
        validate_crlf(v, "valeur en-tête")?;
        let _ = write!(head, "{k}: {v}\r\n");
    }
    head.push_str("\r\n");
    let mut out = head.into_bytes();
    if let Some(b) = body {
        out.extend_from_slice(b);
    }
    Ok(out)
}

fn resolve_addr(host: &str, port: u16) -> Result<SocketAddr, HttpError> {
    if let Ok(ip) = host.parse::<IpAddr>() {
        return Ok(SocketAddr::new(ip, port));
    }
    (host, port)
        .to_socket_addrs()
        .map_err(|e| HttpError::Connection(format!("Résolution {host}:{port}: {e}")))?
        .next()
        .ok_or_else(|| HttpError::Connection(format!("Aucune adresse pour {host}:{port}")))
}

fn connect_addr(
    addr: SocketAddr,
    host: &str,
    port: u16,
    timeout_s: f64,
) -> Result<TcpStream, HttpError> {
    let timeout = Duration::from_secs_f64(timeout_s.max(0.02));
    let stream = TcpStream::connect_timeout(&addr, timeout).map_err(|e| {
        if e.kind() == std::io::ErrorKind::TimedOut {
            HttpError::Timeout(format!("Connexion {host}:{port}"))
        } else {
            HttpError::Connection(format!("Connexion {host}:{port}: {e}"))
        }
    })?;
    let _ = stream.set_nodelay(true);
    Ok(stream)
}

fn map_io_err(e: std::io::Error, ctx: &str) -> HttpError {
    if matches!(
        e.kind(),
        std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock
    ) {
        HttpError::Timeout(ctx.to_string())
    } else {
        HttpError::Connection(format!("{ctx}: {e}"))
    }
}

fn set_timeouts_cached(
    stream: &TcpStream,
    deadline_ns: u64,
    idle_s: f64,
    last_ms: &mut u64,
) -> Result<(), HttpError> {
    let now = monotonic_ns();
    if now >= deadline_ns {
        return Err(HttpError::Timeout("Timeout total dépassé".into()));
    }
    let rem_ms = ((deadline_ns - now) / 1_000_000).max(20);
    let idle_ms = ((idle_s * 1000.0) as u64).max(20);
    let eff_ms = rem_ms.min(idle_ms);
    if *last_ms == 0 || eff_ms.abs_diff(*last_ms) >= 10 {
        let dur = Duration::from_millis(eff_ms);
        stream
            .set_read_timeout(Some(dur))
            .map_err(|e| HttpError::Connection(e.to_string()))?;
        stream
            .set_write_timeout(Some(dur))
            .map_err(|e| HttpError::Connection(e.to_string()))?;
        *last_ms = eff_ms;
    }
    Ok(())
}

type ParsedHeaders = (u16, BTreeMap<String, String>, Vec<u8>);

fn read_headers(
    stream: &mut TcpStream,
    deadline_ns: u64,
    idle_s: f64,
    last_timeout_ms: &mut u64,
) -> Result<ParsedHeaders, HttpError> {
    let mut buf = Vec::with_capacity(1024);
    let mut tmp = [0u8; 4096];
    let sep_pos = loop {
        if let Some(pos) = find_double_crlf(&buf) {
            break pos;
        }
        if buf.len() > 65536 {
            return Err(HttpError::TooLarge("En-têtes HTTP > 64 Ko".into()));
        }
        set_timeouts_cached(stream, deadline_ns, idle_s, last_timeout_ms)?;
        let n = stream
            .read(&mut tmp)
            .map_err(|e| map_io_err(e, "Lecture en-têtes HTTP"))?;
        if n == 0 {
            return Err(HttpError::Connection(
                "Connexion fermée avant fin des en-têtes HTTP".into(),
            ));
        }
        buf.extend_from_slice(&tmp[..n]);
    };

    let head_str = String::from_utf8_lossy(&buf[..sep_pos]);
    let leftover = buf[sep_pos + 4..].to_vec();
    let mut lines = head_str.split("\r\n");
    let status_line = lines
        .next()
        .ok_or_else(|| HttpError::Malformed("Réponse HTTP vide".into()))?;
    let mut parts = status_line.splitn(3, ' ');
    let proto = parts.next().unwrap_or("");
    let code_s = parts.next().unwrap_or("");
    if !proto.starts_with("HTTP/") {
        return Err(HttpError::Malformed(format!(
            "Ligne statut HTTP invalide: {status_line:?}"
        )));
    }
    let status: u16 = code_s
        .parse()
        .map_err(|_| HttpError::Malformed(format!("Code HTTP invalide: {code_s:?}")))?;
    let mut headers = BTreeMap::new();
    for line in lines {
        if let Some(colon) = line.find(':') {
            headers.insert(
                line[..colon].trim().to_ascii_lowercase(),
                line[colon + 1..].trim().to_string(),
            );
        }
    }
    Ok((status, headers, leftover))
}

#[inline]
pub fn find_double_crlf(buf: &[u8]) -> Option<usize> {
    if buf.len() < 4 {
        return None;
    }
    let mut i = 0;
    while i + 3 < buf.len() {
        let rel = simd_find_byte(&buf[i..], b'\r')?;
        let pos = i + rel;
        if pos + 3 < buf.len() && &buf[pos..pos + 4] == b"\r\n\r\n" {
            return Some(pos);
        }
        i = pos + 1;
    }
    None
}

fn decode_chunked(
    stream: &mut TcpStream,
    leftover: Vec<u8>,
    deadline_ns: u64,
    idle_s: f64,
    max_bytes: usize,
    last_timeout_ms: &mut u64,
) -> Result<Vec<u8>, HttpError> {
    let mut raw = leftover;
    let mut pos = 0usize;
    let mut out = Vec::new();
    let mut tmp = [0u8; 8192];

    loop {
        let line_end = loop {
            if let Some(rel) = simd_find_byte(&raw[pos..], b'\n') {
                break pos + rel;
            }
            set_timeouts_cached(stream, deadline_ns, idle_s, last_timeout_ms)?;
            let n = stream
                .read(&mut tmp)
                .map_err(|e| map_io_err(e, "Lecture taille chunk"))?;
            if n == 0 {
                return Err(HttpError::Malformed("Corps chunked tronqué".into()));
            }
            raw.extend_from_slice(&tmp[..n]);
        };
        let line = String::from_utf8_lossy(&raw[pos..line_end]);
        let size_tok = line.split(';').next().unwrap_or("").trim();
        let chunk_len = usize::from_str_radix(size_tok, 16)
            .map_err(|_| HttpError::Malformed(format!("Taille chunk invalide: {size_tok:?}")))?;
        pos = line_end + 1;
        if chunk_len == 0 {
            break;
        }
        if out.len().saturating_add(chunk_len) > max_bytes {
            return Err(HttpError::TooLarge(format!(
                "Réponse chunked > {max_bytes} octets"
            )));
        }
        while raw.len() - pos < chunk_len + 2 {
            set_timeouts_cached(stream, deadline_ns, idle_s, last_timeout_ms)?;
            let n = stream
                .read(&mut tmp)
                .map_err(|e| map_io_err(e, "Lecture données chunk"))?;
            if n == 0 {
                return Err(HttpError::Malformed("Données chunk tronquées".into()));
            }
            raw.extend_from_slice(&tmp[..n]);
        }
        out.extend_from_slice(&raw[pos..pos + chunk_len]);
        pos += chunk_len + 2;
    }
    Ok(out)
}

fn read_body(
    stream: &mut TcpStream,
    headers: &BTreeMap<String, String>,
    leftover: Vec<u8>,
    deadline_ns: u64,
    idle_s: f64,
    max_bytes: usize,
    last_timeout_ms: &mut u64,
) -> Result<(Vec<u8>, bool), HttpError> {
    if headers
        .get("transfer-encoding")
        .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"))
    {
        let body = decode_chunked(
            stream,
            leftover,
            deadline_ns,
            idle_s,
            max_bytes,
            last_timeout_ms,
        )?;
        return Ok((body, false));
    }

    if let Some(cl_s) = headers.get("content-length") {
        let cl: usize = cl_s
            .trim()
            .parse()
            .map_err(|_| HttpError::Malformed(format!("Content-Length invalide: {cl_s:?}")))?;
        if cl > max_bytes {
            return Err(HttpError::TooLarge(format!(
                "Content-Length ({cl}) > {max_bytes}"
            )));
        }
        let mut out = leftover;
        if out.len() > cl {
            out.truncate(cl);
            return Ok((out, false));
        }
        out.reserve(cl.saturating_sub(out.len()));
        let mut tmp = [0u8; 8192];
        while out.len() < cl {
            set_timeouts_cached(stream, deadline_ns, idle_s, last_timeout_ms)?;
            let want = (cl - out.len()).min(tmp.len());
            let n = stream
                .read(&mut tmp[..want])
                .map_err(|e| map_io_err(e, "Lecture corps HTTP"))?;
            if n == 0 {
                return Err(HttpError::Malformed(format!(
                    "Corps HTTP tronqué ({}/{cl})",
                    out.len()
                )));
            }
            out.extend_from_slice(&tmp[..n]);
        }
        return Ok((out, true));
    }

    let mut out = leftover;
    if out.len() > max_bytes {
        return Err(HttpError::TooLarge(format!("Corps HTTP > {max_bytes}")));
    }
    let mut tmp = [0u8; 8192];
    loop {
        set_timeouts_cached(stream, deadline_ns, idle_s, last_timeout_ms)?;
        let n = stream
            .read(&mut tmp)
            .map_err(|e| map_io_err(e, "Lecture corps HTTP"))?;
        if n == 0 {
            break;
        }
        if out.len().saturating_add(n) > max_bytes {
            return Err(HttpError::TooLarge(format!("Corps HTTP > {max_bytes}")));
        }
        out.extend_from_slice(&tmp[..n]);
    }
    Ok((out, false))
}

type RawHttpResult = (u16, BTreeMap<String, String>, Vec<u8>, bool);

#[allow(clippy::too_many_arguments)]
fn do_request_on_stream(
    stream: &mut TcpStream,
    method: &str,
    payload: &[u8],
    deadline_ns: u64,
    idle_timeout_s: f64,
    max_response_bytes: usize,
) -> Result<RawHttpResult, HttpError> {
    let mut last_timeout_ms = 0u64;
    set_timeouts_cached(stream, deadline_ns, idle_timeout_s, &mut last_timeout_ms)?;
    stream
        .write_all(payload)
        .map_err(|e| map_io_err(e, "Écriture requête HTTP"))?;
    stream
        .flush()
        .map_err(|e| map_io_err(e, "Flush requête HTTP"))?;

    let (status, headers, leftover) =
        read_headers(stream, deadline_ns, idle_timeout_s, &mut last_timeout_ms)?;
    let (body, exact_cl) = if matches!(status, 204 | 304) || method.eq_ignore_ascii_case("HEAD") {
        (Vec::new(), leftover.is_empty())
    } else {
        read_body(
            stream,
            &headers,
            leftover,
            deadline_ns,
            idle_timeout_s,
            max_response_bytes,
            &mut last_timeout_ms,
        )?
    };
    let conn_close = headers
        .get("connection")
        .is_some_and(|v| v.to_ascii_lowercase().contains("close"));
    let reusable = exact_cl && status < 500 && !conn_close;
    Ok((status, headers, body, reusable))
}

/// Pool HTTP/1.1 Keep-Alive mono-connexion cachant `SocketAddr` et le flux TCP persistant.
pub struct HttpConnPool {
    host: String,
    port: u16,
    cached_addr: Option<SocketAddr>,
    idle: Option<TcpStream>,
}

impl HttpConnPool {
    pub fn new(host: &str, port: u16) -> Self {
        Self {
            host: host.to_string(),
            port,
            cached_addr: resolve_addr(host, port).ok(),
            idle: None,
        }
    }

    pub fn invalidate(&mut self) {
        self.idle = None;
    }

    fn get_addr(&mut self) -> Result<SocketAddr, HttpError> {
        if let Some(a) = self.cached_addr {
            return Ok(a);
        }
        let a = resolve_addr(&self.host, self.port)?;
        self.cached_addr = Some(a);
        Ok(a)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn request(
        &mut self,
        method: &str,
        path: &str,
        extra_headers: &[(String, String)],
        json_body: Option<&JsonValue>,
        timeout_s: f64,
        idle_timeout_s: f64,
        max_response_bytes: usize,
    ) -> Result<HttpResponse, HttpError> {
        let start_ns = monotonic_ns();
        let (tsc_start, _) = rdtscp();
        let deadline_ns = start_ns.saturating_add((timeout_s.max(0.05) * 1_000_000_000.0) as u64);
        let body_bytes = json_body.map(|j| j.to_json_string().into_bytes());
        let payload = encode_request(
            method,
            path,
            &self.host,
            self.port,
            true,
            "*/*",
            extra_headers,
            body_bytes.as_deref(),
        )?;

        let res = if let Some(mut stale_stream) = self.idle.take() {
            match do_request_on_stream(
                &mut stale_stream,
                method,
                &payload,
                deadline_ns,
                idle_timeout_s,
                max_response_bytes,
            ) {
                Ok((status, headers, body, reusable)) => {
                    if reusable {
                        self.idle = Some(stale_stream);
                    }
                    Ok((status, headers, body))
                }
                Err(HttpError::Connection(_)) => {
                    // Connexion idle fermée par le serveur : reconnexion transparente unique.
                    let addr = self.get_addr()?;
                    let mut fresh = connect_addr(addr, &self.host, self.port, timeout_s)?;
                    let (status, headers, body, reusable) = do_request_on_stream(
                        &mut fresh,
                        method,
                        &payload,
                        deadline_ns,
                        idle_timeout_s,
                        max_response_bytes,
                    )?;
                    if reusable {
                        self.idle = Some(fresh);
                    }
                    Ok((status, headers, body))
                }
                Err(e) => Err(e),
            }
        } else {
            let addr = self.get_addr()?;
            let mut fresh = connect_addr(addr, &self.host, self.port, timeout_s)?;
            let (status, headers, body, reusable) = do_request_on_stream(
                &mut fresh,
                method,
                &payload,
                deadline_ns,
                idle_timeout_s,
                max_response_bytes,
            )?;
            if reusable {
                self.idle = Some(fresh);
            }
            Ok((status, headers, body))
        };

        let (status, headers, body) = res?;
        let elapsed_ms = monotonic_ns().saturating_sub(start_ns) as f64 / 1_000_000.0;
        let (tsc_end, _) = rdtscp();
        Ok(HttpResponse {
            status,
            headers,
            body,
            elapsed_ms,
            rdtscp_cycles: tsc_end.wrapping_sub(tsc_start),
        })
    }

    pub fn post_sse(
        &mut self,
        path: &str,
        json_body: &JsonValue,
        extra_headers: &[(String, String)],
        timeout_s: f64,
        idle_timeout_s: f64,
        max_response_bytes: usize,
    ) -> Result<SseStreamResult, HttpError> {
        let addr = self.get_addr()?;
        post_sse_inner(
            addr,
            &self.host,
            self.port,
            path,
            json_body,
            extra_headers,
            timeout_s,
            idle_timeout_s,
            max_response_bytes,
        )
    }
}

#[allow(clippy::too_many_arguments)]
pub fn http_request(
    host: &str,
    port: u16,
    method: &str,
    path: &str,
    extra_headers: &[(String, String)],
    json_body: Option<&JsonValue>,
    timeout_s: f64,
    idle_timeout_s: f64,
    max_response_bytes: usize,
) -> Result<HttpResponse, HttpError> {
    let start_ns = monotonic_ns();
    let (tsc_start, _) = rdtscp();
    let deadline_ns = start_ns.saturating_add((timeout_s.max(0.05) * 1_000_000_000.0) as u64);
    let body_bytes = json_body.map(|j| j.to_json_string().into_bytes());
    let payload = encode_request(
        method,
        path,
        host,
        port,
        false,
        "*/*",
        extra_headers,
        body_bytes.as_deref(),
    )?;

    let addr = resolve_addr(host, port)?;
    let mut stream = connect_addr(addr, host, port, timeout_s)?;
    let (status, headers, body, _) = do_request_on_stream(
        &mut stream,
        method,
        &payload,
        deadline_ns,
        idle_timeout_s,
        max_response_bytes,
    )?;
    let elapsed_ms = monotonic_ns().saturating_sub(start_ns) as f64 / 1_000_000.0;
    let (tsc_end, _) = rdtscp();
    Ok(HttpResponse {
        status,
        headers,
        body,
        elapsed_ms,
        rdtscp_cycles: tsc_end.wrapping_sub(tsc_start),
    })
}

#[allow(clippy::too_many_arguments)]
pub fn http_post_sse(
    host: &str,
    port: u16,
    path: &str,
    json_body: &JsonValue,
    extra_headers: &[(String, String)],
    timeout_s: f64,
    idle_timeout_s: f64,
    max_response_bytes: usize,
) -> Result<SseStreamResult, HttpError> {
    let addr = resolve_addr(host, port)?;
    post_sse_inner(
        addr,
        host,
        port,
        path,
        json_body,
        extra_headers,
        timeout_s,
        idle_timeout_s,
        max_response_bytes,
    )
}

#[allow(clippy::too_many_arguments)]
fn post_sse_inner(
    addr: SocketAddr,
    host: &str,
    port: u16,
    path: &str,
    json_body: &JsonValue,
    extra_headers: &[(String, String)],
    timeout_s: f64,
    idle_timeout_s: f64,
    max_response_bytes: usize,
) -> Result<SseStreamResult, HttpError> {
    let start_ns = monotonic_ns();
    let (tsc_start, _) = rdtscp();
    let deadline_ns = start_ns.saturating_add((timeout_s.max(0.05) * 1_000_000_000.0) as u64);
    let body_bytes = json_body.to_json_string().into_bytes();
    let payload = encode_request(
        "POST",
        path,
        host,
        port,
        false,
        "text/event-stream",
        extra_headers,
        Some(&body_bytes),
    )?;

    let mut stream = connect_addr(addr, host, port, timeout_s)?;
    let mut last_timeout_ms = 0u64;
    set_timeouts_cached(&stream, deadline_ns, idle_timeout_s, &mut last_timeout_ms)?;
    stream
        .write_all(&payload)
        .map_err(|e| map_io_err(e, "Écriture requête SSE"))?;
    stream
        .flush()
        .map_err(|e| map_io_err(e, "Flush requête SSE"))?;

    let (status, headers, leftover) = read_headers(
        &mut stream,
        deadline_ns,
        idle_timeout_s,
        &mut last_timeout_ms,
    )?;
    let ct = headers
        .get("content-type")
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();

    if status >= 400 || (!ct.contains("text/event-stream") && ct.contains("application/json")) {
        let (body, _) = read_body(
            &mut stream,
            &headers,
            leftover,
            deadline_ns,
            idle_timeout_s,
            max_response_bytes,
            &mut last_timeout_ms,
        )?;
        let total_ms = monotonic_ns().saturating_sub(start_ns) as f64 / 1_000_000.0;
        let (tsc_end, _) = rdtscp();
        if status >= 400 {
            return Ok(SseStreamResult {
                status,
                headers,
                events: Vec::new(),
                raw_error: String::from_utf8_lossy(&body).into_owned(),
                done_received: false,
                truncated: false,
                ttft_ms: None,
                total_ms,
                inter_token_latencies_ms: Vec::new(),
                rdtscp_cycles: tsc_end.wrapping_sub(tsc_start),
            });
        }
        let s = std::str::from_utf8(&body)
            .map_err(|e| HttpError::Malformed(format!("UTF-8 JSON invalide: {e}")))?;
        let obj = json::parse_strict(s)
            .map_err(|e| HttpError::Malformed(format!("JSON invalide: {e}")))?;
        return Ok(SseStreamResult {
            status,
            headers,
            events: vec![obj],
            raw_error: String::new(),
            done_received: true,
            truncated: false,
            ttft_ms: Some(total_ms),
            total_ms,
            inter_token_latencies_ms: Vec::new(),
            rdtscp_cycles: tsc_end.wrapping_sub(tsc_start),
        });
    }

    let mut events = Vec::with_capacity(32);
    let mut itl_ms = Vec::with_capacity(32);
    let mut ttft_ms: Option<f64> = None;
    let mut last_tok_ns: Option<u64> = None;
    let mut done_received = false;
    let mut raw_buf = leftover;
    let mut pos = 0usize;
    let mut total_bytes = raw_buf.len();
    let mut data_buf = String::with_capacity(256);
    let mut has_data = false;
    let mut tmp = [0u8; 8192];
    let mut stop_now = false;

    let flush_str = |raw_str: &str,
                     events: &mut Vec<JsonValue>,
                     done_received: &mut bool,
                     ttft_ms: &mut Option<f64>,
                     last_tok_ns: &mut Option<u64>,
                     itl_ms: &mut Vec<f64>|
     -> Result<bool, HttpError> {
        if raw_str.trim() == "[DONE]" {
            *done_received = true;
            return Ok(true);
        }
        let obj = json::parse_strict(raw_str)
            .map_err(|e| HttpError::Malformed(format!("JSON SSE malformé: {e}")))?;
        let now_ns = monotonic_ns();
        let has_token = obj
            .get("choices")
            .and_then(JsonValue::as_array)
            .and_then(|c| c.first())
            .and_then(|c0| c0.get("delta"))
            .and_then(|d| d.get("content"))
            .and_then(JsonValue::as_str)
            .is_some_and(|s| !s.is_empty())
            || obj
                .get("content")
                .and_then(JsonValue::as_str)
                .is_some_and(|s| !s.is_empty());
        if has_token {
            if ttft_ms.is_none() {
                *ttft_ms = Some(now_ns.saturating_sub(start_ns) as f64 / 1_000_000.0);
            } else if let Some(prev) = *last_tok_ns {
                itl_ms.push(now_ns.saturating_sub(prev) as f64 / 1_000_000.0);
            }
            *last_tok_ns = Some(now_ns);
        }
        events.push(obj);
        Ok(false)
    };

    while !stop_now {
        while let Some(nl_rel) = simd_find_byte(&raw_buf[pos..], b'\n') {
            let line_end = pos + nl_rel;
            let trimmed_end = if line_end > pos && raw_buf[line_end - 1] == b'\r' {
                line_end - 1
            } else {
                line_end
            };
            let line_bytes = &raw_buf[pos..trimmed_end];
            pos = line_end + 1;

            if line_bytes.is_empty() {
                if has_data {
                    has_data = false;
                    let done = flush_str(
                        &data_buf,
                        &mut events,
                        &mut done_received,
                        &mut ttft_ms,
                        &mut last_tok_ns,
                        &mut itl_ms,
                    )?;
                    data_buf.clear();
                    if done {
                        stop_now = true;
                        break;
                    }
                }
            } else if line_bytes[0] == b':' {
                continue;
            } else if let Some(after_data) = line_bytes.strip_prefix(b"data:") {
                let val_bytes = after_data.strip_prefix(b" ").unwrap_or(after_data);
                let val = std::str::from_utf8(val_bytes)
                    .map_err(|e| HttpError::Malformed(format!("UTF-8 SSE invalide: {e}")))?;
                if has_data {
                    data_buf.push('\n');
                }
                data_buf.push_str(val);
                has_data = true;
            }
        }
        if stop_now {
            break;
        }
        if pos > 0 && (pos >= 4096 || pos == raw_buf.len()) {
            let rem = raw_buf.len() - pos;
            if rem > 0 {
                raw_buf.copy_within(pos.., 0);
            }
            raw_buf.truncate(rem);
            pos = 0;
        }
        set_timeouts_cached(&stream, deadline_ns, idle_timeout_s, &mut last_timeout_ms)?;
        let n = stream
            .read(&mut tmp)
            .map_err(|e| map_io_err(e, "Lecture flux SSE"))?;
        if n == 0 {
            break;
        }
        total_bytes = total_bytes.saturating_add(n);
        if total_bytes > max_response_bytes {
            return Err(HttpError::TooLarge("Flux SSE > max_response_bytes".into()));
        }
        raw_buf.extend_from_slice(&tmp[..n]);
    }

    if pos < raw_buf.len() {
        let mut end = raw_buf.len();
        if end > pos && raw_buf[end - 1] == b'\r' {
            end -= 1;
        }
        let rem = &raw_buf[pos..end];
        if let Some(after_data) = rem.strip_prefix(b"data:") {
            let val_bytes = after_data.strip_prefix(b" ").unwrap_or(after_data);
            let val = std::str::from_utf8(val_bytes)
                .map_err(|e| HttpError::Malformed(format!("UTF-8 SSE invalide: {e}")))?;
            if has_data {
                data_buf.push('\n');
            }
            data_buf.push_str(val);
            has_data = true;
        }
    }
    if has_data {
        let _ = flush_str(
            &data_buf,
            &mut events,
            &mut done_received,
            &mut ttft_ms,
            &mut last_tok_ns,
            &mut itl_ms,
        )?;
    }

    let total_ms = monotonic_ns().saturating_sub(start_ns) as f64 / 1_000_000.0;
    let (tsc_end, _) = rdtscp();
    let saw_finish = events.iter().any(|ev| {
        ev.get("choices")
            .and_then(JsonValue::as_array)
            .and_then(|c| c.first())
            .and_then(|c0| c0.get("finish_reason"))
            .is_some_and(|fr| !fr.is_null())
    });
    let saw_stop = events
        .iter()
        .any(|ev| ev.get("stop").and_then(JsonValue::as_bool) == Some(true));
    let truncated = !done_received && !saw_finish && !saw_stop;

    Ok(SseStreamResult {
        status,
        headers,
        events,
        raw_error: String::new(),
        done_received,
        truncated,
        ttft_ms,
        total_ms,
        inter_token_latencies_ms: itl_ms,
        rdtscp_cycles: tsc_end.wrapping_sub(tsc_start),
    })
}
