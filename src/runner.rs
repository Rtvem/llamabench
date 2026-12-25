//! Pilotage anti-zombie des processus `llama-server` / `llama-cli` / `llamabench mock-server` via syscalls ASM x86_64.

use crate::config::{build_llama_cli_cmd, build_llama_server_cmd};
use crate::http_client::{HttpConnPool, HttpError, SseStreamResult};
use crate::json::{self, JsonValue};
use crate::metrics::ResourceMonitor;
use crate::sys_asm::{kill_pgid, monotonic_ns, set_pdeathsig, setsid, SIGKILL, SIGTERM};
use crate::types::{
    BackendType, CompletionResponse, ErrorCategory, InferenceRunner, ItemStatus, ModelConfig,
    ResourceSnapshot, SamplingParams, TimingMetrics,
};
use std::collections::{BTreeMap, VecDeque};
use std::io::{BufRead, BufReader, Read};
use std::net::TcpListener;
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

static ACTIVE_PGIDS: OnceLock<Mutex<Vec<i32>>> = OnceLock::new();

fn pgid_registry() -> &'static Mutex<Vec<i32>> {
    ACTIVE_PGIDS.get_or_init(|| {
        extern "C" fn cleanup_all() {
            if let Some(m) = ACTIVE_PGIDS.get() {
                if let Ok(mut list) = m.lock() {
                    for &pgid in list.iter() {
                        kill_pgid(pgid, SIGTERM);
                    }
                    if !list.is_empty() {
                        thread::sleep(Duration::from_millis(80));
                    }
                    for &pgid in list.iter() {
                        kill_pgid(pgid, SIGKILL);
                    }
                    list.clear();
                }
            }
        }
        extern "C" {
            fn atexit(cb: extern "C" fn()) -> i32;
        }
        unsafe {
            let _ = atexit(cleanup_all);
        }
        Mutex::new(Vec::new())
    })
}

fn register_pgid(pgid: i32) {
    if let Ok(mut g) = pgid_registry().lock() {
        if !g.contains(&pgid) {
            g.push(pgid);
        }
    }
}

fn unregister_pgid(pgid: i32) {
    if let Ok(mut g) = pgid_registry().lock() {
        g.retain(|&x| x != pgid);
    }
}

pub fn allocate_ephemeral_port(host: &str) -> Result<u16, String> {
    let listener = TcpListener::bind((host, 0))
        .map_err(|e| format!("Allocation port éphémère impossible sur {host}: {e}"))?;
    let port = listener.local_addr().map_err(|e| e.to_string())?.port();
    Ok(port)
}

/// Résout le binaire `llamabench` (env `LLAMABENCH_BIN`, binaire `target/<profile>/llamabench` pour tests, ou `current_exe()`).
pub fn resolve_llamabench_exe() -> PathBuf {
    if let Ok(p) = std::env::var("LLAMABENCH_BIN") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return pb;
        }
    }
    if let Ok(cur) = std::env::current_exe() {
        // Selon la version de Cargo, les binaires de tests vivent dans `target/<profile>/deps/`
        // ou `target/<profile>/build/<pkg>/<hash>/out/`.
        for anc in cur.ancestors().skip(1) {
            let name = anc.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if name == "debug" || name == "release" {
                let cand = anc.join("llamabench");
                if cand.is_file() {
                    return cand;
                }
            }
            if name == "deps" {
                if let Some(profile_dir) = anc.parent() {
                    let cand = profile_dir.join("llamabench");
                    if cand.is_file() {
                        return cand;
                    }
                }
            }
        }
        if let Some(parent) = cur.parent() {
            let sibling = parent.join("llamabench");
            if sibling.is_file() {
                return sibling;
            }
        }
        return cur;
    }
    PathBuf::from("llamabench")
}

struct BoundedDrain {
    lines: Arc<Mutex<VecDeque<String>>>,
    handle: Option<JoinHandle<()>>,
}

impl BoundedDrain {
    fn start<R: Read + Send + 'static>(reader: R, max_lines: usize) -> Self {
        let lines = Arc::new(Mutex::new(VecDeque::with_capacity(max_lines.min(200))));
        let lclone = Arc::clone(&lines);
        let handle = thread::spawn(move || {
            let mut br = BufReader::new(reader);
            let mut line = String::new();
            loop {
                line.clear();
                match br.read_line(&mut line) {
                    Ok(0) | Err(_) => break,
                    Ok(_) => {
                        let cleaned = line.trim_end_matches(['\r', '\n']);
                        let truncated: String = cleaned.chars().take(1000).collect();
                        if let Ok(mut g) = lclone.lock() {
                            if g.len() >= max_lines {
                                g.pop_front();
                            }
                            g.push_back(truncated);
                        }
                    }
                }
            }
        });
        Self {
            lines,
            handle: Some(handle),
        }
    }

    fn tail(&self, n: usize) -> String {
        let Ok(g) = self.lines.lock() else {
            return String::new();
        };
        let skip = g.len().saturating_sub(n);
        g.iter().skip(skip).cloned().collect::<Vec<_>>().join("\n")
    }

    fn stop(mut self) {
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

pub type LlamaTimingsTuple = (
    Option<u64>,
    Option<f64>,
    Option<u64>,
    Option<f64>,
    Option<f64>,
    Option<f64>,
);

pub fn parse_llama_timings_json(
    raw: Option<&JsonValue>,
    fallback_prompt_tok: u64,
    fallback_comp_tok: u64,
) -> LlamaTimingsTuple {
    let Some(obj) = raw.and_then(JsonValue::as_object) else {
        return (None, None, None, None, None, None);
    };
    let p_n = obj
        .get("prompt_n")
        .and_then(JsonValue::as_i64)
        .filter(|&v| v >= 0)
        .map(|v| v as u64)
        .or(Some(fallback_prompt_tok));
    let p_ms = obj
        .get("prompt_ms")
        .and_then(JsonValue::as_f64)
        .filter(|v| v.is_finite() && *v >= 0.0);
    let c_n = obj
        .get("predicted_n")
        .and_then(JsonValue::as_i64)
        .filter(|&v| v >= 0)
        .map(|v| v as u64)
        .or(Some(fallback_comp_tok));
    let c_ms = obj
        .get("predicted_ms")
        .and_then(JsonValue::as_f64)
        .filter(|v| v.is_finite() && *v >= 0.0);

    let p_tps = obj
        .get("prompt_per_second")
        .and_then(JsonValue::as_f64)
        .filter(|v| v.is_finite() && *v >= 0.0)
        .or_else(|| match (p_n, p_ms) {
            (Some(n), Some(ms)) if ms > 0.0 => Some(n as f64 / (ms / 1000.0)),
            _ => None,
        });
    let g_tps = obj
        .get("predicted_per_second")
        .and_then(JsonValue::as_f64)
        .filter(|v| v.is_finite() && *v >= 0.0)
        .or_else(|| match (c_n, c_ms) {
            (Some(n), Some(ms)) if ms > 0.0 => Some(n as f64 / (ms / 1000.0)),
            _ => None,
        });
    (p_n, p_ms, c_n, c_ms, p_tps, g_tps)
}

/// Parse les timings stderr de `llama-cli` (anciens et nouveaux formats).
pub fn parse_llama_cli_stderr_timings(stderr_text: &str) -> TimingMetrics {
    let mut tm = TimingMetrics {
        timing_source: "llama_cli_stderr".into(),
        ..TimingMetrics::default()
    };
    for line in stderr_text.lines() {
        let low = line.to_ascii_lowercase();
        if let Some(idx) = low.find("prompt eval time") {
            let sub = &line[idx..];
            if let (Some(ms), Some(toks)) = (extract_ms_val(sub), extract_count_after_slash(sub)) {
                tm.prompt_eval_ms = Some(ms);
                tm.ttft_ms = Some(ms);
                tm.prompt_tokens = toks;
                tm.prompt_tok_s = extract_tps(sub).or_else(|| {
                    if ms > 0.0 {
                        Some(toks as f64 / (ms / 1000.0))
                    } else {
                        None
                    }
                });
            }
        } else if let Some(idx) = low.find("eval time") {
            let sub = &line[idx..];
            if let (Some(ms), Some(toks)) = (extract_ms_val(sub), extract_count_after_slash(sub)) {
                tm.generation_ms = Some(ms);
                tm.completion_tokens = toks;
                tm.gen_tok_s = extract_tps(sub).or_else(|| {
                    if ms > 0.0 {
                        Some(toks as f64 / (ms / 1000.0))
                    } else {
                        None
                    }
                });
            }
        } else if let Some(idx) = low.find("total time") {
            if let Some(ms) = extract_ms_val(&line[idx..]) {
                tm.total_ms = Some(ms);
            }
        }
    }
    if tm.total_ms.is_none() && (tm.prompt_eval_ms.is_some() || tm.generation_ms.is_some()) {
        tm.total_ms = Some(tm.prompt_eval_ms.unwrap_or(0.0) + tm.generation_ms.unwrap_or(0.0));
    }
    tm
}

fn extract_ms_val(s: &str) -> Option<f64> {
    let after_eq = s.split('=').nth(1)?;
    let before_ms = after_eq.split("ms").next()?;
    before_ms.trim().parse().ok()
}

fn extract_count_after_slash(s: &str) -> Option<u64> {
    let after_slash = s.split('/').nth(1)?;
    after_slash.split_whitespace().next()?.parse().ok()
}

fn extract_tps(s: &str) -> Option<f64> {
    let low = s.to_ascii_lowercase();
    let idx = low.find("tokens per second")?;
    s[..idx].split([',', '(']).next_back()?.trim().parse().ok()
}

pub struct LlamaServerRunner {
    pub model: ModelConfig,
    pub host: String,
    pub port: u16,
    poll_vram: bool,
    child: Option<Child>,
    pgid: Option<i32>,
    stdout_drain: Option<BoundedDrain>,
    stderr_drain: Option<BoundedDrain>,
    monitor: Option<ResourceMonitor>,
    http_pool: Option<HttpConnPool>,
    last_snapshot: ResourceSnapshot,
    pub startup_ms: Option<f64>,
    pub warmup_ms: Vec<f64>,
    pub restart_count: u32,
    pub last_command: Vec<String>,
}

impl LlamaServerRunner {
    pub fn new(model: ModelConfig, poll_vram: bool) -> Self {
        let host = model.runtime.host.clone();
        let port = model.runtime.port.unwrap_or(0);
        Self {
            model,
            host,
            port,
            poll_vram,
            child: None,
            pgid: None,
            stdout_drain: None,
            stderr_drain: None,
            monitor: None,
            http_pool: None,
            last_snapshot: ResourceSnapshot::default(),
            startup_ms: None,
            warmup_ms: Vec::new(),
            restart_count: 0,
            last_command: Vec::new(),
        }
    }

    pub fn pid(&self) -> Option<i32> {
        self.child.as_ref().map(|c| c.id() as i32)
    }

    pub fn is_running(&mut self) -> bool {
        match self.child.as_mut() {
            Some(c) => matches!(c.try_wait(), Ok(None)),
            None => false,
        }
    }

    pub fn stderr_tail(&self, n: usize) -> String {
        self.stderr_drain
            .as_ref()
            .map(|d| d.tail(n))
            .unwrap_or_default()
    }

    pub fn resource_snapshot(&self) -> ResourceSnapshot {
        self.monitor
            .as_ref()
            .map(ResourceMonitor::snapshot)
            .unwrap_or_else(|| self.last_snapshot.clone())
    }

    fn build_command(&self, port: u16) -> Vec<String> {
        if self.model.backend == BackendType::Mock {
            let exe = resolve_llamabench_exe();
            let mut cmd = vec![
                exe.display().to_string(),
                "mock-server".into(),
                "--host".into(),
                self.host.clone(),
                "--port".into(),
                port.to_string(),
                "--profile".into(),
                self.model.mock_profile.clone(),
                "--ctx-size".into(),
                self.model.runtime.ctx_size.to_string(),
                "--n-gpu-layers".into(),
                self.model.runtime.n_gpu_layers.to_string(),
            ];
            cmd.extend(self.model.mock_args.iter().cloned());
            cmd
        } else {
            build_llama_server_cmd(&self.model, &self.host, port, None)
        }
    }

    pub fn start(&mut self) -> Result<(), String> {
        if self.is_running() {
            return Ok(());
        }
        let start_ns = monotonic_ns();
        let attempts = if self.model.runtime.port.is_none() {
            3
        } else {
            1
        };
        let mut last_err = String::new();

        for attempt in 0..attempts {
            let chosen_port = match self.model.runtime.port {
                Some(p) => p,
                None => allocate_ephemeral_port(&self.host)?,
            };
            self.port = chosen_port;
            let cmd_vec = self.build_command(chosen_port);
            self.last_command = cmd_vec.clone();

            let mut cmd = Command::new(&cmd_vec[0]);
            cmd.args(&cmd_vec[1..])
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped());

            // Syscalls ASM x86_64 async-signal-safe : nouvelle session (PGID) + PR_SET_PDEATHSIG(SIGTERM).
            unsafe {
                cmd.pre_exec(|| {
                    let _ = setsid();
                    let _ = set_pdeathsig(SIGTERM);
                    Ok(())
                });
            }

            let mut child = match cmd.spawn() {
                Ok(c) => c,
                Err(e) => {
                    last_err = format!("Impossible de lancer {}: {e}", cmd_vec[0]);
                    if attempt + 1 < attempts {
                        continue;
                    }
                    return Err(last_err);
                }
            };
            let pid = child.id() as i32;
            register_pgid(pid);
            self.pgid = Some(pid);
            self.stdout_drain = child.stdout.take().map(|r| BoundedDrain::start(r, 200));
            self.stderr_drain = child.stderr.take().map(|r| BoundedDrain::start(r, 200));
            self.child = Some(child);
            self.http_pool = Some(HttpConnPool::new(&self.host, self.port));

            match self.wait_healthy(self.model.runtime.startup_timeout_s) {
                Ok(()) => {
                    self.startup_ms =
                        Some(monotonic_ns().saturating_sub(start_ns) as f64 / 1_000_000.0);
                    self.monitor = Some(ResourceMonitor::start(pid, 120, self.poll_vram));
                    return Ok(());
                }
                Err(e) => {
                    last_err = e.clone();
                    let _ = self.stop();
                    if e.to_ascii_lowercase().contains("address already in use")
                        && self.model.runtime.port.is_none()
                        && attempt + 1 < attempts
                    {
                        continue;
                    }
                    return Err(e);
                }
            }
        }
        Err(format!(
            "Échec démarrage après {attempts} tentatives: {last_err}"
        ))
    }

    fn ensure_pool(&mut self) -> &mut HttpConnPool {
        if self.http_pool.is_none() {
            self.http_pool = Some(HttpConnPool::new(&self.host, self.port));
        }
        self.http_pool.as_mut().expect("pool initialized")
    }

    pub fn wait_healthy(&mut self, timeout_s: f64) -> Result<(), String> {
        let deadline = Instant::now() + Duration::from_secs_f64(timeout_s.max(0.05));
        let poll = Duration::from_secs_f64(self.model.runtime.health_poll_interval_s.max(0.02));
        let mut last_status = "aucune réponse".to_string();

        while Instant::now() < deadline {
            if let Some(ch) = self.child.as_mut() {
                if let Ok(Some(st)) = ch.try_wait() {
                    if let Some(d) = self.stderr_drain.take() {
                        let tail = d.tail(10);
                        d.stop();
                        return Err(format!(
                            "Serveur arrêté prématurément (code={:?}): {tail}",
                            st.code()
                        ));
                    }
                    return Err(format!(
                        "Serveur arrêté prématurément (code={:?})",
                        st.code()
                    ));
                }
            }
            let rem = deadline
                .saturating_duration_since(Instant::now())
                .as_secs_f64()
                .clamp(0.05, 1.5);
            match self
                .ensure_pool()
                .request("GET", "/health", &[], None, rem, rem, 65536)
            {
                Ok(resp) => {
                    if resp.status == 200 {
                        let body = String::from_utf8_lossy(&resp.body);
                        let trimmed = body.trim();
                        if trimmed.is_empty() {
                            return Ok(());
                        }
                        match json::parse_strict(trimmed) {
                            Ok(obj) => {
                                let st = obj
                                    .get("status")
                                    .and_then(JsonValue::as_str)
                                    .unwrap_or("ok")
                                    .to_ascii_lowercase();
                                if matches!(st.as_str(), "ok" | "ready" | "healthy") {
                                    return Ok(());
                                }
                                last_status = format!("200 status={st}");
                            }
                            Err(_) => return Ok(()),
                        }
                    } else if resp.status == 503 {
                        last_status = "503 loading".into();
                    } else if resp.status == 404 {
                        if let Ok(mresp) = self.ensure_pool().request(
                            "GET",
                            "/v1/models",
                            &[],
                            None,
                            rem,
                            rem,
                            65536,
                        ) {
                            if mresp.status == 200 {
                                return Ok(());
                            }
                            last_status = format!("404 (/v1/models -> {})", mresp.status);
                        }
                    } else {
                        last_status = format!("HTTP {}", resp.status);
                    }
                }
                Err(e) => last_status = e.to_string(),
            }
            let sleep_for = poll.min(deadline.saturating_duration_since(Instant::now()));
            if !sleep_for.is_zero() {
                thread::sleep(sleep_for);
            }
        }
        Err(format!(
            "Timeout readiness /health après {timeout_s:.1}s (dernier état: {last_status}). Stderr: {}",
            self.stderr_tail(8)
        ))
    }

    pub fn warmup(&mut self, count: Option<u32>) -> Vec<f64> {
        let n = count.unwrap_or(self.model.runtime.warmup_requests);
        let warm_sp = SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            seed: self.model.sampling.seed,
            max_tokens: 8,
            ..SamplingParams::default()
        };
        let mut durs = Vec::new();
        for _ in 0..n {
            let r = self.chat_complete(
                "Reply with OK.",
                None,
                Some(&warm_sp),
                true,
                Some("__warmup__"),
                Some("__warmup__"),
            );
            if let Some(ms) = r.timings.total_ms {
                durs.push(ms);
            }
        }
        self.warmup_ms.extend(durs.iter().copied());
        durs
    }

    pub fn restart(&mut self) -> Result<(), String> {
        let _ = self.stop();
        self.restart_count += 1;
        self.start()?;
        if self.model.runtime.warmup_requests > 0 {
            let _ = self.warmup(Some(self.model.runtime.warmup_requests));
        }
        Ok(())
    }

    pub fn stop(&mut self) -> ResourceSnapshot {
        if let Some(mut pool) = self.http_pool.take() {
            pool.invalidate();
        }
        if let Some(mon) = self.monitor.take() {
            self.last_snapshot = mon.stop();
        }
        let pgid_opt = self.pgid.take();
        if let Some(mut ch) = self.child.take() {
            let pgid = pgid_opt.unwrap_or(ch.id() as i32);
            if matches!(ch.try_wait(), Ok(None)) {
                kill_pgid(pgid, SIGTERM);
                let deadline = Instant::now()
                    + Duration::from_secs_f64(self.model.runtime.shutdown_timeout_s.max(0.2));
                while Instant::now() < deadline {
                    if !matches!(ch.try_wait(), Ok(None)) {
                        break;
                    }
                    thread::sleep(Duration::from_millis(20));
                }
                if matches!(ch.try_wait(), Ok(None)) {
                    kill_pgid(pgid, SIGKILL);
                    let _ = ch.wait();
                }
            }
            // Nettoie tout descendant résiduel dans le groupe de processus.
            kill_pgid(pgid, SIGKILL);
            unregister_pgid(pgid);
        } else if let Some(pgid) = pgid_opt {
            kill_pgid(pgid, SIGKILL);
            unregister_pgid(pgid);
        }
        if let Some(d) = self.stdout_drain.take() {
            d.stop();
        }
        if let Some(d) = self.stderr_drain.take() {
            d.stop();
        }
        self.last_snapshot.clone()
    }

    fn err_resp(
        category: ErrorCategory,
        message: String,
        status: ItemStatus,
        http_status: u16,
        total_ms: Option<f64>,
    ) -> CompletionResponse {
        CompletionResponse {
            text: String::new(),
            timings: TimingMetrics {
                total_ms,
                timing_source: "error".into(),
                ..TimingMetrics::default()
            },
            finish_reason: "error".into(),
            status,
            error_category: category,
            error_message: message,
            token_logprobs: Vec::new(),
            tokens: Vec::new(),
            truncated: status == ItemStatus::Truncated,
            http_status,
        }
    }

    fn parse_sse_chat(&self, sse: SseStreamResult) -> CompletionResponse {
        if sse.status >= 400 {
            let msg: String = sse.raw_error.chars().take(400).collect();
            return Self::err_resp(
                ErrorCategory::HttpError,
                format!("HTTP {}: {msg}", sse.status),
                ItemStatus::Error,
                sse.status,
                Some(sse.total_ms),
            );
        }
        let mut text = String::new();
        let mut finish_reason = "stop".to_string();
        let mut usage_p = 0u64;
        let mut usage_c = 0u64;
        let mut raw_timings: Option<&JsonValue> = None;

        for ev in &sse.events {
            if let Some(t) = ev.get("timings") {
                raw_timings = Some(t);
            }
            if let Some(u) = ev.get("usage") {
                if let Some(pt) = u.get("prompt_tokens").and_then(JsonValue::as_i64) {
                    if pt >= 0 {
                        usage_p = pt as u64;
                    }
                }
                if let Some(ct) = u.get("completion_tokens").and_then(JsonValue::as_i64) {
                    if ct >= 0 {
                        usage_c = ct as u64;
                    }
                }
            }
            if let Some(ch0) = ev
                .get("choices")
                .and_then(JsonValue::as_array)
                .and_then(|c| c.first())
            {
                if let Some(s) = ch0
                    .get("delta")
                    .and_then(|d| d.get("content"))
                    .and_then(JsonValue::as_str)
                {
                    text.push_str(s);
                } else if let Some(s) = ch0
                    .get("message")
                    .and_then(|m| m.get("content"))
                    .and_then(JsonValue::as_str)
                {
                    text.push_str(s);
                }
                if let Some(fr) = ch0.get("finish_reason").and_then(JsonValue::as_str) {
                    finish_reason = fr.to_string();
                }
            }
        }
        let (pn, pms, cn, cms, ptps, gtps) =
            parse_llama_timings_json(raw_timings, usage_p, usage_c);
        let p_tok = pn.unwrap_or(usage_p);
        let c_tok = cn.unwrap_or(usage_c);
        let ttft = sse.ttft_ms.unwrap_or(sse.total_ms);
        let total = sse.total_ms.max(ttft);
        let client_gen_ms = (total - ttft).max(0.0);
        let gen_tps = gtps.or_else(|| {
            if c_tok > 0 && client_gen_ms > 0.0 {
                Some(c_tok as f64 / (client_gen_ms / 1000.0))
            } else {
                None
            }
        });
        let timings = TimingMetrics {
            ttft_ms: Some(ttft),
            total_ms: Some(total),
            prompt_eval_ms: pms,
            generation_ms: cms.or(Some(client_gen_ms)),
            prompt_tokens: p_tok,
            completion_tokens: c_tok,
            prompt_tok_s: ptps,
            gen_tok_s: gen_tps,
            inter_token_latencies_ms: sse.inter_token_latencies_ms,
            rdtscp_cycles: Some(sse.rdtscp_cycles),
            timing_source: if raw_timings.is_some() {
                "llama_server+asm".into()
            } else {
                "client_monotonic_asm".into()
            },
        };
        if sse.truncated {
            return CompletionResponse {
                text,
                timings,
                finish_reason: "truncated".into(),
                status: ItemStatus::Truncated,
                error_category: ErrorCategory::StreamTruncated,
                error_message: "Flux SSE fermé sans finish_reason ni [DONE]".into(),
                token_logprobs: Vec::new(),
                tokens: Vec::new(),
                truncated: true,
                http_status: sse.status,
            };
        }
        CompletionResponse {
            text,
            timings,
            finish_reason,
            status: ItemStatus::Completed,
            error_category: ErrorCategory::None,
            error_message: String::new(),
            token_logprobs: Vec::new(),
            tokens: Vec::new(),
            truncated: false,
            http_status: sse.status,
        }
    }

    fn parse_json_chat(
        &self,
        status: u16,
        body: &[u8],
        elapsed_ms: f64,
        cycles: u64,
    ) -> CompletionResponse {
        if status >= 400 {
            let msg: String = String::from_utf8_lossy(body).chars().take(400).collect();
            return Self::err_resp(
                ErrorCategory::HttpError,
                format!("HTTP {status}: {msg}"),
                ItemStatus::Error,
                status,
                Some(elapsed_ms),
            );
        }
        let Ok(s) = std::str::from_utf8(body) else {
            return Self::err_resp(
                ErrorCategory::MalformedResponse,
                "UTF-8 invalide dans réponse chat".into(),
                ItemStatus::Error,
                status,
                Some(elapsed_ms),
            );
        };
        let Ok(obj) = json::parse_strict(s) else {
            return Self::err_resp(
                ErrorCategory::MalformedResponse,
                "JSON chat invalide".into(),
                ItemStatus::Error,
                status,
                Some(elapsed_ms),
            );
        };
        let Some(ch0) = obj
            .get("choices")
            .and_then(JsonValue::as_array)
            .and_then(|c| c.first())
        else {
            return Self::err_resp(
                ErrorCategory::MalformedResponse,
                "Structure JSON /v1/chat/completions invalide".into(),
                ItemStatus::Error,
                status,
                Some(elapsed_ms),
            );
        };
        let text = ch0
            .get("message")
            .and_then(|m| m.get("content"))
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_string();
        let finish_reason = ch0
            .get("finish_reason")
            .and_then(JsonValue::as_str)
            .unwrap_or("stop")
            .to_string();
        let usage_p = obj
            .get("usage")
            .and_then(|u| u.get("prompt_tokens"))
            .and_then(JsonValue::as_i64)
            .unwrap_or(0)
            .max(0) as u64;
        let usage_c = obj
            .get("usage")
            .and_then(|u| u.get("completion_tokens"))
            .and_then(JsonValue::as_i64)
            .unwrap_or(0)
            .max(0) as u64;
        let (pn, pms, cn, cms, ptps, gtps) =
            parse_llama_timings_json(obj.get("timings"), usage_p, usage_c);
        let c_tok = cn.unwrap_or(usage_c);
        let gen_tps = gtps.or_else(|| {
            if c_tok > 0 && elapsed_ms > 0.0 {
                Some(c_tok as f64 / (elapsed_ms / 1000.0))
            } else {
                None
            }
        });
        CompletionResponse {
            text,
            timings: TimingMetrics {
                ttft_ms: Some(elapsed_ms),
                total_ms: Some(elapsed_ms),
                prompt_eval_ms: pms,
                generation_ms: cms.or(Some(elapsed_ms)),
                prompt_tokens: pn.unwrap_or(usage_p),
                completion_tokens: c_tok,
                prompt_tok_s: ptps,
                gen_tok_s: gen_tps,
                inter_token_latencies_ms: Vec::new(),
                rdtscp_cycles: Some(cycles),
                timing_source: if obj.get("timings").is_some() {
                    "llama_server".into()
                } else {
                    "client_monotonic_asm".into()
                },
            },
            finish_reason,
            status: ItemStatus::Completed,
            error_category: ErrorCategory::None,
            error_message: String::new(),
            token_logprobs: Vec::new(),
            tokens: Vec::new(),
            truncated: false,
            http_status: status,
        }
    }
}

impl Drop for LlamaServerRunner {
    fn drop(&mut self) {
        let _ = self.stop();
    }
}

impl InferenceRunner for LlamaServerRunner {
    fn chat_complete(
        &mut self,
        prompt: &str,
        system_prompt: Option<&str>,
        sampling: Option<&SamplingParams>,
        stream: bool,
        item_id: Option<&str>,
        task_name: Option<&str>,
    ) -> CompletionResponse {
        let sp = sampling
            .cloned()
            .unwrap_or_else(|| self.model.sampling.clone());
        let mut messages = Vec::new();
        if let Some(sys) = system_prompt {
            let mut m = BTreeMap::new();
            m.insert("role".into(), JsonValue::Str("system".into()));
            m.insert("content".into(), JsonValue::Str(sys.into()));
            messages.push(JsonValue::Object(m));
        }
        let mut u = BTreeMap::new();
        u.insert("role".into(), JsonValue::Str("user".into()));
        u.insert("content".into(), JsonValue::Str(prompt.into()));
        messages.push(JsonValue::Object(u));

        let mut body = BTreeMap::new();
        body.insert("model".into(), JsonValue::Str(self.model.id.clone()));
        body.insert("messages".into(), JsonValue::Array(messages));
        body.insert("temperature".into(), JsonValue::Float(sp.temperature));
        body.insert("top_p".into(), JsonValue::Float(sp.top_p));
        body.insert("seed".into(), JsonValue::Int(sp.seed as i64));
        body.insert("max_tokens".into(), JsonValue::Int(sp.max_tokens as i64));
        body.insert("stream".into(), JsonValue::Bool(stream));
        if let Some(k) = sp.top_k {
            body.insert("top_k".into(), JsonValue::Int(k));
        }
        if !sp.stop.is_empty() {
            body.insert(
                "stop".into(),
                JsonValue::Array(sp.stop.iter().map(|s| JsonValue::Str(s.clone())).collect()),
            );
        }
        let payload = JsonValue::Object(body);

        let mut hdrs = Vec::new();
        if let Some(id) = item_id {
            hdrs.push(("X-Mock-Item-Id".into(), id.into()));
        }
        if let Some(tn) = task_name {
            hdrs.push(("X-Mock-Task".into(), tn.into()));
        }

        let max_attempts = self.model.runtime.max_retries + 1;
        let mut last_err = None;
        for attempt in 0..max_attempts {
            if !self.is_running() {
                return Self::err_resp(
                    ErrorCategory::ServerCrash,
                    "Serveur inactif".into(),
                    ItemStatus::Error,
                    0,
                    None,
                );
            }
            let start_ns = monotonic_ns();
            let req_to = self.model.runtime.request_timeout_s;
            let idle_to = self.model.runtime.stream_idle_timeout_s;
            let max_bytes = self.model.runtime.max_response_bytes;
            let resp = if stream {
                match self.ensure_pool().post_sse(
                    "/v1/chat/completions",
                    &payload,
                    &hdrs,
                    req_to,
                    idle_to,
                    max_bytes,
                ) {
                    Ok(sse) => self.parse_sse_chat(sse),
                    Err(e) => {
                        let ms = monotonic_ns().saturating_sub(start_ns) as f64 / 1_000_000.0;
                        match e {
                            HttpError::Timeout(msg) => {
                                return Self::err_resp(
                                    ErrorCategory::Timeout,
                                    msg,
                                    ItemStatus::Timeout,
                                    0,
                                    Some(ms),
                                );
                            }
                            HttpError::TooLarge(msg) | HttpError::Malformed(msg) => {
                                return Self::err_resp(
                                    ErrorCategory::MalformedResponse,
                                    msg,
                                    ItemStatus::Error,
                                    0,
                                    Some(ms),
                                );
                            }
                            HttpError::Connection(msg) => {
                                let cat = if !self.is_running() {
                                    ErrorCategory::ServerCrash
                                } else {
                                    ErrorCategory::ConnectionError
                                };
                                let er = Self::err_resp(cat, msg, ItemStatus::Error, 0, Some(ms));
                                if cat == ErrorCategory::ConnectionError
                                    && attempt + 1 < max_attempts
                                {
                                    thread::sleep(Duration::from_millis(
                                        50 * (1 << attempt.min(4)),
                                    ));
                                    last_err = Some(er);
                                    continue;
                                }
                                return er;
                            }
                        }
                    }
                }
            } else {
                match self.ensure_pool().request(
                    "POST",
                    "/v1/chat/completions",
                    &hdrs,
                    Some(&payload),
                    req_to,
                    idle_to,
                    max_bytes,
                ) {
                    Ok(hr) => {
                        self.parse_json_chat(hr.status, &hr.body, hr.elapsed_ms, hr.rdtscp_cycles)
                    }
                    Err(e) => {
                        let ms = monotonic_ns().saturating_sub(start_ns) as f64 / 1_000_000.0;
                        match e {
                            HttpError::Timeout(msg) => {
                                return Self::err_resp(
                                    ErrorCategory::Timeout,
                                    msg,
                                    ItemStatus::Timeout,
                                    0,
                                    Some(ms),
                                );
                            }
                            HttpError::TooLarge(msg) | HttpError::Malformed(msg) => {
                                return Self::err_resp(
                                    ErrorCategory::MalformedResponse,
                                    msg,
                                    ItemStatus::Error,
                                    0,
                                    Some(ms),
                                );
                            }
                            HttpError::Connection(msg) => {
                                let cat = if !self.is_running() {
                                    ErrorCategory::ServerCrash
                                } else {
                                    ErrorCategory::ConnectionError
                                };
                                return Self::err_resp(cat, msg, ItemStatus::Error, 0, Some(ms));
                            }
                        }
                    }
                }
            };
            if matches!(resp.http_status, 502..=504) && attempt + 1 < max_attempts {
                thread::sleep(Duration::from_millis(50 * (1 << attempt.min(4))));
                last_err = Some(resp);
                continue;
            }
            return resp;
        }
        last_err.unwrap_or_else(|| {
            Self::err_resp(
                ErrorCategory::Internal,
                "Aucune tentative".into(),
                ItemStatus::Error,
                0,
                None,
            )
        })
    }

    fn completion_logprobs(
        &mut self,
        prompt: &str,
        item_id: Option<&str>,
        use_native_endpoint: bool,
    ) -> CompletionResponse {
        if !self.is_running() {
            return Self::err_resp(
                ErrorCategory::ServerCrash,
                "Serveur inactif".into(),
                ItemStatus::Error,
                0,
                None,
            );
        }
        let mut hdrs = Vec::new();
        if let Some(id) = item_id {
            hdrs.push(("X-Mock-Item-Id".into(), id.into()));
        }
        let (path, payload) = if use_native_endpoint {
            let mut m = BTreeMap::new();
            m.insert("prompt".into(), JsonValue::Str(prompt.into()));
            m.insert("n_predict".into(), JsonValue::Int(0));
            m.insert("n_probs".into(), JsonValue::Int(1));
            m.insert("cache_prompt".into(), JsonValue::Bool(false));
            ("/completion", JsonValue::Object(m))
        } else {
            let mut m = BTreeMap::new();
            m.insert("model".into(), JsonValue::Str(self.model.id.clone()));
            m.insert("prompt".into(), JsonValue::Str(prompt.into()));
            m.insert("max_tokens".into(), JsonValue::Int(0));
            m.insert("echo".into(), JsonValue::Bool(true));
            m.insert("logprobs".into(), JsonValue::Int(1));
            m.insert("temperature".into(), JsonValue::Float(0.0));
            ("/v1/completions", JsonValue::Object(m))
        };

        let start_ns = monotonic_ns();
        let req_to = self.model.runtime.request_timeout_s;
        let idle_to = self.model.runtime.stream_idle_timeout_s;
        let max_bytes = self.model.runtime.max_response_bytes;
        let hr = match self.ensure_pool().request(
            "POST",
            path,
            &hdrs,
            Some(&payload),
            req_to,
            idle_to,
            max_bytes,
        ) {
            Ok(r) => r,
            Err(e) => {
                let ms = monotonic_ns().saturating_sub(start_ns) as f64 / 1_000_000.0;
                return match e {
                    HttpError::Timeout(msg) => Self::err_resp(
                        ErrorCategory::Timeout,
                        msg,
                        ItemStatus::Timeout,
                        0,
                        Some(ms),
                    ),
                    _ => {
                        let cat = if !self.is_running() {
                            ErrorCategory::ServerCrash
                        } else {
                            ErrorCategory::ConnectionError
                        };
                        Self::err_resp(cat, e.to_string(), ItemStatus::Error, 0, Some(ms))
                    }
                };
            }
        };
        if hr.status >= 400 {
            return Self::err_resp(
                ErrorCategory::HttpError,
                format!("HTTP {}", hr.status),
                ItemStatus::Error,
                hr.status,
                Some(hr.elapsed_ms),
            );
        }
        let Ok(body_s) = std::str::from_utf8(&hr.body) else {
            return Self::err_resp(
                ErrorCategory::MalformedResponse,
                "UTF-8 invalide".into(),
                ItemStatus::Error,
                hr.status,
                Some(hr.elapsed_ms),
            );
        };
        // Autorise NaN ici pour que l'évaluateur de perplexité le rejette explicitement en BAD_LOGPROBS.
        let Ok(obj) = json::parse_allow_nonfinite(body_s) else {
            return Self::err_resp(
                ErrorCategory::MalformedResponse,
                "JSON logprobs invalide".into(),
                ItemStatus::Error,
                hr.status,
                Some(hr.elapsed_ms),
            );
        };

        let mut tokens = Vec::new();
        let mut lps = Vec::new();
        if use_native_endpoint {
            let Some(cp) = obj
                .get("completion_probabilities")
                .and_then(JsonValue::as_array)
            else {
                return Self::err_resp(
                    ErrorCategory::BadLogprobs,
                    "completion_probabilities absent".into(),
                    ItemStatus::Error,
                    hr.status,
                    Some(hr.elapsed_ms),
                );
            };
            for entry in cp {
                let tok = entry
                    .get("tok_str")
                    .and_then(JsonValue::as_str)
                    .unwrap_or("")
                    .to_string();
                let lp = entry
                    .get("probs")
                    .and_then(JsonValue::as_array)
                    .and_then(|a| a.first())
                    .and_then(|p0| p0.get("prob"))
                    .and_then(JsonValue::as_f64)
                    .filter(|p| p.is_finite() && *p > 0.0)
                    .map(f64::ln);
                tokens.push(tok);
                lps.push(lp);
            }
        } else {
            let Some(lp_obj) = obj
                .get("choices")
                .and_then(JsonValue::as_array)
                .and_then(|c| c.first())
                .and_then(|c0| c0.get("logprobs"))
            else {
                return Self::err_resp(
                    ErrorCategory::BadLogprobs,
                    "logprobs absent de la réponse".into(),
                    ItemStatus::Error,
                    hr.status,
                    Some(hr.elapsed_ms),
                );
            };
            let (Some(raw_tok), Some(raw_lp)) = (
                lp_obj.get("tokens").and_then(JsonValue::as_array),
                lp_obj.get("token_logprobs").and_then(JsonValue::as_array),
            ) else {
                return Self::err_resp(
                    ErrorCategory::BadLogprobs,
                    "tokens/token_logprobs manquants".into(),
                    ItemStatus::Error,
                    hr.status,
                    Some(hr.elapsed_ms),
                );
            };
            for t in raw_tok {
                tokens.push(t.as_str().unwrap_or("").to_string());
            }
            for v in raw_lp {
                match v {
                    JsonValue::Null => lps.push(None),
                    JsonValue::Int(i) => lps.push(Some(*i as f64)),
                    JsonValue::Float(f) => lps.push(Some(*f)),
                    _ => {
                        return Self::err_resp(
                            ErrorCategory::BadLogprobs,
                            "type logprob invalide".into(),
                            ItemStatus::Error,
                            hr.status,
                            Some(hr.elapsed_ms),
                        )
                    }
                }
            }
        }
        if tokens.len() != lps.len() {
            return Self::err_resp(
                ErrorCategory::BadLogprobs,
                format!(
                    "Longueur incohérente tokens ({}) vs token_logprobs ({})",
                    tokens.len(),
                    lps.len()
                ),
                ItemStatus::Error,
                hr.status,
                Some(hr.elapsed_ms),
            );
        }

        let (pn, pms, _, _, ptps, _) =
            parse_llama_timings_json(obj.get("timings"), tokens.len() as u64, 0);
        CompletionResponse {
            text: prompt.to_string(),
            timings: TimingMetrics {
                ttft_ms: Some(hr.elapsed_ms),
                total_ms: Some(hr.elapsed_ms),
                prompt_eval_ms: pms,
                generation_ms: None,
                prompt_tokens: pn.unwrap_or(tokens.len() as u64),
                completion_tokens: 0,
                prompt_tok_s: ptps,
                gen_tok_s: None,
                inter_token_latencies_ms: Vec::new(),
                rdtscp_cycles: Some(hr.rdtscp_cycles),
                timing_source: "llama_server".into(),
            },
            finish_reason: "stop".into(),
            status: ItemStatus::Completed,
            error_category: ErrorCategory::None,
            error_message: String::new(),
            token_logprobs: lps,
            tokens,
            truncated: false,
            http_status: hr.status,
        }
    }
}

pub struct LlamaCliRunner {
    pub model: ModelConfig,
}

impl LlamaCliRunner {
    pub fn new(model: ModelConfig) -> Self {
        Self { model }
    }
}

impl InferenceRunner for LlamaCliRunner {
    fn chat_complete(
        &mut self,
        prompt: &str,
        system_prompt: Option<&str>,
        sampling: Option<&SamplingParams>,
        _stream: bool,
        _item_id: Option<&str>,
        _task_name: Option<&str>,
    ) -> CompletionResponse {
        let full = match system_prompt {
            Some(sys) => format!("{sys}\n\n{prompt}"),
            None => prompt.to_string(),
        };
        let cmd_vec = build_llama_cli_cmd(&self.model, &full, sampling, None);
        let start_ns = monotonic_ns();
        let mut cmd = Command::new(&cmd_vec[0]);
        cmd.args(&cmd_vec[1..])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        unsafe {
            cmd.pre_exec(|| {
                let _ = setsid();
                let _ = set_pdeathsig(SIGKILL);
                Ok(())
            });
        }
        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                return LlamaServerRunner::err_resp(
                    ErrorCategory::StartupFailed,
                    format!("Impossible de lancer llama-cli: {e}"),
                    ItemStatus::Error,
                    0,
                    None,
                );
            }
        };
        let pid = child.id() as i32;
        register_pgid(pid);
        let deadline =
            Instant::now() + Duration::from_secs_f64(self.model.runtime.request_timeout_s.max(0.1));
        let mut timed_out = false;
        let status = loop {
            match child.try_wait() {
                Ok(Some(st)) => break Some(st),
                Ok(None) => {
                    if Instant::now() >= deadline {
                        timed_out = true;
                        kill_pgid(pid, SIGKILL);
                        let _ = child.wait();
                        break None;
                    }
                    thread::sleep(Duration::from_millis(20));
                }
                Err(_) => break None,
            }
        };
        unregister_pgid(pid);
        let elapsed_ms = monotonic_ns().saturating_sub(start_ns) as f64 / 1_000_000.0;
        if timed_out {
            return LlamaServerRunner::err_resp(
                ErrorCategory::Timeout,
                "Timeout llama-cli".into(),
                ItemStatus::Timeout,
                0,
                Some(elapsed_ms),
            );
        }
        let mut out_s = String::new();
        let mut err_s = String::new();
        if let Some(mut so) = child.stdout.take() {
            let _ = so.read_to_string(&mut out_s);
        }
        if let Some(mut se) = child.stderr.take() {
            let _ = se.read_to_string(&mut err_s);
        }
        if !status.is_some_and(|s| s.success()) {
            return LlamaServerRunner::err_resp(
                ErrorCategory::ServerCrash,
                format!(
                    "llama-cli échec: {}",
                    err_s
                        .chars()
                        .rev()
                        .take(300)
                        .collect::<String>()
                        .chars()
                        .rev()
                        .collect::<String>()
                ),
                ItemStatus::Error,
                0,
                Some(elapsed_ms),
            );
        }
        let mut tm = parse_llama_cli_stderr_timings(&err_s);
        if tm.ttft_ms.is_none() {
            tm.ttft_ms = Some(elapsed_ms);
        }
        if tm.total_ms.is_none() {
            tm.total_ms = Some(elapsed_ms);
        }
        CompletionResponse {
            text: out_s,
            timings: tm,
            finish_reason: "stop".into(),
            status: ItemStatus::Completed,
            error_category: ErrorCategory::None,
            error_message: String::new(),
            token_logprobs: Vec::new(),
            tokens: Vec::new(),
            truncated: false,
            http_status: 200,
        }
    }

    fn completion_logprobs(
        &mut self,
        _prompt: &str,
        _item_id: Option<&str>,
        _use_native_endpoint: bool,
    ) -> CompletionResponse {
        LlamaServerRunner::err_resp(
            ErrorCategory::BadLogprobs,
            "Le backend llama_cli ne supporte pas token_logprobs; utilisez llama_server.".into(),
            ItemStatus::Error,
            0,
            None,
        )
    }
}
