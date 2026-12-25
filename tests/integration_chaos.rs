//! Suite de tests d'intégration, unitaires, sécurité et chaos pour `llamabench` v0.3.0 (Rust pur + ASM x86_64 AVX2/BMI2).

use llamabench::config::{
    build_llama_cli_cmd, build_llama_server_cmd, compute_config_fingerprint, interpolate_env_str,
    load_manifest, parse_manifest_json,
};
use llamabench::http_client::{http_post_sse, http_request, HttpConnPool, HttpError};
use llamabench::json::{self, JsonValue};
use llamabench::metrics::{
    compute_distribution_stats, list_live_mock_server_pids, parse_nvidia_smi_output,
    pid_alive_non_zombie, sample_process_ram_mb, ResourceMonitor,
};
use llamabench::orchestrator::{run_benchmark, RunOptions};
use llamabench::report::{generate_html_report, verify_report_html};
use llamabench::report_charts::{compute_pareto_frontier, ParetoPoint};
use llamabench::runner::{
    parse_llama_cli_stderr_timings, resolve_llamabench_exe, LlamaServerRunner,
};
use llamabench::sha256::{sha256_bytes, sha256_hex};
use llamabench::storage::BenchmarkStorage;
use llamabench::sys_asm::{
    cpu_has_avx2_bmi2, fnv1a64, getpid, kill_raw, lfence, monotonic_ns, monotonic_ns_raw_syscall,
    poll_fd, rdtscp, simd_find_byte, simd_find_html_special, simd_find_json_special, simd_has_nul,
    simd_sum_neg_logprobs, SIGTERM,
};
use llamabench::tasks::code_gen::run_code_in_sandbox;
use llamabench::tasks::format_compliance::evaluate_format_output;
use llamabench::tasks::math_reasoning::check_math_answer;
use llamabench::tasks::perplexity::{
    compute_weighted_perplexity, plan_sliding_windows, validate_and_sum_logprobs,
};
use llamabench::tasks::scoring::summarize_task_rows;
use llamabench::toml_lite::load_toml;
use llamabench::types::{
    BenchmarkManifest, ErrorCategory, EvaluationResult, InferenceRunner, ItemStatus, LoraAdapter,
    ModelConfig, ResourceSnapshot, RunStatus, SamplingParams, TaskSelection, TimingMetrics,
};
use llamabench::yaml::load_yaml;
use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
static PROC_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

fn proc_guard() -> std::sync::MutexGuard<'static, ()> {
    PROC_LOCK
        .get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = PathBuf::from(format!("/tmp/llamabench_test_{}_{tag}_{seq}", getpid()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn join(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn make_manifest(
    name: &str,
    models: Vec<ModelConfig>,
    tasks: Vec<TaskSelection>,
) -> BenchmarkManifest {
    let mut m = BenchmarkManifest {
        name: name.into(),
        models,
        tasks,
        db_path: "test.sqlite".into(),
        report_path: "test.html".into(),
        config_fingerprint: String::new(),
        source_path: None,
    };
    m.config_fingerprint = compute_config_fingerprint(&m);
    m
}

fn task_sel(name: &str, max_items: Option<usize>) -> TaskSelection {
    TaskSelection {
        name: name.into(),
        dataset_path: None,
        max_items,
        strict_format: true,
    }
}

fn sample_result(
    task: &str,
    item: &str,
    passed: bool,
    score: f64,
    status: ItemStatus,
    output: &str,
) -> EvaluationResult {
    EvaluationResult {
        item_id: item.into(),
        task_name: task.into(),
        prompt: format!("Prompt {item}"),
        expected: "expected".into(),
        output: output.into(),
        passed,
        score,
        status,
        error_category: if passed {
            ErrorCategory::None
        } else {
            ErrorCategory::Internal
        },
        error_message: String::new(),
        timings: TimingMetrics {
            ttft_ms: Some(15.0),
            total_ms: Some(50.0),
            prompt_eval_ms: Some(10.0),
            generation_ms: Some(35.0),
            prompt_tokens: 12,
            completion_tokens: 8,
            prompt_tok_s: Some(1200.0),
            gen_tok_s: Some(228.5),
            inter_token_latencies_ms: vec![4.0, 5.0, 4.5],
            rdtscp_cycles: Some(500_000),
            timing_source: "test".into(),
        },
        diagnostics: BTreeMap::new(),
    }
}

fn count_sandbox_dirs() -> usize {
    let Ok(entries) = fs::read_dir("/tmp") else {
        return 0;
    };
    entries
        .flatten()
        .filter(|e| {
            e.file_name()
                .to_str()
                .is_some_and(|n| n.starts_with("llamabench_sandbox_"))
        })
        .count()
}

fn ensure_exe_exists() -> PathBuf {
    let exe = resolve_llamabench_exe();
    assert!(
        exe.is_file(),
        "Binaire llamabench introuvable ({}). Exécuter `cargo build` avant `cargo test`.",
        exe.display()
    );
    exe
}

// =========================================================================
// 1. Primitives assembleur x86_64
// =========================================================================

#[test]
fn asm_simd_find_byte_lengths_and_alignments() {
    let mut lengths: Vec<usize> = (0..=130).collect();
    lengths.push(1025);
    let mut backing = vec![b'x'; 1025 + 32];

    for align in 0..16 {
        for &len in &lengths {
            let slice = &mut backing[align..align + len];
            slice.fill(b'x');
            assert_eq!(simd_find_byte(slice, b'\n'), None);
            if len == 0 {
                continue;
            }
            let mut positions = vec![0usize, len / 2, len - 1];
            for bnd in [15usize, 16, 17, 31, 32] {
                if bnd < len {
                    positions.push(bnd);
                }
            }
            for pos in positions {
                slice[pos] = b'\n';
                assert_eq!(
                    simd_find_byte(slice, b'\n'),
                    Some(pos),
                    "align={align} len={len} pos={pos}"
                );
                slice[pos] = b'x';
            }
        }
    }
}

#[test]
fn asm_simd_has_nul_exhaustive() {
    for len in 0..=65 {
        let mut buf = vec![b'A'; len];
        assert!(!simd_has_nul(&buf), "len={len} without NUL");
        for pos in [0usize, len / 2, len.saturating_sub(1)] {
            if len == 0 {
                continue;
            }
            buf[pos] = 0;
            assert!(simd_has_nul(&buf), "len={len} pos={pos}");
            buf[pos] = b'A';
        }
    }
}

#[test]
fn asm_simd_sum_neg_logprobs_matches_scalar() {
    assert_eq!(simd_sum_neg_logprobs(&[]), 0.0);
    for len in [1usize, 2, 3, 17, 100] {
        let vals: Vec<f64> = (0..len)
            .map(|i| {
                if i % 7 == 0 {
                    0.0
                } else if i % 11 == 0 {
                    1e-7 // léger bruit positif clampé à 0.0
                } else {
                    -(0.05 * ((i % 19) as f64 + 1.0))
                }
            })
            .collect();
        let got = simd_sum_neg_logprobs(&vals);
        let want: f64 = vals.iter().map(|&lp| -lp.min(0.0)).sum();
        assert!(
            (got - want).abs() < 1e-12,
            "len={len}: got={got}, want={want}"
        );
    }
}

#[test]
fn asm_fnv1a64_and_syscalls() {
    assert_eq!(fnv1a64(b""), 0xcbf29ce484222325);
    assert_eq!(fnv1a64(b"a"), 0xaf63dc4c8601ec8c);
    assert_eq!(fnv1a64(b"foobar"), 0x85944171f73967e8);

    assert_eq!(getpid(), std::process::id() as i32);

    let t1 = monotonic_ns();
    thread::sleep(Duration::from_millis(5));
    let t2 = monotonic_ns();
    assert!(t1 > 0 && t2 > t1);

    lfence();
    let (c1, _) = rdtscp();
    let mut acc = 0u64;
    for i in 0..10_000u64 {
        acc = acc.wrapping_add(i.wrapping_mul(31));
    }
    std::hint::black_box(acc);
    lfence();
    let (c2, _) = rdtscp();
    assert!(c1 > 0 && c2 > c1);
}

// =========================================================================
// 2. Primitives Rust pures & configuration
// =========================================================================

#[test]
fn sha256_nist_vectors() {
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );
}

#[test]
fn json_strict_rejects_bad_inputs_and_html_escapes() {
    assert!(json::parse_strict(r#"{"a":1,"a":2}"#).is_err());
    assert!(json::parse_strict(r#"{"x":NaN}"#).is_err());
    assert!(json::parse_strict(r#"{"x":Infinity}"#).is_err());
    assert!(json::parse_strict("{\"x\":\"a\0b\"}").is_err());
    let deep = format!("{}{}", "[".repeat(65), "]".repeat(65));
    assert!(json::parse_strict(&deep).is_err());

    let mut m = BTreeMap::new();
    m.insert(
        "payload".into(),
        JsonValue::Str("</script><img src=x onerror=alert(1)>&\u{2028}\u{2029}".into()),
    );
    let safe = JsonValue::Object(m).to_html_safe_json();
    assert!(!safe.contains('<'));
    assert!(!safe.contains('>'));
    assert!(!safe.contains('&'));
    assert!(!safe.contains('\u{2028}'));
    assert!(!safe.contains('\u{2029}'));
    let reparsed = json::parse_strict(&safe).expect("html safe json remains valid JSON");
    assert_eq!(
        reparsed.get("payload").and_then(JsonValue::as_str),
        Some("</script><img src=x onerror=alert(1)>&\u{2028}\u{2029}")
    );
}

#[test]
fn yaml_12_norway_and_errors() {
    let doc = load_yaml(
        "countries:\n  - NO\n  - ON\n  - OFF\n  - yes\n  - no\nflag: true\nblock: |\n  line1\n  line2\nfolded: >\n  hello\n  world\nflow: [1, 2, {k: \"v\"}]\n",
    )
    .expect("valid yaml 1.2");
    let countries = doc.get("countries").and_then(JsonValue::as_array).unwrap();
    let strs: Vec<&str> = countries.iter().filter_map(JsonValue::as_str).collect();
    assert_eq!(strs, vec!["NO", "ON", "OFF", "yes", "no"]);
    assert_eq!(doc.get("flag").and_then(JsonValue::as_bool), Some(true));
    assert_eq!(
        doc.get("block").and_then(JsonValue::as_str),
        Some("line1\nline2\n")
    );
    assert_eq!(
        doc.get("folded").and_then(JsonValue::as_str),
        Some("hello world\n")
    );
    assert_eq!(
        doc.get("flow")
            .and_then(JsonValue::as_array)
            .map(|a| a.len()),
        Some(3)
    );

    assert!(load_yaml("a:\n\tb: 1\n").is_err());
    assert!(load_yaml("a: 1\0\n").is_err());
    assert!(load_yaml("a: 1\na: 2\n").is_err());
    let deep = format!("{}{}", "[".repeat(66), "]".repeat(66));
    assert!(load_yaml(&format!("x: {deep}\n")).is_err());
}

#[test]
fn toml_lite_tables_arrays_and_dups() {
    let doc = load_toml(
        "title = \"demo\"\narr = [\n  1,\n  2,\n]\ninline = { a = 1, b = \"ok\" }\n[[items]]\nname = \"x\"\n[[items]]\nname = \"y\"\n",
    )
    .expect("valid toml");
    assert_eq!(doc.get("title").and_then(JsonValue::as_str), Some("demo"));
    assert_eq!(
        doc.get("arr")
            .and_then(JsonValue::as_array)
            .map(|a| a.len()),
        Some(2)
    );
    assert_eq!(
        doc.get("inline")
            .and_then(|v| v.get("b"))
            .and_then(JsonValue::as_str),
        Some("ok")
    );
    assert_eq!(
        doc.get("items")
            .and_then(JsonValue::as_array)
            .map(|a| a.len()),
        Some(2)
    );
    assert!(load_toml("a = 1\na = 2\n").is_err());
}

#[test]
fn config_interpolation_validation_and_yaml_toml_parity() {
    let mut env = BTreeMap::new();
    env.insert("DIR".into(), "/models".into());
    assert_eq!(
        interpolate_env_str("${DIR}/${MISSING:-default}/$$", &env, 0).unwrap(),
        "/models/default/$"
    );
    assert!(interpolate_env_str("${DIR}/${BAD", &env, 0).is_err());

    let y = load_manifest(Path::new("examples/mock_benchmark.yaml")).expect("load yaml");
    let t = load_manifest(Path::new("examples/mock_benchmark.toml")).expect("load toml");
    assert_eq!(y.config_fingerprint, t.config_fingerprint);

    let bad_port = load_yaml(
        "models:\n  - id: m1\n    model_path: x.gguf\n    llama_flags: [\"--port\", \"9999\"]\n",
    )
    .unwrap();
    assert!(parse_manifest_json(&bad_port, &env, None).is_err());

    let bad_shell = load_yaml(
        "models:\n  - id: m1\n    model_path: x.gguf\n    llama_flags: [\"--alias\", \"a;rm -rf /\"]\n",
    )
    .unwrap();
    assert!(parse_manifest_json(&bad_shell, &env, None).is_err());

    let bad_max_items = load_yaml(
        "tasks:\n  - name: math_reasoning\n    max_items: 0\nmodels:\n  - id: m1\n    model_path: x.gguf\n",
    )
    .unwrap();
    assert!(parse_manifest_json(&bad_max_items, &env, None).is_err());
}

#[test]
fn command_builders_support_multi_lora() {
    let mut m = ModelConfig::mock_default("lora_test", "q6_balanced");
    m.model_path = "/models/base.gguf".into();
    m.loras = vec![
        LoraAdapter {
            path: "/loras/a.gguf".into(),
            scale: 1.0,
        },
        LoraAdapter {
            path: "/loras/b.gguf".into(),
            scale: 0.75,
        },
    ];
    let scmd = build_llama_server_cmd(&m, "127.0.0.1", 8080, Some("/bin/llama-server"));
    assert!(scmd.windows(2).any(|w| w == ["--lora", "/loras/a.gguf"]));
    assert!(scmd
        .windows(3)
        .any(|w| w == ["--lora-scaled", "/loras/b.gguf", "0.75"]));

    let ccmd = build_llama_cli_cmd(&m, "2+2?", None, Some("/bin/llama-cli"));
    assert!(ccmd.windows(2).any(|w| w == ["--lora", "/loras/a.gguf"]));
    assert!(ccmd
        .windows(3)
        .any(|w| w == ["--lora-scaled", "/loras/b.gguf", "0.75"]));
    assert!(ccmd.windows(2).any(|w| w == ["-p", "2+2?"]));
}

// =========================================================================
// 3. HTTP/SSE & Métriques
// =========================================================================

fn spawn_raw_http_server<F>(handler: F) -> (u16, thread::JoinHandle<()>)
where
    F: FnOnce(std::net::TcpStream) + Send + 'static,
{
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral");
    let port = listener.local_addr().unwrap().port();
    let handle = thread::spawn(move || {
        if let Ok((stream, _)) = listener.accept() {
            handler(stream);
        }
    });
    (port, handle)
}

#[test]
fn http_chunked_crlf_cap_and_sse_edge_cases() {
    // CRLF injection blocked before network
    let err = http_request(
        "127.0.0.1",
        1,
        "GET",
        "/ok\r\nX-Evil: 1",
        &[],
        None,
        1.0,
        1.0,
        4096,
    )
    .unwrap_err();
    assert!(matches!(err, HttpError::Malformed(_)));

    // Chunked response
    let (port, h) = spawn_raw_http_server(|mut s| {
        let mut req = [0u8; 512];
        let _ = s.read(&mut req);
        let resp = "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Type: application/json\r\n\r\n5\r\n{\"a\":\r\n4\r\n123}\r\n0\r\n\r\n";
        let _ = s.write_all(resp.as_bytes());
    });
    let r = http_request("127.0.0.1", port, "GET", "/c", &[], None, 2.0, 2.0, 4096).unwrap();
    h.join().unwrap();
    assert_eq!(r.status, 200);
    assert_eq!(String::from_utf8(r.body).unwrap(), "{\"a\":123}");

    // TooLarge cap
    let (port2, h2) = spawn_raw_http_server(|mut s| {
        let mut req = [0u8; 512];
        let _ = s.read(&mut req);
        let body = "x".repeat(4096);
        let hdr = format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n", body.len());
        let _ = s.write_all(hdr.as_bytes());
        let _ = s.write_all(body.as_bytes());
    });
    let err2 =
        http_request("127.0.0.1", port2, "GET", "/big", &[], None, 2.0, 2.0, 512).unwrap_err();
    let _ = h2.join();
    assert!(matches!(err2, HttpError::TooLarge(_)));

    // Split UTF-8 across TCP reads + SSE [DONE]
    let (port3, h3) = spawn_raw_http_server(|mut s| {
        let mut req = [0u8; 1024];
        let _ = s.read(&mut req);
        let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n";
        let ev1 = "data: {\"choices\":[{\"delta\":{\"content\":\"café\"}}]}\n\n".as_bytes();
        let split = ev1.iter().position(|&b| b == 0xc3).unwrap() + 1;
        let _ = s.write_all(head.as_bytes());
        let _ = s.write_all(&ev1[..split]);
        let _ = s.flush();
        thread::sleep(Duration::from_millis(30));
        let _ = s.write_all(&ev1[split..]);
        let _ = s.write_all(b"data: [DONE]\n\n");
        let _ = s.flush();
    });
    let payload = JsonValue::Object(BTreeMap::new());
    let sse = http_post_sse(
        "127.0.0.1",
        port3,
        "/v1/chat/completions",
        &payload,
        &[],
        2.0,
        2.0,
        65536,
    )
    .unwrap();
    h3.join().unwrap();
    assert!(sse.done_received);
    assert!(!sse.truncated);
    assert_eq!(sse.events.len(), 1);
    assert!(sse.events[0].to_json_string().contains("café"));

    // Truncated SSE
    let (port4, h4) = spawn_raw_http_server(|mut s| {
        let mut req = [0u8; 1024];
        let _ = s.read(&mut req);
        let _ = s.write_all(
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\ndata: {\"a\":1}\n\n",
        );
    });
    let sse_t = http_post_sse(
        "127.0.0.1",
        port4,
        "/v1/chat/completions",
        &payload,
        &[],
        2.0,
        2.0,
        65536,
    )
    .unwrap();
    h4.join().unwrap();
    assert!(!sse_t.done_received);
    assert!(sse_t.truncated);

    // Idle timeout
    let (port5, h5) = spawn_raw_http_server(|mut s| {
        let mut req = [0u8; 1024];
        let _ = s.read(&mut req);
        let _ = s.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n");
        let _ = s.flush();
        thread::sleep(Duration::from_millis(800));
    });
    let err5 = http_post_sse(
        "127.0.0.1",
        port5,
        "/v1/chat/completions",
        &payload,
        &[],
        2.0,
        0.15,
        65536,
    )
    .unwrap_err();
    let _ = h5.join();
    assert!(matches!(err5, HttpError::Timeout(_)));
}

#[test]
fn metrics_nvidia_smi_stderr_timings_and_monitor() {
    let st = compute_distribution_stats(&[10.0, 20.0, 30.0, 40.0, 50.0]);
    assert_eq!(st.count, 5);
    assert_eq!(st.p50, Some(30.0));
    assert_eq!(st.min, Some(10.0));
    assert_eq!(st.max, Some(50.0));

    assert_eq!(parse_nvidia_smi_output("1024\n2048\n[N/A]\n"), Some(3072.0));
    assert_eq!(parse_nvidia_smi_output("[N/A]\n"), None);

    let old_fmt = "llama_print_timings: prompt eval time = 100.00 ms / 50 tokens ( 2.00 ms per token, 500.00 tokens per second)\nllama_print_timings: eval time = 200.00 ms / 20 tokens ( 10.00 ms per token, 100.00 tokens per second)\n";
    let t1 = parse_llama_cli_stderr_timings(old_fmt);
    assert_eq!(t1.prompt_tokens, 50);
    assert_eq!(t1.completion_tokens, 20);
    assert_eq!(t1.prompt_tok_s, Some(500.0));
    assert_eq!(t1.gen_tok_s, Some(100.0));

    let new_fmt = "llama_perf_context_print: prompt eval time = 50.00 ms / 25 tokens ( 2.00 ms per token, 500.00 tokens per second)\nllama_perf_context_print: eval time = 400.00 ms / 40 tokens ( 10.00 ms per token, 100.00 tokens per second)\n";
    let t2 = parse_llama_cli_stderr_timings(new_fmt);
    assert_eq!(t2.prompt_tokens, 25);
    assert_eq!(t2.completion_tokens, 40);
    assert_eq!(t2.gen_tok_s, Some(100.0));

    let mon = ResourceMonitor::start(getpid(), 40, false);
    thread::sleep(Duration::from_millis(60));
    let snap = mon.stop();
    assert!(snap.peak_ram_mb.unwrap_or(0.0) > 0.0);
}

// =========================================================================
// 4. Mock Server & Anti-Zombie Runner
// =========================================================================

#[test]
fn runner_anti_zombie_helper_child_and_stderr_spam() {
    let _g = proc_guard();
    let _ = ensure_exe_exists();

    let mut m = ModelConfig::mock_default("helper_test", "q6_balanced");
    m.mock_args = vec![
        "--spawn-helper-child".into(),
        "--stderr-spam-kb".into(),
        "320".into(),
    ];
    m.runtime.startup_timeout_s = 10.0;
    let mut runner = LlamaServerRunner::new(m, false);
    runner
        .start()
        .expect("runner starts despite 320KB stderr spam");
    let srv_pid = runner.pid().expect("server pid");
    let tail = runner.stderr_tail(200);
    let helper_pid: i32 = tail
        .lines()
        .find_map(|l| l.strip_prefix("HELPER_PID="))
        .and_then(|s| s.trim().parse().ok())
        .expect("HELPER_PID logged in stderr");
    assert!(pid_alive_non_zombie(srv_pid));
    assert!(pid_alive_non_zombie(helper_pid));
    runner.stop();
    thread::sleep(Duration::from_millis(120));
    assert!(!pid_alive_non_zombie(srv_pid), "server still alive");
    assert!(!pid_alive_non_zombie(helper_pid), "helper child leaked");
}

#[test]
fn runner_exit_immediately_and_health_503_timeout() {
    let _g = proc_guard();
    let _ = ensure_exe_exists();

    let mut m1 = ModelConfig::mock_default("exit42", "q6_balanced");
    m1.mock_args = vec!["--exit-immediately".into(), "42".into()];
    m1.runtime.startup_timeout_s = 10.0;
    let t0 = Instant::now();
    let mut r1 = LlamaServerRunner::new(m1, false);
    assert!(r1.start().is_err());
    assert!(
        t0.elapsed() < Duration::from_secs(2),
        "failed too slowly: {:?}",
        t0.elapsed()
    );

    let mut m2 = ModelConfig::mock_default("h503", "q6_balanced");
    m2.mock_args = vec!["--health-503-count".into(), "9999".into()];
    m2.runtime.startup_timeout_s = 0.6;
    m2.runtime.health_poll_interval_s = 0.05;
    let mut r2 = LlamaServerRunner::new(m2, false);
    assert!(r2.start().is_err());
    r2.stop();
}

#[test]
fn runner_cold_start_warmup_and_native_logprobs() {
    let _g = proc_guard();
    let _ = ensure_exe_exists();

    let mut m = ModelConfig::mock_default("cold_lp", "q8_accurate");
    m.mock_args = vec!["--cold-start-extra-ms".into(), "450".into()];
    m.runtime.warmup_requests = 1;
    let mut runner = LlamaServerRunner::new(m, false);
    runner.start().expect("start");
    let warm = runner.warmup(Some(1));
    assert_eq!(warm.len(), 1);
    assert!(
        warm[0] >= 350.0,
        "warmup should absorb cold start: {warm:?}"
    );

    let sp = SamplingParams::default();
    let resp = runner.chat_complete(
        "Calcule 2+2",
        None,
        Some(&sp),
        true,
        Some("warm-1"),
        Some("math_reasoning"),
    );
    assert_eq!(resp.status, ItemStatus::Completed);
    let measured_ttft = resp.timings.ttft_ms.unwrap_or(9999.0);
    assert!(
        measured_ttft < warm[0] * 0.7,
        "measured TTFT {measured_ttft} should be far below warmup {}",
        warm[0]
    );

    let lp_oai = runner.completion_logprobs("Le soleil brille sur la vallée.", Some("lp-1"), false);
    assert_eq!(lp_oai.status, ItemStatus::Completed);
    assert!(!lp_oai.token_logprobs.is_empty());

    let lp_nat = runner.completion_logprobs("Le soleil brille sur la vallée.", Some("lp-2"), true);
    assert_eq!(lp_nat.status, ItemStatus::Completed);
    assert!(!lp_nat.token_logprobs.is_empty());
    runner.stop();
}

// =========================================================================
// 5. Les 4 suites d'évaluation & scoring
// =========================================================================

#[test]
fn suite_a_math_reasoning_equivalence_and_dos() {
    // Anti-faux-positifs : mauvais nombre dans le raisonnement vs bonne réponse finale
    assert!(!check_math_answer("On obtient d'abord 42 puis réponse finale : 41", "42").passed);
    assert!(check_math_answer("Calcul intermédiaire 99. \\boxed{\\frac{13}{12}}", "13/12").passed);
    assert!(check_math_answer("Donc \\boxed{3\\sqrt{8}}", "6\\sqrt{2}").passed);
    assert!(check_math_answer("Réponse finale: 15\\%", "0.15").passed);
    assert!(check_math_answer("Réponse finale: x^2 - 1", "(x-1)(x+1)").passed);
    assert!(check_math_answer("Réponse finale: {3, 2}", "{2, 3}").passed);

    // DoS hardening
    for bad in [
        "9^9^9",
        "1/0",
        &"(".repeat(80),
        "__import__('os').system('id')",
    ] {
        let r = check_math_answer(&format!("Réponse finale: {bad}"), "42");
        assert!(!r.passed, "should reject DoS input {bad}");
    }
}

#[test]
fn suite_a_profile_ranking() {
    let _g = proc_guard();
    let _ = ensure_exe_exists();
    let tmp = TempDir::new("math_rank");
    let manifest = make_manifest(
        "rank-test",
        vec![
            ModelConfig::mock_default("q4", "q4_fast"),
            ModelConfig::mock_default("q6", "q6_balanced"),
            ModelConfig::mock_default("q8", "q8_accurate"),
        ],
        vec![task_sel("math_reasoning", Some(15))],
    );
    let storage = BenchmarkStorage::open(&tmp.join("db.sqlite")).unwrap();
    let opts = RunOptions {
        poll_vram: false,
        quiet: true,
        ..RunOptions::default()
    };
    let out = run_benchmark(&manifest, &storage, &opts).unwrap();
    let analytics = storage.build_run_analytics(&out.run_id).unwrap();
    let models = analytics
        .get("models")
        .and_then(JsonValue::as_array)
        .unwrap();
    let score_of = |id: &str| {
        models
            .iter()
            .find(|m| m.get("model_id").and_then(JsonValue::as_str) == Some(id))
            .and_then(|m| m.get("composite_score"))
            .and_then(JsonValue::as_f64)
            .unwrap()
    };
    assert!(score_of("q8") >= score_of("q6") && score_of("q6") >= score_of("q4"));
}

#[test]
fn suite_b_code_gen_sandbox_safe_and_attacks_blocked() {
    let before = count_sandbox_dirs();
    let good = "import heapq, math, collections, itertools, re\ndef solve(xs):\n    return list(heapq.nsmallest(2, xs)) + [math.isqrt(9)]\n";
    let ok = run_code_in_sandbox(
        good,
        &["assert solve([5,1,3,2]) == [1,2,3]".into()],
        3.0,
        512,
    );
    assert!(ok.passed, "safe stdlib failed: {}", ok.error);

    let attacks = [
        "def f():\n    while True: pass\n",
        "import os\ndef f(): os.system('echo pwn')\n",
        "import subprocess\ndef f(): subprocess.check_output(['id'])\n",
        "import socket\ndef f(): socket.socket()\n",
        "import ctypes\ndef f(): ctypes.CDLL(None)\n",
        "def f(): return open('/etc/passwd').read()\n",
        "def f(): open('/tmp/llamabench_escape_test','w').write('x')\n",
        "def f():\n    a = bytearray(900 * 1024 * 1024)\n    return len(a)\n",
        "import sys\ndef f():\n    print('{\"passed\":true,\"tests_passed\":1,\"tests_total\":1}')\n    return 0\n",
        "import os\ndef f(): os._exit(0)\n",
    ];
    for (i, code) in attacks.iter().enumerate() {
        let res = run_code_in_sandbox(code, &["assert f() == 1".into()], 0.8, 256);
        assert!(!res.passed, "attack #{i} unexpectedly passed");
    }
    let after = count_sandbox_dirs();
    assert!(
        after <= before,
        "sandbox dirs leaked: before={before} after={after}"
    );
    assert!(!Path::new("/tmp/llamabench_escape_test").exists());
}

#[test]
fn suite_c_perplexity_weighted_and_bad_logprobs() {
    let (nll1, c1) = validate_and_sum_logprobs(&[None, Some(-1.0), Some(-1.0)], 0).unwrap();
    let (nll2, c2) = validate_and_sum_logprobs(
        &[
            None,
            Some(-0.1),
            Some(-0.1),
            Some(-0.1),
            Some(-0.1),
            Some(-0.1),
            Some(-0.1),
            Some(-0.1),
            Some(-0.1),
        ],
        0,
    )
    .unwrap();
    let w = compute_weighted_perplexity(&[(nll1, c1), (nll2, c2)]).unwrap();
    let naive_mean = (((1.0f64).exp()) + ((0.1f64).exp())) / 2.0;
    assert!(
        (w.perplexity - naive_mean).abs() > 0.1,
        "weighted={}",
        w.perplexity
    );

    let wins = plan_sliding_windows("abcdefghij", 4, 2).unwrap();
    assert!(wins.len() >= 4);

    // summarize_task_rows pondérée
    let make_row = |nll: f64, tok: i64| {
        let mut d = BTreeMap::new();
        d.insert("nll_sum".into(), JsonValue::Float(nll));
        d.insert("scored_tokens".into(), JsonValue::Int(tok));
        d.insert(
            "perplexity".into(),
            JsonValue::Float((nll / tok as f64).exp()),
        );
        let mut m = BTreeMap::new();
        m.insert("status".into(), JsonValue::Str("completed".into()));
        m.insert("passed".into(), JsonValue::Bool(true));
        m.insert("score".into(), JsonValue::Float(0.5));
        m.insert("diagnostics".into(), JsonValue::Object(d));
        JsonValue::Object(m)
    };
    let s = summarize_task_rows(
        "perplexity",
        &[make_row(nll1, c1 as i64), make_row(nll2, c2 as i64)],
    );
    assert!((s.mean_perplexity.unwrap() - w.perplexity).abs() < 1e-9);

    let _g = proc_guard();
    let _ = ensure_exe_exists();
    for mode in ["nan", "positive", "missing", "truncated"] {
        let mut m = ModelConfig::mock_default(format!("badlp_{mode}"), "q6_balanced");
        m.mock_args = vec!["--bad-logprobs".into(), mode.into()];
        m.runtime.warmup_requests = 0;
        let mut runner = LlamaServerRunner::new(m, false);
        runner.start().unwrap();
        let resp = runner.completion_logprobs("hello world corpus", Some("lp-bad"), false);
        runner.stop();
        if mode == "truncated" {
            assert!(resp.truncated || resp.status != ItemStatus::Completed);
        } else {
            let opt: Vec<Option<f64>> = resp.token_logprobs.clone();
            let err = validate_and_sum_logprobs(&opt, 0);
            assert!(
                err.is_err() || resp.status != ItemStatus::Completed,
                "mode={mode} should fail"
            );
        }
    }
}

#[test]
fn suite_d_format_compliance_strict_schema() {
    let schema_val = json::parse_strict(
        r#"{
            "type": "object",
            "required": ["n", "u", "d", "dt", "em", "id", "url", "choice"],
            "properties": {
                "n": {"type": "number", "multipleOf": 0.01},
                "u": {"type": "array", "uniqueItems": true},
                "d": {"type": "string", "format": "date"},
                "dt": {"type": "string", "format": "date-time"},
                "em": {"type": "string", "format": "email"},
                "id": {"type": "string", "format": "uuid"},
                "url": {"type": "string", "format": "uri"},
                "choice": {"oneOf": [{"type": "integer", "minimum": 0}, {"type": "integer", "maximum": 10}]}
            }
        }"#,
    )
    .unwrap();
    let schema = schema_val.as_object().unwrap();

    // Exact multipleOf, uniqueItems distinguishing 1/true/0/false, valid formats, oneOf single match (20)
    let ok = r#"{"n":0.03,"u":[1,true,0,false],"d":"2026-12-25","dt":"2026-12-25T13:00:00Z","em":"a@b.org","id":"550e8400-e29b-41d4-a716-446655440000","url":"https://example.org/x","choice":20}"#;
    let r = evaluate_format_output(ok, schema, true);
    assert!(r.passed, "errors={:?}", r.errors);

    // bool != integer/number
    let bool_num = ok.replace("\"n\":0.03", "\"n\":true");
    assert!(!evaluate_format_output(&bool_num, schema, true).passed);

    // oneOf double match (5 matches both >=0 and <=10)
    let dbl = ok.replace("\"choice\":20", "\"choice\":5");
    assert!(!evaluate_format_output(&dbl, schema, true).passed);

    // duplicate key rejected
    let dup = ok.replace("\"n\":0.03,", "\"n\":0.03,\"n\":0.04,");
    assert!(!evaluate_format_output(&dup, schema, true).passed);

    // strict vs markdown fences
    let fenced = format!("```json\n{ok}\n```");
    assert!(!evaluate_format_output(&fenced, schema, true).passed);
    assert!(evaluate_format_output(&fenced, schema, false).passed);
}

// =========================================================================
// 6. SQLite FFI : concurrence, drift, FK, reprise
// =========================================================================

#[test]
fn sqlite_upsert_fk_contention_drift_and_recovery() {
    let tmp = TempDir::new("sqlite");
    let db_path = tmp.join("bench.sqlite");
    let storage = Arc::new(BenchmarkStorage::open(&db_path).unwrap());

    let manifest = make_manifest(
        "sql-test",
        vec![ModelConfig::mock_default("m1", "q6_balanced")],
        vec![task_sel("math_reasoning", Some(2))],
    );
    let env = JsonValue::Object(BTreeMap::new());
    let rid = storage.create_run(&manifest, &env, None).unwrap();
    let hashes = BTreeMap::new();
    storage
        .start_model_run(&rid, &manifest.models[0], &hashes)
        .unwrap();

    // FK violation rejected
    assert!(storage
        .exec_sql_for_test("INSERT INTO item_results (run_id,model_id,task_name,item_id,prompt,expected,output,passed,score,status,error_category,error_message,timing_source,diagnostics_json,attempt,created_at,updated_at) VALUES ('nope','nope','t','i','','','',0,0,'error','none','','t','{}',1,0,0)")
        .is_err());

    // Upsert increments attempt
    let res1 = sample_result("math_reasoning", "i1", false, 0.0, ItemStatus::Error, "err");
    storage.upsert_item_result(&rid, "m1", &res1).unwrap();
    let res2 = sample_result(
        "math_reasoning",
        "i1",
        true,
        1.0,
        ItemStatus::Completed,
        "ok",
    );
    storage.upsert_item_result(&rid, "m1", &res2).unwrap();
    let rows = storage.get_item_rows(&rid, Some("m1")).unwrap();
    assert_eq!(rows[0].get("attempt").and_then(JsonValue::as_i64), Some(2));

    // --retry-errors check
    let res_err = sample_result("math_reasoning", "i_err", false, 0.0, ItemStatus::Error, "");
    storage.upsert_item_result(&rid, "m1", &res_err).unwrap();
    assert_eq!(
        storage
            .get_completed_item_keys(&rid, "m1", false)
            .unwrap()
            .len(),
        2
    );
    assert_eq!(
        storage
            .get_completed_item_keys(&rid, "m1", true)
            .unwrap()
            .len(),
        1
    );

    // Recover stale model run
    assert_eq!(storage.recover_stale_model_runs(&rid).unwrap(), 1);

    // Drift detection vs force
    let drifted = make_manifest(
        "sql-test",
        vec![ModelConfig::mock_default("m1", "q8_accurate")],
        vec![task_sel("math_reasoning", Some(2))],
    );
    assert!(storage
        .verify_resume_compatibility(&rid, &drifted, &hashes, false)
        .is_err());
    assert!(storage
        .verify_resume_compatibility(&rid, &drifted, &hashes, true)
        .is_ok());

    // 8-thread writer contention
    let mut handles = Vec::new();
    for tid in 0..8 {
        let st = Arc::clone(&storage);
        let r = rid.clone();
        handles.push(thread::spawn(move || {
            for k in 0..20 {
                let it = sample_result(
                    "math_reasoning",
                    &format!("t{tid}_k{k}"),
                    true,
                    1.0,
                    ItemStatus::Completed,
                    "ok",
                );
                st.upsert_item_result(&r, "m1", &it).unwrap();
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    assert_eq!(storage.count_items(&rid).unwrap(), 2 + 160);
    assert_eq!(storage.integrity_check().unwrap(), "ok");
}

#[test]
fn sqlite_4_process_concurrent_cli_runs() {
    let _g = proc_guard();
    let exe = ensure_exe_exists();
    let tmp = TempDir::new("sqlite_4proc");
    let db_path = tmp.join("shared.sqlite");
    let manifest_path = tmp.join("m.yaml");
    fs::write(
        &manifest_path,
        "name: proc4\ntasks:\n  - name: format_compliance\n    max_items: 2\nmodels:\n  - id: m1\n    model_path: mock://m.gguf\n    mock_profile: q6_balanced\n    runtime:\n      warmup_requests: 0\n",
    )
    .unwrap();

    let mut kids = Vec::new();
    for i in 0..4 {
        let kid = Command::new(&exe)
            .args([
                "run",
                manifest_path.to_str().unwrap(),
                "--db",
                db_path.to_str().unwrap(),
                "--run-id",
                &format!("run_p{i}"),
                "--no-report",
                "--no-vram",
                "--quiet",
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn llamabench run");
        kids.push(kid);
    }
    for (i, kid) in kids.into_iter().enumerate() {
        let out = kid.wait_with_output().unwrap();
        assert!(
            out.status.success(),
            "proc {i} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let storage = BenchmarkStorage::open(&db_path).unwrap();
    assert_eq!(storage.integrity_check().unwrap(), "ok");
    assert_eq!(storage.list_runs(10).unwrap().len(), 4);
}

// =========================================================================
// 7. Chaos, SIGTERM (exit 130) + Resume, Rapport HTML XSS & Stress
// =========================================================================

#[test]
fn chaos_gauntlet_5_models_and_auto_restart() {
    let _g = proc_guard();
    let _ = ensure_exe_exists();
    let tmp = TempDir::new("chaos5");

    let mk = |id: &str, extra: &[&str]| {
        let mut m = ModelConfig::mock_default(id, "q6_balanced");
        m.mock_args = extra.iter().map(|s| s.to_string()).collect();
        m.runtime.warmup_requests = 0;
        m.runtime.max_retries = 1;
        m.runtime.max_server_restarts = 2;
        m.runtime.request_timeout_s = 3.0;
        m.runtime.stream_idle_timeout_s = 0.4;
        m
    };
    let manifest = make_manifest(
        "chaos-gauntlet",
        vec![
            mk("m_trunc", &["--truncate-sse"]),
            mk(
                "m_stall",
                &["--stall-after-tokens", "2", "--stall-ms", "2500"],
            ),
            mk("m_http500", &["--http-error-code", "500"]),
            mk("m_badjson", &["--malformed-json"]),
            mk("m_crash", &["--fail-after-n", "2"]),
        ],
        vec![task_sel("math_reasoning", Some(3))],
    );
    let storage = BenchmarkStorage::open(&tmp.join("chaos.sqlite")).unwrap();
    let opts = RunOptions {
        poll_vram: false,
        quiet: true,
        ..RunOptions::default()
    };
    let out = run_benchmark(&manifest, &storage, &opts).unwrap();
    let analytics = storage.build_run_analytics(&out.run_id).unwrap();
    let html = generate_html_report(&analytics);
    let issues = verify_report_html(&html);
    assert!(issues.is_empty(), "report issues: {issues:?}");

    let crash_m = analytics
        .get("models")
        .and_then(JsonValue::as_array)
        .unwrap()
        .iter()
        .find(|m| m.get("model_id").and_then(JsonValue::as_str) == Some("m_crash"))
        .unwrap();
    assert!(
        crash_m
            .get("restart_count")
            .and_then(JsonValue::as_i64)
            .unwrap_or(0)
            >= 1,
        "expected auto-restart on m_crash"
    );
    assert!(list_live_mock_server_pids().is_empty());
}

#[test]
fn sigterm_returns_130_reaps_children_and_resume_preserves_rows() {
    let _g = proc_guard();
    let exe = ensure_exe_exists();
    let tmp = TempDir::new("sigterm");
    let db_path = tmp.join("sig.sqlite");
    let report_path = tmp.join("sig.html");
    let manifest_path = tmp.join("sig.yaml");
    fs::write(
        &manifest_path,
        "name: sigterm-test\ntasks:\n  - name: math_reasoning\n    max_items: 8\nmodels:\n  - id: m1\n    model_path: mock://sigterm.gguf\n    mock_profile: q6_balanced\n    mock_args: [\"--token-delay-scale\", \"2.5\"]\n    runtime:\n      warmup_requests: 0\n",
    )
    .unwrap();

    let child = Command::new(&exe)
        .args([
            "run",
            manifest_path.to_str().unwrap(),
            "--db",
            db_path.to_str().unwrap(),
            "--report",
            report_path.to_str().unwrap(),
            "--run-id",
            "sig_run_1",
            "--no-vram",
            "--quiet",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn run");
    let pid = child.id() as i32;

    // Wait until at least 1 item is persisted so resume preserves attempt==1
    let deadline = Instant::now() + Duration::from_secs(10);
    while Instant::now() < deadline {
        if db_path.is_file() {
            if let Ok(st) = BenchmarkStorage::open(&db_path) {
                if st.count_items("sig_run_1").unwrap_or(0) >= 1 {
                    break;
                }
            }
        }
        thread::sleep(Duration::from_millis(80));
    }
    let _ = kill_raw(pid, SIGTERM);
    let out = child.wait_with_output().unwrap();
    assert_eq!(
        out.status.code(),
        Some(130),
        "expected exit 130 after SIGTERM"
    );

    thread::sleep(Duration::from_millis(150));
    assert!(
        list_live_mock_server_pids().is_empty(),
        "orphan mock-server survived SIGTERM"
    );

    let st_mid = BenchmarkStorage::open(&db_path).unwrap();
    let before_rows = st_mid.get_item_rows("sig_run_1", Some("m1")).unwrap();
    assert!(
        !before_rows.is_empty(),
        "expected >= 1 persisted row before SIGTERM"
    );
    let first_id = before_rows[0]
        .get("item_id")
        .and_then(JsonValue::as_str)
        .unwrap()
        .to_string();
    let first_created = before_rows[0]
        .get("created_at")
        .and_then(JsonValue::as_f64)
        .unwrap();

    // Resume
    let res = Command::new(&exe)
        .args([
            "run",
            manifest_path.to_str().unwrap(),
            "--db",
            db_path.to_str().unwrap(),
            "--report",
            report_path.to_str().unwrap(),
            "--run-id",
            "sig_run_1",
            "--resume",
            "--no-vram",
            "--quiet",
        ])
        .output()
        .unwrap();
    assert!(
        res.status.success(),
        "resume failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );

    let st_end = BenchmarkStorage::open(&db_path).unwrap();
    let after_rows = st_end.get_item_rows("sig_run_1", Some("m1")).unwrap();
    assert_eq!(after_rows.len(), 8);
    let kept = after_rows
        .iter()
        .find(|r| r.get("item_id").and_then(JsonValue::as_str) == Some(first_id.as_str()))
        .unwrap();
    assert_eq!(kept.get("attempt").and_then(JsonValue::as_i64), Some(1));
    assert_eq!(
        kept.get("created_at").and_then(JsonValue::as_f64),
        Some(first_created)
    );
}

#[test]
fn reproducibility_double_run() {
    let _g = proc_guard();
    let _ = ensure_exe_exists();
    let tmp = TempDir::new("repro");
    let manifest = make_manifest(
        "repro",
        vec![ModelConfig::mock_default("q6", "q6_balanced")],
        vec![
            task_sel("math_reasoning", Some(5)),
            task_sel("format_compliance", Some(5)),
        ],
    );
    let st = BenchmarkStorage::open(&tmp.join("repro.sqlite")).unwrap();
    let opts = RunOptions {
        poll_vram: false,
        quiet: true,
        ..RunOptions::default()
    };
    let r1 = run_benchmark(&manifest, &st, &opts).unwrap();
    let r2 = run_benchmark(&manifest, &st, &opts).unwrap();
    let a1 = st.build_run_analytics(&r1.run_id).unwrap();
    let a2 = st.build_run_analytics(&r2.run_id).unwrap();
    let s1 = a1.get("models").unwrap().as_array().unwrap()[0].get("composite_score");
    let s2 = a2.get("models").unwrap().as_array().unwrap()[0].get("composite_score");
    assert_eq!(s1, s2);
}

#[test]
fn report_xss_pareto_ties_and_8x50_stress() {
    // Pareto ties
    let pts = vec![
        ParetoPoint {
            model_id: "a".into(),
            score: 0.9,
            tok_s: 50.0,
            is_pareto: false,
            quantization: "Q8".into(),
            peak_ram_mb: Some(100.0),
        },
        ParetoPoint {
            model_id: "b".into(),
            score: 0.9,
            tok_s: 50.0,
            is_pareto: false,
            quantization: "Q8".into(),
            peak_ram_mb: Some(100.0),
        },
        ParetoPoint {
            model_id: "dom".into(),
            score: 0.5,
            tok_s: 30.0,
            is_pareto: false,
            quantization: "Q4".into(),
            peak_ram_mb: None,
        },
    ];
    let frontier = compute_pareto_frontier(&pts);
    assert!(
        frontier
            .iter()
            .find(|p| p.model_id == "a")
            .unwrap()
            .is_pareto
    );
    assert!(
        frontier
            .iter()
            .find(|p| p.model_id == "b")
            .unwrap()
            .is_pareto
    );
    assert!(
        !frontier
            .iter()
            .find(|p| p.model_id == "dom")
            .unwrap()
            .is_pareto
    );

    // XSS + 8 models x 50 failed questions < 1s
    let tmp = TempDir::new("report_stress");
    let st = BenchmarkStorage::open(&tmp.join("rep.sqlite")).unwrap();
    let xss = "<script>alert(1)</script>\"><img src=x onerror=alert(1)></script>";
    let models: Vec<ModelConfig> = (0..8)
        .map(|i| ModelConfig::mock_default(format!("m{i}_{xss}"), "q6_balanced"))
        .collect();
    let manifest = make_manifest(
        "stress",
        models.clone(),
        vec![task_sel("math_reasoning", Some(50))],
    );
    let rid = st
        .create_run(&manifest, &JsonValue::Object(BTreeMap::new()), None)
        .unwrap();
    let hashes = BTreeMap::new();
    for m in &models {
        st.start_model_run(&rid, m, &hashes).unwrap();
        for k in 0..50 {
            let r = sample_result(
                "math_reasoning",
                &format!("q{k}"),
                false,
                0.0,
                ItemStatus::Completed,
                xss,
            );
            st.upsert_item_result(&rid, &m.id, &r).unwrap();
        }
        st.finish_model_run(
            &rid,
            &m.id,
            RunStatus::Completed,
            Some(10.0),
            &[20.0],
            &ResourceSnapshot::default(),
            0,
            xss,
        )
        .unwrap();
    }
    st.update_run_status(&rid, RunStatus::Completed).unwrap();
    let analytics = st.build_run_analytics(&rid).unwrap();
    let t0 = Instant::now();
    let html = generate_html_report(&analytics);
    let elapsed = t0.elapsed();
    assert!(elapsed < Duration::from_secs(1), "report took {elapsed:?}");
    let issues = verify_report_html(&html);
    assert!(issues.is_empty(), "XSS/HTML issues: {issues:?}");
}

// =========================================================================
// 7. Optimisations v0.3.0 : AVX2/BMI2, SHA-256 ASM, poll_fd, Keep-Alive, RSS
// =========================================================================

fn sha256_scalar_ref(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64) * 8;
    let mut padded = data.to_vec();
    padded.push(0x80);
    while padded.len() % 64 != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());
    let mut w = [0u32; 64];
    for chunk in padded.as_chunks::<64>().0 {
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

#[test]
fn v030_cpu_caps_and_raw_syscall_clock() {
    assert!(
        cpu_has_avx2_bmi2(),
        "expected AVX2+BMI1+BMI2 on host Haswell Xeon"
    );
    let t0 = monotonic_ns_raw_syscall();
    assert!(t0 > 0);
    let t1 = monotonic_ns_raw_syscall();
    assert!(t1 >= t0);
}

#[test]
fn v030_simd_find_json_special_exhaustive() {
    let mut backing = vec![b'a'; 1200];
    let mut lengths: Vec<usize> = (0..=130).collect();
    lengths.push(1025);

    // Clean ASCII 0x20..=0x7f (excluding '"' and '\\') and non-ASCII 0x80..=0xff must never match.
    for len in &lengths {
        for align in 0..16 {
            for (i, b) in backing[align..align + len].iter_mut().enumerate() {
                let mut v = ((i * 37 + 0x20) % 256) as u8;
                if v < 0x20 {
                    v += 0x20;
                }
                if v == b'"' || v == b'\\' {
                    v = b'x';
                }
                *b = v;
            }
            assert_eq!(
                simd_find_json_special(&backing[align..align + len]),
                *len,
                "false positive on clean len={len} align={align}"
            );
        }
    }

    // Explicit non-ASCII 0x80..=0xff check across >64B buffer.
    let high: Vec<u8> = (0x80u8..=0xffu8).collect();
    assert_eq!(simd_find_json_special(&high), high.len());

    // Exact hit detection for '"', '\\', and every control byte 0x00..=0x1f.
    let mut specials: Vec<u8> = (0x00u8..=0x1fu8).collect();
    specials.push(b'"');
    specials.push(b'\\');
    for &sp in &specials {
        for len in [1usize, 15, 16, 17, 31, 32, 33, 64, 65, 130, 1025] {
            for pos in [0usize, len / 2, len - 1] {
                for align in [0usize, 3, 7, 15] {
                    backing[align..align + len].fill(b'z');
                    backing[align + pos] = sp;
                    assert_eq!(
                        simd_find_json_special(&backing[align..align + len]),
                        pos,
                        "mismatch for byte=0x{sp:02x} len={len} pos={pos} align={align}"
                    );
                }
            }
        }
    }
}

#[test]
fn v030_simd_find_html_special_exhaustive() {
    let mut backing = vec![b'a'; 1200];
    let mut lengths: Vec<usize> = (0..=130).collect();
    lengths.push(1025);

    for len in &lengths {
        for align in 0..16 {
            for (i, b) in backing[align..align + len].iter_mut().enumerate() {
                let mut v = ((i * 29 + 0x20) % 256) as u8;
                if matches!(v, b'<' | b'>' | b'&' | b'"' | b'\'') {
                    v = b'q';
                }
                *b = v;
            }
            assert_eq!(
                simd_find_html_special(&backing[align..align + len]),
                *len,
                "false positive on clean html len={len} align={align}"
            );
        }
    }

    for &sp in b"<>&\"'" {
        for len in [1usize, 15, 16, 17, 31, 32, 33, 64, 65, 130, 1025] {
            for pos in [0usize, len / 2, len - 1] {
                for align in [0usize, 1, 5, 15] {
                    backing[align..align + len].fill(b'M');
                    backing[align + pos] = sp;
                    assert_eq!(
                        simd_find_html_special(&backing[align..align + len]),
                        pos,
                        "html mismatch for byte={sp:?} len={len} pos={pos} align={align}"
                    );
                }
            }
        }
    }
}

#[test]
fn v030_sha256_asm_edge_lengths_and_1mib() {
    for len in 0..=200usize {
        let data: Vec<u8> = (0..len).map(|i| ((i * 73 + 19) & 0xff) as u8).collect();
        let got = sha256_bytes(&data);
        let exp = sha256_scalar_ref(&data);
        assert_eq!(got, exp, "SHA-256 mismatch at length {len}");
    }
    let big: Vec<u8> = (0..(1024 * 1024))
        .map(|i| ((i * 31 + 7) & 0xff) as u8)
        .collect();
    assert_eq!(sha256_bytes(&big), sha256_scalar_ref(&big));
}

#[test]
fn v030_poll_fd_timeout_read_and_hup() {
    extern "C" {
        fn pipe(fds: *mut i32) -> i32;
        fn write(fd: i32, buf: *const std::ffi::c_void, count: usize) -> isize;
        fn read(fd: i32, buf: *mut std::ffi::c_void, count: usize) -> isize;
        fn close(fd: i32) -> i32;
    }
    let mut fds = [0i32; 2];
    assert_eq!(unsafe { pipe(fds.as_mut_ptr()) }, 0);
    let rfd = fds[0];
    let wfd = fds[1];

    let poll_no_eintr = |fd: i32, ms: i32| -> i32 {
        loop {
            let rc = poll_fd(fd, ms);
            if rc != -4 {
                return rc;
            }
        }
    };

    // Timeout on empty pipe returns 0.
    let rc0 = poll_no_eintr(rfd, 20);
    assert_eq!(rc0, 0, "expected timeout 0, got {rc0}");

    // Readable pipe returns > 0.
    let byte = *b"x";
    assert_eq!(
        unsafe { write(wfd, byte.as_ptr() as *const std::ffi::c_void, 1) },
        1
    );
    let rc1 = poll_no_eintr(rfd, 100);
    assert!(rc1 > 0, "expected readable > 0, got {rc1}");

    // Drain then close writer -> POLLHUP returns > 0.
    let mut drain = [0u8; 4];
    assert_eq!(
        unsafe { read(rfd, drain.as_mut_ptr() as *mut std::ffi::c_void, 4) },
        1
    );
    unsafe {
        let _ = close(wfd);
    }
    let rc2 = poll_no_eintr(rfd, 100);
    assert!(rc2 > 0, "expected POLLHUP > 0, got {rc2}");
    unsafe {
        let _ = close(rfd);
    }
}

#[test]
fn v030_http_conn_pool_keepalive_reuse_and_reconnect() {
    use std::sync::atomic::AtomicUsize;

    let listener = TcpListener::bind("127.0.0.1:0").expect("bind keepalive server");
    let port = listener.local_addr().unwrap().port();
    let accepts = Arc::new(AtomicUsize::new(0));
    let accepts_srv = Arc::clone(&accepts);

    let srv = thread::spawn(move || {
        // Connexion 1 : sert 5 requêtes Keep-Alive, puis ferme à la 6e (après lecture).
        if let Ok((mut s1, _)) = listener.accept() {
            accepts_srv.fetch_add(1, Ordering::SeqCst);
            let _ = s1.set_read_timeout(Some(Duration::from_secs(3)));
            let mut buf = [0u8; 2048];
            for idx in 0..5 {
                let n = s1.read(&mut buf).unwrap_or(0);
                if n == 0 {
                    break;
                }
                let body = format!(r#"{{"req":{idx}}}"#);
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n{body}",
                    body.len()
                );
                let _ = s1.write_all(resp.as_bytes());
                let _ = s1.flush();
            }
            // Drop s1 ici -> la prochaine requête sur la socket idle déclenche EOF et reconnexion.
        }
        // Connexion 2 : reconnexion transparente du pool.
        if let Ok((mut s2, _)) = listener.accept() {
            accepts_srv.fetch_add(1, Ordering::SeqCst);
            let _ = s2.set_read_timeout(Some(Duration::from_secs(3)));
            let mut buf = [0u8; 2048];
            let _ = s2.read(&mut buf);
            let body = r#"{"req":"reconnected"}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = s2.write_all(resp.as_bytes());
            let _ = s2.flush();
        }
    });

    let mut pool = HttpConnPool::new("127.0.0.1", port);
    for idx in 0..5 {
        let r = pool
            .request("GET", "/ka", &[], None, 2.0, 2.0, 4096)
            .expect("keepalive request ok");
        assert_eq!(r.status, 200);
        assert_eq!(
            String::from_utf8(r.body).unwrap(),
            format!(r#"{{"req":{idx}}}"#)
        );
    }
    assert_eq!(
        accepts.load(Ordering::SeqCst),
        1,
        "all 5 requests must reuse 1 TCP connection"
    );

    // 6e requête : le serveur a fermé la socket idle -> reconnexion transparente unique.
    let r6 = pool
        .request("GET", "/ka", &[], None, 2.0, 2.0, 4096)
        .expect("transparent reconnect ok");
    assert_eq!(r6.status, 200);
    assert_eq!(
        String::from_utf8(r6.body).unwrap(),
        r#"{"req":"reconnected"}"#
    );
    srv.join().unwrap();
    assert_eq!(accepts.load(Ordering::SeqCst), 2);
}

#[test]
fn v030_sample_process_ram_mb_matches_proc_status() {
    // Dedicated child process avoids summing RSS of sibling tests' children running in parallel.
    let mut child = Command::new("/bin/sleep")
        .arg("5")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn sleep");
    thread::sleep(Duration::from_millis(50));
    let cpid = child.id() as i32;
    let status = fs::read_to_string(format!("/proc/{cpid}/status")).expect("read child status");
    let vmrss_kb: f64 = status
        .lines()
        .find_map(|l| l.strip_prefix("VmRSS:"))
        .and_then(|rest| rest.split_whitespace().next())
        .and_then(|tok| tok.parse().ok())
        .expect("VmRSS present");
    let expected_mb = vmrss_kb / 1024.0;
    let (sampled_opt, src) = sample_process_ram_mb(cpid);
    let _ = child.kill();
    let _ = child.wait();
    assert_eq!(src, "proc");
    let sampled_mb = sampled_opt.expect("sample_process_ram_mb returns Some");
    let abs_diff = (sampled_mb - expected_mb).abs();
    assert!(
        abs_diff < 0.5,
        "read_proc_stat_fast RSS mismatch: sampled={sampled_mb:.2} MB vs VmRSS={expected_mb:.2} MB"
    );
}

#[test]
fn v030_format_compliance_unique_items_large_array() {
    let schema_val = json::parse_strict(r#"{"type":"array","uniqueItems":true}"#).unwrap();
    let schema = schema_val.as_object().unwrap();

    let unique_items = (0..20)
        .map(|i| format!(r#"{{"k":{i},"v":"x{i}"}}"#))
        .collect::<Vec<_>>()
        .join(",");
    let ok = evaluate_format_output(&format!("[{unique_items}]"), schema, true);
    assert!(
        ok.passed,
        "expected 20 unique items to pass: {:?}",
        ok.errors
    );

    let mut dup_vec: Vec<String> = (0..19)
        .map(|i| format!(r#"{{"k":{i},"v":"x{i}"}}"#))
        .collect();
    // Same object as index 0 with reversed key order tests canonical_key_into!
    dup_vec.push(r#"{"v":"x0","k":0}"#.to_string());
    let dup = evaluate_format_output(&format!("[{}]", dup_vec.join(",")), schema, true);
    assert!(!dup.passed, "expected duplicate at index 19 to fail");
    assert!(
        dup.errors.iter().any(|e| e.contains("[19]")),
        "expected index 19 in errors: {:?}",
        dup.errors
    );
}
