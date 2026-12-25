//! Micro- et macro-benchmarks de performance pour `llamabench` (v0.2.0 -> v0.3.0).
//! Lancer avec : `cargo test --release --test perf_bench -- --ignored --nocapture`

use llamabench::http_client::{http_post_sse, http_request};
use llamabench::json::{self, JsonValue};
use llamabench::metrics::sample_process_ram_mb;
use llamabench::report::generate_html_report;
use llamabench::report_charts::escape_xml;
use llamabench::runner::LlamaServerRunner;
use llamabench::sha256::sha256_bytes;
use llamabench::storage::BenchmarkStorage;
use llamabench::sys_asm::{
    fnv1a64, getpid, monotonic_ns, rdtscp, simd_find_byte, simd_has_nul, simd_sum_neg_logprobs,
};
use llamabench::tasks::code_gen::run_code_in_sandbox;
use llamabench::tasks::format_compliance::evaluate_format_output;
use llamabench::tasks::math_reasoning::check_math_answer;
use llamabench::types::{
    BenchmarkManifest, ErrorCategory, EvaluationResult, ItemStatus, ModelConfig, ResourceSnapshot,
    RunStatus, TaskSelection, TimingMetrics,
};
use std::collections::BTreeMap;
use std::fs;
use std::hint::black_box;
use std::path::PathBuf;
use std::time::Instant;

fn make_realistic_json() -> String {
    let mut items = Vec::with_capacity(24);
    for i in 0..24 {
        items.push(format!(
            r#"{{"id":"item-{i:03}","task":"math_reasoning","score":{:.4},"passed":{},"ttft_ms":{:.2},"tokens":[1,2,3,4,5,6,7,8],"text":"Le resultat intermediaire est x^2 + 2x + 1 = 0 pour l'essai #{i} avec une description assez longue sans caractere special."}}"#,
            (i as f64) / 24.0,
            if i % 2 == 0 { "true" } else { "false" },
            12.34 + i as f64 * 0.75
        ));
    }
    format!(
        r#"{{"run_id":"perf-01","status":"completed","items":[{}]}}"#,
        items.join(",")
    )
}

fn sample_eval_result(item: &str, out: &str) -> EvaluationResult {
    EvaluationResult {
        item_id: item.into(),
        task_name: "math_reasoning".into(),
        prompt: "Calcule l'integrale et donne \\boxed{...}".into(),
        expected: "42".into(),
        output: out.into(),
        passed: false,
        score: 0.25,
        status: ItemStatus::Completed,
        error_category: ErrorCategory::None,
        error_message: String::new(),
        timings: TimingMetrics {
            ttft_ms: Some(15.2),
            total_ms: Some(48.7),
            prompt_eval_ms: Some(9.1),
            generation_ms: Some(33.5),
            prompt_tokens: 24,
            completion_tokens: 16,
            prompt_tok_s: Some(2637.0),
            gen_tok_s: Some(477.6),
            inter_token_latencies_ms: vec![2.1, 2.0, 2.2, 1.9],
            rdtscp_cycles: Some(123_456),
            timing_source: "perf".into(),
        },
        diagnostics: BTreeMap::new(),
    }
}

#[test]
#[ignore]
fn perf_suite_all() {
    println!("=== LLAMABENCH PERF SUITE ===");
    let (tsc0, _) = rdtscp();

    // 1. simd_find_byte (64 KiB, match at end, 20,000 iters)
    let mut buf64 = vec![b'a'; 65536];
    buf64[65535] = b'\n';
    black_box(simd_find_byte(&buf64, b'\n'));
    let t = Instant::now();
    let iters = 20_000usize;
    for _ in 0..iters {
        black_box(simd_find_byte(black_box(&buf64), b'\n'));
    }
    let dt = t.elapsed().as_secs_f64();
    println!(
        "simd_find_byte_64k:      {:>8.2} GB/s ({:.2} ms)",
        (buf64.len() as f64 * iters as f64) / dt / 1e9,
        dt * 1e3
    );

    // 2. simd_has_nul (64 KiB, no NUL, 20,000 iters)
    buf64[65535] = b'z';
    black_box(simd_has_nul(&buf64));
    let t = Instant::now();
    for _ in 0..iters {
        black_box(simd_has_nul(black_box(&buf64)));
    }
    let dt = t.elapsed().as_secs_f64();
    println!(
        "simd_has_nul_64k:        {:>8.2} GB/s ({:.2} ms)",
        (buf64.len() as f64 * iters as f64) / dt / 1e9,
        dt * 1e3
    );

    // 3. simd_sum_neg_logprobs (4,096 f64 = 32 KiB, 20,000 iters)
    let lps: Vec<f64> = (0..4096)
        .map(|i| -((i % 100) as f64 * 0.03 + 0.01))
        .collect();
    black_box(simd_sum_neg_logprobs(&lps));
    let t = Instant::now();
    for _ in 0..iters {
        black_box(simd_sum_neg_logprobs(black_box(&lps)));
    }
    let dt = t.elapsed().as_secs_f64();
    println!(
        "simd_sum_neg_logprobs:   {:>8.2} GB/s ({:.2} ms)",
        ((lps.len() * 8) as f64 * iters as f64) / dt / 1e9,
        dt * 1e3
    );

    // 4. fnv1a64 (4 KiB, 50,000 iters)
    let buf4k = vec![0x5Au8; 4096];
    let fnv_iters = 50_000usize;
    black_box(fnv1a64(&buf4k));
    let t = Instant::now();
    for _ in 0..fnv_iters {
        black_box(fnv1a64(black_box(&buf4k)));
    }
    let dt = t.elapsed().as_secs_f64();
    println!(
        "fnv1a64_4k:              {:>8.2} GB/s ({:.2} ms)",
        (buf4k.len() as f64 * fnv_iters as f64) / dt / 1e9,
        dt * 1e3
    );

    // 5. sha256_bytes (64 KiB, 4,000 iters)
    let sha_iters = 4_000usize;
    black_box(sha256_bytes(&buf64));
    let t = Instant::now();
    for _ in 0..sha_iters {
        black_box(sha256_bytes(black_box(&buf64)));
    }
    let dt = t.elapsed().as_secs_f64();
    println!(
        "sha256_64k:              {:>8.2} MB/s ({:.2} ms)",
        (buf64.len() as f64 * sha_iters as f64) / dt / 1e6,
        dt * 1e3
    );

    // 6. json::parse_strict (~8 KiB, 2,000 iters)
    let json_text = make_realistic_json();
    let j_iters = 2_000usize;
    let parsed = json::parse_strict(&json_text).expect("valid json");
    let t = Instant::now();
    for _ in 0..j_iters {
        black_box(json::parse_strict(black_box(&json_text)).unwrap());
    }
    let dt = t.elapsed().as_secs_f64();
    println!(
        "json_parse_strict:       {:>8.2} MB/s ({:.2} ms, len={})",
        (json_text.len() as f64 * j_iters as f64) / dt / 1e6,
        dt * 1e3,
        json_text.len()
    );

    // 7. json::to_json_string (4,000 iters)
    let js_iters = 4_000usize;
    let ser = parsed.to_json_string();
    let t = Instant::now();
    for _ in 0..js_iters {
        black_box(black_box(&parsed).to_json_string());
    }
    let dt = t.elapsed().as_secs_f64();
    println!(
        "json_to_string:          {:>8.2} MB/s ({:.2} ms, len={})",
        (ser.len() as f64 * js_iters as f64) / dt / 1e6,
        dt * 1e3,
        ser.len()
    );

    // 8. escape_xml (4 KiB with ~2% specials, 20,000 iters)
    let mut xml_in = String::with_capacity(4096);
    for i in 0..64 {
        if i % 2 == 0 {
            xml_in.push_str("abcdefghijklmnopqrstuvwxyz0123456789abcdefghijklmnopqrstuvwxyz<");
        } else {
            xml_in.push_str("abcdefghijklmnopqrstuvwxyz0123456789abcdefghijklmnopqrstuvwxyz&");
        }
    }
    let x_iters = 20_000usize;
    black_box(escape_xml(&xml_in));
    let t = Instant::now();
    for _ in 0..x_iters {
        black_box(escape_xml(black_box(&xml_in)));
    }
    let dt = t.elapsed().as_secs_f64();
    println!(
        "escape_xml_4k:           {:>8.2} MB/s ({:.2} ms)",
        (xml_in.len() as f64 * x_iters as f64) / dt / 1e6,
        dt * 1e3
    );

    // 9. SQLite 200 upserts + build_run_analytics + 10. generate_html_report (8x50)
    let db_path = PathBuf::from(format!("/tmp/llamabench_perf_{}.sqlite", getpid()));
    let _ = fs::remove_file(&db_path);
    let _ = fs::remove_file(format!("{}-wal", db_path.display()));
    let _ = fs::remove_file(format!("{}-shm", db_path.display()));
    let st = BenchmarkStorage::open(&db_path).expect("open db");
    let models: Vec<ModelConfig> = (0..8)
        .map(|i| ModelConfig::mock_default(format!("model_{i}"), "q6_balanced"))
        .collect();
    let manifest = BenchmarkManifest {
        name: "perf".into(),
        models: models.clone(),
        tasks: vec![TaskSelection {
            name: "math_reasoning".into(),
            dataset_path: None,
            max_items: Some(50),
            strict_format: true,
        }],
        db_path: db_path.display().to_string(),
        report_path: "/tmp/perf.html".into(),
        config_fingerprint: "abc".into(),
        source_path: None,
    };
    let rid = st
        .create_run(&manifest, &JsonValue::Object(BTreeMap::new()), None)
        .unwrap();
    let hashes = BTreeMap::new();
    let t_up = Instant::now();
    for (mi, m) in models.iter().enumerate() {
        st.start_model_run(&rid, m, &hashes).unwrap();
        let n = if mi == 0 { 200 } else { 50 };
        for k in 0..50.min(n) {
            let r = sample_eval_result(
                &format!("q{k}"),
                "Reponse finale candidate\nligne 2 avec x < y & z > 0\nligne 3",
            );
            st.upsert_item_result(&rid, &m.id, &r).unwrap();
        }
        if mi == 0 {
            for k in 50..200 {
                let r = sample_eval_result(&format!("q_extra_{k}"), "ok");
                st.upsert_item_result(&rid, &m.id, &r).unwrap();
            }
        }
        st.finish_model_run(
            &rid,
            &m.id,
            RunStatus::Completed,
            Some(10.0),
            &[15.0],
            &ResourceSnapshot::default(),
            0,
            "",
        )
        .unwrap();
    }
    let dt_up = t_up.elapsed().as_secs_f64() * 1e3;
    // Measure focused 200 upserts + analytics separately
    let db_up = PathBuf::from(format!("/tmp/llamabench_perf_up_{}.sqlite", getpid()));
    let _ = fs::remove_file(&db_up);
    let st2 = BenchmarkStorage::open(&db_up).unwrap();
    let m1 = ModelConfig::mock_default("m0", "q6_balanced");
    let man2 = BenchmarkManifest {
        name: "up".into(),
        models: vec![m1.clone()],
        tasks: vec![],
        db_path: db_up.display().to_string(),
        report_path: "/tmp/p.html".into(),
        config_fingerprint: "abc".into(),
        source_path: None,
    };
    let rid2 = st2
        .create_run(&man2, &JsonValue::Object(BTreeMap::new()), None)
        .unwrap();
    st2.start_model_run(&rid2, &m1, &hashes).unwrap();
    let sample_r = sample_eval_result("item_0", "Reponse test");
    let t2 = Instant::now();
    for k in 0..200 {
        let mut r = sample_r.clone();
        r.item_id = format!("item_{k}");
        st2.upsert_item_result(&rid2, "m0", &r).unwrap();
    }
    let dt_200 = t2.elapsed().as_secs_f64() * 1e3;
    let t_an = Instant::now();
    let analytics = st.build_run_analytics(&rid).unwrap();
    let dt_an = t_an.elapsed().as_secs_f64() * 1e3;
    println!(
        "sqlite_200_upserts:      {:>8.2} ms (setup_all={dt_up:.2} ms)",
        dt_200
    );
    println!("sqlite_build_analytics:  {:>8.2} ms", dt_an);

    let r_iters = 10usize;
    black_box(generate_html_report(&analytics));
    let t = Instant::now();
    for _ in 0..r_iters {
        black_box(generate_html_report(black_box(&analytics)));
    }
    let dt_rep = t.elapsed().as_secs_f64() * 1e3 / r_iters as f64;
    println!("report_html_8x50:        {:>8.2} ms/report", dt_rep);

    drop(st);
    drop(st2);
    for p in [&db_path, &db_up] {
        let _ = fs::remove_file(p);
        let _ = fs::remove_file(format!("{}-wal", p.display()));
        let _ = fs::remove_file(format!("{}-shm", p.display()));
    }

    // 11. metrics::sample_process_ram_mb (200 iters)
    let pid = getpid();
    black_box(sample_process_ram_mb(pid));
    let m_iters = 200usize;
    let t = Instant::now();
    for _ in 0..m_iters {
        black_box(sample_process_ram_mb(pid));
    }
    let dt_ram = t.elapsed().as_secs_f64() * 1e6 / m_iters as f64;
    println!("sample_process_ram_mb:   {:>8.2} us/sample", dt_ram);

    // 12. tasks::code_gen::run_code_in_sandbox (8 valid Python runs)
    let tests = vec!["assert add(2, 3) == 5".to_string()];
    let t = Instant::now();
    for _ in 0..8 {
        let res = run_code_in_sandbox("def add(a, b):\n    return a + b\n", &tests, 3.0, 512);
        assert!(res.passed, "sandbox fail: {}", res.error);
    }
    let dt_sb = t.elapsed().as_secs_f64() * 1e3 / 8.0;
    println!("code_gen_sandbox_run:    {:>8.2} ms/run", dt_sb);

    // 13. tasks::format_compliance::evaluate_format_output (2,000 iters)
    let schema_val = json::parse_strict(
        r#"{
            "type": "object",
            "required": ["n", "u", "d", "em"],
            "properties": {
                "n": {"type": "number", "multipleOf": 0.01},
                "u": {"type": "array", "uniqueItems": true},
                "d": {"type": "string", "format": "date"},
                "em": {"type": "string", "format": "email"}
            }
        }"#,
    )
    .unwrap();
    let schema = schema_val.as_object().unwrap();
    let fmt_out = r#"{"n":0.03,"u":[1,true,0,false,"a","b","c"],"d":"2026-12-25","em":"a@b.org"}"#;
    let f_iters = 2_000usize;
    assert!(evaluate_format_output(fmt_out, schema, true).passed);
    let t = Instant::now();
    for _ in 0..f_iters {
        black_box(evaluate_format_output(black_box(fmt_out), schema, true));
    }
    let dt_fmt = t.elapsed().as_secs_f64() * 1e6 / f_iters as f64;
    println!("format_compliance_eval:  {:>8.2} us/eval", dt_fmt);

    // 14. tasks::math_reasoning::check_math_answer (5,000 iters)
    let math_iters = 5_000usize;
    assert!(check_math_answer("Calcul... \\boxed{\\frac{13}{12}}", "13/12").passed);
    let t = Instant::now();
    for _ in 0..math_iters {
        black_box(check_math_answer(
            black_box("Calcul... \\boxed{\\frac{13}{12}}"),
            "13/12",
        ));
    }
    let dt_math = t.elapsed().as_secs_f64() * 1e6 / math_iters as f64;
    println!("math_reasoning_check:    {:>8.2} us/eval", dt_math);

    // 15. http_client against live mock-server
    let mut mc = ModelConfig::mock_default("http_perf", "q4_fast");
    mc.mock_args = vec![
        "--token-delay-scale".into(),
        "0.01".into(),
        "--cold-start-extra-ms".into(),
        "0".into(),
    ];
    mc.runtime.warmup_requests = 0;
    let mut srv = LlamaServerRunner::new(mc, false);
    srv.start().expect("start mock-server");
    let host = srv.host.clone();
    let port = srv.port;
    let mut chat_map = BTreeMap::new();
    let mut msg = BTreeMap::new();
    msg.insert("role".into(), JsonValue::Str("user".into()));
    msg.insert("content".into(), JsonValue::Str("Reply with OK.".into()));
    chat_map.insert(
        "messages".into(),
        JsonValue::Array(vec![JsonValue::Object(msg)]),
    );
    chat_map.insert("stream".into(), JsonValue::Bool(false));
    let chat_nonstream = JsonValue::Object(chat_map.clone());
    chat_map.insert("stream".into(), JsonValue::Bool(true));
    let chat_sse = JsonValue::Object(chat_map);

    let t_http = Instant::now();
    for _ in 0..40 {
        let r = http_request(&host, port, "GET", "/health", &[], None, 5.0, 5.0, 65536).unwrap();
        assert_eq!(r.status, 200);
    }
    let dt_health = t_http.elapsed().as_secs_f64() * 1e3;

    let t_ns = Instant::now();
    for _ in 0..20 {
        let r = http_request(
            &host,
            port,
            "POST",
            "/v1/chat/completions",
            &[],
            Some(&chat_nonstream),
            5.0,
            5.0,
            65536,
        )
        .unwrap();
        assert_eq!(r.status, 200);
    }
    let dt_ns = t_ns.elapsed().as_secs_f64() * 1e3;

    let t_sse = Instant::now();
    for _ in 0..20 {
        let r = http_post_sse(
            &host,
            port,
            "/v1/chat/completions",
            &chat_sse,
            &[],
            5.0,
            5.0,
            65536,
        )
        .unwrap();
        assert_eq!(r.status, 200);
    }
    let dt_sse = t_sse.elapsed().as_secs_f64() * 1e3;
    let mut pool = llamabench::http_client::HttpConnPool::new(&host, port);
    let t_ph = Instant::now();
    for _ in 0..40 {
        let r = pool
            .request("GET", "/health", &[], None, 5.0, 5.0, 65536)
            .unwrap();
        assert_eq!(r.status, 200);
    }
    let dt_pool_health = t_ph.elapsed().as_secs_f64() * 1e3;

    let t_pns = Instant::now();
    for _ in 0..20 {
        let r = pool
            .request(
                "POST",
                "/v1/chat/completions",
                &[],
                Some(&chat_nonstream),
                5.0,
                5.0,
                65536,
            )
            .unwrap();
        assert_eq!(r.status, 200);
    }
    let dt_pool_ns = t_pns.elapsed().as_secs_f64() * 1e3;
    srv.stop();
    println!(
        "http_40_health:          {:>8.2} ms ({:.1} us/req)",
        dt_health,
        dt_health * 1e3 / 40.0
    );
    println!(
        "http_20_nonstream_chat:  {:>8.2} ms ({:.1} us/req)",
        dt_ns,
        dt_ns * 1e3 / 20.0
    );
    println!(
        "http_20_sse_chat:        {:>8.2} ms ({:.1} us/req)",
        dt_sse,
        dt_sse * 1e3 / 20.0
    );
    println!(
        "http_pool_40_health:     {:>8.2} ms ({:.1} us/req)",
        dt_pool_health,
        dt_pool_health * 1e3 / 40.0
    );
    println!(
        "http_pool_20_nonstream:  {:>8.2} ms ({:.1} us/req)",
        dt_pool_ns,
        dt_pool_ns * 1e3 / 20.0
    );

    // 16. monotonic_ns (200,000 iters)
    let ck_iters = 200_000usize;
    black_box(monotonic_ns());
    let t = Instant::now();
    for _ in 0..ck_iters {
        black_box(monotonic_ns());
    }
    let dt_ck = t.elapsed().as_secs_f64() * 1e9 / ck_iters as f64;
    println!("monotonic_ns:            {:>8.2} ns/call", dt_ck);

    // 17. Binary size
    let bin_bytes = fs::metadata("target/release/llamabench")
        .map(|m| m.len())
        .unwrap_or(0);
    let (tsc1, _) = rdtscp();
    println!("release_binary_bytes:    {:>8} bytes", bin_bytes);
    println!("total_tsc_cycles:        {}", tsc1.wrapping_sub(tsc0));
}
