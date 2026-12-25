//! Suite B : génération de code Python exécuté dans un sous-processus isolé durci par syscalls ASM x86_64
//! (`setsid`, `PR_SET_PDEATHSIG`, `setrlimit`, `kill(-pgid, SIGKILL)`) + pipe FD dédié avec nonce 128-bit + audit hook.

use crate::json::{self, JsonValue};
use crate::sha256::random_hex_16;
use crate::sys_asm::{
    close_fd, create_pipe, kill_pgid, monotonic_ns, poll_fd, read_fd_into_bounded, set_inheritable,
    set_nonblocking, set_pdeathsig, setrlimit, setsid, RLIMIT_AS, RLIMIT_CPU, RLIMIT_FSIZE,
    RLIMIT_NOFILE, SIGKILL,
};
use crate::types::{
    ErrorCategory, EvaluationResult, InferenceRunner, ItemStatus, SamplingParams, TaskItem,
};
use std::collections::BTreeMap;
use std::fs;
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

const MAX_CONCURRENT_SANDBOXES: usize = 4;

struct SandboxSem {
    active: Mutex<usize>,
    cv: Condvar,
}

static SANDBOX_SEM: OnceLock<SandboxSem> = OnceLock::new();
static SANDBOX_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

struct SandboxPermit;

impl SandboxPermit {
    fn acquire() -> Self {
        let sem = SANDBOX_SEM.get_or_init(|| SandboxSem {
            active: Mutex::new(0),
            cv: Condvar::new(),
        });
        let mut g = sem.active.lock().unwrap_or_else(|e| e.into_inner());
        while *g >= MAX_CONCURRENT_SANDBOXES {
            g = sem.cv.wait(g).unwrap_or_else(|e| e.into_inner());
        }
        *g += 1;
        Self
    }
}

impl Drop for SandboxPermit {
    fn drop(&mut self) {
        if let Some(sem) = SANDBOX_SEM.get() {
            let mut g = sem.active.lock().unwrap_or_else(|e| e.into_inner());
            *g = g.saturating_sub(1);
            sem.cv.notify_one();
        }
    }
}

const HARNESS_SOURCE: &str = r#"
import builtins
import io
import json
import os
import sys
import time
import traceback

_BLOCKED_MODULES = frozenset({
    "subprocess", "socket", "ctypes", "urllib", "http", "ftplib", "smtplib",
    "multiprocessing", "signal", "pty", "shutil", "webbrowser", "asyncio",
    "ssl", "xmlrpc", "importlib",
})

_BLOCKED_EVENTS = (
    "subprocess.Popen", "os.system", "os.fork", "os.forkpty", "os.posix_spawn",
    "os.exec", "os.spawn", "os.remove", "os.unlink", "os.rename", "os.rmdir",
    "os.mkdir", "os.chmod", "os.chown", "os.kill", "socket.", "ctypes.dlopen",
    "ctypes.dlsym", "shutil.", "urllib.", "http.client.",
)

def _run():
    fd_num = int(sys.argv[1])
    nonce = sys.argv[2]
    sandbox_dir = os.path.realpath(sys.argv[3])
    payload_path = sys.argv[4]

    verdict_stream = os.fdopen(fd_num, "wb", closefd=True)
    sys.argv[:] = ["<sandbox>"]

    with open(payload_path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    code_src = payload["code"]
    tests = payload["tests"]

    _orig_import = builtins.__import__
    _active = False

    def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
        if _active:
            root = name.split(".", 1)[0]
            if root in _BLOCKED_MODULES:
                raise PermissionError(f"Import interdit en sandbox: {root}")
        return _orig_import(name, globals, locals, fromlist, level)

    def _audit(event, args):
        if not _active:
            return
        for prefix in _BLOCKED_EVENTS:
            if event == prefix or (prefix.endswith(".") and event.startswith(prefix)):
                raise PermissionError(f"Action interdite en sandbox: {event}")
        if event == "open" and args:
            target = args[0]
            mode = args[1] if len(args) > 1 else "r"
            if isinstance(target, int):
                raise PermissionError("Ouverture par FD entier interdite en sandbox")
            mode_s = str(mode)
            if any(flag in mode_s for flag in ("w", "a", "x", "+")):
                raise PermissionError("Écriture disque interdite en sandbox")
            try:
                real = os.path.realpath(os.fsdecode(target))
            except Exception:
                raise PermissionError("Chemin open() invalide en sandbox")
            if not (real == sandbox_dir or real.startswith(sandbox_dir + os.sep)):
                raise PermissionError(f"Lecture hors sandbox interdite: {real}")

    def _send(obj):
        obj["_nonce"] = nonce
        raw = json.dumps(obj, ensure_ascii=True).encode("utf-8")
        if len(raw) > 65536:
            obj["details"] = obj.get("details", [])[:5]
            obj["error"] = str(obj.get("error", ""))[:1000]
            raw = json.dumps(obj, ensure_ascii=True).encode("utf-8")
        verdict_stream.write(raw)
        verdict_stream.flush()
        verdict_stream.close()

    try:
        compiled_code = compile(code_src, "<candidate>", "exec")
    except SyntaxError as exc:
        _send({
            "passed": False, "tests_passed": 0, "tests_total": len(tests),
            "termination_reason": "syntax_error",
            "error": f"SyntaxError ligne {exc.lineno}: {exc.msg}"[:500],
            "details": [], "execution_ms": 0.0,
        })
        return

    compiled_tests = [compile(t_src, f"<test_{i}>", "exec") for i, t_src in enumerate(tests)]

    for _mod in (
        "bisect", "collections", "copy", "dataclasses", "decimal", "enum",
        "fractions", "functools", "heapq", "itertools", "math", "operator",
        "re", "statistics", "string", "typing",
    ):
        try:
            _orig_import(_mod)
        except Exception:
            pass

    sys.stdout = io.StringIO()
    sys.stderr = io.StringIO()
    builtins.__import__ = _safe_import
    sys.addaudithook(_audit)
    _active = True

    t0 = time.monotonic_ns()
    base_ns = {"__name__": "__sandbox__"}
    try:
        exec(compiled_code, base_ns, base_ns)
    except MemoryError:
        _active = False
        _send({
            "passed": False, "tests_passed": 0, "tests_total": len(tests),
            "termination_reason": "memory_error",
            "error": "MemoryError lors du chargement du code candidat",
            "details": [], "execution_ms": (time.monotonic_ns() - t0) / 1_000_000.0,
        })
        return
    except BaseException as exc:
        _active = False
        tb = traceback.format_exc(limit=4)
        _send({
            "passed": False, "tests_passed": 0, "tests_total": len(tests),
            "termination_reason": "import_or_exec_error",
            "error": f"{type(exc).__name__}: {exc}"[:400] + "\n" + tb[-400:],
            "details": [], "execution_ms": (time.monotonic_ns() - t0) / 1_000_000.0,
        })
        return

    tests_passed = 0
    details = []
    for idx, c_test in enumerate(compiled_tests):
        test_ns = dict(base_ns)
        try:
            exec(c_test, test_ns, test_ns)
            tests_passed += 1
            details.append({"index": idx, "passed": True, "error": ""})
        except MemoryError:
            details.append({"index": idx, "passed": False, "error": "MemoryError"})
            break
        except BaseException as exc:
            details.append({"index": idx, "passed": False, "error": f"{type(exc).__name__}: {exc}"[:300]})

    _active = False
    elapsed_ms = (time.monotonic_ns() - t0) / 1_000_000.0
    reason = "ok" if tests_passed == len(tests) else "assertion_failed"
    _send({
        "passed": tests_passed == len(tests) and len(tests) > 0,
        "tests_passed": tests_passed,
        "tests_total": len(tests),
        "termination_reason": reason,
        "error": "" if reason == "ok" else (details[-1]["error"] if details else "failed"),
        "details": details,
        "execution_ms": elapsed_ms,
    })

if __name__ == "__main__":
    _run()
"#;

#[derive(Debug, Clone)]
pub struct SandboxResult {
    pub passed: bool,
    pub tests_passed: usize,
    pub tests_total: usize,
    pub termination_reason: String,
    pub error: String,
    pub details: Vec<JsonValue>,
    pub execution_ms: f64,
}

pub fn extract_python_code(text: &str, entry_point: Option<&str>) -> String {
    if text.trim().is_empty() {
        return String::new();
    }
    let mut blocks: Vec<String> = Vec::new();
    let mut pos = 0usize;
    while let Some(rel) = text[pos..].find("```") {
        let fence_start = pos + rel;
        let after = fence_start + 3;
        let Some(nl_rel) = text[after..].find('\n') else {
            break;
        };
        let lang = text[after..after + nl_rel].trim().to_ascii_lowercase();
        let body_start = after + nl_rel + 1;
        if let Some(end_rel) = text[body_start..].find("```") {
            if matches!(lang.as_str(), "" | "python" | "py" | "python3") {
                blocks.push(text[body_start..body_start + end_rel].trim().to_string());
            }
            pos = body_start + end_rel + 3;
        } else {
            // Balise tronquée (EOF avant ``` fermant).
            if matches!(lang.as_str(), "" | "python" | "py" | "python3") {
                blocks.push(text[body_start..].trim().to_string());
            }
            break;
        }
    }
    if !blocks.is_empty() {
        if let Some(ep) = entry_point {
            for b in blocks.iter().rev() {
                if b.contains(&format!("def {ep}")) || b.contains(&format!("class {ep}")) {
                    return b.clone();
                }
            }
        }
        for b in blocks.iter().rev() {
            if b.contains("def ") || b.contains("class ") {
                return b.clone();
            }
        }
        return blocks.last().cloned().unwrap_or_default();
    }
    text.trim().to_string()
}

fn make_sandbox_dir() -> Result<PathBuf, String> {
    let seq = SANDBOX_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let pid = crate::sys_asm::getpid();
    let path = PathBuf::from(format!(
        "/tmp/llamabench_sandbox_{pid}_{seq}_{}",
        random_hex_16()
    ));
    fs::create_dir_all(&path).map_err(|e| format!("Création sandbox impossible: {e}"))?;
    Ok(path)
}

pub fn run_code_in_sandbox(
    code: &str,
    tests: &[String],
    timeout_s: f64,
    memory_limit_mb: u32,
) -> SandboxResult {
    if tests.is_empty() {
        return SandboxResult {
            passed: false,
            tests_passed: 0,
            tests_total: 0,
            termination_reason: "no_tests".into(),
            error: "Aucun test unitaire défini".into(),
            details: Vec::new(),
            execution_ms: 0.0,
        };
    }
    if code.trim().is_empty() {
        return SandboxResult {
            passed: false,
            tests_passed: 0,
            tests_total: tests.len(),
            termination_reason: "empty_code".into(),
            error: "Code Python vide".into(),
            details: Vec::new(),
            execution_ms: 0.0,
        };
    }

    // Garde sérialisée légère pour éviter une explosion d'usage FD/RAM sous fort parallélisme de tests.
    let _permit = SandboxPermit::acquire();
    let tmpdir = match make_sandbox_dir() {
        Ok(p) => p,
        Err(e) => {
            return SandboxResult {
                passed: false,
                tests_passed: 0,
                tests_total: tests.len(),
                termination_reason: "sandbox_init_error".into(),
                error: e,
                details: Vec::new(),
                execution_ms: 0.0,
            };
        }
    };

    let res = run_code_inner(&tmpdir, code, tests, timeout_s, memory_limit_mb);
    let _ = fs::remove_dir_all(&tmpdir);
    res
}

fn run_code_inner(
    tmpdir: &std::path::Path,
    code: &str,
    tests: &[String],
    timeout_s: f64,
    memory_limit_mb: u32,
) -> SandboxResult {
    let harness_path = tmpdir.join("_harness.py");
    let payload_path = tmpdir.join("_payload.json");
    if fs::write(&harness_path, HARNESS_SOURCE).is_err() {
        return SandboxResult {
            passed: false,
            tests_passed: 0,
            tests_total: tests.len(),
            termination_reason: "io_error".into(),
            error: "Écriture harnais échouée".into(),
            details: Vec::new(),
            execution_ms: 0.0,
        };
    }
    let mut pm = BTreeMap::new();
    pm.insert("code".into(), JsonValue::Str(code.to_string()));
    pm.insert(
        "tests".into(),
        JsonValue::Array(tests.iter().map(|t| JsonValue::Str(t.clone())).collect()),
    );
    if fs::write(&payload_path, JsonValue::Object(pm).to_json_string()).is_err() {
        return SandboxResult {
            passed: false,
            tests_passed: 0,
            tests_total: tests.len(),
            termination_reason: "io_error".into(),
            error: "Écriture payload échouée".into(),
            details: Vec::new(),
            execution_ms: 0.0,
        };
    }

    let (read_fd, write_fd) = match create_pipe() {
        Ok(fds) => fds,
        Err(e) => {
            return SandboxResult {
                passed: false,
                tests_passed: 0,
                tests_total: tests.len(),
                termination_reason: "pipe_error".into(),
                error: e.to_string(),
                details: Vec::new(),
                execution_ms: 0.0,
            };
        }
    };
    if let Err(e) = set_inheritable(write_fd) {
        close_fd(read_fd);
        close_fd(write_fd);
        return SandboxResult {
            passed: false,
            tests_passed: 0,
            tests_total: tests.len(),
            termination_reason: "fcntl_error".into(),
            error: e.to_string(),
            details: Vec::new(),
            execution_ms: 0.0,
        };
    }

    let nonce = random_hex_16();
    let cpu_limit = (timeout_s.ceil() as u64).max(1) + 1;
    let mem_bytes = (memory_limit_mb as u64) * 1024 * 1024;
    let start_ns = monotonic_ns();

    static REAL_PYTHON: OnceLock<PathBuf> = OnceLock::new();
    let python_bin = REAL_PYTHON.get_or_init(|| {
        if let Ok(out) = Command::new("python3")
            .args(["-c", "import sys; print(sys.executable)"])
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output()
        {
            if out.status.success() {
                let p = String::from_utf8_lossy(&out.stdout).trim().to_string();
                if !p.is_empty() && PathBuf::from(&p).is_file() {
                    return PathBuf::from(p);
                }
            }
        }
        std::env::var_os("PATH")
            .and_then(|paths| {
                std::env::split_paths(&paths)
                    .map(|d| d.join("python3"))
                    .find(|p| p.is_file())
            })
            .unwrap_or_else(|| PathBuf::from("/usr/bin/python3"))
    });
    let mut cmd = Command::new(python_bin);
    cmd.args([
        "-I",
        &harness_path.display().to_string(),
        &write_fd.to_string(),
        &nonce,
        &tmpdir.display().to_string(),
        &payload_path.display().to_string(),
    ])
    .current_dir(tmpdir)
    .env_clear()
    .env("PATH", "")
    .env("HOME", tmpdir)
    .env("TMPDIR", tmpdir)
    .env("PYTHONNOUSERSITE", "1")
    .env("PYTHONDONTWRITEBYTECODE", "1")
    .stdin(Stdio::null())
    .stdout(Stdio::null())
    .stderr(Stdio::null());

    // Isolation noyau par syscalls ASM x86_64 avant exec().
    unsafe {
        cmd.pre_exec(move || {
            let _ = setsid();
            let _ = set_pdeathsig(SIGKILL);
            let _ = setrlimit(RLIMIT_CPU, cpu_limit, cpu_limit);
            let _ = setrlimit(RLIMIT_AS, mem_bytes, mem_bytes);
            let _ = setrlimit(RLIMIT_FSIZE, 1024 * 1024, 1024 * 1024);
            let _ = setrlimit(RLIMIT_NOFILE, 64, 64);
            Ok(())
        });
    }

    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            close_fd(read_fd);
            close_fd(write_fd);
            return SandboxResult {
                passed: false,
                tests_passed: 0,
                tests_total: tests.len(),
                termination_reason: "spawn_error".into(),
                error: e.to_string(),
                details: Vec::new(),
                execution_ms: 0.0,
            };
        }
    };
    close_fd(write_fd); // Parent ferme immédiatement l'écriture pour recevoir EOF si l'enfant meurt.

    let pgid = child.id() as i32;
    let _ = set_nonblocking(read_fd);
    let mut raw = Vec::with_capacity(4096);
    let deadline = Instant::now() + Duration::from_secs_f64(timeout_s.max(0.1));
    let mut timed_out = false;
    loop {
        if read_fd_into_bounded(read_fd, &mut raw, 131_072) {
            break;
        }
        let now = Instant::now();
        if now >= deadline {
            timed_out = true;
            break;
        }
        let rem_ms = (deadline.duration_since(now).as_millis() as i32).clamp(1, 50);
        let pr = poll_fd(read_fd, rem_ms);
        if pr > 0 && read_fd_into_bounded(read_fd, &mut raw, 131_072) {
            break;
        }
        if matches!(child.try_wait(), Ok(Some(_))) {
            let _ = read_fd_into_bounded(read_fd, &mut raw, 131_072);
            break;
        }
    }
    close_fd(read_fd);
    kill_pgid(pgid, SIGKILL);
    let exit_code = child.wait().ok().and_then(|st| st.code());

    if timed_out {
        let elapsed_ms = monotonic_ns().saturating_sub(start_ns) as f64 / 1_000_000.0;
        return SandboxResult {
            passed: false,
            tests_passed: 0,
            tests_total: tests.len(),
            termination_reason: "timeout".into(),
            error: format!("Timeout sandbox après {timeout_s:.2}s (process group tué)"),
            details: Vec::new(),
            execution_ms: elapsed_ms,
        };
    }
    let elapsed_ms = monotonic_ns().saturating_sub(start_ns) as f64 / 1_000_000.0;

    if raw.is_empty() {
        return SandboxResult {
            passed: false,
            tests_passed: 0,
            tests_total: tests.len(),
            termination_reason: format!("process_exit_{exit_code:?}"),
            error: format!("Aucun verdict reçu sur le pipe sécurisé (code={exit_code:?})"),
            details: Vec::new(),
            execution_ms: elapsed_ms,
        };
    }
    let Ok(txt) = std::str::from_utf8(&raw) else {
        return SandboxResult {
            passed: false,
            tests_passed: 0,
            tests_total: tests.len(),
            termination_reason: "corrupt_verdict".into(),
            error: "Verdict non UTF-8".into(),
            details: Vec::new(),
            execution_ms: elapsed_ms,
        };
    };
    let Ok(obj) = json::parse_strict(txt) else {
        return SandboxResult {
            passed: false,
            tests_passed: 0,
            tests_total: tests.len(),
            termination_reason: "corrupt_verdict".into(),
            error: "Verdict JSON corrompu".into(),
            details: Vec::new(),
            execution_ms: elapsed_ms,
        };
    };
    if obj.get("_nonce").and_then(JsonValue::as_str) != Some(nonce.as_str()) {
        return SandboxResult {
            passed: false,
            tests_passed: 0,
            tests_total: tests.len(),
            termination_reason: "spoofed_verdict".into(),
            error: "Nonce de verdict invalide".into(),
            details: Vec::new(),
            execution_ms: elapsed_ms,
        };
    }
    SandboxResult {
        passed: obj
            .get("passed")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false),
        tests_passed: obj
            .get("tests_passed")
            .and_then(JsonValue::as_i64)
            .unwrap_or(0)
            .max(0) as usize,
        tests_total: obj
            .get("tests_total")
            .and_then(JsonValue::as_i64)
            .unwrap_or(tests.len() as i64)
            .max(0) as usize,
        termination_reason: obj
            .get("termination_reason")
            .and_then(JsonValue::as_str)
            .unwrap_or("unknown")
            .to_string(),
        error: obj
            .get("error")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .chars()
            .take(1000)
            .collect(),
        details: obj
            .get("details")
            .and_then(JsonValue::as_array)
            .map(|a| a.to_vec())
            .unwrap_or_default(),
        execution_ms: obj
            .get("execution_ms")
            .and_then(JsonValue::as_f64)
            .unwrap_or(elapsed_ms),
    }
}

pub fn evaluate_item(
    runner: &mut dyn InferenceRunner,
    item: &TaskItem,
    sampling: &SamplingParams,
    timeout_s: f64,
    memory_limit_mb: u32,
) -> EvaluationResult {
    let resp = runner.chat_complete(
        &item.prompt,
        Some("Return ONLY clean Python code inside a ```python code block."),
        Some(sampling),
        true,
        Some(&item.item_id),
        Some("code_gen"),
    );
    let expected_name = item
        .expected
        .as_str()
        .or_else(|| item.metadata.get("entry_point").and_then(JsonValue::as_str))
        .unwrap_or("")
        .to_string();
    if resp.status != ItemStatus::Completed {
        let mut d = BTreeMap::new();
        d.insert(
            "termination_reason".into(),
            JsonValue::Str(format!("runner_{}", resp.error_category.as_str())),
        );
        return EvaluationResult {
            item_id: item.item_id.clone(),
            task_name: "code_gen".into(),
            prompt: item.prompt.clone(),
            expected: expected_name,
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
    let ep = item.metadata.get("entry_point").and_then(JsonValue::as_str);
    let tests: Vec<String> = item
        .metadata
        .get("tests")
        .and_then(JsonValue::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(String::from))
                .collect()
        })
        .unwrap_or_default();
    let code = extract_python_code(&resp.text, ep);
    let res = run_code_in_sandbox(&code, &tests, timeout_s, memory_limit_mb);
    let score = if res.tests_total > 0 {
        res.tests_passed as f64 / res.tests_total as f64
    } else {
        0.0
    };
    let mut diags = BTreeMap::new();
    diags.insert(
        "tests_passed".into(),
        JsonValue::Int(res.tests_passed as i64),
    );
    diags.insert("tests_total".into(), JsonValue::Int(res.tests_total as i64));
    diags.insert(
        "termination_reason".into(),
        JsonValue::Str(res.termination_reason),
    );
    diags.insert("sandbox_error".into(), JsonValue::Str(res.error));
    diags.insert(
        "execution_ms".into(),
        JsonValue::Float((res.execution_ms * 100.0).round() / 100.0),
    );
    diags.insert("details".into(), JsonValue::Array(res.details));
    EvaluationResult {
        item_id: item.item_id.clone(),
        task_name: "code_gen".into(),
        prompt: item.prompt.clone(),
        expected: expected_name,
        output: resp.text,
        passed: res.passed,
        score,
        status: ItemStatus::Completed,
        error_category: ErrorCategory::None,
        error_message: String::new(),
        timings: resp.timings,
        diagnostics: diags,
    }
}
