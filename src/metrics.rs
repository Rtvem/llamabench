//! Collecte de métriques RAM (arbre `/proc`), VRAM (`nvidia-smi` fallback None) et distributions.

use crate::json::JsonValue;
use crate::types::{DistributionStats, ResourceSnapshot};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

pub fn percentile(sorted_values: &[f64], p: f64) -> f64 {
    if sorted_values.is_empty() {
        return 0.0;
    }
    if sorted_values.len() == 1 {
        return sorted_values[0];
    }
    let rank = (p / 100.0) * (sorted_values.len() - 1) as f64;
    let lo = rank.floor() as usize;
    let hi = (lo + 1).min(sorted_values.len() - 1);
    let frac = rank - lo as f64;
    sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * frac
}

pub fn compute_distribution_stats(values: &[f64]) -> DistributionStats {
    let mut clean: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if clean.is_empty() {
        return DistributionStats::empty();
    }
    clean.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = clean.len();
    let mean = clean.iter().sum::<f64>() / n as f64;
    let std = if n > 1 {
        let var = clean.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / (n - 1) as f64;
        var.sqrt()
    } else {
        0.0
    };
    DistributionStats {
        count: n,
        mean: Some(mean),
        std: Some(std),
        min: Some(clean[0]),
        max: Some(clean[n - 1]),
        p10: Some(percentile(&clean, 10.0)),
        p25: Some(percentile(&clean, 25.0)),
        p50: Some(percentile(&clean, 50.0)),
        p75: Some(percentile(&clean, 75.0)),
        p90: Some(percentile(&clean, 90.0)),
        p95: Some(percentile(&clean, 95.0)),
        p99: Some(percentile(&clean, 99.0)),
    }
}

fn page_size_mb() -> f64 {
    static PAGE_MB: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *PAGE_MB.get_or_init(|| {
        extern "C" {
            fn sysconf(name: i32) -> i64;
        }
        const SC_PAGESIZE: i32 = 30;
        let ps = unsafe { sysconf(SC_PAGESIZE) };
        let bytes = if ps > 0 { ps as f64 } else { 4096.0 };
        bytes / (1024.0 * 1024.0)
    })
}

/// Lit `/proc/<pid>/stat` en un seul syscall `read` sur tampon pile (512 octets).
/// Retourne `(rss_mb, state_char)`.
fn read_proc_stat_fast(pid: i32) -> Option<(f64, char)> {
    use std::io::Read;
    let mut path_buf = [0u8; 32];
    let path_str = {
        use std::io::Write;
        let mut cursor = &mut path_buf[..];
        write!(cursor, "/proc/{pid}/stat").ok()?;
        let written = 32 - cursor.len();
        std::str::from_utf8(&path_buf[..written]).ok()?
    };
    let mut f = fs::File::open(path_str).ok()?;
    let mut buf = [0u8; 512];
    let n = f.read(&mut buf).ok()?;
    if n == 0 {
        return None;
    }
    let slice = &buf[..n];
    // Le nom `comm` entre parenthèses peut contenir des espaces ou parenthèses.
    let close_paren = slice.iter().rposition(|&b| b == b')')?;
    let after = slice.get(close_paren + 2..)?;
    let state = (*after.first()?) as char;
    if state == 'Z' {
        return Some((0.0, 'Z'));
    }
    // Champs après `state` (champ 3): saute les champs 4..=23 pour lire le champ 24 (RSS en pages).
    let mut pos = 1usize;
    let mut field = 4usize;
    while pos < after.len() && field < 24 {
        while pos < after.len() && after[pos] == b' ' {
            pos += 1;
        }
        let next_sp = after[pos..].iter().position(|&b| b == b' ')?;
        pos += next_sp;
        field += 1;
    }
    while pos < after.len() && after[pos] == b' ' {
        pos += 1;
    }
    let mut rss_pages: u64 = 0;
    let mut any = false;
    while pos < after.len() {
        let b = after[pos];
        if b.is_ascii_digit() {
            rss_pages = rss_pages
                .saturating_mul(10)
                .saturating_add((b - b'0') as u64);
            any = true;
            pos += 1;
        } else {
            break;
        }
    }
    if !any {
        return None;
    }
    Some((rss_pages as f64 * page_size_mb(), state))
}

fn read_proc_status(pid: i32) -> Option<(f64, i32, char)> {
    let content = fs::read_to_string(format!("/proc/{pid}/status")).ok()?;
    let mut rss_kb = 0.0f64;
    let mut ppid = -1i32;
    let mut state = '?';
    for line in content.lines() {
        if let Some(rest) = line.strip_prefix("State:") {
            state = rest.trim().chars().next().unwrap_or('?');
        } else if let Some(rest) = line.strip_prefix("PPid:") {
            ppid = rest.trim().parse().unwrap_or(-1);
        } else if let Some(rest) = line.strip_prefix("VmRSS:") {
            if let Some(tok) = rest.split_whitespace().next() {
                rss_kb = tok.parse().unwrap_or(0.0);
            }
        }
    }
    if state == 'Z' {
        return Some((0.0, ppid, state));
    }
    Some((rss_kb / 1024.0, ppid, state))
}

fn collect_tree_fast(root_pid: i32, out: &mut Vec<i32>) -> bool {
    use std::io::Read;
    let mut stack = vec![root_pid];
    let mut seen = BTreeSet::new();
    let mut buf = String::with_capacity(128);
    let mut first = true;
    while let Some(cur) = stack.pop() {
        if !seen.insert(cur) {
            continue;
        }
        let task_dir = format!("/proc/{cur}/task");
        let Ok(entries) = fs::read_dir(&task_dir) else {
            if first {
                return false;
            }
            continue;
        };
        first = false;
        out.push(cur);
        for entry in entries.flatten() {
            let children_path = entry.path().join("children");
            buf.clear();
            if let Ok(mut fh) = fs::File::open(&children_path) {
                if fh.read_to_string(&mut buf).is_ok() {
                    for tok in buf.split_whitespace() {
                        if let Ok(cpid) = tok.parse::<i32>() {
                            if cpid > 0 && !seen.contains(&cpid) {
                                stack.push(cpid);
                            }
                        }
                    }
                }
            } else if cur == root_pid && out.len() == 1 {
                return false;
            }
        }
    }
    true
}

pub fn get_process_tree_pids(root_pid: i32) -> Vec<i32> {
    if root_pid <= 0 {
        return Vec::new();
    }
    let mut fast_out = Vec::with_capacity(8);
    if collect_tree_fast(root_pid, &mut fast_out) && !fast_out.is_empty() {
        return fast_out;
    }
    let Ok(entries) = fs::read_dir("/proc") else {
        return vec![root_pid];
    };
    let mut children: BTreeMap<i32, Vec<i32>> = BTreeMap::new();
    let mut alive = BTreeSet::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(ns) = name.to_str() else { continue };
        if !ns.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let Ok(pid) = ns.parse::<i32>() else { continue };
        if let Some((_, ppid, _)) = read_proc_status(pid) {
            alive.insert(pid);
            children.entry(ppid).or_default().push(pid);
        }
    }
    if !alive.contains(&root_pid) {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut stack = vec![root_pid];
    let mut seen = BTreeSet::new();
    while let Some(cur) = stack.pop() {
        if seen.insert(cur) {
            out.push(cur);
            if let Some(ch) = children.get(&cur) {
                stack.extend(ch.iter().copied());
            }
        }
    }
    out
}

pub fn sample_process_ram_mb(root_pid: i32) -> (Option<f64>, &'static str) {
    let pids = get_process_tree_pids(root_pid);
    if pids.is_empty() {
        return (None, "proc");
    }
    let mut total = 0.0f64;
    let mut found = false;
    for pid in pids {
        if let Some((mb, st)) = read_proc_stat_fast(pid) {
            if st != 'Z' {
                total += mb;
                found = true;
            }
        } else if let Some((mb, _, st)) = read_proc_status(pid) {
            if st != 'Z' {
                total += mb;
                found = true;
            }
        }
    }
    (if found { Some(total) } else { None }, "proc")
}

pub fn parse_nvidia_smi_output(output: &str) -> Option<f64> {
    let mut total = 0.0f64;
    let mut found = false;
    for line in output.lines() {
        let t = line.trim();
        if t.is_empty() || t.eq_ignore_ascii_case("[N/A]") || t.eq_ignore_ascii_case("N/A") {
            continue;
        }
        let tok = t.split(',').next().unwrap_or("").trim();
        if let Ok(v) = tok.parse::<f64>() {
            if v.is_finite() && v >= 0.0 {
                total += v;
                found = true;
            }
        }
    }
    if found {
        Some(total)
    } else {
        None
    }
}

pub fn sample_vram_mb() -> (Option<f64>, &'static str) {
    let output = Command::new("nvidia-smi")
        .args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output();
    match output {
        Ok(o) if o.status.success() => {
            let txt = String::from_utf8_lossy(&o.stdout);
            match parse_nvidia_smi_output(&txt) {
                Some(v) => (Some(v), "nvidia_smi"),
                None => (None, "unavailable"),
            }
        }
        _ => (None, "unavailable"),
    }
}

/// Vérifie qu'un PID donné existe dans `/proc` et n'est pas zombie (`State: Z`).
pub fn pid_alive_non_zombie(pid: i32) -> bool {
    if let Some((_, st)) = read_proc_stat_fast(pid) {
        return st != 'Z';
    }
    matches!(read_proc_status(pid), Some((_, _, st)) if st != 'Z')
}

/// Retourne strictement les processus `llamabench mock-server` actifs (non-zombies).
pub fn list_live_mock_server_pids() -> Vec<(i32, String)> {
    let mut out = Vec::new();
    let Ok(entries) = fs::read_dir("/proc") else {
        return out;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(ns) = name.to_str() else { continue };
        if !ns.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let Ok(pid) = ns.parse::<i32>() else { continue };
        if !pid_alive_non_zombie(pid) {
            continue;
        }
        let Ok(raw) = fs::read(entry.path().join("cmdline")) else {
            continue;
        };
        let argv: Vec<String> = raw
            .split(|&b| b == 0)
            .filter(|s| !s.is_empty())
            .map(|s| String::from_utf8_lossy(s).into_owned())
            .collect();
        if argv.len() >= 2 {
            let exe = Path::new(&argv[0])
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("");
            if exe.contains("llamabench") && argv[1] == "mock-server" {
                out.push((pid, argv.join(" ")));
            }
        }
    }
    out
}

pub struct ResourceMonitor {
    stop_flag: Arc<AtomicBool>,
    state: Arc<Mutex<ResourceSnapshot>>,
    handle: Option<JoinHandle<()>>,
}

impl ResourceMonitor {
    pub fn start(pid: i32, interval_ms: u64, poll_vram: bool) -> Self {
        let stop_flag = Arc::new(AtomicBool::new(false));
        let state = Arc::new(Mutex::new(ResourceSnapshot::default()));
        // Premier échantillon immédiat avant démarrage du thread.
        sample_into(&state, pid, poll_vram, &mut None);

        let sf = Arc::clone(&stop_flag);
        let st = Arc::clone(&state);
        let iv = Duration::from_millis(interval_ms.max(40));
        let handle = thread::spawn(move || {
            let mut vram_avail: Option<bool> = None;
            while !sf.load(Ordering::SeqCst) {
                thread::sleep(iv);
                if sf.load(Ordering::SeqCst) {
                    break;
                }
                sample_into(&st, pid, poll_vram, &mut vram_avail);
            }
        });
        Self {
            stop_flag,
            state,
            handle: Some(handle),
        }
    }

    pub fn snapshot(&self) -> ResourceSnapshot {
        self.state.lock().map(|g| g.clone()).unwrap_or_default()
    }

    pub fn stop(mut self) -> ResourceSnapshot {
        self.stop_flag.store(true, Ordering::SeqCst);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        self.snapshot()
    }
}

fn sample_into(
    state: &Arc<Mutex<ResourceSnapshot>>,
    pid: i32,
    poll_vram: bool,
    vram_avail: &mut Option<bool>,
) {
    let (ram, ram_src) = sample_process_ram_mb(pid);
    let mut vram = None;
    let mut vram_src = "unavailable";
    if poll_vram && *vram_avail != Some(false) {
        let (v, vs) = sample_vram_mb();
        vram_src = vs;
        if vs == "unavailable" && vram_avail.is_none() {
            *vram_avail = Some(false);
        } else if v.is_some() {
            *vram_avail = Some(true);
            vram = v;
        }
    }
    if let Ok(mut g) = state.lock() {
        g.ram_source = ram_src.to_string();
        if let Some(r) = ram {
            if g.peak_ram_mb.is_none_or(|cur| r > cur) {
                g.peak_ram_mb = Some(r);
            }
        }
        if vram_src != "unavailable" {
            g.vram_source = vram_src.to_string();
        }
        if let Some(v) = vram {
            if g.peak_vram_mb.is_none_or(|cur| v > cur) {
                g.peak_vram_mb = Some(v);
            }
        }
        g.samples += 1;
    }
}

pub fn describe_env() -> JsonValue {
    let mut m = BTreeMap::new();
    m.insert("runtime".into(), JsonValue::Str("rust+x86_64-asm".into()));
    m.insert("arch".into(), JsonValue::Str(std::env::consts::ARCH.into()));
    m.insert("os".into(), JsonValue::Str(std::env::consts::OS.into()));
    let cpus = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    m.insert("cpu_count".into(), JsonValue::Int(cpus as i64));
    let asm_tag = if crate::sys_asm::cpu_has_avx2_bmi2() {
        "syscalls+avx2+bmi2+sha256-asm+poll+vdso+rdtscp"
    } else {
        "syscalls+sse2+sha256-asm+poll+vdso+rdtscp"
    };
    m.insert("asm_backend".into(), JsonValue::Str(asm_tag.into()));
    let has_nv = Command::new("nvidia-smi")
        .arg("-L")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success());
    m.insert("nvidia_smi_available".into(), JsonValue::Bool(has_nv));
    JsonValue::Object(m)
}
