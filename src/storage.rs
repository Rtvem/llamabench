//! Persistance SQLite incrémentale via FFI directe `libsqlite3` (zéro crate externe).
//! WAL + `busy_timeout=15000` + `foreign_keys=ON` + `BEGIN IMMEDIATE` + backoff jitter.

use crate::json::{self, JsonValue};
use crate::metrics::compute_distribution_stats;
use crate::sha256::{random_hex_16, sha256_hex};
use crate::sys_asm::{fnv1a64, getpid, monotonic_ns};
use crate::tasks::scoring::{compute_composite_score, summarize_task_row_refs};
use crate::types::{
    json_opt_f64, BenchmarkManifest, ErrorCategory, EvaluationResult, ItemStatus, ModelConfig,
    ResourceSnapshot, RunStatus,
};
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::fs;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::Mutex;
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const SQLITE_OK: c_int = 0;
const SQLITE_BUSY: c_int = 5;
const SQLITE_LOCKED: c_int = 6;
const SQLITE_ROW: c_int = 100;
const SQLITE_DONE: c_int = 101;
const SQLITE_OPEN_READWRITE: c_int = 0x0000_0002;
const SQLITE_OPEN_CREATE: c_int = 0x0000_0004;
const SQLITE_OPEN_FULLMUTEX: c_int = 0x0001_0000;
const SQLITE_NULL: c_int = 5;

#[inline]
fn sqlite_transient() -> Option<extern "C" fn(*mut c_void)> {
    // SQLITE_TRANSIENT == ((sqlite3_destructor_type)-1)
    unsafe { std::mem::transmute::<isize, Option<extern "C" fn(*mut c_void)>>(-1isize) }
}

enum Sqlite3 {}
enum Sqlite3Stmt {}

extern "C" {
    fn sqlite3_open_v2(
        filename: *const c_char,
        pp_db: *mut *mut Sqlite3,
        flags: c_int,
        z_vfs: *const c_char,
    ) -> c_int;
    fn sqlite3_close(db: *mut Sqlite3) -> c_int;
    fn sqlite3_busy_timeout(db: *mut Sqlite3, ms: c_int) -> c_int;
    fn sqlite3_errmsg(db: *mut Sqlite3) -> *const c_char;
    fn sqlite3_exec(
        db: *mut Sqlite3,
        sql: *const c_char,
        callback: Option<
            extern "C" fn(*mut c_void, c_int, *mut *mut c_char, *mut *mut c_char) -> c_int,
        >,
        arg: *mut c_void,
        errmsg: *mut *mut c_char,
    ) -> c_int;
    fn sqlite3_free(ptr: *mut c_void);
    fn sqlite3_prepare_v2(
        db: *mut Sqlite3,
        z_sql: *const c_char,
        n_byte: c_int,
        pp_stmt: *mut *mut Sqlite3Stmt,
        pz_tail: *mut *const c_char,
    ) -> c_int;
    fn sqlite3_step(stmt: *mut Sqlite3Stmt) -> c_int;
    fn sqlite3_finalize(stmt: *mut Sqlite3Stmt) -> c_int;
    fn sqlite3_reset(stmt: *mut Sqlite3Stmt) -> c_int;
    fn sqlite3_clear_bindings(stmt: *mut Sqlite3Stmt) -> c_int;
    fn sqlite3_changes(db: *mut Sqlite3) -> c_int;
    fn sqlite3_bind_text(
        stmt: *mut Sqlite3Stmt,
        idx: c_int,
        val: *const c_char,
        n_byte: c_int,
        destructor: Option<extern "C" fn(*mut c_void)>,
    ) -> c_int;
    fn sqlite3_bind_int64(stmt: *mut Sqlite3Stmt, idx: c_int, val: i64) -> c_int;
    fn sqlite3_bind_double(stmt: *mut Sqlite3Stmt, idx: c_int, val: f64) -> c_int;
    fn sqlite3_bind_null(stmt: *mut Sqlite3Stmt, idx: c_int) -> c_int;
    fn sqlite3_column_type(stmt: *mut Sqlite3Stmt, i_col: c_int) -> c_int;
    fn sqlite3_column_text(stmt: *mut Sqlite3Stmt, i_col: c_int) -> *const u8;
    fn sqlite3_column_bytes(stmt: *mut Sqlite3Stmt, i_col: c_int) -> c_int;
    fn sqlite3_column_int64(stmt: *mut Sqlite3Stmt, i_col: c_int) -> i64;
    fn sqlite3_column_double(stmt: *mut Sqlite3Stmt, i_col: c_int) -> f64;
}

const SCHEMA_VERSION: i64 = 1;
const SCHEMA_SQL: &str = "
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    applied_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    config_fingerprint TEXT NOT NULL,
    manifest_json TEXT NOT NULL,
    env_json TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    finished_at REAL
);
CREATE TABLE IF NOT EXISTS model_runs (
    run_id TEXT NOT NULL,
    model_id TEXT NOT NULL,
    model_config_json TEXT NOT NULL,
    model_fingerprint TEXT NOT NULL,
    dataset_hashes_json TEXT NOT NULL,
    status TEXT NOT NULL,
    worker_pid INTEGER,
    startup_ms REAL,
    warmup_ms_json TEXT NOT NULL DEFAULT '[]',
    peak_ram_mb REAL,
    peak_vram_mb REAL,
    ram_source TEXT NOT NULL DEFAULT 'unavailable',
    vram_source TEXT NOT NULL DEFAULT 'unavailable',
    restart_count INTEGER NOT NULL DEFAULT 0,
    error_message TEXT NOT NULL DEFAULT '',
    started_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    finished_at REAL,
    PRIMARY KEY (run_id, model_id),
    FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS item_results (
    run_id TEXT NOT NULL,
    model_id TEXT NOT NULL,
    task_name TEXT NOT NULL,
    item_id TEXT NOT NULL,
    prompt TEXT NOT NULL,
    expected TEXT NOT NULL,
    output TEXT NOT NULL,
    passed INTEGER NOT NULL,
    score REAL NOT NULL,
    status TEXT NOT NULL,
    error_category TEXT NOT NULL,
    error_message TEXT NOT NULL,
    ttft_ms REAL,
    total_ms REAL,
    prompt_eval_ms REAL,
    generation_ms REAL,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    prompt_tok_s REAL,
    gen_tok_s REAL,
    itl_json TEXT NOT NULL DEFAULT '[]',
    timing_source TEXT NOT NULL DEFAULT 'client_monotonic_asm',
    diagnostics_json TEXT NOT NULL DEFAULT '{}',
    attempt INTEGER NOT NULL DEFAULT 1,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    PRIMARY KEY (run_id, model_id, task_name, item_id),
    FOREIGN KEY (run_id, model_id) REFERENCES model_runs(run_id, model_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_item_results_run_task ON item_results(run_id, task_name, item_id);
CREATE INDEX IF NOT EXISTS idx_item_results_status ON item_results(run_id, model_id, status);
";

const UPSERT_ITEM_SQL: &str = "INSERT INTO item_results (run_id, model_id, task_name, item_id, prompt, expected, output, passed, score, status, error_category, error_message, ttft_ms, total_ms, prompt_eval_ms, generation_ms, prompt_tokens, completion_tokens, prompt_tok_s, gen_tok_s, itl_json, timing_source, diagnostics_json, attempt, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?) ON CONFLICT(run_id, model_id, task_name, item_id) DO UPDATE SET output = excluded.output, passed = excluded.passed, score = excluded.score, status = excluded.status, error_category = excluded.error_category, error_message = excluded.error_message, ttft_ms = excluded.ttft_ms, total_ms = excluded.total_ms, prompt_eval_ms = excluded.prompt_eval_ms, generation_ms = excluded.generation_ms, prompt_tokens = excluded.prompt_tokens, completion_tokens = excluded.completion_tokens, prompt_tok_s = excluded.prompt_tok_s, gen_tok_s = excluded.gen_tok_s, itl_json = excluded.itl_json, timing_source = excluded.timing_source, diagnostics_json = excluded.diagnostics_json, attempt = item_results.attempt + 1, updated_at = excluded.updated_at";
const COUNT_ITEMS_SQL: &str = "SELECT COUNT(*) FROM item_results WHERE run_id = ?";

struct RawDb {
    ptr: *mut Sqlite3,
    stmt_begin: *mut Sqlite3Stmt,
    stmt_commit: *mut Sqlite3Stmt,
    stmt_rollback: *mut Sqlite3Stmt,
    stmt_upsert_item: *mut Sqlite3Stmt,
    stmt_count_items: *mut Sqlite3Stmt,
}

impl RawDb {
    fn new(ptr: *mut Sqlite3) -> Self {
        Self {
            ptr,
            stmt_begin: ptr::null_mut(),
            stmt_commit: ptr::null_mut(),
            stmt_rollback: ptr::null_mut(),
            stmt_upsert_item: ptr::null_mut(),
            stmt_count_items: ptr::null_mut(),
        }
    }

    fn exec_cached_tx(&mut self, which: u8) -> Result<(), (c_int, String)> {
        let (slot, sql) = match which {
            0 => (&mut self.stmt_begin, "BEGIN IMMEDIATE;"),
            1 => (&mut self.stmt_commit, "COMMIT;"),
            _ => (&mut self.stmt_rollback, "ROLLBACK;"),
        };
        if slot.is_null() {
            let c_sql = CString::new(sql).map_err(|_| (-1, "SQL NUL".to_string()))?;
            let rc = unsafe {
                sqlite3_prepare_v2(
                    self.ptr,
                    c_sql.as_ptr(),
                    sql.len() as c_int,
                    slot,
                    ptr::null_mut(),
                )
            };
            if rc != SQLITE_OK || slot.is_null() {
                return Err((rc & 0xff, db_errmsg(self.ptr)));
            }
        }
        let stmt = *slot;
        let rc = unsafe { sqlite3_step(stmt) };
        unsafe {
            let _ = sqlite3_reset(stmt);
        }
        if rc != SQLITE_DONE {
            return Err((rc & 0xff, db_errmsg(self.ptr)));
        }
        Ok(())
    }

    fn prepare_cached_upsert(&mut self) -> Result<*mut Sqlite3Stmt, (c_int, String)> {
        if self.stmt_upsert_item.is_null() {
            let c_sql = CString::new(UPSERT_ITEM_SQL).map_err(|_| (-1, "SQL NUL".to_string()))?;
            let rc = unsafe {
                sqlite3_prepare_v2(
                    self.ptr,
                    c_sql.as_ptr(),
                    UPSERT_ITEM_SQL.len() as c_int,
                    &mut self.stmt_upsert_item,
                    ptr::null_mut(),
                )
            };
            if rc != SQLITE_OK || self.stmt_upsert_item.is_null() {
                return Err((rc & 0xff, db_errmsg(self.ptr)));
            }
        }
        unsafe {
            let _ = sqlite3_reset(self.stmt_upsert_item);
            let _ = sqlite3_clear_bindings(self.stmt_upsert_item);
        }
        Ok(self.stmt_upsert_item)
    }

    fn prepare_cached_count(&mut self) -> Result<*mut Sqlite3Stmt, (c_int, String)> {
        if self.stmt_count_items.is_null() {
            let c_sql = CString::new(COUNT_ITEMS_SQL).map_err(|_| (-1, "SQL NUL".to_string()))?;
            let rc = unsafe {
                sqlite3_prepare_v2(
                    self.ptr,
                    c_sql.as_ptr(),
                    COUNT_ITEMS_SQL.len() as c_int,
                    &mut self.stmt_count_items,
                    ptr::null_mut(),
                )
            };
            if rc != SQLITE_OK || self.stmt_count_items.is_null() {
                return Err((rc & 0xff, db_errmsg(self.ptr)));
            }
        }
        unsafe {
            let _ = sqlite3_reset(self.stmt_count_items);
            let _ = sqlite3_clear_bindings(self.stmt_count_items);
        }
        Ok(self.stmt_count_items)
    }
}

// `SQLITE_OPEN_FULLMUTEX` active la sérialisation interne SQLite, et `BenchmarkStorage` ajoute son propre `Mutex`.
unsafe impl Send for RawDb {}

impl Drop for RawDb {
    fn drop(&mut self) {
        for slot in [
            &mut self.stmt_begin,
            &mut self.stmt_commit,
            &mut self.stmt_rollback,
            &mut self.stmt_upsert_item,
            &mut self.stmt_count_items,
        ] {
            if !slot.is_null() {
                unsafe {
                    let _ = sqlite3_finalize(*slot);
                }
                *slot = ptr::null_mut();
            }
        }
        if !self.ptr.is_null() {
            unsafe {
                let _ = sqlite3_close(self.ptr);
            }
            self.ptr = ptr::null_mut();
        }
    }
}

/// Bind avec `SQLITE_STATIC` (`None`) : l'appelant DOIT appeler `sqlite3_reset` et
/// `sqlite3_clear_bindings` avant de libérer les tampons empruntés par `params`.
fn bind_params_static(
    db: *mut Sqlite3,
    stmt: *mut Sqlite3Stmt,
    params: &[BindVal<'_>],
) -> Result<(), (c_int, String)> {
    for (i, p) in params.iter().enumerate() {
        let idx = (i + 1) as c_int;
        let brc = match p {
            BindVal::Text(s) => unsafe {
                sqlite3_bind_text(
                    stmt,
                    idx,
                    s.as_ptr() as *const c_char,
                    s.len() as c_int,
                    None,
                )
            },
            BindVal::Int(v) => unsafe { sqlite3_bind_int64(stmt, idx, *v) },
            BindVal::Float(v) => {
                if v.is_finite() {
                    unsafe { sqlite3_bind_double(stmt, idx, *v) }
                } else {
                    unsafe { sqlite3_bind_null(stmt, idx) }
                }
            }
            BindVal::OptFloat(ov) => match ov {
                Some(v) if v.is_finite() => unsafe { sqlite3_bind_double(stmt, idx, *v) },
                _ => unsafe { sqlite3_bind_null(stmt, idx) },
            },
            BindVal::Null => unsafe { sqlite3_bind_null(stmt, idx) },
        };
        if brc != SQLITE_OK {
            return Err((brc & 0xff, db_errmsg(db)));
        }
    }
    Ok(())
}

struct StmtGuard {
    ptr: *mut Sqlite3Stmt,
}

impl Drop for StmtGuard {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = sqlite3_finalize(self.ptr);
            }
            self.ptr = ptr::null_mut();
        }
    }
}

#[derive(Debug, Clone)]
enum BindVal<'a> {
    Text(&'a str),
    Int(i64),
    Float(f64),
    OptFloat(Option<f64>),
    #[allow(dead_code)]
    Null,
}

fn db_errmsg(db: *mut Sqlite3) -> String {
    unsafe {
        let p = sqlite3_errmsg(db);
        if p.is_null() {
            "sqlite error".into()
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    }
}

fn exec_raw(db: *mut Sqlite3, sql: &str) -> Result<(), (c_int, String)> {
    let c_sql = CString::new(sql).map_err(|_| (-1, "SQL contient NUL".to_string()))?;
    let mut err_ptr: *mut c_char = ptr::null_mut();
    let rc = unsafe { sqlite3_exec(db, c_sql.as_ptr(), None, ptr::null_mut(), &mut err_ptr) };
    if rc != SQLITE_OK {
        let msg = if !err_ptr.is_null() {
            let s = unsafe { CStr::from_ptr(err_ptr).to_string_lossy().into_owned() };
            unsafe { sqlite3_free(err_ptr as *mut c_void) };
            s
        } else {
            db_errmsg(db)
        };
        return Err((rc & 0xff, msg));
    }
    Ok(())
}

fn prepare_and_bind(
    db: *mut Sqlite3,
    sql: &str,
    params: &[BindVal<'_>],
) -> Result<StmtGuard, (c_int, String)> {
    let c_sql = CString::new(sql).map_err(|_| (-1, "SQL contient NUL".to_string()))?;
    let mut stmt_ptr: *mut Sqlite3Stmt = ptr::null_mut();
    let rc = unsafe {
        sqlite3_prepare_v2(
            db,
            c_sql.as_ptr(),
            sql.len() as c_int,
            &mut stmt_ptr,
            ptr::null_mut(),
        )
    };
    if rc != SQLITE_OK {
        return Err((rc & 0xff, db_errmsg(db)));
    }
    let guard = StmtGuard { ptr: stmt_ptr };
    for (i, p) in params.iter().enumerate() {
        let idx = (i + 1) as c_int;
        let brc = match p {
            BindVal::Text(s) => unsafe {
                sqlite3_bind_text(
                    guard.ptr,
                    idx,
                    s.as_ptr() as *const c_char,
                    s.len() as c_int,
                    sqlite_transient(),
                )
            },
            BindVal::Int(v) => unsafe { sqlite3_bind_int64(guard.ptr, idx, *v) },
            BindVal::Float(v) => {
                if v.is_finite() {
                    unsafe { sqlite3_bind_double(guard.ptr, idx, *v) }
                } else {
                    unsafe { sqlite3_bind_null(guard.ptr, idx) }
                }
            }
            BindVal::OptFloat(ov) => match ov {
                Some(v) if v.is_finite() => unsafe { sqlite3_bind_double(guard.ptr, idx, *v) },
                _ => unsafe { sqlite3_bind_null(guard.ptr, idx) },
            },
            BindVal::Null => unsafe { sqlite3_bind_null(guard.ptr, idx) },
        };
        if brc != SQLITE_OK {
            return Err((brc & 0xff, db_errmsg(db)));
        }
    }
    Ok(guard)
}

fn col_text(stmt: *mut Sqlite3Stmt, idx: c_int) -> String {
    unsafe {
        if sqlite3_column_type(stmt, idx) == SQLITE_NULL {
            return String::new();
        }
        let p = sqlite3_column_text(stmt, idx);
        let n = sqlite3_column_bytes(stmt, idx).max(0) as usize;
        if p.is_null() || n == 0 {
            return String::new();
        }
        let slice = std::slice::from_raw_parts(p, n);
        String::from_utf8_lossy(slice).into_owned()
    }
}

fn col_opt_f64(stmt: *mut Sqlite3Stmt, idx: c_int) -> Option<f64> {
    unsafe {
        if sqlite3_column_type(stmt, idx) == SQLITE_NULL {
            None
        } else {
            let v = sqlite3_column_double(stmt, idx);
            if v.is_finite() {
                Some(v)
            } else {
                None
            }
        }
    }
}

fn col_opt_i64(stmt: *mut Sqlite3Stmt, idx: c_int) -> Option<i64> {
    unsafe {
        if sqlite3_column_type(stmt, idx) == SQLITE_NULL {
            None
        } else {
            Some(sqlite3_column_int64(stmt, idx))
        }
    }
}

fn now_unix() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn safe_text(s: &str, max_chars: usize) -> Cow<'_, str> {
    if s.len() <= max_chars || s.chars().count() <= max_chars {
        Cow::Borrowed(s)
    } else {
        let mut end = s.len();
        for (i, (idx, _)) in s.char_indices().enumerate() {
            if i == max_chars {
                end = idx;
                break;
            }
        }
        Cow::Owned(format!("{}\n...[TRONQUÉ]", &s[..end]))
    }
}

fn model_fingerprint(model: &ModelConfig) -> String {
    sha256_hex(model.to_json().to_json_string().as_bytes())
}

fn jitter_sleep(attempt: usize) {
    let base_ms = (15.0 * 1.6f64.powi(attempt as i32)).min(400.0) as u64;
    let j = fnv1a64(&monotonic_ns().to_le_bytes()) % 25;
    thread::sleep(Duration::from_millis(base_ms + j));
}

pub struct BenchmarkStorage {
    pub db_path: PathBuf,
    raw: Mutex<RawDb>,
}

impl BenchmarkStorage {
    pub fn open(path: &Path) -> Result<Self, String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("Création dossier DB {}: {e}", parent.display()))?;
            }
        }
        let c_path = CString::new(path.to_string_lossy().as_bytes())
            .map_err(|_| "Chemin DB contient NUL".to_string())?;
        let mut ptr: *mut Sqlite3 = ptr::null_mut();
        let flags = SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX;
        let rc = unsafe { sqlite3_open_v2(c_path.as_ptr(), &mut ptr, flags, ptr::null()) };
        if rc != SQLITE_OK || ptr.is_null() {
            let msg = if ptr.is_null() {
                "sqlite3_open_v2 returned null".into()
            } else {
                let s = db_errmsg(ptr);
                unsafe { sqlite3_close(ptr) };
                s
            };
            return Err(format!("Ouverture SQLite {}: {msg}", path.display()));
        }
        unsafe {
            let _ = sqlite3_busy_timeout(ptr, 15_000);
        }
        let storage = Self {
            db_path: path.to_path_buf(),
            raw: Mutex::new(RawDb::new(ptr)),
        };
        storage.configure_and_init()?;
        Ok(storage)
    }

    fn configure_and_init(&self) -> Result<(), String> {
        let g = self.raw.lock().map_err(|_| "Mutex DB empoisonné")?;
        exec_raw(g.ptr, "PRAGMA foreign_keys = ON;").map_err(|(_, m)| m)?;
        exec_raw(g.ptr, "PRAGMA synchronous = NORMAL;").map_err(|(_, m)| m)?;
        exec_raw(g.ptr, "PRAGMA cache_size = -64000;").map_err(|(_, m)| m)?;
        exec_raw(g.ptr, "PRAGMA temp_store = MEMORY;").map_err(|(_, m)| m)?;
        exec_raw(g.ptr, "PRAGMA mmap_size = 268435456;").map_err(|(_, m)| m)?;
        for attempt in 0..10 {
            match exec_raw(g.ptr, "PRAGMA journal_mode = WAL;") {
                Ok(()) => break,
                Err((code, _)) if code == SQLITE_BUSY || code == SQLITE_LOCKED => {
                    jitter_sleep(attempt)
                }
                Err((_, m)) => return Err(m),
            }
        }
        drop(g);
        self.run_write_tx(|db| {
            exec_raw(db, SCHEMA_SQL)?;
            let stmt = prepare_and_bind(
                db,
                "SELECT version FROM schema_migrations WHERE version = ?",
                &[BindVal::Int(SCHEMA_VERSION)],
            )?;
            let rc = unsafe { sqlite3_step(stmt.ptr) };
            drop(stmt);
            if rc != SQLITE_ROW {
                let ins = prepare_and_bind(
                    db,
                    "INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                    &[BindVal::Int(SCHEMA_VERSION), BindVal::Float(now_unix())],
                )?;
                let irc = unsafe { sqlite3_step(ins.ptr) };
                if irc != SQLITE_DONE {
                    return Err((irc & 0xff, db_errmsg(db)));
                }
            }
            Ok(())
        })
    }

    fn run_write_tx<T, F>(&self, mut f: F) -> Result<T, String>
    where
        F: FnMut(*mut Sqlite3) -> Result<T, (c_int, String)>,
    {
        let mut g = self.raw.lock().map_err(|_| "Mutex DB empoisonné")?;
        let mut last_err = String::new();
        for attempt in 0..12 {
            if let Err((code, msg)) = g.exec_cached_tx(0) {
                if code == SQLITE_BUSY || code == SQLITE_LOCKED {
                    last_err = msg;
                    jitter_sleep(attempt);
                    continue;
                }
                return Err(msg);
            }
            match f(g.ptr) {
                Ok(val) => match g.exec_cached_tx(1) {
                    Ok(()) => return Ok(val),
                    Err((code, msg)) => {
                        let _ = g.exec_cached_tx(2);
                        if code == SQLITE_BUSY || code == SQLITE_LOCKED {
                            last_err = msg;
                            jitter_sleep(attempt);
                            continue;
                        }
                        return Err(msg);
                    }
                },
                Err((code, msg)) => {
                    let _ = g.exec_cached_tx(2);
                    if code == SQLITE_BUSY || code == SQLITE_LOCKED {
                        last_err = msg;
                        jitter_sleep(attempt);
                        continue;
                    }
                    return Err(msg);
                }
            }
        }
        Err(format!(
            "Contention SQLite persistante après 12 tentatives: {last_err}"
        ))
    }

    pub fn integrity_check(&self) -> Result<String, String> {
        let g = self.raw.lock().map_err(|_| "Mutex DB empoisonné")?;
        let stmt = prepare_and_bind(g.ptr, "PRAGMA integrity_check", &[]).map_err(|(_, m)| m)?;
        let rc = unsafe { sqlite3_step(stmt.ptr) };
        if rc == SQLITE_ROW {
            Ok(col_text(stmt.ptr, 0))
        } else {
            Err(db_errmsg(g.ptr))
        }
    }

    pub fn checkpoint(&self) {
        if let Ok(g) = self.raw.lock() {
            let _ = exec_raw(g.ptr, "PRAGMA wal_checkpoint(PASSIVE);");
        }
    }

    pub fn create_run(
        &self,
        manifest: &BenchmarkManifest,
        env_info: &JsonValue,
        run_id_opt: Option<&str>,
    ) -> Result<String, String> {
        let rid = run_id_opt
            .map(String::from)
            .unwrap_or_else(|| random_hex_16()[..16].to_string());
        let now = now_unix();
        let m_json = manifest.to_json().to_json_string();
        let e_json = env_info.to_json_string();
        self.run_write_tx(|db| {
            let st = prepare_and_bind(
                db,
                "INSERT INTO runs (run_id, name, config_fingerprint, manifest_json, env_json, status, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                &[
                    BindVal::Text(&rid),
                    BindVal::Text(&manifest.name),
                    BindVal::Text(&manifest.config_fingerprint),
                    BindVal::Text(&m_json),
                    BindVal::Text(&e_json),
                    BindVal::Text(RunStatus::Running.as_str()),
                    BindVal::Float(now),
                    BindVal::Float(now),
                ],
            )?;
            let rc = unsafe { sqlite3_step(st.ptr) };
            if rc != SQLITE_DONE {
                return Err((rc & 0xff, db_errmsg(db)));
            }
            Ok(())
        })?;
        Ok(rid)
    }

    pub fn update_run_status(&self, run_id: &str, status: RunStatus) -> Result<(), String> {
        let now = now_unix();
        let fin = if matches!(status, RunStatus::Completed | RunStatus::Failed) {
            Some(now)
        } else {
            None
        };
        self.run_write_tx(|db| {
            let st = prepare_and_bind(
                db,
                "UPDATE runs SET status = ?, updated_at = ?, finished_at = COALESCE(?, finished_at) WHERE run_id = ?",
                &[
                    BindVal::Text(status.as_str()),
                    BindVal::Float(now),
                    BindVal::OptFloat(fin),
                    BindVal::Text(run_id),
                ],
            )?;
            let rc = unsafe { sqlite3_step(st.ptr) };
            if rc != SQLITE_DONE {
                return Err((rc & 0xff, db_errmsg(db)));
            }
            Ok(())
        })
    }

    pub fn find_resumable_run(&self, name: Option<&str>) -> Result<Option<String>, String> {
        let g = self.raw.lock().map_err(|_| "Mutex DB empoisonné")?;
        let st = match name {
            Some(n) => prepare_and_bind(
                g.ptr,
                "SELECT run_id FROM runs WHERE name = ? ORDER BY created_at DESC LIMIT 1",
                &[BindVal::Text(n)],
            ),
            None => prepare_and_bind(
                g.ptr,
                "SELECT run_id FROM runs ORDER BY created_at DESC LIMIT 1",
                &[],
            ),
        }
        .map_err(|(_, m)| m)?;
        let rc = unsafe { sqlite3_step(st.ptr) };
        if rc == SQLITE_ROW {
            Ok(Some(col_text(st.ptr, 0)))
        } else {
            Ok(None)
        }
    }

    pub fn get_run_status(&self, run_id: &str) -> Result<Option<(String, String)>, String> {
        let g = self.raw.lock().map_err(|_| "Mutex DB empoisonné")?;
        let st = prepare_and_bind(
            g.ptr,
            "SELECT status, config_fingerprint FROM runs WHERE run_id = ?",
            &[BindVal::Text(run_id)],
        )
        .map_err(|(_, m)| m)?;
        if unsafe { sqlite3_step(st.ptr) } == SQLITE_ROW {
            Ok(Some((col_text(st.ptr, 0), col_text(st.ptr, 1))))
        } else {
            Ok(None)
        }
    }

    pub fn list_runs(&self, limit: usize) -> Result<Vec<JsonValue>, String> {
        let g = self.raw.lock().map_err(|_| "Mutex DB empoisonné")?;
        let st = prepare_and_bind(
            g.ptr,
            "SELECT run_id, name, status, config_fingerprint, created_at, updated_at, finished_at FROM runs ORDER BY created_at DESC LIMIT ?",
            &[BindVal::Int(limit as i64)],
        )
        .map_err(|(_, m)| m)?;
        let mut out = Vec::new();
        while unsafe { sqlite3_step(st.ptr) } == SQLITE_ROW {
            let mut m = BTreeMap::new();
            m.insert("run_id".into(), JsonValue::Str(col_text(st.ptr, 0)));
            m.insert("name".into(), JsonValue::Str(col_text(st.ptr, 1)));
            m.insert("status".into(), JsonValue::Str(col_text(st.ptr, 2)));
            m.insert(
                "config_fingerprint".into(),
                JsonValue::Str(col_text(st.ptr, 3)),
            );
            m.insert("created_at".into(), json_opt_f64(col_opt_f64(st.ptr, 4)));
            m.insert("updated_at".into(), json_opt_f64(col_opt_f64(st.ptr, 5)));
            m.insert("finished_at".into(), json_opt_f64(col_opt_f64(st.ptr, 6)));
            out.push(JsonValue::Object(m));
        }
        Ok(out)
    }

    pub fn verify_resume_compatibility(
        &self,
        run_id: &str,
        manifest: &BenchmarkManifest,
        dataset_hashes: &BTreeMap<String, String>,
        force: bool,
    ) -> Result<Vec<String>, String> {
        let Some((_status, old_fp)) = self.get_run_status(run_id)? else {
            return Err(format!("Run introuvable pour reprise: {run_id}"));
        };
        let mut warnings = Vec::new();
        if old_fp != manifest.config_fingerprint {
            let msg = format!(
                "Drift de manifeste détecté (DB={} != actuel={})",
                &old_fp[..old_fp.len().min(12)],
                &manifest.config_fingerprint[..manifest.config_fingerprint.len().min(12)]
            );
            if !force {
                return Err(format!("{msg}. Utilisez --force-resume pour forcer."));
            }
            warnings.push(msg);
        }
        let g = self.raw.lock().map_err(|_| "Mutex DB empoisonné")?;
        for model in &manifest.models {
            let st = prepare_and_bind(
                g.ptr,
                "SELECT model_fingerprint, dataset_hashes_json FROM model_runs WHERE run_id = ? AND model_id = ?",
                &[BindVal::Text(run_id), BindVal::Text(&model.id)],
            )
            .map_err(|(_, m)| m)?;
            if unsafe { sqlite3_step(st.ptr) } == SQLITE_ROW {
                let stored_mfp = col_text(st.ptr, 0);
                let cur_mfp = model_fingerprint(model);
                if stored_mfp != cur_mfp {
                    let msg = format!("Drift de config sur le modèle {:?}", model.id);
                    if !force {
                        return Err(format!("{msg}. Utilisez --force-resume pour forcer."));
                    }
                    warnings.push(msg);
                }
                let ds_json = col_text(st.ptr, 1);
                if let Ok(old_ds) = json::parse_strict(&ds_json) {
                    for (tname, h) in dataset_hashes {
                        if let Some(old_h) = old_ds.get(tname).and_then(JsonValue::as_str) {
                            if old_h != h.as_str() {
                                let msg =
                                    format!("Drift de dataset sur {tname:?} pour {:?}", model.id);
                                if !force {
                                    return Err(format!(
                                        "{msg}. Utilisez --force-resume pour forcer."
                                    ));
                                }
                                warnings.push(msg);
                            }
                        }
                    }
                }
            }
        }
        Ok(warnings)
    }

    pub fn recover_stale_model_runs(&self, run_id: &str) -> Result<i64, String> {
        let now = now_unix();
        self.run_write_tx(|db| {
            let st = prepare_and_bind(
                db,
                "UPDATE model_runs SET status = ?, updated_at = ?, error_message = CASE WHEN error_message = '' THEN 'Récupéré après arrêt brutal' ELSE error_message END WHERE run_id = ? AND status = ?",
                &[
                    BindVal::Text(RunStatus::Interrupted.as_str()),
                    BindVal::Float(now),
                    BindVal::Text(run_id),
                    BindVal::Text(RunStatus::Running.as_str()),
                ],
            )?;
            let rc = unsafe { sqlite3_step(st.ptr) };
            if rc != SQLITE_DONE {
                return Err((rc & 0xff, db_errmsg(db)));
            }
            Ok(unsafe { sqlite3_changes(db) as i64 })
        })
    }

    pub fn start_model_run(
        &self,
        run_id: &str,
        model: &ModelConfig,
        dataset_hashes: &BTreeMap<String, String>,
    ) -> Result<(), String> {
        let now = now_unix();
        let m_json = model.to_json().to_json_string();
        let m_fp = model_fingerprint(model);
        let mut ds_map = BTreeMap::new();
        for (k, v) in dataset_hashes {
            ds_map.insert(k.clone(), JsonValue::Str(v.clone()));
        }
        let ds_json = JsonValue::Object(ds_map).to_json_string();
        let pid = getpid() as i64;
        self.run_write_tx(|db| {
            let st = prepare_and_bind(
                db,
                "INSERT INTO model_runs (run_id, model_id, model_config_json, model_fingerprint, dataset_hashes_json, status, worker_pid, started_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(run_id, model_id) DO UPDATE SET status = excluded.status, worker_pid = excluded.worker_pid, updated_at = excluded.updated_at, error_message = ''",
                &[
                    BindVal::Text(run_id),
                    BindVal::Text(&model.id),
                    BindVal::Text(&m_json),
                    BindVal::Text(&m_fp),
                    BindVal::Text(&ds_json),
                    BindVal::Text(RunStatus::Running.as_str()),
                    BindVal::Int(pid),
                    BindVal::Float(now),
                    BindVal::Float(now),
                ],
            )?;
            let rc = unsafe { sqlite3_step(st.ptr) };
            if rc != SQLITE_DONE {
                return Err((rc & 0xff, db_errmsg(db)));
            }
            Ok(())
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn finish_model_run(
        &self,
        run_id: &str,
        model_id: &str,
        status: RunStatus,
        startup_ms: Option<f64>,
        warmup_ms: &[f64],
        resources: &ResourceSnapshot,
        restart_count: u32,
        error_message: &str,
    ) -> Result<(), String> {
        let now = now_unix();
        let warm_json = JsonValue::Array(
            warmup_ms
                .iter()
                .copied()
                .filter(|v| v.is_finite())
                .map(JsonValue::Float)
                .collect(),
        )
        .to_json_string();
        let fin = if matches!(
            status,
            RunStatus::Completed | RunStatus::Failed | RunStatus::Interrupted
        ) {
            Some(now)
        } else {
            None
        };
        let err_s = safe_text(error_message, 4000);
        self.run_write_tx(|db| {
            let st = prepare_and_bind(
                db,
                "UPDATE model_runs SET status = ?, startup_ms = COALESCE(?, startup_ms), warmup_ms_json = CASE WHEN ? != '[]' THEN ? ELSE warmup_ms_json END, peak_ram_mb = COALESCE(?, peak_ram_mb), peak_vram_mb = COALESCE(?, peak_vram_mb), ram_source = CASE WHEN ? != 'unavailable' THEN ? ELSE ram_source END, vram_source = CASE WHEN ? != 'unavailable' THEN ? ELSE vram_source END, restart_count = MAX(restart_count, ?), error_message = ?, updated_at = ?, finished_at = COALESCE(?, finished_at) WHERE run_id = ? AND model_id = ?",
                &[
                    BindVal::Text(status.as_str()),
                    BindVal::OptFloat(startup_ms),
                    BindVal::Text(&warm_json),
                    BindVal::Text(&warm_json),
                    BindVal::OptFloat(resources.peak_ram_mb),
                    BindVal::OptFloat(resources.peak_vram_mb),
                    BindVal::Text(&resources.ram_source),
                    BindVal::Text(&resources.ram_source),
                    BindVal::Text(&resources.vram_source),
                    BindVal::Text(&resources.vram_source),
                    BindVal::Int(restart_count as i64),
                    BindVal::Text(&err_s),
                    BindVal::Float(now),
                    BindVal::OptFloat(fin),
                    BindVal::Text(run_id),
                    BindVal::Text(model_id),
                ],
            )?;
            let rc = unsafe { sqlite3_step(st.ptr) };
            if rc != SQLITE_DONE {
                return Err((rc & 0xff, db_errmsg(db)));
            }
            Ok(())
        })
    }

    pub fn upsert_item_result(
        &self,
        run_id: &str,
        model_id: &str,
        res: &EvaluationResult,
    ) -> Result<(), String> {
        let now = now_unix();
        let t = &res.timings;
        let prompt_s = safe_text(&res.prompt, 100_000);
        let expected_s = safe_text(&res.expected, 100_000);
        let output_s = safe_text(&res.output, 100_000);
        let err_s = safe_text(&res.error_message, 4000);
        let mut itl_json = String::with_capacity(t.inter_token_latencies_ms.len() * 8 + 2);
        itl_json.push('[');
        {
            use std::fmt::Write;
            let mut first = true;
            for &v in &t.inter_token_latencies_ms {
                if v.is_finite() && v >= 0.0 {
                    if !first {
                        itl_json.push(',');
                    }
                    first = false;
                    let _ = write!(itl_json, "{v}");
                }
            }
        }
        itl_json.push(']');
        let diag_json = if res.diagnostics.is_empty() {
            Cow::Borrowed("{}")
        } else {
            Cow::Owned(JsonValue::Object(res.diagnostics.clone()).to_json_string())
        };
        let passed_i = if res.passed { 1i64 } else { 0i64 };
        let score = if res.score.is_finite() {
            res.score.clamp(0.0, 1.0)
        } else {
            0.0
        };

        let params = [
            BindVal::Text(run_id),
            BindVal::Text(model_id),
            BindVal::Text(&res.task_name),
            BindVal::Text(&res.item_id),
            BindVal::Text(&prompt_s),
            BindVal::Text(&expected_s),
            BindVal::Text(&output_s),
            BindVal::Int(passed_i),
            BindVal::Float(score),
            BindVal::Text(res.status.as_str()),
            BindVal::Text(res.error_category.as_str()),
            BindVal::Text(&err_s),
            BindVal::OptFloat(t.ttft_ms),
            BindVal::OptFloat(t.total_ms),
            BindVal::OptFloat(t.prompt_eval_ms),
            BindVal::OptFloat(t.generation_ms),
            BindVal::Int(t.prompt_tokens as i64),
            BindVal::Int(t.completion_tokens as i64),
            BindVal::OptFloat(t.prompt_tok_s),
            BindVal::OptFloat(t.gen_tok_s),
            BindVal::Text(&itl_json),
            BindVal::Text(&t.timing_source),
            BindVal::Text(&diag_json),
            BindVal::Float(now),
            BindVal::Float(now),
        ];
        let mut g = self.raw.lock().map_err(|_| "Mutex DB empoisonné")?;
        let mut last_err = String::new();
        for attempt in 0..12 {
            if let Err((code, msg)) = g.exec_cached_tx(0) {
                if code == SQLITE_BUSY || code == SQLITE_LOCKED {
                    last_err = msg;
                    jitter_sleep(attempt);
                    continue;
                }
                return Err(msg);
            }
            let step_res = (|| -> Result<(), (c_int, String)> {
                let stmt = g.prepare_cached_upsert()?;
                let inner = (|| -> Result<(), (c_int, String)> {
                    bind_params_static(g.ptr, stmt, &params)?;
                    let rc = unsafe { sqlite3_step(stmt) };
                    if rc != SQLITE_DONE {
                        return Err((rc & 0xff, db_errmsg(g.ptr)));
                    }
                    Ok(())
                })();
                unsafe {
                    let _ = sqlite3_reset(stmt);
                    let _ = sqlite3_clear_bindings(stmt);
                }
                inner
            })();
            match step_res {
                Ok(()) => match g.exec_cached_tx(1) {
                    Ok(()) => return Ok(()),
                    Err((code, msg)) => {
                        let _ = g.exec_cached_tx(2);
                        if code == SQLITE_BUSY || code == SQLITE_LOCKED {
                            last_err = msg;
                            jitter_sleep(attempt);
                            continue;
                        }
                        return Err(msg);
                    }
                },
                Err((code, msg)) => {
                    let _ = g.exec_cached_tx(2);
                    if code == SQLITE_BUSY || code == SQLITE_LOCKED {
                        last_err = msg;
                        jitter_sleep(attempt);
                        continue;
                    }
                    return Err(msg);
                }
            }
        }
        Err(format!(
            "Contention SQLite persistante après 12 tentatives: {last_err}"
        ))
    }

    pub fn get_completed_item_keys(
        &self,
        run_id: &str,
        model_id: &str,
        retry_errors: bool,
    ) -> Result<BTreeSet<(String, String)>, String> {
        let g = self.raw.lock().map_err(|_| "Mutex DB empoisonné")?;
        let st = if retry_errors {
            prepare_and_bind(
                g.ptr,
                "SELECT task_name, item_id FROM item_results WHERE run_id = ? AND model_id = ? AND status = ?",
                &[
                    BindVal::Text(run_id),
                    BindVal::Text(model_id),
                    BindVal::Text(ItemStatus::Completed.as_str()),
                ],
            )
        } else {
            prepare_and_bind(
                g.ptr,
                "SELECT task_name, item_id FROM item_results WHERE run_id = ? AND model_id = ?",
                &[BindVal::Text(run_id), BindVal::Text(model_id)],
            )
        }
        .map_err(|(_, m)| m)?;
        let mut out = BTreeSet::new();
        while unsafe { sqlite3_step(st.ptr) } == SQLITE_ROW {
            out.insert((col_text(st.ptr, 0), col_text(st.ptr, 1)));
        }
        Ok(out)
    }

    pub fn count_items(&self, run_id: &str) -> Result<usize, String> {
        let mut g = self.raw.lock().map_err(|_| "Mutex DB empoisonné")?;
        let stmt = g.prepare_cached_count().map_err(|(_, m)| m)?;
        let inner = (|| -> Result<usize, (c_int, String)> {
            bind_params_static(g.ptr, stmt, &[BindVal::Text(run_id)])?;
            let res = if unsafe { sqlite3_step(stmt) } == SQLITE_ROW {
                col_opt_i64(stmt, 0).unwrap_or(0).max(0) as usize
            } else {
                0
            };
            Ok(res)
        })();
        unsafe {
            let _ = sqlite3_reset(stmt);
            let _ = sqlite3_clear_bindings(stmt);
        }
        inner.map_err(|(_, m)| m)
    }

    pub fn get_item_rows(
        &self,
        run_id: &str,
        model_id: Option<&str>,
    ) -> Result<Vec<JsonValue>, String> {
        let g = self.raw.lock().map_err(|_| "Mutex DB empoisonné")?;
        let sql_all = "SELECT run_id, model_id, task_name, item_id, prompt, expected, output, passed, score, status, error_category, error_message, ttft_ms, total_ms, prompt_eval_ms, generation_ms, prompt_tokens, completion_tokens, prompt_tok_s, gen_tok_s, timing_source, diagnostics_json, attempt, created_at, updated_at FROM item_results WHERE run_id = ? ORDER BY model_id, task_name, item_id";
        let sql_one = "SELECT run_id, model_id, task_name, item_id, prompt, expected, output, passed, score, status, error_category, error_message, ttft_ms, total_ms, prompt_eval_ms, generation_ms, prompt_tokens, completion_tokens, prompt_tok_s, gen_tok_s, timing_source, diagnostics_json, attempt, created_at, updated_at FROM item_results WHERE run_id = ? AND model_id = ? ORDER BY task_name, item_id";
        let st = match model_id {
            Some(mid) => {
                prepare_and_bind(g.ptr, sql_one, &[BindVal::Text(run_id), BindVal::Text(mid)])
            }
            None => prepare_and_bind(g.ptr, sql_all, &[BindVal::Text(run_id)]),
        }
        .map_err(|(_, m)| m)?;

        let mut rows = Vec::new();
        while unsafe { sqlite3_step(st.ptr) } == SQLITE_ROW {
            let mut m = BTreeMap::new();
            m.insert("run_id".into(), JsonValue::Str(col_text(st.ptr, 0)));
            m.insert("model_id".into(), JsonValue::Str(col_text(st.ptr, 1)));
            m.insert("task_name".into(), JsonValue::Str(col_text(st.ptr, 2)));
            m.insert("item_id".into(), JsonValue::Str(col_text(st.ptr, 3)));
            m.insert("prompt".into(), JsonValue::Str(col_text(st.ptr, 4)));
            m.insert("expected".into(), JsonValue::Str(col_text(st.ptr, 5)));
            m.insert("output".into(), JsonValue::Str(col_text(st.ptr, 6)));
            m.insert(
                "passed".into(),
                JsonValue::Bool(col_opt_i64(st.ptr, 7).unwrap_or(0) != 0),
            );
            m.insert(
                "score".into(),
                JsonValue::Float(col_opt_f64(st.ptr, 8).unwrap_or(0.0)),
            );
            m.insert("status".into(), JsonValue::Str(col_text(st.ptr, 9)));
            m.insert(
                "error_category".into(),
                JsonValue::Str(col_text(st.ptr, 10)),
            );
            m.insert("error_message".into(), JsonValue::Str(col_text(st.ptr, 11)));
            m.insert("ttft_ms".into(), json_opt_f64(col_opt_f64(st.ptr, 12)));
            m.insert("total_ms".into(), json_opt_f64(col_opt_f64(st.ptr, 13)));
            m.insert(
                "prompt_eval_ms".into(),
                json_opt_f64(col_opt_f64(st.ptr, 14)),
            );
            m.insert(
                "generation_ms".into(),
                json_opt_f64(col_opt_f64(st.ptr, 15)),
            );
            m.insert(
                "prompt_tokens".into(),
                JsonValue::Int(col_opt_i64(st.ptr, 16).unwrap_or(0)),
            );
            m.insert(
                "completion_tokens".into(),
                JsonValue::Int(col_opt_i64(st.ptr, 17).unwrap_or(0)),
            );
            m.insert("prompt_tok_s".into(), json_opt_f64(col_opt_f64(st.ptr, 18)));
            m.insert("gen_tok_s".into(), json_opt_f64(col_opt_f64(st.ptr, 19)));
            m.insert("timing_source".into(), JsonValue::Str(col_text(st.ptr, 20)));
            let dj = col_text(st.ptr, 21);
            let diags = if dj == "{}" || dj.is_empty() {
                JsonValue::Object(BTreeMap::new())
            } else {
                json::parse_strict(&dj).unwrap_or_else(|_| JsonValue::Object(BTreeMap::new()))
            };
            m.insert("diagnostics".into(), diags);
            m.insert(
                "attempt".into(),
                JsonValue::Int(col_opt_i64(st.ptr, 22).unwrap_or(1)),
            );
            m.insert("created_at".into(), json_opt_f64(col_opt_f64(st.ptr, 23)));
            m.insert("updated_at".into(), json_opt_f64(col_opt_f64(st.ptr, 24)));
            rows.push(JsonValue::Object(m));
        }
        Ok(rows)
    }

    pub fn get_model_runs(&self, run_id: &str) -> Result<Vec<JsonValue>, String> {
        let g = self.raw.lock().map_err(|_| "Mutex DB empoisonné")?;
        let st = prepare_and_bind(
            g.ptr,
            "SELECT model_id, model_config_json, status, startup_ms, warmup_ms_json, peak_ram_mb, peak_vram_mb, ram_source, vram_source, restart_count, error_message FROM model_runs WHERE run_id = ? ORDER BY started_at ASC, model_id ASC",
            &[BindVal::Text(run_id)],
        )
        .map_err(|(_, m)| m)?;
        let mut out = Vec::new();
        while unsafe { sqlite3_step(st.ptr) } == SQLITE_ROW {
            let mut m = BTreeMap::new();
            m.insert("model_id".into(), JsonValue::Str(col_text(st.ptr, 0)));
            let cfg_s = col_text(st.ptr, 1);
            let cfg_j = if cfg_s == "{}" || cfg_s.is_empty() {
                JsonValue::Object(BTreeMap::new())
            } else {
                json::parse_strict(&cfg_s).unwrap_or_else(|_| JsonValue::Object(BTreeMap::new()))
            };
            m.insert("model_config".into(), cfg_j);
            m.insert("status".into(), JsonValue::Str(col_text(st.ptr, 2)));
            m.insert("startup_ms".into(), json_opt_f64(col_opt_f64(st.ptr, 3)));
            let warm_s = col_text(st.ptr, 4);
            let warm_j = if warm_s == "[]" || warm_s.is_empty() {
                JsonValue::Array(Vec::new())
            } else {
                json::parse_strict(&warm_s).unwrap_or_else(|_| JsonValue::Array(Vec::new()))
            };
            m.insert("warmup_ms".into(), warm_j);
            m.insert("peak_ram_mb".into(), json_opt_f64(col_opt_f64(st.ptr, 5)));
            m.insert("peak_vram_mb".into(), json_opt_f64(col_opt_f64(st.ptr, 6)));
            m.insert("ram_source".into(), JsonValue::Str(col_text(st.ptr, 7)));
            m.insert("vram_source".into(), JsonValue::Str(col_text(st.ptr, 8)));
            m.insert(
                "restart_count".into(),
                JsonValue::Int(col_opt_i64(st.ptr, 9).unwrap_or(0)),
            );
            m.insert("error_message".into(), JsonValue::Str(col_text(st.ptr, 10)));
            out.push(JsonValue::Object(m));
        }
        Ok(out)
    }

    pub fn build_run_analytics(&self, run_id: &str) -> Result<JsonValue, String> {
        let (run_obj, env_obj) = {
            let g = self.raw.lock().map_err(|_| "Mutex DB empoisonné")?;
            let st = prepare_and_bind(
                g.ptr,
                "SELECT run_id, name, status, config_fingerprint, env_json, created_at, updated_at, finished_at FROM runs WHERE run_id = ?",
                &[BindVal::Text(run_id)],
            )
            .map_err(|(_, m)| m)?;
            if unsafe { sqlite3_step(st.ptr) } != SQLITE_ROW {
                return Err(format!("Run introuvable: {run_id}"));
            }
            let mut r = BTreeMap::new();
            r.insert("run_id".into(), JsonValue::Str(col_text(st.ptr, 0)));
            r.insert("name".into(), JsonValue::Str(col_text(st.ptr, 1)));
            r.insert("status".into(), JsonValue::Str(col_text(st.ptr, 2)));
            r.insert(
                "config_fingerprint".into(),
                JsonValue::Str(col_text(st.ptr, 3)),
            );
            let env_j = json::parse_strict(&col_text(st.ptr, 4))
                .unwrap_or_else(|_| JsonValue::Object(BTreeMap::new()));
            r.insert("created_at".into(), json_opt_f64(col_opt_f64(st.ptr, 5)));
            r.insert("updated_at".into(), json_opt_f64(col_opt_f64(st.ptr, 6)));
            r.insert("finished_at".into(), json_opt_f64(col_opt_f64(st.ptr, 7)));
            (JsonValue::Object(r), env_j)
        };

        let model_runs = self.get_model_runs(run_id)?;
        let all_items = self.get_item_rows(run_id, None)?;

        let mut items_by_model: BTreeMap<&str, Vec<&JsonValue>> = BTreeMap::new();
        let mut tasks_seen: Vec<String> = Vec::new();
        for row in &all_items {
            if let Some(mid) = row.get("model_id").and_then(JsonValue::as_str) {
                items_by_model.entry(mid).or_default().push(row);
            }
            if let Some(tn) = row.get("task_name").and_then(JsonValue::as_str) {
                if !tasks_seen.iter().any(|x| x == tn) {
                    tasks_seen.push(tn.to_string());
                }
            }
        }

        let mut models_summary = Vec::with_capacity(model_runs.len());
        for mr in &model_runs {
            let mid = mr
                .get("model_id")
                .and_then(JsonValue::as_str)
                .unwrap_or("?");
            let m_cfg = mr.get("model_config");
            let m_items = items_by_model.get(mid).map(Vec::as_slice).unwrap_or(&[]);
            let mut by_task: BTreeMap<&str, Vec<&JsonValue>> = BTreeMap::new();
            let mut ttft_vals = Vec::with_capacity(m_items.len());
            let mut lat_vals = Vec::with_capacity(m_items.len());
            let mut gen_tps = Vec::with_capacity(m_items.len());
            let mut prompt_tps = Vec::with_capacity(m_items.len());
            let mut err_cnt = 0usize;
            let mut comp_cnt = 0usize;
            let mut pass_cnt = 0usize;

            for &it in m_items {
                if let Some(tn) = it.get("task_name").and_then(JsonValue::as_str) {
                    by_task.entry(tn).or_default().push(it);
                }
                let st = it.get("status").and_then(JsonValue::as_str).unwrap_or("");
                if st == "completed" {
                    comp_cnt += 1;
                    if let Some(v) = it.get("ttft_ms").and_then(JsonValue::as_f64) {
                        ttft_vals.push(v);
                    }
                    if let Some(v) = it.get("total_ms").and_then(JsonValue::as_f64) {
                        lat_vals.push(v);
                    }
                    if let Some(v) = it.get("gen_tok_s").and_then(JsonValue::as_f64) {
                        gen_tps.push(v);
                    }
                    if let Some(v) = it.get("prompt_tok_s").and_then(JsonValue::as_f64) {
                        prompt_tps.push(v);
                    }
                } else if matches!(st, "error" | "timeout" | "truncated") {
                    err_cnt += 1;
                }
                if it.get("passed").and_then(JsonValue::as_bool) == Some(true) {
                    pass_cnt += 1;
                }
            }

            let mut task_summaries = BTreeMap::new();
            let mut task_json = BTreeMap::new();
            for t in &tasks_seen {
                let rows = by_task.get(t.as_str()).map(Vec::as_slice).unwrap_or(&[]);
                let ts = summarize_task_row_refs(t, rows);
                task_json.insert(t.clone(), ts.to_json());
                task_summaries.insert(t.clone(), ts);
            }
            let composite = compute_composite_score(&task_summaries);

            let mut ms = BTreeMap::new();
            ms.insert("model_id".into(), JsonValue::Str(mid.to_string()));
            ms.insert(
                "quantization".into(),
                JsonValue::Str(
                    m_cfg
                        .and_then(|c| c.get("quantization"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("unknown")
                        .into(),
                ),
            );
            ms.insert(
                "model_path".into(),
                JsonValue::Str(
                    m_cfg
                        .and_then(|c| c.get("model_path"))
                        .and_then(JsonValue::as_str)
                        .unwrap_or("")
                        .into(),
                ),
            );
            ms.insert(
                "status".into(),
                mr.get("status")
                    .cloned()
                    .unwrap_or(JsonValue::Str("unknown".into())),
            );
            ms.insert(
                "startup_ms".into(),
                mr.get("startup_ms").cloned().unwrap_or(JsonValue::Null),
            );
            ms.insert(
                "warmup_ms".into(),
                mr.get("warmup_ms")
                    .cloned()
                    .unwrap_or(JsonValue::Array(Vec::new())),
            );
            ms.insert(
                "peak_ram_mb".into(),
                mr.get("peak_ram_mb").cloned().unwrap_or(JsonValue::Null),
            );
            ms.insert(
                "peak_vram_mb".into(),
                mr.get("peak_vram_mb").cloned().unwrap_or(JsonValue::Null),
            );
            ms.insert(
                "ram_source".into(),
                mr.get("ram_source")
                    .cloned()
                    .unwrap_or(JsonValue::Str("unavailable".into())),
            );
            ms.insert(
                "vram_source".into(),
                mr.get("vram_source")
                    .cloned()
                    .unwrap_or(JsonValue::Str("unavailable".into())),
            );
            ms.insert(
                "restart_count".into(),
                mr.get("restart_count")
                    .cloned()
                    .unwrap_or(JsonValue::Int(0)),
            );
            ms.insert(
                "error_message".into(),
                mr.get("error_message")
                    .cloned()
                    .unwrap_or(JsonValue::Str(String::new())),
            );
            ms.insert("total_items".into(), JsonValue::Int(m_items.len() as i64));
            ms.insert("completed_items".into(), JsonValue::Int(comp_cnt as i64));
            ms.insert("passed_items".into(), JsonValue::Int(pass_cnt as i64));
            ms.insert("error_items".into(), JsonValue::Int(err_cnt as i64));
            ms.insert("composite_score".into(), json_opt_f64(composite));
            ms.insert(
                "ttft_stats".into(),
                compute_distribution_stats(&ttft_vals).to_json(),
            );
            ms.insert(
                "latency_stats".into(),
                compute_distribution_stats(&lat_vals).to_json(),
            );
            ms.insert(
                "gen_tok_s_stats".into(),
                compute_distribution_stats(&gen_tps).to_json(),
            );
            ms.insert(
                "prompt_tok_s_stats".into(),
                compute_distribution_stats(&prompt_tps).to_json(),
            );
            ms.insert(
                "ttft_samples".into(),
                JsonValue::Array(ttft_vals.into_iter().map(JsonValue::Float).collect()),
            );
            ms.insert(
                "latency_samples".into(),
                JsonValue::Array(lat_vals.into_iter().map(JsonValue::Float).collect()),
            );
            ms.insert("tasks".into(), JsonValue::Object(task_json));
            models_summary.push(JsonValue::Object(ms));
        }

        let mut grouped: BTreeMap<(&str, &str), BTreeMap<&str, &JsonValue>> = BTreeMap::new();
        for it in &all_items {
            let tn = it
                .get("task_name")
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let iid = it.get("item_id").and_then(JsonValue::as_str).unwrap_or("");
            let mid = it.get("model_id").and_then(JsonValue::as_str).unwrap_or("");
            grouped.entry((tn, iid)).or_default().insert(mid, it);
        }
        let mut failed_questions = Vec::new();
        for ((tn, iid), per_m) in grouped {
            let any_fail = per_m.values().any(|m| {
                m.get("passed").and_then(JsonValue::as_bool) != Some(true)
                    || m.get("status").and_then(JsonValue::as_str) != Some("completed")
            });
            if !any_fail {
                continue;
            }
            let (prompt_val, expected_val) = match per_m.values().next() {
                Some(s) => (
                    s.get("prompt")
                        .cloned()
                        .unwrap_or(JsonValue::Str(String::new())),
                    s.get("expected")
                        .cloned()
                        .unwrap_or(JsonValue::Str(String::new())),
                ),
                None => (JsonValue::Str(String::new()), JsonValue::Str(String::new())),
            };
            let mut models_map = BTreeMap::new();
            for (mid, md) in per_m {
                let mut e = BTreeMap::new();
                for k in [
                    "output",
                    "passed",
                    "score",
                    "status",
                    "error_category",
                    "error_message",
                    "ttft_ms",
                    "total_ms",
                    "diagnostics",
                ] {
                    e.insert(k.into(), md.get(k).cloned().unwrap_or(JsonValue::Null));
                }
                models_map.insert(mid.to_string(), JsonValue::Object(e));
            }
            let mut fq = BTreeMap::new();
            fq.insert("task_name".into(), JsonValue::Str(tn.to_string()));
            fq.insert("item_id".into(), JsonValue::Str(iid.to_string()));
            fq.insert("prompt".into(), prompt_val);
            fq.insert("expected".into(), expected_val);
            fq.insert("models".into(), JsonValue::Object(models_map));
            failed_questions.push(JsonValue::Object(fq));
        }

        let mut root = BTreeMap::new();
        root.insert("run".into(), run_obj);
        root.insert("env".into(), env_obj);
        root.insert(
            "tasks".into(),
            JsonValue::Array(tasks_seen.into_iter().map(JsonValue::Str).collect()),
        );
        root.insert("models".into(), JsonValue::Array(models_summary));
        root.insert(
            "failed_questions".into(),
            JsonValue::Array(failed_questions),
        );
        root.insert(
            "total_records".into(),
            JsonValue::Int(all_items.len() as i64),
        );
        Ok(JsonValue::Object(root))
    }

    /// Utilitaire bas niveau pour tester une violation FK ou exécuter un SQL arbitraire en test.
    pub fn exec_sql_for_test(&self, sql: &str) -> Result<(), String> {
        let g = self.raw.lock().map_err(|_| "Mutex DB empoisonné")?;
        exec_raw(g.ptr, sql).map_err(|(_, m)| m)
    }
}

impl Drop for BenchmarkStorage {
    fn drop(&mut self) {
        self.checkpoint();
    }
}

pub fn make_error_result(
    task_name: &str,
    item_id: &str,
    prompt: &str,
    expected: &str,
    category: ErrorCategory,
    message: &str,
) -> EvaluationResult {
    EvaluationResult {
        item_id: item_id.to_string(),
        task_name: task_name.to_string(),
        prompt: prompt.to_string(),
        expected: expected.to_string(),
        output: String::new(),
        passed: false,
        score: 0.0,
        status: ItemStatus::Error,
        error_category: category,
        error_message: message.to_string(),
        timings: crate::types::TimingMetrics::default(),
        diagnostics: BTreeMap::new(),
    }
}
