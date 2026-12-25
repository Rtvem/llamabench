//! Wrappers Rust sûrs autour de la bibliothèque assembleur x86_64 (`asm/syscalls_x86_64.S` et `asm/kernels_x86_64.S`).

use std::ffi::{c_int, c_void};
use std::io;
use std::sync::atomic::{AtomicBool, Ordering};

pub const SIGINT: i32 = 2;
pub const SIGKILL: i32 = 9;
pub const SIGTERM: i32 = 15;

pub const RLIMIT_CPU: u32 = 0;
pub const RLIMIT_FSIZE: u32 = 1;
pub const RLIMIT_NOFILE: u32 = 7;
pub const RLIMIT_AS: u32 = 9;

pub const F_GETFL: c_int = 3;
pub const F_SETFL: c_int = 4;
pub const O_NONBLOCK: c_int = 0x800;

static STOP_REQUESTED: AtomicBool = AtomicBool::new(false);

extern "C" {
    fn lb_sys_getpid() -> i32;
    fn lb_sys_setsid() -> i64;
    fn lb_sys_kill(pid_or_neg_pgid: i32, sig: i32) -> i64;
    fn lb_sys_prctl_pdeathsig(sig: i32) -> i64;
    fn lb_sys_setrlimit(resource: u32, soft: u64, hard: u64) -> i64;
    fn lb_sys_clock_monotonic_ns() -> u64;
    fn lb_rdtscp(aux_out: *mut u32) -> u64;
    fn lb_lfence();
    fn lb_exit_group(code: i32) -> !;

    fn lb_simd_find_byte(ptr: *const u8, len: usize, needle: u8) -> usize;
    fn lb_simd_has_nul(ptr: *const u8, len: usize) -> u8;
    fn lb_simd_sum_neg_logprobs(ptr: *const f64, len: usize) -> f64;
    fn lb_fnv1a64(ptr: *const u8, len: usize) -> u64;

    fn signal(sig: c_int, handler: extern "C" fn(c_int)) -> usize;
    fn pipe(fds: *mut c_int) -> c_int;
    fn close(fd: c_int) -> c_int;
    fn read(fd: c_int, buf: *mut c_void, count: usize) -> isize;
    fn fcntl(fd: c_int, cmd: c_int, ...) -> c_int;
}

extern "C" fn on_stop_signal(_sig: c_int) {
    STOP_REQUESTED.store(true, Ordering::SeqCst);
}

/// Installe les gestionnaires SIGINT / SIGTERM basés sur `AtomicBool` (async-signal-safe).
pub fn install_stop_signal_handlers() {
    STOP_REQUESTED.store(false, Ordering::SeqCst);
    unsafe {
        let _ = signal(SIGINT, on_stop_signal);
        let _ = signal(SIGTERM, on_stop_signal);
    }
}

pub fn reset_stop_flag() {
    STOP_REQUESTED.store(false, Ordering::SeqCst);
}

pub fn stop_requested() -> bool {
    STOP_REQUESTED.load(Ordering::SeqCst)
}

pub fn request_stop() {
    STOP_REQUESTED.store(true, Ordering::SeqCst);
}

/// PID courant via syscall x86_64 #39.
#[inline]
pub fn getpid() -> i32 {
    unsafe { lb_sys_getpid() }
}

/// Crée une nouvelle session/PGID via syscall x86_64 #112 (async-signal-safe pour `pre_exec`).
#[inline]
pub fn setsid() -> io::Result<i64> {
    let ret = unsafe { lb_sys_setsid() };
    if ret < 0 {
        Err(io::Error::from_raw_os_error((-ret) as i32))
    } else {
        Ok(ret)
    }
}

/// Envoie un signal à un PID ou groupe de processus (`-pgid`) via syscall x86_64 #62.
#[inline]
pub fn kill_raw(pid_or_neg_pgid: i32, sig: i32) -> i64 {
    unsafe { lb_sys_kill(pid_or_neg_pgid, sig) }
}

/// Envoie un signal à un groupe de processus entier (`-pgid`), en ignorant ESRCH/EPERM.
#[inline]
pub fn kill_pgid(pgid: i32, sig: i32) {
    if pgid > 0 {
        let _ = kill_raw(-pgid, sig);
    }
}

/// Configure `PR_SET_PDEATHSIG` via syscall x86_64 #157 (tue l'enfant si le parent meurt).
#[inline]
pub fn set_pdeathsig(sig: i32) -> io::Result<()> {
    let ret = unsafe { lb_sys_prctl_pdeathsig(sig) };
    if ret < 0 {
        Err(io::Error::from_raw_os_error((-ret) as i32))
    } else {
        Ok(())
    }
}

/// Configure une limite ressource via syscall x86_64 #160.
#[inline]
pub fn setrlimit(resource: u32, soft: u64, hard: u64) -> io::Result<()> {
    let ret = unsafe { lb_sys_setrlimit(resource, soft, hard) };
    if ret < 0 {
        Err(io::Error::from_raw_os_error((-ret) as i32))
    } else {
        Ok(())
    }
}

/// Horloge monotone en nanosecondes via syscall x86_64 #228 (`CLOCK_MONOTONIC`).
#[inline]
pub fn monotonic_ns() -> u64 {
    unsafe { lb_sys_clock_monotonic_ns() }
}

/// Horloge monotone en millisecondes (f64).
#[inline]
pub fn monotonic_ms() -> f64 {
    monotonic_ns() as f64 / 1_000_000.0
}

/// Compteur matériel sérialisé `RDTSCP` + identifiant CPU (`IA32_TSC_AUX`).
#[inline]
pub fn rdtscp() -> (u64, u32) {
    let mut aux: u32 = 0;
    let tsc = unsafe { lb_rdtscp(&mut aux as *mut u32) };
    (tsc, aux)
}

/// Barrière `LFENCE`.
#[inline]
pub fn lfence() {
    unsafe { lb_lfence() }
}

/// Arrêt brutal immédiat via syscall `exit_group` (231) — simule un crash type SIGKILL/OOM.
pub fn exit_immediate(code: i32) -> ! {
    unsafe { lb_exit_group(code) }
}

/// Recherche vectorisée SSE2 du premier octet `needle` dans `haystack`.
#[inline]
pub fn simd_find_byte(haystack: &[u8], needle: u8) -> Option<usize> {
    if haystack.is_empty() {
        return None;
    }
    let idx = unsafe { lb_simd_find_byte(haystack.as_ptr(), haystack.len(), needle) };
    if idx < haystack.len() {
        Some(idx)
    } else {
        None
    }
}

/// Détection vectorisée SSE2 de présence d'octet NUL (`0x00`).
#[inline]
pub fn simd_has_nul(bytes: &[u8]) -> bool {
    if bytes.is_empty() {
        return false;
    }
    unsafe { lb_simd_has_nul(bytes.as_ptr(), bytes.len()) != 0 }
}

/// Somme vectorisée SSE2 des NLL `-min(0.0, lp)` sur un tableau `f64`.
#[inline]
pub fn simd_sum_neg_logprobs(logprobs: &[f64]) -> f64 {
    if logprobs.is_empty() {
        return 0.0;
    }
    unsafe { lb_simd_sum_neg_logprobs(logprobs.as_ptr(), logprobs.len()) }
}

/// Hash FNV-1a 64-bit implémenté en assembleur x86_64.
#[inline]
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    unsafe { lb_fnv1a64(bytes.as_ptr(), bytes.len()) }
}

/// Crée une paire de descripteurs pipe `(read_fd, write_fd)`.
pub fn create_pipe() -> io::Result<(i32, i32)> {
    let mut fds: [c_int; 2] = [-1, -1];
    let rc = unsafe { pipe(fds.as_mut_ptr()) };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok((fds[0], fds[1]))
}

/// Ferme un FD brut.
pub fn close_fd(fd: i32) {
    if fd >= 0 {
        unsafe {
            let _ = close(fd);
        }
    }
}

/// Passe un FD en mode non bloquant.
pub fn set_nonblocking(fd: i32) -> io::Result<()> {
    let flags = unsafe { fcntl(fd, F_GETFL) };
    if flags < 0 {
        return Err(io::Error::last_os_error());
    }
    let rc = unsafe { fcntl(fd, F_SETFL, flags | O_NONBLOCK) };
    if rc < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// Lit tout le contenu disponible (borné) depuis un FD pipe non bloquant.
pub fn read_fd_bounded(fd: i32, max_bytes: usize) -> Vec<u8> {
    let mut out = Vec::new();
    let mut buf = [0u8; 4096];
    while out.len() < max_bytes {
        let to_read = buf.len().min(max_bytes - out.len());
        let n = unsafe { read(fd, buf.as_mut_ptr() as *mut c_void, to_read) };
        if n > 0 {
            out.extend_from_slice(&buf[..n as usize]);
        } else if n == 0 {
            break;
        } else {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::WouldBlock || err.kind() == io::ErrorKind::Interrupted {
                break;
            }
            break;
        }
    }
    out
}

/// Marque un FD comme héritable (retire `FD_CLOEXEC`) afin de le transmettre via `exec`.
pub fn set_inheritable(fd: i32) -> io::Result<()> {
    const F_GETFD: c_int = 1;
    const F_SETFD: c_int = 2;
    const FD_CLOEXEC: c_int = 1;
    let flags = unsafe { fcntl(fd, F_GETFD) };
    if flags < 0 {
        return Err(io::Error::last_os_error());
    }
    let rc = unsafe { fcntl(fd, F_SETFD, flags & !FD_CLOEXEC) };
    if rc < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}
