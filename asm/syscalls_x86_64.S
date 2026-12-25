.intel_syntax noprefix
.text

/* i32 lb_sys_getpid(void) — Linux x86_64 syscall 39 */
.global lb_sys_getpid
.type lb_sys_getpid, @function
lb_sys_getpid:
    mov rax, 39
    syscall
    ret
.size lb_sys_getpid, .-lb_sys_getpid

/* i64 lb_sys_setsid(void) — Linux x86_64 syscall 112 (async-signal-safe) */
.global lb_sys_setsid
.type lb_sys_setsid, @function
lb_sys_setsid:
    mov rax, 112
    syscall
    ret
.size lb_sys_setsid, .-lb_sys_setsid

/* i64 lb_sys_kill(i32 pid_or_neg_pgid, i32 sig) — Linux x86_64 syscall 62 */
.global lb_sys_kill
.type lb_sys_kill, @function
lb_sys_kill:
    movsxd rdi, edi
    movsxd rsi, esi
    mov rax, 62
    syscall
    ret
.size lb_sys_kill, .-lb_sys_kill

/* i64 lb_sys_prctl_pdeathsig(i32 sig) — Linux x86_64 syscall 157, PR_SET_PDEATHSIG = 1 */
.global lb_sys_prctl_pdeathsig
.type lb_sys_prctl_pdeathsig, @function
lb_sys_prctl_pdeathsig:
    movsxd rsi, edi
    mov rdi, 1
    xor rdx, rdx
    xor r10, r10
    xor r8, r8
    mov rax, 157
    syscall
    ret
.size lb_sys_prctl_pdeathsig, .-lb_sys_prctl_pdeathsig

/* i64 lb_sys_setrlimit(u32 resource, u64 soft, u64 hard) — Linux x86_64 syscall 160 */
.global lb_sys_setrlimit
.type lb_sys_setrlimit, @function
lb_sys_setrlimit:
    sub rsp, 16
    mov [rsp], rsi
    mov [rsp + 8], rdx
    mov edi, edi
    mov rsi, rsp
    mov rax, 160
    syscall
    add rsp, 16
    ret
.size lb_sys_setrlimit, .-lb_sys_setrlimit

/* u64 lb_sys_clock_monotonic_ns(void) — Linux x86_64 syscall 228, CLOCK_MONOTONIC = 1 */
.global lb_sys_clock_monotonic_ns
.type lb_sys_clock_monotonic_ns, @function
lb_sys_clock_monotonic_ns:
    sub rsp, 16
    mov rdi, 1
    mov rsi, rsp
    mov rax, 228
    syscall
    test rax, rax
    js .Lclock_err
    mov rax, [rsp]
    imul rax, rax, 1000000000
    add rax, [rsp + 8]
    add rsp, 16
    ret
.Lclock_err:
    xor eax, eax
    add rsp, 16
    ret
.size lb_sys_clock_monotonic_ns, .-lb_sys_clock_monotonic_ns

/* u64 lb_rdtscp(u32 *aux_out) — serialized hardware timestamp counter */
.global lb_rdtscp
.type lb_rdtscp, @function
lb_rdtscp:
    rdtscp
    test rdi, rdi
    jz .Lrdtscp_no_aux
    mov [rdi], ecx
.Lrdtscp_no_aux:
    shl rdx, 32
    or rax, rdx
    ret
.size lb_rdtscp, .-lb_rdtscp

/* void lb_lfence(void) — load serialization barrier */
.global lb_lfence
.type lb_lfence, @function
lb_lfence:
    lfence
    ret
.size lb_lfence, .-lb_lfence

/* void lb_exit_group(i32 code) — immediate process termination syscall 231 */
.global lb_exit_group
.type lb_exit_group, @function
lb_exit_group:
    movsxd rdi, edi
    mov rax, 231
    syscall
    hlt
.size lb_exit_group, .-lb_exit_group

.section .note.GNU-stack,"",@progbits
