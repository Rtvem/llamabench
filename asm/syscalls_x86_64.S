.intel_syntax noprefix

.bss
.p2align 2
.global lb_cpu_caps
lb_cpu_caps:
    .byte 0

.text

/* u8 lb_cpu_has_avx2_bmi2(void)
 * Detects OSXSAVE + AVX + YMM OS state + BMI1 + AVX2 + BMI2, cached in lb_cpu_caps.
 * Returns 1 if supported, 0 otherwise. */
.global lb_cpu_has_avx2_bmi2
.type lb_cpu_has_avx2_bmi2, @function
lb_cpu_has_avx2_bmi2:
    movzx eax, byte ptr [rip + lb_cpu_caps]
    test eax, eax
    jnz .Lcaps_cached
    push rbx

    xor eax, eax
    cpuid
    cmp eax, 7
    jb .Lcaps_no

    mov eax, 1
    xor ecx, ecx
    cpuid
    and ecx, 0x18000000          /* OSXSAVE (27) | AVX (28) */
    cmp ecx, 0x18000000
    jne .Lcaps_no

    xor ecx, ecx
    xgetbv
    and eax, 6                   /* XMM (1) | YMM (2) */
    cmp eax, 6
    jne .Lcaps_no

    mov eax, 7
    xor ecx, ecx
    cpuid
    and ebx, 0x00000128          /* BMI1 (3) | AVX2 (5) | BMI2 (8) */
    cmp ebx, 0x00000128
    jne .Lcaps_no

    mov byte ptr [rip + lb_cpu_caps], 2
    mov eax, 1
    pop rbx
    ret

.Lcaps_no:
    mov byte ptr [rip + lb_cpu_caps], 1
    xor eax, eax
    pop rbx
    ret

.Lcaps_cached:
    cmp eax, 2
    sete al
    movzx eax, al
    ret
.size lb_cpu_has_avx2_bmi2, .-lb_cpu_has_avx2_bmi2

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

/* i32 lb_sys_poll_fd(i32 fd, i32 timeout_ms) — Linux x86_64 syscall 7 (POLLIN|POLLHUP = 0x11) */
.global lb_sys_poll_fd
.type lb_sys_poll_fd, @function
lb_sys_poll_fd:
    sub rsp, 16
    mov dword ptr [rsp], edi
    mov word ptr [rsp + 4], 0x0011
    mov word ptr [rsp + 6], 0
    movsxd rdx, esi
    mov rdi, rsp
    mov esi, 1
    mov eax, 7
    syscall
    add rsp, 16
    ret
.size lb_sys_poll_fd, .-lb_sys_poll_fd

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
