.intel_syntax noprefix
.text

/* usize lb_simd_find_byte(const u8 *ptr, usize len, u8 needle)
 * Pure SSE2 scanner (16 bytes/iter + scalar tail). Returns len if not found. */
.global lb_simd_find_byte
.type lb_simd_find_byte, @function
lb_simd_find_byte:
    test rsi, rsi
    jz .Lfind_not_found
    xor rax, rax
    movzx r8d, dl
    movd xmm1, r8d
    punpcklbw xmm1, xmm1
    punpcklwd xmm1, xmm1
    pshufd xmm1, xmm1, 0

.Lfind_vec_loop:
    mov rcx, rsi
    sub rcx, rax
    cmp rcx, 16
    jb .Lfind_scalar
    movdqu xmm0, [rdi + rax]
    pcmpeqb xmm0, xmm1
    pmovmskb r9d, xmm0
    test r9d, r9d
    jnz .Lfind_hit
    add rax, 16
    jmp .Lfind_vec_loop

.Lfind_hit:
    bsf r9d, r9d
    add rax, r9
    ret

.Lfind_scalar:
    cmp rax, rsi
    jae .Lfind_not_found
    cmp byte ptr [rdi + rax], dl
    je .Lfind_done
    inc rax
    jmp .Lfind_scalar

.Lfind_not_found:
    mov rax, rsi
.Lfind_done:
    ret
.size lb_simd_find_byte, .-lb_simd_find_byte

/* u8 lb_simd_has_nul(const u8 *ptr, usize len)
 * Pure SSE2 NUL byte detector. Returns 1 if any 0x00 byte is found, else 0. */
.global lb_simd_has_nul
.type lb_simd_has_nul, @function
lb_simd_has_nul:
    test rsi, rsi
    jz .Lnul_no
    xor rax, rax
    pxor xmm1, xmm1

.Lnul_vec_loop:
    mov rcx, rsi
    sub rcx, rax
    cmp rcx, 16
    jb .Lnul_scalar
    movdqu xmm0, [rdi + rax]
    pcmpeqb xmm0, xmm1
    pmovmskb r9d, xmm0
    test r9d, r9d
    jnz .Lnul_yes
    add rax, 16
    jmp .Lnul_vec_loop

.Lnul_scalar:
    cmp rax, rsi
    jae .Lnul_no
    cmp byte ptr [rdi + rax], 0
    je .Lnul_yes
    inc rax
    jmp .Lnul_scalar

.Lnul_yes:
    mov eax, 1
    ret
.Lnul_no:
    xor eax, eax
    ret
.size lb_simd_has_nul, .-lb_simd_has_nul

/* f64 lb_simd_sum_neg_logprobs(const f64 *ptr, usize len)
 * SSE2 kernel accumulating sum(-min(0.0, lp)) across f64 array (2 lanes/iter + tail). */
.global lb_simd_sum_neg_logprobs
.type lb_simd_sum_neg_logprobs, @function
lb_simd_sum_neg_logprobs:
    xorpd xmm0, xmm0
    xorpd xmm1, xmm1
    test rsi, rsi
    jz .Llp_done
    xor rax, rax

.Llp_vec_loop:
    mov rcx, rsi
    sub rcx, rax
    cmp rcx, 2
    jb .Llp_tail
    movupd xmm2, [rdi + rax * 8]
    minpd xmm2, xmm1
    subpd xmm0, xmm2
    add rax, 2
    jmp .Llp_vec_loop

.Llp_tail:
    movapd xmm3, xmm0
    unpckhpd xmm3, xmm3
    addsd xmm0, xmm3
    cmp rax, rsi
    jae .Llp_done
    movsd xmm2, [rdi + rax * 8]
    minsd xmm2, xmm1
    subsd xmm0, xmm2
.Llp_done:
    ret
.size lb_simd_sum_neg_logprobs, .-lb_simd_sum_neg_logprobs

/* u64 lb_fnv1a64(const u8 *ptr, usize len) — FNV-1a 64-bit hash */
.global lb_fnv1a64
.type lb_fnv1a64, @function
lb_fnv1a64:
    movabs rax, 0xcbf29ce484222325
    movabs r8, 0x00000100000001b3
    test rsi, rsi
    jz .Lfnv_done
    xor rcx, rcx
.Lfnv_loop:
    movzx r9d, byte ptr [rdi + rcx]
    xor rax, r9
    imul rax, r8
    inc rcx
    cmp rcx, rsi
    jb .Lfnv_loop
.Lfnv_done:
    ret
.size lb_fnv1a64, .-lb_fnv1a64

.section .note.GNU-stack,"",@progbits
