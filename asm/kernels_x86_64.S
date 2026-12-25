.intel_syntax noprefix

.section .rodata
.p2align 5
.Ljson_1f:
    .fill 32, 1, 0x1f
.p2align 5
.Ljson_22:
    .fill 32, 1, 0x22
.p2align 5
.Ljson_5c:
    .fill 32, 1, 0x5c
.p2align 5
.Lhtml_3c:
    .fill 32, 1, 0x3c
.p2align 5
.Lhtml_3e:
    .fill 32, 1, 0x3e
.p2align 5
.Lhtml_26:
    .fill 32, 1, 0x26
.p2align 5
.Lhtml_22:
    .fill 32, 1, 0x22
.p2align 5
.Lhtml_27:
    .fill 32, 1, 0x27

.text

/* Helper macro to ensure lb_cpu_caps is initialized while preserving rdi/rsi/rdx.
 * Leaves caps value (1 = SSE2, 2 = AVX2+BMI1+BMI2) in eax. */
.macro LB_CHECK_CAPS sse_label
    movzx eax, byte ptr [rip + lb_cpu_caps]
    cmp eax, 2
    je 1f
    cmp eax, 1
    je \sse_label
    push rdi
    push rsi
    push rdx
    call lb_cpu_has_avx2_bmi2
    pop rdx
    pop rsi
    pop rdi
    test eax, eax
    jz \sse_label
1:
.endm

/* =========================================================================
 * usize lb_simd_find_byte(const u8 *ptr, usize len, u8 needle)
 * Short-slice fast exit (<16B), AVX2 64B/iter + 32B tail + scalar tail; SSE2 fallback.
 * Returns len if not found.
 * ========================================================================= */
.p2align 4
.global lb_simd_find_byte
.type lb_simd_find_byte, @function
lb_simd_find_byte:
    test rsi, rsi
    jz .Lfb_not_found
    cmp rsi, 16
    jb .Lfb_short_scalar
    LB_CHECK_CAPS .Lfb_sse

    /* AVX2 path */
    xor rax, rax
    movzx r8d, dl
    vmovd xmm1, r8d
    vpbroadcastb ymm1, xmm1

.p2align 4
.Lfb_avx_64:
    mov rcx, rsi
    sub rcx, rax
    cmp rcx, 64
    jb .Lfb_avx_32
    vmovdqu ymm0, [rdi + rax]
    vmovdqu ymm2, [rdi + rax + 32]
    vpcmpeqb ymm0, ymm0, ymm1
    vpcmpeqb ymm2, ymm2, ymm1
    vpor ymm3, ymm0, ymm2
    vpmovmskb r9d, ymm3
    test r9d, r9d
    jnz .Lfb_avx_hit64
    add rax, 64
    jmp .Lfb_avx_64

.Lfb_avx_hit64:
    vpmovmskb r9d, ymm0
    test r9d, r9d
    jnz .Lfb_avx_hit_lo
    vpmovmskb r9d, ymm2
    tzcnt r9d, r9d
    add rax, 32
    add rax, r9
    vzeroupper
    ret

.Lfb_avx_hit_lo:
    tzcnt r9d, r9d
    add rax, r9
    vzeroupper
    ret

.Lfb_avx_32:
    cmp rcx, 32
    jb .Lfb_avx_scalar
    vmovdqu ymm0, [rdi + rax]
    vpcmpeqb ymm0, ymm0, ymm1
    vpmovmskb r9d, ymm0
    test r9d, r9d
    jnz .Lfb_avx_hit_lo
    add rax, 32

.Lfb_avx_scalar:
    cmp rax, rsi
    jae .Lfb_avx_miss
    cmp byte ptr [rdi + rax], dl
    je .Lfb_avx_done
    inc rax
    jmp .Lfb_avx_scalar

.Lfb_avx_miss:
    mov rax, rsi
.Lfb_avx_done:
    vzeroupper
    ret

/* SSE2 fallback */
.Lfb_sse:
    xor rax, rax
    movzx r8d, dl
    movd xmm1, r8d
    punpcklbw xmm1, xmm1
    punpcklwd xmm1, xmm1
    pshufd xmm1, xmm1, 0

.p2align 4
.Lfb_sse_loop:
    mov rcx, rsi
    sub rcx, rax
    cmp rcx, 16
    jb .Lfb_sse_scalar
    movdqu xmm0, [rdi + rax]
    pcmpeqb xmm0, xmm1
    pmovmskb r9d, xmm0
    test r9d, r9d
    jnz .Lfb_sse_hit
    add rax, 16
    jmp .Lfb_sse_loop

.Lfb_sse_hit:
    bsf r9d, r9d
    add rax, r9
    ret

.Lfb_short_scalar:
    xor rax, rax
.Lfb_sse_scalar:
    cmp rax, rsi
    jae .Lfb_not_found
    cmp byte ptr [rdi + rax], dl
    je .Lfb_done
    inc rax
    jmp .Lfb_sse_scalar

.Lfb_not_found:
    mov rax, rsi
.Lfb_done:
    ret
.size lb_simd_find_byte, .-lb_simd_find_byte

/* =========================================================================
 * u8 lb_simd_has_nul(const u8 *ptr, usize len)
 * Short-slice fast exit (<16B), AVX2 64B/iter (vpminub trick) + 32B tail; SSE2 fallback.
 * ========================================================================= */
.p2align 4
.global lb_simd_has_nul
.type lb_simd_has_nul, @function
lb_simd_has_nul:
    test rsi, rsi
    jz .Lnul_no
    cmp rsi, 16
    jb .Lnul_short_scalar
    LB_CHECK_CAPS .Lnul_sse

    /* AVX2 path */
    xor rax, rax
    vpxor ymm1, ymm1, ymm1

.p2align 4
.Lnul_avx_64:
    mov rcx, rsi
    sub rcx, rax
    cmp rcx, 64
    jb .Lnul_avx_32
    vmovdqu ymm0, [rdi + rax]
    vmovdqu ymm2, [rdi + rax + 32]
    vpminub ymm0, ymm0, ymm2
    vpcmpeqb ymm0, ymm0, ymm1
    vpmovmskb r9d, ymm0
    test r9d, r9d
    jnz .Lnul_avx_yes
    add rax, 64
    jmp .Lnul_avx_64

.Lnul_avx_32:
    cmp rcx, 32
    jb .Lnul_avx_scalar
    vmovdqu ymm0, [rdi + rax]
    vpcmpeqb ymm0, ymm0, ymm1
    vpmovmskb r9d, ymm0
    test r9d, r9d
    jnz .Lnul_avx_yes
    add rax, 32

.Lnul_avx_scalar:
    cmp rax, rsi
    jae .Lnul_avx_no
    cmp byte ptr [rdi + rax], 0
    je .Lnul_avx_yes
    inc rax
    jmp .Lnul_avx_scalar

.Lnul_avx_yes:
    vzeroupper
    mov eax, 1
    ret
.Lnul_avx_no:
    vzeroupper
    xor eax, eax
    ret

/* SSE2 fallback */
.Lnul_sse:
    xor rax, rax
    pxor xmm1, xmm1

.p2align 4
.Lnul_sse_loop:
    mov rcx, rsi
    sub rcx, rax
    cmp rcx, 16
    jb .Lnul_sse_scalar
    movdqu xmm0, [rdi + rax]
    pcmpeqb xmm0, xmm1
    pmovmskb r9d, xmm0
    test r9d, r9d
    jnz .Lnul_yes
    add rax, 16
    jmp .Lnul_sse_loop

.Lnul_short_scalar:
    xor rax, rax
.Lnul_sse_scalar:
    cmp rax, rsi
    jae .Lnul_no
    cmp byte ptr [rdi + rax], 0
    je .Lnul_yes
    inc rax
    jmp .Lnul_sse_scalar

.Lnul_yes:
    mov eax, 1
    ret
.Lnul_no:
    xor eax, eax
    ret
.size lb_simd_has_nul, .-lb_simd_has_nul

/* =========================================================================
 * f64 lb_simd_sum_neg_logprobs(const f64 *ptr, usize len)
 * AVX2 8 f64/iter dual accumulator + 4 tail + scalar tail; SSE2 fallback.
 * Computes sum(-min(0.0, lp)).
 * ========================================================================= */
.p2align 4
.global lb_simd_sum_neg_logprobs
.type lb_simd_sum_neg_logprobs, @function
lb_simd_sum_neg_logprobs:
    test rsi, rsi
    jz .Llp_zero
    LB_CHECK_CAPS .Llp_sse

    /* AVX2 path */
    vxorpd ymm0, ymm0, ymm0
    vxorpd ymm1, ymm1, ymm1
    vxorpd ymm4, ymm4, ymm4
    xor rax, rax

.p2align 4
.Llp_avx_8:
    mov rcx, rsi
    sub rcx, rax
    cmp rcx, 8
    jb .Llp_avx_4
    vmovupd ymm2, [rdi + rax * 8]
    vmovupd ymm3, [rdi + rax * 8 + 32]
    vminpd ymm2, ymm2, ymm4
    vminpd ymm3, ymm3, ymm4
    vsubpd ymm0, ymm0, ymm2
    vsubpd ymm1, ymm1, ymm3
    add rax, 8
    jmp .Llp_avx_8

.Llp_avx_4:
    vaddpd ymm0, ymm0, ymm1
    cmp rcx, 4
    jb .Llp_avx_reduce
    vmovupd ymm2, [rdi + rax * 8]
    vminpd ymm2, ymm2, ymm4
    vsubpd ymm0, ymm0, ymm2
    add rax, 4

.Llp_avx_reduce:
    vextractf128 xmm1, ymm0, 1
    vaddpd xmm0, xmm0, xmm1
    vunpckhpd xmm1, xmm0, xmm0
    vaddsd xmm0, xmm0, xmm1

.Llp_avx_scalar:
    cmp rax, rsi
    jae .Llp_avx_done
    vmovsd xmm2, [rdi + rax * 8]
    vminsd xmm2, xmm2, xmm4
    vsubsd xmm0, xmm0, xmm2
    inc rax
    jmp .Llp_avx_scalar

.Llp_avx_done:
    vzeroupper
    ret

/* SSE2 fallback */
.Llp_sse:
    xorpd xmm0, xmm0
    xorpd xmm1, xmm1
    xor rax, rax

.p2align 4
.Llp_sse_loop:
    mov rcx, rsi
    sub rcx, rax
    cmp rcx, 2
    jb .Llp_sse_tail
    movupd xmm2, [rdi + rax * 8]
    minpd xmm2, xmm1
    subpd xmm0, xmm2
    add rax, 2
    jmp .Llp_sse_loop

.Llp_sse_tail:
    movapd xmm3, xmm0
    unpckhpd xmm3, xmm3
    addsd xmm0, xmm3
    cmp rax, rsi
    jae .Llp_sse_done
    movsd xmm2, [rdi + rax * 8]
    minsd xmm2, xmm1
    subsd xmm0, xmm2
.Llp_sse_done:
    ret

.Llp_zero:
    xorpd xmm0, xmm0
    ret
.size lb_simd_sum_neg_logprobs, .-lb_simd_sum_neg_logprobs

/* =========================================================================
 * u64 lb_fnv1a64(const u8 *ptr, usize len)
 * 4x unrolled FNV-1a 64-bit hash (exact byte-by-byte semantics preserved).
 * ========================================================================= */
.p2align 4
.global lb_fnv1a64
.type lb_fnv1a64, @function
lb_fnv1a64:
    movabs rax, 0xcbf29ce484222325
    movabs r8, 0x00000100000001b3
    test rsi, rsi
    jz .Lfnv_done
    xor rcx, rcx
    mov rdx, rsi
    and rdx, -4
    jz .Lfnv_tail

.p2align 4
.Lfnv_loop4:
    movzx r9d, byte ptr [rdi + rcx]
    xor rax, r9
    imul rax, r8
    movzx r9d, byte ptr [rdi + rcx + 1]
    xor rax, r9
    imul rax, r8
    movzx r9d, byte ptr [rdi + rcx + 2]
    xor rax, r9
    imul rax, r8
    movzx r9d, byte ptr [rdi + rcx + 3]
    xor rax, r9
    imul rax, r8
    add rcx, 4
    cmp rcx, rdx
    jb .Lfnv_loop4

.Lfnv_tail:
    cmp rcx, rsi
    jae .Lfnv_done
    movzx r9d, byte ptr [rdi + rcx]
    xor rax, r9
    imul rax, r8
    inc rcx
    jmp .Lfnv_tail

.Lfnv_done:
    ret
.size lb_fnv1a64, .-lb_fnv1a64

/* =========================================================================
 * usize lb_simd_find_json_special(const u8 *ptr, usize len)
 * Finds first byte matching: b == 0x22 ('"') || b == 0x5c ('\\') || b < 0x20.
 * Short-slice fast exit (<16B), RIP-relative pre-broadcast constants.
 * Returns len if no special byte is found.
 * ========================================================================= */
.p2align 4
.global lb_simd_find_json_special
.type lb_simd_find_json_special, @function
lb_simd_find_json_special:
    test rsi, rsi
    jz .Ljs_not_found
    cmp rsi, 16
    jb .Ljs_short_scalar
    LB_CHECK_CAPS .Ljs_sse

    /* AVX2 path (32B/iter) */
    xor rax, rax
    vmovdqa ymm1, [rip + .Ljson_1f]
    vmovdqa ymm2, [rip + .Ljson_22]
    vmovdqa ymm3, [rip + .Ljson_5c]
    vpxor ymm4, ymm4, ymm4

.p2align 4
.Ljs_avx_loop:
    mov rcx, rsi
    sub rcx, rax
    cmp rcx, 32
    jb .Ljs_avx_scalar
    vmovdqu ymm0, [rdi + rax]
    vpsubusb ymm5, ymm0, ymm1
    vpcmpeqb ymm5, ymm5, ymm4
    vpcmpeqb ymm6, ymm0, ymm2
    vpcmpeqb ymm7, ymm0, ymm3
    vpor ymm5, ymm5, ymm6
    vpor ymm5, ymm5, ymm7
    vpmovmskb r9d, ymm5
    test r9d, r9d
    jnz .Ljs_avx_hit
    add rax, 32
    jmp .Ljs_avx_loop

.Ljs_avx_hit:
    tzcnt r9d, r9d
    add rax, r9
    vzeroupper
    ret

.Ljs_avx_scalar:
    cmp rax, rsi
    jae .Ljs_avx_miss
    movzx r9d, byte ptr [rdi + rax]
    cmp r9d, 0x20
    jb .Ljs_avx_done
    cmp r9d, 0x22
    je .Ljs_avx_done
    cmp r9d, 0x5c
    je .Ljs_avx_done
    inc rax
    jmp .Ljs_avx_scalar

.Ljs_avx_miss:
    mov rax, rsi
.Ljs_avx_done:
    vzeroupper
    ret

/* SSE2 fallback (16B/iter) */
.Ljs_sse:
    xor rax, rax
    movdqa xmm1, [rip + .Ljson_1f]
    movdqa xmm2, [rip + .Ljson_22]
    movdqa xmm3, [rip + .Ljson_5c]
    pxor xmm4, xmm4

.p2align 4
.Ljs_sse_loop:
    mov rcx, rsi
    sub rcx, rax
    cmp rcx, 16
    jb .Ljs_sse_scalar
    movdqu xmm0, [rdi + rax]
    movdqa xmm5, xmm0
    psubusb xmm5, xmm1
    pcmpeqb xmm5, xmm4
    movdqa xmm6, xmm0
    pcmpeqb xmm6, xmm2
    movdqa xmm7, xmm0
    pcmpeqb xmm7, xmm3
    por xmm5, xmm6
    por xmm5, xmm7
    pmovmskb r9d, xmm5
    test r9d, r9d
    jnz .Ljs_sse_hit
    add rax, 16
    jmp .Ljs_sse_loop

.Ljs_sse_hit:
    bsf r9d, r9d
    add rax, r9
    ret

.Ljs_short_scalar:
    xor rax, rax
.Ljs_sse_scalar:
    cmp rax, rsi
    jae .Ljs_not_found
    movzx r9d, byte ptr [rdi + rax]
    cmp r9d, 0x20
    jb .Ljs_done
    cmp r9d, 0x22
    je .Ljs_done
    cmp r9d, 0x5c
    je .Ljs_done
    inc rax
    jmp .Ljs_sse_scalar

.Ljs_not_found:
    mov rax, rsi
.Ljs_done:
    ret
.size lb_simd_find_json_special, .-lb_simd_find_json_special

/* =========================================================================
 * usize lb_simd_find_html_special(const u8 *ptr, usize len)
 * Finds first byte matching: '<'(3c), '>'(3e), '&'(26), '"'(22), '\''(27).
 * Short-slice fast exit (<16B), RIP-relative pre-broadcast constants.
 * Returns len if no special byte is found.
 * ========================================================================= */
.p2align 4
.global lb_simd_find_html_special
.type lb_simd_find_html_special, @function
lb_simd_find_html_special:
    test rsi, rsi
    jz .Lht_not_found
    cmp rsi, 16
    jb .Lht_short_scalar
    LB_CHECK_CAPS .Lht_sse

    /* AVX2 path (32B/iter) */
    xor rax, rax
    vmovdqa ymm1, [rip + .Lhtml_3c]
    vmovdqa ymm2, [rip + .Lhtml_3e]
    vmovdqa ymm3, [rip + .Lhtml_26]
    vmovdqa ymm4, [rip + .Lhtml_22]
    vmovdqa ymm5, [rip + .Lhtml_27]

.p2align 4
.Lht_avx_loop:
    mov rcx, rsi
    sub rcx, rax
    cmp rcx, 32
    jb .Lht_avx_scalar
    vmovdqu ymm0, [rdi + rax]
    vpcmpeqb ymm6, ymm0, ymm1
    vpcmpeqb ymm7, ymm0, ymm2
    vpcmpeqb ymm8, ymm0, ymm3
    vpcmpeqb ymm9, ymm0, ymm4
    vpcmpeqb ymm10, ymm0, ymm5
    vpor ymm6, ymm6, ymm7
    vpor ymm8, ymm8, ymm9
    vpor ymm6, ymm6, ymm10
    vpor ymm6, ymm6, ymm8
    vpmovmskb r9d, ymm6
    test r9d, r9d
    jnz .Lht_avx_hit
    add rax, 32
    jmp .Lht_avx_loop

.Lht_avx_hit:
    tzcnt r9d, r9d
    add rax, r9
    vzeroupper
    ret

.Lht_avx_scalar:
    cmp rax, rsi
    jae .Lht_avx_miss
    movzx r9d, byte ptr [rdi + rax]
    cmp r9d, 0x3c
    je .Lht_avx_done
    cmp r9d, 0x3e
    je .Lht_avx_done
    cmp r9d, 0x26
    je .Lht_avx_done
    cmp r9d, 0x22
    je .Lht_avx_done
    cmp r9d, 0x27
    je .Lht_avx_done
    inc rax
    jmp .Lht_avx_scalar

.Lht_avx_miss:
    mov rax, rsi
.Lht_avx_done:
    vzeroupper
    ret

/* SSE2 fallback (16B/iter) */
.Lht_sse:
    xor rax, rax
    movdqa xmm1, [rip + .Lhtml_3c]
    movdqa xmm2, [rip + .Lhtml_3e]
    movdqa xmm3, [rip + .Lhtml_26]
    movdqa xmm4, [rip + .Lhtml_22]
    movdqa xmm5, [rip + .Lhtml_27]

.p2align 4
.Lht_sse_loop:
    mov rcx, rsi
    sub rcx, rax
    cmp rcx, 16
    jb .Lht_sse_scalar
    movdqu xmm0, [rdi + rax]
    movdqa xmm6, xmm0
    pcmpeqb xmm6, xmm1
    movdqa xmm7, xmm0
    pcmpeqb xmm7, xmm2
    por xmm6, xmm7
    movdqa xmm7, xmm0
    pcmpeqb xmm7, xmm3
    por xmm6, xmm7
    movdqa xmm7, xmm0
    pcmpeqb xmm7, xmm4
    por xmm6, xmm7
    movdqa xmm7, xmm0
    pcmpeqb xmm7, xmm5
    por xmm6, xmm7
    pmovmskb r9d, xmm6
    test r9d, r9d
    jnz .Lht_sse_hit
    add rax, 16
    jmp .Lht_sse_loop

.Lht_sse_hit:
    bsf r9d, r9d
    add rax, r9
    ret

.Lht_short_scalar:
    xor rax, rax
.Lht_sse_scalar:
    cmp rax, rsi
    jae .Lht_not_found
    movzx r9d, byte ptr [rdi + rax]
    cmp r9d, 0x3c
    je .Lht_done
    cmp r9d, 0x3e
    je .Lht_done
    cmp r9d, 0x26
    je .Lht_done
    cmp r9d, 0x22
    je .Lht_done
    cmp r9d, 0x27
    je .Lht_done
    inc rax
    jmp .Lht_sse_scalar

.Lht_not_found:
    mov rax, rsi
.Lht_done:
    ret
.size lb_simd_find_html_special, .-lb_simd_find_html_special

.section .note.GNU-stack,"",@progbits
