.intel_syntax noprefix

.section .rodata
.p2align 6
.Lsha256_k:
    .long 0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5
    .long 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174
    .long 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da
    .long 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967
    .long 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85
    .long 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070
    .long 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3
    .long 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2

.p2align 4
.Lsha256_bswap:
    .byte 3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12

.text

/* AVX vectorized 4-word SHA-256 message schedule step.
 * Computes W[t..t+3] into X0 and stores W[t..t+3] + K[t..t+3] at [rsp + t*4].
 * Clobbers: xmm4, xmm5, xmm6, xmm7. */
.macro SHA256_MSG_SCHED4 t, X0, X1, X2, X3
    vpalignr xmm4, \X1, \X0, 4       /* W[t-15..t-12] */
    vpsrld xmm5, xmm4, 7
    vpslld xmm6, xmm4, 25
    vpor xmm5, xmm5, xmm6            /* ROR(7) */
    vpsrld xmm6, xmm4, 18
    vpslld xmm7, xmm4, 14
    vpor xmm6, xmm6, xmm7            /* ROR(18) */
    vpsrld xmm7, xmm4, 3             /* SHR(3) */
    vpxor xmm5, xmm5, xmm6
    vpxor xmm5, xmm5, xmm7           /* s0 */
    vpalignr xmm4, \X3, \X2, 4       /* W[t-7..t-4] */
    vpaddd \X0, \X0, xmm5
    vpaddd \X0, \X0, xmm4            /* W[t-16] + s0 + W[t-7] */

    vpsrldq xmm4, \X3, 8             /* [W[t-2], W[t-1], 0, 0] */
    vpsrld xmm5, xmm4, 17
    vpslld xmm6, xmm4, 15
    vpor xmm5, xmm5, xmm6            /* ROR(17) */
    vpsrld xmm6, xmm4, 19
    vpslld xmm7, xmm4, 13
    vpor xmm6, xmm6, xmm7            /* ROR(19) */
    vpsrld xmm7, xmm4, 10            /* SHR(10) */
    vpxor xmm5, xmm5, xmm6
    vpxor xmm5, xmm5, xmm7           /* [s1(W[t-2]), s1(W[t-1]), 0, 0] */
    vpaddd \X0, \X0, xmm5            /* [W[t], W[t+1], partial, partial] */

    vpslldq xmm4, \X0, 8             /* [0, 0, W[t], W[t+1]] */
    vpsrld xmm5, xmm4, 17
    vpslld xmm6, xmm4, 15
    vpor xmm5, xmm5, xmm6            /* ROR(17) */
    vpsrld xmm6, xmm4, 19
    vpslld xmm7, xmm4, 13
    vpor xmm6, xmm6, xmm7            /* ROR(19) */
    vpsrld xmm7, xmm4, 10            /* SHR(10) */
    vpxor xmm5, xmm5, xmm6
    vpxor xmm5, xmm5, xmm7           /* [0, 0, s1(W[t]), s1(W[t+1])] */
    vpaddd \X0, \X0, xmm5            /* W[t..t+3] */

    vpaddd xmm4, \X0, [r14 + \t * 4]
    vmovdqa [rsp + \t * 4], xmm4
.endm

/* One SHA-256 round with BMI2 rorx reading pre-added WK[idx] in a single load
 * and interleaved ILP instructions to shorten the critical path.
 * Scratch registers: r10d, r11d, r15d. */
.macro SHA256_ROUND_BMI2 idx, a, b, c, d, e, f, g, h
    add \h, dword ptr [rsp + \idx * 4]
    mov r15d, \f
    xor r15d, \g
    rorx r10d, \e, 6
    rorx r11d, \e, 11
    and r15d, \e
    xor r10d, r11d
    rorx r11d, \e, 25
    xor r15d, \g                     /* r15d = Ch(e,f,g) */
    xor r10d, r11d                   /* r10d = S1(e) */
    add \h, r15d
    mov r15d, \b
    add \h, r10d                     /* h = temp1 */
    add \d, \h                       /* d += temp1 (new e ready early) */

    rorx r10d, \a, 2
    rorx r11d, \a, 13
    xor r10d, r11d
    rorx r11d, \a, 22
    xor r10d, r11d                   /* r10d = S0(a) */
    mov r11d, \b
    or r15d, \c                      /* b | c */
    and r11d, \c                     /* b & c */
    and r15d, \a                     /* a & (b | c) */
    or r11d, r15d                    /* r11d = Maj(a,b,c) */
    add \h, r10d
    add \h, r11d                     /* h = temp1 + S0(a) + Maj(a,b,c) */
.endm

/* One SHA-256 round using baseline ror, loading K+W at start of round. */
.macro SHA256_ROUND_STD idx, a, b, c, d, e, f, g, h
    add \h, dword ptr [r14 + \idx * 4]
    add \h, dword ptr [rsp + \idx * 4]
    mov r10d, \e
    ror r10d, 6
    mov r11d, \e
    ror r11d, 11
    xor r10d, r11d
    mov r11d, \e
    ror r11d, 25
    xor r10d, r11d                /* r10d = S1(e) */
    add \h, r10d
    mov r10d, \f
    xor r10d, \g
    and r10d, \e
    xor r10d, \g                  /* r10d = Ch(e,f,g) */
    add \h, r10d                  /* h = temp1 */
    add \d, \h

    mov r10d, \a
    ror r10d, 2
    mov r11d, \a
    ror r11d, 13
    xor r10d, r11d
    mov r11d, \a
    ror r11d, 22
    xor r10d, r11d                /* r10d = S0(a) */
    mov r11d, \b
    or r11d, \c
    and r11d, \a
    mov r15d, \b
    and r15d, \c
    or r11d, r15d                 /* r11d = Maj(a,b,c) */
    add \h, r10d
    add \h, r11d
.endm

.macro SHA256_8ROUNDS base, rmacro
    \rmacro (\base + 0), eax, ebx, ecx, edx, esi, edi, r8d, r9d
    \rmacro (\base + 1), r9d, eax, ebx, ecx, edx, esi, edi, r8d
    \rmacro (\base + 2), r8d, r9d, eax, ebx, ecx, edx, esi, edi
    \rmacro (\base + 3), edi, r8d, r9d, eax, ebx, ecx, edx, esi
    \rmacro (\base + 4), esi, edi, r8d, r9d, eax, ebx, ecx, edx
    \rmacro (\base + 5), edx, esi, edi, r8d, r9d, eax, ebx, ecx
    \rmacro (\base + 6), ecx, edx, esi, edi, r8d, r9d, eax, ebx
    \rmacro (\base + 7), ebx, ecx, edx, esi, edi, r8d, r9d, eax
.endm

/* void lb_sha256_compress(u32 state[8], const u8 *blocks, usize num_blocks)
 * rdi = state, rsi = blocks, rdx = num_blocks. */
.p2align 4
.global lb_sha256_compress
.type lb_sha256_compress, @function
lb_sha256_compress:
    test rdx, rdx
    jz .Lsha_ret

    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 264                  /* 256B WK[64] + 8B align (6*8 + 264 + 8 = 320 = 20*16) */

    mov r12, rdi                  /* r12 = state */
    mov r13, rsi                  /* r13 = blocks */
    mov rbp, rdx                  /* rbp = num_blocks */
    lea r14, [rip + .Lsha256_k]   /* r14 = K[64] */

    call lb_cpu_has_avx2_bmi2
    test eax, eax
    jz .Lsha_std_block

/* ======================== AVX + BMI2 path ======================== */
    vmovdqa xmm15, [rip + .Lsha256_bswap]

.p2align 4
.Lsha_bmi2_block:
    /* Load & byte-swap W[0..15] via vpshufb, pre-add K[0..15] -> [rsp + 0..48] */
    vmovdqu xmm0, [r13 + 0]
    vmovdqu xmm1, [r13 + 16]
    vmovdqu xmm2, [r13 + 32]
    vmovdqu xmm3, [r13 + 48]
    vpshufb xmm0, xmm0, xmm15
    vpshufb xmm1, xmm1, xmm15
    vpshufb xmm2, xmm2, xmm15
    vpshufb xmm3, xmm3, xmm15
    vpaddd xmm4, xmm0, [r14 + 0]
    vpaddd xmm5, xmm1, [r14 + 16]
    vpaddd xmm6, xmm2, [r14 + 32]
    vpaddd xmm7, xmm3, [r14 + 48]
    vmovdqa [rsp + 0], xmm4
    vmovdqa [rsp + 16], xmm5
    vmovdqa [rsp + 32], xmm6
    vmovdqa [rsp + 48], xmm7

    /* Unrolled vectorized message schedule W[16..63] + K[16..63] -> [rsp + 64..240] */
    SHA256_MSG_SCHED4 16, xmm0, xmm1, xmm2, xmm3
    SHA256_MSG_SCHED4 20, xmm1, xmm2, xmm3, xmm0
    SHA256_MSG_SCHED4 24, xmm2, xmm3, xmm0, xmm1
    SHA256_MSG_SCHED4 28, xmm3, xmm0, xmm1, xmm2
    SHA256_MSG_SCHED4 32, xmm0, xmm1, xmm2, xmm3
    SHA256_MSG_SCHED4 36, xmm1, xmm2, xmm3, xmm0
    SHA256_MSG_SCHED4 40, xmm2, xmm3, xmm0, xmm1
    SHA256_MSG_SCHED4 44, xmm3, xmm0, xmm1, xmm2
    SHA256_MSG_SCHED4 48, xmm0, xmm1, xmm2, xmm3
    SHA256_MSG_SCHED4 52, xmm1, xmm2, xmm3, xmm0
    SHA256_MSG_SCHED4 56, xmm2, xmm3, xmm0, xmm1
    SHA256_MSG_SCHED4 60, xmm3, xmm0, xmm1, xmm2

    /* Load state a..h */
    mov eax, dword ptr [r12 + 0]
    mov ebx, dword ptr [r12 + 4]
    mov ecx, dword ptr [r12 + 8]
    mov edx, dword ptr [r12 + 12]
    mov esi, dword ptr [r12 + 16]
    mov edi, dword ptr [r12 + 20]
    mov r8d, dword ptr [r12 + 24]
    mov r9d, dword ptr [r12 + 28]

    SHA256_8ROUNDS 0,  SHA256_ROUND_BMI2
    SHA256_8ROUNDS 8,  SHA256_ROUND_BMI2
    SHA256_8ROUNDS 16, SHA256_ROUND_BMI2
    SHA256_8ROUNDS 24, SHA256_ROUND_BMI2
    SHA256_8ROUNDS 32, SHA256_ROUND_BMI2
    SHA256_8ROUNDS 40, SHA256_ROUND_BMI2
    SHA256_8ROUNDS 48, SHA256_ROUND_BMI2
    SHA256_8ROUNDS 56, SHA256_ROUND_BMI2

    add dword ptr [r12 + 0], eax
    add dword ptr [r12 + 4], ebx
    add dword ptr [r12 + 8], ecx
    add dword ptr [r12 + 12], edx
    add dword ptr [r12 + 16], esi
    add dword ptr [r12 + 20], edi
    add dword ptr [r12 + 24], r8d
    add dword ptr [r12 + 28], r9d

    add r13, 64
    dec rbp
    jnz .Lsha_bmi2_block
    vzeroupper
    jmp .Lsha_epilogue

/* ======================== Baseline x86_64 path ======================== */
.p2align 4
.Lsha_std_block:
    xor ecx, ecx
.Lsha_std_load:
    mov eax, dword ptr [r13 + rcx * 4]
    bswap eax
    mov dword ptr [rsp + rcx * 4], eax
    inc ecx
    cmp ecx, 16
    jb .Lsha_std_load

    mov ecx, 16
.p2align 4
.Lsha_std_exp:
    mov eax, dword ptr [rsp + rcx * 4 - 60]
    mov r8d, eax
    ror r8d, 7
    mov r9d, eax
    ror r9d, 18
    shr eax, 3
    xor eax, r8d
    xor eax, r9d
    mov edx, dword ptr [rsp + rcx * 4 - 8]
    mov r8d, edx
    ror r8d, 17
    mov r9d, edx
    ror r9d, 19
    shr edx, 10
    xor edx, r8d
    xor edx, r9d
    add eax, edx
    add eax, dword ptr [rsp + rcx * 4 - 64]
    add eax, dword ptr [rsp + rcx * 4 - 28]
    mov dword ptr [rsp + rcx * 4], eax
    inc ecx
    cmp ecx, 64
    jb .Lsha_std_exp

    mov eax, dword ptr [r12 + 0]
    mov ebx, dword ptr [r12 + 4]
    mov ecx, dword ptr [r12 + 8]
    mov edx, dword ptr [r12 + 12]
    mov esi, dword ptr [r12 + 16]
    mov edi, dword ptr [r12 + 20]
    mov r8d, dword ptr [r12 + 24]
    mov r9d, dword ptr [r12 + 28]

    SHA256_8ROUNDS 0,  SHA256_ROUND_STD
    SHA256_8ROUNDS 8,  SHA256_ROUND_STD
    SHA256_8ROUNDS 16, SHA256_ROUND_STD
    SHA256_8ROUNDS 24, SHA256_ROUND_STD
    SHA256_8ROUNDS 32, SHA256_ROUND_STD
    SHA256_8ROUNDS 40, SHA256_ROUND_STD
    SHA256_8ROUNDS 48, SHA256_ROUND_STD
    SHA256_8ROUNDS 56, SHA256_ROUND_STD

    add dword ptr [r12 + 0], eax
    add dword ptr [r12 + 4], ebx
    add dword ptr [r12 + 8], ecx
    add dword ptr [r12 + 12], edx
    add dword ptr [r12 + 16], esi
    add dword ptr [r12 + 20], edi
    add dword ptr [r12 + 24], r8d
    add dword ptr [r12 + 28], r9d

    add r13, 64
    dec rbp
    jnz .Lsha_std_block

.Lsha_epilogue:
    add rsp, 264
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
.Lsha_ret:
    ret
.size lb_sha256_compress, .-lb_sha256_compress

.section .note.GNU-stack,"",@progbits
