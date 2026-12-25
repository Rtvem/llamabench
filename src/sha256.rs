//! SHA-256 FIPS 180-4 zéro-allocation via compression assembleur x86_64 (dispatch BMI2 `rorx`).

use crate::sys_asm::sha256_compress;

pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let full_len = data.len() & !63;
    if full_len > 0 {
        sha256_compress(&mut h, &data[..full_len]);
    }

    let rem = &data[full_len..];
    let mut tail = [0u8; 128];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;
    let total_block_bytes = if rem.len() < 56 { 64 } else { 128 };
    let bit_len = (data.len() as u64).wrapping_mul(8);
    tail[total_block_bytes - 8..total_block_bytes].copy_from_slice(&bit_len.to_be_bytes());
    sha256_compress(&mut h, &tail[..total_block_bytes]);

    let mut out = [0u8; 32];
    for (i, &word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

pub fn sha256_hex(data: &[u8]) -> String {
    hex_bytes(&sha256_bytes(data))
}

/// Génère un nonce hexadécimal pseudo-aléatoire de 128 bits à partir de `/dev/urandom` (fallback RDTSCP + monotonic).
pub fn random_hex_16() -> String {
    let mut buf = [0u8; 16];
    if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
        use std::io::Read;
        if f.read_exact(&mut buf).is_ok() {
            return hex_bytes(&buf);
        }
    }
    let (tsc, aux) = crate::sys_asm::rdtscp();
    let ns = crate::sys_asm::monotonic_ns();
    let pid = crate::sys_asm::getpid() as u64;
    let a = tsc ^ ns.rotate_left(17) ^ pid;
    let b = ns ^ (aux as u64).rotate_left(32) ^ 0x9e3779b97f4a7c15;
    buf[..8].copy_from_slice(&a.to_le_bytes());
    buf[8..].copy_from_slice(&b.to_le_bytes());
    hex_bytes(&buf)
}

#[inline]
fn hex_bytes(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = vec![0u8; bytes.len() * 2];
    for (i, &b) in bytes.iter().enumerate() {
        s[i * 2] = HEX[(b >> 4) as usize];
        s[i * 2 + 1] = HEX[(b & 0x0f) as usize];
    }
    // SAFETY: HEX contient exclusivement des octets ASCII valides.
    unsafe { String::from_utf8_unchecked(s) }
}
