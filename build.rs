use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR missing"));
    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    if target_arch != "x86_64" {
        panic!(
            "llamabench x86_64 assembly backend requires target_arch = x86_64, got {target_arch}"
        );
    }

    let asm_files = [
        "asm/syscalls_x86_64.S",
        "asm/kernels_x86_64.S",
        "asm/sha256_x86_64.S",
    ];
    let mut obj_paths: Vec<PathBuf> = Vec::with_capacity(asm_files.len());

    for src in &asm_files {
        println!("cargo:rerun-if-changed={src}");
        let stem = src
            .rsplit('/')
            .next()
            .expect("filename")
            .trim_end_matches(".S");
        let obj = out_dir.join(format!("{stem}.o"));
        let status = Command::new("as")
            .args(["--64", "-o"])
            .arg(&obj)
            .arg(src)
            .status()
            .expect("failed to execute GNU assembler `as`");
        if !status.success() {
            panic!("assembly failed for {src} (status={status})");
        }
        obj_paths.push(obj);
    }

    let lib_path = out_dir.join("libllamabench_asm.a");
    let mut ar_cmd = Command::new("ar");
    ar_cmd.arg("rcs").arg(&lib_path);
    for obj in &obj_paths {
        ar_cmd.arg(obj);
    }
    let ar_status = ar_cmd.status().expect("failed to execute `ar`");
    if !ar_status.success() {
        panic!("archiving libllamabench_asm.a failed (status={ar_status})");
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=llamabench_asm");
    println!("cargo:rustc-link-lib=sqlite3");
}
