# `llamabench`

Orchestrateur CLI en **Rust pur (zéro crate Cargo externe)** et **assembleur x86_64 AVX2/BMI2** (`as --64` + archive statique `libllamabench_asm.a`, FFI directe `libsqlite3` système) pour évaluer et comparer des checkpoints GGUF, des quantifications (`Q4_K_M`, `Q6_K`, `Q8_0`, `FP16`) et des adaptateurs LoRA servis via `llama.cpp` (`llama-server` ou `llama-cli`), avec un **serveur HTTP mock OpenAI-compatible** natif intégré pour les tests hors GPU.

## Architecture Rust + Assembleur x86_64 (v0.3.0)

- **Zéro dépendance Cargo** (`[dependencies]` vide dans [Cargo.toml](Cargo.toml)) : compilé en un binaire autonome de **1,5 Mo** (`1 576 496` octets, `lto = "fat"`, `codegen-units = 1`, `strip = "symbols"`) lié uniquement à `libsqlite3`, `libgcc_s`, `libm` et `libc`.
  - Note portabilité : [`.cargo/config.toml`](.cargo/config.toml) active `-C target-cpu=native` pour optimiser le code Rust selon le CPU hôte, tandis que les kernels assembleur conservent un dispatch CPUID dynamique à l'exécution avec fallback SSE2 / x86_64 baseline.
- **Couche assembleur x86_64** (`build.rs` -> `libllamabench_asm.a`, syntaxe Intel `.note.GNU-stack`, **19 symboles `lb_*`** : 18 fonctions + `lb_cpu_caps`) :
  - [`asm/syscalls_x86_64.S`](asm/syscalls_x86_64.S) : détection CPUID/XGETBV cachée (`lb_cpu_has_avx2_bmi2`, `lb_cpu_caps`), appels système bruts `poll` (#7, `lb_sys_poll_fd` `POLLIN|POLLHUP`), `getpid` (#39), `setsid` (#112), `kill` (#62), `prctl(PR_SET_PDEATHSIG)` (#157), `setrlimit` (#160), `clock_gettime(CLOCK_MONOTONIC)` (#228), `exit_group` (#231), plus `rdtscp` et `lfence`.
  - [`asm/kernels_x86_64.S`](asm/kernels_x86_64.S) : kernels AVX2 64B/32B + BMI1 `tzcnt` avec constantes `.rodata` pré-diffusées, sorties rapides courtes `< 16 o` et fallback SSE2 : `lb_simd_find_byte`, `lb_simd_has_nul` (`vpminub`), `lb_simd_sum_neg_logprobs` (8× `f64`/itér. double accumulateur), `lb_fnv1a64` (déroulé 4×), `lb_simd_find_json_special` (`"`, `\`, `< 0x20`) et `lb_simd_find_html_special` (`<`, `>`, `&`, `"`, `'`).
  - [`asm/sha256_x86_64.S`](asm/sha256_x86_64.S) : `lb_sha256_compress` déroulé sur 64 rondes avec chemin AVX (`vpshufb` + message schedule vectorisé 4 mots) et rondes BMI2 `rorx` à chargement unique `WK[i]` + fallback x86_64 standard (`ror`).
- **Wrappers sûrs** : [`src/sys_asm.rs`](src/sys_asm.rs) (horloge `monotonic_ns()` via vDSO libc `clock_gettime(CLOCK_MONOTONIC)` avec fallback syscall brut, et gestionnaires `SIGINT`/`SIGTERM` `AtomicBool` async-signal-safe).

## Fonctionnalités & Optimisations v0.3.0

- **Primitives sans crate & Manifestes YAML 1.2 / TOML 1.0** (`src/sha256.rs`, `src/json.rs`, `src/yaml.rs`, `src/toml_lite.rs`, `src/config.rs`) :
  - SHA-256 zéro allocation (`lb_sha256_compress` direct sur blocs 64 o + padding pile `[u8; 128]`), parseur/sérialiseur JSON strict accéléré (`lb_simd_find_json_special`, raccourci inline `<= 16 o`, `DIGIT_PAIRS` pile, `parse_hex4` par nibbles, entiers ASCII `i64` rapides, fast-path `to_html_safe_json`, rejet clés dupliquées/`NaN`/`Infinity`/NUL/profondeur > 64).
  - YAML 1.2 (problème Norvège sûr), TOML 1.0, validation stricte, héritage `defaults`, interpolation `${VAR}` / `${VAR:-default}` / `$$`, multi-LoRA (`--lora` / `--lora-scaled`), rejet des flags réservés et métacaractères shell, parité SHA-256 exacte YAML/TOML.
- **Client HTTP/1.1 Keep-Alive, SSE zéro copie, Métriques & Runner anti-zombie** (`src/http_client.rs`, `src/metrics.rs`, `src/runner.rs`, `src/mock_server.rs`) :
  - Pool persistant `HttpConnPool` (réutilisation TCP Keep-Alive, reconnexion transparente unique sur socket idle fermée, cache `SocketAddr`, `TCP_NODELAY`, cache `setsockopt` timeouts), parseur SSE par curseur (`copy_within`, zéro `drain().collect()`), acceptation `mock-server` réveillée instantanément via `poll_fd` ASM.
  - `CommandExt::pre_exec` appelant les syscalls ASM `setsid()` + `PR_SET_PDEATHSIG(SIGTERM)`, registre global PGID + `atexit`, drains bornés `stdout`/`stderr`, sondage `/health` (fallback 404 → `/v1/models`), warmup cold-start exclu.
  - Suivi pic RAM **O(arbre)** sur `/proc/<pid>/task/*/children` + lecture unique pile `[u8; 512]` de `/proc/<pid>/stat` (fallback scan `/proc`, zombies `Z` ignorés) et VRAM via `nvidia-smi` avec fallback `None` / `N/A`.
- **4 suites d'évaluation intégrées** (`src/tasks/` + `data/*.jsonl`, 49 items embarqués via `include_str!`) :
  1. `math_reasoning` (15 items) : extracteur ordonné (`\boxed{}`, `<answer>`, `####`, `Final Answer:` / `Réponse finale:`), vérificateur exact `i128` `Frac` (PGCD binaire de Stein) / polynômes / radicaux / ensembles sans `eval()`, fast-path ASCII et remplacements LaTeX gardés dans `clean_latex_expr`.
  2. `code_gen` (12 items) : **note importante** — comme cette suite évalue la génération de code Python contre des tests unitaires Python, le code candidat reste exécuté dans un sous-processus `python3 -I` (binaire réel résolu via `sys.executable`, sans shim shell) **durci par les syscalls ASM x86_64** (`setsid`, `PR_SET_PDEATHSIG(SIGKILL)`, `setrlimit` `CPU`/`AS`/`FSIZE`/`NOFILE`, `kill(-pgid, SIGKILL)`), `PATH` vidé, pipe FD dédié à nonce 128-bit, `sys.addaudithook`, sémaphore 4 slots et attente réactive `poll_fd` non bloquante.
  3. `perplexity` (10 textes) : NLL/perplexité pondérée par nombre exact de tokens avec kernel AVX2/SSE2 ASM `lb_simd_sum_neg_logprobs`, fenêtre glissante (`stride`), endpoints OpenAI `/v1/completions` et natif `llama.cpp` `/completion`, rejet explicite des logprobs absents/positifs/`NaN`/tronqués (`tokens.len() != lps.len()`).
  4. `format_compliance` (12 schémas) : validateur JSON Schema pur Rust (`bool` ≠ `int`/`number`, `uniqueItems` zéro alloc `json_equal` pour `<= 16` éléments et `HashSet` + `canonical_key_into` au-delà, `multipleOf` exact, `date`/`date-time`/`email`/`uuid`/`uri`, `allOf`/`anyOf`/`oneOf`/`not`, mode strict brut vs Markdown).
- **Persistance SQLite incrémentale (FFI `libsqlite3`)** (`src/storage.rs`) :
  - Cache de statements préparés (`BEGIN IMMEDIATE`, `COMMIT`, `ROLLBACK`, `UPSERT_ITEM_SQL`, `COUNT_ITEMS_SQL`) finalisés proprement dans `Drop`, binding `SQLITE_STATIC` sécurisé (`reset` + `clear_bindings` garantis), `cache_size = -64000`, `temp_store = MEMORY`, `mmap_size = 268435456`, WAL, `SQLITE_OPEN_FULLMUTEX`, `busy_timeout=15000`, `foreign_keys=ON`, analytiques sans clone (`summarize_task_row_refs`), reprise `--resume`, `--retry-errors`, détection de drift (`--force-resume`), et gestion `SIGTERM` (code `130`).
- **Rapport HTML5 autonome** (`src/report.rs`, `src/report_charts.rs`) :
  - Fichier unique **sans CDN externe**, graphiques **SVG purs** (frontière de Pareto 2D avec ex-aequo, boîtes à moustaches TTFT/latence, barres groupées par suite), échappement `escape_xml_into` vectorisé AVX2/SSE2, diff côte à côte sans allocation de `Vec`, formatage direct `write_pct`/`write_f`, JS vanilla sans `innerHTML`, échappement XSS et `to_html_safe_json()`.

## Gains mesurés (v0.2.0 → v0.3.0, `--release`)

| Benchmark | v0.2.0 | v0.3.0 | Gain |
|---|---:|---:|---:|
| `http_pool_40_health` (Keep-Alive vs v0.2.0) | 608,64 ms | **3,97 ms** (99,2 µs/req) | **153,3×** |
| `sample_process_ram_mb` | 2 234,31 µs | **35,30 µs** | **63,3×** |
| `http_40_health` (connexions neuves + `poll_fd`) | 608,64 ms | **14,21 ms** (355,3 µs/req) | **42,8×** |
| `monotonic_ns` (syscall brut → vDSO) | 1 087,89 ns | **27,81 ns** | **39,1×** |
| `http_pool_20_nonstream` (Keep-Alive vs v0.2.0) | 306,79 ms | **13,40 ms** (670,2 µs/req) | **22,9×** |
| `escape_xml_4k` | 216,95 Mo/s | **3 700,92 Mo/s** | **17,1×** |
| `simd_has_nul_64k` | 12,72 Go/s | **53,59 Go/s** | **4,21×** |
| `report_html_8x50` | 6,52 ms | **1,61 ms** | **4,05×** |
| `simd_find_byte_64k` | 12,60 Go/s | **47,26 Go/s** | **3,75×** |
| `simd_sum_neg_logprobs` | 10,23 Go/s | **35,93 Go/s** | **3,51×** |
| `sqlite_200_upserts` | 30,41 ms | **10,50 ms** | **2,90×** |
| `sqlite_build_analytics` | 25,88 ms | **10,62 ms** | **2,44×** |
| `json_to_string` | 149,98 Mo/s | **347,79 Mo/s** | **2,32×** |
| `sha256_64k` (AVX + BMI2) | 151,43 Mo/s | **245,89 Mo/s** | **1,62×** |
| `release_binary_bytes` | 1 786 184 o | **1 576 496 o** | **−11,7%** |
| `total_tsc_cycles` (suite complète) | 15,22 Gcycles | **6,84 Gcycles** | **2,22×** |

Tableau complet (23 métriques incluant `e2e_mock_benchmark_ms`) dans [docs/iterations_log.md](docs/iterations_log.md).

## Prérequis (Linux x86_64)

- Rust / Cargo (`edition = 2021`, testé avec `rustc 1.100.0`)
- Assembleur GNU (`as --64`) et `ar` (binutils)
- Bibliothèque système `libsqlite3` (`libsqlite3-dev`)
- `python3` (uniquement pour exécuter la suite `code_gen`)

## Compilation & Utilisation CLI

```bash
# Compiler le binaire release (1,5 Mo, LTO fat, strip symbols, target-cpu=native)
cargo build --release

# Valider un manifeste YAML ou TOML (même empreinte SHA-256)
./target/release/llamabench validate examples/mock_benchmark.yaml
./target/release/llamabench validate examples/mock_benchmark.toml

# Lancer le benchmark complet en mode mock (sans GPU ni llama.cpp)
./target/release/llamabench run examples/mock_benchmark.yaml \
  --db reports/final_bench.sqlite \
  --report reports/final_report.html

# Reprendre un run interrompu (en relançant uniquement les erreurs/timeouts)
./target/release/llamabench run examples/mock_benchmark.yaml \
  --db reports/final_bench.sqlite --resume --retry-errors

# Consulter l'état, regénérer un rapport ou exporter en JSON / CSV
./target/release/llamabench status --db reports/final_bench.sqlite
./target/release/llamabench report --db reports/final_bench.sqlite --out reports/rebuilt.html
./target/release/llamabench export --db reports/final_bench.sqlite --format json --out reports/final_export.json
./target/release/llamabench export --db reports/final_bench.sqlite --format csv --out reports/final_export.csv

# Lancer manuellement le serveur mock natif OpenAI-compatible
./target/release/llamabench mock-server --port 8080 --profile q8_accurate
```

Pour un vrai serveur `llama.cpp`, voir [examples/real_llama_cpp.yaml](examples/real_llama_cpp.yaml).

## Vérifications qualité & Benchmarks

```bash
cargo build && cargo build --release
cargo test
cargo clippy --all-targets -- -D warnings
cargo fmt --check
cargo test --release --test perf_bench -- --ignored --nocapture
```

## Historique

- **v0.1.0** : prototype initial en Python 3.12 zéro dépendance validé sur 50 boucles contradictoires (146/146 tests).
- **v0.2.0** : réécriture complète en **Rust pur (zéro crate externe) + assembleur x86_64** (26/26 tests).
- **v0.3.0** : campagne d'optimisation extrême AVX2/BMI2, SHA-256 AVX+BMI2 ASM, `poll_fd` ASM, vDSO `clock_gettime`, HTTP/1.1 Keep-Alive, cache SQLite + `SQLITE_STATIC` + `mmap`, monitoring `/proc` O(arbre), pipelines JSON/SVG/HTML zéro allocation, LTO fat + strip + `target-cpu=native` (**34/34 tests**, `clippy -D warnings` propre, `cargo fmt --check` propre). Voir [docs/iterations_log.md](docs/iterations_log.md).
