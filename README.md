# `llamabench`

Orchestrateur CLI en **Rust pur (zéro crate Cargo externe)** et **assembleur x86_64** (`as --64` + archive statique `libllamabench_asm.a`, FFI directe `libsqlite3` système) pour évaluer et comparer des checkpoints GGUF, des quantifications (`Q4_K_M`, `Q6_K`, `Q8_0`, `FP16`) et des adaptateurs LoRA servis via `llama.cpp` (`llama-server` ou `llama-cli`), avec un **serveur HTTP mock OpenAI-compatible** natif intégré pour les tests hors GPU.

## Architecture Rust + Assembleur x86_64

- **Zéro dépendance Cargo** (`[dependencies]` vide dans [Cargo.toml](Cargo.toml)) : compilé en un binaire autonome de **1,8 Mo** lié uniquement à `libsqlite3`, `libgcc_s`, `libm` et `libc`.
- **Couche assembleur x86_64** (`build.rs` -> `libllamabench_asm.a`, syntaxe Intel `.note.GNU-stack`) :
  - [`asm/syscalls_x86_64.S`](asm/syscalls_x86_64.S) : appels système bruts `getpid` (#39), `setsid` (#112), `kill` (#62), `prctl(PR_SET_PDEATHSIG)` (#157), `setrlimit` (#160), `clock_gettime(CLOCK_MONOTONIC)` (#228), `exit_group` (#231), plus `rdtscp` et `lfence`.
  - [`asm/kernels_x86_64.S`](asm/kernels_x86_64.S) : kernels vectorisés SSE2 purs `lb_simd_find_byte` (scan SSE `\n`), `lb_simd_has_nul` (rejet d'octets NUL), `lb_simd_sum_neg_logprobs` (accumulation NLL `f64`), et hash `lb_fnv1a64`.
- **Wrappers sûrs** : [`src/sys_asm.rs`](src/sys_asm.rs) (incluant gestionnaires `SIGINT`/`SIGTERM` `AtomicBool` async-signal-safe).

## Fonctionnalités

- **Primitives sans crate & Manifestes YAML 1.2 / TOML 1.0** (`src/sha256.rs`, `src/json.rs`, `src/yaml.rs`, `src/toml_lite.rs`, `src/config.rs`) :
  - SHA-256 FIPS 180-4, parseur JSON strict (rejet clés dupliquées, `NaN`/`Infinity`, NUL via SSE2, profondeur > 64), YAML 1.2 (problème Norvège sûr), TOML 1.0.
  - Validation stricte, héritage `defaults`, interpolation `${VAR}` / `${VAR:-default}` / `$$`, multi-LoRA (`--lora` / `--lora-scaled`), rejet des flags réservés et métacaractères shell, parité SHA-256 exacte YAML/TOML.
- **Client HTTP/SSE, Métriques & Runner anti-zombie** (`src/http_client.rs`, `src/metrics.rs`, `src/runner.rs`, `src/mock_server.rs`) :
  - Client HTTP/1.1 + SSE sur `TcpStream` (chunked, timeouts, plafond anti-OOM, scan SSE2 `\n`, horodatage `CLOCK_MONOTONIC` + `RDTSCP`).
  - `CommandExt::pre_exec` appelant les syscalls ASM `setsid()` + `PR_SET_PDEATHSIG(SIGTERM)`, registre global PGID + `atexit`, drains bornés `stdout`/`stderr`, sondage `/health` (fallback 404 → `/v1/models`), warmup cold-start exclu.
  - Suivi pic RAM sur l'arbre `/proc/<pid>/status` (zombies `Z` ignorés) et VRAM via `nvidia-smi` avec fallback `None` / `N/A`.
- **4 suites d'évaluation intégrées** (`src/tasks/` + `data/*.jsonl`, 49 items embarqués via `include_str!`) :
  1. `math_reasoning` (15 items) : extracteur ordonné (`\boxed{}`, `<answer>`, `####`, `Final Answer:` / `Réponse finale:`) et vérificateur exact `i128` `Frac` / polynômes / radicaux / ensembles sans `eval()`.
  2. `code_gen` (12 items) : **note importante** — comme cette suite évalue la génération de code Python contre des tests unitaires Python, le code candidat est exécuté dans un sous-processus `python3 -I` (binaire réel résolu via `sys.executable`, sans shim shell) **durci par les syscalls ASM x86_64** (`setsid`, `PR_SET_PDEATHSIG(SIGKILL)`, `setrlimit` `CPU`/`AS`/`FSIZE`/`NOFILE`, `kill(-pgid, SIGKILL)`), `PATH` vidé, pipe FD dédié avec nonce 128-bit et `sys.addaudithook`.
  3. `perplexity` (10 textes) : NLL/perplexité pondérée par nombre exact de tokens avec kernel SSE2 ASM `lb_simd_sum_neg_logprobs`, fenêtre glissante (`stride`), endpoints OpenAI `/v1/completions` et natif `llama.cpp` `/completion`, rejet explicite des logprobs absents/positifs/`NaN`/tronqués (`tokens.len() != lps.len()`).
  4. `format_compliance` (12 schémas) : validateur JSON Schema pur Rust (`bool` ≠ `int`/`number`, `uniqueItems` distinguant `1` vs `true`, `multipleOf` exact, `date`/`date-time`/`email`/`uuid`/`uri`, `allOf`/`anyOf`/`oneOf`/`not`, mode strict brut vs Markdown).
- **Persistance SQLite incrémentale (FFI `libsqlite3`)** (`src/storage.rs`) :
  - Mode WAL, `SQLITE_OPEN_FULLMUTEX`, `busy_timeout=15000`, `foreign_keys=ON`, `BEGIN IMMEDIATE` avec backoff jitter, reprise `--resume`, `--retry-errors`, détection de drift (`--force-resume`), récupération post-crash et gestion `SIGTERM` (code de sortie `130`).
- **Rapport HTML5 autonome** (`src/report.rs`, `src/report_charts.rs`) :
  - Fichier unique **sans CDN externe**, graphiques **SVG purs** (frontière de Pareto 2D avec ex-aequo, boîtes à moustaches TTFT/latence, barres groupées par suite), tableau triable et filtres en JS vanilla sans `innerHTML`, échappement XSS et `to_html_safe_json()`.

## Prérequis (Linux x86_64)

- Rust / Cargo (`edition = 2021`, testé avec `rustc 1.100.0`)
- Assembleur GNU (`as --64`) et `ar` (binutils)
- Bibliothèque système `libsqlite3` (`libsqlite3-dev`)
- `python3` (uniquement pour exécuter la suite `code_gen`)

## Compilation & Utilisation CLI

```bash
# Compiler le binaire release (1,8 Mo, LTO thin)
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

## Vérifications qualité

```bash
cargo build && cargo build --release
cargo test
cargo clippy --all-targets -- -D warnings
cargo fmt --check
```

## Historique

- **v0.1.0** : prototype initial en Python 3.12 zéro dépendance validé sur 50 boucles contradictoires (146/146 tests).
- **v0.2.0** : réécriture complète en **Rust pur (zéro crate externe) + assembleur x86_64** (26/26 tests d'intégration/sécurité/chaos/ASM, `clippy -D warnings` propre, `cargo fmt` propre). Voir [docs/iterations_log.md](docs/iterations_log.md).
