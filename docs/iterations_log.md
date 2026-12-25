# Journal des itérations contradictoires — `llamabench`

Protocole : chaque boucle alterne explicitement `[BUILDER]`, `[CRITIC]` et `[REFEREE]` sur des vagues d'avancées vérifiées.

---

## Phase 1 — Fondation, Types & Configuration

### Boucle 01
- **[BUILDER]** Création de `pyproject.toml`, `llamabench/__init__.py`, `llamabench/__main__.py`, `llamabench/types.py` (enums, dataclasses gelées `SamplingParams`, `LoraAdapter`, `RuntimeConfig`, `ModelConfig`, `TimingMetrics`, `CompletionResponse`, `EvaluationResult`, gardes `NaN`/`Inf`/`bool`).
- **[CRITIC]** Ajout de `tests/test_types.py` vérifiant rejet `bool`-comme-`int`, `NaN`/`Inf`, immutabilité `frozen=True`, assainissement JSON strict (`allow_nan=False`).
- **[REFEREE]** Premier passage **BLOCKED** par `mypy --strict` (retours `Any` dans `to_dict`, import `pytest` sans stub, `type: ignore` inutiles, import `llamabench.cli`). Corrigé avec `sanitize_json_dict`, overrides mypy pour `pytest`/`yaml`/`psutil`, import dynamique dans `__main__.py`. Deuxième passage : **PASS** (5/5 tests, mypy strict OK, ruff OK).

### Boucle 02
- **[BUILDER]** Création de `llamabench/yaml_lite.py` : parseur YAML 1.2 pur Python (mappings, séquences bloc/flow, échappements, scalaires bloc `|`/`>`, commentaires, erreurs ligne/colonne).
- **[CRITIC]** Ajout de `tests/test_yaml_lite.py` : problème Norvège (`NO`/`ON`/`OFF`/`yes`/`no` restent `str`), BOM + CRLF, `#` et `: ` dans chemins, tabulations interdites, clés dupliquées, octet NUL, bombe de récursion (80 crochets).
- **[REFEREE]** **BLOCKED** par `ruff` (`SIM102` dans `_find_key_sep`). Corrigé et re-vérifié : **PASS** (10/10 tests, mypy strict OK, ruff OK).

### Boucle 03
- **[BUILDER]** Création de `llamabench/config.py` : chargement YAML/TOML, validation stricte des champs, rejet des clés inconnues, flags réservés et métacaractères shell, fingerprint SHA-256 canonique.
- **[CRITIC]** Tests d'attaque dans `tests/test_config.py` : IDs dupliqués, `temperature < 0`, `top_p > 1`, `seed: true`, `max_tokens: false`, flags `--port`/`--model`/`a;rm -rf /`/`a$(id)`.
- **[REFEREE]** **PASS** après validation complète Phase 1.

### Boucle 04
- **[BUILDER]** Ajout interpolation `${VAR}`, `${VAR:-default}`, échappement `$$`, héritage `defaults`, multi-LoRA (`--lora` / `--lora-scaled`), `build_llama_server_cmd` et `build_llama_cli_cmd` (sans `shell=True`).
- **[CRITIC]** Découverte par audit d'un défaut subtil : `"${DIR}/${BAD"` passait la détection d'accolade non fermée car `${DIR}` matchait la regex. Corrigé par vérification résiduelle de `"${"` post-substitution. Ajout tests récursion env et priorité override.
- **[REFEREE]** **PASS** après validation complète Phase 1.

### Boucle 05
- **[BUILDER]** Création de `examples/mock_benchmark.yaml`, `examples/mock_benchmark.toml` (parité stricte) et `examples/real_llama_cpp.yaml`, plus `diff_model_configs()`.
- **[CRITIC]** Ajout de `tests/test_config_fuzz.py` (33+ payloads hostiles/malformés + fichiers NUL/UTF-8 invalide/TOML cassé) et test de parité fingerprint YAML == TOML.
- **[REFEREE]** Premier passage **BLOCKED** par `payload29` (`tasks: [{name: math_reasoning, max_items: 0}]`) : `ValueError` brut au lieu de `ConfigError`. Corrigé dans `_parse_tasks`. Vérification finale Phase 1 ci-dessous.

## Phase 2 — Client HTTP SSE, Métriques, Mock Server & Runner Anti-Zombie

### Boucle 06
- **[BUILDER]** Création de `llamabench/http_client.py` (client HTTP/1.1 + SSE pur stdlib, `time.monotonic_ns()` pour TTFT/ITL, chunked encoding, timeouts connexion/total/inactivité, plafond anti-OOM, protection CRLF).
- **[CRITIC]** Ajout de `tests/test_http_client.py` : UTF-8 multi-octets coupé octet par octet, CRLF/LF, idle timeout, flux SSE tronqué sans `[DONE]`, codes 204/502, chunked, bombe mémoire, injection CRLF.
- **[REFEREE]** Code mort `_iter_decoded_lines` supprimé. **PASS** sous `error::ResourceWarning` (0 fuite socket).

### Boucle 07
- **[BUILDER]** Création de `llamabench/metrics.py` (`ResourceMonitor` RAM arbre de processus via `psutil` ou fallback `/proc/<pid>/status`, VRAM `nvidia-smi` avec timeout et fallback `None`, stats `p10..p99/mean/std`).
- **[CRITIC]** Ajout de `tests/test_metrics.py` : PID inexistant/négatif, filtres `NaN`/`Inf`/`bool`, `[N/A]` et timeout `nvidia-smi`, cycle de vie `ResourceMonitor`.
- **[REFEREE]** Correction `RUF046` et `SIM105` via `ruff`. **PASS**.

### Boucle 08
- **[BUILDER]** Création des 4 datasets JSONL (`math_reasoning.jsonl`, `code_gen.jsonl`, `perplexity_corpus.jsonl`, `format_compliance.jsonl`) et de `llamabench/mock_server.py` (OpenAI + llama.cpp compatible, profils déterministes `q4_fast`/`q6_balanced`/`q8_accurate`/`lora_coder`/`fp16_slow`/`flaky_broken`, bind `127.0.0.1`).
- **[CRITIC]** Tests endpoints `/v1/models`, streaming SSE, `max_tokens`/`stop`, concurrence, logprobs OpenAI & natifs dans `tests/test_mock_server.py`.
- **[REFEREE]** **PASS** (0 processus orphelin).

### Boucle 09
- **[BUILDER]** Hooks d'injection de pannes dans `mock_server.py` (`--startup-delay-ms`, `--health-503-count`, `--cold-start-extra-ms`, `--fail-after-n` via `os._exit(137)`, `--truncate-sse`, `--stall-after-tokens`, `--malformed-json`, `--http-error-code`, `--spawn-helper-child`, `--bad-logprobs`, `--stderr-spam-kb`, `--exit-immediately`, en-têtes `X-Mock-*`).
- **[CRITIC]** Tests déterministes de chaque mode de panne dans `tests/test_mock_server.py`.
- **[REFEREE]** **PASS**.

### Boucle 10
- **[BUILDER]** Création de `llamabench/runner.py` (`LlamaServerRunner` : ports éphémères, `start_new_session=True`, drains bornés stdout/stderr anti-deadlock, registre global PGID + `atexit`, state machine `/health` 503->200, arrêt `SIGTERM` -> `SIGKILL` pgid -> `wait()`).
- **[CRITIC]** Ajout de `tests/test_runner_lifecycle.py` : `--spawn-helper-child` tué et récolté (`ProcessLookupError`), spam stderr 320 Ko sans blocage, crash immédiat < 2s, 503 perpétuel respectant `startup_timeout_s`.
- **[REFEREE]** **PASS** (0 zombie, 0 ResourceWarning).

### Boucle 11
- **[BUILDER]** Ajout de `LlamaCliRunner` (one-shot + parseur stderr timings `llama.cpp` anciens/nouveaux formats) et politique de retry borné (502/503/504/reset) dans `runner.py`.
- **[CRITIC]** Ajout de `tests/test_runner_metrics_bias.py` : `--cold-start-extra-ms 450` exclu des TTFT mesurés via warmup, garde division par 0 sur `0ms`, formats stderr `llama-cli`.
- **[REFEREE]** **PASS** (64/64 tests, mypy strict 0 erreur sur 19 fichiers, ruff OK).

## Phase 3 — Suite A : Raisonnement & Maths Déterministes

### Boucle 12
- **[BUILDER]** Création de `llamabench/tasks/__init__.py` (`BaseTask`, `build_task`, `load_jsonl_dataset` strict UTF-8/BOM + SHA-256 dataset + `max_items`).
- **[CRITIC]** Ajout de `tests/test_tasks_core.py` (IDs dupliqués, JSON cassé avec numéro de ligne exact, vide, champ manquant, BOM UTF-8).
- **[REFEREE]** Suppression import `Any` inutilisé. **PASS**.

### Boucle 13
- **[BUILDER]** Création de `llamabench/tasks/math_reasoning.py` (extracteur ordonné `\boxed{}`, `<answer>`, `####`, `Final Answer:` + vérificateur exact/symbolique pur Python sans `eval()`).
- **[CRITIC]** Tests anti-faux-positifs (`tests/test_math_reasoning.py`) : nombre intermédiaire CoT, sous-chaîne `12` vs `120`/`12.5`, refus spéculatif, multiples `\boxed{}`.
- **[REFEREE]** **PASS**.

### Boucle 14
- **[BUILDER]** Équivalences symboliques (polynômes sparse `Fraction`, radicaux `sqrt`, ensembles `{a,b}=={b,a}`, notation scientifique, pourcentages, séparateurs de milliers, multiplication implicite).
- **[CRITIC]** Tests DoS/injection (`9^9^9`, `2^100000`, `1/0`, parenthèses x40, `__import__`, `sqrt(-4)`, `x^50`, temps < 50ms). **Faille trouvée** : `15\%` non normalisé -> corrigé dans `_clean_latex_expr`.
- **[REFEREE]** Correction `RUF001` (`×`/`−` échappés). **PASS**.

### Boucle 15
- **[BUILDER]** Alignement `math_reasoning.jsonl` et profils `mock_server.py`.
- **[CRITIC]** **Bug de fixture découvert par audit** : `_MATH_WRONG["math-06"]` valait `3\sqrt{8}`, mathématiquement égal à `6\sqrt{2}`. Corrigé en `4\sqrt{3}`. Ajout `tests/test_math_integration.py`.
- **[REFEREE]** **PASS** (`q8_accurate == 1.0 > lora_coder > q6_balanced > q4_fast`).

### Boucle 16
- **[BUILDER]** Diagnostics détaillés d'échec (`extraction_method`, `normalized_extracted`, `normalized_expected`, `mismatch_reason`).
- **[CRITIC]** Tests de fuzzing sur entrées tronquées/malformées sans exception.
- **[REFEREE]** **PASS**.

## Phase 4 — Suite B : Génération de Code Python en Sandbox Isolé

### Boucle 17
- **[BUILDER]** Création de `llamabench/tasks/code_gen.py` : extracteur Python multi-blocs + harnais `sys.executable -I`, `start_new_session=True`, tempdir isolé, **verdict JSON sur FD pipe dédié (`pass_fds`) protégé par nonce 128-bit**.
- **[CRITIC]** Tests `tests/test_code_gen_security.py` : `while True: pass`, capture `BaseException`+sleep, récursion infinie, flood stdout + spoofing JSON, `os._exit(0)`, `sys.exit(0)`.
- **[REFEREE]** **PASS** (0 zombie).

### Boucle 18
- **[BUILDER]** Défense en profondeur : `RLIMIT_CPU`, `RLIMIT_AS=512 Mo`, `RLIMIT_FSIZE`, `RLIMIT_NOFILE` (sans toucher `RLIMIT_NPROC`), `sys.addaudithook` bloquant exec/fork/spawn/socket/ctypes/écritures et lectures hors sandbox, liste noire d'imports.
- **[CRITIC]** **Bug découvert par `test_sandbox_valid_code_and_safe_stdlib`** : `import heapq` déclenchait le hook `open()` sur `/usr/lib/python3.12/heapq.py`. Corrigé en pré-important la stdlib sûre avant d'activer l'audit hook (les `open()` directs restent bloqués).
- **[REFEREE]** **PASS** (12/12 attaques bloquées dont bombe RAM 1 Go).

### Boucle 19
- **[BUILDER]** Exécution granulaire par test unitaire (`tests_passed`, `tests_total`, tracebacks bornés, isolation namespace par test).
- **[CRITIC]** Tests `tests/test_code_gen.py` : état global, repr non-ASCII, vérification zéro dossier `/tmp/llamabench_sandbox_*` résiduel.
- **[REFEREE]** **PASS**.

### Boucle 20
- **[BUILDER]** Alignement profils `mock_server.py` (Suite B) et extraction de balises tronquées.
- **[CRITIC]** Ajout `tests/test_code_gen_integration.py` (4 profils).
- **[REFEREE]** **PASS** (`lora_coder == 1.0 >= q8_accurate > q6_balanced > q4_fast`).

### Boucle 21
- **[BUILDER]** Sémaphore asyncio borné (4 sandboxes concurrentes).
- **[CRITIC]** Stress-test `test_sandbox_concurrent_stress_mixed` (12 sandboxes simultanées : valides + boucles infinies + bombes RAM).
- **[REFEREE]** **PASS**.

## Phase 5 — Suites C (Perplexité) & D (Conformité Format)

### Boucle 22
- **[BUILDER]** Création de `llamabench/tasks/perplexity.py` (NLL/PPL pondérée par nombre exact de tokens, garde overflow `MAX_NLL_EXP=700`).
- **[CRITIC]** Tests `tests/test_perplexity.py` : preuve pondération vs moyenne naïve, BOS `None`, vide, `logprob > 0`, `NaN`/`-inf`.
- **[REFEREE]** **PASS**.

### Boucle 23
- **[BUILDER]** Fenêtre glissante `plan_sliding_windows` + couverture exacte overlap + rejet longueur tokens/logprobs incohérente.
- **[CRITIC]** Tests bornes `stride`, non double-comptage, absence de logprobs rejetée explicitement.
- **[REFEREE]** **PASS**.

### Boucle 24
- **[BUILDER]** Score normalisé Pareto conservant `perplexity` brute en métrique primaire.
- **[CRITIC]** Tests `tests/test_perplexity_integration.py` (classement `q8 < q6 < q4` + 4 modes chaos `--bad-logprobs`: `nan`, `positive`, `missing`, `truncated`).
- **[REFEREE]** **PASS**.

### Boucle 25
- **[BUILDER]** Création de `llamabench/tasks/format_compliance.py` (validateur JSON Schema pur Python, JSONPath, rejet `NaN`/`Inf`, clés dupliquées `object_pairs_hook`, mode strict vs Markdown).
- **[CRITIC]** Tests `tests/test_format_compliance.py` : `bool`≠`int`/`number`, `[1, true, 0, false]` distincts dans `uniqueItems`, `multipleOf` en `Decimal`, texte parasite après JSON.
- **[REFEREE]** **PASS**.

### Boucle 26
- **[BUILDER]** Garde profondeur JSON (`MAX_JSON_DEPTH=64`), formats `email`/`date`/`date-time`/`uuid`/`uri`, combinators `allOf`/`anyOf`/`oneOf`/`not`.
- **[CRITIC]** Fuzzing profondeur 120, date invalide `2025-02-30`, `oneOf` double match, octet NUL, JSON tronqué.
- **[REFEREE]** Corrections `ruff` (`RUF010`, `SIM102`). **PASS**.

### Boucle 27
- **[BUILDER]** Alignement profils `mock_server.py` pour Suite D.
- **[CRITIC]** Tests `tests/test_format_integration.py` vérifiant détection stricte des 2 blocs ```json de `q6_balanced` et acceptation en mode non strict.
- **[REFEREE]** **PASS**.

### Boucle 28
- **[BUILDER]** Création de `llamabench/tasks/scoring.py` (agrégation par suite + composite Pareto).
- **[CRITIC]** Tests `tests/test_scoring.py` (vide, 100% timeouts/erreurs, filtrage NaN/Inf).
- **[REFEREE]** **PASS** (mypy strict 0 erreur sur 36 fichiers).

## Phase 6 — Persistance SQLite Incrémentale & Reprise Crash

### Boucle 29
- **[BUILDER]** Création de `llamabench/storage.py` (WAL, `busy_timeout=15000`, `foreign_keys=ON`, `synchronous=NORMAL`, `isolation_level=None` + `BEGIN IMMEDIATE`, tables `schema_migrations`/`runs`/`model_runs`/`item_results`).
- **[CRITIC]** Tests `tests/test_storage.py` : upsert idempotent, incrément `attempt`, violation FK rejetée, surrogates UTF-8 et sorties 120 Ko tronquées proprement.
- **[REFEREE]** Suppression helper inutilisé `_sample_manifest`. **PASS**.

### Boucle 30
- **[BUILDER]** Verrou `RLock` + boucle retry backoff jitter sur `SQLITE_BUSY`/`SQLITE_LOCKED` + suivi `worker_pid`.
- **[CRITIC]** Tests `tests/test_storage_concurrency.py` : 8 threads × 30 écritures et 4 processus OS `spawn` × 25 écritures simultanées -> 0 erreur lock, 0 perte, `integrity_check == ok`.
- **[REFEREE]** **PASS**.

### Boucle 31
- **[BUILDER]** `find_resumable_run`, `verify_resume_compatibility` (drift manifeste/modèle/dataset), `recover_stale_model_runs`, filtrage `--retry-errors`.
- **[CRITIC]** Tests `tests/test_storage_resume.py` : drift température bloqué sans `--force-resume`, `--retry-errors` ne relance que les échecs/timeouts.
- **[REFEREE]** **PASS**.

### Boucle 32
- **[BUILDER]** Requêtes analytiques `build_run_analytics` (synthèse modèle, distributions TTFT/latence/tok/s, questions échouées/divergentes).
- **[CRITIC]** Test sur DB mixte (vide, 100% timeout, 400 items) dans `tests/test_storage.py`.
- **[REFEREE]** **PASS**.

### Boucle 33
- **[BUILDER]** `checkpoint()` WAL à la fermeture et initialisation transactionnelle atomique du schéma.
- **[CRITIC]** Test sous-processus `os._exit(1)` sans `close()` ni `checkpoint()` -> réouverture DB `integrity_check == ok`, 5/5 items préservés, récupération `running -> interrupted`.
- **[REFEREE]** **PASS** (6/6 tests Phase 6, mypy strict 0 erreur sur 40 fichiers, ruff OK).

## Phase 7 — Orchestrateur, Chaos & CLI

### Boucle 34
- **[BUILDER]** Création de `llamabench/orchestrator.py` + raccordement `RuntimeConfig` (`code_timeout_s`, `code_memory_limit_mb`, `perplexity_window`, `perplexity_stride`, `use_native_endpoint`) et correction perplexité corpus pondérée par tokens dans `scoring.py`.
- **[CRITIC]** Ajout de `tests/test_orchestrator.py` (isolation échec démarrage modèle 1 vs modèle 2, exclusion warmup des items et TTFT mesurés, `peak_ram_mb > 0`) et test pondération inter-documents dans `tests/test_scoring.py`.
- **[REFEREE]** **PASS**.

### Boucle 35
- **[BUILDER]** Annulation immédiate de la tâche `evaluate_item` en cours sur `SIGINT`/`SIGTERM` via `asyncio.wait({eval_task, stop_task})`, statut `interrupted`, arrêt PGID et checkpoint SQLite.
- **[CRITIC]** Ajout de `tests/test_chaos_crash_resume.py` : crash mid-run (`--fail-after-n 3`) + reprise `--resume --retry-errors`, et vrai `SIGTERM` sur sous-processus CLI -> code 130, 0 processus `mock_server` orphelin, reprise `--resume` préservant `attempt == 1` et `created_at` des items déjà réussis.
- **[REFEREE]** **PASS**.

### Boucle 36
- **[BUILDER]** Auto-restart borné du serveur sur `SERVER_CRASH` et classification fine (`STREAM_TRUNCATED`, `TIMEOUT`, `HTTP_ERROR`, `MALFORMED_RESPONSE`).
- **[CRITIC]** Ajout de `tests/test_chaos_fault_injection.py` couvrant SSE tronqué, stall timeout, HTTP 500/503, JSON malformé et crash `os._exit(137)` + auto-restart (`restart_count >= 1`).
- **[REFEREE]** **PASS**.

### Boucle 37
- **[BUILDER]** Création de `llamabench/cli.py` (`validate`, `run`, `report`, `status`, `export`, `mock-server`, alias `--out`/`--output`, codes de retour stricts `0`/`1`/`2`/`130`).
- **[CRITIC]** Ajout de `tests/test_cli.py` (validation manifeste, modèle inconnu exit 1, flag inconnu exit 2, exports JSON/CSV).
- **[REFEREE]** **PASS** (`python3 -m llamabench validate examples/mock_benchmark.yaml` valide).

### Boucle 38
- **[BUILDER]** Capture des métadonnées environnementales (`describe_env`), empreinte SHA-256 du manifeste et des datasets.
- **[CRITIC]** Ajout de `tests/test_reproducibility.py` : double run indépendant -> scores/pass/sorties/perplexités strictement identiques + invariants `0 < ttft_ms <= total_ms`, `gen_tok_s > 0`, `peak_ram_mb > 0`.
- **[REFEREE]** **PASS** (14/14 tests Phase 7, mypy strict 0 erreur sur 47 fichiers, ruff OK, 0 orphelin).

## Phase 8 — Rapport HTML Autonome & Graphiques SVG Purs

### Boucle 39
- **[BUILDER]** Création de `llamabench/report_charts.py` : calcul exact `compute_pareto_frontier` (ex-aequo tous Pareto-optimaux, dominés exclus, `NaN`/`Inf` filtrés) et générateurs SVG purs (Pareto scatter+ligne, boîtes à moustaches TTFT/latence, barres groupées par suite, palette Okabe-Ito, ARIA `role="img"`, `<title>`).
- **[CRITIC]** Ajout de `tests/test_report_charts.py` (0/1/N modèles, égalités, XML strict `ET.fromstring()`, zéro `NaN`/`Infinity`).
- **[REFEREE]** Correction `mypy --strict` : ajout `TypeGuard[int | float]` sur `_is_finite_num`. **PASS**.

### Boucle 40
- **[BUILDER]** Moteur de diff côte à côte (`build_side_by_side_diff_html` via `difflib.SequenceMatcher`, référence = meilleur modèle passant sinon attendu, troncature sûre > 4000 caractères avec compteur d'octets).
- **[CRITIC]** Ajout de `tests/test_report_diff.py` (sortie 50 Ko, payloads `<script>`/`onerror`/`<style>`, Unicode/LaTeX).
- **[REFEREE]** **PASS**.

### Boucle 41
- **[BUILDER]** Assemblage `generate_html_report` et `write_html_report` dans `llamabench/report.py` : fichier HTML5 unique autonome, zéro CDN externe, KPIs, tableau triable, filtres diff, pied de page reproductibilité, échappement JSON `\u003c`/`\u003e`/`\u0026`/`\u2028`/`\u2029`.
- **[CRITIC]** Audit XSS global dans `tests/test_report_html.py` (injection sur `name`, `model_id`, `model_path`, `prompt`, `output`, `error_message`, `diagnostics`).
- **[REFEREE]** **PASS**.

### Boucle 42
- **[BUILDER]** Anti-collision des étiquettes Pareto (`_place_labels_without_overlap`) bornée strictement dans le `viewBox`, troncature propre des noms de 80 caractères, affichage `N/A` VRAM sans GPU.
- **[CRITIC]** Test 2 modèles quasi superposés + nom 80 chars + 10 modèles dans `tests/test_report_charts.py`.
- **[REFEREE]** **PASS**.

### Boucle 43
- **[BUILDER]** JS vanilla strictement sans `innerHTML` ni `eval` (`textContent`, `dataset`, `hidden`, `classList`).
- **[CRITIC]** Stress-test 8 modèles x 50 items = 400 résultats (< 1s) et audit DOM-XSS dans `tests/test_report_html.py`.
- **[REFEREE]** **PASS**.

### Boucle 44
- **[BUILDER]** `verify_report_html` initialement par regex, puis **renforcé avec `html.parser.HTMLParser` stdlib** après qu'un test XSS ait révélé un faux positif regex sur `onerror=` correctement échappé (`&lt;img src=x onerror=&quot;...&quot;&gt;`).
- **[CRITIC]** Ajout de `tests/test_report_e2e.py` (génération et audit d'un vrai rapport via CLI).
- **[REFEREE]** **PASS** (7/7 tests Phase 8, mypy strict 0 erreur sur 54 fichiers).

## Phase 9 — Red-Teaming Système, Hygiène & Compatibilité `llama.cpp`

### Boucle 45
- **[BUILDER]** Vérification de la fermeture systématique des FDs, pipes, sockets, connexions SQLite et répertoires sandbox dans toute la base.
- **[CRITIC]** Ajout de `tests/test_resource_leaks.py` (cycles start/stop avec `--spawn-helper-child`, crash immédiat, sandbox valide + timeout) : `/proc/self/fd` stable, `/tmp/llamabench_sandbox_*` vide, 0 orphelin.
- **[REFEREE]** Correction `SIM105` via `contextlib.suppress`. **PASS**.

### Boucle 46
- **[BUILDER]** Revue des interactions multi-pannes entre auto-restart, reprise, métriques partielles et génération HTML.
- **[CRITIC]** Ajout de `tests/test_chaos_gauntlet.py` : 5 modèles simultanés (sain, crash démarrage, crash mid-run + auto-restart, SSE tronqué, cold-start 400ms + warmup) + reprise `--resume` + `verify_report_html()` + `integrity_check == ok` + 0 orphelin.
- **[REFEREE]** **PASS**.

### Boucle 47
- **[BUILDER]** Rédaction de `README.md` complet (installation, CLI, manifestes YAML/TOML, mode mock vs `llama.cpp`).
- **[CRITIC]** Ajout de `tests/test_static_hygiene.py` vérifiant par AST/regex sur `llamabench/` : zéro `shell=True`, zéro `eval()`, zéro `except:` nu, zéro `TODO`/`FIXME`, zéro `# type: ignore`.
- **[REFEREE]** **PASS**.

### Boucle 48
- **[BUILDER]** Validation fine des variantes `llama.cpp` (`--lora`, `--lora-scaled`, `/health` variants, fallback 404 -> `/v1/models`, timings `llama-cli`, `/completion` logprobs natif).
- **[CRITIC]** Ajout de `tests/test_llama_cpp_compat.py`.
- **[REFEREE]** Correction `SIM300` et `RUF002`. **PASS** (6/6 tests Phase 9, mypy strict 0 erreur sur 57 fichiers).

## Phase 10 — Certification Finale E2E & Livrables

### Boucle 49
- **[BUILDER]** Finalisation de `examples/mock_benchmark.yaml` (matrice 4 modèles sur les 4 suites complètes avec warmup=1).
- **[CRITIC]** Parcours CLI clean-room complet : `validate` -> `run` (`reports/final_bench.sqlite`, `reports/final_report.html`, 196/196 items, 4/4 modèles complets, 0 échec) -> `status` -> `export` JSON (`reports/final_export.json`) & CSV (`reports/final_export.csv`).
- **[REFEREE]** `verify_report_html(reports/final_report.html)` -> `[]` (120 390 octets, zéro CDN, zéro XSS, SVG XML valides). Profils vérifiés : `q4_k_m_fast` (0.545 @ 222.2 tok/s, PPL 5.197) < `q6_k_balanced` (0.699 @ 133.3 tok/s, PPL 3.271) < `q6_k_lora_coder` (0.815 @ 105.3 tok/s, PPL 2.604, Code=1.000) < `q8_0_accurate` (0.880 @ 83.3 tok/s, PPL 2.285, Maths=1.000, JSON=1.000).

### Boucle 50
- **[BUILDER]** Audit final du journal (`docs/iterations_log.md` : 50 boucles distinctes) et publication du rapport autonome `llamabench_report.html`.
- **[CRITIC]** **Faux positif détecté lors du gate final sur `test_chaos_gauntlet.py`** : `list_live_child_pids_matching("llamabench.mock_server")` matchait la commande shell parent contenant le texte de vérification. Corrigé par ajout de `list_live_mock_server_pids()` dans `llamabench/metrics.py` inspectant strictement `argv` (`python* -m llamabench.mock_server`).
- **[REFEREE]** Gate final intégral (146/146 tests PASS, 0 failed, 0 skipped, `mypy --strict` 0 erreur, `ruff check` 0 erreur, 0 processus `mock_server` résiduel, 0 dossier sandbox `/tmp`).

---

## v0.2.0 — Réécriture complète en Rust pur (zéro crate Cargo) + assembleur x86_64

- **[BUILDER]** Suppression de la base Python (`llamabench/`, `pyproject.toml`, `tests/*.py`), migration des 4 jeux de données vers `data/*.jsonl` (embarqués via `include_str!`), et réécriture intégrale en Rust `edition = 2021` (`[dependencies]` vide dans `Cargo.toml`) + archive statique `libllamabench_asm.a` assemblée par `build.rs` (`as --64`, `ar rcs`) :
  - `asm/syscalls_x86_64.S` : `lb_sys_getpid`, `lb_sys_setsid`, `lb_sys_kill`, `lb_sys_prctl_pdeathsig`, `lb_sys_setrlimit`, `lb_sys_clock_monotonic_ns`, `lb_rdtscp`, `lb_lfence`, `lb_exit_group`.
  - `asm/kernels_x86_64.S` (SSE2 pur) : `lb_simd_find_byte`, `lb_simd_has_nul`, `lb_simd_sum_neg_logprobs`, `lb_fnv1a64`.
  - Modules Rust : `sys_asm`, `sha256`, `json`, `yaml`, `toml_lite`, `types`, `config`, `http_client`, `metrics`, `mock_server`, `runner`, `tasks/{mod,math_reasoning,code_gen,perplexity,format_compliance,scoring}`, `storage` (FFI directe `libsqlite3`), `orchestrator`, `report_charts`, `report`, `cli`.
  - Transparence Suite B (`code_gen`) : le code Python candidat reste exécuté via `python3 -I` dans un sous-processus isolé durci par nos syscalls ASM (`setsid`, `PR_SET_PDEATHSIG(SIGKILL)`, `setrlimit`, `kill(-pgid, SIGKILL)`) + pipe FD dédié à nonce 128-bit + `sys.addaudithook`.
- **[CRITIC]** Création de `tests/integration_chaos.rs` (26 tests couvrant les 13 symboles ASM, vecteurs NIST SHA-256, JSON strict, YAML 1.2 Norvège, TOML 1.0, parité SHA-256 YAML/TOML, HTTP/SSE chunked/CRLF/UTF-8 scindé/idle/tronqué, anti-zombie `--spawn-helper-child` & spam stderr 320 Ko, Suite A anti-faux-positifs & DoS, Suite B 10 attaques bloquées, Suite C PPL pondérée & `--bad-logprobs`, Suite D JSON Schema strict, SQLite FFI 8 threads & 4 processus CLI concurrents, chaos 5 modèles + auto-restart, vrai `SIGTERM` -> code `130` + `--resume`, reproductibilité double run, XSS + stress HTML 8x50 < 1s).
  - **4 bugs réels détectés et corrigés** :
    1. `src/runner.rs` (`resolve_llamabench_exe`) : prise en charge du chemin de tests Cargo 1.100 `target/<profile>/build/<pkg>/<hash>/out/`.
    2. `src/json.rs` (`parse_array` / `parse_object`) : contrôle `depth > MAX_JSON_DEPTH` dès l'entrée pour bloquer les tableaux/objets vides imbriqués à profondeur 65+.
    3. `src/tasks/code_gen.rs` : résolution préalable de `sys.executable` (cached `OnceLock`) avant `env("PATH", "")` pour éviter l'exit `127` du shim shell `/opt/pyenv/shims/python3`.
    4. `src/runner.rs` (`completion_logprobs`) : rejet `ErrorCategory::BadLogprobs` quand `tokens.len() != lps.len()` (logprobs tronqués).
    5. `src/report.rs` (`verify_report_html`) : saut des corps `<script>`/`<style>` lors du scan des attributs HTML `on*`.
- **[REFEREE]** Certification finale v0.2.0 :
  - `cargo build --release` : binaire `target/release/llamabench` de **1,8 Mo**, 13 symboles ASM vérifiés via `nm -g --defined-only`, zéro crate externe (`ldd` : `libsqlite3.so.0`, `libgcc_s.so.1`, `libm.so.6`, `libc.so.6`).
  - `cargo test` : **26/26 PASS** (0 échec, 0 ignoré).
  - `cargo clippy --all-targets -- -D warnings` : **0 warning, 0 erreur**.
  - `cargo fmt` appliqué et revalidé.
  - E2E release (`examples/mock_benchmark.yaml`, fingerprint `5cf4bb5378e67a48e8302232ae99b2b150e57fa06f21e4ba2c7f62f0fad926fb` identique au TOML) : **196/196 items**, 4/4 modèles complets, 0 erreur, 0 processus `mock-server` orphelin, 0 dossier `/tmp/llamabench_sandbox_*`.
  - Scores : `q4_k_m_fast` 0.545 @ 222.2 tok/s (PPL 5.191, RAM 2.3 Mo) < `q6_k_balanced` 0.699 @ 133.3 tok/s (PPL 3.288, RAM 2.3 Mo) < `q6_k_lora_coder` 0.814 @ 105.3 tok/s (PPL 2.667, Code=1.000, RAM 2.2 Mo) < `q8_0_accurate` 0.881 @ 83.3 tok/s (PPL 2.265, Maths=1.000, JSON=1.000, RAM 2.3 Mo).
  - `reports/final_report.html` : 118 661 octets, 4 SVG purs sans `NaN`/`Infinity`, zéro CDN, zéro `innerHTML`.

---

## v0.3.0 — Optimisation extrême (AVX2/BMI2, SHA-256 ASM, HTTP Keep-Alive, SQLite stmt cache & zéro allocation)

- **Couche 1 — Assembleur x86_64 & horloge vDSO** (`asm/syscalls_x86_64.S`, `asm/kernels_x86_64.S`, `asm/sha256_x86_64.S`, `src/sys_asm.rs`, `src/sha256.rs`) :
  - `lb_cpu_has_avx2_bmi2` (CPUID leaf 1 `OSXSAVE+AVX`, `xgetbv` XMM+YMM, leaf 7 `BMI1+AVX2+BMI2`, résultat mis en cache dans `.bss lb_cpu_caps`) et `lb_sys_poll_fd` (syscall Linux #7, `POLLIN | POLLHUP = 0x0011`).
  - `lb_simd_find_byte`, `lb_simd_has_nul` (`vpminub`), `lb_simd_sum_neg_logprobs` (8× `f64`/itér. double accumulateur) promus AVX2 64B/32B + BMI1 `tzcnt` + `vzeroupper` avec fallback SSE2 ; `lb_fnv1a64` déroulé 4×.
  - Nouveaux kernels `lb_simd_find_json_special` (`"`, `\`, `< 0x20` via `vpsubusb 0x1f`) et `lb_simd_find_html_special` (`<`, `>`, `&`, `"`, `'`) avec constantes `.rodata` 32 o pré-diffusées et sorties courtes `< 16 o`.
  - Nouveau fichier `asm/sha256_x86_64.S` (`lb_sha256_compress`) : 64 rondes déroulées, chemin AVX (`vpshufb` + message schedule vectorisé 4 mots) et rondes BMI2 `rorx` à chargement unique `WK[i]` + fallback x86_64 standard (`ror`). `src/sha256.rs` compresse sans allocation tas sur blocs complets + padding pile `[u8; 128]`.
  - `monotonic_ns()` basculé vers vDSO libc `clock_gettime(CLOCK_MONOTONIC)` (fallback `monotonic_ns_raw_syscall()` conservé). Total : **19 symboles `lb_*`** vérifiés dans `target/debug/llamabench` (18 `T` + 1 `B`).
- **Couche 2 — Pipelines JSON, SVG & HTML zéro allocation** (`src/json.rs`, `src/report_charts.rs`, `src/report.rs`) :
  - `write_i64_stack` avec table `DIGIT_PAIRS` (200 o), `write_json_str` via `simd_find_json_special` (+ scan inline `< 16 o`), `parse_string` avec scan inline `<= 16 o` et `from_utf8_unchecked` sur tranches bornées ASCII de `&str` déjà validé, `parse_hex4` par nibbles, accumulateur `i64` rapide (`<= 18` chiffres), fast-path `to_html_safe_json`.
  - `escape_xml_into` vectorisé (`simd_find_html_special`), génération SVG directe `fmt::Write`, `truncate_display` `Cow<'_, str>`, diff côte à côte itératif sans `Vec<&str>`, `write_pct`/`write_f` directs.
- **Couche 3 — HTTP/1.1 Keep-Alive, SSE zéro copie & `mock-server` réactif** (`src/http_client.rs`, `src/runner.rs`, `src/mock_server.rs`) :
  - `HttpConnPool` (socket persistante Keep-Alive, reconnexion transparente unique sur fermeture serveur, cache `SocketAddr`, `TCP_NODELAY`, cache `setsockopt` timeouts), `find_double_crlf`, parseur SSE par curseur (`copy_within`).
  - Boucle `accept` de `mock_server` remplacée (`sleep(15ms)` -> `poll_fd(listen_fd, 50)`) + boucle HTTP/1.1 Keep-Alive (`Connection: close` conservé sur SSE, JSON malformé et erreurs `>= 400`).
- **Couche 4 — SQLite FFI cache de statements, `SQLITE_STATIC` & mmap** (`src/storage.rs`, `src/tasks/scoring.rs`) :
  - Cache de statements préparés dans `RawDb` (`BEGIN IMMEDIATE`, `COMMIT`, `ROLLBACK`, `UPSERT_ITEM_SQL`, `COUNT_ITEMS_SQL`) finalisés avant `sqlite3_close` dans `Drop`.
  - `bind_params_static` (`SQLITE_STATIC`) avec `sqlite3_reset` + `sqlite3_clear_bindings` garantis en sortie de closure (succès ou erreur), suppression de `bind_params` inutilisé.
  - Pragmas `cache_size = -64000`, `temp_store = MEMORY`, `mmap_size = 268435456`, fast-path `"{}"`/`"[]"`, analytiques sur références empruntées (`summarize_task_row_refs`).
- **Couche 5 — Monitoring `/proc` O(arbre), sandbox `poll_fd` & évaluateurs** (`src/metrics.rs`, `src/tasks/code_gen.rs`, `src/tasks/format_compliance.rs`, `src/tasks/math_reasoning.rs`) :
  - `collect_tree_fast` via `/proc/<pid>/task/*/children` + `read_proc_stat_fast` (lecture unique pile `[u8; 512]`, champ 24 RSS, `sysconf(_SC_PAGESIZE)`), fallback scan `/proc`.
  - `code_gen` : sémaphore 4 slots + attente non bloquante via `read_fd_into_bounded` et `poll_fd` ASM (remplace `sleep(10ms)`). Note : le code candidat Python reste exécuté via `python3 -I` dans ce sandbox durci.
  - `format_compliance` : `uniqueItems` zéro alloc `json_equal` (`<= 16`) et `HashSet<String>` + `canonical_key_into` réutilisable (`> 16`).
  - `math_reasoning` : PGCD binaire de Stein (`trailing_zeros()`), fast-path ASCII et gardes `contains`/`is_ascii` dans `clean_latex_expr`.
- **Profil compilateur / linker** (`Cargo.toml`, `.cargo/config.toml`) : `version = "0.3.0"`, `lto = "fat"`, `codegen-units = 1`, `strip = "symbols"`, `rustflags = ["-C", "target-cpu=native"]` (`[dependencies]` toujours vide).
- **Tableau exact AVANT (v0.2.0) vs APRÈS (v0.3.0)** (`cargo test --release --test perf_bench -- --ignored --nocapture` + E2E release) :

| Métrique | v0.2.0 (AVANT) | v0.3.0 (APRÈS) | Speedup / Δ |
|---|---:|---:|---:|
| `simd_find_byte_64k` | 12,60 Go/s (104,04 ms) | 47,26 Go/s (27,74 ms) | **3,75×** |
| `simd_has_nul_64k` | 12,72 Go/s (103,04 ms) | 53,59 Go/s (24,46 ms) | **4,21×** |
| `simd_sum_neg_logprobs` | 10,23 Go/s (64,08 ms) | 35,93 Go/s (18,24 ms) | **3,51×** |
| `fnv1a64_4k` | 0,58 Go/s (352,45 ms) | 0,64 Go/s (318,15 ms) | **1,10×** |
| `sha256_64k` | 151,43 Mo/s (1 731,08 ms) | 245,89 Mo/s (1 066,10 ms) | **1,62×** |
| `json_parse_strict` | 95,86 Mo/s (123,79 ms) | 143,37 Mo/s (82,77 ms) | **1,50×** |
| `json_to_string` | 149,98 Mo/s (157,86 ms) | 347,79 Mo/s (68,08 ms) | **2,32×** |
| `escape_xml_4k` | 216,95 Mo/s (371,70 ms) | 3 700,92 Mo/s (21,79 ms) | **17,06×** |
| `sqlite_200_upserts` | 30,41 ms (`setup_all=123,36`) | 10,50 ms (`setup_all=80,23`) | **2,90×** |
| `sqlite_build_analytics` | 25,88 ms | 10,62 ms | **2,44×** |
| `report_html_8x50` | 6,52 ms/rapport | 1,61 ms/rapport | **4,05×** |
| `sample_process_ram_mb` | 2 234,31 µs/sample | 35,30 µs/sample | **63,29×** |
| `code_gen_sandbox_run` | 153,12 ms/run | 115,08 ms/run | **1,33×** |
| `format_compliance_eval` | 4,51 µs/eval | 2,49 µs/eval | **1,81×** |
| `math_reasoning_check` | 7,31 µs/eval | 4,29 µs/eval | **1,70×** |
| `http_40_health` | 608,64 ms (15 216,0 µs/req) | 14,21 ms (355,3 µs/req) | **42,83×** |
| `http_pool_40_health` (Keep-Alive) | — (608,64 ms sans pool) | 3,97 ms (99,2 µs/req) | **153,31×** |
| `http_20_nonstream_chat` | 306,79 ms (15 339,3 µs/req) | 17,03 ms (851,3 µs/req) | **18,01×** |
| `http_pool_20_nonstream` (Keep-Alive) | — (306,79 ms sans pool) | 13,40 ms (670,2 µs/req) | **22,89×** |
| `http_20_sse_chat` | 306,18 ms (15 308,8 µs/req) | 18,53 ms (926,4 µs/req) | **16,52×** |
| `monotonic_ns` | 1 087,89 ns/call | 27,81 ns/call | **39,12×** |
| `release_binary_bytes` | 1 786 184 o | 1 576 496 o | **−11,74%** |
| `total_tsc_cycles` | 15 218 225 007 | 6 842 327 892 | **2,22×** |
| `e2e_mock_benchmark_ms` | 61 469,73 ms | 58 335,30 ms | **−3 134,43 ms (−5,10%)** |

  *(Note : `e2e_mock_benchmark_ms` inclut ~55 s de `thread::sleep` intentionnels dans `mock-server` pour simuler TTFT et latence token ; le surcoût pur d'orchestration passe de ~6,5 s à ~3,1 s.)*

- **Validation finale v0.3.0** :
  - `cargo build && cargo build --release` : exit `0`, binaire `target/release/llamabench` **1 576 496 octets** (`ldd` : `libsqlite3.so.0`, `libgcc_s.so.1`, `libm.so.6`, `libc.so.6`).
  - `cargo test --test integration_chaos` : **34/34 PASS** (18,01 s) incluant les 8 nouveaux tests v0.3.0 (CPUID, SIMD JSON/HTML exhaustifs `0..=130` + `1025`, SHA-256 ASM `0..=200` + 1 Mio vs référence scalaire, `poll_fd` timeout/lecture/`POLLHUP`, `HttpConnPool` réutilisation 1 socket + reconnexion transparente, `sample_process_ram_mb` vs `/proc/<child>/status` `VmRSS`, `uniqueItems` 20 éléments).
  - `cargo clippy --all-targets -- -D warnings` : **0 warning, 0 erreur**.
  - `cargo fmt --check` : exit `0`.
  - E2E release clean-room (`examples/mock_benchmark.yaml`, fingerprint `5cf4bb5378e67a48e8302232ae99b2b150e57fa06f21e4ba2c7f62f0fad926fb`) : **196/196 items**, `status: completed`, 0 processus orphelin, 0 dossier `/tmp/llamabench_sandbox_*`, `reports/final_report.html` **119 253 octets** (4 SVG purs, `ext_tags=[]`, zéro `NaN`/`Infinity`/`innerHTML`).

