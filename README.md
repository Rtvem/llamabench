# `llamabench`

Orchestrateur CLI Python 3.12 **zéro dépendance** (typage strict `mypy --strict`, `asyncio` + `subprocess`, stdlib pure) pour évaluer et comparer des checkpoints GGUF, des quantifications (`Q4_K_M`, `Q6_K`, `Q8_0`, `FP16`) et des adaptateurs LoRA servis via `llama.cpp` (`llama-server` ou `llama-cli`), ainsi qu'un **serveur HTTP mock OpenAI-compatible** intégré pour les tests hors GPU.

## Fonctionnalités

- **Manifestes YAML 1.2 / TOML** (`llamabench/config.py`, `llamabench/yaml_lite.py`) :
  - Validation stricte, héritage `defaults`, interpolation `${VAR}` / `${VAR:-default}`, multi-LoRA (`--lora` / `--lora-scaled`), rejet des flags réservés et métacaractères shell, empreinte SHA-256 canonique.
- **Pilotage anti-zombie des processus** (`llamabench/runner.py`, `llamabench/metrics.py`) :
  - `start_new_session=True`, registre global PGID + `atexit`, arrêt garanti `SIGTERM -> SIGKILL` du groupe de processus, drains bornés `stdout`/`stderr`, sondage `/health` (503 → 200), warmup cold-start exclu des métriques TTFT/tok/s.
  - Suivi pic RAM sur l'arbre de processus (`psutil` optionnel ou fallback `/proc/<pid>/status`) et pic VRAM via `nvidia-smi` avec fallback propre `None` / `N/A`.
- **4 suites d'évaluation intégrées** (`llamabench/tasks/`) :
  1. `math_reasoning` (15 items) : extracteur ordonné (`\boxed{}`, `<answer>`, `####`, `Final Answer:`) et vérificateur exact/symbolique pur Python sans `eval()`.
  2. `code_gen` (12 items) : sandbox sous-processus isolé (`-I`, tempdir éphémère, `RLIMIT_CPU`/`RLIMIT_AS`/`RLIMIT_FSIZE`/`RLIMIT_NOFILE`, `sys.addaudithook`, pipe FD dédié avec nonce 128-bit, `killpg` sur timeout).
  3. `perplexity` (10 textes) : NLL/perplexité pondérée par nombre exact de tokens, fenêtre glissante avec `stride`, endpoints OpenAI `/v1/completions` et natif `llama.cpp` `/completion`, rejet explicite des logprobs absents/positifs/`NaN`.
  4. `format_compliance` (12 schémas) : validateur JSON Schema pur Python (chemins JSONPath, rejet clés dupliquées/`NaN`/`Infinity`, `bool` ≠ `int`/`number`, `uniqueItems`, `Decimal` `multipleOf`, `format`, `oneOf`/`anyOf`/`allOf`/`not`, mode strict brut vs Markdown).
- **Persistance SQLite incrémentale & reprise** (`llamabench/storage.py`) :
  - Mode WAL + `BEGIN IMMEDIATE` + backoff jitter, reprise `--resume`, `--retry-errors`, détection de drift config/dataset (`--force-resume`), récupération après crash brutal et gestion propre `SIGINT`/`SIGTERM`.
- **Rapport HTML5 autonome** (`llamabench/report.py`, `llamabench/report_charts.py`) :
  - Fichier unique **sans CDN externe**, graphiques **SVG purs** (frontière de Pareto 2D, boîtes à moustaches TTFT/latence, barres groupées par suite), tableau triable (JS vanilla sans `innerHTML`), diff côte à côte XSS-safe des questions ratées ou divergentes.

## Utilisation CLI

```bash
# Valider un manifeste et ses jeux de données JSONL
python3 -m llamabench validate examples/mock_benchmark.yaml

# Lancer le benchmark complet en mode mock (sans GPU ni binaire llama.cpp)
python3 -m llamabench run examples/mock_benchmark.yaml \
  --db reports/final_bench.sqlite \
  --report reports/final_report.html

# Reprendre un run interrompu (en relançant uniquement les erreurs/timeouts)
python3 -m llamabench run examples/mock_benchmark.yaml \
  --db reports/final_bench.sqlite --resume --retry-errors

# Consulter l'état, regénérer un rapport ou exporter en JSON / CSV
python3 -m llamabench status --db reports/final_bench.sqlite
python3 -m llamabench report --db reports/final_bench.sqlite --out reports/rebuilt.html
python3 -m llamabench export --db reports/final_bench.sqlite --format json --out reports/export.json
python3 -m llamabench export --db reports/final_bench.sqlite --format csv --out reports/export.csv

# Lancer manuellement le serveur mock OpenAI-compatible
python3 -m llamabench mock-server --port 8080 --profile q8_accurate
```

Pour un vrai serveur `llama.cpp`, voir [examples/real_llama_cpp.yaml](examples/real_llama_cpp.yaml).

## Vérifications qualité

```bash
PYTHONPATH=/home/antigravity pytest -v
mypy --strict llamabench tests
ruff check llamabench tests
```
