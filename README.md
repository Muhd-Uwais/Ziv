<div align="center">
  <img src="https://github.com/Muhd-Uwais/Pong/blob/master/ziv_logo.svg?raw=true" alt="Ziv logo" width="120"/>
  <h1>Ziv</h1>
  <p><strong>Local semantic code search for Python repositories — no cloud, no API keys.</strong></p>
</div>

<div align="center">

[![PyPI version](https://img.shields.io/pypi/v/ziv?color=blue&label=pypi)](https://pypi.org/project/ziv/)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-Apache%202.0-green)](LICENSE)
[![Status](https://img.shields.io/badge/status-0.4.0rc1%20(pre--release)-orange)]()
[![Platform](https://img.shields.io/badge/platform-Linux%20%7C%20Windows-lightgrey)]()

</div>

<div align="center">
  <img src="https://github.com/Muhd-Uwais/Pong/blob/master/ziv_demo.gif?raw=true" alt="ziv demo" width="700"/>
</div>

---

> **Pre-release (`0.4.0rc1`):** This documentation reflects the `0.4.0rc1` release candidate. `ziv init` has been replaced by the `ziv model` lifecycle commands, and `ziv config` has been added.
>
> **⚠️ Performance & Optimization Notice:** The embedding models and surrounding workflows in `0.4.0rc1` are **not yet optimized**. Benchmarking is actively underway on this release candidate, and targeted performance optimizations will follow immediately after—leading up to the **stable `0.4.0` release next Friday, December 18, 2026 (`18-Dec-2026`)**. Stay tuned!

---

## What is Ziv?

Most codebases are navigated with grep and guesswork. Ziv fixes that.

Instead of hunting for exact keywords, ask questions like *"where is authentication handled?"* and get the most relevant files back based on meaning, not string matches. No more reading 50 files to find the one that matters.

Everything runs on your machine — no cloud, no API keys, no code leaving your environment.

---

## Who Is It For?

- Developers joining a new codebase at a new job who need to understand the project quickly
- Open source contributors navigating an unfamiliar project before submitting a fix
- Developers working on large Python projects with many files spread across many modules
- Anyone who has spent more time grepping than coding
- Teams wanting fast, private, offline code intelligence with zero infrastructure

---

## Features

- **Natural language search** — query your code with plain English using semantic similarity (cosine distance)
- **Fully local & private** — embedding models and FAISS indexes run entirely on your machine; no data is sent anywhere
- **Model registry & lifecycle management** — install, inspect, list, switch default models, and safely remove unused models via `ziv model`
- **Index & query model validation** — detects model and dimension mismatches between index creation and search so stale or mismatched embeddings fail loudly instead of returning silent noise
- **Global configuration controls** — manage defaults (`top_k`, active model, schema info) and reset settings via `ziv config`
- **ONNX-accelerated inference** — runs ONNX embedding models locally with multi-threaded ONNX Runtime
- **Incremental indexing** — chunks are content-hashed; re-running `build-index` only embeds files that changed, not the entire codebase
- **Smart directory pruning** — automatically skips `.git`, `__pycache__`, virtual environments, build artefacts, and more
- **Background embedding server** — loads the selected model once into a persistent FastAPI process with health telemetry (`load_duration`, `loaded_at`) and per-start `--model` override support
- **Rich CLI output & fast startup** — deferred heavy imports for snappy CLI commands alongside color-coded tables, progress bars, spinners, and panels powered by [Rich](https://github.com/Textualize/rich)
- **Port auto-selection** — the embedding server picks a free port automatically if you don't specify one

---

## Installation

```bash
pip install ziv
```

To install the `0.4.0rc1` pre-release directly:

```bash
pip install --pre "ziv==0.4.0rc1"
```

After installing, install an embedding model using `ziv model install` (see [Quickstart](#quickstart) below). Requires Python 3.10+.

> **Warning:** Current version supports Python files only. Support for JavaScript, TypeScript, Rust, and other languages is planned for future versions.

---

## Quickstart

```bash
# Step 1: Go to your Python project
cd your-python-project

# Step 2: Install an embedding model (downloads model on first install)
ziv model install

# Step 3: Start the background server (optionally override model with --model)
ziv start

# Step 4: Build the index (run once, or after significant changes)
ziv build-index

# Step 5: Search your codebase
ziv search "where is request context handled?"

# Step 6: Stop the server when done
ziv stop
```

Example output:

```
🔍 Query: "where is request context handled?" — 3 results found

╭───┬──────────────────────────────────────┬───────╮
│ # │ File                                 │ Score │
├───┼──────────────────────────────────────┼───────┤
│ 1 │ flask/ctx.py                         │ 0.505 │
│ 2 │ flask/sansio/scaffold.py             │ 0.479 │
│ 3 │ flask/helpers.py                     │ 0.477 │
╰───┴──────────────────────────────────────┴───────╯
```

---

## Requirements

- Python 3.10+
- OS: Linux, Windows (macOS: SIGTERM-based process handling is present in the code, though full cross-OS verification is ongoing — feedback welcome)
- Disk: ~100 MB+ baseline depending on installed model(s).
  Additional storage scales with indexed code (~1–2 KB per chunk for embeddings + metadata).
- RAM: ~150–200 MB baseline (model + runtime).
  Can increase during indexing depending on batch size and workload,
  but remains stable (no linear growth with codebase size).
  Run `ziv stop` to fully release memory.

---

## Commands Reference

| Command                   | Description                                                                  | When to use it                                        |
| ------------------------- | ---------------------------------------------------------------------------- | ----------------------------------------------------- |
| `ziv model <subcommand>`  | Manage embedding models (`install`, `list`, `info`, `set-default`, `remove`) | Before first use or when switching/managing models    |
| `ziv config <subcommand>` | Inspect or update global config (`show`, `set-topk`, `reset`)                | To view settings, change default `top_k`, or reset    |
| `ziv start`               | Launch the background embedding server (supports `--model`)                  | Before running `build-index` or `search`              |
| `ziv stop`                | Stop the background embedding server                                         | When done searching                                   |
| `ziv status`              | Show server status, PID, and model readiness                                 | To check if the server is running                     |
| `ziv build-index`         | Embed all `.py` files and build the FAISS index                              | Once after setup, then after significant code changes |
| `ziv search <query>`      | Search the codebase with a natural language query (limit `1–15`)             | Any time the server is running and index is built     |
| `ziv feedback`            | Open the built-in feedback form in the browser                               | To report bugs or request features                    |

### Command Details

### `ziv model`

Manage the embedding model lifecycle (`install`, `list`, `info`, `set-default`, `remove`).

```
ziv model [COMMAND] [OPTIONS]
```

- `ziv model install [MODEL]` — Download and register an embedding model into `~/.ziv/models/`.
- `ziv model list` — List available/installed models and show the active default model.
- `ziv model info [MODEL]` — Display detailed metadata for a model.
- `ziv model set-default <MODEL>` — Set the default embedding model used by `ziv`.
- `ziv model remove <MODEL> [--force | -f]` — Remove an installed model. Refuses to remove the currently active default model unless `--force` / `-f` is passed.

**Examples:**

```bash
ziv model install
ziv model list
ziv model info
ziv model set-default <model-name>
ziv model remove <model-name>
ziv model remove <model-name> --force
```

---

### `ziv config`

Inspect and manage global Ziv configuration (`show`, `set-topk`, `reset`).

```
ziv config [COMMAND] [OPTIONS]
```

- `ziv config show` — Display the default model, default `top_k`, number of installed models, config schema version, and config file path.
- `ziv config set-topk <VALUE>` — Update the default `top_k` setting.
- `ziv config reset` — Reset configuration values to defaults while re-registering any already-downloaded models.

**Examples:**

```bash
ziv config show
ziv config set-topk 5
ziv config reset
```

---

### `ziv start`

Start the background embedding server. The server loads the selected model into memory once and keeps it resident so `build-index` and `search` share the same model instance without any per-call startup cost.

```
ziv start [OPTIONS]
```

The server runs on `127.0.0.1` and writes its PID, port, and URL to `~/.ziv/server.instance` (with logs written to `~/.ziv/server.log`). If `--model` is provided, Ziv attempts to load that model and falls back to the configured default model if it is not installed or found. If a server is already running, the command reports the existing URL and exits.

| Flag        | Short | Default | Description                                                                     |
| ----------- | ----- | ------- | ------------------------------------------------------------------------------- |
| `--model`   | `-m`  | default | Model to load on startup; falls back to the default model if unavailable.       |
| `--port`    | `-p`  | auto    | Port to bind the server on. Automatically selects a free port if not specified. |
| `--verbose` | `-v`  | `False` | Show detailed startup logs.                                                     |
| `--help`    | `-h`  | —       | Show help for this command.                                                     |

**Examples:**

```bash
ziv start                      # start using the default model and auto-selected port
ziv start --model <model-name> # load a specific model (with fallback to default)
ziv start --port 8765          # bind to a specific port
```

---

### `ziv build-index`

Scan a directory for Python source files, chunk them into overlapping line windows, embed the chunks via the running server, and save a FAISS vector index to `.ziv/` in the current directory.

Re-running this command is safe and **incremental**: previously embedded chunks are loaded from the cache in `.ziv/cache/` and only new or changed chunks are sent to the embedding server.

```
ziv build-index [PATH] [OPTIONS]
```

| Argument / Flag | Short | Default                 | Description                                                                 |
| --------------- | ----- | ----------------------- | --------------------------------------------------------------------------- |
| `PATH`          | —     | `.` (current directory) | Root directory to index.                                                    |
| `--batch-size`  | `-b`  | `128`                   | Number of chunks per embedding request. Accepted values: `32`, `64`, `128`. |
| `--verbose`     | `-v`  | `False`                 | Show internal pipeline logs.                                                |
| `--help`        | `-h`  | —                       | Show help for this command.                                                 |

**Examples:**

```bash
ziv build-index                        # index current directory
ziv build-index ./src                  # index a subdirectory
ziv build-index /path/to/project -b 64 # custom batch size
ziv build-index . --verbose            # with detailed logging
```

> **Note:** The embedding server (`ziv start`) must be running before calling `build-index`.

---

### `ziv search`

Search the indexed codebase using a natural language query. The query is embedded by the running server and compared against the FAISS index using cosine similarity. Results are ranked by score (higher = more relevant). Ziv also validates model and vector dimension compatibility against the index so mismatched models raise an error instead of returning misleading matches.

```
ziv search QUERY [OPTIONS]
```

| Argument / Flag | Short | Default      | Description                           |
| --------------- | ----- | ------------ | ------------------------------------- |
| `QUERY`         | —     | *(required)* | Natural language search query.        |
| `--limit`       | `-l`  | `3`          | Number of results to return (`1–15`). |
| `--verbose`     | `-v`  | `False`      | Show internal logs.                   |
| `--help`        | `-h`  | —            | Show help for this command.           |

**Examples:**

```bash
ziv search "where is authentication handled?"
ziv search "session management" --limit 5
ziv search "where is request context handled?" -l 10 --verbose
```

> **Note:** Both the embedding server (`ziv start`) and a built index (`ziv build-index`) must exist before searching.

---

### `ziv stop`

Stop the background embedding server. Sends `SIGTERM` to the server process and cleans up the `~/.ziv/server.instance` file.

```
ziv stop [OPTIONS]
```

| Flag        | Short | Default | Description                  |
| ----------- | ----- | ------- | ---------------------------- |
| `--verbose` | `-v`  | `False` | Show detailed shutdown logs. |
| `--help`    | `-h`  | —       | Show help for this command.  |

**Example:**

```bash
ziv stop
```

---

### `ziv status`

Display the current state of the background embedding server — whether it is running, its PID, and whether the model is fully loaded and ready.

```
ziv status
```

No flags. Output example:

```
╭─────── ziv · server status ────────╮
│  Process       ● running           │
│  PID           12345               │
│  Model Status  ✔ ready             │
│  Model         embedder-fast-onnx  │
╰────────────────────────────────────╯
```

---

### `ziv feedback`

Open an in-browser feedback form served locally. The form runs on `127.0.0.1` on a random free port. Submitting feedback saves a JSON file to `~/.ziv/feedback/` and optionally forwards it to the project's feedback endpoint. The server shuts down automatically after submission or after a 300-second timeout.

```
ziv feedback
```

No flags. Press `Ctrl+C` to cancel without submitting.

> **RAM usage:** Ziv is designed to limit RAM consumption — the model is loaded once in the background server and stays resident only while the server is running. If RAM issues occur, run `ziv stop` to unload the model, or open an issue / use `ziv feedback` to report the problem.

---

### Global Flags

These flags are available on the root `ziv` command:

| Flag        | Short | Description                                    |
| ----------- | ----- | ---------------------------------------------- |
| `--version` | `-V`  | Print the installed version of ziv and exit.   |
| `--help`    | `-h`  | Show help for any command or the root command. |

**Examples:**

```bash
ziv --version
ziv -V
ziv --help
ziv search --help
```

---

## Configuration & Storage

Ziv manages global configuration under `~/.ziv/` (via `ziv config`) alongside local runtime and index files:

| Path                            | Contents                                                                           |
| ------------------------------- | ---------------------------------------------------------------------------------- |
| `~/.ziv/`                       | Global Ziv home directory (config, models, logs, feedback)                         |
| `~/.ziv/models/`                | Downloaded embedding model directories                                             |
| `~/.ziv/server.instance`        | PID, port, and URL of the running embedding server                                 |
| `~/.ziv/server.log`             | Embedding server stdout/stderr log                                                 |
| `~/.ziv/feedback/`              | JSON files saved from `ziv feedback` submissions                                   |
| `.ziv/` *(project-local)*       | FAISS index (`index.faiss`), metadata map (`id_map.json`)                          |
| `.ziv/cache/` *(project-local)* | Embedding cache (`embeddings.npy`, `cache_manifest.json`) for incremental indexing |

No environment variables are required. The `~/.ziv` home directory and the `.ziv` project directory are created automatically on first use.

---

## How It Works

Ziv's pipeline has four stages:

```
 Source files
      │
      ▼
 ┌─────────────┐
 │ file_loader │  Walk the directory tree, skip VCS/build/dep dirs,
 │             │  read .py files as UTF-8 text records.
 └──────┬──────┘
        │
        ▼
 ┌─────────────┐
 │   chunker   │  Split each file into 40-line sliding-window chunks
 │             │  with 10-line overlap. Each chunk gets a content hash.
 └──────┬──────┘
        │
        ▼
 ┌──────────────────────────────────────────────────────────────┐
 │  Embedding server (FastAPI + uvicorn, background process)    │
 │                                                              │
 │  Embedder (ONNX Runtime + registered model)                  │
 │    tokenize → ONNX inference → mean pool → L2 normalize      │
 │    → float32 vectors (validated against index model/dims)    │
 └──────────────────┬───────────────────────────────────────────┘
                    │  POST /encode-chunks  (batched)
                    │  POST /encode-query   (search time)
        ┌───────────┘
        │
        ▼
 ┌─────────────┐
 │ vector_store│  Build FAISS IndexFlatIP, L2-normalize vectors,
 │             │  persist index.faiss + id_map.json to .ziv/.
 └──────┬──────┘
        │
        ▼
    ziv search
        │
        └─ embed query → validate model/dims → cosine similarity → top-k ranked results
```

A FastAPI server runs as a background process and keeps the selected model loaded in memory for the duration of the session. Embeddings are generated in batches (default 128 chunks per batch) via the local HTTP API. The resulting vectors are L2-normalised and stored in a FAISS `IndexFlatIP` index on disk in `.ziv/`. Incremental indexing compares chunk content hashes against a cache manifest, so only files that have changed since the last `build-index` run are re-embedded — the rest are reused from cache.

---

## Performance

| Repo                    | Files  | Chunks | Index Time (first run) | Query Time |
| ----------------------- | ------ | ------ | ---------------------- | ---------- |
| Flask (pallets/flask)   | 24     | 327    | ~31s                   | ~2s        |
| Large repo (~55k lines) | varies | ~1,395 | ~130s                  | ~2s        |

> Incremental re-indexing (after small changes) is significantly faster — only modified files are re-embedded.
>
> **Note:** Performance optimizations for the new multi-model workflow are scheduled right after `0.4.0rc1` benchmarking ahead of the stable `0.4.0` release on **December 18, 2026 (`18-Dec-2026`)**. Future versions (`0.5.0+`) will also introduce Rust-based parallel processing.

---

## Known Limitations

> **⚠️ Unoptimized Models & Workflow (`0.4.0rc1`):**
> The embedding models and surrounding workflows in `0.4.0rc1` are **not yet optimized**. We will be benchmarking this release candidate to guide targeted optimizations across inference and indexing. The **stable `0.4.0` release** incorporating these improvements is scheduled for **next Friday, December 18, 2026 (`18-Dec-2026`)** — stay tuned!

**Model selection & quality:**
Depending on the model installed and selected in `ziv model`, retrieval accuracy varies between general-purpose and code-oriented embeddings. Switching models without rebuilding your index will raise a model/dimension mismatch error on search — re-run `ziv build-index` after changing models.

**Language support:** Only Python files (`.py`) are indexed in this version.

**Query time:** Queries take ~2–3 seconds — a known bottleneck being addressed in the roadmap.

**Pre-release status (`0.4.0rc1`):** APIs, model options, and CLI flags may change before `0.4.0` (`18-Dec-2026`) and `1.0.0`.

---

## Roadmap

| Version      | Status                  | Focus                                                                                   |
| ------------ | ----------------------- | --------------------------------------------------------------------------------------- |
| **0.3.0**    | Previous                | FAISS retrieval, ONNX model, incremental indexing, CLI baseline                         |
| **0.4.0rc1** | 🧪 Current Release Cand. | Model registry & `ziv model` lifecycle, `ziv config`, mismatch checks, lazy CLI imports |
| **0.4.0**    | 🔜 Dec 18, 2026          | Stable `0.4.0` release with post-RC benchmark optimizations                             |
| **0.5.0+**   | 🔜 Planned               | Multi-language support, AST-based chunking for better accuracy                          |

---

## Project Structure

```text
src/
├── ziv
│   ├── api
│   │   ├── __init__.py
│   │   ├── embed_server.py
│   │   ├── embedder.py
│   │   └── process_manager.py
│   ├── cli
│   │   ├── templates
│   │   │   └── feedback.html
│   │   ├── __init__.py
│   │   ├── config.py
│   │   ├── feedback.py
│   │   ├── main.py
│   │   └── model.py
│   ├── core
│   │   ├── __init__.py
│   │   ├── chunker.py
│   │   ├── downloader.py
│   │   ├── file_loader.py
│   │   ├── model_registry.py
│   │   ├── remover.py
│   │   └── vector_store.py
│   ├── pipelines
│   │   ├── __init__.py
│   │   ├── index_builder.py
│   │   └── retriever.py
│   ├── static
│   │   ├── favicon
│   │   │   └── favicon.ico
│   │   └── icon-192x192.png
│   ├── utils
│   │   ├── __init__.py
│   │   ├── cli_utils.py
│   │   ├── config_utils.py
│   │   ├── errors.py
│   │   ├── hash_utils.py
│   │   └── paths.py
│   └── __init__.py
└── __init__.py
```

---

## Security

For security vulnerabilities, see [SECURITY.md](SECURITY.md). Do not open public issues for security concerns. Contact **ziv.ai.786@gmail.com** to report vulnerabilities privately.

---

## License

Apache License, Version 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for details.

---

## Contributing

Ziv is in active development and welcomes contributions. Open an issue before submitting a large pull request so the direction can be discussed first. Bug reports with clear reproduction steps are especially valuable during pre-releases — they directly influence what gets fixed before the stable release. Feature requests are tracked on [GitHub Issues](https://github.com/Muhd-Uwais/ziv/issues). Code style follows standard Python conventions; run existing tests (`pytest`) before submitting.

---

## Contact & Feedback

**Muhd Uwais** — Project Author

- 📝 **Contact Form**: [Send a Message](https://nox-uwi.github.io/Form/)
- 🐛 **Bug Reports**: [Open an Issue](https://github.com/Muhd-Uwais/ziv/issues)
- 💬 **Questions**: [Start a Discussion](https://github.com/Muhd-Uwais/ziv/discussions)
- 📟 **In-terminal feedback**: Run `ziv feedback`

---

<p align="center">
  If Ziv saved you time navigating a codebase, consider giving it a ⭐
</p>