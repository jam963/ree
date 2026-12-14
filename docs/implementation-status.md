# Beta status

Version 0.1.0-beta.1 targets x86_64 Linux with glibc. It supports CPU and optional CUDA 13. The schema is pre-1.0 and may change. [Back up the database before upgrading](installation.md).

| Area | Implemented | Limits |
| --- | --- | --- |
| [Sync](contract.md) | Hash-based updates, transactional replacements and root-scoped pruning | Glob matches are independent roots. Non-UTF-8 paths are unsupported. Remote Git uses noninteractive HTTPS and the default branch. |
| [Extraction](configuration.md) | Native text formats and external PDF, OCR and office helpers | Helpers are not sandboxed. Documents and their chunks and vectors are materialized in memory. |
| [Storage](schema.md) | SQLite WAL, vector search, FTS5 migration and rebuild from stored token IDs | Rebuild requires a compatible tokenizer. It does not migrate arbitrary model revisions. |
| [Retrieval](retrieval.md) | Semantic, lexical and hybrid search, JSONL streams and an optional Unix socket worker | CPU INT8 and CUDA FP16 can rank differently. Long-running contention tests remain open. |
| [Runtime](runtime.md) | Automatic batching, retry and CPU fallback | Calibration is heuristic. Explicit CUDA never falls back to CPU. |

## Evidence

- CI runs offline Rust and Python checks, including injected failures, crash recovery, benchmark records and installer fixtures. Real model and GPU tests are opt-in.
- The [results inventory](../benchmarks/results/README.md) includes synthetic scale runs and local performance measurements. The million-file run tested small files, not huge documents.
- The [retrieval pilot](../benchmarks/results/retrieval-pilot-20260909/README.md) covered NFCorpus and SciFact. One mixed-provider Arctic result exceeded the loss threshold. See the [model decision](model-decision-v1.md) for scores and caveats.
- [Query and ingestion experiments](speedup-v2.md) distinguish default changes from opt-in experiments. They do not establish sustained throughput across hardware.

See the [roadmap](beta-roadmap.md) for remaining release checks.
