# Project plan

`ree` is a Linux CLI for indexing and searching documents locally. The beta uses one pinned model, one SQLite database per configured path and no required service.

## Design constraints

- Preserve extracted text and deterministic token windows. Replace a document atomically, including its vectors and lexical index. Failed updates must leave the previous version searchable.
- Reconcile deletions only after a complete scan of the same source root. Never change the originals. See the [sync contract](docs/contract.md).
- Keep queries read-only and expose the [SQLite schema](docs/schema.md) to other tools. Make incompatible model or schema changes explicit.
- Keep CPU-only operation usable. Automatic GPU selection may fall back to CPU; explicit CUDA must report failures. Measure changes against the [pinned recipe](docs/model-decision-v1.md).
- Keep JSON Lines stable for scripts. Separate progress from results and report partial failures.

## Priorities

Correctness, data loss and security take priority over throughput. The [beta roadmap](docs/beta-roadmap.md) tracks outstanding work; [implementation status](docs/implementation-status.md) summarizes current coverage.

The broader [evaluation protocol](docs/evaluation-protocol.md) is deferred. Its proposed weights are general retrieval 45%, multilingual 20%, code 15%, throughput 15% and footprint 5%. The two-corpus pilot does not establish a weighted winner.
