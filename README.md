# ree

`ree` indexes and searches documents on Linux. It runs embeddings locally and stores text and vectors in SQLite. No daemon required.

**0.1.0-beta.1** is for testing with trusted documents. [Install the beta](docs/installation.md) or build from source below.

## Quick start

Use a small folder first. **Directory scans include hidden and ignored files and follow file symlinks.** The database contains unencrypted text, paths and metadata. Protect it, its backups and any captured output like the original documents. External converters are not sandboxed.

```sh
ree doctor                         # offline diagnostics
ree ./docs
ree search "how does CUDA fallback work?"
ree search "SQLITE_BUSY" --mode lexical
ree search "writer lock timeout" --mode hybrid --limit 10
```

First use downloads a verified [Arctic M v2 model](docs/model-decision-v1.md): a 17 MB tokenizer, 311 MB for CPU and 613 MB for CUDA as needed. Automatic selection keeps CPU fallback available. CPU and GPU rankings can differ. Lexical search uses SQLite FTS5 without loading a model.

## Index and sync

```sh
ree document.pdf 'src/**/*.rs'
ree - --source reports/current < report.md
ree https://example.com/article
ree https://github.com/org/repository.git
```

Rerun the same directory to sync. Unchanged files skip inference. Complete scans prune confirmed deletions only within that root. Failed replacements keep the previous document. `ree sources` lists roots; `ree remove /absolute/source/root` removes an index entry, not the original files.

Text, code, HTML and notebooks work natively. PDFs need Poppler, OCR needs Tesseract, and DOCX/ODT/EPUB need Pandoc. `ree` does not install helpers.

Output is JSON Lines. Use `--progress` for terminal progress, `--verbose` for document events or `--quiet` for errors only. For repeated queries, use `ree search --stream` or the optional local `ree worker`.

## Reference

- [Configuration and paths](docs/configuration.md) · [Installation, backup and rollback](docs/installation.md)
- [Search modes, filters and streaming](docs/retrieval.md) · [Events, synchronization and security](docs/contract.md)
- [SQLite schema and migrations](docs/schema.md) · [CPU and CUDA runtime](docs/runtime.md)
- [Project plan](PLAN.md) · [Test coverage and limitations](docs/implementation-status.md) · [Benchmarks](docs/benchmarks.md)

## Build and test

Use Rust 1.90.0 (the CI toolchain) and a Linux C/C++ toolchain. Cargo fetches ONNX Runtime build artifacts. CPU builds need no CUDA installation. For GPU support, use the packaged providers and CUDA 13.x.

```sh
cargo build --release --locked
./target/release/ree --help
cargo test --locked --all-targets
cargo clippy --all-targets --locked -- -D warnings
cargo fmt --all -- --check
```

Real-model tests are opt-in. Licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE).
