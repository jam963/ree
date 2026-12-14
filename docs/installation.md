# Install ree 0.1.0-beta.1

This beta targets x86_64 Linux with glibc. Check `build-info.json` for library requirements. Use trusted inputs; see [security limitations](contract.md#security-limitations) and [open release checks](beta-roadmap.md).

## Build and install

Build from a clean checkout with Rust 1.90.0, a C/C++ toolchain and Python 3.11+. The pinned `ort-sys` provider setup fails on Cargo 1.100.1 in CI. The default build uses cached dependencies. Add `--online` to allow Cargo downloads. Existing archives are not overwritten.

```sh
python3 packaging/build.py
cd dist
pkg=ree-0.1.0-beta.1-x86_64-unknown-linux-gnu
sha256sum -c "$pkg.tar.gz.sha256"
tar -xzf "$pkg.tar.gz"
cd "$pkg"
python3 install.py verify
python3 install.py install
```

Use only trusted archives. Checksums detect corruption, not publisher identity. Run the installer from the unmodified extracted package, not `packaging/` in the checkout.

- The default prefix is `~/.local`. Add `~/.local/bin` to `PATH` if needed. For a system install, use `sudo python3 install.py install --prefix /usr/local` instead. Never run normal `ree` commands with sudo.
- Prefix components must not be symlinks. The installing user must own the prefix and managed directories; group or world write access is rejected.
- The installer verifies the payload under `lib/ree/releases/`, switches `lib/ree/current` atomically and links the launcher, manuals, completions and docs. It does not change shell configuration, start a service, download models or touch user databases.
- The launcher needs `/bin/sh` and GNU `readlink`. Python is only for packaging and install management. CPU operation needs no NVIDIA libraries. For GPU requirements see [runtime](runtime.md).

## First use

```sh
ree --version
ree doctor
ree --progress ./small-test-folder
ree status
ree sources
ree search "a question answered by those documents"
```

`ree doctor` checks optional helpers offline. Initial indexing downloads missing model files. Rerun the same folder after editing or deleting a test file to check synchronization. `ree remove /absolute/path/to/small-test-folder` removes the source from the index only. Redact paths, URLs and document text before sharing logs.

## Backup, upgrade and rollback

Stop workers and other clients before upgrading. Back up the configuration and database to a private directory. Use the actual database path and a new backup file:

```sh
sqlite3 "$HOME/.local/share/ree/ree.db" ".backup '/absolute/backup/ree-before-beta.db'"
```

Without SQLite tooling, copy the stopped database **together with any `-wal` and `-shm` files**. Never mix sidecars from different snapshots.

Install the next package under the same prefix. Identical reinstalls are safe; different bytes under the same version are rejected. Installation does not migrate the database. Writers can migrate it; `ree migrate` explicitly adds lexical search to schema 1 without re-embedding. See [schema compatibility](schema.md).

```sh
python3 ~/.local/lib/ree/current/install.py list
python3 ~/.local/lib/ree/current/install.py activate 0.1.0-beta.1
```

**Activation rolls back software, not data.** If necessary, restore a compatible backup while all clients are stopped.

## Uninstall

```sh
python3 ~/.local/lib/ree/current/install.py uninstall
# System-wide:
# sudo python3 /usr/local/lib/ree/current/install.py uninstall --prefix /usr/local
```

Uninstall removes managed links only. Stop workers separately. Data, models, configuration and versioned releases remain. Run the retained release's `install.py install` to reactivate it.

## Verify an installation

From the checkout, choose a new output directory:

```sh
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s packaging -p 'test_*.py'
python3 packaging/smoke.py --prefix "$HOME/.local" --output ./ree-offline-smoke
```

The smoke test isolates user paths and runs without models by default. On the reference CPU/CUDA host, `--models "$HOME/.cache/ree/models"` adds real ingestion, search, transport and rebuild checks. Logs and `summary.json` remain in the output directory.
