# Beta roadmap

[0.1.0-beta.1](installation.md) is available for local feedback with trusted inputs. [Arctic M v2, 768 dimensions](model-decision-v1.md) is the beta model. Broader comparisons are deferred; mixed CPU/GPU rankings remain a known limitation.

## Before wider distribution

1. **Security and recovery.** Review redirects and DNS, Git configuration and symlinks, helper arguments and outputs, temporary storage and database permissions. Test exhaustion, concurrent writers, interrupted migrations and crash recovery. Resource limits are not a sandbox.
2. **Large documents.** Stage text, tokens and vectors with bounded memory. Preserve offsets and ordering. Test interruption, full disks and late-page failures without exposing partial replacements. Many small files are not a substitute for a single large input.
3. **Extraction.** Test real OCR on scanned and mixed PDFs, blank pages, malformed archives, encodings and missing helpers. Improve HTML and location mapping. Qualify office conversion before expanding format support.
4. **Performance.** Measure cold and warm queries, sustained ingestion, rebuilds, memory peaks and slow clients. Repeat scale tests on disk at 5M and 10M vectors. Validate automatic batching, OOM retries, device loss and strict CUDA behavior against the [runtime contract](runtime.md).
5. **Packaging.** Review dependency licenses and notices, portability, diagnostics and exit codes. Test clean installations, upgrades and rollback independently of the build tree. Executable rollback must not imply database rollback.

Changes must preserve the [design constraints](../PLAN.md). See [current coverage](implementation-status.md) and [benchmark methods](benchmarks.md).
