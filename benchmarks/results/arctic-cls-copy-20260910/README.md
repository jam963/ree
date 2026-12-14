# Arctic CLS copy removal — September 10, 2026

[Optimization plan](../../../docs/arctic-optimization-plan-v1.md) · [Patch](change.patch) · [Verification](verification.json)

`src/model/onnx.rs` now borrows f32/f16 output slices. CLS pooling copies only the first token per item; mean pooling retains the original conversion and accumulation order. Output validation and normalization are unchanged. This does not eliminate runtime-owned outputs or GPU transfers.

## Offline checks

- Before: 102 Rust tests passed, five ignored. Seven fixtures passed against the original algorithm.
- After: 111 Rust tests passed, five ignored. The nine pooling tests cover bitwise comparisons, padded shapes through 8×512×768, invalid shapes and values, f16 extremes and conversion counts.
- Both runs passed 19 Python tests. Clippy, formatting and whitespace checks passed.

See `baseline-manifest.json`, `fixtures-before-sha256.json` and the test logs for provenance. No model inference or timing comparison was run. Future measurements should fix batch shapes because automatic calibration depends on timing.
