# Danish Paradee

Browser-native Danish TTS for T-tek (`llm.t-tek.dev`).

This folder holds the training project. The live page stays at the repo root.

## Status

M1-M3 are complete. The Danish Kokoro teacher emits Paradee intermediates for 9026 sentences. Student distillation is running on CUDA.

## Pins

See `configs/pins.json`.

## Docs

- `docs/architecture-audit.md`
- `docs/upstream-compatibility.md`
- `docs/ttek-integration-audit.md`
- `docs/speaker-selection.md`
- `docs/teacher-gate.md`

## Layout

- `upstream/paradee` pinned Paradee clone
- `scripts/` dataset, train, export, eval entry points
- `src/frontend/` Danish normalizer, G2P, vocab
- `teacher/` Kokoro-compatible Danish teacher
- `data/` processed audio and manifests
- `models/` exported ONNX
- `browser/` Danish runtime helpers
