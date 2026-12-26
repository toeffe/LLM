# Danish Paradee

Browser-native Danish TTS for T-tek (`llm.t-tek.dev`).

This folder holds the training project. The live page stays at the repo root.

## Status

M1-M8 are complete. INT8 Danish Paradee is 8.49 MB. T-tek voice: Mic · Danish.

Eval summary: `docs/eval-report.md`.

## Pins

See `configs/pins.json`.

## Docs

- `docs/architecture-audit.md`
- `docs/upstream-compatibility.md`
- `docs/ttek-integration-audit.md`
- `docs/speaker-selection.md`
- `docs/teacher-gate.md`
- `docs/student-gate.md`
- `docs/export-gate.md`
- `docs/ttek-danish-backend.md`
- `docs/eval-report.md`

## Layout

- `upstream/paradee` pinned Paradee clone
- `scripts/` dataset, train, export, eval entry points
- `src/frontend/` Danish normalizer, G2P, vocab
- `teacher/` Kokoro-compatible Danish teacher
- `data/` processed audio and manifests
- `models/` exported ONNX
- `browser/` Danish runtime helpers
