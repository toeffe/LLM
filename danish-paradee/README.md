# Danish Paradee

Browser-native Danish TTS for T-tek (`llm.t-tek.dev`).

This folder holds the training project. The live page stays at the repo root.

## Status

M1-M5 are complete. The Danish student vhead scores UTMOS 3.65 against teacher 3.91 on 8 held-out sentences. Export is next.

## Pins

See `configs/pins.json`.

## Docs

- `docs/architecture-audit.md`
- `docs/upstream-compatibility.md`
- `docs/ttek-integration-audit.md`
- `docs/speaker-selection.md`
- `docs/teacher-gate.md`
- `docs/student-gate.md`

## Layout

- `upstream/paradee` pinned Paradee clone
- `scripts/` dataset, train, export, eval entry points
- `src/frontend/` Danish normalizer, G2P, vocab
- `teacher/` Kokoro-compatible Danish teacher
- `data/` processed audio and manifests
- `models/` exported ONNX
- `browser/` Danish runtime helpers
