# Danish Paradee

Browser-native Danish TTS for T-tek (`llm.t-tek.dev`).

This folder holds the training project. The live page stays at the repo root.

## Status

M1 audit is complete. M2 prepared CoRal speaker `mic` at 24 kHz. M3 Danish frontend maps eSpeak stød `?` to `ʔ`, keeps `̯`/`̩`/`-`, and matches Python/JS IDs on the 900-item test corpus. Distillation cannot start until a Kokoro-compatible Danish teacher exists.

## Pins

See `configs/pins.json`.

## Docs

- `docs/architecture-audit.md`
- `docs/upstream-compatibility.md`
- `docs/ttek-integration-audit.md`
- `docs/speaker-selection.md`

## Layout

- `upstream/paradee` pinned Paradee clone
- `scripts/` dataset, train, export, eval entry points
- `src/frontend/` Danish normalizer, G2P, vocab
- `teacher/` Kokoro-compatible Danish teacher
- `data/` processed audio and manifests
- `models/` exported ONNX
- `browser/` Danish runtime helpers
