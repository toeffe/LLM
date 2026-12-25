# Upstream compatibility

## Compatible

- Student architecture: reuse `TextStudent("s+mlp")` and decoder `A` / `vhead`.
- Distillation schema: `ids`, `dur`, `pred_dur`, `t_en`, `F0`, `N`, audio.
- Export graph: `input_ids`, `speed`, `voice` -> `waveform` at 24 kHz.
- T-tek already speaks Paradee ONNX in the browser.

## Incompatible without adapters

| Constraint | Evidence | Required action |
|---|---|---|
| No Danish teacher | Kokoro voices are en/ja/zh/es/fr/hi/it/pt | Fine-tune a Kokoro-compatible Danish teacher |
| Frozen Kokoro cannot dump Danish targets | `gen_teacher.py` uses `lang_code="a"` and `af_heart` | Adapter after Danish teacher exists |
| Chatterbox internals are not Kokoro tensors | Røst-v3 is autoregressive TTS | Baseline only |
| Training device default `mps` | argparse `--device` default | Pass `--device cuda` |
| Training Python `>=3.12` | `training/pyproject.toml` | Do not use the current 3.11 CPU torch for training |
| CUDA torch missing | 3.11 has `2.8.0+cpu` | Install pinned CUDA torch |
| Danish IPA vs vocab | eSpeak `?`, Greek `ε`, combining marks | Inventory, then map or extend vocab |
| Silent phoneme drop | `if c in vocab` in `tts.py` and T-tek `tokenIds` | Fail closed on unknown Danish symbols |
| `n_token=178` | `student.py` and Kokoro config | Extend embeddings if vocab grows |
| v1.3 training scripts incomplete | `training/README.md` covers v1.0/v1.1 and 1.2 export | Use existing v1.1 head path; do not invent a 1.3 trainer |
| CoRal is 44.1 kHz | HF feature `sampling_rate: 44100` | Resample to 24 kHz for Kokoro/Paradee |
| Two speakers | `mic` rows 0-9696, `nic` rows 9697-18862 | Select one after listening |

## Dataset licence

`CoRal-project/coral-tts` is CC0 and intended for speech synthesis. The general CoRal ASR corpus is out of scope.

## Teacher gate

Student training starts only after a Danish Kokoro-compatible teacher can emit the Paradee intermediate schema and 200 unseen Danish sentences have been synthesized. If that teacher cannot be established, distillation stops and the missing component is reported.

## Hardware

RTX 4090 24 GB meets the assignment GPU requirement. One trainer at a time until VRAM is measured.
