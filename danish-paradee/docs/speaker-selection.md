# Speaker selection

Revision `3dd07186e806fdc3931a3d17b4a16373b2a81e8a` of `CoRal-project/coral-tts`.

Two speakers are present. No gender, name, or other metadata was added beyond the dataset `speaker_id`.

| speaker_id | rows | clips | hours | unique transcripts | clipped | silent |
|---|---|---|---|---|---|---|
| `mic` | 0-9696 | 9697 | 17.16 | 9111 | 0 | 0 |
| `nic` | 9697-18862 | 9166 | 17.32 | 8609 | 12 | 0 |

All clips decoded as 44.1 kHz WAV. Transcripts are Danish Unicode. `nic` transcripts are a subset of `mic`.

## Listen files

Representative original-rate WAVs:

- `data/listen/mic/`
- `data/listen/nic/`

Same prompt `26 rigtige.` is `mic/01_row0.wav` and `nic/01_row9697.wav`.

## Measured comparison

On the first 300 clips of each speaker:

| speaker_id | mean silence fraction | mean lead silence | mean trail silence | RMS mean | SNR proxy |
|---|---|---|---|---|---|
| `mic` | 0.606 | 0.266 s | 0.210 s | 0.063 | 44.9 dB |
| `nic` | 0.659 | 0.745 s | 0.673 s | 0.048 | 46.9 dB |

`nic` is quieter and has longer endpoint silence. `mic` has no clipped clips.

## Decision

Train one speaker: **`mic`**.

Reason: more clips, no clipping, higher level, tighter endpoints, 502 extra unique transcripts. `nic` is reserved as unused source audio.

Human listen of `data/listen/mic` and `data/listen/nic` is still the quality gate. The files are on disk. Training uses `mic` so later milestones can run.
