# Teacher gate

## Training

- Stage 1: 6 epochs, batch 2, clips ≤ 6 s. Validation mel 0.238 → 0.218.
- Stage 2: restarted after dropping clips shorter than 1.25 s (style encoder 5×5 kernel). Completed 3 of 4 epochs.
- Epoch 4 started joint/GAN training, filled 24 GB, and produced no further log lines for more than 2 hours. The job was stopped. Checkpoint used: `epoch_2nd_00002.pth`.
- Voicepack: stage-1 `style_encoder` + stage-2 `predictor_encoder`, speaker `mic`.

## Checks

| Gate | Result |
|---|---|
| Danish phoneme IDs, unknown symbols fail closed | yes |
| 200 unseen sentences synthesized | `data/listen/teacher/` |
| 24 kHz, no clipped or near-silent files | 200/200, mean 3.76 s, mean RMS 0.063 |
| Intermediate schema | 9026 rows, `t_en` 512-d, keys `ids`, `dur`, `pred_dur`, `t_en`, `F0`, `N`, `audio` |
| Listening | samples on disk; human listen still required for vowel/stød quality |

Teacher accepts Danish IDs and emits the Paradee dump schema, so distillation can start.