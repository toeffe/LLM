# Student gate

CUDA distillation on the Danish teacher dump (9026 sentences, 200 held out).

## Runs

| Stage | Command | Result |
|---|---|---|
| Text `s+mlp` | `train_text.py s+mlp --steps 8000 --device cuda` | dur MAE 0.121 frames, F0 RMSE 23.9 Hz |
| Decoder A spectrogram | `train_decoder.py A --device cuda` (50000 steps) | held-out DTW 0.425 |
| Decoder A GAN 10 | `--gan --mel-weight 10 --init-from checkpoints/dec_A/last.pt --steps 5000 --bs 8 --tag _gan10` | DTW 0.458 |
| Decoder A GAN 3 | `--gan --mel-weight 3 --init-from checkpoints/dec_A_gan10/last.pt --steps 5000 --bs 8 --shards 8 --tag _gan3` | DTW 0.461 |
| v1.1 vhead | `--head v2 --fine-stft --harm-weight 2 --mod-weight 5 --shards 999 --steps 40000 --tag 2_full` | DTW 0.581 |
| vhead GAN | `--gan --mel-weight 3 --bs 8 --init-from checkpoints/vh2_full/last.pt --steps 15000 --tag 2_fullgan` | DTW 0.574 |

Python 3.13 CUDA torch is 2.11.0+cu128. Upstream training lists torch>=2.14; that CUDA wheel was unavailable.

## Decoder A vs v1.1 head

Whole-pipeline A/B on 8 held-out sentences (`scripts/vh_ab.py`, UTMOS English MOS predictor):

| System | UTMOS | 1-thread decoder speed |
|---|---|---|
| Teacher | 3.912 | — |
| Decoder A + locked33 | 3.138 | 13x realtime |
| vhead v2 | 3.648 | 70x realtime |

The vhead is closer to the teacher on UTMOS and much faster, so it is the export candidate. Decoder A reconstructs teacher mels more tightly (lower DTW) but scores worse as speech.

Listen WAVs: `data/listen/student/held_*_{teacher,current,newhead}.wav`. All 24 kHz, 0 clipped, 0 near-silent. Human listen is still required.

## Checkpoints

- `student/checkpoints/text_s+mlp/last.pt`
- `student/checkpoints/dec_A_gan3/last.pt`
- `student/checkpoints/vh2_fullgan/last.pt`
