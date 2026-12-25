# Architecture audit

Verified against the checked-out Paradee tree, not against README command examples alone.

## Pins

| Item | Value |
|---|---|
| Paradee git | `2de547e45da92840a636c499eb0782e988be1e47` |
| Package | `paradee` 1.3.1 |
| Student baseline | `sahilmahendrakar/Paradee-8M-v1.3` SHA `b569f5efb789af5ba643a44af348427242ceb784` |
| Kokoro teacher | `hexgrad/Kokoro-82M` |
| CoRal TTS | `3dd07186e806fdc3931a3d17b4a16373b2a81e8a` |

Clone path: `danish-paradee/upstream/paradee`. Detached HEAD at the pin. Upstream files are not modified.

## Host recorded at audit

```
Python 3.11.7   C:\Users\Toeffe\AppData\Local\Programs\Python\Python311\python.exe
Python 3.13.7   default py launcher
Python 3.12     not installed
torch (3.11)    2.8.0+cpu, cuda False
torch (3.13)    not installed
GPU             NVIDIA GeForce RTX 4090, 24564 MiB, driver 621.40
CUDA UMD        13.5
nvcc            12.9, V12.9.86
eSpeak NG       1.52.0 at C:\Program Files\eSpeak NG\espeak-ng.exe
uv              present
```

Upstream training `requires-python = ">=3.12"` and `torch>=2.14.0`. Assignment asked for Python 3.11. 3.11 currently has CPU-only torch 2.8.0. Training will use a pinned CUDA environment on Python 3.13 unless a 3.12 interpreter is installed later.

## What Paradee actually is

Paradee is a width-reduced Kokoro / StyleTTS 2 student. It is distilled half-by-half from a frozen Kokoro teacher. It is not trained from waveforms plus transcripts alone.

Two halves:

1. Text side predicts phoneme duration, F0, energy `N`, and 512-channel phoneme features.
2. Decoder turns those values into a 24 kHz waveform.

Released v1.3: 7.88M parameters, eight voices, four languages (en, hi, fr, es). No Danish.

## File map

| Role | Path |
|---|---|
| Text student | `training/scripts/student.py` `TextStudent` |
| Decoder student v1.0 | `training/scripts/student_decoder.py` `StudentDecoder` preset `A` |
| Decoder head v1.1 / v1.3 | `training/scripts/vhead.py` `VDecoder` |
| Teacher load | `training/scripts/common.py` `load_teacher` |
| Teacher dump | `training/scripts/gen_teacher.py` |
| CPU waveform regen | `training/scripts/regen_audio.py` |
| Text train | `training/scripts/train_text.py` |
| Decoder train | `training/scripts/train_decoder.py` |
| v1.1 head train | `training/scripts/train_vhead.py` |
| Export v1.0 | `training/scripts/export_paradee.py` |
| Export v1.1 | `training/scripts/export_paradee_v1_1.py` |
| Export v1.2 / v1.3 shape | `training/scripts/export_paradee_v1_2.py` |
| INT8 PyTorch probe | `training/scripts/quantize_student.py` |
| Inference G2P | `paradee/g2p.py`, `paradee/tts.py` |
| Browser misaki table | `web/misaki.js` |

There is no `dataset.py` loader for CoRal. Training reads teacher shards `data/teacher/shard_*.pt`.

## Text model

`TextStudent(preset="s+mlp", n_token=178)`:

- ALBERT: hidden 256, 6 layers, 4 heads, embedding 128, max positions 512
- ProsodyPredictor style dim 32
- TextEncoder width 192
- 2-layer GELU projection to teacher 512-d ASR features
- Learned style table, one row per voice

Forward inputs: `ids [B,T]`, `lengths [B]`, optional teacher alignment, optional `voice`.
Outputs: `dur [B,T]`, `F0 [B,2F]`, `N [B,2F]`, `asr_tok [B,512,T]`.

## Decoder

Preset `A`: AdaIN width 256, upsample initial channel 128, kernels `[3,7,11]`. This is the v1.0 iSTFTNet student.

v1.1 keeps decoder A's AdaIN trunk and replaces the generator with a frame-rate source-filter head (`head="v2"`). Export for v1.2/v1.3 uses `VDecoder` plus `TextStudent` with a `voice` input.

## Teacher intermediates

`gen_teacher.py` runs Kokoro `af_heart` on English WikiText. For each sentence it stores:

| Key | Content |
|---|---|
| `ids` | phoneme ids with pad 0 at both ends |
| `dur` | pre-round duration sums |
| `pred_dur` | rounded durations, min 1 |
| `d` | predictor encoding, half |
| `t_en` | text encoder features, 512 channels, half |
| `F0` | pitch contour |
| `N` | energy / noise contour |
| `audio` | int16 PCM, later replaced by CPU regen |
| `text`, `ps` | source sentence and phoneme string |

Unknown phoneme characters are dropped: `m.vocab[c] for c in ps if c in m.vocab`.

`regen_audio.py` re-decodes on CPU with `torch.manual_seed(i)` per row.

Hard-coded teacher settings: `DEV = "mps"`, `lang_code="a"`, voice `af_heart`. Danish work needs an adapter, not a silent rewrite of these scripts.

## Vocabulary

Kokoro and Paradee share a 178-token character vocab. Pad id is 0. Max phonemes 510 plus two pads.

T-tek browser tokenizer in `vendor/speech/tts.js` also skips unknown characters.

Danish eSpeak NG 1.52.0 samples already emit symbols that collide with this vocab:

- `Hej` -> `hˈ?ɑj`. ASCII `?` is punctuation id 6, not stød.
- `hjælpe` used Greek `ε` U+03B5. Vocab has Latin `ɛ` U+025B.
- `hundrede` used `ɐ̯` and `ʌ`.

M3 must inventory the full selected-speaker corpus before any training.

## G2P

v1.3.1 default G2P:

- English: misaki
- Hindi / French / Spanish: Paradee ONNX G2P trained on eSpeak output
- Optional eSpeak: `Paradee(g2p="espeak")`

Danish has no Paradee G2P. T-tek currently uses eSpeak WASM for the existing voices. English then maps through `misaki.js` because raw eSpeak English phonemes raised WER from 3% to 31%.

## Training commands that exist

Run from `training/`. Defaults below are the argparse defaults in the pinned files.

```
python scripts/gen_teacher.py 12000
python scripts/regen_audio.py
python scripts/train_text.py s+mlp --steps 8000 --device cuda
python scripts/train_decoder.py A --device cuda
python scripts/train_decoder.py A --gan --mel-weight 10 --init-from checkpoints/dec_A/last.pt --steps 5000 --bs 8 --tag _gan10 --device cuda
python scripts/train_decoder.py A --gan --mel-weight 3 --init-from checkpoints/dec_A_gan10/last.pt --steps 5000 --bs 8 --shards 8 --tag _gan3 --device cuda
python scripts/train_vhead.py --head v2 --fine-stft --harm-weight 2 --mod-weight 5 --shards 999 --steps 40000 --eval-every 10000 --tag 2_full --device cuda
python scripts/train_vhead.py --head v2 --fine-stft --harm-weight 2 --mod-weight 5 --shards 999 --gan --mel-weight 3 --bs 8 --init-from checkpoints/vh2_full/last.pt --steps 15000 --tag 2_fullgan --device cuda
python scripts/export_paradee.py
python scripts/export_paradee_v1_1.py checkpoints/vh2_fullgan/last.pt
python scripts/export_paradee_v1_2.py DEC_CKPT --text TEXT_CKPT --config config.json
```

`--device` exists and defaults to `mps`. CUDA must be passed explicitly.

`train_text.py` default steps is 20000; README uses 8000.
`train_vhead.py` default `--shards` is 8, not 999.

Checkpoint format: `{"model", "opt", "step"}` and, for GAN runs, `"D"` and `"optD"`.

## ONNX interface

v1.3 graph:

- `input_ids`: int64 `[1, T]`, pad 0 at both ends, max 512
- `speed`: float32 `[1]`
- `voice`: int64 `[1]`
- `waveform`: float32 `[1, samples]` at 24 kHz

T-tek already calls this graph for the current voices.

## Browser runtime already in T-tek

`vendor/speech/tts.js` loads Paradee 1.3 int8 from Hugging Face, Cache API key `paradee-1.3`, ONNX Runtime Web 1.21.0, execution provider `wasm`, one thread, proxy worker. Sentence playback and interrupt live in `app.js`.
