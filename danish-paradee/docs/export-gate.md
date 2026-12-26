# Export gate

Exported the vhead student with `export_paradee_v1_2.py` (v1.3 graph: `input_ids`, `speed`, `voice` → `waveform` 24 kHz).

| File | Size |
|---|---|
| `paradee_da_fp32.onnx` | 34.8 MB |
| `paradee_da_int8.onnx` | 8.49 MB |
| `danish_g2p_encoder.onnx` | 2.14 MB |
| `danish_g2p_decoder.onnx` | 1.15 MB |
| `lexicon.json` | 0.72 MB |

INT8 is under the 10 MB acoustic target.

Checks:
- Input names `input_ids`, `speed`, `voice`; output `waveform`
- Dummy ids produced 1.9 s of 24 kHz audio
- Danish sentence `Hej, hvordan har du det i dag?` produced 3.125 s, peak 0.52 FP32 / 0.46 INT8
- Export vs training code max abs diff 7.84e-05
- CPU 1-thread: 47x realtime FP32, 46.5x INT8

FP32 and INT8 waveforms are not sample-identical (mel L1 0.54) because the vhead noise path is inside the graph. INT8 still produces non-silent 24 kHz speech. Browser quality is measured in M8.

Artifacts live in `models/danish-paradee/`. ONNX files are gitignored; the T-tek copies go under `vendor/speech/danish/models/`.
