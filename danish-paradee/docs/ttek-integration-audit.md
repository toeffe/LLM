# T-tek integration audit

Workspace `e:\Projects\minimind-browser` is the T-tek site (`CNAME` = `llm.t-tek.dev`).

## Current TTS

| Piece | Location | Behavior |
|---|---|---|
| Loader / synth | `vendor/speech/tts.js` | `loadEngine`, `synthesize` |
| English phoneme map | `vendor/speech/misaki.js` | eSpeak IPA to misaki |
| App queue | `app.js` `speakLoop`, `feedSpeech`, `stopSpeech` | Sentence-level, interruptible |
| Settings | `index.html` `#tts`, `#ttsVoice`, `#ttsSpeed` | Off by default |
| Runtime | `onnxruntime-web@1.21.0` from jsDelivr | `executionProviders: ['wasm']` |
| Model | HF `Paradee-8M-v1.3` `onnx/paradee_int8.onnx` | ~8.5 MB, Cache API `paradee-1.3` |
| Sample rate | config `24000` | WAV blob playback via `Audio` |

Voices today: `af_heart`, `am_puck`, `bf_isabella`, `bm_fable`, `ff_siwis`, `em_alex`, `hf_alpha`, `hm_omega`. Danish is absent. Unknown voice falls back to `af_heart`.

Unknown phoneme characters are skipped. Serving Danish eSpeak IPA through the current tokenizer would drop or mis-tokenize stød and other symbols.

## Playback path

1. LLM tokens stream into `app.js`.
2. Complete sentences are queued.
3. `synthesize` phonemizes, runs ONNX, returns a WAV blob.
4. `playBlob` plays one sentence while the next can generate.
5. Stop / Interrupt cancels the run and pauses audio.

There is no dedicated inference worker beyond `ort.env.wasm.proxy = true`. Model load is lazy on first TTS use.

## Integration plan constraints

- Keep the existing English/Hindi/French/Spanish backend working.
- Add Danish as a separate backend with `initialize`, `speak`, `stop`, `dispose`.
- `app.js` must not see Paradee phoneme IDs.
- Acoustic inference stays local. No remote TTS.
- Danish model files are not trained yet. M7 cannot ship a real Danish voice until M6 artifacts exist.

## Gaps versus the assignment

- No Danish voice.
- No Danish G2P.
- ONNX Runtime is CDN 1.21.0, not a local `npm install` tree.
- WASM SIMD is whatever the ORT WASM build provides; T-tek does not set an explicit SIMD flag.
- Browser currently downloads the English model from Hugging Face. Danish artifacts will follow the same cache pattern or be served locally.
