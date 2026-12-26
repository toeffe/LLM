# T-tek Danish backend

Voice `da_mic` (Mic · Danish) uses `vendor/speech/danish/tts.js`.

- `initialize`, `speak`, `stop`, `dispose`
- Local G2P + INT8 ONNX, Cache API `paradee-da-1`
- `app.js` still queues sentences and never sees phoneme IDs
- English/Hindi/French/Spanish Paradee path is unchanged

Browser check on Chrome at `http://127.0.0.1:8080`:
- Danish sentence synthesized at 24 kHz
- OOV words `stoppes` and `syntesen` phonemized
- `stop()` cancels in-flight Danish speech
- Chat reply with Mic selected reached `Speaking…`
- English `af_heart` still synthesized and spoke

M8 RTF for `Hej, hvordan har du det i dag?`: Chrome 0.052, Firefox 0.050. Details in `docs/eval-report.md`.
