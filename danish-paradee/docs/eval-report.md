# Danish Paradee evaluation

Fixed eval set: `data/eval/danish_eval.json` (229 sentences). One held-out long sentence was skipped for length.

## Danish Paradee INT8

| Measure | Result |
|---|---|
| Sentences | 229 |
| Audio | 947.7 s at 24 kHz |
| CPU synth | 16.9 s, RTF 0.018 |
| INT8 acoustic | 8.49 MB |
| G2P encoder + decoder | 2.14 MB + 1.15 MB |
| Hviske WER | 0.207 |

Per-kind Hviske WER (`syvai/hviske-v5.3`):

| Kind | n | WER |
|---|---|---|
| conversation | 15 | 0.064 |
| long | 5 | 0.054 |
| vowels | 8 | 0.019 |
| stød | 8 | 0.067 |
| clusters | 8 | 0.088 |
| names | 8 | 0.023 |
| dates | 8 | 0.045 |
| times | 8 | 0.231 |
| currency | 8 | 0.255 |
| numbers | 8 | 0.089 |
| loanwords | 10 | 0.111 |
| heldout | 135 | 0.294 |

Times and currency errors are mostly number formatting (`tyve` → `20`). Held-out CoRal lines are harder than the constructed sets.

Listen WAVs: `data/listen/eval_int8/`. Human listen is still required.

## Conversation baselines (15 sentences)

Same Hviske scorer.

| System | WER | Notes |
|---|---|---|
| Danish Paradee INT8 | 0.064 | local browser model |
| Røst-v3-Chatterbox 350M | 0.100 | CPU RTF 1.61, eval only |
| T-tek English Paradee `af_heart` | 0.809 | English eSpeak + misaki; no Danish voice |

English Paradee kept every mapped phoneme character. The audio is English-accented Danish spelling, not Danish speech.

Røst 500M was not run. The 350M checkpoint is the measured Chatterbox baseline.

## Browser RTF

Sentence: `Hej, hvordan har du det i dag?` (3.125 s). Five timed `speak()` calls after one warmup. WASM, 1 thread.

| Browser | Mean synth | RTF |
|---|---|---|
| Chrome / Cursor (desktop) | 163 ms | 0.052 |
| Firefox 162 (desktop, headless) | 156 ms | 0.050 |

Target RTF ≤ 0.05 is met on Firefox and missed by 0.002 on Chrome.

Android Chrome and iOS Safari were not tested. No phone was attached.

T-tek Chrome check: Mic Danish chat reached `Speaking…`. OOV `stoppes syntesen` synthesized. Heart English still synthesized and spoke.

## Reports

- `data/reports/danish_eval_report.json`
- `data/reports/danish_eval_items.json`
- `data/reports/baseline_conversation.json`
- `data/reports/roest350_conversation.json`
- `data/reports/browser_bench_chrome.json`
- `data/reports/browser_bench_firefox.json`
