"""Synthesize the Danish eval set with INT8 Paradee and score it with Danish ASR."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "frontend"))

from danish_vocab import encode_ids, load_danish_vocab  # noqa: E402
from runtime_g2p import RuntimeG2P  # noqa: E402

EVAL = ROOT / "data" / "eval" / "danish_eval.json"
MODEL = ROOT / "models" / "danish-paradee" / "paradee_da_int8.onnx"
OUT = ROOT / "data" / "listen" / "eval_int8"
REPORT = ROOT / "data" / "reports" / "danish_eval_report.json"


def wav_stats(path: Path) -> dict:
    audio, sr = sf.read(str(path), dtype="float32")
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    rms = float(np.sqrt(np.mean(np.square(audio)))) if len(audio) else 0.0
    return {"sr": sr, "seconds": len(audio) / sr, "peak": peak, "rms": rms}


def synthesize(limit: int | None) -> dict:
    payload = json.loads(EVAL.read_text(encoding="utf-8"))
    rows = payload["sentences"][: limit or None]
    g2p = RuntimeG2P()
    vocab = load_danish_vocab()["vocab"]
    sess = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
    OUT.mkdir(parents=True, exist_ok=True)
    items = []
    audio_s = 0.0
    synth_s = 0.0
    for i, row in enumerate(rows, start=1):
        text = row["text"]
        t0 = time.perf_counter()
        phonemes = g2p.phonemize(text)
        ids = encode_ids(phonemes, vocab)
        wave = sess.run(
            ["waveform"],
            {
                "input_ids": np.array([ids], np.int64),
                "speed": np.array([1.0], np.float32),
                "voice": np.array([0], np.int64),
            },
        )[0][0]
        dt = time.perf_counter() - t0
        path = OUT / f"{i:03d}.wav"
        sf.write(str(path), wave, 24000)
        seconds = len(wave) / 24000
        audio_s += seconds
        synth_s += dt
        items.append(
            {
                "i": i,
                "kind": row.get("kind"),
                "text": text,
                "phonemes": phonemes,
                "wav": str(path.relative_to(ROOT)).replace("\\", "/"),
                "seconds": seconds,
                "synth_s": dt,
                "rtf": dt / seconds if seconds else None,
            }
        )
        if i % 25 == 0:
            print(f"synth {i}/{len(rows)}", flush=True)
    return {
        "count": len(items),
        "audio_s": audio_s,
        "synth_s": synth_s,
        "rtf": synth_s / audio_s if audio_s else None,
        "items": items,
    }


def transcribe(items: list[dict], model_id: str) -> dict:
    import torch
    from transformers import pipeline

    device = 0 if torch.cuda.is_available() else -1
    asr = pipeline(
        "automatic-speech-recognition",
        model=model_id,
        device=device,
    )
    hyps = []
    for row in items:
        try:
            result = asr(str(ROOT / row["wav"]), generate_kwargs={"language": "danish"})
        except ValueError:
            result = asr(str(ROOT / row["wav"]))
        hyp = result["text"] if isinstance(result, dict) else str(result)
        hyps.append(hyp.strip())
        row["asr"] = hyp.strip()
        if row["i"] % 25 == 0:
            print(f"asr {row['i']}/{len(items)}", flush=True)
    refs = [r["text"] for r in items]
    try:
        import jiwer

        def norm(s: str) -> str:
            return " ".join("".join(ch.lower() if ch.isalnum() or ch.isspace() else " " for ch in s).split())

        wer = float(jiwer.wer([norm(x) for x in refs], [norm(x) for x in hyps]))
    except Exception as exc:  # noqa: BLE001
        wer = None
        print(f"WER unavailable: {exc}", flush=True)
    return {"model": model_id, "wer": wer, "samples": [{"text": r["text"], "asr": r.get("asr")} for r in items[:12]]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--asr-model", default="syvai/hviske-v5.3")
    parser.add_argument("--skip-asr", action="store_true")
    args = parser.parse_args()
    synth = synthesize(args.limit or None)
    report = {
        "synth": {k: synth[k] for k in ("count", "audio_s", "synth_s", "rtf")},
        "sizes": {
            "int8_bytes": MODEL.stat().st_size,
            "g2p_encoder_bytes": (ROOT / "models" / "danish-paradee" / "danish_g2p_encoder.onnx").stat().st_size,
            "g2p_decoder_bytes": (ROOT / "models" / "danish-paradee" / "danish_g2p_decoder.onnx").stat().st_size,
        },
    }
    if not args.skip_asr:
        report["asr"] = transcribe(synth["items"], args.asr_model)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (ROOT / "data" / "reports" / "danish_eval_items.json").write_text(
        json.dumps(synth["items"], ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({k: report[k] for k in report if k != "asr"} | {"wer": (report.get("asr") or {}).get("wer")}, indent=2))


if __name__ == "__main__":
    main()
