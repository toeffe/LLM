"""Compare Danish Paradee conversation ASR with Røst-v3 and English Paradee."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
sys.path.insert(0, str(ROOT / "src" / "frontend"))

ITEMS = ROOT / "data" / "reports" / "danish_eval_items.json"
ROEST = ROOT / "data" / "reports" / "roest350_conversation.json"
OUT = ROOT / "data" / "reports" / "baseline_conversation.json"
EN_DIR = ROOT / "data" / "baselines" / "english"
EN_LISTEN = ROOT / "data" / "listen" / "english_paradee"
EN_MODEL_URL = "https://huggingface.co/sahilmahendrakar/Paradee-8M-v1.3/resolve/v1.3/onnx/paradee_int8.onnx"
EN_CONFIG_URL = "https://huggingface.co/sahilmahendrakar/Paradee-8M-v1.3/resolve/v1.3/config.json"
ESPEAK = Path(r"C:\Program Files\eSpeak NG\espeak-ng.exe")
ASR_MODEL = "syvai/hviske-v5.3"


def norm(s: str) -> str:
    return " ".join("".join(ch.lower() if ch.isalnum() or ch.isspace() else " " for ch in s).split())


def wer_of(refs: list[str], hyps: list[str]) -> float:
    import jiwer

    return float(jiwer.wer([norm(x) for x in refs], [norm(x) for x in hyps]))


def kinds_report(items: list[dict]) -> dict:
    by = {}
    for row in items:
        by.setdefault(row.get("kind") or "unknown", []).append(row)
    out = {}
    for kind, rows in by.items():
        refs = [r["text"] for r in rows]
        hyps = [r.get("asr") or "" for r in rows]
        out[kind] = {"n": len(rows), "wer": wer_of(refs, hyps)}
    refs = [r["text"] for r in items]
    hyps = [r.get("asr") or "" for r in items]
    out["overall"] = {"n": len(items), "wer": wer_of(refs, hyps)}
    return out


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return
    import urllib.request

    print(f"download {url}", flush=True)
    urllib.request.urlretrieve(url, dest)


def to_misaki(ps: str) -> str:
    proc = subprocess.run(
        [
            "node",
            "--input-type=module",
            "-e",
            "import { toMisaki } from './vendor/speech/misaki.js';"
            "let s=''; process.stdin.setEncoding('utf8');"
            "process.stdin.on('data', d => s += d);"
            "process.stdin.on('end', () => process.stdout.write(toMisaki(s)));",
        ],
        input=ps,
        text=True,
        encoding="utf-8",
        cwd=str(REPO),
        check=True,
        capture_output=True,
    )
    return proc.stdout


def english_phonemes(text: str) -> str:
    raw = subprocess.run(
        [str(ESPEAK), "-v", "en-us", "--ipa", "-q", text],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout
    ps = " ".join(raw.replace("\n", " ").split())
    return to_misaki(ps)


def token_ids(phonemes: str, vocab: dict) -> list[int]:
    ids = [0]
    for ch in phonemes:
        ident = vocab.get(ch)
        if ident is None:
            continue
        ids.append(int(ident))
        if len(ids) == 511:
            break
    ids.append(0)
    return ids


def synth_english(texts: list[str]) -> dict:
    model = EN_DIR / "paradee_int8.onnx"
    config_path = EN_DIR / "config.json"
    download(EN_MODEL_URL, model)
    download(EN_CONFIG_URL, config_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    vocab = config["vocab"]
    voices = config.get("voices") or []
    voice_index = voices.index("af_heart") if "af_heart" in voices else 0
    sess = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    EN_LISTEN.mkdir(parents=True, exist_ok=True)
    items = []
    audio_s = 0.0
    synth_s = 0.0
    dropped = 0
    kept = 0
    for i, text in enumerate(texts, start=1):
        t0 = time.perf_counter()
        phonemes = english_phonemes(text)
        ids = token_ids(phonemes, vocab)
        dropped += max(0, len(phonemes) - (len(ids) - 2))
        kept += max(0, len(ids) - 2)
        wave = sess.run(
            ["waveform"],
            {
                "input_ids": np.array([ids], np.int64),
                "speed": np.array([1.0], np.float32),
                "voice": np.array([voice_index], np.int64),
            },
        )[0][0]
        dt = time.perf_counter() - t0
        path = EN_LISTEN / f"{i:02d}.wav"
        sf.write(str(path), wave, 24000)
        seconds = len(wave) / 24000
        audio_s += seconds
        synth_s += dt
        items.append(
            {
                "i": i,
                "text": text,
                "phonemes": phonemes,
                "ids": len(ids),
                "wav": str(path),
                "seconds": seconds,
                "synth_s": dt,
            }
        )
    return {
        "voice": "af_heart",
        "g2p": "eSpeak en-us + T-tek misaki map",
        "count": len(items),
        "audio_s": audio_s,
        "synth_s": synth_s,
        "rtf": synth_s / audio_s if audio_s else None,
        "phoneme_chars_kept": kept,
        "phoneme_chars_dropped": dropped,
        "items": items,
    }


def load_asr():
    import torch
    from transformers import pipeline

    device = 0 if torch.cuda.is_available() else -1
    return pipeline("automatic-speech-recognition", model=ASR_MODEL, device=device)


def transcribe_paths(asr, rows: list[dict], wav_key: str = "wav") -> list[str]:
    hyps = []
    for i, row in enumerate(rows, start=1):
        path = row[wav_key]
        wav = Path(path)
        if not wav.is_absolute():
            wav = ROOT / path
        try:
            result = asr(str(wav), generate_kwargs={"language": "danish"})
        except ValueError:
            result = asr(str(wav))
        hyp = result["text"] if isinstance(result, dict) else str(result)
        hyps.append(hyp.strip())
        row["asr"] = hyp.strip()
        print(f"asr {i}/{len(rows)} {hyp.strip()[:60]}", flush=True)
    return hyps


def main() -> None:
    items = json.loads(ITEMS.read_text(encoding="utf-8"))
    kinds = kinds_report(items)
    conversation = [r for r in items if r.get("kind") == "conversation"][:15]
    texts = [r["text"] for r in conversation]
    roest = json.loads(ROEST.read_text(encoding="utf-8"))
    english = synth_english(texts)

    asr = load_asr()
    transcribe_paths(asr, roest["items"])
    transcribe_paths(asr, english["items"])

    da_refs = texts
    da_hyps = [r.get("asr") or "" for r in conversation]
    roest_hyps = [r.get("asr") or "" for r in roest["items"]]
    en_hyps = [r.get("asr") or "" for r in english["items"]]
    report = {
        "asr_model": ASR_MODEL,
        "danish_paradee_kinds": kinds,
        "conversation_n": 15,
        "danish_paradee_conversation_wer": wer_of(da_refs, da_hyps),
        "roest350_conversation_wer": wer_of(da_refs, roest_hyps),
        "english_paradee_conversation_wer": wer_of(da_refs, en_hyps),
        "roest350": {
            "rtf": roest.get("rtf"),
            "sr": roest.get("sr"),
            "items": [{"text": r["text"], "asr": r.get("asr")} for r in roest["items"]],
        },
        "english_paradee": {
            "rtf": english["rtf"],
            "phoneme_chars_kept": english["phoneme_chars_kept"],
            "phoneme_chars_dropped": english["phoneme_chars_dropped"],
            "items": [{"text": r["text"], "asr": r.get("asr"), "phonemes": r["phonemes"]} for r in english["items"]],
        },
        "danish_paradee_conversation": [{"text": r["text"], "asr": r.get("asr")} for r in conversation],
    }
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in report if not k.endswith("items") and k not in ("roest350", "english_paradee", "danish_paradee_conversation", "danish_paradee_kinds")}, indent=2))
    print("kinds", json.dumps(kinds, indent=2))


if __name__ == "__main__":
    main()
