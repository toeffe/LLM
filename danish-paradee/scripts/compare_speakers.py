"""Objective CoRal speaker comparison used before training one voice."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from coral_io import ROOT, decode_audio, load_coral


def snr_proxy(wav: np.ndarray) -> float:
    mag = np.abs(wav)
    if mag.size < 16:
        return 0.0
    thresh = max(float(np.percentile(mag, 20)), 1e-4)
    noise = wav[mag <= thresh]
    speech = wav[mag > thresh]
    if noise.size == 0 or speech.size == 0:
        return 0.0
    n = float(np.sqrt(np.mean(np.square(noise)))) + 1e-8
    s = float(np.sqrt(np.mean(np.square(speech))))
    return 20.0 * np.log10(s / n)


def main() -> None:
    ds = load_coral()
    stats = defaultdict(lambda: {
        "n": 0,
        "hours": 0.0,
        "rms": [],
        "peak": [],
        "snr": [],
        "dur": [],
        "chars": [],
        "clipped": 0,
        "silent": 0,
        "texts": set(),
    })
    for i in range(len(ds)):
        row = ds[i]
        speaker = row["speaker_id"]
        audio = decode_audio(row["audio"])
        wav = audio["array"]
        sr = audio["sampling_rate"]
        dur = len(wav) / sr
        rms = float(np.sqrt(np.mean(np.square(wav)))) if wav.size else 0.0
        peak = float(np.max(np.abs(wav))) if wav.size else 0.0
        rec = stats[speaker]
        rec["n"] += 1
        rec["hours"] += dur / 3600.0
        rec["rms"].append(rms)
        rec["peak"].append(peak)
        rec["snr"].append(snr_proxy(wav))
        rec["dur"].append(dur)
        rec["chars"].append(len((row["text"] or "").strip()))
        rec["texts"].add((row["text"] or "").strip())
        if peak >= 0.999:
            rec["clipped"] += 1
        if rms < 1e-4:
            rec["silent"] += 1
        if (i + 1) % 1000 == 0:
            print(f"compared {i + 1}/{len(ds)}", flush=True)

    report = {}
    for speaker, rec in stats.items():
        report[speaker] = {
            "count": rec["n"],
            "hours": round(rec["hours"], 4),
            "unique_transcripts": len(rec["texts"]),
            "rms_mean": round(float(np.mean(rec["rms"])), 6),
            "rms_std": round(float(np.std(rec["rms"])), 6),
            "peak_mean": round(float(np.mean(rec["peak"])), 6),
            "snr_proxy_mean_db": round(float(np.mean(rec["snr"])), 3),
            "duration_mean": round(float(np.mean(rec["dur"])), 3),
            "chars_per_sec_mean": round(float(np.mean(np.array(rec["chars"]) / np.maximum(rec["dur"], 1e-6))), 3),
            "clipped": rec["clipped"],
            "silent": rec["silent"],
        }
    out = ROOT / "data" / "reports" / "speaker_compare.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
