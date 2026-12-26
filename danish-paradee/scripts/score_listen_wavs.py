"""Objective stats for synthesized listen WAVs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]


def score_dir(path: Path) -> dict:
    rows = []
    for wav in sorted(path.glob("*.wav")):
        audio, sr = sf.read(str(wav), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
        rms = float(np.sqrt(np.mean(np.square(audio)))) if len(audio) else 0.0
        silence = float(np.mean(np.abs(audio) < 0.01)) if len(audio) else 1.0
        rows.append(
            {
                "wav": wav.name,
                "sr": sr,
                "seconds": len(audio) / sr,
                "peak": peak,
                "rms": rms,
                "silence": silence,
                "clipped": peak >= 0.999,
            }
        )
    seconds = [r["seconds"] for r in rows]
    rms = [r["rms"] for r in rows]
    silent = [r for r in rows if r["rms"] < 0.005 or r["seconds"] < 0.2]
    return {
        "count": len(rows),
        "sr_ok": all(r["sr"] == 24000 for r in rows),
        "mean_seconds": float(np.mean(seconds)) if seconds else 0.0,
        "mean_rms": float(np.mean(rms)) if rms else 0.0,
        "clipped": sum(1 for r in rows if r["clipped"]),
        "near_silent": len(silent),
        "silent_files": [r["wav"] for r in silent[:10]],
    }


def main() -> None:
    report = score_dir(ROOT / "data" / "listen" / "teacher")
    out = ROOT / "data" / "reports" / "teacher_listen_stats.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
