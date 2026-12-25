"""Export representative CoRal clips for each verified speaker and print identity stats."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import soundfile as sf

from coral_io import PINS, ROOT, decode_audio, load_coral

LISTEN = ROOT / "data" / "listen"


def write_wav(path: Path, audio: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, audio["array"], int(audio["sampling_rate"]))


def main() -> None:
    ds = load_coral()

    by_speaker = defaultdict(list)
    for i, speaker in enumerate(ds["speaker_id"]):
        by_speaker[speaker].append(i)

    summary = {"revision": PINS["coral_tts"]["revision"], "speakers": {}}
    wanted_texts = [
        "26 rigtige.",
        "Hej",
        "København",
        "rødgrød",
        "hjælpe",
        "stød",
    ]
    for speaker, rows in sorted(by_speaker.items()):
        picks = []
        for idx in (rows[0], rows[len(rows) // 2], rows[-1]):
            picks.append(idx)
        for i in rows:
            text = ds[i]["text"] or ""
            if any(token.lower() in text.lower() for token in wanted_texts) and i not in picks:
                picks.append(i)
            if len(picks) >= 10:
                break
        exported = []
        for n, idx in enumerate(picks, start=1):
            row = ds[idx]
            audio = decode_audio(row["audio"])
            rel = LISTEN / speaker / f"{n:02d}_row{idx}.wav"
            write_wav(rel, audio)
            exported.append(
                {
                    "row": idx,
                    "transcription_id": row["transcription_id"],
                    "text": row["text"],
                    "wav": str(rel.relative_to(ROOT)).replace("\\", "/"),
                    "sample_rate": int(audio["sampling_rate"]),
                    "duration": round(len(audio["array"]) / audio["sampling_rate"], 3),
                    "source_path": audio.get("path"),
                }
            )
        summary["speakers"][speaker] = {
            "count": len(rows),
            "first_row": rows[0],
            "last_row": rows[-1],
            "samples": exported,
        }
        print(f"{speaker}: {len(rows)} clips, samples in {LISTEN / speaker}")

    out = ROOT / "data" / "reports" / "speaker_verify.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
