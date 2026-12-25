"""Inspect the pinned CoRal TTS corpus. Does not rewrite original audio."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from coral_io import PINS, ROOT, decode_audio, load_coral


def duration_seconds(audio: dict) -> float:
    array = np.asarray(audio["array"])
    sr = int(audio["sampling_rate"])
    return float(len(array) / sr) if sr else 0.0


def rms(audio: dict) -> float:
    array = np.asarray(audio["array"], dtype=np.float32)
    if array.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(array))))


def peak(audio: dict) -> float:
    array = np.asarray(audio["array"], dtype=np.float32)
    if array.size == 0:
        return 0.0
    return float(np.max(np.abs(array)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-rows", type=int, default=0, help="0 means the full split")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "reports" / "coral_inspect.json")
    args = parser.parse_args()

    ds = load_coral()
    n = len(ds) if args.max_rows <= 0 else min(args.max_rows, len(ds))

    speakers = Counter()
    hours = defaultdict(float)
    rates = Counter()
    missing_text = 0
    empty_audio = 0
    silent = 0
    clipped = 0
    decode_errors = 0
    durations = []
    text_counts = Counter()
    examples = []
    mismatches = []
    speaker_rms = defaultdict(list)
    speaker_peak = defaultdict(list)

    for i in range(n):
        row = ds[i]
        speaker = row["speaker_id"]
        text = (row.get("text") or "").strip()
        speakers[speaker] += 1
        if not text:
            missing_text += 1
        else:
            text_counts[text] += 1
        try:
            audio = decode_audio(row["audio"])
        except Exception as exc:  # noqa: BLE001
            decode_errors += 1
            mismatches.append({"row": i, "speaker_id": speaker, "error": str(exc)})
            continue
        rates[int(audio["sampling_rate"])] += 1
        dur = duration_seconds(audio)
        hours[speaker] += dur / 3600.0
        durations.append(dur)
        array = np.asarray(audio["array"])
        if array.size == 0 or dur <= 0:
            empty_audio += 1
        level = rms(audio)
        pk = peak(audio)
        speaker_rms[speaker].append(level)
        speaker_peak[speaker].append(pk)
        if level < 1e-4:
            silent += 1
        if pk >= 0.999:
            clipped += 1
        if i < 8 or (speaker not in {e["speaker_id"] for e in examples}):
            examples.append(
                {
                    "row": i,
                    "speaker_id": speaker,
                    "transcription_id": row["transcription_id"],
                    "text": text[:240],
                    "duration": round(dur, 3),
                    "sample_rate": int(audio["sampling_rate"]),
                    "rms": round(level, 6),
                    "source_path": audio.get("path"),
                }
            )
        chars = len(text)
        if dur > 0 and chars > 0:
            cps = chars / dur
            if cps > 40 or cps < 2:
                mismatches.append(
                    {
                        "row": i,
                        "speaker_id": speaker,
                        "duration": round(dur, 3),
                        "chars": chars,
                        "chars_per_sec": round(cps, 2),
                        "text": text[:160],
                    }
                )
        if (i + 1) % 1000 == 0:
            print(f"inspected {i + 1}/{n}", flush=True)

    duration_arr = np.asarray(durations, dtype=np.float64)
    duplicate_transcripts = [
        {"text": text, "count": count}
        for text, count in text_counts.most_common(50)
        if count > 1
    ]
    report = {
        "repo": PINS["coral_tts"]["repo"],
        "revision": PINS["coral_tts"]["revision"],
        "rows_inspected": n,
        "rows_total": len(ds),
        "columns": list(ds.column_names),
        "speakers": dict(speakers),
        "hours_per_speaker": {k: round(v, 4) for k, v in hours.items()},
        "sample_rates": {str(k): v for k, v in rates.items()},
        "missing_transcripts": missing_text,
        "empty_recordings": empty_audio,
        "silent_recordings": silent,
        "clipped_recordings": clipped,
        "decode_errors": decode_errors,
        "duration_seconds": {
            "min": float(duration_arr.min()) if len(duration_arr) else 0,
            "max": float(duration_arr.max()) if len(duration_arr) else 0,
            "mean": float(duration_arr.mean()) if len(duration_arr) else 0,
            "median": float(np.median(duration_arr)) if len(duration_arr) else 0,
            "p95": float(np.percentile(duration_arr, 95)) if len(duration_arr) else 0,
        },
        "speaker_rms_mean": {k: round(float(np.mean(v)), 6) for k, v in speaker_rms.items()},
        "speaker_peak_mean": {k: round(float(np.mean(v)), 6) for k, v in speaker_peak.items()},
        "duplicate_transcript_examples": duplicate_transcripts,
        "duplicate_transcript_types": int(sum(1 for c in text_counts.values() if c > 1)),
        "possible_mismatches": mismatches[:100],
        "possible_mismatch_count": len(mismatches),
        "transcript_examples": examples,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {k: report[k] for k in ("rows_inspected", "speakers", "hours_per_speaker", "sample_rates", "decode_errors")},
            ensure_ascii=False,
            indent=2,
        )
    )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
