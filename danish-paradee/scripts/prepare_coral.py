"""Prepare one CoRal speaker for training. Original HF audio is never overwritten."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

from coral_io import PINS, ROOT, decode_audio, load_coral

TARGET_SR = 24000


def resample_mono(array: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if array.ndim > 1:
        array = array.mean(axis=-1)
    array = np.asarray(array, dtype=np.float32)
    if src_sr == dst_sr:
        return array
    try:
        import soxr

        return soxr.resample(array, src_sr, dst_sr, quality="VHQ").astype(np.float32)
    except ImportError:
        from scipy.signal import resample_poly

        gcd = np.gcd(src_sr, dst_sr)
        return resample_poly(array, dst_sr // gcd, src_sr // gcd).astype(np.float32)


def leading_trailing_silence(wav: np.ndarray, sr: int, thresh: float = 0.01) -> tuple[float, float]:
    if wav.size == 0:
        return 0.0, 0.0
    mag = np.abs(wav)
    voiced = np.where(mag > thresh)[0]
    if voiced.size == 0:
        return wav.size / sr, wav.size / sr
    lead = voiced[0] / sr
    trail = (wav.size - 1 - voiced[-1]) / sr
    return float(lead), float(trail)


def sha1_audio(wav: np.ndarray) -> str:
    pcm = np.clip(wav, -1, 1)
    ints = (pcm * 32767.0).astype(np.int16)
    return hashlib.sha1(ints.tobytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--speaker", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-rows", type=int, default=0)
    args = parser.parse_args()

    ds = load_coral()

    out_dir = ROOT / "data" / "processed" / args.speaker
    man_dir = ROOT / "data" / "manifests"
    out_dir.mkdir(parents=True, exist_ok=True)
    man_dir.mkdir(parents=True, exist_ok=True)

    kept = []
    exclusions = []
    seen_hash = {}
    seen_text = defaultdict(list)

    limit = len(ds) if args.max_rows <= 0 else min(args.max_rows, len(ds))
    for i in range(limit):
        row = ds[i]
        if row["speaker_id"] != args.speaker:
            continue
        text = row["text"] if row["text"] is not None else ""
        reason = None
        wav = None
        src_sr = None
        try:
            audio = decode_audio(row["audio"])
            src = np.asarray(audio["array"], dtype=np.float32)
            src_sr = int(audio["sampling_rate"])
        except Exception as exc:  # noqa: BLE001
            reason = f"decode_error:{exc}"
            src = np.asarray([], dtype=np.float32)
        if reason is None and not str(text).strip():
            reason = "missing_transcript"
        elif reason is None and src.size == 0:
            reason = "empty_audio"
        elif reason is None:
            wav = resample_mono(src, src_sr, TARGET_SR)
            dur = len(wav) / TARGET_SR
            peak = float(np.max(np.abs(wav))) if wav.size else 0.0
            rms = float(np.sqrt(np.mean(np.square(wav)))) if wav.size else 0.0
            lead, trail = leading_trailing_silence(wav, TARGET_SR)
            digest = sha1_audio(wav)
            if rms < 1e-4:
                reason = "silent"
            elif dur < 0.25:
                reason = "too_short"
            elif dur > 30:
                reason = "too_long"
            elif peak >= 0.999:
                reason = "clipped"
            elif lead > 1.5 or trail > 1.5:
                reason = "long_silence"
            elif digest in seen_hash:
                reason = f"duplicate_audio:{seen_hash[digest]}"
            else:
                seen_hash[digest] = i
        if reason:
            exclusions.append({"row": i, "transcription_id": row["transcription_id"], "reason": reason, "text": text})
            continue
        rel = Path("data") / "processed" / args.speaker / f"{args.speaker}_{row['transcription_id']:05d}_r{i}.wav"
        dest = ROOT / rel
        sf.write(dest, wav, TARGET_SR, subtype="PCM_16")
        rec = {
            "audio": str(rel).replace("\\", "/"),
            "text": text,
            "speaker_id": args.speaker,
            "duration": round(len(wav) / TARGET_SR, 4),
            "sample_rate": TARGET_SR,
            "source_row": i,
            "transcription_id": row["transcription_id"],
            "source_sample_rate": src_sr,
        }
        kept.append(rec)
        seen_text[text.strip()].append(len(kept) - 1)
        if len(kept) % 500 == 0:
            print(f"kept {len(kept)}", flush=True)

    rng = np.random.default_rng(args.seed)
    groups = list(seen_text.values())
    rng.shuffle(groups)
    n = len(kept)
    n_train = int(round(0.90 * n))
    n_val = int(round(0.05 * n))
    splits = {"train": [], "validation": [], "test": []}
    counts = {"train": 0, "validation": 0, "test": 0}
    for group in groups:
        if counts["train"] < n_train:
            split = "train"
        elif counts["validation"] < n_val:
            split = "validation"
        else:
            split = "test"
        for idx in group:
            splits[split].append(kept[idx])
            counts[split] += 1

    for name, rows in splits.items():
        path = man_dir / f"{name}.jsonl"
        with path.open("w", encoding="utf-8") as fh:
            for rec in rows:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    hours = {name: round(sum(r["duration"] for r in rows) / 3600.0, 4) for name, rows in splits.items()}
    report = {
        "speaker_id": args.speaker,
        "revision": PINS["coral_tts"]["revision"],
        "kept": n,
        "excluded": len(exclusions),
        "hours": hours,
        "counts": {k: len(v) for k, v in splits.items()},
        "exclusion_reasons": {},
        "exclusions": exclusions,
    }
    reasons = defaultdict(int)
    for item in exclusions:
        reasons[item["reason"].split(":")[0]] += 1
    report["exclusion_reasons"] = dict(reasons)
    report_path = ROOT / "data" / "reports" / f"prepare_{args.speaker}.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("speaker_id", "kept", "excluded", "hours", "counts", "exclusion_reasons")}, indent=2))
    print(f"wrote {report_path}")


if __name__ == "__main__":
    main()
