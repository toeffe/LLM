"""Drop teacher-list rows whose audio is longer than max_seconds."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAX_SECONDS = 6.0
MIN_SECONDS = 1.25


def durations() -> dict[str, float]:
    out = {}
    for split in ("train", "validation", "test"):
        path = ROOT / "data" / "manifests" / f"{split}.jsonl"
        for line in path.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            out[rec["audio"].replace("\\", "/")] = float(rec["duration"])
    return out


def filter_list(src: Path, dest: Path, dur: dict[str, float]) -> tuple[int, int]:
    kept = []
    dropped = 0
    for line in src.read_text(encoding="utf-8").splitlines():
        wav = line.split("|", 1)[0]
        seconds = dur.get(wav, 0)
        if MIN_SECONDS <= seconds <= MAX_SECONDS:
            kept.append(line)
        else:
            dropped += 1
    dest.write_text("\n".join(kept) + "\n", encoding="utf-8")
    return len(kept), dropped


def main() -> None:
    dur = durations()
    teacher = ROOT / "data" / "teacher"
    report = {}
    for name in ("train_list.txt", "val_list.txt"):
        kept, dropped = filter_list(teacher / name, teacher / name, dur)
        report[name] = {"kept": kept, "dropped": dropped}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
