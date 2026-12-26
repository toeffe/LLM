"""Count teacher-list clips shorter than the StyleTTS2 style-encoder minimum."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MIN_SECONDS = 1.25


def main() -> None:
    dur = {}
    for split in ("train", "validation", "test"):
        path = ROOT / "data" / "manifests" / f"{split}.jsonl"
        for line in path.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            dur[rec["audio"].replace("\\", "/")] = float(rec["duration"])
    teacher = ROOT / "data" / "teacher"
    for name in ("train_list.txt", "val_list.txt"):
        rows = [line for line in (teacher / name).read_text(encoding="utf-8").splitlines() if line.strip()]
        short = [line for line in rows if dur.get(line.split("|", 1)[0], 0) < MIN_SECONDS]
        print(name, "rows", len(rows), "short", len(short), "min", min(dur.get(r.split("|", 1)[0], 99) for r in rows))


if __name__ == "__main__":
    main()
