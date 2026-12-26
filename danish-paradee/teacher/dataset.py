"""Read StyleTTS2 Danish teacher lists."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIST_DIR = ROOT / "data" / "teacher"


def read_list(split: str) -> list[dict]:
    path = LIST_DIR / f"{split}_list.txt"
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        wav, phonemes, speaker = line.split("|")
        rows.append({"audio": wav, "phonemes": phonemes, "speaker": int(speaker)})
    return rows


def train_rows() -> list[dict]:
    return read_list("train")


def val_rows() -> list[dict]:
    return read_list("val")


def test_rows() -> list[dict]:
    return read_list("test")
