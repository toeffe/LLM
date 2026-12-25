"""Inventory eSpeak Danish IPA against the Paradee/Kokoro vocab."""

from __future__ import annotations

import json
import subprocess
import unicodedata
from collections import Counter
from pathlib import Path

from coral_io import ROOT, load_coral

ESPEAK = Path(r"C:\Program Files\eSpeak NG\espeak-ng.exe")
VOCAB_PATH = ROOT / "configs" / "paradee_vocab.json"
OUT = ROOT / "data" / "reports" / "espeak_inventory.json"

# Reversible encoding fixes. eSpeak Danish uses ASCII '?' for stød and Greek epsilon.
MAP = {
    "?": "ʔ",
    "ε": "ɛ",
    "g": "ɡ",
}


def phonemize(text: str) -> str:
    proc = subprocess.run(
        [str(ESPEAK), "-q", "--ipa", "-v", "da", "--", text],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return " ".join(proc.stdout.split())


def apply_map(ipa: str) -> str:
    return "".join(MAP.get(ch, ch) for ch in ipa)


def main() -> None:
    vocab = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))["vocab"]
    man_dir = ROOT / "data" / "manifests"
    texts = []
    if man_dir.exists():
        for name in ("train.jsonl", "validation.jsonl", "test.jsonl"):
            path = man_dir / name
            if not path.exists():
                continue
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    texts.append(json.loads(line)["text"].strip())
    else:
        ds = load_coral()
        for i, speaker in enumerate(ds["speaker_id"]):
            if speaker == "mic":
                texts.append((ds[i]["text"] or "").strip())
    raw_counts = Counter()
    mapped_counts = Counter()
    unknown_raw = Counter()
    unknown_mapped = Counter()
    samples = []
    probes = ["Hej", "hjælpe", "hundrede", "rødgrød med fløde", "stød", "København", "26 rigtige."]
    for text in probes:
        raw = phonemize(text)
        samples.append({"text": text, "raw": raw, "mapped": apply_map(raw), "codepoints": [f"U+{ord(c):04X}" for c in raw]})

    n = 0
    for text in texts:
        if not text:
            continue
        raw = phonemize(text)
        mapped = apply_map(raw)
        raw_counts.update(raw)
        mapped_counts.update(mapped)
        for ch in raw:
            if ch not in vocab:
                unknown_raw[ch] += 1
        for ch in mapped:
            if ch not in vocab:
                unknown_mapped[ch] += 1
        n += 1
        if n % 500 == 0:
            print(f"phonemized {n}/{len(texts)}", flush=True)

    def describe(counter: Counter) -> list[dict]:
        rows = []
        for ch, count in counter.most_common():
            rows.append(
                {
                    "char": ch,
                    "codepoint": f"U+{ord(ch):04X}",
                    "name": unicodedata.name(ch, "UNKNOWN"),
                    "count": count,
                    "in_vocab": ch in vocab,
                }
            )
        return rows

    report = {
        "voice": "da",
        "espeak": str(ESPEAK),
        "transcripts": n,
        "map": MAP,
        "probes": samples,
        "raw_symbols": describe(raw_counts),
        "mapped_symbols": describe(mapped_counts),
        "unknown_raw": describe(unknown_raw),
        "unknown_mapped": describe(unknown_mapped),
        "unknown_mapped_chars": sorted(unknown_mapped),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"transcripts": n, "unknown_mapped": report["unknown_mapped_chars"], "unknown_raw": sorted(unknown_raw)}, ensure_ascii=False, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
