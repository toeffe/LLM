"""Danish phoneme vocabulary shared by teacher, student, and browser."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE_CONFIG = ROOT / "configs" / "paradee_vocab.json"
DANISH_CONFIG = ROOT / "configs" / "danish_vocab.json"

# eSpeak Danish encoding that is not Paradee IPA.
# '?' is eSpeak stød; Paradee id 6 is punctuation '?'. Stød maps to glottal stop.
# Greek epsilon appears in some Danish eSpeak builds.
ESPEAK_MAP = {
    "?": "ʔ",
    "ε": "ɛ",
    "g": "ɡ",
}

# Unused Kokoro/Paradee slots. Reusing them keeps n_token=178.
UNUSED_IDS = [
    7, 8, 26, 27, 28, 29, 30, 32, 34, 37, 38, 40, 49, 73, 74, 79, 84, 88, 89,
    91, 93, 94, 95, 96, 97, 98, 100, 104, 105, 106, 107, 108, 109, 117, 121,
    122, 124, 127, 134, 137, 141, 144, 145, 146, 149, 150, 151, 152, 153, 154,
    155, 159, 160, 161, 163, 165, 166, 167, 168, 170, 174, 175, 176,
]


def load_base_vocab() -> dict[str, int]:
    data = json.loads(BASE_CONFIG.read_text(encoding="utf-8"))
    return {str(k): int(v) for k, v in data["vocab"].items()}


def map_espeak(ipa: str) -> str:
    import re

    ipa = re.sub(r"\([a-z]{2}\)", " ", ipa)
    mapped = "".join(ESPEAK_MAP.get(ch, ch) for ch in ipa)
    return " ".join(mapped.split())


def extend_vocab(extra_symbols: list[str]) -> dict:
    vocab = load_base_vocab()
    used = set(vocab.values())
    free = [i for i in UNUSED_IDS if i not in used]
    added = {}
    for symbol in extra_symbols:
        if symbol in vocab:
            continue
        if not free:
            raise RuntimeError(f"no unused Paradee id left for {symbol!r}")
        idx = free.pop(0)
        vocab[symbol] = idx
        added[symbol] = idx
    payload = {
        "model_type": "paradee-da",
        "version": "1.3-da",
        "sample_rate": 24000,
        "n_token": 178,
        "pad_id": 0,
        "max_phonemes": 510,
        "speaker_id": "mic",
        "espeak_map": ESPEAK_MAP,
        "added_symbols": added,
        "vocab": vocab,
    }
    DANISH_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    DANISH_CONFIG.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def load_danish_vocab() -> dict:
    path = DANISH_CONFIG if DANISH_CONFIG.exists() else BASE_CONFIG
    data = json.loads(path.read_text(encoding="utf-8"))
    if "espeak_map" not in data:
        data["espeak_map"] = ESPEAK_MAP
    if "vocab" not in data:
        raise ValueError(f"vocab missing in {path}")
    return data


def encode_ids(phonemes: str, vocab: dict[str, int] | None = None) -> list[int]:
    table = vocab if vocab is not None else load_danish_vocab()["vocab"]
    unknown = [ch for ch in phonemes if ch not in table]
    if unknown:
        shown = " ".join(f"{ch!r}/U+{ord(ch):04X}" for ch in unknown[:12])
        raise ValueError(f"unknown Danish phoneme symbols: {shown}")
    ids = [0]
    ids.extend(table[ch] for ch in phonemes[:510])
    ids.append(0)
    return ids
