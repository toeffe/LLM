"""Danish G2P. Training uses eSpeak NG. Unknown mapped symbols fail closed."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

from danish_normalizer import normalize
from danish_vocab import encode_ids, load_danish_vocab, map_espeak

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ESPEAK = Path(r"C:\Program Files\eSpeak NG\espeak-ng.exe")
LEXICON_PATH = ROOT / "data" / "g2p" / "lexicon.json"
EXCEPTIONS_PATH = ROOT / "configs" / "danish_exceptions.json"


def espeak_bin() -> Path:
    env = os.environ.get("ESPEAK_NG")
    if env:
        return Path(env)
    return DEFAULT_ESPEAK


def espeak_ipa(text: str, voice: str = "da") -> str:
    proc = subprocess.run(
        [str(espeak_bin()), "-q", "--ipa", "-v", voice, "--", text],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return " ".join(proc.stdout.split())


def load_lexicon() -> dict[str, str]:
    data = {}
    if LEXICON_PATH.exists():
        data.update(json.loads(LEXICON_PATH.read_text(encoding="utf-8")))
    if EXCEPTIONS_PATH.exists():
        data.update(json.loads(EXCEPTIONS_PATH.read_text(encoding="utf-8")))
    return data


def phonemize(text: str, *, backend: str = "espeak") -> str:
    normalized = normalize(text)
    if backend == "espeak":
        mapped = map_espeak(espeak_ipa(normalized))
    elif backend == "lexicon":
        mapped = phonemize_lexicon(normalized)
    else:
        raise ValueError(f"unknown G2P backend {backend}")
    vocab = load_danish_vocab()["vocab"]
    unknown = sorted({ch for ch in mapped if ch not in vocab})
    if unknown:
        shown = " ".join(f"{ch!r}/U+{ord(ch):04X}" for ch in unknown)
        raise ValueError(f"Danish G2P produced symbols outside vocab: {shown} for {text!r} -> {mapped!r}")
    return mapped


def phonemize_lexicon(normalized: str) -> str:
    lexicon = load_lexicon()
    pieces = []
    for raw in normalized.split():
        core = raw.strip(".,!?;:\"“”()[]")
        if not core:
            pieces.append(raw)
            continue
        lead = raw[: raw.find(core)] if core in raw else ""
        trail = raw[raw.find(core) + len(core) :] if core in raw else ""
        ipa = lexicon.get(core.lower())
        if ipa is None:
            ipa = map_espeak(espeak_ipa(core))
        pieces.append(f"{lead}{ipa}{trail}")
    return map_espeak(" ".join(pieces))


def phonemize_ids(text: str) -> list[int]:
    return encode_ids(phonemize(text))
