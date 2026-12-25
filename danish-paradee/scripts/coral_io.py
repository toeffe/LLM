"""Pinned CoRal TTS access. datasets 5 needs torchcodec for Audio(); decode locally."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path

import numpy as np
import soundfile as sf
from datasets import Audio, load_dataset

ROOT = Path(__file__).resolve().parents[1]
PINS = json.loads((ROOT / "configs" / "pins.json").read_text(encoding="utf-8"))
CACHE = ROOT / "data" / "hf-cache"


def set_hf_cache() -> None:
    os.environ.setdefault("HF_HOME", str(CACHE))
    os.environ.setdefault("HF_DATASETS_CACHE", str(CACHE / "datasets"))
    CACHE.mkdir(parents=True, exist_ok=True)


def load_coral():
    set_hf_cache()
    ds = load_dataset(
        PINS["coral_tts"]["repo"],
        split="train",
        revision=PINS["coral_tts"]["revision"],
    )
    return ds.cast_column("audio", Audio(decode=False))


def decode_audio(audio_field: dict) -> dict:
    raw = audio_field.get("bytes")
    path = audio_field.get("path")
    if raw:
        array, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
    elif path:
        array, sr = sf.read(path, dtype="float32", always_2d=False)
    else:
        raise ValueError("audio field has neither bytes nor path")
    array = np.asarray(array, dtype=np.float32)
    if array.ndim > 1:
        array = array.mean(axis=-1)
    return {
        "array": array,
        "sampling_rate": int(sr),
        "path": path,
        "channels": 1 if np.asarray(array).ndim == 1 else int(np.asarray(array).shape[-1]),
    }
