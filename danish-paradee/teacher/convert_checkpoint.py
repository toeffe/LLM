"""Convert a StyleTTS2 Danish checkpoint into Kokoro KModel weights."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
KEYS = ("bert", "bert_encoder", "predictor", "decoder", "text_encoder")


def with_module_prefix(state_dict: dict) -> dict:
    """KModel first tries a raw load, then strips a 7-char 'module.' prefix."""
    out = {}
    for key, value in state_dict.items():
        name = key if key.startswith("module.") else f"module.{key}"
        out[name] = value
    return out


def convert(src: Path, dst: Path) -> None:
    raw = torch.load(src, map_location="cpu", weights_only=False)
    net = raw["net"] if isinstance(raw, dict) and "net" in raw else raw
    packed = {}
    for key in KEYS:
        if key not in net:
            raise KeyError(f"{src} missing {key}")
        packed[key] = with_module_prefix(net[key])
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(packed, dst)
    print(f"wrote {dst} keys={list(packed)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True)
    parser.add_argument("--dst", default=str(ROOT / "data" / "teacher" / "weights" / "kokoro_danish.pth"))
    args = parser.parse_args()
    convert(Path(args.src), Path(args.dst))


if __name__ == "__main__":
    main()
