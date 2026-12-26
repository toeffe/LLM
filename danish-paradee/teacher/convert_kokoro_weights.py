"""Convert Kokoro-82M weights into a StyleTTS2 fine-tune checkpoint."""

from __future__ import annotations

from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "teacher" / "weights" / "kokoro-v1_0.pth"
DST = ROOT / "data" / "teacher" / "weights" / "kokoro_base.pth"


def strip_prefix(state_dict):
    return {k.replace("module.", ""): v for k, v in state_dict.items()}


def main() -> None:
    raw = torch.load(SRC, map_location="cpu", weights_only=False)
    net = {
        "bert": strip_prefix(raw["bert"]),
        "bert_encoder": strip_prefix(raw["bert_encoder"]),
        "predictor": strip_prefix(raw["predictor"]),
        "text_encoder": strip_prefix(raw["text_encoder"]),
        "decoder": strip_prefix(raw["decoder"]),
    }
    DST.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"net": net}, DST)
    print(f"wrote {DST} keys={list(net)}")


if __name__ == "__main__":
    main()
