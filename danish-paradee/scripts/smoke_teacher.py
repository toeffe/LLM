"""CPU smoke test for Danish teacher synthesis."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "teacher"))

from architecture import load_teacher  # noqa: E402
from inference import synthesize  # noqa: E402


def stage1_voicepack(src: Path, dst: Path) -> torch.Tensor:
    pack = torch.load(src, map_location="cpu", weights_only=True)
    acoustic = pack[0, 0, :128]
    fixed = torch.cat([acoustic, acoustic]).view(1, 1, 256).expand(510, 1, 256).clone()
    torch.save(fixed, dst)
    return fixed


def main() -> None:
    model_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "teacher" / "weights" / "kokoro_danish_ep1.pth"
    voice_src = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "data" / "teacher" / "weights" / "df_mic_ep1.pt"
    voice_dst = ROOT / "data" / "teacher" / "weights" / "df_mic_ep1_stage1.pt"
    out = ROOT / "data" / "listen" / "teacher_ep1"
    out.mkdir(parents=True, exist_ok=True)
    voice = stage1_voicepack(voice_src, voice_dst)
    model = load_teacher(model_path, device="cpu")
    sentences = json.loads((ROOT / "data" / "eval" / "danish_eval.json").read_text(encoding="utf-8"))["sentences"][:3]
    for i, item in enumerate(sentences, 1):
        audio = synthesize(model, voice, item["phonemes"])
        sf.write(out / f"{i:02d}.wav", audio, 24000)
        rms = float(np.sqrt(np.mean(np.square(audio))))
        peak = float(np.max(np.abs(audio)))
        print(f"{i} {len(audio)/24000:.2f}s rms={rms:.4f} peak={peak:.3f} {item['text']}")
    print("ok")


if __name__ == "__main__":
    main()
