"""Danish teacher inference from runtime G2P phonemes."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "frontend"))
sys.path.insert(0, str(ROOT / "teacher"))

from architecture import load_teacher, phonemes_to_ids, voice_style  # noqa: E402
from runtime_g2p import RuntimeG2P  # noqa: E402

DEFAULT_MODEL = ROOT / "data" / "teacher" / "weights" / "kokoro_danish.pth"
DEFAULT_VOICE = ROOT / "data" / "teacher" / "weights" / "df_mic.pt"


@torch.no_grad()
def synthesize(model, voicepack: torch.Tensor, phonemes: str, speed: float = 1.0) -> np.ndarray:
    ids = phonemes_to_ids(phonemes)
    if len(ids) > model.context_length:
        raise ValueError(f"phoneme sequence too long: {len(ids)}")
    ref = voice_style(voicepack, len(phonemes)).to(model.device)
    input_ids = torch.LongTensor([ids]).to(model.device)
    audio, _ = model.forward_with_tokens(input_ids, ref, speed)
    return audio.squeeze().detach().cpu().numpy()


def load_bundle(model_path: Path, voice_path: Path, device: str):
    model = load_teacher(model_path, device=device)
    voice = torch.load(voice_path, map_location="cpu", weights_only=True)
    return model, voice, RuntimeG2P()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--voice", default=str(DEFAULT_VOICE))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--eval", default=str(ROOT / "data" / "eval" / "danish_eval.json"))
    parser.add_argument("--out", default=str(ROOT / "data" / "listen" / "teacher"))
    parser.add_argument("--limit", type=int, default=200)
    args = parser.parse_args()

    payload = json.loads(Path(args.eval).read_text(encoding="utf-8"))
    sentences = payload["sentences"][: args.limit]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model, voice, g2p = load_bundle(Path(args.model), Path(args.voice), args.device)
    rows = []
    for i, item in enumerate(sentences, start=1):
        text = item["text"] if isinstance(item, dict) else str(item)
        phonemes = g2p.phonemize(text)
        audio = synthesize(model, voice, phonemes)
        wav = out / f"{i:03d}.wav"
        sf.write(str(wav), audio, 24000)
        rows.append({"index": i, "text": text, "phonemes": phonemes, "wav": str(wav), "seconds": len(audio) / 24000})
        print(f"{i:03d} {len(audio)/24000:.2f}s {text[:70]}", flush=True)
    (out / "index.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {len(rows)} files to {out}")


if __name__ == "__main__":
    main()
