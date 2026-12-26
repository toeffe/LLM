"""Load a Kokoro-compatible Danish teacher without silent phoneme drops."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
KOKORO_ROOT = ROOT / "upstream" / "kikiri-tts" / "kokoro"
CONFIG_PATH = ROOT / "configs" / "kokoro_danish_config.json"
VOCAB_PATH = ROOT / "configs" / "danish_vocab.json"

def _ensure_kokoro_package() -> None:
    """Import Kokoro model code without the package __init__ (it pulls misaki)."""
    if "kokoro" in sys.modules and getattr(sys.modules["kokoro"], "model", None) is not None:
        return
    import types

    pkg_dir = KOKORO_ROOT / "kokoro"
    pkg = types.ModuleType("kokoro")
    pkg.__path__ = [str(pkg_dir)]
    pkg.__package__ = "kokoro"
    sys.modules["kokoro"] = pkg
    if str(KOKORO_ROOT) not in sys.path:
        sys.path.insert(0, str(KOKORO_ROOT))


def load_vocab() -> dict[str, int]:
    data = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
    return {str(k): int(v) for k, v in data["vocab"].items()}


def phonemes_to_ids(phonemes: str, vocab: dict[str, int] | None = None) -> list[int]:
    table = vocab if vocab is not None else load_vocab()
    unknown = [ch for ch in phonemes if ch not in table]
    if unknown:
        shown = " ".join(f"{ch!r}/U+{ord(ch):04X}" for ch in unknown[:12])
        raise ValueError(f"teacher phonemes contain unknown symbols: {shown}")
    ids = [0]
    ids.extend(table[ch] for ch in phonemes[:510])
    ids.append(0)
    return ids


def load_teacher(model_path: str | Path, device: str = "cpu"):
    _ensure_kokoro_package()
    from kokoro.model import KModel

    model_path = Path(model_path)
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(CONFIG_PATH)
    if not model_path.exists():
        raise FileNotFoundError(model_path)
    model = KModel(repo_id="hexgrad/Kokoro-82M", config=str(CONFIG_PATH), model=str(model_path))
    raw = torch.load(model_path, map_location="cpu", weights_only=True)
    probe_key = "bert_encoder"
    probe_name = "module.weight" if "module.weight" in raw[probe_key] else "weight"
    expected = raw[probe_key][probe_name]
    loaded = model.bert_encoder.weight.detach().cpu()
    if not torch.allclose(loaded, expected.cpu(), atol=1e-5):
        raise RuntimeError("teacher weights did not load into KModel")
    model = model.to(device).eval()
    vocab = load_vocab()
    if dict(model.vocab) != vocab:
        missing = sorted(set(vocab) - set(model.vocab))
        extra = sorted(set(model.vocab) - set(vocab))
        raise RuntimeError(f"teacher vocab mismatch missing={missing} extra={extra}")
    return model


def voice_style(voicepack: torch.Tensor, phoneme_count: int) -> torch.Tensor:
    if voicepack.ndim != 3 or voicepack.shape[-1] != 256:
        raise ValueError(f"voicepack must be [510,1,256], got {tuple(voicepack.shape)}")
    index = max(0, min(int(phoneme_count) - 1, voicepack.shape[0] - 1))
    return voicepack[index]
