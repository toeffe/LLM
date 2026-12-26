"""Create a Paradee student work tree that reads Danish teacher shards."""

from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "upstream" / "paradee" / "training" / "scripts"
DST = ROOT / "student" / "scripts"
WORK = ROOT / "student"


COMMON = '''"""Danish teacher loader for Paradee student evaluation."""
import sys
from pathlib import Path
import numpy as np, torch, torchaudio
from torch.nn.utils import remove_weight_norm
from torch.nn.utils.parametrize import is_parametrized, remove_parametrizations

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "teacher"))
from architecture import load_teacher as load_danish, voice_style

SENTS = [
 "Hej, hvordan har du det i dag?",
 "Rødgrød med fløde er svært at sige.",
 "Hunden løb hen til manden.",
]

class _Pipe:
    def __init__(self, pack):
        self.pack = pack
    def load_voice(self, _name=None):
        return self.pack

def load_teacher(device="cpu", voice="df_mic", fuse=True):
    model = load_danish(ROOT / "data" / "teacher" / "weights" / "kokoro_danish.pth", device=device)
    pack = torch.load(ROOT / "data" / "teacher" / "weights" / "df_mic.pt", map_location="cpu", weights_only=True)
    items = []
    if fuse:
        for _, m in model.named_modules():
            try: remove_weight_norm(m)
            except Exception: pass
            if is_parametrized(m, "weight"):
                try: remove_parametrizations(m, "weight", leave_parametrized=True)
                except Exception: pass
    return _Pipe(pack), model, items

_mel = torchaudio.transforms.MelSpectrogram(24000, n_fft=1024, hop_length=256, n_mels=80)
def logmel(x): return torch.log(_mel(x).clamp_min(1e-5))

def dtw_l1(a, b):
    a, b = a.T.numpy(), b.T.numpy()
    C = np.abs(a[:, None, :] - b[None, :, :]).mean(-1)
    n, m = C.shape; D = np.full((n + 1, m + 1), np.inf); D[0, 0] = 0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = C[i - 1, j - 1] + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    i, j, path = n, m, 0
    while i > 0 and j > 0:
        path += 1; k = np.argmin([D[i - 1, j - 1], D[i - 1, j], D[i, j - 1]])
        i, j = (i - 1, j - 1) if k == 0 else (i - 1, j) if k == 1 else (i, j - 1)
    return D[n, m] / path

def rmsnorm(x): return x / x.pow(2).mean().sqrt().clamp_min(1e-8)

def compare(refs, outs):
    raw, dtw, ld = [], [], []
    for r, o in zip(refs, outs):
        if torch.isnan(o).any(): return float("nan"), float("nan"), float("nan")
        r, o = rmsnorm(r), rmsnorm(o)
        k = min(len(r), len(o)); lr, lo = logmel(r), logmel(o)
        raw.append((lr[:, :k // 256 + 1] - lo[:, :k // 256 + 1]).abs().mean().item())
        dtw.append(dtw_l1(lr, lo)); ld.append(abs(len(o) - len(r)) / 24)
    return float(np.mean(raw)), float(np.mean(dtw)), float(np.mean(ld))

def fq(w, bits, group=None):
    if w.dim() < 2: return w
    qmax = 2 ** (bits - 1) - 1
    flat = w.reshape(w.shape[0], -1)
    if group:
        pad = (-flat.shape[1]) % group
        g = torch.nn.functional.pad(flat, (0, pad)).reshape(flat.shape[0], -1, group)
        s = g.abs().amax(2, keepdim=True).clamp_min(1e-8) / qmax
        out = (torch.round(g / s).clamp(-qmax, qmax) * s).reshape(flat.shape[0], -1)[:, :flat.shape[1]]
    else:
        s = flat.abs().amax(1, keepdim=True).clamp_min(1e-8) / qmax
        out = torch.round(flat / s).clamp(-qmax, qmax) * s
    return out.reshape(w.shape)

def cpu_source_stft(decoder):
    return decoder
'''


def _patch_kokoro_import(path: Path, marker: str, import_line: str) -> None:
    text = path.read_text(encoding="utf-8")
    if marker in text:
        return
    needle = import_line
    if needle not in text:
        raise SystemExit(f"{path.name} is missing {needle}")
    insert = (
        "import sys, types\n"
        "from pathlib import Path\n"
        f"_KOKORO = Path(__file__).resolve().parents[2] / \"upstream\" / \"kikiri-tts\" / \"kokoro\" / \"kokoro\"\n"
        f"if \"kokoro\" not in sys.modules or not hasattr(sys.modules[\"kokoro\"], \"{marker}\"):\n"
        "    _pkg = types.ModuleType(\"kokoro\")\n"
        "    _pkg.__path__ = [str(_KOKORO)]\n"
        "    sys.modules[\"kokoro\"] = _pkg\n"
    )
    path.write_text(text.replace(needle, insert + needle, 1), encoding="utf-8")


def main() -> None:
    DST.mkdir(parents=True, exist_ok=True)
    for path in SRC.glob("*.py"):
        shutil.copy2(path, DST / path.name)
    (DST / "common.py").write_text(COMMON, encoding="utf-8")
    _patch_kokoro_import(DST / "student.py", "modules", "from kokoro.modules import CustomAlbert, ProsodyPredictor, TextEncoder")
    _patch_kokoro_import(DST / "student_decoder.py", "istftnet", "from kokoro.istftnet import Decoder, AdainResBlk1d, Generator, SourceModuleHnNSF, SineGen")
    data = WORK / "data" / "teacher"
    data.mkdir(parents=True, exist_ok=True)
    src_shards = ROOT / "data" / "distill"
    for shard in sorted(src_shards.glob("shard_*.pt")):
        target = data / shard.name
        if target.exists() or target.is_symlink():
            continue
        try:
            target.hardlink_to(shard)
        except OSError:
            shutil.copy2(shard, target)
    print(f"student workdir ready at {WORK}")


if __name__ == "__main__":
    main()
