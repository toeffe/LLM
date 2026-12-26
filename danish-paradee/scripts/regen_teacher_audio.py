"""Regenerate distill waveforms on CPU with fixed per-sentence seeds."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "teacher"))
sys.path.insert(0, str(ROOT / "upstream" / "paradee" / "training" / "scripts"))

from architecture import _ensure_kokoro_package, load_teacher, voice_style  # noqa: E402

_ensure_kokoro_package()
from student import alignment  # noqa: E402


def main() -> None:
    model = load_teacher(ROOT / "data" / "teacher" / "weights" / "kokoro_danish.pth", device="cpu")
    pack = torch.load(ROOT / "data" / "teacher" / "weights" / "df_mic.pt", map_location="cpu", weights_only=True)
    t0 = time.time()
    secs = 0.0
    for path in sorted((ROOT / "data" / "distill").glob("shard_*.pt")):
        rows = torch.load(path, map_location="cpu", weights_only=False)
        if rows and rows[0].get("audio_cpu"):
            print(f"skip {path.name}", flush=True)
            continue
        with torch.no_grad():
            for i, row in enumerate(rows):
                torch.manual_seed(i)
                aln = alignment(row["pred_dur"])
                frames = aln.shape[1]
                asr = row["t_en"].float()[None] @ aln
                ref = voice_style(pack, len(row["ps"]))
                audio = model.decoder(
                    asr,
                    row["F0"][None, : 2 * frames],
                    row["N"][None, : 2 * frames],
                    ref[:, :128],
                ).squeeze()
                row["audio_gpu"] = row["audio"]
                row["audio"] = (audio.clamp(-1, 1) * 32767).short()
                row["audio_cpu"] = True
                secs += len(audio) / 24000
        tmp = path.with_suffix(".pt.tmp")
        torch.save(rows, tmp)
        tmp.replace(path)
        print(f"{path.name} {secs/3600:.2f} h {time.time()-t0:.0f}s", flush=True)
    print("done")


if __name__ == "__main__":
    main()
