"""Verify Danish teacher dumps match the Paradee intermediate schema."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "teacher"))

from architecture import load_teacher  # noqa: E402
from export_targets import dump_one  # noqa: E402

REQUIRED = ("ids", "dur", "pred_dur", "t_en", "F0", "N", "audio")


def main() -> None:
    model_path = ROOT / "data" / "teacher" / "weights" / "kokoro_danish_ep1.pth"
    voice_path = ROOT / "data" / "teacher" / "weights" / "df_mic_ep1_stage1.pt"
    model = load_teacher(model_path, device="cpu")
    voice = torch.load(voice_path, map_location="cpu", weights_only=True)
    item = json.loads((ROOT / "data" / "eval" / "danish_eval.json").read_text(encoding="utf-8"))["sentences"][0]
    row = dump_one(model, voice, item["phonemes"])
    missing = [key for key in REQUIRED if key not in row]
    if missing:
        raise SystemExit(f"missing {missing}")
    report = {
        "ids": list(row["ids"].shape),
        "dur": list(row["dur"].shape),
        "pred_dur": list(row["pred_dur"].shape),
        "t_en": list(row["t_en"].shape),
        "F0": list(row["F0"].shape),
        "N": list(row["N"].shape),
        "audio": int(row["audio"].numel()),
        "t_en_dim": int(row["t_en"].shape[0]),
        "seconds": float(row["audio"].numel()) / 24000,
    }
    if report["t_en_dim"] != 512:
        raise SystemExit(f"t_en is not 512-d: {report}")
    if int(row["pred_dur"].sum()) * 600 != report["audio"] and abs(int(row["pred_dur"].sum()) * 600 - report["audio"]) > 600:
        print("warn duration/audio mismatch", report, int(row["pred_dur"].sum()))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
