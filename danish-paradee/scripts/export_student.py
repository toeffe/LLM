"""Export Danish Paradee student checkpoints with the upstream v1.2/v1.3 graph."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "student"
PYTHON = ROOT / ".venv-train" / "Scripts" / "python.exe"
OUT = ROOT / "models" / "danish-paradee"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--decoder", required=True, help="decoder or vhead checkpoint")
    parser.add_argument("--text", default=str(WORK / "checkpoints" / "text_s+mlp" / "last.pt"))
    parser.add_argument("--exporter", default="export_paradee_v1_2.py")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(PYTHON),
        str(WORK / "scripts" / args.exporter),
        args.decoder,
        "--text",
        args.text,
        "--config",
        str(ROOT / "configs" / "danish_vocab.json"),
        "--voices",
        "da_mic",
        "--out",
        str(WORK / "models" / "export"),
    ]
    print(" ".join(cmd), flush=True)
    subprocess.check_call(cmd, cwd=str(WORK))
    exported = WORK / "models" / "export"
    mapping = {
        "paradee.onnx": "paradee_da_fp32.onnx",
        "paradee_int8.onnx": "paradee_da_int8.onnx",
    }
    for src_name, dst_name in mapping.items():
        src = exported / src_name
        if src.exists():
            shutil.copy2(src, OUT / dst_name)
    vocab = json.loads((ROOT / "configs" / "danish_vocab.json").read_text(encoding="utf-8"))
    config = {
        "model_type": "paradee-da",
        "version": "1.3-da",
        "sample_rate": 24000,
        "n_token": 178,
        "max_phonemes": 510,
        "voices": ["da_mic"],
        "vocab": vocab["vocab"],
    }
    (OUT / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    shutil.copy2(ROOT / "configs" / "danish_vocab.json", OUT / "danish_vocab.json")
    print(f"exported artifacts in {OUT}")


if __name__ == "__main__":
    main()
