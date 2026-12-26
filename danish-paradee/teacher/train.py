"""Launch StyleTTS2 Danish teacher stages. Does not start a second GPU job."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STYLE = ROOT / "teacher" / "StyleTTS2"
CONFIG = ROOT / "configs" / "config_danish_ft.yml"
PYTHON = ROOT / ".venv-train" / "Scripts" / "python.exe"
LOG_DIR = ROOT / "checkpoints" / "teacher"


def gpu_busy() -> bool:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
            text=True,
            encoding="utf-8",
        )
    except Exception:
        return False
    pids = [line.strip() for line in out.splitlines() if line.strip() and line.strip() != "[N/A]"]
    return bool(pids)


def run_stage(stage: str) -> int:
    script = "train_first.py" if stage == "first" else "train_second.py"
    if gpu_busy() and os.environ.get("DANISH_TEACHER_FORCE") != "1":
        print("GPU already has a compute process. Refusing to start another teacher stage.")
        return 2
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["HF_HOME"] = str(ROOT / "data" / "hf-cache")
    cmd = [str(PYTHON), script, "--config_path", str(CONFIG)]
    print(" ".join(cmd), flush=True)
    return subprocess.call(cmd, cwd=str(STYLE), env=env)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["first", "second"], required=True)
    args = parser.parse_args()
    if args.stage == "second" and not (LOG_DIR / "first_stage.pth").exists():
        raise SystemExit(f"missing {LOG_DIR / 'first_stage.pth'}")
    raise SystemExit(run_stage(args.stage))


if __name__ == "__main__":
    main()
