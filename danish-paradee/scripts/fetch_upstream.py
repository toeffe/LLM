"""Clone pinned upstream trees. Does not modify their source."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PINS = json.loads((ROOT / "configs" / "pins.json").read_text(encoding="utf-8"))


def run(args: list[str], cwd: Path | None = None) -> None:
    subprocess.check_call(args, cwd=cwd)


def clone_pinned(url: str, dest: Path, commit: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        run(["git", "clone", url, str(dest)])
    run(["git", "fetch", "--all", "--tags"], cwd=dest)
    run(["git", "checkout", commit], cwd=dest)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dest, text=True).strip()
    if head != commit:
        raise SystemExit(f"{dest} is {head}, expected {commit}")
    print(f"pinned {dest.relative_to(ROOT)} @ {head}")


def main() -> None:
    clone_pinned(PINS["paradee"]["repo"], ROOT / "upstream" / "paradee", PINS["paradee"]["commit"])
    clone_pinned(PINS["kikiri_tts"]["repo"], ROOT / "upstream" / "kikiri-tts", PINS["kikiri_tts"]["commit"])


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as err:
        sys.exit(err.returncode)
