"""Check Python frontend outputs and dump a JSON fixture for the JS parity test."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "frontend"))

from danish_normalizer import normalize  # noqa: E402
from runtime_g2p import RuntimeG2P  # noqa: E402

CORPUS = ROOT / "data" / "frontend" / "test_corpus.json"
OUT = ROOT / "data" / "frontend" / "python_ids.json"


def main() -> None:
    corpus = json.loads(CORPUS.read_text(encoding="utf-8"))
    g2p = RuntimeG2P()
    rows = []
    failures = []
    for group, items in corpus.items():
        for text in items:
            try:
                rec = {
                    "group": group,
                    "text": text,
                    "normalized": normalize(text),
                    "phonemes": g2p.phonemize(text),
                    "ids": g2p.ids(text),
                }
                rows.append(rec)
            except Exception as exc:  # noqa: BLE001
                failures.append({"group": group, "text": text, "error": str(exc)})
    OUT.write_text(json.dumps({"rows": rows, "failures": failures}, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"ok": len(rows), "failures": len(failures), "failure_examples": failures[:8]}, ensure_ascii=False, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
