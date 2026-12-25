"""Write the Danish vocab after the eSpeak inventory."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "frontend"))

from danish_vocab import ESPEAK_MAP, extend_vocab  # noqa: E402


def main() -> None:
    inventory = json.loads((ROOT / "data" / "reports" / "espeak_inventory.json").read_text(encoding="utf-8"))
    extra = list(inventory["unknown_mapped_chars"])
    payload = extend_vocab(extra)
    payload["espeak_map"] = dict(ESPEAK_MAP)
    payload["strip_patterns"] = [r"\([a-z]{2}\)"]
    payload["notes"] = {
        "stod": "eSpeak ASCII '?' is stød and maps to U+0294. Paradee id 6 remains punctuation '?'.",
        "hyphen": "eSpeak Danish uses '-' inside forms such as dˈaj-ən. The hyphen is a vocab symbol, not deleted.",
        "combining": "U+032F and U+0329 are kept as separate tokens.",
        "language_tags": "eSpeak '(en)' / '(da)' tags are stripped before tokenization.",
    }
    (ROOT / "configs" / "danish_vocab.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"added_symbols": payload["added_symbols"], "n_token": payload["n_token"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
