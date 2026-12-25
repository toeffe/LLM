"""Write StyleTTS2 file lists for the Danish Kokoro teacher."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "frontend"))

from danish_g2p import phonemize as espeak_phonemize  # noqa: E402
from danish_vocab import load_danish_vocab  # noqa: E402
from runtime_g2p import RuntimeG2P  # noqa: E402

OUT = ROOT / "data" / "teacher"


def convert(split: str, dest: Path, g2p: RuntimeG2P) -> dict:
    vocab = load_danish_vocab()["vocab"]
    rows = []
    skipped = []
    man = ROOT / "data" / "manifests" / f"{split}.jsonl"
    for line in man.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        try:
            ps = g2p.phonemize(rec["text"])
        except Exception as exc:  # noqa: BLE001
            skipped.append({"text": rec["text"], "error": str(exc)})
            continue
        if any(ch not in vocab for ch in ps):
            skipped.append({"text": rec["text"], "error": "unknown_symbol", "ps": ps})
            continue
        if not ps or len(ps) > 510:
            skipped.append({"text": rec["text"], "error": "length", "ps": ps})
            continue
        wav = rec["audio"].replace("\\", "/")
        rows.append(f"{wav}|{ps}|mic")
    dest.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return {"split": split, "kept": len(rows), "skipped": len(skipped), "skip_examples": skipped[:20]}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    g2p = RuntimeG2P()
    report = {
        "backend": "runtime-lexicon-onnx",
        "espeak_reference": espeak_phonemize("Hej"),
        "train": convert("train", OUT / "train_list.txt", g2p),
        "validation": convert("validation", OUT / "val_list.txt", g2p),
        "test": convert("test", OUT / "test_list.txt", g2p),
    }
    ood = [
        "Hej, jeg hedder Mette.",
        "Rødgrød med fløde er svært at sige.",
        "Toget kører klokken fjorten tredive.",
        "Hun hjælper børnene med lektierne.",
    ]
    (OUT / "OOD_texts.txt").write_text("\n".join(g2p.phonemize(t) for t in ood) + "\n", encoding="utf-8")
    (ROOT / "data" / "reports" / "teacher_lists.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: ({"kept": v["kept"], "skipped": v["skipped"]} if isinstance(v, dict) and "kept" in v else v) for k, v in report.items()}, indent=2))


if __name__ == "__main__":
    main()
