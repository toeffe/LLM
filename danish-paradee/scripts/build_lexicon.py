"""Build a Danish word lexicon from eSpeak labels."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "frontend"))

from danish_g2p import espeak_bin  # noqa: E402
from danish_normalizer import normalize  # noqa: E402
from danish_vocab import map_espeak  # noqa: E402

WORD_RE = re.compile(r"[^\W\d_]+(?:['-][^\W\d_]+)*|\d+", re.UNICODE)


def espeak_lines(lines: list[str]) -> list[str]:
    proc = subprocess.run(
        [str(espeak_bin()), "-q", "--ipa", "-v", "da"],
        input="\n".join(lines) + "\n",
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    out = [ln.strip() for ln in proc.stdout.splitlines()]
    if len(out) != len(lines):
        # eSpeak may wrap long lines; fall back to one call per item.
        from danish_g2p import espeak_ipa

        return [espeak_ipa(x) for x in lines]
    return out


def collect_words() -> list[str]:
    words = set()
    man = ROOT / "data" / "manifests"
    for name in ("train.jsonl", "validation.jsonl", "test.jsonl"):
        path = man / name
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            text = json.loads(line)["text"]
            for tok in WORD_RE.findall(normalize(text)):
                words.add(tok.lower())
    corpus_path = ROOT / "data" / "frontend" / "test_corpus.json"
    if corpus_path.exists():
        corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
        for group in corpus.values():
            for item in group:
                for tok in WORD_RE.findall(normalize(item)):
                    words.add(tok.lower())
    return sorted(words)


def main() -> None:
    words = collect_words()
    print(f"unique words {len(words)}", flush=True)
    lexicon = {}
    batch = 200
    for i in range(0, len(words), batch):
        chunk = words[i : i + batch]
        ipas = espeak_lines(chunk)
        for word, ipa in zip(chunk, ipas):
            lexicon[word] = map_espeak(ipa)
        print(f"lexicon {min(i + batch, len(words))}/{len(words)}", flush=True)
    out = ROOT / "data" / "g2p" / "lexicon.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(lexicon, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out} entries={len(lexicon)}")


if __name__ == "__main__":
    main()
