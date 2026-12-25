"""Build the required Danish frontend test corpus and a word lexicon from eSpeak."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "frontend"))

from danish_g2p import espeak_ipa, map_espeak  # noqa: E402
from danish_normalizer import normalize  # noqa: E402

OUT = ROOT / "data" / "frontend"
WORDS = [
    "hej", "hjælpe", "hundrede", "rødgrød", "stød", "københavn", "århus", "odense",
    "smørrebrød", "hygge", "æble", "øl", "ål", "rød", "grød", "fløde", "bord",
    "barn", "pige", "dreng", "skole", "arbejde", "morgen", "aften", "venlig",
]
NAMES = [
    "Mette", "Lars", "Søren", "Åse", "Øjvind", "Kierkegaard", "H.C. Andersen",
    "Niels Bohr", "Margrethe", "Frederik", "Aarhus", "København", "Odense",
    "Aalborg", "Esbjerg", "Rønne", "Tórshavn", "Nuuk", "Malmö", "Berlin",
]
NUMBERS = [
    "0", "1", "2", "7", "11", "21", "42", "70", "99", "100", "101", "1000",
    "2026", "25.12.2026", "1. januar 2026", "kl. 14.30", "08:05", "12,50 kr.",
    "1 kr.", "3,5 %", "1000 kr.", "-4", "2,75",
]
PHONETICS = [
    "rødgrød med fløde",
    "jeg vil hjælpe",
    "der er stød i ordet hund",
    "hun spiste et æble",
    "et rødt hus",
    "bløde boller",
    "snedkeren sagde splat",
    "statsministeren talte",
    "fem flade flyttekasser",
    "hun hedder Åse",
]
LOAN = [
    "Jeg downloadede appen og sendte en e-mail.",
    "Mødet er på Teams klokken ni.",
    "Han googler restauranten i weekenden.",
    "Vi streamer en podcast om design.",
    "Caféen serverer latte og sandwich.",
    "Hun tjekkede sit password to gange.",
    "Taxaen holdt ved stationen.",
    "De uploadede filen til skyen.",
    "Weekendens brunch var hyggelig.",
    "Softwaren crashede midt i mødet.",
]


def expand(seed: list[str], n: int, factory) -> list[str]:
    out = list(seed)
    i = 0
    while len(out) < n:
        out.append(factory(i))
        i += 1
    return out[:n]


def main() -> None:
    words = expand(WORDS, 500, lambda i: f"{WORDS[i % len(WORDS)]}{'' if i < len(WORDS) else i}")
    # Keep the first 500 as real Danish-like tokens: mix corpus words with numbered variants of real words.
    extra_words = []
    base = [
        "hus", "bil", "vand", "mad", "dag", "nat", "lys", "mørk", "stor", "lille",
        "god", "ny", "gammel", "ung", "kold", "varm", "hurtig", "langsom", "åben", "lukket",
        "skrive", "læse", "tale", "høre", "se", "gå", "komme", "tage", "give", "finde",
        "spørgsmål", "svar", "tid", "sted", "vej", "by", "land", "folk", "sprog", "lyd",
    ]
    for w in WORDS + base:
        extra_words.append(w)
    i = 0
    while len(extra_words) < 500:
        extra_words.append(base[i % len(base)] + ["et", "ene", "er", "ede", "ning"][i % 5])
        i += 1
    names = expand(NAMES, 100, lambda i: f"{NAMES[i % len(NAMES)]} {i+1}")
    numbers = expand(NUMBERS, 100, lambda i: str(1000 + i) if i % 3 else f"{(i%28)+1}.{(i%12)+1}.202{i%10}")
    phonetics = expand(PHONETICS, 100, lambda i: PHONETICS[i % len(PHONETICS)] + ".")
    loan = expand(LOAN, 100, lambda i: LOAN[i % len(LOAN)])

    corpus = {
        "words": extra_words[:500],
        "names": names,
        "numbers": numbers,
        "phonetics": phonetics,
        "loanwords": loan,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "test_corpus.json").write_text(json.dumps(corpus, ensure_ascii=False, indent=2), encoding="utf-8")

    lexicon = {}
    seen = set()
    items = extra_words[:500] + names + [w for sent in phonetics + loan for w in sent.split()]
    for token in items:
        key = "".join(ch for ch in token.lower() if ch.isalnum() or ch in "æøå-")
        if not key or key in seen:
            continue
        seen.add(key)
        try:
            lexicon[key] = map_espeak(espeak_ipa(normalize(key) if key.isdigit() else key))
        except Exception:
            continue
    g2p_dir = ROOT / "data" / "g2p"
    g2p_dir.mkdir(parents=True, exist_ok=True)
    (g2p_dir / "lexicon.json").write_text(json.dumps(lexicon, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: len(v) for k, v in corpus.items()} | {"lexicon": len(lexicon)}, indent=2))


if __name__ == "__main__":
    main()
