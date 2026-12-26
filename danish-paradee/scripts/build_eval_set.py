"""Build the fixed Danish evaluation sentences used by teacher, student, and M8."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "frontend"))

from runtime_g2p import RuntimeG2P  # noqa: E402

OUT = ROOT / "data" / "eval" / "danish_eval.json"

CONVERSATION = [
    "Hej, hvordan har du det i dag?",
    "Jeg har det godt, tak. Hvad med dig?",
    "Kan du hjælpe mig med at finde stationen?",
    "Ja, den ligger lige om hjørnet ved cafeen.",
    "Hvornår kører det næste tog til Aarhus?",
    "Det kører om tyve minutter fra perron tre.",
    "Undskyld, jeg forstod ikke, hvad du sagde.",
    "Jeg gentager det gerne en gang til.",
    "Skal vi mødes i morgen efter arbejde?",
    "Det passer fint, hvis det bliver efter klokken fem.",
    "Jeg ringer, når jeg er på vej.",
    "Husk at tage nøglen med, døren smækker.",
    "Vi ses senere. Pas på dig selv.",
    "Tak for hjælpen. Det var virkelig rart.",
    "Må jeg stille et kort spørgsmål?",
]

LONG = [
    "Selvom det regnede hele formiddagen, gik de alligevel en lang tur langs havnen og talte om den bog, de begge havde læst i weekenden.",
    "Når toget endelig ankom, var perronen fyldt med mennesker, der havde ventet i over en halv time uden at få en forklaring.",
    "Hun forklarede roligt, at mødet var flyttet til torsdag, fordi flere kolleger var syge, og at den nye dagsorden ville komme samme aften.",
    "Hvis du vil forstå historien, skal du læse både indledningen og de sidste kapitler, for ellers mangler du den vigtigste sammenhæng.",
    "Efter forestillingen gik publikum langsomt ud i den kolde aften, mens nogle blev stående og diskuterede, hvad stykket egentlig handlede om.",
]

VOWELS = [
    "Åse spiser et æble og drikker øl.",
    "Rødgrød med fløde er svært at sige.",
    "Hun købte smør, æg og mælk i byen.",
    "Den røde dør står åben ud til gården.",
    "Øjet, øret og hånden hører sammen.",
    "Børnene plukkede bær i den lyse skov.",
    "Søren kørte over broen ved søen.",
    "København ligger ved Øresund.",
]

STOD = [
    "Hunden løb hen til manden.",
    "Hun sagde, at hun ville vente.",
    "Der er stød i ordet hund.",
    "Han fandt en sten på stranden.",
    "Barnet sov, mens huset var stille.",
    "Hun vil hjælpe, hvis hun kan.",
    "Manden tog hatten og gik.",
    "Vandet i åen var koldt.",
]

CLUSTERS = [
    "Snedkeren sagde splat.",
    "Statsministeren talte i radioen.",
    "Fem flade flyttekasser stod i entreen.",
    "Skrædderen strøg skjorten.",
    "Springvandet plaskede i gården.",
    "Hun strikkede en stribet trøje.",
    "Psykologen skrev et brev.",
    "Instrumentet faldt ned fra hylden.",
]

NAMES = [
    "Marie mødte Søren på Nørrebro.",
    "Lars og Åse bor i Odense.",
    "Jens Peter Hansen kommer fra Aalborg.",
    "Tórshavn ligger på Færøerne.",
    "Mette Frederiksen talte på Christiansborg.",
    "Anders Andersen ringede til Hanne Nielsen.",
    "Familien Jensen holder jul i Roskilde.",
    "Ida og Emil rejser til Skagen.",
]

DATES = [
    "Mødet er den 25. december 2026.",
    "Hun blev født den 3. maj 1998.",
    "Vi ses den første januar.",
    "Fristen er den 12. marts.",
    "Det skete den 17. juni 2024.",
    "Påsken falder tidligt i år.",
    "Koncerten er den 8. august.",
    "Regnskabet lukker den 31. december.",
]

TIMES = [
    "Toget kører klokken 14.30.",
    "Butikken åbner kl. 08:05.",
    "Filmen starter kvart over syv.",
    "Vi mødes halv ni i aften.",
    "Vækkeuret ringer klokken seks.",
    "Pausen varer ti minutter.",
    "Forestillingen slutter lidt over ti.",
    "Bussen kommer om fem minutter.",
]

CURRENCY = [
    "Bogen koster 149 kr.",
    "Hun betalte 12,50 kr. for kaffen.",
    "Huslejen er 8.450 kroner om måneden.",
    "Rabatten er 20 procent.",
    "Han vandt 1,2 millioner kroner.",
    "Billetten koster 75 kr. for voksne.",
    "De indsamlede 3.200 kr. til klubben.",
    "Prisen steg med 4,5 procent.",
]

NUMBERS = [
    "Der bor 21 mennesker i huset.",
    "Hun har 7 katte og 2 hunde.",
    "Nummer 100 står øverst på listen.",
    "Året 2026 begynder på en torsdag.",
    "Han løb 42 kilometer.",
    "Der kom 99 breve i dag.",
    "De talte til 1000.",
    "Kun 1 af 11 svarede rigtigt.",
]

LOANWORDS = [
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


def unique(items: list[str]) -> list[str]:
    seen = set()
    out = []
    for item in items:
        text = " ".join(item.split())
        if text and text not in seen:
            seen.add(text)
            out.append(text)
    return out


def extra_from_corpus() -> list[str]:
    corpus = json.loads((ROOT / "data" / "frontend" / "test_corpus.json").read_text(encoding="utf-8"))
    extra = []
    extra.extend(corpus["phonetics"])
    extra.extend(corpus["loanwords"])
    extra.extend(f"{name}." for name in corpus["names"][:40])
    extra.extend(f"Tallet er {value}." for value in corpus["numbers"][:20])
    test_man = ROOT / "data" / "manifests" / "test.jsonl"
    if test_man.exists():
        for line in test_man.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            extra.append(rec["text"])
    return extra


def train_texts() -> set[str]:
    texts = set()
    man = ROOT / "data" / "manifests" / "train.jsonl"
    if man.exists():
        for line in man.read_text(encoding="utf-8").splitlines():
            texts.add(json.loads(line)["text"].strip())
    return texts


def main() -> None:
    buckets = {
        "conversation": CONVERSATION,
        "long": LONG,
        "vowels": VOWELS,
        "stod": STOD,
        "clusters": CLUSTERS,
        "names": NAMES,
        "dates": DATES,
        "times": TIMES,
        "currency": CURRENCY,
        "numbers": NUMBERS,
        "loanwords": LOANWORDS,
    }
    sentences = []
    for kind, items in buckets.items():
        for text in unique(items):
            sentences.append({"text": text, "kind": kind})
    trained = train_texts()
    for text in unique(extra_from_corpus()):
        if len(sentences) >= 240:
            break
        if text.strip() in trained:
            continue
        sentences.append({"text": text, "kind": "heldout"})
    g2p = RuntimeG2P()
    kept = []
    skipped = []
    for item in unique_items(sentences):
        try:
            item["phonemes"] = g2p.phonemize(item["text"])
        except Exception as exc:  # noqa: BLE001
            skipped.append({"text": item["text"], "error": str(exc)})
            continue
        if not item["phonemes"] or len(item["phonemes"]) > 400:
            skipped.append({"text": item["text"], "error": "length"})
            continue
        kept.append(item)
    if len(kept) < 200:
        raise SystemExit(f"eval set too small: {len(kept)}")
    payload = {
        "count": len(kept),
        "skipped": skipped[:20],
        "sentences": kept,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {OUT} kept={len(kept)} skipped={len(skipped)}")


def unique_items(items: list[dict]) -> list[dict]:
    seen = set()
    out = []
    for item in items:
        text = item["text"].strip()
        if text in seen:
            continue
        seen.add(text)
        item["text"] = text
        out.append(item)
    return out


if __name__ == "__main__":
    main()
