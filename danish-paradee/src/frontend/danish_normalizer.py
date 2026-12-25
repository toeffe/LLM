"""Danish text normalizer for TTS. Keeps æ ø å. Expands numbers, dates, times, currency."""

from __future__ import annotations

import re
import unicodedata

ONES = [
    "nul", "en", "to", "tre", "fire", "fem", "seks", "syv", "otte", "ni",
    "ti", "elleve", "tolv", "tretten", "fjorten", "femten", "seksten",
    "sytten", "atten", "nitten",
]
TENS = ["", "", "tyve", "tredive", "fyrre", "halvtreds", "tres", "halvfjerds", "firs", "halvfems"]
ORDINAL_ONES = {
    1: "første", 2: "anden", 3: "tredje", 4: "fjerde", 5: "femte", 6: "sjette",
    7: "syvende", 8: "ottende", 9: "niende", 10: "tiende", 11: "ellevte", 12: "tolvte",
}
MONTHS = {
    1: "januar", 2: "februar", 3: "marts", 4: "april", 5: "maj", 6: "juni",
    7: "juli", 8: "august", 9: "september", 10: "oktober", 11: "november", 12: "december",
}
ABBREV = {
    "fx": "for eksempel",
    "f.eks.": "for eksempel",
    "f.eks": "for eksempel",
    "osv.": "og så videre",
    "osv": "og så videre",
    "m.v.": "med videre",
    "mv.": "med videre",
    "dvs.": "det vil sige",
    "bl.a.": "blandt andet",
    "ca.": "cirka",
    "kr.": "kroner",
    "nr.": "nummer",
    "kl.": "klokken",
    "mio.": "millioner",
    "mia.": "milliarder",
    "pct.": "procent",
    "dr.": "doktor",
    "hr.": "hr",
    "fr.": "fru",
}


def _under_100(n: int) -> str:
    if n < 20:
        return ONES[n]
    tens, ones = divmod(n, 10)
    if ones == 0:
        return TENS[tens]
    return f"{ONES[ones]}og{TENS[tens]}"


def cardinal(n: int) -> str:
    if n < 0:
        return "minus " + cardinal(-n)
    if n < 100:
        return _under_100(n)
    if n < 1000:
        hundreds, rest = divmod(n, 100)
        head = "et hundrede" if hundreds == 1 else f"{ONES[hundreds]} hundrede"
        return head if rest == 0 else f"{head} og {_under_100(rest)}"
    if n < 1_000_000:
        thousands, rest = divmod(n, 1000)
        head = "et tusind" if thousands == 1 else f"{cardinal(thousands)} tusind"
        return head if rest == 0 else f"{head} {cardinal(rest)}"
    if n < 1_000_000_000:
        millions, rest = divmod(n, 1_000_000)
        head = "en million" if millions == 1 else f"{cardinal(millions)} millioner"
        return head if rest == 0 else f"{head} {cardinal(rest)}"
    return " ".join(ONES[int(d)] if d.isdigit() else d for d in str(n))


def ordinal(n: int) -> str:
    special = {
        1: "første", 2: "anden", 3: "tredje", 4: "fjerde", 5: "femte", 6: "sjette",
        7: "syvende", 8: "ottende", 9: "niende", 10: "tiende", 11: "ellevte", 12: "tolvte",
        13: "trettende", 14: "fjortende", 15: "femtende", 16: "sekstende", 17: "syttende",
        18: "attende", 19: "nittende", 20: "tyvende", 30: "tredivte", 40: "fyrrende",
        50: "halvtredsende", 60: "tresindstyvende", 70: "halvfjerdsindstyvende",
        80: "firsindstyvende", 90: "halvfemsindstyvende", 100: "hundrede",
    }
    if n in special:
        return special[n]
    if n < 100:
        tens = (n // 10) * 10
        ones = n % 10
        return cardinal(ones) + "og" + special[tens]
    return cardinal(n) + "ende"


def _expand_decimal(text: str) -> str:
    whole, frac = text.replace(".", ",").split(",", 1)
    left = cardinal(int(whole)) if whole else "nul"
    digits = " ".join(ONES[int(d)] for d in frac if d.isdigit())
    return f"{left} komma {digits}".strip()


def _expand_number_token(token: str) -> str:
    raw = token.replace(" ", "")
    if re.fullmatch(r"-?\d+,\d+", raw) or re.fullmatch(r"-?\d+\.\d{1,2}", raw):
        sign = ""
        if raw.startswith("-"):
            sign = "minus "
            raw = raw[1:]
        return sign + _expand_decimal(raw)
    if re.fullmatch(r"-?\d+", raw):
        return cardinal(int(raw))
    return token


def _expand_date(match: re.Match) -> str:
    day = int(match.group(1))
    month = int(match.group(2))
    year = match.group(3)
    month_name = MONTHS.get(month)
    if not month_name or not 1 <= day <= 31:
        return match.group(0)
    spoken = f"{ordinal(day)} {month_name}"
    if year:
        spoken += " " + cardinal(int(year))
    return spoken


def _expand_time(match: re.Match) -> str:
    hour = int(match.group(1))
    minute = int(match.group(2))
    if hour > 23 or minute > 59:
        return match.group(0)
    spoken = cardinal(hour) if minute == 0 else f"{cardinal(hour)} {cardinal(minute)}"
    token = match.group(0).lower()
    before = match.string[: match.start()].rstrip().lower()
    if token.startswith("kl"):
        return f"klokken {spoken}"
    if before.endswith("klokken"):
        return spoken
    return f"klokken {spoken}"


def _expand_currency(match: re.Match) -> str:
    amount = match.group(1).replace(".", "").replace(" ", "")
    unit = match.group(2).lower()
    if "," in amount:
        whole, frac = amount.split(",", 1)
        kroner = cardinal(int(whole or "0"))
        ore = int((frac + "00")[:2])
        spoken = f"{kroner} kroner"
        if ore:
            spoken += f" og {cardinal(ore)} øre"
        return spoken
    n = int(amount)
    noun = "krone" if n == 1 and unit.startswith("kr") else "kroner"
    if unit.startswith("øre"):
        noun = "øre"
    return f"{cardinal(n)} {noun}"


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", str(text or ""))
    text = (
        text.replace("&gt;", ">")
        .replace("&lt;", "<")
        .replace("&amp;", "&")
        .replace("\u00a0", " ")
        .replace("–", "—")
        .replace("−", "-")
        .replace("’", "'")
        .replace("‘", "'")
        .replace("´", "'")
    )
    text = re.sub(r"(?<=\d)\.(?=\d{3}\b)", "", text)
    text = text.replace("/", " ")
    text = text.replace("§", " paragraf ")
    text = text.replace("°", " grader ")
    text = text.replace("%", " procent ")
    text = text.replace("+", " plus ")
    text = text.replace("=", " lig ")
    text = text.replace("*", " gange ")
    text = text.replace("&", " og ")
    text = text.replace("'", " ")
    text = text.replace(">", " ").replace("<", " ")
    text = text.replace("$", " dollar ")
    text = text.replace("#", " nummer ")
    text = text.replace("•", " ").replace("·", " ")
    text = text.replace("[", " ").replace("]", " ")
    text = text.replace("«", '"').replace("»", '"')
    text = text.replace("⁄", " ")
    for src, dst in sorted(ABBREV.items(), key=lambda kv: -len(kv[0])):
        text = re.sub(rf"(?<!\w){re.escape(src)}(?!\w)", dst, text, flags=re.IGNORECASE)
    month_alt = "|".join(MONTHS.values())
    text = re.sub(
        rf"(?<!\w)(\d{{1,2}})\.\s*({month_alt})(?:\s+(\d{{4}}))?(?!\w)",
        lambda m: f"{ordinal(int(m.group(1)))} {m.group(2)}" + (f" {cardinal(int(m.group(3)))}" if m.group(3) else ""),
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"(?<!\w)(\d{1,2})[./-](\d{1,2})(?:[./-](\d{2,4}))?(?!\w)",
        _expand_date,
        text,
    )
    text = re.sub(r"(?<!\w)(?:kl\.?\s*)?(\d{1,2})[:.](\d{2})(?!\w)", _expand_time, text)
    text = re.sub(
        r"(?<!\w)(\d{1,3}(?:[.\s]\d{3})*(?:,\d{1,2})?|\d+(?:,\d{1,2})?)\s*(kr\.?|kroner|øre)\b",
        _expand_currency,
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"(?<!\w)(\d+(?:[.,]\d+)?)\s*procent",
        lambda m: f"{_expand_number_token(m.group(1))} procent",
        text,
    )
    text = re.sub(r"(?<!\w)-?\d+(?:[.,]\d+)?(?!\w)", lambda m: _expand_number_token(m.group(0)), text)
    text = re.sub(r"\s+", " ", text).strip()
    return text
