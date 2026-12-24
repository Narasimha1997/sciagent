"""Find checkable quotes, calculations and numbers inside ordinary sentences.

A match supports part of a sentence. It never establishes the whole statement.
"""

import re
from collections.abc import Callable, Mapping
from decimal import Decimal

MAX_LENGTH = 2000
MIN_DIGITS = 4
MIN_QUOTE_WORDS = 8
QUOTED = re.compile(r'"([^"]+)"|\u201c([^\u201d]+)\u201d')
TIMES_TEN = re.compile(r"(?<=\d)\s*[×x*]\s*10\s*(?:\^|\*\*)\s*\(?([-+]?\d{1,2})\)?(?!\w|\.\d)")
# Skips names such as x2, S12 and H_1, exponents, and values with attached units.
NUMBER = re.compile(
    r"(?<![\w.^])(?:(?<![)\]\d])-)?"
    r"(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d{1,2})?(?![\w]|\.\d)"
)
EQUATION = re.compile(
    r"((?:sqrt|exp|log|sin|cos|(?<=\d)[eE](?=[-+]?\d)|[\d.+\-*/^() ])+)"
    r"(?:==|~=|≈|=)\s*(-?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d{1,2})?)"
)
# The right side must be the whole value, not the start of a longer expression.
CONTINUES = re.compile(r"\w|\.\d|\s*[%^*/+×·]|\s*-\s*[\w(]|\s*\(?mod\b")
BINARY = re.compile(r"[\d)]\s*[-+*/^]")


def plain(text: str) -> str:
    text = text.replace("\u2212", "-").replace("·", "*").replace("×", "*")
    return TIMES_TEN.sub(r"e\1", text)


def equations(text: str) -> list[tuple[str, str]]:
    """Return calculations such as ('1 - 0.47', '0.53') written inside a sentence."""
    found = []
    text = plain(text[:MAX_LENGTH])
    for match in EQUATION.finditer(text):
        left = match[1]
        start = match.start(1) + len(left) - len(left.lstrip())
        left = left.strip()
        while left.startswith("(") and left.count("(") > left.count(")"):
            left = left[1:].lstrip()
            start = text.index(left, start) if left else start
        before = text[:start]
        # Text such as 'n - 1 + 2 = 5' or 'x2 + 1 = 5' has only part of the expression.
        if re.search(r"[\w.]$", before) or (
            left[:1] in {"+", "-", "*", "/", "^"} and re.search(r"[^\s=:,;(]\s*$", before)
        ):
            continue
        if BINARY.search(left) and not CONTINUES.match(text, match.end()):
            found.append((left, match[2]))
    return found


def numbers(text: str) -> list[str]:
    return [match[0] for match in NUMBER.finditer(plain(text))]


def distinctive(raw: str) -> bool:
    """Short numbers and years turn up by chance, so finding them shows nothing."""
    digits = re.sub(r"[eE].*", "", raw).replace(",", "").lstrip("-")
    if "." not in digits:
        if len(digits) == 4 and 1500 <= int(digits) <= 2100:
            return False
        digits = digits.rstrip("0")
    return len(digits.replace(".", "").lstrip("0")) >= MIN_DIGITS


def _parse(raw: str) -> tuple[float, float]:
    """Return a value and half a unit in its last decimal place."""
    value = Decimal(raw.replace(",", ""))
    exponent = value.as_tuple().exponent
    assert isinstance(exponent, int)
    return float(value), 0.5 * 10.0**exponent if exponent < 0 else 0.0


def index(texts: Mapping[str, str]) -> dict[str, list[tuple[float, float]]]:
    result = {}
    for ref, text in texts.items():
        found = numbers(text)
        # '[1,234]' can be one number or two.
        found += [part for raw in found if "," in raw for part in raw.split(",")]
        result[ref] = [_parse(raw) for raw in dict.fromkeys(found)]
    return result


def locate(
    raw: str,
    percent: bool,
    evidence: dict[str, list[tuple[float, float]]],
    close: Callable[[float, float], bool],
) -> str | None:
    """Find evidence with this number, allowing the claim to round it."""
    value, half = _parse(raw)
    candidates = [(value, half)] + ([(value / 100, half / 100)] if percent else [])
    for ref, known in evidence.items():
        for wanted, margin in candidates:
            for other, precision in known:
                if close(wanted, other) or (
                    margin > precision and abs(wanted - other) <= margin * (1 + 1e-9)
                ):
                    return ref
    return None


def quotes(text: str) -> list[str]:
    found = [" ".join((a or b).split()) for a, b in QUOTED.findall(text)]
    return [quote for quote in found if len(quote.split()) >= MIN_QUOTE_WORDS]


def is_percent(text: str, raw: str) -> bool:
    return re.search(re.escape(raw) + r"\s*(?:%|percent\b)", plain(text)) is not None
