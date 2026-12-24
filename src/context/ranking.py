import math
import re
from collections import Counter
from collections.abc import Sequence

WORDS = re.compile(r"[^\W_]+")


def rank(texts: Sequence[str], query: str) -> list[int]:
    """Return indexes of matching texts, best first, by term rarity and exact phrase."""
    terms = set(WORDS.findall(query.casefold()))
    frequencies: Counter[str] = Counter()
    hits = []
    for index, text in enumerate(texts):
        counts = Counter(w for w in WORDS.findall(text.casefold()) if w in terms)
        if counts:
            hits.append((index, counts))
            frequencies.update(counts.keys())
    weights = {w: math.log(1 + len(texts) / n) for w, n in frequencies.items()}

    def score(hit: tuple[int, Counter[str]]) -> float:
        index, counts = hit
        phrase = query.casefold() in texts[index].casefold()
        return int(phrase) + sum(weights[w] * n / (n + 1) for w, n in counts.items())

    return [index for index, _ in sorted(hits, key=score, reverse=True)]
