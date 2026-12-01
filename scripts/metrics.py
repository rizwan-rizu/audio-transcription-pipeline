"""Word error rate (WER).

WER = (substitutions + deletions + insertions) / words in the reference.

Both texts are normalised first (lower case, punctuation removed), so a missing
comma or a capital letter doesn't count as a wrong word. Numbers are NOT
normalised: "twenty" vs "20" counts as an error. That makes WER slightly
pessimistic on clips with numbers, which the README states.
"""

import re
import unicodedata
from dataclasses import dataclass
from typing import Iterable, List


def normalise(text: str) -> List[str]:
    text = unicodedata.normalize("NFKC", text).lower()
    text = text.replace("’", "'").replace("‘", "'")
    text = re.sub(r"[^\w\s']", " ", text)          # punctuation, hyphens -> space
    text = re.sub(r"(?<!\w)'|'(?!\w)", " ", text)  # quote marks, but keep "don't"
    return text.split()


@dataclass(frozen=True)
class WordErrors:
    substitutions: int
    deletions: int
    insertions: int
    reference_words: int

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    @property
    def wer(self) -> float:
        if self.reference_words == 0:
            return 0.0 if self.errors == 0 else float("inf")
        return self.errors / self.reference_words


def word_errors(reference: str, hypothesis: str) -> WordErrors:
    """Count substitutions, deletions and insertions with a word-level edit distance."""
    ref, hyp = normalise(reference), normalise(hypothesis)
    # cost[i][j] = (total, subs, dels, ins) to turn ref[:i] into hyp[:j]
    prev = [(j, 0, 0, j) for j in range(len(hyp) + 1)]
    for i in range(1, len(ref) + 1):
        cur = [(i, 0, i, 0)]
        for j in range(1, len(hyp) + 1):
            if ref[i - 1] == hyp[j - 1]:
                cur.append(prev[j - 1])
                continue
            sub, dele, ins = prev[j - 1], prev[j], cur[j - 1]
            best = min(
                (sub[0] + 1, sub[1] + 1, sub[2], sub[3]),
                (dele[0] + 1, dele[1], dele[2] + 1, dele[3]),
                (ins[0] + 1, ins[1], ins[2], ins[3] + 1),
            )
            cur.append(best)
        prev = cur
    _, subs, dels, ins = prev[-1]
    return WordErrors(subs, dels, ins, len(ref))


def combine(results: Iterable[WordErrors]) -> WordErrors:
    """Corpus-level totals: long clips weigh more than short ones, as they should."""
    results = list(results)
    return WordErrors(
        sum(r.substitutions for r in results),
        sum(r.deletions for r in results),
        sum(r.insertions for r in results),
        sum(r.reference_words for r in results),
    )
