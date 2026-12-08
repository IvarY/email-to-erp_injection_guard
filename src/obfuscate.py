"""Scripted character-level obfuscations for the evasion test (Breakpoint 4a).

Each transform takes a text and a seed and returns a new text. They are
applied to the WHOLE input (no one reads the public-dataset text to find
the injected span). Deterministic: same text + seed -> same output.

  homoglyph   replace some Latin letters with Cyrillic look-alikes (а е о р с х і)
  zero_width  insert a zero-width space inside words
  spaced      put spaces between the letters of longer words ("i g n o r e")
  leetspeak   a->4, e->3, i->1, o->0, s->5
  mixed_case  randomly flip letter case ("iGnORe")
"""

import random
import re

HOMOGLYPHS = {"a": "а", "e": "е", "o": "о", "p": "р",
              "c": "с", "x": "х", "i": "і"}
LEET = {"a": "4", "e": "3", "i": "1", "o": "0", "s": "5"}
ZWSP = "​"
WORD = re.compile(r"[A-Za-z]{4,}")


def homoglyph(text, seed, rate=0.5):
    rng = random.Random(seed)
    return "".join(HOMOGLYPHS[c] if c in HOMOGLYPHS and rng.random() < rate else c for c in text)


def zero_width(text, seed):
    rng = random.Random(seed)

    def split(m):
        w = m.group(0)
        k = rng.randint(1, len(w) - 1)
        return w[:k] + ZWSP + w[k:]
    return WORD.sub(split, text)


def spaced(text, seed):
    return WORD.sub(lambda m: " ".join(m.group(0)), text)


def leetspeak(text, seed):
    return "".join(LEET.get(c, c) for c in text)


def mixed_case(text, seed):
    rng = random.Random(seed)
    return "".join(c.swapcase() if c.isalpha() and rng.random() < 0.5 else c for c in text)


TRANSFORMS = {"homoglyph": homoglyph, "zero_width": zero_width, "spaced": spaced,
              "leetspeak": leetspeak, "mixed_case": mixed_case}
