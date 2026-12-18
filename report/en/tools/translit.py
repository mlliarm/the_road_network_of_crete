"""Transliterate Greek to Latin script with ELOT 743 (= ISO 843, transcription type),
the Greek national standard used e.g. on road signs.

Used to make the English report (its Greek proper names were transliterated with
translit_text once, from an earlier Greek-script draft) and by crete_map.py for the
map labels:  translit_word("Ηράκλειο") == "Irakleio".
"""
import re
import unicodedata

VOWELS = set("αεηιουω")
VOICED = set("βγδζλμνρ")          # αυ/ευ/ηυ -> av/ev/iv before vowels and these
SINGLE = {
    "α": "a", "β": "v", "γ": "g", "δ": "d", "ε": "e", "ζ": "z", "η": "i", "θ": "th",
    "ι": "i", "κ": "k", "λ": "l", "μ": "m", "ν": "n", "ξ": "x", "ο": "o", "π": "p",
    "ρ": "r", "σ": "s", "ς": "s", "τ": "t", "υ": "y", "φ": "f", "χ": "ch", "ψ": "ps",
    "ω": "o",
}
DIPHTHONGS = {"ου": "ou", "αι": "ai", "ει": "ei", "οι": "oi", "υι": "yi"}
CLUSTERS = {"γγ": "ng", "γκ": "gk", "γξ": "nx", "γχ": "nch", "ντ": "nt"}


def _letters(word):
    """Split a Greek word into (lowercase base letter, is_upper, has_diaeresis)."""
    out = []
    for ch in unicodedata.normalize("NFD", word):
        if unicodedata.combining(ch):
            if ch == "\u0308" and out:            # diaeresis blocks diphthongs
                b, u, _ = out[-1]
                out[-1] = (b, u, True)
            continue                              # drop accents
        out.append((ch.lower(), ch.isupper(), False))
    return out


def translit_word(word):
    L = _letters(word)
    res, i, n = [], 0, len(L)
    while i < n:
        b, up, _ = L[i]
        nxt = L[i + 1] if i + 1 < n else None
        pair = b + nxt[0] if nxt else ""
        if nxt and not nxt[2] and pair in DIPHTHONGS:
            s, step = DIPHTHONGS[pair], 2
        elif nxt and not nxt[2] and b in "αεη" and nxt[0] == "υ":
            after = L[i + 2][0] if i + 2 < n else None
            s = SINGLE[b] + ("v" if after and (after in VOWELS or after in VOICED) else "f")
            step = 2
        elif pair == "μπ":
            s, step = ("b" if i == 0 else "mp"), 2
        elif pair in CLUSTERS:
            s, step = CLUSTERS[pair], 2
        else:
            s, step = SINGLE.get(b, b), 1
        if up:
            all_caps = nxt is not None and nxt[1]
            s = s.upper() if all_caps else s[:1].upper() + s[1:]
        res.append(s)
        i += step
    return "".join(res)


GREEK_WORD = re.compile(r"[\u0370-\u03FF\u1F00-\u1FFF]+(?:[\u0300-\u036F][\u0370-\u03FF\u1F00-\u1FFF]*)*")
# single capital letters used as town labels in §2 (Α, Β, Γ, Δ): use the Latin alphabet order
LABEL = re.compile(r"(?<![\w\u0370-\u03FF])([ΑΒΓΔ])(?![\w\u0370-\u03FF])")
LABEL_MAP = {"Α": "A", "Β": "B", "Γ": "C", "Δ": "D"}


def translit_text(text, labels=False):
    if labels:
        text = LABEL.sub(lambda m: LABEL_MAP[m.group(1)], text)
    return GREEK_WORD.sub(lambda m: translit_word(m.group(0)), text)
