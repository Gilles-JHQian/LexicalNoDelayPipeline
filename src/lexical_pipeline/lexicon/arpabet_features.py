"""ARPAbet phone -> articulatory feature vectors.

Why articulatory features rather than phone identity
----------------------------------------------------
Two reasons, one neural and one statistical.

*Neural*: auditory cortex encodes articulatory features (place, manner, voicing,
vowel height/backness), not arbitrary phone labels -- Mesgarani et al. (2014),
Science 343:1006. A confound audit that asks "could a sublexical encoder
distinguish these classes?" should ask it in the encoder's own coordinates.

*Statistical*: phone identity is sparse. With ~84 tokens spread over ~15 phones
per position, most identity cells hold fewer than 5 tokens, so per-position
identity chi-square has no valid asymptotic null. Features are dense -- ``voiced``
or ``is_vowel`` is shared by many tokens at every position -- so per-feature tests
remain valid exactly where identity tests fall apart.

The table is hardcoded rather than pulled from ``panphon``/``phonemizer``: the
full ARPAbet is 39 symbols, so the table is small enough to audit by eye and cite
in a methods section, and hardcoding avoids perturbing a conda env that several
running pipelines depend on.

Stress
------
The two datasets disagree on whether their stimulus CSV carries stress digits:
NoDelay's ``phonemes`` column is stress-stripped (``AH``), the Uniqueness Point
dataset's is not (``AH0``). The forced-alignment ``*_phones.txt`` exports keep
stress in both. Every function here therefore strips stress internally and
accepts either spelling; ``stress_level`` exposes the digit as its own feature,
which is otherwise discarded information.
"""
from __future__ import annotations

import re

_STRESS_RE = re.compile(r"\d+$")

# --- vowels: height, backness, rounding, diphthong -----------------------------
# Diphthongs are coded by their NUCLEUS (onset target); ``diphthong`` flags the
# glide so a model can separate "where it starts" from "does it move".
VOWELS = {
    #        height  backness  round  diph
    "AA": ("low",   "back",   0, 0),   # odd, father
    "AE": ("low",   "front",  0, 0),   # at, cat
    "AH": ("mid",   "central", 0, 0),  # hut, but  (incl. schwa AH0)
    "AO": ("low",   "back",   1, 0),   # ought, thought
    "AW": ("low",   "central", 0, 1),  # cow  (a->u)
    "AY": ("low",   "central", 0, 1),  # hide (a->i)
    "EH": ("mid",   "front",  0, 0),   # Ed, bet
    "ER": ("mid",   "central", 0, 0),  # hurt, bird  (rhotic; see RHOTIC)
    "EY": ("mid",   "front",  0, 1),   # ate, bait  (e->i)
    "IH": ("high",  "front",  0, 0),   # it, bit
    "IY": ("high",  "front",  0, 0),   # eat, beat
    "OW": ("mid",   "back",   1, 1),   # oat, boat  (o->u)
    "OY": ("mid",   "back",   1, 1),   # toy  (o->i)
    "UH": ("high",  "back",   1, 0),   # hood, book
    "UW": ("high",  "back",   1, 0),   # two, boot
}
RHOTIC = {"ER", "R"}

# --- consonants: place, manner, voicing ----------------------------------------
CONSONANTS = {
    #         place           manner       voiced
    "B":  ("bilabial",     "stop",      1),
    "CH": ("postalveolar", "affricate", 0),
    "D":  ("alveolar",     "stop",      1),
    "DH": ("dental",       "fricative", 1),   # this
    "F":  ("labiodental",  "fricative", 0),
    "G":  ("velar",        "stop",      1),
    "HH": ("glottal",      "fricative", 0),
    "JH": ("postalveolar", "affricate", 1),
    "K":  ("velar",        "stop",      0),
    "L":  ("alveolar",     "liquid",    1),
    "M":  ("bilabial",     "nasal",     1),
    "N":  ("alveolar",     "nasal",     1),
    "NG": ("velar",        "nasal",     1),
    "P":  ("bilabial",     "stop",      0),
    "R":  ("postalveolar", "liquid",    1),
    "S":  ("alveolar",     "fricative", 0),
    "SH": ("postalveolar", "fricative", 0),
    "T":  ("alveolar",     "stop",      0),
    "TH": ("dental",       "fricative", 0),   # thin
    "V":  ("labiodental",  "fricative", 1),
    "W":  ("bilabial",     "glide",     1),   # labial-velar; bilabial is the
    "Y":  ("palatal",      "glide",     1),   #   primary place
    "Z":  ("alveolar",     "fricative", 1),
    "ZH": ("postalveolar", "fricative", 1),
}

#: Standard ARPAbet: 15 vowels + 24 consonants.
PHONES = frozenset(VOWELS) | frozenset(CONSONANTS)

PLACES = ("bilabial", "labiodental", "dental", "alveolar", "postalveolar",
          "palatal", "velar", "glottal")
MANNERS = ("stop", "affricate", "fricative", "nasal", "liquid", "glide")
HEIGHTS = ("high", "mid", "low")
BACKNESSES = ("front", "central", "back")

#: Sonority hierarchy, a graded scalar the categorical codes cannot express.
#: Ordered stop < affricate < fricative < nasal < liquid < glide < vowel.
SONORITY = {"stop": 1, "affricate": 2, "fricative": 3, "nasal": 4,
            "liquid": 5, "glide": 6, "vowel": 7}


def strip_stress(phone: str) -> str:
    """``'AH0'`` -> ``'AH'``. Idempotent; accepts already-stripped input."""
    return _STRESS_RE.sub("", str(phone).strip().upper())


def stress_level(phone: str) -> int:
    """Lexical stress digit: 0 unstressed, 1 primary, 2 secondary.

    Returns 0 for consonants and for stress-stripped input -- callers cannot
    distinguish "unstressed" from "stress unknown", so a dataset whose CSV drops
    stress (NoDelay) yields an all-zero, information-free column. Read stress off
    the forced-alignment exports, which keep it in both datasets.
    """
    m = _STRESS_RE.search(str(phone).strip())
    return int(m.group()[0]) if m else 0


def is_vowel(phone: str) -> bool:
    return strip_stress(phone) in VOWELS


def feature_names(include_stress: bool = False) -> list[str]:
    """Column names of :func:`feature_vector`, in order."""
    names = ["is_vowel", "voiced", "sonority", "rhotic"]
    names += [f"place_{p}" for p in PLACES]
    names += [f"manner_{m}" for m in MANNERS]
    names += [f"height_{h}" for h in HEIGHTS]
    names += [f"back_{b}" for b in BACKNESSES]
    names += ["rounded", "diphthong"]
    if include_stress:
        names += ["stress"]
    return names


def feature_vector(phone: str, include_stress: bool = False) -> list[float]:
    """Articulatory feature vector for one ARPAbet phone (stress optional).

    Vowel-only features are 0 for consonants and vice versa, so the vector is a
    single flat space both classes live in. Unknown symbols raise -- silently
    zero-coding an unrecognised phone would look exactly like a valid consonant
    with no place and no manner.
    """
    p = strip_stress(phone)
    vowel = p in VOWELS
    if not vowel and p not in CONSONANTS:
        raise KeyError(
            f"Unknown ARPAbet phone {phone!r} (stripped: {p!r}). Known: "
            f"{sorted(PHONES)}"
        )

    if vowel:
        height, backness, rounded, diph = VOWELS[p]
        place = manner = None
        voiced = 1
    else:
        place, manner, voiced = CONSONANTS[p]
        height = backness = None
        rounded = diph = 0

    v = [
        1.0 if vowel else 0.0,
        float(voiced),
        float(SONORITY["vowel" if vowel else manner]),
        1.0 if p in RHOTIC else 0.0,
    ]
    v += [1.0 if place == x else 0.0 for x in PLACES]
    v += [1.0 if manner == x else 0.0 for x in MANNERS]
    v += [1.0 if height == x else 0.0 for x in HEIGHTS]
    v += [1.0 if backness == x else 0.0 for x in BACKNESSES]
    v += [float(rounded), float(diph)]
    if include_stress:
        v += [float(stress_level(phone))]
    return v


def parse_phonemes(s) -> list[str]:
    """Split a whitespace-delimited ``phonemes`` cell into stress-stripped phones.

    Handles both CSV spellings (NoDelay stripped, Uniqueness Point stressed).
    """
    return [strip_stress(p) for p in str(s).split()]
