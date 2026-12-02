"""Training targets for the extra Khmer corpora, in the conventions the model already learned.

DDD (1,058 h, 80 % of Karna's Khmer audio) sets the conventions. They were measured on 20k
DDD train rows on 2026-11-29 (scripts/09_prepare_extra.py --step audit writes the same numbers
for every dataset):

- **Spaces are phrase breaks**, about one per 40 Khmer characters (0.024 per character). OpenSLR 42
  separates every word (0.19), so word-segmented corpora get their Khmer-to-Khmer spaces removed
  (``join_khmer=True``). CER is computed without spaces either way, so this only changes what the
  model learns to print.
- **Digits are Khmer digits** (4.1 % of DDD rows; Arabic 0.1 %), so ``0-9`` in Khmer text becomes
  ``០-៩``. Rows with digits are tagged ``digits`` (a number can be read several ways).
- **Punctuation is not in the vocabulary**: ``។ ៕ ៖``, quotes and brackets are silent and removed,
  like the vocabulary filter does for DDD today. ``ៗ`` (repeat the previous word) is spoken but
  can't be emitted either, and where the repeated word starts can't be told without a
  segmenter, so it is removed as in DDD (tag ``repeat_mark``).
- **Latin is lower case** (the vocabulary has no capitals; DDD's capitals are dropped by the
  filter, which garbles them, so lower-casing is better than matching DDD there).

Repairs are limited to unambiguous ones (a vowel written as two, a doubled sign, the legacy ``ុ``
for muusikatoan / triisap, deprecated code
points with a defined replacement). Anything else that can't be written, or that is spoken but
can't be written in the vocabulary (``%``, currency signs, tags), makes the row unusable:
``normalize_target`` returns it with ``drop`` reasons and the row stays out of training.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from karna.text import CharVocab

_ZERO_WIDTH = re.compile("[​‌‍⁠﻿­]")
_SPACES = re.compile(r"\s+")
_KH = "ក-៿"
_KHMER = re.compile(f"[{_KH}]")
_LATIN = re.compile("[A-Za-z]")

#: deprecated code points with a defined replacement (Unicode Khmer block notes)
_DEPRECATED = {"ឣ": "អ", "ឤ": "អា", "ឨ": "ឧក", "឴": "", "឵": "",
               "៓": "ំ"}
#: e + aa and e + ii typed as two vowels: the one vowel they spell (lossless)
_SPLIT_VOWELS = (("េា", "ោ"), ("េី", "ើ"))
#: u (U+17BB) typed for muusikatoan / triisap above an upper vowel: the legacy spelling of
#: ស៊ី as សុី, ញ៉ាំ as ញុាំ, ប៉ិន as បុិន, ម៉ឺន as មុឺន (about 1,900 times in DDD train). Muusikatoan
#: (U+17C9) goes on ង ញ ម យ រ វ ប, triisap (U+17CA) on the other consonants.
_LEGACY_U = re.compile("([ក-អ])ុ(?=[ាិីឹឺ])")
_MUUSIKATOAN_BASES = "ងញមយរវប"
_K_SIGN = "ា-៑៓៝"
_K_VOWEL = "ា-ៅ"
_REPEAT_SIGN = re.compile(f"([{_K_SIGN}])\\1+")
#: sequences that can't be written (karna/text.py:clean_khmer repairs these in *output*; a
#: target with one is unreliable, so the row is dropped instead of guessed)
_INVALID = {
    "vowel_run": re.compile(f"[{_K_VOWEL}][{_K_VOWEL}]"),
    "loose_coeng": re.compile("្(?![ក-អ])"),
    "leading_sign": re.compile(f"(^|[^{_KH}])[{_K_SIGN}្]"),
}
#: silent marks: removed (Khmer punctuation, quotes, brackets, sentence punctuation)
_SILENT = re.compile("[។៕៖៘៙៚"
                     "\"“”„«»‹›()\\[\\]{}<>.,;:!?¿¡…–—―_*~^|`\\\\/·•]")
#: spoken symbols the vocabulary can't write: the row is dropped
_SPOKEN_SYMBOL = re.compile("[%‰$€£¥៛+=@#&×÷°§©®™]")
_TAG = re.compile(r"\[[^\]]*\]|<[^>]*>|\{[^}]*\}|\(\([^)]*\)\)")
_ARABIC = str.maketrans("0123456789", "០១២៣៤៥៦៧៨៩")
_KH_PAIR_SPACE = re.compile(f"(?<=[{_KH}]) (?=[{_KH}])")


@dataclass
class Target:
    text: str                                         # the training target ('' when dropped)
    tags: list[str] = field(default_factory=list)     # what was changed or noted
    drop: list[str] = field(default_factory=list)     # why the row can't be used (empty = usable)
    oov: int = 0                                      # characters removed as outside the vocabulary


def normalize_target(text: str | None, vocab: CharVocab, *, lang: str = "km", join_khmer: bool = False,
                     max_oov: float = 0.02) -> Target:
    tags: list[str] = []
    drop: list[str] = []
    t = unicodedata.normalize("NFC", text or "")
    if _ZERO_WIDTH.search(t):
        t = _ZERO_WIDTH.sub("", t)
        tags.append("zero_width")
    t = _SPACES.sub(" ", t).strip()
    if not t:
        return Target("", tags, ["empty"])
    if _TAG.search(t):
        drop.append("tag")
    if _SPOKEN_SYMBOL.search(t):
        drop.append("spoken_symbol")
    has_khmer = bool(_KHMER.search(t))
    if lang == "km" and not has_khmer:
        drop.append("no_khmer")

    if has_khmer:
        for old, new in _DEPRECATED.items():
            if old in t:
                t = t.replace(old, new)
                tags.append("deprecated")
        for split, whole in _SPLIT_VOWELS:
            if split in t:
                t = t.replace(split, whole)
                tags.append("split_vowel")
        if _LEGACY_U.search(t):
            t = _LEGACY_U.sub(lambda m: m.group(1) + ("៉" if m.group(1) in _MUUSIKATOAN_BASES else "៊"), t)
            tags.append("legacy_u_sign")
        if _REPEAT_SIGN.search(t):
            t = _REPEAT_SIGN.sub(r"\1", t)
            tags.append("double_sign")
        for name, rx in _INVALID.items():
            if rx.search(t):
                drop.append(name)
        if "ៗ" in t:
            t = t.replace("ៗ", "")
            tags.append("repeat_mark")
        if re.search("[0-9]", t):
            t = t.translate(_ARABIC)
            tags.append("arabic_digits")
        if re.search("[០-៩]", t):
            tags.append("digits")
    elif re.search("[0-9]", t):
        tags.append("digits")

    if _SILENT.search(t):
        t = _SILENT.sub(" ", t)
        tags.append("punctuation")
    # apostrophes and hyphens only inside Latin words (don't, x-ray); elsewhere silent
    t = re.sub(r"(?<![A-Za-z])['’-]|['’-](?![A-Za-z])", " ", t).replace("’", "'")
    if _LATIN.search(t):
        if re.search("[A-Z]", t):
            tags.append("upper_case")
        t = t.lower()
        if has_khmer:
            tags.append("code_switch")
    t = _SPACES.sub(" ", t).strip()
    if join_khmer and _KH_PAIR_SPACE.search(t):
        t = _KH_PAIR_SPACE.sub("", t)
        tags.append("joined_words")

    ids, oov = vocab.encode(t)
    n = max(len(t.replace(" ", "")), 1)
    if oov:
        tags.append("oov")
        if oov / n > max_oov:
            drop.append("oov")
    out = vocab.decode(ids)
    if not out.strip():
        drop.append("empty")
    return Target(out if not drop else "", sorted(set(tags)), sorted(set(drop)), oov)


_KEY_DROP = re.compile("[^a-z0-9ក-៓៝០-៩]")


def text_key(text: str | None) -> str:
    """A spelling- and spacing-insensitive key for finding the same sentence in two corpora:
    NFC, lower case, the lossless Khmer repairs, digits as Khmer digits, and only letters, signs
    and digits kept (no spaces, punctuation or ``ៗ``)."""
    t = unicodedata.normalize("NFC", text or "").lower()
    for old, new in _DEPRECATED.items():
        t = t.replace(old, new)
    for split, whole in _SPLIT_VOWELS:
        t = t.replace(split, whole)
    t = _LEGACY_U.sub(lambda m: m.group(1) + ("៉" if m.group(1) in _MUUSIKATOAN_BASES else "៊"), t)
    t = _REPEAT_SIGN.sub(r"\1", t)
    return _KEY_DROP.sub("", t.translate(_ARABIC))
