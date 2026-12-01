"""A small script-and-keyword language guess: ``en``, ``hi`` or ``hinglish``.

Per-language thresholds need the language of a message at prediction time,
when no label is available. Hindi in Devanagari is easy: count the script.
English and Hinglish share the Roman script, so the guess counts common Hindi
function words written in Roman letters ("hai", "ke", "nahi", "aap"...).

The word list is general Hinglish, not tuned on the test split, but the same
person wrote it and the templates, so the evaluation reports how often the
guess is right on both splits instead of assuming it.
"""

from __future__ import annotations

import re

DEVANAGARI = re.compile(r"[ऀ-ॿ]")
LATIN = re.compile(r"[A-Za-z]")
WORD = re.compile(r"[a-z]+")
URL = re.compile(r"(?:https?://|www\.)\S+|\S+\.example\S*", re.IGNORECASE)

# Common Hindi function words, pronouns and verb forms as typed in Roman script.
# English words that collide ("me", "to", "the", "main", "band") are left out.
HINGLISH_WORDS = frozenset(
    """
    hai hain ho hoga hogi tha thi ka ke ki ko se pe par mein mai aur ya bhi toh nahi nahin mat
    kya kyun kyunki kaise kab kahan jo ye yeh wo woh aap aapka aapke aapki aapko aapne tum tumhara
    hum hamara mera meri mujhe kar karo karein kare karna karne kariye kiya kijiye raha rahe rahi
    gaya gayi gaye jayega jayegi liye abhi aaj kal turant jaldi warna wala wale wali sirf bas
    paise rupaye ghar baat naam kisi kuch sab bhej bhejo bhejein dijiye lijiye hua hue haan ji
    """.split()
)


def detect_language(text: str, min_hits: int = 2) -> str:
    """Return ``"hi"``, ``"hinglish"`` or ``"en"``.

    - More Devanagari letters than Latin letters, links ignored: ``hi``.
    - Otherwise ``hinglish`` if at least ``min_hits`` Hindi words appear, or one
      appears in a message of five words or fewer.
    - Otherwise ``en``.
    """
    text = URL.sub(" ", text)  # links are Latin in every language; do not count them
    dev = len(DEVANAGARI.findall(text))
    lat = len(LATIN.findall(text))
    if dev > lat:
        return "hi"
    words = WORD.findall(text.lower())
    hits = sum(w in HINGLISH_WORDS for w in words)
    if hits >= min_hits or (hits >= 1 and len(words) <= 5):
        return "hinglish"
    return "en"
