"""Keyword/regex baseline.

Each red flag is a small set of patterns in English, Hindi (Devanagari) and
Hinglish. A message's score is the sum of the weights of the flags it hits,
minus a discount for reassurance phrases that legitimate senders use ("do not
share your OTP", "no action is needed"). The flag names double as the
offline explanation in ``explain.py``.

Caveat, stated in the README too: the same person wrote these patterns and
the templates, so this baseline is more favourable than a rule set written
blind would be.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class RedFlag:
    name: str
    description: str
    weight: float
    patterns: tuple[str, ...]


RED_FLAGS: tuple[RedFlag, ...] = (
    RedFlag(
        "asks_for_otp_or_pin",
        "Asks you to share an OTP, enter a UPI PIN or scan a QR code",
        2.0,
        (
            r"\b(share|send|tell)\b.{0,30}\botp\b",
            r"\botp\b.{0,25}\b(bhej|batao|bata|send me)",
            r"\benter\b.{0,20}\bpin\b",
            r"\bpin\s+daal",
            r"pin डाल",
            r"otp बता",
            r"otp मुझे भेज",
            r"\bscan\b.{0,20}\bqr\b|\bqr code scan",
            r"qr कोड स्कैन",
            r"\bcard (details|ki jankari)\b|\bcard details daal|कार्ड की जानकारी",
        ),
    ),
    RedFlag(
        "threat_of_arrest_or_legal_action",
        "Threatens arrest, police action or a legal case",
        2.0,
        (
            r"\barrest|\bwarrant\b|\bpolice\b|legal action|money laundering",
            r"गिरफ्तार|पुलिस|अरेस्ट|कानूनी कार्रवाई|मनी लॉन्ड्रिंग",
        ),
    ),
    RedFlag(
        "secrecy",
        "Tells you to keep it secret or not tell anyone",
        1.5,
        (
            r"do not tell anyone|keep this confidential|confidential rakho|kisi ko mat batana",
            r"किसी को न बताएं|गोपनीय",
        ),
    ),
    RedFlag(
        "urgency",
        "Creates urgency (today, tonight, within hours, final warning)",
        1.0,
        (
            r"\btoday\b|\btonight\b|within \d+ hours|immediately|before midnight|final warning|last warning",
            r"\bturant\b|\baaj\b|\bghante me\b|\bmidnight se pehle",
            r"आज|तुरंत|घंटे में|आखिरी चेतावनी|आधी रात से पहले",
        ),
    ),
    RedFlag(
        "asks_for_payment",
        "Asks you to pay a fee, tax, charge or deposit",
        1.0,
        (
            r"\b(pay|transfer|deposit)\b|\bfee\b|\bcharge\b|\btax\b",
            r"\bbharo\b|\btransfer karo\b|\bpay karo\b",
            r"भरें|शुल्क|फीस|टैक्स|भेजें|जमा करें",
        ),
    ),
    RedFlag(
        "prize_or_lottery",
        "Promises a prize, lottery win or gift",
        2.0,
        (
            r"\blottery\b|lucky draw|lucky winner|\byou have won\b|\bwon\b.{0,30}\b(draw|prize)\b",
            r"\bjeete\b|\bjeeti\b|\blucky\b",
            r"लॉटरी|लकी ड्रॉ|विजेता|जीते|जीती",
        ),
    ),
    RedFlag(
        "easy_money_job",
        "Offers easy money for simple online tasks",
        2.0,
        (
            r"part time job|earn .{0,30}(daily|per day)|\bcommission\b|prepaid task",
            r"\bkamao\b|\btask job\b",
            r"कमाएं|कमीशन|प्रीपेड टास्क|पार्ट टाइम",
        ),
    ),
    RedFlag(
        "account_block_threat",
        "Says your account, card or KYC is blocked, suspended or expiring",
        1.5,
        (
            r"\bblocked\b|\bsuspended\b|\bblock ho\b|kyc (expired|pending|expire)|pending kyc",
            r"बंद हो जाएगा|kyc लंबित|kyc समाप्त|कार्ड बंद",
        ),
    ),
    RedFlag(
        "disconnection_threat",
        "Threatens to cut a service such as electricity",
        1.5,
        (
            r"disconnect|will be cut|kaat di|kati jayegi|katne se",
            r"काट दी|काटी जाएगी|कटने से",
        ),
    ),
    RedFlag(
        "install_app_or_link",
        "Pushes you to install an app or open a link to fix a problem",
        1.0,
        (
            r"install the app|download the .{0,20}app|app install karo|app download karo",
            r"ऐप इंस्टॉल|ऐप डाउनलोड",
        ),
    ),
    RedFlag(
        "too_good_loan",
        "Instant loan with no checks, or loan-recovery threats",
        1.5,
        (
            r"instant loan|no credit check|0% interest|send your photos|photos saare contacts",
            r"तुरंत लोन|क्रेडिट जांच नहीं|0% ब्याज|फोटो सभी कॉन्टैक्ट्स",
        ),
    ),
)

# Phrases that legitimate senders add. Each hit lowers the score.
REASSURANCE: tuple[str, ...] = (
    r"do not share|never asks|never need|no action is needed|no payment is needed|ignore this message",
    r"share mat karo|nahi maangta|zarurat nahi|koi payment nahi|ignore karein",
    r"साझा न करें|नहीं मांगता|ज़रूरत नहीं|कोई भुगतान ज़रूरी नहीं|अनदेखा करें",
    r"\b1930\b|cybercrime\.gov\.in",
)
REASSURANCE_DISCOUNT = 1.5
DEFAULT_THRESHOLD = 2.0

_COMPILED = [(f, [re.compile(p, re.IGNORECASE) for p in f.patterns]) for f in RED_FLAGS]
_REASSURE = [re.compile(p, re.IGNORECASE) for p in REASSURANCE]
_FLAG_BY_NAME = {f.name: f for f in RED_FLAGS}


@dataclass(frozen=True)
class RuleResult:
    score: float
    flags: tuple[str, ...]
    reassurance_hits: int

    def is_scam(self, threshold: float = DEFAULT_THRESHOLD) -> bool:
        return self.score >= threshold


def flag_description(name: str) -> str:
    return _FLAG_BY_NAME[name].description


def analyse(text: str) -> RuleResult:
    flags = tuple(f.name for f, pats in _COMPILED if any(p.search(text) for p in pats))
    reassure = sum(1 for p in _REASSURE if p.search(text))
    score = sum(_FLAG_BY_NAME[n].weight for n in flags) - REASSURANCE_DISCOUNT * reassure
    return RuleResult(score=score, flags=flags, reassurance_hits=reassure)


class RuleClassifier:
    """Same interface as the learned models: ``fit`` (no-op) and ``predict_proba``."""

    name = "rules"

    def __init__(self, threshold: float = DEFAULT_THRESHOLD):
        self.threshold = threshold

    def fit(self, texts, y):  # noqa: ARG002 - interface parity
        return self

    def predict_proba(self, texts) -> list[float]:
        # Squash the additive score into [0, 1] so the threshold maps to 0.5.
        import math

        return [1.0 / (1.0 + math.exp(-(analyse(t).score - self.threshold) * 2.0)) for t in texts]
