"""Explain why a message looks like a scam, and what to do.

Two sources: the LLM (through the adapter) or, offline, the rule engine's
red flags. Either way the safety advice is fixed text added by code, not
generated: a model reply can add steps, but it cannot remove or change the
helpline number or the reporting site.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from . import rules
from .llm import EXPLAIN_SYSTEM, LLMClient, LLMError, _wrap, parse_json_object

HELPLINE = "1930"
REPORT_SITE = "https://cybercrime.gov.in"

SAFETY_ADVICE = {
    "en": [
        "Do not pay any money, and never share an OTP, UPI PIN or card details.",
        "Do not click links or install apps from this message.",
        f"If you have lost money, call the national cyber-crime helpline {HELPLINE} at once.",
        f"Report the message at {REPORT_SITE}.",
    ],
    "hi": [
        "कोई पैसा न भेजें, और OTP, UPI PIN या कार्ड की जानकारी कभी साझा न करें।",
        "इस संदेश के लिंक न खोलें और कोई ऐप इंस्टॉल न करें।",
        f"अगर पैसे गए हैं तो तुरंत राष्ट्रीय साइबर क्राइम हेल्पलाइन {HELPLINE} पर कॉल करें।",
        f"संदेश की शिकायत {REPORT_SITE} पर करें।",
    ],
}
SAFE_NOTE = {
    "en": (
        "No strong scam signs found. If in doubt, contact the sender through an official channel "
        "you already know."
    ),
    "hi": "धोखाधड़ी के बड़े संकेत नहीं मिले। शक हो तो भेजने वाले से किसी जाने-पहचाने आधिकारिक माध्यम से संपर्क करें।",
}

MAX_ITEMS = 6
MAX_ITEM_CHARS = 160


@dataclass
class Explanation:
    verdict: str  # "scam" or "legit"
    red_flags: list[str]
    advice: list[str]
    source: str  # "llm" or "rules"

    def to_dict(self) -> dict:
        return asdict(self)


def advice_language(text: str) -> str:
    """Devanagari text gets Hindi advice; English and Hinglish get English."""
    return "hi" if re.search(r"[ऀ-ॿ]", text) else "en"


def _clean_items(items) -> list[str]:
    if not isinstance(items, list):
        return []
    out = []
    for item in items[:MAX_ITEMS]:
        s = " ".join(str(item).split())[:MAX_ITEM_CHARS]
        if s:
            out.append(s)
    return out


def finalize(verdict: str, flags: list[str], extra_advice: list[str], source: str, text: str) -> Explanation:
    lang = advice_language(text)
    if verdict == "scam":
        fixed = SAFETY_ADVICE[lang]
        advice = fixed + [a for a in extra_advice if a not in fixed]
    else:
        advice = [SAFE_NOTE[lang]]
    return Explanation(verdict=verdict, red_flags=flags, advice=advice, source=source)


def explain_with_rules(text: str) -> Explanation:
    result = rules.analyse(text)
    verdict = "scam" if result.is_scam() else "legit"
    flags = [rules.flag_description(f) for f in result.flags]
    return finalize(verdict, flags, [], "rules", text)


def explain(text: str, client: LLMClient | None = None) -> Explanation:
    """Explain with the LLM when a client is given; fall back to rules on any failure."""
    if client is None:
        return explain_with_rules(text)
    try:
        obj = parse_json_object(client.chat(EXPLAIN_SYSTEM, _wrap(text)))
    except (LLMError, ValueError):
        return explain_with_rules(text)
    verdict = str(obj.get("verdict", "")).strip().lower()
    if verdict not in ("scam", "legit"):
        return explain_with_rules(text)
    return finalize(verdict, _clean_items(obj.get("red_flags")), _clean_items(obj.get("advice")), "llm", text)
