"""Generate the synthetic labelled message set from ``templates.py``.

The split is by template, not by message: in every (label, category,
language) cell one of the three templates is held out for the test set. Slot
fillers (amounts, bank names, masked numbers, links) are shared, so the test
set measures generalisation to new wording, not to new vocabulary.
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

from .templates import LEGIT, SCAM, TEMPLATES

BANKS = ["PQR Bank", "LMN Bank", "XYZ Bank", "ABC Bank", "RST Bank"]
COURIERS = ["XYZ Express", "PQR Logistics", "ABC Parcel", "LMN Couriers"]
POWER_COS = ["City Power Board", "State Electricity Board", "Metro Power Ltd"]
COMPANIES = ["ABC Retail", "PQR Tech", "LMN Mart", "XYZ Solutions"]

SCAM_DOMAINS = [
    "kyc-update-now",
    "secure-verify-acct",
    "bill-pay-fast",
    "redelivery-fee",
    "claim-gift-today",
    "quick-loan-app",
    "task-earn-daily",
    "case-statement",
    "refund-help-desk",
    "power-bill-update",
]
TLDS = [".example", ".example.net", ".example.org"]

GREETINGS = {
    "en": ["", "", "Dear customer, ", "Hi, "],
    "hi": ["", "", "प्रिय ग्राहक, ", "नमस्ते, "],
    "hinglish": ["", "", "Dear customer, ", "Hi, "],
}


@dataclass(frozen=True)
class Message:
    id: str
    text: str
    label: str  # "scam" or "legit"
    category: str
    lang: str  # "en", "hi" or "hinglish"
    template_id: str
    split: str  # "train" or "test"

    @property
    def y(self) -> int:
        return int(self.label == SCAM)


def _amount(rng: random.Random) -> str:
    value = rng.choice([499, 999, 1500, 2000, 4999, 7500, 12500, 25000, 49000, 150000, 500000])
    style = rng.randrange(3)
    if style == 0:
        return f"Rs {value:,}"
    if style == 1:
        return f"₹{value:,}"
    return f"INR {value}"


def _phone(rng: random.Random) -> str:
    # Masked on purpose: never a dialable number.
    return f"{rng.choice('6789')}{rng.randrange(10)}XXX-XX{rng.randrange(1000):03d}"


def _scam_link(rng: random.Random) -> str:
    code = "".join(rng.choice("abcdefghjkmnpqrstuvwxyz23456789") for _ in range(5))
    scheme = rng.choice(["http", "https"])
    return f"{scheme}://{rng.choice(SCAM_DOMAINS)}{rng.choice(TLDS)}/{code}"


def _official_link(name: str, rng: random.Random) -> str:
    slug = "".join(ch for ch in name.lower() if ch.isalnum())
    return f"https://{slug}.example/{rng.choice(['app', 'track', 'pay', 'help', 'offers'])}"


def _fill(template: str, rng: random.Random) -> str:
    bank = rng.choice(BANKS)
    courier = rng.choice(COURIERS)
    power_co = rng.choice(POWER_COS)
    company = rng.choice(COMPANIES)
    slots = {
        "amount": _amount(rng),
        "phone": _phone(rng),
        "link": _scam_link(rng),
        "bank": bank,
        "courier": courier,
        "power_co": power_co,
        "company": company,
        "bank_link": _official_link(bank, rng),
        "courier_link": _official_link(courier, rng),
        "power_link": _official_link(power_co, rng),
        "company_link": _official_link(company, rng),
        "otp": f"{rng.randrange(1000000):06d}",
        "last4": f"XX{rng.randrange(10000):04d}",
        "date": f"{rng.randrange(1, 29):02d}-{rng.randrange(1, 13):02d}",
        "ref": f"{rng.randrange(10**8):08d}",
        "tracking": f"SX{rng.randrange(10**8):08d}IN",
        "upi": f"user{rng.randrange(10000):04d}@{rng.choice(['pqr', 'lmn', 'xyz'])}",
    }
    return template.format(**slots)


# Hinglish politeness register. The templates were written with scams mostly in the
# familiar imperative ("karo") and legitimate senders mostly polite ("karein"); left
# alone, that writing habit becomes a label proxy. Swapping at random for both labels
# removes it.
REGISTER_SWAPS = [
    ("karein", "karo"),
    ("bharein", "bharo"),
    ("bhejein", "bhejo"),
    ("rahein", "raho"),
    ("aayein", "aao"),
]


def _swap_register(text: str, rng: random.Random) -> str:
    to_familiar = rng.random() < 0.5
    for polite, familiar in REGISTER_SWAPS:
        a, b = (polite, familiar) if to_familiar else (familiar, polite)
        text = re.sub(rf"\b{a}\b", b, text)
    return text


def _noise(text: str, lang: str, category: str, rng: random.Random) -> str:
    """Light, label-independent surface variation."""
    if lang == "hinglish":
        text = _swap_register(text, rng)
    if category != "personal":
        text = rng.choice(GREETINGS[lang]) + text
    r = rng.random()
    if r < 0.15 and lang != "hi":
        text = text.lower()
    elif r < 0.25:
        text = text.rstrip(".।")
    return text


def held_out_template_index(seed: int, cell: tuple[str, str, str]) -> int:
    """Which of the three templates in a cell goes to the test split."""
    return random.Random(f"{seed}|{'|'.join(cell)}").randrange(3)


def generate(variants_per_template: int = 12, seed: int = 0) -> list[Message]:
    messages: list[Message] = []
    for label, category, lang, templates in TEMPLATES:
        if label not in (SCAM, LEGIT):
            raise ValueError(f"bad label {label!r}")
        held_out = held_out_template_index(seed, (label, category, lang))
        for t_idx, template in enumerate(templates):
            template_id = f"{category}-{lang}-{t_idx}"
            split = "test" if t_idx == held_out else "train"
            seen: set[str] = set()
            attempts = 0
            while len(seen) < variants_per_template and attempts < variants_per_template * 20:
                attempts += 1
                rng = random.Random(f"{seed}|{template_id}|{attempts}")
                text = _noise(_fill(template, rng), lang, category, rng)
                if text in seen:
                    continue
                seen.add(text)
                messages.append(
                    Message(
                        id=f"{template_id}-{len(seen):03d}",
                        text=text,
                        label=label,
                        category=category,
                        lang=lang,
                        template_id=template_id,
                        split=split,
                    )
                )
    return messages


def split(messages: Iterable[Message], name: str) -> list[Message]:
    return [m for m in messages if m.split == name]


def write_jsonl(messages: Iterable[Message], path: str | Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as fh:
        for m in messages:
            fh.write(json.dumps(asdict(m), ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: str | Path) -> list[Message]:
    with Path(path).open(encoding="utf-8") as fh:
        return [Message(**json.loads(line)) for line in fh if line.strip()]
