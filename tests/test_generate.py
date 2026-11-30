import re
from collections import Counter

from scamdetect.generate import generate, read_jsonl, split, write_jsonl
from scamdetect.templates import LANGUAGES, TEMPLATES


def test_deterministic():
    assert generate(variants_per_template=3) == generate(variants_per_template=3)


def test_split_is_by_template():
    msgs = generate(variants_per_template=4)
    train_t = {m.template_id for m in split(msgs, "train")}
    test_t = {m.template_id for m in split(msgs, "test")}
    assert train_t and test_t
    assert not train_t & test_t
    # exactly one held-out template per (label, category, language) cell
    cells = Counter((m.label, m.category, m.lang) for m in split(msgs, "test") if m.id.endswith("-001"))
    assert set(cells.values()) == {1}
    assert len(cells) == len(TEMPLATES)


def test_every_language_and_label_in_both_splits():
    msgs = generate(variants_per_template=2)
    for name in ("train", "test"):
        part = split(msgs, name)
        assert {m.lang for m in part} == set(LANGUAGES)
        assert {m.label for m in part} == {"scam", "legit"}


def test_no_dialable_numbers_or_real_links():
    for m in generate(variants_per_template=6):
        assert not re.search(r"\d{10,}", m.text), m.text
        for host in re.findall(r"https?://([^/\s]+)", m.text):
            assert ".example" in host, m.text


def test_no_unfilled_slots():
    for m in generate(variants_per_template=2):
        assert "{" not in m.text and "}" not in m.text


def test_jsonl_roundtrip(tmp_path):
    msgs = generate(variants_per_template=2)
    path = tmp_path / "m.jsonl"
    assert write_jsonl(msgs, path) == len(msgs)
    assert read_jsonl(path) == msgs
