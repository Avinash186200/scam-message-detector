from scamdetect.generate import generate, split
from scamdetect.models import TfidfLogReg
from scamdetect.rules import RuleClassifier, analyse


def test_rules_flag_classic_scams():
    r = analyse("Your account will be blocked today. Share the OTP with our executive to reactivate.")
    assert r.is_scam()
    assert "asks_for_otp_or_pin" in r.flags and "account_block_threat" in r.flags


def test_rules_hindi_and_hinglish():
    assert analyse("आप डिजिटल अरेस्ट में हैं। किसी को न बताएं, तुरंत पैसे भेजें।").is_scam()
    assert analyse("Aapne lottery jeeti hai! Prize ke liye Rs 4500 tax bharo aaj hi.").is_scam()


def test_rules_reassurance_lowers_score():
    otp = analyse("482913 is your OTP for login. Do not share it with anyone. -PQR Bank")
    assert not otp.is_scam()
    assert otp.reassurance_hits >= 1


def test_rule_classifier_probability_matches_threshold():
    clf = RuleClassifier()
    texts = ["Reached home safely.", "You have won a lottery! Pay tax today to claim, do not tell anyone."]
    p = clf.predict_proba(texts)
    assert p[0] < 0.5 < p[1]


def test_tfidf_learns_and_generalises_somewhat():
    msgs = generate(variants_per_template=4)
    train, test = split(msgs, "train"), split(msgs, "test")
    model = TfidfLogReg().fit([m.text for m in train], [m.y for m in train])
    p = model.predict_proba([m.text for m in test])
    acc = sum((pi >= 0.5) == bool(m.y) for pi, m in zip(p, test, strict=True)) / len(test)
    assert acc > 0.8
    top = model.top_features(5)
    assert len(top["scam"]) == 5 and len(top["legit"]) == 5


def test_word_tokens_keep_devanagari_vowel_signs():
    import re

    from scamdetect.models import WORD_TOKEN

    assert re.findall(WORD_TOKEN, "नहीं मांगता करें। karo, 12") == ["नहीं", "मांगता", "करें", "karo", "12"]
