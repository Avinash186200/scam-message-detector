# Walkthrough

This page follows one run from template to verdict and explains each choice. All commands assume `pip install -e ".[dev]"` from the repo root.

## 1. The data: templates, slots and the split

`src/scamdetect/templates.py` holds 153 templates. They are grouped into 51 cells, one per (label, category, language), with 3 templates in each cell.

- Scam categories (8): `digital_arrest`, `kyc_otp`, `job_task`, `courier_held`, `electricity`, `upi_collect`, `loan_app`, `lottery`.
- Legitimate look-alike categories (9): `bank_otp`, `txn_alert`, `delivery_update`, `bill_reminder`, `job_genuine`, `upi_credit`, `fraud_advisory`, `personal`, `promo`.
- Languages: `en`, `hi` (Devanagari) and `hinglish` (Roman script).

The look-alikes are there on purpose. A real bank OTP says "OTP" and "do not share". A fraud advisory says "digital arrest" and "1930". A genuine delivery update asks you to share an OTP with the delivery agent. Each of these trips a naive keyword rule.

`generate.py` fills the slots:

| slot | example | why |
|---|---|---|
| `{bank}`, `{courier}`, `{power_co}`, `{company}` | `PQR Bank`, `XYZ Express` | placeholder names, no real brands |
| `{phone}` | `98XXX-XX417` | masked, never dialable; used by scams *and* genuine senders |
| `{link}` | `http://kyc-update-now.example/ab12` | reserved `.example` domain |
| `{bank_link}` and similar | `https://pqrbank.example/track` | official-looking links in genuine messages, so "has a URL" is not the label |
| `{amount}`, `{otp}`, `{last4}`, `{date}`, `{ref}`, `{tracking}`, `{upi}` | `₹12,500`, `XX4821` | realistic shapes, no long digit runs |

Then it adds noise that does not depend on the label: an optional greeting, lower-casing, a dropped final full stop, and for Hinglish a random swap of the politeness register (`karo` ↔ `karein`, `bharo` ↔ `bharein`, and so on).

**The split.** In each cell, one template, chosen by a seeded hash of the cell, goes to test and the other two go to train. With 12 variants per template this gives 1,206 training and 602 test messages. A template with no slots (for example "Reached home safely.") yields fewer distinct variants, so some templates have fewer than 12.

```bash
scamdetect generate --out data/messages.jsonl
```

`tests/test_generate.py` checks that no template appears in both splits, that every language and label appears in both, and that no message contains a run of 10 or more digits or a non-`.example` link.

## 2. Four classifiers, one interface

Every classifier has `fit(texts, y)` and `predict_proba(texts) -> list[float]`.

- **(a) Rules** (`rules.py`). Eleven red flags, each with English, Hindi and Hinglish patterns and a weight. Reassurance phrases ("do not share", "nahi maangta", "साझा न करें", "1930") subtract from the score. The score passes through a sigmoid, so the rule threshold of 2.0 maps to a probability of 0.5.
- **(b) TF-IDF + LR** (`models.TfidfLogReg`). Word 1-2 grams use a token pattern that keeps Devanagari vowel signs (`WORD_TOKEN`); the default pattern split "नहीं" into "नह". Character 2-5 grams use `char_wb`. Both feed a class-balanced logistic regression with C=4.
- **(c) Embeddings + LR** (`models.EmbeddingLinear`). Frozen `paraphrase-multilingual-MiniLM-L12-v2` sentence embeddings (384 dimensions, normalised) with a logistic-regression head. `MemoEncoder` caches by text, so cross-validation folds do not re-encode. Tests use `HashingEncoder`, a hashed character-trigram stand-in that needs no download.
- **(d) LLM** (`llm.LLMClassifier`). It sends a system prompt and the message, wrapped in `<message>` tags, to `POST {base_url}/chat/completions`, then parses the first JSON object in the reply. A reply that cannot be used scores 0.5 and is counted as a parse failure. With no `SCAMDETECT_LLM_BASE_URL` set, the client uses `mock_transport()`, an `httpx.MockTransport` that answers with the rule engine's verdict.

## 3. Choosing the threshold without touching test

`evaluate.evaluate_method` does the following for each method:

1. Gets out-of-fold probabilities on the training split, using a 5-fold `GroupKFold` with template id as the group. The rules and the mock LLM are not trained, so they are scored on train directly.
2. Picks the threshold that minimises `50·FN + 1·FP` on those scores (`best_threshold`). Ties go to the value nearest 0.5.
3. Fits on all of train and scores test at that threshold and at 0.5.
4. For learned models, also trains and scores on a *random* message-level split of the same size. That is the leakage check.

```bash
scamdetect evaluate --methods rules,tfidf,llm --out /tmp/results            # about 10 s
scamdetect evaluate --embed-model <hub id or local dir> --out /tmp/results  # adds the embedding row; a few minutes the first time
```

### Per-language thresholds

For TF-IDF and the embedding model, `evaluate_method(..., per_language=True)` also tunes one threshold per language on the same out-of-fold train scores (`best_thresholds_by_language`), with the same cost rule. Two details keep it honest:

- **Routing never uses the label.** `lang.detect_language` guesses the language from the text: more Devanagari than Latin letters (links ignored) means `hi`; otherwise two or more common Hindi words in Roman letters ("hai", "ke", "nahi", "aap"...) mean `hinglish` (one is enough in a message of five words or fewer); otherwise `en`. The test set is routed the same way a live message would be. On the synthetic data the guess matches the generator on every message; real text would be messier.
- **Both rules are compared on the same draws.** `paired_template_bootstrap` scores the global and the per-language predictions on the same 1000 template resamples and reports the change in macro F1 and cost. `fold_thresholds` records what each of the five out-of-fold train folds would pick on its own, which shows how much the choice moves.

The results are in the per-language section of `RESULTS.md`. Per-language thresholds cut false alarms for both models with no extra misses, but the intervals overlap and the per-fold thresholds vary widely (the English threshold for the embedding model ranges from 0.28 to 0.82). The paired comparison is favourable partly by construction: the Hindi threshold equals the global one and the others are higher, so per-language thresholds flag a subset of what the global threshold flags.

### Calibration before the threshold

For the same two models, `evaluate_method(..., compare_calibration=True)` (which `scamdetect evaluate` always sets) compares three ways of turning scores into a decision: no calibration, isotonic regression, and Platt (sigmoid) scaling, a one-feature logistic regression on the logit of the score. `evaluate.Calibrator` holds both maps.

- **The calibrator only sees train out-of-fold scores.** It is fit on the same grouped out-of-fold scores the threshold rule uses.
- **The threshold is picked on scores the calibrator was not fit on.** `cross_fit_calibrated` maps each of the five folds with a calibrator fit on the other four, and the cost rule runs on those scores. Picking the threshold on in-sample calibrated scores would almost be a no-op: calibration is monotone, so any cut on calibrated scores is a cut on raw scores.
- **The map applied to test is fit on all out-of-fold train scores**, the same way the threshold is.
- **What is reported.** Held-out precision, recall and false-alarm rate with template-bootstrap intervals; Brier score and expected calibration error (ECE, 10 equal-width bins) before and after; the threshold each fold would pick alone, and what that threshold does on the held-out templates (a check only, never used to choose anything); the result at the cost-implied cut `cost_fp / (cost_fp + cost_fn)`; and a paired bootstrap against no calibration.

`tests/test_calibration.py` checks the leakage rules directly. It spies on `Calibrator.fit` and asserts that every call receives the train out-of-fold scores, or those scores minus one fold. Flipping every label in a fold leaves that fold's calibrated scores unchanged, and flipping every test label leaves every threshold unchanged.

The result is negative for the decision. Isotonic roughly halved TF-IDF's held-out ECE (0.113 to 0.049), but the false alarms barely moved (46 to 45 for TF-IDF, 225 to 222 for the embedding model). Sigmoid added false alarms (66 and 248), and the per-fold thresholds did not get more stable. The one practical gain: with isotonic calibration, the fixed cut 1/(1+50) gives the same held-out result as the tuned threshold for TF-IDF (0 misses, 45 false alarms), and nearly the same for the embedding model (224 false alarms against 222), so the tuning step could be dropped. `--calibration isotonic|sigmoid` applies a calibrator in the main tables, and in `classify`, `explain` and the API (`SCAMDETECT_CALIBRATION`). The default is `none`.

`--cost-fn` and `--cost-fp` change the cost ratio. The outputs are `metrics.json` (everything) and `RESULTS.md` (tables) in the `--out` folder. The default is `results/`, which holds the committed numbers, so only write there when you mean to regenerate them.

## 4. Reading the report

- **Per class:** precision, recall and F1 for `scam` and for `legit`, plus macro F1.
- **Per language:** the same figures for `en`, `hi` and `hinglish` (about 200 test messages and 17 templates each).
- **Confusion matrix:** rows are the true class, columns the predicted class.
- **Cost per 1000 messages:** compare it with the two trivial policies printed under the table. Flagging everything costs 521.6; flagging nothing costs 23,920.
- **95% intervals:** these come from resampling whole test templates, 1000 times.
- **Errors by template:** shows which held-out scripts a model gets wrong. Errors arrive in blocks of up to 12, one block per template, which is why the intervals are wide.
- **Per-language thresholds:** a later section puts the per-language rule next to the global one for TF-IDF and the embedding model, with the paired comparison and the per-fold thresholds.
- **Calibration:** the last section compares no calibration, isotonic and sigmoid for the same two models: decisions with intervals, Brier and ECE, per-fold thresholds, and the paired comparison.

### Why the scores look high, and why we still trust the ranking only loosely

The random-split row shows what a naive evaluation would report: 99-100 macro F1 for both learned models. The template split brings that down to 91-94 at a 0.5 threshold. It is still optimistic, for three reasons:

1. Slot values (placeholder names, amount formats, masked numbers) are shared between train and test.
2. One person wrote every template, so style carries over. The TF-IDF top features in `metrics.json` show this: "and" and "और" are strong scam features because scam templates chain instructions together.
3. Each category's scripts are close paraphrases of each other. A genuinely new scam script, such as a fake electricity refund, would look less like anything in training.

We found and fixed two worse proxies during development. Only scam messages had phone numbers, and Hinglish scams used "karo" where genuine senders used "karein". The CHANGELOG records both fixes and the Devanagari tokenizer fix, with before and after numbers.

## 5. Explanations and advice

`explain.explain(text, client=None)` returns the verdict, the red flags, the advice and the source.

- Offline (`client=None`), the red flags are the descriptions of the rule flags that matched.
- With an LLM client, the model returns `{"verdict", "red_flags", "advice"}` as JSON. Items are capped at 6 and at 160 characters each. If the reply is unusable, the explainer falls back to the rules.
- For a scam verdict, the advice always **starts** with fixed text: do not pay or share an OTP or PIN, do not click links or install apps, call 1930, and report at https://cybercrime.gov.in. The text is in Hindi when the message is in Devanagari. A model's extra advice is appended after it and cannot replace it. `tests/test_llm.py::test_llm_cannot_remove_fixed_advice_and_items_are_capped` checks this.

In `Detector.classify`, the classifier decides the label. If the explainer disagrees, the explanation is rebuilt to match the label. When no rule matches a message the classifier calls a scam, the explanation says so instead of inventing a reason.

```bash
scamdetect explain "Aapka bijli connection aaj raat 9 baje kaat diya jayega. Turant officer ko 98XXX-XX123 pe call karo."
```

## 6. Serving

```bash
scamdetect serve        # or: docker build -t scam-message-detector . && docker run -p 8000:8000 scam-message-detector
curl -s localhost:8000/classify -H 'content-type: application/json' \
  -d '{"text": "Congratulations! You won Rs 25,00,000 in the lucky draw. Pay Rs 4,500 tax to claim."}'
```

On first use, the API trains the method named in `SCAMDETECT_METHOD` (default `tfidf`) from the generator, including the out-of-fold threshold. This takes a few seconds. `SCAMDETECT_THRESHOLD` overrides the threshold. `SCAMDETECT_THRESHOLD_MODE=per_language` (the CLI flag is `--threshold-mode per_language`) uses one threshold per detected language instead of the global one; the response then shows the `language` and the `threshold` that applied. `SCAMDETECT_CALIBRATION=isotonic` or `sigmoid` calibrates the score first (`tfidf` and `embed` only). The settings are checked at start-up: an invalid value, or a conflicting pair such as `SCAMDETECT_THRESHOLD` with `per_language`, stops the server with a message that names the variable. Input is limited to 2,000 characters.

## 7. Using a real LLM

```bash
export SCAMDETECT_LLM_BASE_URL=https://your-endpoint/v1
export SCAMDETECT_LLM_API_KEY=...
export SCAMDETECT_LLM_MODEL=...
scamdetect evaluate --methods llm --out results-llm
```

This sends 1,808 requests: the training set to choose a threshold, then the test set. Check the endpoint's pricing and rate limits before running it. The adapter retries 429 and 5xx responses twice with back-off. Keep any real-LLM results in a separate folder, and label them with the model and date.
