# Changelog

All notable changes are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project
uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- Per-language decision thresholds (`en` / `hi` / `hinglish`), reported for TF-IDF + logistic regression and the embedding model; the rules and the mock LLM keep the global threshold in the results, though the CLI and API accept the mode for every method. Each is tuned on the same grouped out-of-fold train scores with the same 50:1 cost as the global threshold; nothing is tuned on test.
- `lang.detect_language`: a script-and-keyword guess that routes a message to its language's threshold at prediction time, so the label is never used.
- A results section comparing per-language with global thresholds for TF-IDF and the embedding model: held-out metrics with template-level bootstrap intervals, a paired bootstrap on the same template resamples, and the threshold each out-of-fold train fold would pick on its own. Every existing number in `results/` is unchanged.
- `--threshold-mode global|per_language` for `classify` and `explain`, and `SCAMDETECT_THRESHOLD_MODE` for the API. The default is `global`. Responses now include the detected `language` and the `threshold_mode`.
- Probability calibration before the threshold (`none` / `isotonic` / `sigmoid`) for TF-IDF and the embedding model. The calibrator is fit on the grouped out-of-fold train scores, and the threshold is tuned on cross-fitted calibrated train scores, so test plays no part.
- A results section comparing the three for both models: held-out precision, recall and false-alarm rate with template-bootstrap intervals, Brier score and expected calibration error before and after, the threshold each fold would pick alone and what it does on the held-out templates, the result at the cost-implied cut 1/(1+50), and a paired bootstrap against no calibration. Every existing number in `results/` is unchanged.
- `--calibration none|isotonic|sigmoid` for `evaluate`, `classify` and `explain`, and `SCAMDETECT_CALIBRATION` for the API. The default is `none`. Responses now include the `calibration`.
- CI checks `ruff format`; `templates.py` is left out of the formatter, as it is from the line-length rule.

### Fixed

- The API answered HTTP 500 when the `SCAMDETECT_*` settings were invalid or conflicted (for example `SCAMDETECT_THRESHOLD` with `SCAMDETECT_THRESHOLD_MODE=per_language`). It now refuses to start with a message naming the variable, or answers 503 with that message if run without its start-up hook. As part of this, `SCAMDETECT_THRESHOLD` must now be a number from 0 to 1 (values such as 1.5 used to be accepted), and a value of only spaces counts as unset.

### Results

- TF-IDF: false alarms 46 to 26 with no extra misses; macro F1 92.3 (84.2-98.0) to 95.7 (89.2-100.0). Embeddings: false alarms 225 to 166; macro F1 58.0 (47.4-69.5) to 70.9 (59.9-81.3). The intervals overlap for both models and the per-fold thresholds vary widely, so this is a promising option, not a proven gain.
- Calibration: TF-IDF held-out ECE 0.113 to 0.049 (isotonic) and 0.046 (sigmoid), with intervals that still overlap a little. At the threshold, isotonic moved false alarms 46 to 45 (TF-IDF) and 225 to 222 (embeddings); sigmoid raised them to 66 and 248. The per-fold thresholds did not get more stable (TF-IDF range 0.24-0.54 uncalibrated, 0.06-0.60 isotonic, 0.02-0.74 sigmoid). Calibration is not a gain at the decision on this data; the default stays uncalibrated.

## [0.1.0] - 2026-11-30

### Added

- Synthetic data generator: 153 hand-written templates covering 8 scam and 9 legitimate look-alike categories in English, Hindi (Devanagari) and Hinglish. Placeholder brand names, masked phone numbers and `.example` links. The split holds out one template per (label, category, language) cell.
- (a) Keyword/regex red-flag baseline in all three languages, with a discount for reassurance phrases.
- (b) TF-IDF (word and character n-grams) with logistic regression.
- (c) Multilingual sentence embeddings (`paraphrase-multilingual-MiniLM-L12-v2`, optional extra) with a linear head, plus a hashing stand-in so tests need no download.
- (d) Vendor-neutral `httpx` adapter for OpenAI-style `/chat/completions` endpoints: retries on 429/5xx, robust JSON extraction, `<message>` delimiters, and an offline `httpx.MockTransport`.
- (e) Explainer that names red flags, through the LLM or the rules, and always adds fixed safety advice: do not pay, call 1930, report at cybercrime.gov.in. Hindi advice for Devanagari text.
- Evaluation: per-class and per-language precision, recall and F1; confusion matrices; cost per 1000 messages under an explicit FN:FP cost; threshold tuned on out-of-fold train predictions grouped by template; template-level bootstrap intervals; a random-split leakage check.
- FastAPI `/classify` and `/healthz`, a CLI (`generate`, `evaluate`, `classify`, `explain`, `serve`), a Dockerfile, and GitHub Actions CI on Python 3.11 and 3.12 (ruff and pytest, no network, exact pins in `requirements-ci.txt`).
- Committed synthetic results, with a test that reruns the deterministic methods and compares them with the committed numbers.

### Fixed during development

- **Label proxies in the generator.** TF-IDF's top scam features included the masked-phone pattern and the familiar Hinglish imperative "karo". Both were artefacts of how the templates were written: only scams had phone numbers, and genuine senders wrote "karein". Genuine messages now carry phone numbers too, and the Hinglish register is randomised for both labels. Held-out TF-IDF macro F1 at the tuned threshold moved from 0.883 (`f4ed190`) to 0.878 (`77d96b1`); the lower number is the more honest one.
- **Legitimate messages had no links.** At first, any URL meant scam. Genuine messages now carry official-looking `.example` links (`d3bc9e5`, before any results were recorded).
- **Devanagari tokenisation.** scikit-learn's default token pattern split Hindi words at each vowel sign ("नहीं" became "नह"). A Devanagari-aware pattern raised held-out TF-IDF macro F1 from 0.878 (`77d96b1`) to 0.923 (`115b093`), and Hindi scam F1 from 89.3 to 99.0, at the tuned threshold.
