# Changelog

All notable changes are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project
uses [Semantic Versioning](https://semver.org/).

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
