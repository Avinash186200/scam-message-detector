# Contributing

Thanks for taking a look. We judge changes on three things: they keep CI offline, they keep the evaluation honest, and they keep the data synthetic.

## Ground rules

1. **No real data, numbers or brands.** Templates use placeholder names (`PQR Bank`), masked phone numbers (`98XXX-XX123`) and `.example` links. `tests/test_generate.py` rejects runs of 10 or more digits and any non-`.example` link.
2. **CI needs no network and no keys.** Embedding tests use `HashingEncoder`. LLM tests use `httpx.MockTransport`. Never add a test that downloads a model or calls an API.
3. **Respect the split.** New templates go in groups of three per (label, category, language) cell, so the generator can hold one out. Never tune on the test split. Thresholds come from grouped out-of-fold train predictions.
4. **Numbers come from results.** Any number in the README or docs must appear in `results/metrics.json`, written by `scamdetect evaluate`. `tests/test_results_reproduce.py` reruns the deterministic rows. If you change the data or a model, regenerate the results in the same change, including the embedding row (see docs/walkthrough.md), and update the README tables.
5. **Keep the safety advice fixed.** The 1930 helpline and cybercrime.gov.in lines are added by code. Model output must not be able to remove or reword them.

## Set up

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # minimum versions, as a user would
# or, to match CI exactly:
pip install -r requirements-ci.txt && pip install --no-deps -e .
ruff check src tests
ruff format --check .     # or `ruff format .` to fix
pytest -q
```

## Adding a scam category

1. Add three templates per language to `templates.py`. Add a legitimate look-alike cell too if one exists in real life.
2. Run `pytest -q tests/test_generate.py`.
3. Add red-flag patterns to `rules.py` only if the pattern is general. A pattern written to match one template inflates the rule baseline.
4. Regenerate the results (`scamdetect evaluate --embed-model ...`) and update the README.
