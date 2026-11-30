# Roadmap

These are open items, left out of 0.1.0 on purpose. Each one should land as its own change, with tests and regenerated results.

1. **Per-language and per-model threshold tuning.** One cost-tuned threshold per model transferred badly for the embedding model (0.08 on train, far too low on the held-out templates). Next we will try per-language thresholds, plus probability calibration (isotonic or Platt, on grouped out-of-fold scores) before choosing the threshold, and report how stable each threshold is across folds.
2. **Hinglish transliteration normaliser.** Map common spelling variants ("bhejo" / "bhej do" / "bhejiye", "paise" / "pese") to one form, and optionally transliterate Devanagari to Roman script so the three languages share features. We will measure whether it helps TF-IDF and the embedding model on held-out templates.
3. **ONNX export for the embedding model.** Export the MiniLM encoder and the head to ONNX, check that the embeddings match within a tolerance, and measure CPU latency per message against the PyTorch path.
4. **Small hosted demo.** A minimal Gradio app on a free CPU Space that serves the TF-IDF model and the offline explainer, with the synthetic-data caveat on the page.

Further out: a labelled set of real messages, which would need consent and careful handling of personal data; a real-LLM run reported separately, labelled with the model and date; and red-flag descriptions in Hindi.
