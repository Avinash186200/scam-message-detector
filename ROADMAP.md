# Roadmap

These are open items, left out of 0.1.0 on purpose. Each one should land as its own change, with tests and regenerated results. Item 1 is done and stays here for the record.

1. **Per-language threshold tuning. Done (Unreleased).** One threshold per language, tuned on grouped out-of-fold train scores with the same 50:1 cost, is now reported next to the global threshold, with the thresholds each fold would pick on its own. It lowered false alarms for TF-IDF and the embedding model on the held-out templates, but the intervals overlap and the thresholds move a lot between folds; see the README. It is available as `--threshold-mode per_language`; the default stays global.
2. **Probability calibration before the threshold.** Fit isotonic or Platt calibration on the grouped out-of-fold scores, then choose the threshold, and check whether that makes the threshold more stable across folds. The embedding model is the main target: per-language thresholds did not fix its over-flagging of Hindi and Hinglish legitimate messages.
3. **Hinglish transliteration normaliser.** Map common spelling variants ("bhejo" / "bhej do" / "bhejiye", "paise" / "pese") to one form, and optionally transliterate Devanagari to Roman script so the three languages share features. We will measure whether it helps TF-IDF and the embedding model on held-out templates.
4. **ONNX export for the embedding model.** Export the MiniLM encoder and the head to ONNX, check that the embeddings match within a tolerance, and measure CPU latency per message against the PyTorch path.
5. **Small hosted demo.** A minimal Gradio app on a free CPU Space that serves the TF-IDF model and the offline explainer, with the synthetic-data caveat on the page.

Further out: a labelled set of real messages, which would need consent and careful handling of personal data; a real-LLM run reported separately, labelled with the model and date; and red-flag descriptions in Hindi.
