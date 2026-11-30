"""Evaluation: per-class and per-language metrics, confusion matrix, cost, and a leakage check.

Protocol
--------
- Train on the train-split templates, test on the held-out templates.
- Each model's decision threshold is chosen on the TRAIN split only, using
  out-of-fold predictions from a GroupKFold over template ids (so the
  threshold is tuned on wording the fold model did not see). The test split
  is scored once with that threshold, and also at the plain 0.5 cut-off.
- The cost of an error is asymmetric: a missed scam (false negative) costs
  ``cost_fn``, a false alarm costs ``cost_fp``. The defaults (50 : 1) are an
  assumption, not a measurement; change them with ``--cost-fn/--cost-fp``.
- Leakage check: the same models are also trained and scored on a random,
  message-level split. Variants of one template then sit on both sides, so
  that score shows how much a template-memorising evaluation would flatter us.
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Callable, Sequence

import numpy as np
from sklearn.model_selection import GroupKFold

from .generate import Message, split
from .templates import LANGUAGES

CLASSES = ("scam", "legit")


def binary_report(y_true: Sequence[int], y_pred: Sequence[int]) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())

    def prf(tp_, fp_, fn_):
        p = tp_ / (tp_ + fp_) if tp_ + fp_ else 0.0
        r = tp_ / (tp_ + fn_) if tp_ + fn_ else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4)}

    scam = prf(tp, fp, fn) | {"support": tp + fn}
    legit = prf(tn, fn, fp) | {"support": tn + fp}
    n = len(y_true)
    return {
        "n": n,
        "accuracy": round((tp + tn) / n, 4) if n else 0.0,
        "macro_f1": round((scam["f1"] + legit["f1"]) / 2, 4),
        "scam": scam,
        "legit": legit,
        # rows = true (legit, scam), columns = predicted (legit, scam)
        "confusion": {"labels": ["legit", "scam"], "matrix": [[tn, fp], [fn, tp]]},
        "fn": fn,
        "fp": fp,
    }


def cost(fn: int, fp: int, n: int, cost_fn: float, cost_fp: float) -> dict:
    total = fn * cost_fn + fp * cost_fp
    return {"total": round(total, 2), "per_1000_messages": round(1000 * total / n, 1) if n else 0.0}


def best_threshold(y: Sequence[int], p: Sequence[float], cost_fn: float, cost_fp: float) -> float:
    """Threshold minimising cost; ties go to the one closest to 0.5."""
    y = np.asarray(y)
    p = np.asarray(p)
    candidates = np.unique(np.concatenate([np.round(np.linspace(0.02, 0.98, 49), 2), [0.5]]))
    best, best_key = 0.5, None
    for t in candidates:
        pred = p >= t
        c = cost_fn * int(((y == 1) & ~pred).sum()) + cost_fp * int(((y == 0) & pred).sum())
        key = (c, abs(t - 0.5))
        if best_key is None or key < best_key:
            best, best_key = float(t), key
    return best


def out_of_fold(make_model: Callable, msgs: list[Message], n_splits: int = 5) -> list[float]:
    texts = [m.text for m in msgs]
    y = np.array([m.y for m in msgs])
    groups = [m.template_id for m in msgs]
    oof = np.zeros(len(msgs))
    for tr, va in GroupKFold(n_splits=n_splits).split(texts, y, groups):
        model = make_model().fit([texts[i] for i in tr], y[tr].tolist())
        oof[va] = model.predict_proba([texts[i] for i in va])
    return oof.tolist()


def full_report(msgs: list[Message], p: Sequence[float], threshold: float, cost_fn: float, cost_fp: float) -> dict:
    y = [m.y for m in msgs]
    pred = [int(pi >= threshold) for pi in p]
    rep = binary_report(y, pred)
    rep["cost"] = cost(rep["fn"], rep["fp"], rep["n"], cost_fn, cost_fp)
    rep["by_language"] = {}
    for lang in LANGUAGES:
        idx = [i for i, m in enumerate(msgs) if m.lang == lang]
        sub = binary_report([y[i] for i in idx], [pred[i] for i in idx])
        sub["cost"] = cost(sub["fn"], sub["fp"], sub["n"], cost_fn, cost_fp)
        rep["by_language"][lang] = sub
    recall_by_cat: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    fpr_by_cat: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for m, yp in zip(msgs, pred, strict=True):
        bucket = recall_by_cat if m.y else fpr_by_cat
        bucket[m.category][0] += yp
        bucket[m.category][1] += 1
    rep["scam_recall_by_category"] = {k: round(a / b, 4) for k, (a, b) in sorted(recall_by_cat.items())}
    rep["legit_flag_rate_by_category"] = {k: round(a / b, 4) for k, (a, b) in sorted(fpr_by_cat.items())}
    misses = defaultdict(int)
    for m, yp in zip(msgs, pred, strict=True):
        if yp != m.y:
            misses[m.template_id] += 1
    rep["errors_by_template"] = dict(sorted(misses.items(), key=lambda kv: (-kv[1], kv[0])))
    rep["bootstrap_95"] = template_bootstrap(msgs, pred, cost_fn, cost_fp)
    return rep


def template_bootstrap(
    msgs: list[Message], pred: Sequence[int], cost_fn: float, cost_fp: float, reps: int = 1000, seed: int = 0
) -> dict:
    """95% intervals from resampling whole test templates with replacement.

    Messages from one template share their wording, so errors arrive in blocks;
    resampling messages one by one would make the intervals far too narrow.
    """
    by_t: dict[str, list[int]] = defaultdict(list)
    for i, m in enumerate(msgs):
        by_t[m.template_id].append(i)
    groups = list(by_t.values())
    y = np.array([m.y for m in msgs])
    yp = np.asarray(pred)
    rng = np.random.default_rng(seed)
    f1s, costs = [], []
    for _ in range(reps):
        idx = np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))])
        r = binary_report(y[idx], yp[idx])
        f1s.append(r["macro_f1"])
        costs.append(cost(r["fn"], r["fp"], r["n"], cost_fn, cost_fp)["per_1000_messages"])
    q = [2.5, 97.5]
    return {
        "macro_f1": [round(float(v), 4) for v in np.percentile(f1s, q)],
        "cost_per_1000": [round(float(v), 1) for v in np.percentile(costs, q)],
        "n_templates": len(groups),
    }


def random_split(msgs: list[Message], test_frac: float, seed: int = 0) -> tuple[list[Message], list[Message]]:
    rng = random.Random(seed)
    idx = list(range(len(msgs)))
    rng.shuffle(idx)
    cut = int(len(idx) * (1 - test_frac))
    return [msgs[i] for i in idx[:cut]], [msgs[i] for i in idx[cut:]]


def evaluate_method(
    name: str,
    make_model: Callable,
    msgs: list[Message],
    *,
    cost_fn: float = 50.0,
    cost_fp: float = 1.0,
    learned: bool = True,
    leakage_check: bool = True,
) -> tuple[dict, object]:
    train, test = split(msgs, "train"), split(msgs, "test")
    y_train = [m.y for m in train]
    if learned:
        p_train_oof = out_of_fold(make_model, train)
    else:
        p_train_oof = make_model().predict_proba([m.text for m in train])
    tuned = best_threshold(y_train, p_train_oof, cost_fn, cost_fp)

    model = make_model().fit([m.text for m in train], y_train)
    p_test = model.predict_proba([m.text for m in test])
    out = {
        "method": name,
        "threshold_tuned_on_train": tuned,
        "test_at_0.5": full_report(test, p_test, 0.5, cost_fn, cost_fp),
        "test_at_tuned": full_report(test, p_test, tuned, cost_fn, cost_fp),
    }
    if learned:
        p_train_fit = model.predict_proba([m.text for m in train])
        out["train_fit_macro_f1"] = binary_report(y_train, [int(p >= 0.5) for p in p_train_fit])["macro_f1"]
    if leakage_check and learned:
        r_train, r_test = random_split(msgs, test_frac=len(test) / len(msgs))
        m2 = make_model().fit([m.text for m in r_train], [m.y for m in r_train])
        p2 = m2.predict_proba([m.text for m in r_test])
        out["random_split_at_0.5"] = binary_report([m.y for m in r_test], [int(p >= 0.5) for p in p2])
    return out, model
