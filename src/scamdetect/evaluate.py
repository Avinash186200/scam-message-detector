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
- Per-language thresholds (optional): the same out-of-fold train scores are
  split by language and a threshold is tuned for each language with the same
  cost rule. The language comes from ``lang.detect_language``, never from the
  label, so the test set is routed exactly as a live message would be. The
  result is compared with the global threshold on the same template resamples.
- Calibration (optional): an isotonic or sigmoid (Platt) map from the model
  score to a probability is fit on the same grouped out-of-fold train scores,
  and the threshold is then chosen on calibrated scores with the same cost
  rule. The calibrated train scores used to pick the threshold are cross-fitted
  (fold k is mapped by a calibrator fit on the other folds), so neither the
  calibrator nor the threshold sees a score it was fit on, and test plays no
  part. The map applied to test is fit on all out-of-fold train scores.
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Callable, Sequence

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from .generate import Message, split
from .lang import detect_language
from .templates import LANGUAGES

CLASSES = ("scam", "legit")
CALIBRATIONS = ("none", "isotonic", "sigmoid")


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class Calibrator:
    """Monotone map from a model score to a calibrated probability of "scam".

    ``isotonic`` fits a non-decreasing step function. ``sigmoid`` is Platt
    scaling: a one-feature logistic regression on the logit of the score (for
    a logistic-regression model that logit is its decision value). ``none``
    is the identity, so callers need no special case.
    """

    def __init__(self, kind: str = "none"):
        if kind not in CALIBRATIONS:
            raise ValueError(f"calibration must be one of {CALIBRATIONS}")
        self.kind = kind
        self._model = None

    def fit(self, p: Sequence[float], y: Sequence[int]) -> Calibrator:
        p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=int)
        if self.kind == "isotonic":
            self._model = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip").fit(p, y)
        elif self.kind == "sigmoid":
            # effectively unregularised: two parameters fit on about a thousand scores
            self._model = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(p)[:, None], y)
        return self

    def transform(self, p: Sequence[float]) -> np.ndarray:
        p = np.asarray(p, dtype=float)
        if self.kind == "none":
            return p
        if self._model is None:
            raise RuntimeError("fit the calibrator first")
        if self.kind == "isotonic":
            return self._model.predict(p)
        return self._model.predict_proba(_logit(p)[:, None])[:, 1]


def cross_fit_calibrated(kind: str, y: Sequence[int], p: Sequence[float], folds: Sequence[np.ndarray]) -> np.ndarray:
    """Calibrate each fold's out-of-fold scores with a calibrator fit on the other folds only."""
    y, p = np.asarray(y, dtype=int), np.asarray(p, dtype=float)
    out = p.copy()
    if kind == "none":
        return out
    for va in folds:
        rest = np.ones(len(p), dtype=bool)
        rest[va] = False
        out[va] = Calibrator(kind).fit(p[rest], y[rest]).transform(p[va])
    return out


def brier(y: Sequence[int], p: Sequence[float]) -> float:
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    return float(np.mean((p - y) ** 2)) if len(y) else 0.0


def ece(y: Sequence[int], p: Sequence[float], bins: int = 10) -> float:
    """Expected calibration error: |mean score - share of scams| per equal-width bin, weighted by bin size."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    if not len(y):
        return 0.0
    idx = np.minimum((p * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.sum() * abs(p[m].mean() - y[m].mean())
    return float(total / len(y))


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


def best_thresholds_by_language(
    y: Sequence[int], p: Sequence[float], langs: Sequence[str], cost_fn: float, cost_fp: float, fallback: float
) -> dict[str, float]:
    """One cost-minimising threshold per language; a language with no rows gets ``fallback``."""
    y, p, langs = np.asarray(y), np.asarray(p), np.asarray(langs)
    out = {}
    for lang in LANGUAGES:
        mask = langs == lang
        out[lang] = best_threshold(y[mask], p[mask], cost_fn, cost_fp) if mask.any() else fallback
    return out


def grouped_folds(msgs: list[Message], n_splits: int = 5) -> list[np.ndarray]:
    """Validation indices of the GroupKFold that ``out_of_fold`` uses (same arguments, same folds)."""
    texts = [m.text for m in msgs]
    y = np.array([m.y for m in msgs])
    groups = [m.template_id for m in msgs]
    return [va for _, va in GroupKFold(n_splits=n_splits).split(texts, y, groups)]


def out_of_fold(make_model: Callable, msgs: list[Message], n_splits: int = 5) -> list[float]:
    texts = [m.text for m in msgs]
    y = np.array([m.y for m in msgs])
    groups = [m.template_id for m in msgs]
    oof = np.zeros(len(msgs))
    for tr, va in GroupKFold(n_splits=n_splits).split(texts, y, groups):
        model = make_model().fit([texts[i] for i in tr], y[tr].tolist())
        oof[va] = model.predict_proba([texts[i] for i in va])
    return oof.tolist()


def full_report(
    msgs: list[Message], p: Sequence[float], threshold: float | Sequence[float], cost_fn: float, cost_fp: float
) -> dict:
    """Metrics at one threshold, or at one threshold per message (for per-language thresholds)."""
    y = [m.y for m in msgs]
    if isinstance(threshold, int | float):
        pred = [int(pi >= threshold) for pi in p]
    else:
        pred = [int(pi >= ti) for pi, ti in zip(p, threshold, strict=True)]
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
    y = np.array([m.y for m in msgs])
    yp = np.asarray(pred)
    f1s, costs = [], []
    for idx in _template_resamples(msgs, reps, seed):
        r = binary_report(y[idx], yp[idx])
        f1s.append(r["macro_f1"])
        costs.append(cost(r["fn"], r["fp"], r["n"], cost_fn, cost_fp)["per_1000_messages"])
    q = [2.5, 97.5]
    return {
        "macro_f1": [round(float(v), 4) for v in np.percentile(f1s, q)],
        "cost_per_1000": [round(float(v), 1) for v in np.percentile(costs, q)],
        "n_templates": len({m.template_id for m in msgs}),
    }


def _template_resamples(msgs: list[Message], reps: int, seed: int):
    """Yield message indices for ``reps`` draws of whole templates with replacement."""
    by_t: dict[str, list[int]] = defaultdict(list)
    for i, m in enumerate(msgs):
        by_t[m.template_id].append(i)
    groups = list(by_t.values())
    rng = np.random.default_rng(seed)
    for _ in range(reps):
        yield np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))])


def paired_template_bootstrap(
    msgs: list[Message],
    pred_a: Sequence[int],
    pred_b: Sequence[int],
    cost_fn: float,
    cost_fp: float,
    reps: int = 1000,
    seed: int = 0,
) -> dict:
    """95% intervals for (b - a) on the same template resamples, so two decision rules are compared draw by draw.

    With the same ``seed`` the draws are the ones ``template_bootstrap`` uses.
    """
    y = np.array([m.y for m in msgs])
    a, b = np.asarray(pred_a), np.asarray(pred_b)
    d_f1, d_cost = [], []
    for idx in _template_resamples(msgs, reps, seed):
        ra, rb = binary_report(y[idx], a[idx]), binary_report(y[idx], b[idx])
        ca = cost(ra["fn"], ra["fp"], ra["n"], cost_fn, cost_fp)["per_1000_messages"]
        cb = cost(rb["fn"], rb["fp"], rb["n"], cost_fn, cost_fp)["per_1000_messages"]
        d_f1.append(rb["macro_f1"] - ra["macro_f1"])
        d_cost.append(cb - ca)
    q = [2.5, 97.5]
    d_cost_arr = np.asarray(d_cost)
    return {
        "macro_f1_change": [round(float(v), 4) for v in np.percentile(d_f1, q)],
        "cost_per_1000_change": [round(float(v), 1) for v in np.percentile(d_cost, q)],
        "share_b_cheaper": round(float((d_cost_arr < 0).mean()), 3),
        "share_b_dearer": round(float((d_cost_arr > 0).mean()), 3),
    }


def score_bootstrap(
    msgs: list[Message], p: Sequence[float], pred: Sequence[int], reps: int = 1000, seed: int = 0
) -> dict:
    """95% intervals for scam precision, recall, false-alarm rate, Brier score and ECE, on whole-template resamples.

    Same draws as ``template_bootstrap`` for the same ``seed``.
    """
    y = np.array([m.y for m in msgs])
    p, yp = np.asarray(p, dtype=float), np.asarray(pred)
    vals: dict[str, list[float]] = {k: [] for k in ("precision", "recall", "false_alarm_rate", "brier", "ece")}
    for idx in _template_resamples(msgs, reps, seed):
        r = binary_report(y[idx], yp[idx])
        vals["precision"].append(r["scam"]["precision"])
        vals["recall"].append(r["scam"]["recall"])
        vals["false_alarm_rate"].append(_false_alarm_rate(r))
        vals["brier"].append(brier(y[idx], p[idx]))
        vals["ece"].append(ece(y[idx], p[idx]))
    return {k: [round(float(x), 4) for x in np.percentile(v, [2.5, 97.5])] for k, v in vals.items()}


def _fn_fp(y: np.ndarray, flagged: np.ndarray) -> dict:
    return {"fn": int(((y == 1) & ~flagged).sum()), "fp": int(((y == 0) & flagged).sum())}


def _false_alarm_rate(rep: dict) -> float:
    (tn, fp), _ = rep["confusion"]["matrix"]
    return fp / (tn + fp) if tn + fp else 0.0


def calibration_result(
    train: list[Message],
    test: list[Message],
    p_train_oof: Sequence[float],
    p_test: Sequence[float],
    folds: list[np.ndarray],
    cost_fn: float,
    cost_fp: float,
) -> dict:
    """Compare no calibration with isotonic and sigmoid calibration, each followed by the cost-tuned threshold.

    For each kind: the threshold tuned on cross-fitted calibrated out-of-fold
    train scores, the threshold each fold alone would pick (the stability
    question), held-out metrics with template-bootstrap intervals, Brier score
    and ECE on train (cross-fitted) and test, and a paired comparison with no
    calibration on the same template resamples.

    Two diagnostics that are never used to choose anything: the FN and FP on
    test at each fold's threshold (a scale-free view of how much the fold
    choice matters), and the result at the cost-implied threshold
    ``cost_fp / (cost_fp + cost_fn)``, which is the cost-optimal cut for
    probabilities that are truly calibrated.
    """
    y_tr = np.array([m.y for m in train])
    y_te = np.array([m.y for m in test])
    p_oof, p_te = np.asarray(p_train_oof, dtype=float), np.asarray(p_test, dtype=float)
    out: dict = {}
    pred_none = None
    implied = cost_fp / (cost_fp + cost_fn)
    for kind in CALIBRATIONS:
        cal_oof = cross_fit_calibrated(kind, y_tr, p_oof, folds)
        cal_te = Calibrator(kind).fit(p_oof, y_tr).transform(p_te)
        thr = best_threshold(y_tr, cal_oof, cost_fn, cost_fp)
        pred = (cal_te >= thr).astype(int)
        rep = full_report(test, cal_te.tolist(), thr, cost_fn, cost_fp)
        fold_thr = [best_threshold(y_tr[va], cal_oof[va], cost_fn, cost_fp) for va in folds]
        res = {
            "threshold_tuned_on_train": thr,
            "fold_thresholds": fold_thr,
            "fold_threshold_range": round(max(fold_thr) - min(fold_thr), 2),
            "fold_thresholds_on_test": [_fn_fp(y_te, cal_te >= t) for t in fold_thr],
            "at_cost_implied_threshold": {"threshold": round(implied, 4)} | _fn_fp(y_te, cal_te >= implied),
            "test": rep,
            "test_false_alarm_rate": round(_false_alarm_rate(rep), 4),
            "test_scores_bootstrap_95": score_bootstrap(test, cal_te, pred),
            "brier": {"train_oof": round(brier(y_tr, cal_oof), 4), "test": round(brier(y_te, cal_te), 4)},
            "ece": {"train_oof": round(ece(y_tr, cal_oof), 4), "test": round(ece(y_te, cal_te), 4)},
        }
        if kind == "none":
            pred_none = pred
        else:
            res["vs_none_paired_bootstrap_95"] = paired_template_bootstrap(test, pred_none, pred, cost_fn, cost_fp)
        out[kind] = res
    return out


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
    per_language: bool = False,
    calibration: str = "none",
    compare_calibration: bool = False,
) -> tuple[dict, object]:
    """Score one method on the held-out templates.

    ``calibration`` other than ``"none"`` maps the learned model's scores
    through a calibrator fit on the out-of-fold train scores before every
    threshold (tuned, 0.5 and per-language). ``compare_calibration`` adds a
    ``calibration`` section comparing all three kinds on the raw scores,
    whatever ``calibration`` is. Both need a learned model.
    """
    if calibration not in CALIBRATIONS:
        raise ValueError(f"calibration must be one of {CALIBRATIONS}")
    if (calibration != "none" or compare_calibration) and not learned:
        raise ValueError("calibration needs out-of-fold scores, so it only applies to learned models")
    train, test = split(msgs, "train"), split(msgs, "test")
    y_train = [m.y for m in train]
    folds = grouped_folds(train) if learned else None
    if learned:
        p_train_oof = out_of_fold(make_model, train)
    else:
        p_train_oof = make_model().predict_proba([m.text for m in train])

    model = make_model().fit([m.text for m in train], y_train)
    p_test = model.predict_proba([m.text for m in test])
    cal_section = None
    if compare_calibration:
        cal_section = calibration_result(train, test, p_train_oof, p_test, folds, cost_fn, cost_fp)
    if calibration != "none":
        raw_oof = p_train_oof
        p_train_oof = cross_fit_calibrated(calibration, y_train, raw_oof, folds).tolist()
        p_test = Calibrator(calibration).fit(raw_oof, y_train).transform(p_test).tolist()
    tuned = best_threshold(y_train, p_train_oof, cost_fn, cost_fp)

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
    if per_language:
        out["per_language_threshold"] = per_language_result(
            train, test, p_train_oof, p_test, tuned, cost_fn, cost_fp, folds=folds
        )
    if cal_section is not None:
        out["calibration"] = cal_section
    return out, model


def per_language_result(
    train: list[Message],
    test: list[Message],
    p_train_oof: Sequence[float],
    p_test: Sequence[float],
    global_threshold: float,
    cost_fn: float,
    cost_fp: float,
    folds: list[np.ndarray] | None = None,
) -> dict:
    """Tune one threshold per detected language on the train scores; score test with them.

    ``folds`` (validation indices into ``train``) adds the threshold each fold
    alone would pick, globally and per language: a rough measure of how stable
    the choice is.
    """
    y_train = np.array([m.y for m in train])
    p_oof = np.asarray(p_train_oof)
    lang_train = np.array([detect_language(m.text) for m in train])
    lang_test = [detect_language(m.text) for m in test]
    by_lang = best_thresholds_by_language(y_train, p_oof, lang_train, cost_fn, cost_fp, global_threshold)

    thr_test = [by_lang[lang] for lang in lang_test]
    pred_global = [int(p >= global_threshold) for p in p_test]
    pred_lang = [int(p >= t) for p, t in zip(p_test, thr_test, strict=True)]
    out = {
        "thresholds_tuned_on_train": by_lang,
        "language_detection_accuracy": {
            "train": round(float(np.mean([a == m.lang for a, m in zip(lang_train, train, strict=True)])), 4),
            "test": round(float(np.mean([a == m.lang for a, m in zip(lang_test, test, strict=True)])), 4),
        },
        "test": full_report(test, p_test, thr_test, cost_fn, cost_fp),
        "vs_global_paired_bootstrap_95": paired_template_bootstrap(test, pred_global, pred_lang, cost_fn, cost_fp),
    }
    if folds is not None:
        fold_thr: dict[str, list[float]] = {"global": []} | {lang: [] for lang in LANGUAGES}
        for va in folds:
            fold_thr["global"].append(best_threshold(y_train[va], p_oof[va], cost_fn, cost_fp))
            per_fold = best_thresholds_by_language(
                y_train[va], p_oof[va], lang_train[va], cost_fn, cost_fp, global_threshold
            )
            for lang, t in per_fold.items():
                fold_thr[lang].append(t)
        out["fold_thresholds"] = fold_thr
    return out
