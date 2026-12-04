"""Command line: generate data, evaluate, classify or explain a message, serve the API."""

from __future__ import annotations

import argparse
import json
import sys

from .detector import LEARNED_METHODS, METHODS, THRESHOLD_MODES
from .evaluate import CALIBRATIONS


def _add_embed_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--embed-model", default=None, help="hub id or local folder for the embedding model")
    p.add_argument(
        "--fake-embeddings",
        action="store_true",
        help="use the hashing stand-in instead of a real model (tests and smoke runs only)",
    )


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(prog="scamdetect", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="write the synthetic data set as JSONL")
    g.add_argument("--out", default="data/messages.jsonl")
    g.add_argument("--variants", type=int, default=12)
    g.add_argument("--seed", type=int, default=0)

    e = sub.add_parser("evaluate", help="run the comparison and write results/")
    e.add_argument("--methods", default="rules,tfidf,embed,llm")
    e.add_argument("--out", default="results")
    e.add_argument("--variants", type=int, default=12)
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--cost-fn", type=float, default=50.0)
    e.add_argument("--cost-fp", type=float, default=1.0)
    e.add_argument(
        "--calibration",
        choices=CALIBRATIONS,
        default="none",
        help="calibrate the learned models' scores on out-of-fold train scores before the threshold "
        "(a comparison of all three is always written)",
    )
    _add_embed_args(e)

    for name, help_ in (("classify", "classify one message"), ("explain", "explain one message")):
        c = sub.add_parser(name, help=help_)
        c.add_argument("text")
        c.add_argument("--method", choices=METHODS, default="tfidf")
        c.add_argument("--threshold", type=float, default=None)
        c.add_argument(
            "--threshold-mode",
            choices=THRESHOLD_MODES,
            default="global",
            help="one cost-tuned threshold for all messages, or one per detected language (en / hi / hinglish)",
        )
        c.add_argument(
            "--calibration",
            choices=CALIBRATIONS,
            default="none",
            help="calibrate the score on out-of-fold train scores before the threshold (tfidf and embed only)",
        )
        c.add_argument("--llm-explain", action="store_true", help="explain through the LLM adapter")
        _add_embed_args(c)

    s = sub.add_parser("serve", help="run the FastAPI app with uvicorn")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)

    args = ap.parse_args(argv)

    if args.cmd == "generate":
        from .generate import generate, write_jsonl

        n = write_jsonl(generate(variants_per_template=args.variants, seed=args.seed), args.out)
        print(f"wrote {n} synthetic messages to {args.out}")
        return 0

    if args.cmd == "evaluate":
        from .report import run, write

        methods = tuple(m.strip() for m in args.methods.split(",") if m.strip())
        res = run(
            methods,
            variants=args.variants,
            seed=args.seed,
            cost_fn=args.cost_fn,
            cost_fp=args.cost_fp,
            embed_model=args.embed_model,
            fake_embeddings=args.fake_embeddings,
            calibration=args.calibration,
        )
        write(res, args.out)
        for name, m in res["methods"].items():
            t = m["test_at_tuned"]
            print(
                f"{name:>6}: macro F1 {t['macro_f1']:.3f}  scam recall {t['scam']['recall']:.3f}  "
                f"FN {t['fn']}  FP {t['fp']}  cost/1000 {t['cost']['per_1000_messages']:g}"
            )
        print(f"wrote {args.out}/metrics.json and {args.out}/RESULTS.md")
        return 0

    if args.cmd in ("classify", "explain"):
        from .detector import Detector

        if args.threshold is not None and args.threshold_mode == "per_language":
            ap.error("--threshold sets one global threshold; it cannot be combined with --threshold-mode per_language")
        if args.calibration != "none" and args.method not in LEARNED_METHODS:
            ap.error(f"--calibration applies to the learned methods ({', '.join(LEARNED_METHODS)}) only")
        det = Detector.build(
            args.method,
            threshold=args.threshold,
            threshold_mode=args.threshold_mode,
            calibration=args.calibration,
            embed_model=args.embed_model,
            fake_embeddings=args.fake_embeddings,
        )
        verdict = det.classify(args.text, with_explanation=True, llm_explain=args.llm_explain)
        if args.cmd == "classify":
            print(json.dumps(verdict.to_dict(), ensure_ascii=False, indent=2))
        else:
            exp = verdict.explanation
            print(f"Verdict: {verdict.label.upper()} (p_scam={verdict.p_scam:.2f}, method={verdict.method})")
            if verdict.threshold_mode == "per_language":
                print(f"Threshold: {verdict.threshold:.2f} for language '{verdict.language}'")
            if exp.red_flags:
                print("Why:")
                for f in exp.red_flags:
                    print(f"  - {f}")
            print("What to do:")
            for a in exp.advice:
                print(f"  - {a}")
        return 0

    if args.cmd == "serve":
        import uvicorn

        uvicorn.run("scamdetect.api:app", host=args.host, port=args.port)
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
