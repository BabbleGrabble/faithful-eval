"""Command-line interface: faithful-eval <subcommand>."""

from __future__ import annotations

import argparse
from pathlib import Path

from faithful_eval.pack import PackError, load_pack


def _validate_pack(args: argparse.Namespace) -> int:
    try:
        p = load_pack(Path(args.pack_dir), require_rubrics=args.require_rubrics)
    except PackError as e:
        print(f"Pack has problems:\n{e}")
        return 1
    print(f"OK: {len(p.questions)} questions, {len(p.sources)} sources, {len(p.rubrics)} rubrics")
    return 0


def _lock(args: argparse.Namespace) -> int:
    from faithful_eval.lock import write_lock, read_lock

    try:
        write_lock(Path(args.pack_dir), args.kind)
    except PackError as e:
        print(f"Pack has problems:\n{e}")
        return 1
    print(f"locked {args.kind}: {read_lock(Path(args.pack_dir), args.kind)['digest'][:12]}")
    return 0


def _verify_lock(args: argparse.Namespace) -> int:
    from faithful_eval.lock import LockError, verify_lock

    try:
        digest = verify_lock(Path(args.pack_dir), args.kind)
    except LockError as e:
        print(e)
        return 1
    print(f"{args.kind} lock OK: {digest[:12]}")
    return 0


def _run(args: argparse.Namespace) -> int:
    from faithful_eval.inspect_task import load_models, run_matrix
    from faithful_eval.lock import LockError

    try:
        logs = run_matrix(Path(args.pack_dir), load_models(Path(args.models)), args.epochs, Path(args.log_dir))
    except LockError as e:
        print(e)
        return 1
    print(f"wrote {len(logs)} logs to {args.log_dir}")
    return 0


def _extract(args: argparse.Namespace) -> int:
    from faithful_eval.extract import extract_answers, load_pricing
    from faithful_eval.jsonl import write_jsonl

    logs = sorted(Path(args.log_dir).glob("*.eval"))
    pricing = load_pricing(Path(args.pricing)) if args.pricing else {}
    rows = extract_answers(logs, pricing)
    write_jsonl(Path(args.out), rows)
    unpriced = sorted({r.model_requested for r in rows if r.cost_usd is None})
    print(
        f"{len(rows)} answers: {sum(r.empty for r in rows)} empty, {sum(r.truncated for r in rows)} truncated, "
        f"{sum(r.errored for r in rows)} errored, {sum(r.cache_read_tokens > 0 for r in rows)} with cache reads"
    )
    print(f"unpriced models: {', '.join(unpriced) if unpriced else 'none'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="faithful-eval",
        description="fAIthful: testing whether AI gets high-stakes rules right",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("validate-pack", help="validate a topic pack")
    p.add_argument("pack_dir")
    p.add_argument("--require-rubrics", action="store_true")
    p.set_defaults(func=_validate_pack)

    for name, func, help_ in (
        ("lock", _lock, "lock a pack's inputs or rubrics"),
        ("verify-lock", _verify_lock, "check a lock still matches"),
    ):
        p = sub.add_parser(name, help=help_)
        p.add_argument("kind", choices=["inputs", "rubrics"])
        p.add_argument("pack_dir")
        p.set_defaults(func=func)

    p = sub.add_parser("run", help="generate answers for every model x config")
    p.add_argument("pack_dir")
    p.add_argument("--models", required=True)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--log-dir", required=True)
    p.set_defaults(func=_run)

    p = sub.add_parser("extract", help="extract answer records from Inspect logs")
    p.add_argument("log_dir")
    p.add_argument("--pricing")
    p.add_argument("--out", required=True)
    p.set_defaults(func=_extract)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
