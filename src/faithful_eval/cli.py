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

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
