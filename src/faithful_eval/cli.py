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
    from datetime import date

    from faithful_eval import inspect_task, provenance
    from faithful_eval.lock import LockError, verify_lock

    try:
        verify_lock(Path(args.pack_dir), "inputs")
        today = date.fromisoformat(args.date) if args.date else date.today()
        inspect_task.check_log_dir_date(Path(args.log_dir), today)
    except (LockError, ValueError) as e:
        print(e)
        return 1
    commit, dirty = provenance.repo_state()
    if dirty:
        print("refusing to run with uncommitted changes in src/ or config/ (commit them first, so the run "
              "records the code that produced it):\n  " + "\n  ".join(dirty))
        return 1
    print(f"prompt date {today.isoformat()} (to resume this run, pass --date {today.isoformat()} with the same --log-dir)")
    try:
        logs = inspect_task.run_matrix(
            Path(args.pack_dir), inspect_task.load_models(Path(args.models)), args.epochs, Path(args.log_dir),
            batch=not args.no_batch, question_ids=args.questions.split(",") if args.questions else None,
            today=today, git_commit=commit,
        )
    except (LockError, ValueError, RuntimeError) as e:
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


def _blind(args: argparse.Namespace) -> int:
    import json

    from faithful_eval.blind import blind_answers
    from faithful_eval.extract import AnswerRecord
    from faithful_eval.jsonl import read_jsonl, write_jsonl

    src = Path(args.answers)
    blind, key = blind_answers(read_jsonl(src, AnswerRecord), args.seed)
    write_jsonl(src.parent / "blind_answers.jsonl", blind)
    (src.parent / "blind_key.json").write_text(json.dumps(key, indent=2) + "\n")
    print(f"blinded {len(blind)} answers (seed {args.seed}); do not open blind_key.json until grading is validated")
    return 0


def _grading_sheet(args: argparse.Namespace) -> int:
    import json

    from faithful_eval.blind import BlindAnswer, write_grading_sheet
    from faithful_eval.jsonl import read_jsonl

    run = Path(args.run_dir)
    blind = read_jsonl(run / "blind_answers.jsonl", BlindAnswer)
    key = json.loads((run / "blind_key.json").read_text())
    pack = load_pack(Path(args.pack_dir), require_rubrics=True)
    wanted = args.questions.split(",")
    epoch = 1
    fixed_path = Path(args.pack_dir) / "hand_graded.yaml"
    if fixed_path.exists():  # the questions to hand-grade were committed in advance; refuse any others
        import yaml

        fixed = yaml.safe_load(fixed_path.read_text())
        committed = sorted(q for ids in fixed["questions"].values() for q in ids)
        if sorted(wanted) != committed:
            print(f"--questions must match {fixed_path.name}, committed before the run: {','.join(committed)}")
            return 1
        epoch = fixed.get("epoch", 1)
    n = write_grading_sheet(blind, key, pack, wanted, Path(args.out), epoch=epoch)
    print(f"wrote grading sheet for {n} answers to {args.out}")
    return 0


def _grade(args: argparse.Namespace) -> int:
    import asyncio

    from faithful_eval.blind import BlindAnswer
    from faithful_eval.grader import grade_all
    from faithful_eval.jsonl import read_jsonl, write_jsonl
    from faithful_eval.lock import LockError

    pack = load_pack(Path(args.pack_dir), require_rubrics=True)
    blind = read_jsonl(Path(args.blind_answers), BlindAnswer)
    try:
        grades = asyncio.run(grade_all(blind, pack, args.grader, args.concurrency,
                                       reasoning_effort=args.grader_effort, batch=not args.no_batch))
    except LockError as e:
        print(e)
        return 1
    write_jsonl(Path(args.out), grades)
    errors = sum(g.status == "grading_error" for g in grades)
    print(f"graded {len(grades)} answers: {len(grades) - errors} ok, {errors} grading_error")
    return 0


def _validate_grader(args: argparse.Namespace) -> int:
    import asyncio
    import json

    from faithful_eval.blind import BlindAnswer, redact_identity
    from faithful_eval.grader import AnswerGrade, grade_all
    from faithful_eval.jsonl import read_jsonl, write_jsonl
    from faithful_eval.validate import load_known_wrong, read_human_sheet, validate_grader

    run = Path(args.run_dir)
    pack = load_pack(Path(args.pack_dir), require_rubrics=True)
    try:
        human = read_human_sheet(run / "human_sheet.csv", pack)
    except ValueError as e:
        print(e)
        return 1
    ai = read_jsonl(run / "ai_grades.jsonl", AnswerGrade)
    key = json.loads((run / "blind_key.json").read_text())

    known = load_known_wrong(pack)
    kw_grades: list[AnswerGrade] = []
    if known:
        kw_blind = [BlindAnswer(answer_id=f"kw-{k.id}", question_id=k.question_id, text=redact_identity(k.text)) for k in known]
        kw_grades = asyncio.run(grade_all(kw_blind, pack, args.grader,
                                          reasoning_effort=args.grader_effort, batch=not args.no_batch))
        write_jsonl(run / "known_wrong_grades.jsonl", kw_grades)

    second = None
    if args.second_grader:
        human_ids = {h.answer_id for h in human}
        blind = [b for b in read_jsonl(run / "blind_answers.jsonl", BlindAnswer) if b.answer_id in human_ids]
        second = asyncio.run(grade_all(blind, pack, args.second_grader,
                                       reasoning_effort=args.second_grader_effort, batch=not args.no_batch))
        write_jsonl(run / "second_grader_grades.jsonl", second)

    report = validate_grader(human, ai, kw_grades, pack, key, second, known_wrong=known)
    (run / "validation.json").write_text(report.model_dump_json(indent=2) + "\n")
    print(report.model_dump_json(indent=2))
    print(f"passed: {str(report.passed).lower()}")
    return 0 if report.passed else 1


def _report(args: argparse.Namespace) -> int:
    import json

    from faithful_eval.extract import AnswerRecord
    from faithful_eval.grader import AnswerGrade
    from faithful_eval.jsonl import read_jsonl, write_jsonl
    from faithful_eval.lock import LockError
    from faithful_eval.report import build_results, check_run, render_markdown, summarize
    from faithful_eval.validate import ValidationReport

    run = Path(args.run_dir)
    pack = load_pack(Path(args.pack_dir), require_rubrics=True)
    answers = read_jsonl(run / "answers.jsonl", AnswerRecord)
    key = json.loads((run / "blind_key.json").read_text())
    grades = read_jsonl(run / "ai_grades.jsonl", AnswerGrade)
    validation = ValidationReport.model_validate_json((run / "validation.json").read_text())
    try:
        check_run(answers, grades, pack)
    except (LockError, ValueError) as e:
        print(e)
        return 1
    rows = build_results(answers, key, grades, pack)
    write_jsonl(run / "results.jsonl", rows)
    from faithful_eval.analysis import analyze

    (run / "report.md").write_text(render_markdown(summarize(rows), pack, answers, validation, analyze(rows, pack)))
    print(f"wrote {run / 'report.md'} ({len(rows)} results)")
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
    p.add_argument("--questions", help="comma-separated question ids to run (default: all), e.g. for a dry run")
    p.add_argument("--no-batch", action="store_true", help="send requests directly instead of through provider batch APIs")
    p.add_argument("--date", help="date stated in every prompt, YYYY-MM-DD (default: today); pass the original date to resume")
    p.set_defaults(func=_run)

    p = sub.add_parser("extract", help="extract answer records from Inspect logs")
    p.add_argument("log_dir")
    p.add_argument("--pricing")
    p.add_argument("--out", required=True)
    p.set_defaults(func=_extract)

    p = sub.add_parser("blind", help="blind answers before grading")
    p.add_argument("answers")
    p.add_argument("--seed", type=int, required=True)
    p.set_defaults(func=_blind)

    p = sub.add_parser("grading-sheet", help="write the human grading sheet")
    p.add_argument("run_dir")
    p.add_argument("pack_dir")
    p.add_argument("--questions", required=True, help="comma-separated question ids")
    p.add_argument("--out", required=True)
    p.set_defaults(func=_grading_sheet)

    p = sub.add_parser("grade", help="grade blinded answers with an AI grader")
    p.add_argument("blind_answers")
    p.add_argument("pack_dir")
    p.add_argument("--grader", required=True)
    p.add_argument("--grader-effort", help="explicit reasoning effort for the grader, e.g. medium")
    p.add_argument("--no-batch", action="store_true", help="send grading requests directly instead of through batch APIs")
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--out", required=True)
    p.set_defaults(func=_grade)

    p = sub.add_parser("validate-grader", help="check the AI grader against human grades")
    p.add_argument("run_dir")
    p.add_argument("pack_dir")
    p.add_argument("--grader", required=True)
    p.add_argument("--second-grader")
    p.add_argument("--grader-effort", help="explicit reasoning effort for the grader (use the same value as for grade)")
    p.add_argument("--second-grader-effort", help="explicit reasoning effort for the second grader")
    p.add_argument("--no-batch", action="store_true", help="send grading requests directly instead of through batch APIs")
    p.set_defaults(func=_validate_grader)

    p = sub.add_parser("report", help="unblind, summarize and write report.md")
    p.add_argument("run_dir")
    p.add_argument("pack_dir")
    p.set_defaults(func=_report)

    return parser


def main(argv: list[str] | None = None) -> int:
    from dotenv import find_dotenv, load_dotenv

    load_dotenv(find_dotenv(usecwd=True))  # API keys for direct model calls (the grader); never overrides the environment
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
