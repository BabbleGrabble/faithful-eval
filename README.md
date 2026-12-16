# fAIthful: testing whether AI gets high-stakes rules right

> fAIthful measures how accurately AI models answer questions. It is not legal, medical or benefits advice.

fAIthful asks AI models realistic questions about rules that affect people's lives. Each answer is graded blind, against a rubric where every point cites an official source. The questions and rubrics for each subject live in a separate **topic pack**, so the same harness can test any rules-based topic. The first topic pack covers California's 2027 Medi-Cal work requirement.

## Install

```bash
uv sync
```

## Topic packs

A topic pack is a folder under `topics/` containing these files:

| File | What it holds |
|---|---|
| `pack.yaml` | areas, failure types, severity definitions, referral targets, disclaimer |
| `questions.yaml` | the questions |
| `sources.yaml` and `sources/*.md` | the official sources, as verbatim snapshots |
| `rubrics.yaml` | must-include and must-not-say points, each with a severity, a source and a verbatim quote |

See `docs/specs/2026-12-15-faithful-eval-design.md` §8.0 for the format.

## Licenses

Code is under the MIT License (`LICENSE`). Topic packs under `topics/` are under CC BY 4.0 (`topics/LICENSE`).
