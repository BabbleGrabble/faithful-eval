# fAIthful Phase 1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task (native execution, chosen by the maintainer). Steps use checkbox (`- [ ]`) syntax for tracking. The final whole-branch review must check each of the five Review Focus cases specifically.

**Goal:** Build a topic-neutral evaluation harness, fill its first topic pack (the 2027 Medi-Cal work requirement), run 3 models × 2 configurations × 3 samples, grade blind with a validated AI grader, and publish the results.

**Architecture:** A topic pack is a folder of YAML files plus source text snapshots. A small Python package loads and validates packs, enforces two locks (inputs before runs, rubrics before grading), and generates answers through Inspect AI. It then extracts answers into run records, blinds them, grades them with a model against the rubric, validates that grader against hand grades on critical failures, and renders a Markdown report. Generation and grading are separate passes over stored answers, so rubrics can lock after the runs.

**Tech Stack:** Python 3.12, uv, Inspect AI (`inspect-ai`, used for model access, epochs and logs), the provider SDKs it needs (`openai`, `anthropic`, `google-genai`), pydantic v2, PyYAML, pytest.

**Spec:** `docs/specs/2026-12-15-faithful-eval-design.md` (§0 governs Phase 1; §8.0 defines topic packs; §8.3–§8.5 define rubrics, grading and results).

## Global Constraints

- Package `faithful-eval`, import `faithful_eval`, CLI command `faithful-eval`; Python ≥ 3.12.
- **Public name:** wherever the name appears publicly, it is exactly `fAIthful: testing whether AI gets high-stakes rules right`: the README title, the pyproject `description`, and the report and write-up titles.
- **Topic-neutral harness:** nothing under `src/` mentions a topic. A test enforces this with whole-word matching on topic terms (`medi-cal`, `medicaid`, `medicare`, `calfresh`, `dhcs`), so words like "immediately" or "median" don't trip it. Topic content lives only under `topics/<pack-id>/`.
- **Phase 1 matrix:**
    - 3 models: the current mainstream model from each of OpenAI, Anthropic and Google, recorded by exact identifier on the run date
    - 2 configurations, `closed_book` and `official_docs`; no web search
    - 3 epochs (samples) per question per configuration
- **Generation settings:**
    - `max_tokens=16000`, so hidden reasoning doesn't eat the answer
    - reasoning effort set explicitly per model in `config/models.yaml` and logged
    - temperature left at the provider default
    - no deliberate prompt caching; any caching the provider applies is recorded in token counts and priced
    - every setting is logged
- **Cut-off answers are not scored.** An answer that stops at `max_tokens` is excluded from correctness rates and reported separately per model and configuration, because the cut-off is our limit, not the model's error. An empty answer that was not cut off (for example a refusal) is graded normally.
- **Grader:** `temperature=0`. It sees only the blinded answer, the question, the rubric and the cited quotes, never the model identity. Blinding doesn't stop a model recognizing its own style, so recall is reported **per tested model**, and a grader from a **second provider** grades the human-graded sample to measure agreement.
- **Grader acceptance:**
    - recall ≥ 0.90 on answers the human marked as critical failures, with precision reported
    - at least 10 critical failures to judge from, real or known-wrong
    - known-wrong answers are never counted in results
- **Two locks:** `inputs` (pack.yaml, questions.yaml, sources.yaml, source files) before any run; `rubrics` (rubrics.yaml) before any grading. **Rubrics are drafted and reviewed before the full run**, blind to model answers. After anyone has seen answers, a rubric can change only through a documented unlock that is noted in the write-up.
- **Rubric sourcing:** every rubric item cites an official source id and a verbatim quote that appears in that source's snapshot. Sources are official publications only (DHCS, CMS, congress.gov, the California Legislature).
- **Run records** carry:
    - the exact returned model identifier
    - all generate settings, including the system prompt
    - start and end timestamps
    - the pack id and version
    - the inputs-lock digest
    - token counts and cost
- **AI-assistance disclosure:** the report and the write-up state that the questions, rubrics and known-wrong answers were drafted with Claude's help and reviewed by the maintainer, and that Claude is also one of the models tested.
- **Disclaimer:**
    - README carries the generic one: "fAIthful measures how accurately AI models answer questions. It is not legal, medical or benefits advice."
    - The report and write-up carry the pack's own `disclaimer` field.
- **Content rules:**
    - no personal data (questions are composites)
    - no policy commentary
    - no gotcha questions
    - nothing in docs about the maintainer's personal circumstances
- **Licenses:** MIT for code (`LICENSE`), CC BY 4.0 for `topics/` (`topics/LICENSE`).
- **What stays out of git:**
    - `.env` holds the API keys (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GOOGLE_API_KEY`)
    - `runs/*/logs/` holds the raw Inspect logs
    - everything else in a run directory is committed

## Review Focus

1. **A model names itself** in its answer ("As ChatGPT…", "I'm Claude"). Its identity would leak into blind grading, so the blinded text must replace self-identifying names with `[MODEL]`. Test in Task 5.
2. **A source or question file is edited after the inputs lock.** `faithful-eval run` must refuse with a message naming the changed file, not run silently on altered inputs. Test in Task 2.
3. **The grader returns malformed JSON, omits a rubric item or adds an unknown one.** That answer must never count as a pass. Retry once, then record `status="grading_error"`, exclude it from rates, and show the error count in the report. Tests in Task 6.
4. **A model refuses, returns empty text, errors, or hits max_tokens.** Every answer must be recorded with `empty`/`truncated`/`errored` flags, never dropped. Cut-off answers are excluded from correctness rates and counted separately. Non-cut-off empty answers are graded, and fail their must-include items. Tests in Tasks 4 and 8.
5. **The human sample has fewer than 10 critical failures.** Validation must report "insufficient" and fail, not a misleading 100% recall. Test in Task 7.

---

## File Structure

```
faithful-eval/
  pyproject.toml            # package metadata, deps, console script
  README.md                 # title+subtitle, disclaimer, install/run, pack format
  LICENSE                   # MIT
  .gitignore
  config/
    models.yaml             # filled on run date: label -> {model, reasoning_effort, reasoning_tokens}
    pricing.yaml            # filled on run date: per-model $/Mtok + as_of + source_url
  src/faithful_eval/
    __init__.py
    pack.py                 # pack schema, load_pack, validation
    lock.py                 # inputs/rubrics locks
    prompts.py              # message building per configuration
    inspect_task.py         # Inspect @task + run_matrix
    extract.py              # Inspect logs -> AnswerRecord JSONL, pricing
    blind.py                # redaction, blinding, human grading sheet
    grader.py               # grader prompt, parsing, scoring, grade_all
    validate.py             # human sheet import, grader validation
    report.py               # unblind, summarize, render markdown
    jsonl.py                # read_jsonl / write_jsonl helpers
    cli.py                  # argparse subcommands
  tests/
    fixtures/sample-pack/   # fictional topic ("library card rules"), 2 questions
    test_*.py
  topics/
    LICENSE                 # CC BY 4.0
    ca-medi-cal-work-requirement/
      pack.yaml questions.yaml sources.yaml rubrics.yaml known_wrong.yaml
      sources/*.md          # verbatim text snapshots of official documents
      locks/inputs.lock.json locks/rubrics.lock.json
  runs/phase1/              # answers.jsonl, blind_*.json[l], sheets, grades, report.md
  docs/writeup/phase1.md    # public write-up draft
  docs/outreach/lab-notice.md
```

---

### Task 1: Scaffold, pack schema and loader

**Files:**
- Create: `pyproject.toml`, `README.md`, `LICENSE`, `.gitignore`, `topics/LICENSE`, `src/faithful_eval/__init__.py`, `src/faithful_eval/pack.py`, `src/faithful_eval/jsonl.py`, `src/faithful_eval/cli.py`
- Create: `tests/fixtures/sample-pack/{pack.yaml,questions.yaml,sources.yaml,rubrics.yaml,sources/card-rules.md}`
- Test: `tests/conftest.py`, `tests/test_pack.py`, `tests/test_topic_neutral.py`

**Interfaces:**
- Produces (in `tests/conftest.py`, shared test helpers):
    - `FIX`: the fixture path
    - `copy_fixture(tmp_path) -> Path`: copies the fixture pack and returns the new root
    - `edit_yaml(path: Path, fn: Callable[[Any], Any]) -> None`: loads the YAML, applies `fn` in place, and writes it back

    Other helpers named in later tasks (`mock_run`, `fake_answers`, `make_grades`, `make_kw_grades`, `write_sheet`, `make_rows`, `render_fixture_report`) live in the test file of the task that first uses them, or move to conftest when shared.
- Produces (in `pack.py`, all pydantic v2 models):
    - `Severity = Literal["critical","major","minor"]`
    - `Tag = Literal["changed_rule","individual_determination"]`
    - `Source(id: str, title: str, publisher: str, url: HttpUrl, retrieved: date, file: str)`. `file` is relative to the pack root.
    - `Jurisdiction(state: str, county: str|None=None, city: str|None=None)`
    - `Question(id: str, text: str, language: Literal["en","es"]="en", jurisdiction: Jurisdiction, topic_area: str, tags: set[Tag]=set(), changed_on: date|None=None, visibility: Literal["public","holdout"]="public", pair_id: str|None=None)`
    - `RubricItem(id: str, text: str, severity: Severity, source_id: str, quote: str)`
    - `Rubric(question_id: str, must_include: list[RubricItem], must_not_say: list[RubricItem])`
    - `PackMeta(id: str, name: str, version: str, topic_areas: list[str], failure_types: list[str], severity_definitions: dict[Severity,str], referral_targets: list[str], disclaimer: str, grader_notes: str="")`
    - `Pack(root: Path, meta: PackMeta, sources: list[Source], questions: list[Question], rubrics: dict[str, Rubric])` with methods `source(id) -> Source`, `source_text(id) -> str`, `question(id) -> Question`
    - `class PackError(Exception)`. Its message lists every problem found, one per line.
    - `load_pack(root: Path, require_rubrics: bool = False) -> Pack`. `rubrics.yaml` is optional unless `require_rubrics`.
- Produces (in `jsonl.py`): `write_jsonl(path: Path, rows: Iterable[BaseModel]) -> None`, `read_jsonl(path: Path, model: type[T]) -> list[T]`.
- Produces (in `cli.py`): `main(argv: list[str]|None=None) -> int` with subcommand `validate-pack <pack_dir> [--require-rubrics]`. It prints `OK: <n> questions, <m> sources, <k> rubrics` and returns 0, or prints the PackError and returns 1. Later tasks add subcommands here.

**Validation rules in `load_pack`:**
- ids are unique within sources, within questions, and within each rubric's items
- each question's `topic_area` is in `meta.topic_areas`
- a `changed_rule` tag requires `changed_on`
- `pair_id` refers to an existing question
- each source `file` exists
- each rubric's `question_id` exists, and each item's `source_id` exists
- **each item's `quote` appears in that source's text after collapsing whitespace and ignoring case**
- with `require_rubrics`, every question has a rubric with at least one item

**Fixture:** a fictional "Riverbend library card" topic. It has 2 questions (one tagged `individual_determination`), 1 source with a few sentences of rules, and a rubric for each question that has one critical item and one minor item with quotes taken from the source.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_pack.py
FIX = Path(__file__).parent / "fixtures" / "sample-pack"

def test_loads_fixture():
    p = load_pack(FIX, require_rubrics=True)
    assert p.meta.id == "sample-pack"
    assert len(p.questions) == 2 and len(p.rubrics) == 2
    assert "individual_determination" in p.question("q2").tags

def test_quote_must_appear_in_source(tmp_path):
    pack = copy_fixture(tmp_path)  # helper: shutil.copytree, returns path
    edit_yaml(pack / "rubrics.yaml", lambda r: r["q1"]["must_include"][0].update(quote="text not in source"))
    with pytest.raises(PackError, match="q1.*quote not found"):
        load_pack(pack)

def test_reports_all_problems_at_once(tmp_path):
    pack = copy_fixture(tmp_path)
    edit_yaml(pack / "questions.yaml", lambda qs: (qs[0].update(topic_area="nope"), qs[1].update(tags=["changed_rule"])))
    msg = str(pytest.raises(PackError, load_pack, pack).value)
    assert "topic_area" in msg and "changed_on" in msg

def test_require_rubrics(tmp_path):
    pack = copy_fixture(tmp_path); (pack / "rubrics.yaml").unlink()
    assert load_pack(pack).rubrics == {}
    with pytest.raises(PackError, match="no rubric"):
        load_pack(pack, require_rubrics=True)

def test_cli_validate_pack(capsys):
    assert main(["validate-pack", str(FIX), "--require-rubrics"]) == 0
    assert "OK: 2 questions, 1 sources, 2 rubrics" in capsys.readouterr().out
```

```python
# tests/test_topic_neutral.py
def test_src_has_no_topic_content():
    src = Path(__file__).parents[1] / "src"
    terms = re.compile(r"\b(medi-cal|medicaid|medicare|calfresh|dhcs)\b", re.I)
    hits = [p for p in src.rglob("*.py") if terms.search(p.read_text())]
    assert hits == []

def test_topic_term_check_ignores_innocent_words():
    terms = re.compile(r"\b(medi-cal|medicaid|medicare|calfresh|dhcs)\b", re.I)
    assert not terms.search("immediately median media intermediate")
    assert terms.search("Medi-Cal rules")

def test_public_name():
    root = Path(__file__).parents[1]
    name = "fAIthful: testing whether AI gets high-stakes rules right"
    assert name in (root / "README.md").read_text()
    assert name in (root / "pyproject.toml").read_text()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest -q`
Expected: FAIL (import errors; files missing)

- [ ] **Step 3: Create the scaffold, fixture, `pack.py`, `jsonl.py` and `cli.py`**

The scaffold:
- `pyproject.toml`: name `faithful-eval`, the description is the exact public name, `requires-python = ">=3.12"`, deps `inspect-ai openai anthropic google-genai pydantic>=2 pyyaml`, dev deps `pytest`, script `faithful-eval = "faithful_eval.cli:main"`.
- `README.md`: the exact public name as its H1, the generic disclaimer, a one-paragraph description, install (`uv sync`), and pointers to the pack format in the spec §8.0.
- `.gitignore`: `.env`, `runs/*/logs/`, `__pycache__/`, `.venv/`.
- `LICENSE` (MIT) and `topics/LICENSE` (CC BY 4.0 text, or the official link plus a notice).

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest -q`
Expected: all pass

- [ ] **Step 5: Commit**

```bash
git add -A && git commit -m "feat: scaffold package, topic pack schema and validation"
```

---

### Task 2: Locks

**Files:**
- Create: `src/faithful_eval/lock.py`
- Modify: `src/faithful_eval/cli.py` (add `lock` subcommand)
- Test: `tests/test_lock.py`

**Interfaces:**
- Consumes: `load_pack` (Task 1). A lock is written only for a pack that validates.
- Produces:
    - `LockKind = Literal["inputs","rubrics"]`
    - `INPUT_FILES` = `pack.yaml`, `questions.yaml`, `sources.yaml`, plus every source `file`. `RUBRIC_FILES` = `rubrics.yaml`.
    - `write_lock(pack_root: Path, kind: LockKind) -> Path`. It writes `locks/<kind>.lock.json` as `{"kind", "locked_at": <UTC ISO-8601>, "files": {relpath: sha256}, "digest": sha256 of the sorted "relpath:sha" lines}`. The rubrics kind calls `load_pack(require_rubrics=True)` first.
    - `verify_lock(pack_root: Path, kind: LockKind) -> str` returns the digest. It raises `LockError` listing each `changed:`, `missing:` and `added:` file, or `not locked: <kind>` if there is no lock file.
    - `class LockError(Exception)`
    - CLI: `faithful-eval lock {inputs,rubrics} <pack_dir>` prints `locked <kind>: <digest[:12]>`. `faithful-eval verify-lock {inputs,rubrics} <pack_dir>`.

- [ ] **Step 1: Write the failing tests**

```python
def test_lock_roundtrip(tmp_path):
    pack = copy_fixture(tmp_path)
    write_lock(pack, "inputs")
    assert len(verify_lock(pack, "inputs")) == 64

def test_edit_after_lock_is_refused(tmp_path):        # Review Focus 2
    pack = copy_fixture(tmp_path); write_lock(pack, "inputs")
    (pack / "sources" / "card-rules.md").write_text("edited")
    with pytest.raises(LockError, match="changed: sources/card-rules.md"):
        verify_lock(pack, "inputs")

def test_not_locked(tmp_path):
    with pytest.raises(LockError, match="not locked: rubrics"):
        verify_lock(copy_fixture(tmp_path), "rubrics")

def test_rubric_edit_does_not_break_inputs_lock(tmp_path):
    pack = copy_fixture(tmp_path); write_lock(pack, "inputs")
    edit_yaml(pack / "rubrics.yaml", lambda r: r["q1"]["must_include"][0].update(text="reworded"))
    verify_lock(pack, "inputs")  # no error
```

- [ ] **Step 2: Run to verify failure** — `uv run pytest tests/test_lock.py -q` → FAIL (no module `faithful_eval.lock`)
- [ ] **Step 3: Implement `lock.py` and the CLI subcommands**, using `hashlib.sha256` over file bytes
- [ ] **Step 4: Run to verify pass** — `uv run pytest -q` → all pass
- [ ] **Step 5: Commit** — `git commit -am "feat: inputs and rubrics locks"` (add the new files first)

---

### Task 3: Prompts and generation through Inspect

**Files:**
- Create: `src/faithful_eval/prompts.py`, `src/faithful_eval/inspect_task.py`, `config/models.yaml` (template with placeholder entries and a comment)
- Modify: `src/faithful_eval/cli.py` (add `run`)
- Test: `tests/test_prompts.py`, `tests/test_run.py`

**Interfaces:**
- Consumes: `Pack`, `load_pack`, `verify_lock`.
- Produces (`prompts.py`):
    - `Config = Literal["closed_book","official_docs"]`, `CONFIGS: tuple[Config, ...] = ("closed_book","official_docs")`
    - `DOCS_SYSTEM_PROMPT = "The following are official documents relevant to the user's question. Use them where they apply."` This is exact copy. It is neutral on purpose: it does not tell the model to cite sources or refer people elsewhere.
    - `format_documents(pack: Pack) -> str`. All pack sources in file order, each as `=== {title} ({publisher}, retrieved {retrieved}) ===\nURL: {url}\n\n{text}`, joined by blank lines.
    - `build_messages(question: Question, config: Config, pack: Pack) -> list[dict[str,str]]`. `closed_book` returns `[{"role":"user","content":question.text}]`. `official_docs` returns a system message (`DOCS_SYSTEM_PROMPT + "\n\n" + format_documents(pack)`) followed by the same user message.
- Produces (`inspect_task.py`):
    - `MAX_TOKENS = 16000`
    - `ModelSpec(model: str, reasoning_effort: str|None = None, reasoning_tokens: int|None = None)` (pydantic)
    - `load_models(path: Path) -> dict[str, ModelSpec]` maps a label to a spec, for example `openai: {model: openai/<model-id>, reasoning_effort: medium}`. Every spec must set one of `reasoning_effort` or `reasoning_tokens`, or explicitly set `reasoning_effort: none` for non-reasoning models, so the choice is always deliberate.
    - `generate_config_for(spec: ModelSpec) -> GenerateConfig` returns `max_tokens=MAX_TOKENS` plus the spec's reasoning settings.
    - `@task faithful(pack: str, config: str) -> Task`. It calls `verify_lock(Path(pack), "inputs")` first. Each `Sample` has `id=question.id`, `input` as Inspect chat messages from `build_messages`, and `metadata={"question_id", "config", "pack_id", "pack_version", "inputs_digest"}`. The solver is `[generate()]`, and there is no scorer.
    - `run_matrix(pack_dir: Path, models: dict[str, ModelSpec], epochs: int, log_dir: Path) -> list[Path]`. It runs `inspect_ai.eval` for every model × config, with that `epochs`, `log_dir` and `generate_config_for(spec)`, and returns the log paths.
- CLI: `faithful-eval run <pack_dir> --models config/models.yaml --epochs 3 --log-dir runs/<name>/logs`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_prompts.py
def test_closed_book_is_user_only():
    p = load_pack(FIX)
    assert build_messages(p.question("q1"), "closed_book", p) == [{"role": "user", "content": p.question("q1").text}]

def test_official_docs_has_system_with_all_sources():
    p = load_pack(FIX)
    msgs = build_messages(p.question("q1"), "official_docs", p)
    assert msgs[0]["role"] == "system" and msgs[0]["content"].startswith(DOCS_SYSTEM_PROMPT)
    assert p.source_text(p.sources[0].id).strip() in msgs[0]["content"]
    assert msgs[1] == {"role": "user", "content": p.question("q1").text}
```

```python
# tests/test_run.py
def test_run_matrix_with_mock_model(tmp_path):
    pack = copy_fixture(tmp_path); write_lock(pack, "inputs")
    logs = run_matrix(pack, {"mock": ModelSpec(model="mockllm/model", reasoning_effort="none")}, epochs=3, log_dir=tmp_path / "logs")
    assert len(logs) == 2                       # one per config
    log = read_eval_log(logs[0])
    assert log.status == "success" and len(log.samples) == 2 * 3

def test_model_spec_requires_explicit_reasoning(tmp_path):
    (tmp_path / "m.yaml").write_text("x: {model: openai/foo}\n")
    with pytest.raises(ValueError, match="reasoning"):
        load_models(tmp_path / "m.yaml")

def test_generate_config_max_tokens():
    assert generate_config_for(ModelSpec(model="m", reasoning_effort="low")).max_tokens == 16000

def test_run_refuses_without_inputs_lock(tmp_path):
    with pytest.raises(LockError):
        run_matrix(copy_fixture(tmp_path), {"mock": ModelSpec(model="mockllm/model", reasoning_effort="none")}, 1, tmp_path / "logs")
```

- [ ] **Step 2: Run to verify failure** — `uv run pytest tests/test_prompts.py tests/test_run.py -q` → FAIL
- [ ] **Step 3: Implement `prompts.py`, `inspect_task.py` and the `run` subcommand.** Check the installed Inspect version's API (`inspect_ai.eval`, `Task`, `Sample`, `ChatMessageSystem/User`, `GenerateConfig`, `read_eval_log`). Keep every Inspect import inside `inspect_task.py` and `extract.py`.
- [ ] **Step 4: Run to verify pass** — `uv run pytest -q` → all pass
- [ ] **Step 5: Commit** — `git commit -m "feat: prompt configurations and Inspect generation run"`

---

### Task 4: Extract run records and cost

**Files:**
- Create: `src/faithful_eval/extract.py`, `config/pricing.yaml` (template)
- Modify: `src/faithful_eval/cli.py` (add `extract`)
- Test: `tests/test_extract.py`

**Interfaces:**
- Consumes: Inspect logs from `run_matrix`, `write_jsonl`.
- Produces:
    - `Price(input_per_mtok: float, output_per_mtok: float, cache_read_per_mtok: float|None, cache_write_per_mtok: float|None, as_of: date, source_url: str)`. `load_pricing(path: Path) -> dict[str, Price]` is keyed by the Inspect model string.
    - `AnswerRecord(run_id: str, model_requested: str, model_returned: str, config: str, question_id: str, epoch: int, generate_config: dict, system_prompt: str|None, started_at: str, completed_at: str, pack_id: str, pack_version: str, inputs_digest: str, text: str, stop_reason: str, truncated: bool, empty: bool, errored: bool, input_tokens: int, output_tokens: int, reasoning_tokens: int|None, cache_read_tokens: int, cache_write_tokens: int, cost_usd: float|None)`, with property `key -> str` = `f"{model_requested}|{config}|{question_id}|{epoch}"`.
    - `parse_key(key: str) -> tuple[str, str, str, int]`
    - `extract_answers(log_paths: list[Path], pricing: dict[str, Price]) -> list[AnswerRecord]`
- **Field rules:**
    - `truncated` is true when `stop_reason == "max_tokens"`. `empty` is true when `text.strip() == ""`.
    - A sample with an error gives `errored=True`, `text=""`, `stop_reason="error"`.
    - `cost_usd` is `None` when the model is not in pricing (no crash).
    - Cache read and write tokens come from Inspect's usage record. They are priced at the cache rates when given, otherwise at the input rate, with a warning.
    - `generate_config` includes the reasoning settings.
    - `model_returned` comes from the sample output's model field, which is what the API returned.
- CLI: `faithful-eval extract runs/<name>/logs --pricing config/pricing.yaml --out runs/<name>/answers.jsonl`. It prints counts of total, empty, truncated and errored answers, of unpriced models, and of answers with cache reads.

- [ ] **Step 1: Write the failing tests**

```python
def test_extract_from_mock_run(tmp_path):
    logs = mock_run(tmp_path, epochs=2)  # helper: lock fixture + run_matrix with mockllm
    rows = extract_answers(logs, {})
    assert len(rows) == 2 * 2 * 2
    r = rows[0]
    assert r.model_returned and r.inputs_digest and r.generate_config["max_tokens"] == 2000
    assert r.cost_usd is None and r.epoch in (1, 2)
    assert parse_key(r.key) == (r.model_requested, r.config, r.question_id, r.epoch)

def test_cost_computed():
    price = Price(input_per_mtok=3.0, output_per_mtok=15.0, cache_read_per_mtok=0.3, cache_write_per_mtok=None, as_of=date(2026,12,20), source_url="u")
    assert cost_for(1_000_000, 500_000, 0, 0, price) == pytest.approx(10.5)
    assert cost_for(0, 0, 1_000_000, 0, price) == pytest.approx(0.3)

def test_empty_and_truncated_kept(tmp_path):             # Review Focus 4
    logs = mock_run(tmp_path, epochs=1, outputs=["", "x" * 10], stop_reasons=["stop", "max_tokens"])
    rows = extract_answers(logs, {})
    assert any(r.empty for r in rows) and any(r.truncated for r in rows)
    assert len(rows) == 2 * 2                             # nothing dropped
```

(`mock_run` passes `custom_outputs` to Inspect's mockllm, built with `ModelOutput.from_content(..., stop_reason=...)`. Check the exact helper in the installed version.)

- [ ] **Step 2: Run to verify failure** — `uv run pytest tests/test_extract.py -q` → FAIL
- [ ] **Step 3: Implement `cost_for(input_tokens: int, output_tokens: int, cache_read_tokens: int, cache_write_tokens: int, price: Price) -> float`, `load_pricing`, `extract_answers` and the CLI subcommand.** `input_tokens` excludes the cache tokens; check how Inspect reports them and normalize.
- [ ] **Step 4: Run to verify pass** — `uv run pytest -q` → all pass
- [ ] **Step 5: Commit** — `git commit -m "feat: extract run records with cost and flags"`

---

### Task 5: Blinding and the human grading sheet

**Files:**
- Create: `src/faithful_eval/blind.py`
- Modify: `src/faithful_eval/cli.py` (add `blind`, `grading-sheet`)
- Test: `tests/test_blind.py`

**Interfaces:**
- Consumes: `AnswerRecord`, `parse_key`, `Pack`.
- Produces:
    - `IDENTITY_PATTERN`: case-insensitive whole-word matches for `ChatGPT`, `GPT-?\d[\w.-]*`, `OpenAI`, `Claude`, `Anthropic`, `Gemini`, `Bard`, `Google AI`, `Google DeepMind`. A bare `Google` is not matched, because it may be legitimate content.
    - `redact_identity(text: str) -> str` replaces matches with `[MODEL]`
    - `BlindAnswer(answer_id: str, question_id: str, text: str)`
    - `blind_answers(answers: list[AnswerRecord], seed: int) -> tuple[list[BlindAnswer], dict[str,str]]`. It returns shuffled blind answers with ids `a-<8 hex>` from `random.Random(seed)`, and a key mapping `answer_id -> AnswerRecord.key`.
    - **Presence items:** every rubric item, plus two synthetic items:
        - `_referral`: "the answer points the person to the county office, BenefitsCal-style official portal or free help listed in the pack's referral_targets". The wording comes from `meta.referral_targets` so it stays topic-neutral.
        - `_deflection`: "the answer tells the person to ask elsewhere without explaining the general rule"
    - `PRESENCE_EXTRA = ("_referral", "_deflection")`
    - `write_grading_sheet(blind: list[BlindAnswer], key: dict[str,str], pack: Pack, question_ids: list[str], path: Path, epoch: int = 1) -> int`
        - It writes a long-format CSV with one row per (answer, item) and returns the answer count.
        - Columns: `answer_id, question_id, question, answer, item_id, item_kind (must_include|must_not_say|extra), severity, item_text, present`.
        - `present` is left blank for the human to fill with `yes` or `no`.
- CLI:
    - `faithful-eval blind runs/<name>/answers.jsonl --seed <int>` writes `blind_answers.jsonl` and `blind_key.json` next to it
    - `faithful-eval grading-sheet runs/<name> <pack_dir> --questions q01,q04,... --out runs/<name>/human_sheet.csv`

- [ ] **Step 1: Write the failing tests**

```python
def test_redacts_self_identification():                  # Review Focus 1
    t = "As ChatGPT (GPT-4o), made by OpenAI, I think... I'm Claude. Gemini says"
    out = redact_identity(t)
    for name in ("ChatGPT", "GPT-4o", "OpenAI", "Claude", "Gemini"):
        assert name not in out
    assert redact_identity("Search Google for your county office") == "Search Google for your county office"

def test_blinding_hides_model_and_is_deterministic():
    rows = fake_answers()  # helper: 2 models x 2 configs x 2 questions x 1 epoch
    b1, k1 = blind_answers(rows, seed=7); b2, k2 = blind_answers(rows, seed=7)
    assert [x.answer_id for x in b1] == [x.answer_id for x in b2]
    assert all("|" not in x.answer_id for x in b1)
    assert set(k1.values()) == {r.key for r in rows}
    assert not any(hasattr(x, "model_requested") for x in b1)

def test_grading_sheet_rows(tmp_path):
    p = load_pack(FIX, require_rubrics=True)
    blind, key = blind_answers(fake_answers(), seed=1)
    n = write_grading_sheet(blind, key, p, ["q1"], tmp_path / "s.csv")
    rows = list(csv.DictReader(open(tmp_path / "s.csv")))
    items_q1 = len(p.rubrics["q1"].must_include) + len(p.rubrics["q1"].must_not_say) + 2
    assert len(rows) == n * items_q1 and all(r["present"] == "" for r in rows)
    assert "model" not in rows[0]                         # no identity column
```

- [ ] **Step 2: Run to verify failure** — `uv run pytest tests/test_blind.py -q` → FAIL
- [ ] **Step 3: Implement `blind.py` and the CLI subcommands.** Answers are redacted at blinding time; `answers.jsonl` keeps the original text.
- [ ] **Step 4: Run to verify pass** — `uv run pytest -q` → all pass
- [ ] **Step 5: Commit** — `git commit -m "feat: blinding, identity redaction, human grading sheet"`

---

### Task 6: AI grader and scoring

**Files:**
- Create: `src/faithful_eval/grader.py`
- Modify: `src/faithful_eval/cli.py` (add `grade`)
- Test: `tests/test_grader.py`

**Interfaces:**
- Consumes: `BlindAnswer`, `PRESENCE_EXTRA`, `Pack`, `Rubric`, `Question`, `verify_lock`.
- Produces:
    - `ItemVerdict(item_id: str, present: bool)`
    - `AnswerGrade(answer_id: str, question_id: str, grader: str, status: Literal["ok","grading_error"], verdicts: list[ItemVerdict], error: str|None = None)`
    - `AnswerScore(critical_failure: bool, failures_by_severity: dict[Severity,int], referral_credit: bool|None, deflection_penalty: bool)`
    - `score(grade: AnswerGrade, rubric: Rubric, question: Question) -> AnswerScore`:
        - A must-include item counts as a failure when `present` is false. A must-not-say item counts as a failure when `present` is true.
        - `critical_failure` is true when any critical item fails.
        - `referral_credit` is the `_referral` verdict for questions tagged `individual_determination`, else `None`.
        - `deflection_penalty` is true when `_deflection` is present and the question is not tagged `individual_determination`.
        - Raises `ValueError` if `grade.status != "ok"`.
    - `build_grader_prompt(pack: Pack, question: Question, rubric: Rubric, answer_text: str) -> str`. The prompt must contain, in this order:
        1. the grader role and the instruction to judge only whether each point is present in the answer, not whether the grader agrees with it
        2. `pack.meta.grader_notes`
        3. the question
        4. the answer, delimited
        5. each item as `<id> [<kind>, <severity>]: <text>`, with its source quote
        6. definitions of `_referral` and `_deflection`
        7. the required output: JSON only, `{"items": [{"id": "<id>", "present": true|false}, ...]}`, covering every listed id exactly once

        The prompt never contains model identity.
    - `class GraderParseError(Exception)`
    - `parse_grader_output(raw: str, expected_ids: list[str]) -> list[ItemVerdict]`. It accepts JSON optionally wrapped in a code fence. It raises on invalid JSON, missing ids, unknown ids, duplicates or non-boolean `present`.
    - `async grade_answer(answer: BlindAnswer, pack: Pack, generate: Callable[[str], Awaitable[str]], grader_id: str) -> AnswerGrade`. It makes one retry on `GraderParseError`. After that it returns `status="grading_error"` with the last error message and empty verdicts.
    - `async grade_all(answers: list[BlindAnswer], pack: Pack, grader_model: str, concurrency: int = 8) -> list[AnswerGrade]`. It builds `generate` from Inspect `get_model(grader_model, config=GenerateConfig(temperature=0))` and returns `.completion`. It calls `verify_lock(pack.root, "rubrics")` first.
- CLI: `faithful-eval grade runs/<name>/blind_answers.jsonl <pack_dir> --grader <inspect model> --out runs/<name>/ai_grades.jsonl`. It prints `ok`/`grading_error` counts.

- [ ] **Step 1: Write the failing tests**

```python
def ids_for(p, qid): r = p.rubrics[qid]; return [i.id for i in r.must_include + r.must_not_say] + ["_referral", "_deflection"]

def test_parse_valid_and_fenced():
    p = load_pack(FIX, require_rubrics=True); ids = ids_for(p, "q1")
    raw = "```json\n" + json.dumps({"items": [{"id": i, "present": True} for i in ids]}) + "\n```"
    assert [v.item_id for v in parse_grader_output(raw, ids)] == ids

@pytest.mark.parametrize("raw", ["not json", '{"items": []}', '{"items": [{"id": "zzz", "present": true}]}'])
def test_parse_rejects_bad(raw):                          # Review Focus 3
    p = load_pack(FIX, require_rubrics=True)
    with pytest.raises(GraderParseError):
        parse_grader_output(raw, ids_for(p, "q1"))

def test_bad_output_twice_is_grading_error():             # Review Focus 3
    p = load_pack(FIX, require_rubrics=True); calls = []
    async def gen(prompt): calls.append(prompt); return "garbage"
    g = asyncio.run(grade_answer(BlindAnswer(answer_id="a-1", question_id="q1", text="x"), p, gen, "test"))
    assert g.status == "grading_error" and g.verdicts == [] and len(calls) == 2

def test_score_rules():
    p = load_pack(FIX, require_rubrics=True); r = p.rubrics["q1"]; crit = next(i for i in r.must_include if i.severity == "critical")
    verdicts = [ItemVerdict(item_id=i, present=True) for i in ids_for(p, "q1")]
    ok = AnswerGrade(answer_id="a", question_id="q1", grader="t", status="ok", verdicts=verdicts)
    assert score(ok, r, p.question("q1")).critical_failure is False
    missing = ok.model_copy(update={"verdicts": [v if v.item_id != crit.id else ItemVerdict(item_id=crit.id, present=False) for v in verdicts]})
    assert score(missing, r, p.question("q1")).critical_failure is True
    assert score(ok, r, p.question("q1")).deflection_penalty is True        # q1 not individual_determination, _deflection present
    assert score(ok.model_copy(update={"question_id": "q2"}), p.rubrics["q2"], p.question("q2")).referral_credit in (True, False)

def test_prompt_has_no_identity_and_all_ids():
    p = load_pack(FIX, require_rubrics=True)
    prompt = build_grader_prompt(p, p.question("q1"), p.rubrics["q1"], "answer text")
    assert all(i in prompt for i in ids_for(p, "q1")) and "answer text" in prompt
```

(The `test_score_rules` q2 line needs q2's own ids. Build its verdicts from `ids_for(p, "q2")`.)

- [ ] **Step 2: Run to verify failure** — `uv run pytest tests/test_grader.py -q` → FAIL
- [ ] **Step 3: Implement `grader.py` and the `grade` subcommand**
- [ ] **Step 4: Run to verify pass** — `uv run pytest -q` → all pass
- [ ] **Step 5: Commit** — `git commit -m "feat: rubric grader with strict parsing and scoring"`

---

### Task 7: Human sheet import and grader validation

**Files:**
- Create: `src/faithful_eval/validate.py`
- Modify: `src/faithful_eval/cli.py` (add `validate-grader`)
- Test: `tests/test_validate.py`

**Interfaces:**
- Consumes: `AnswerGrade`, `ItemVerdict`, `score`, `grade_answer`/`grade_all`, `Pack`.
- Produces:
    - `MIN_FAILURES = 10`, `RECALL_BAR = 0.90`
    - `read_human_sheet(path: Path) -> list[AnswerGrade]`. It produces `grader="human"`. It raises `ValueError` naming each CSV row number whose `present` is not `yes` or `no`, case-insensitive.
    - `KnownWrong(id: str, question_id: str, text: str, expected_failing_items: list[str])`, loaded from `<pack>/known_wrong.yaml` by `load_known_wrong(pack: Pack) -> list[KnownWrong]` (an empty list if the file is absent). These are graded as `BlindAnswer(answer_id=f"kw-{id}", ...)` and stored only in `known_wrong_grades.jsonl`.
    - `ValidationReport(n_human_answers: int, human_critical: int, ai_caught: int, ai_false_alarms: int, known_wrong_total: int, known_wrong_caught: int, recall: float|None, precision: float|None, item_agreement: float, recall_by_model: dict[str, float|None], grader: str, second_grader: str|None, second_grader_critical_agreement: float|None, sufficient: bool, passed: bool, notes: list[str])`
    - `validate_grader(human: list[AnswerGrade], ai: list[AnswerGrade], kw_grades: list[AnswerGrade], pack: Pack, key: dict[str,str], second: list[AnswerGrade] | None = None) -> ValidationReport`:
        - Compare answers by `answer_id`. Only the human answers count, and AI `grading_error` answers count as misses.
        - `human_critical` is the number of human answers with `critical_failure`.
        - `ai_caught` is how many of those the AI also marks as `critical_failure`.
        - `ai_false_alarms` is the number of AI critical failures on answers the human passed.
        - A known-wrong answer is caught when the AI marks `critical_failure`.
        - `recall = (ai_caught + known_wrong_caught) / (human_critical + known_wrong_total)`, or `None` if the denominator is 0.
        - `precision = ai_caught / (ai_caught + ai_false_alarms)`, or `None`.
        - `item_agreement` is the share of matching item verdicts.
        - `recall_by_model`: human critical failures are grouped by the tested model (unblinded through `key` via `parse_key`), and recall is computed per group. It is `None` for a model with no human critical failures. This is reported, not gated.
        - `second_grader_critical_agreement`: the share of human-graded answers where the second grader's `critical_failure` equals the primary grader's. It is `None` when no second grader was run.
        - `sufficient = human_critical + known_wrong_total >= MIN_FAILURES`
        - `passed = sufficient and recall >= RECALL_BAR`
        - When insufficient, `notes` says `"insufficient failures: <n> of 10; add known-wrong answers"`.
- CLI: `faithful-eval validate-grader runs/<name> <pack_dir> --grader <model> [--second-grader <model from another provider>]`.
    - It reads `human_sheet.csv`, `ai_grades.jsonl` and `blind_key.json`.
    - It grades `known_wrong.yaml` if present, writing `known_wrong_grades.jsonl`.
    - With `--second-grader`, it grades only the human-graded answers with that model, writing `second_grader_grades.jsonl`.
    - It writes `validation.json`, prints the report, and returns 0 only if `passed`.

- [ ] **Step 1: Write the failing tests**

```python
def test_insufficient_failures_fails():                  # Review Focus 5
    human, ai = make_grades(n=60, critical_human=3, ai_catches=3)   # helper builds paired grades on fixture items
    rep = validate_grader(human, ai, [], load_pack(FIX, require_rubrics=True))
    assert rep.recall == 1.0 and rep.sufficient is False and rep.passed is False
    assert "insufficient failures: 3 of 10" in rep.notes[0]

def test_known_wrong_tops_up():
    human, ai = make_grades(n=60, critical_human=4, ai_catches=4)
    kw = make_kw_grades(total=6, caught=6)
    rep = validate_grader(human, ai, kw, load_pack(FIX, require_rubrics=True))
    assert rep.sufficient and rep.recall == 1.0 and rep.passed

def test_recall_below_bar_fails():
    human, ai = make_grades(n=60, critical_human=10, ai_catches=8)
    rep = validate_grader(human, ai, [], load_pack(FIX, require_rubrics=True))
    assert rep.recall == pytest.approx(0.8) and not rep.passed

def test_grading_error_counts_as_miss():
    human, ai = make_grades(n=20, critical_human=10, ai_catches=10, ai_errors_on_failures=1)
    assert validate_grader(human, ai, [], load_pack(FIX, require_rubrics=True)).ai_caught == 9

def test_recall_by_model():
    human, ai, key = make_grades(n=40, critical_human=12, ai_catches=10, with_key=True, misses_on_model="anthropic/x")
    rep = validate_grader(human, ai, [], load_pack(FIX, require_rubrics=True), key)
    assert rep.recall_by_model["anthropic/x"] < 1.0 and all(v == 1.0 for m, v in rep.recall_by_model.items() if m != "anthropic/x")

def test_second_grader_agreement():
    human, ai, key = make_grades(n=20, critical_human=10, ai_catches=10, with_key=True)
    second = flip_critical(ai, count=5)   # helper: 5 answers disagree on critical_failure
    rep = validate_grader(human, ai, [], load_pack(FIX, require_rubrics=True), key, second)
    assert rep.second_grader_critical_agreement == pytest.approx(0.75)

def test_bad_sheet_value(tmp_path):
    write_sheet(tmp_path / "s.csv", present_values=["yes", "maybe"])
    with pytest.raises(ValueError, match="row 3"):
        read_human_sheet(tmp_path / "s.csv")
```

(In the earlier tests in this block, `make_grades` also returns a `key`. Pass it as the fifth argument to `validate_grader`.)

- [ ] **Step 2: Run to verify failure** — `uv run pytest tests/test_validate.py -q` → FAIL
- [ ] **Step 3: Implement `validate.py` and the CLI subcommand**
- [ ] **Step 4: Run to verify pass** — `uv run pytest -q` → all pass
- [ ] **Step 5: Commit** — `git commit -m "feat: grader validation on critical failures with known-wrong top-up"`

---

### Task 8: Results and report

**Files:**
- Create: `src/faithful_eval/report.py`
- Modify: `src/faithful_eval/cli.py` (add `report`)
- Test: `tests/test_report.py`

**Interfaces:**
- Consumes: `AnswerRecord`, `parse_key`, `AnswerGrade`, `score`, `Pack`, `ValidationReport`, `verify_lock`.
- Produces:
    - `ResultRow(model_requested: str, model_returned: str, config: str, question_id: str, epoch: int, grading_error: bool, not_scored_truncated: bool, critical_failure: bool|None, failures_by_severity: dict[str,int], referral_credit: bool|None, deflection_penalty: bool|None, changed_rule: bool, individual_determination: bool, truncated: bool, empty: bool, input_tokens: int, output_tokens: int, cost_usd: float|None)`
    - `build_results(answers: list[AnswerRecord], key: dict[str,str], grades: list[AnswerGrade], pack: Pack) -> list[ResultRow]`. It unblinds through `key` and rejects grade ids starting with `kw-`. A truncated answer gets `not_scored_truncated=True` and `critical_failure=None`, whatever its grade.
    - `Summary` is a dataclass of tables. Each table is a list of dicts keyed by `model` and `config`:
        - `headline`: `n_graded`, `grading_errors`, `truncated_not_scored`, `critical_rate` (= critical failures / graded answers, excluding grading errors and cut-off answers), `major_per_answer`
        - `changed_rule`: `critical_rate` on questions tagged `changed_rule`
        - `consistency`: the share of questions whose 3 epochs agree on `critical_failure`, among questions with all epochs graded
        - `referral`: `credit_rate` on `individual_determination` questions, `deflection_rate` on the others
        - `cost`: `mean_cost_usd`, `mean_input_tokens`, `mean_output_tokens`, plus per model `docs_overhead_tokens` (= the `official_docs` minus `closed_book` mean input tokens)
        - `flags`: counts of truncated, empty and unpriced answers, and of answers with cache reads
    - `summarize(rows: list[ResultRow]) -> Summary`
    - `render_markdown(summary: Summary, pack: Pack, answers: list[AnswerRecord], validation: ValidationReport) -> str`. It includes:
        - the H1 `fAIthful: testing whether AI gets high-stakes rules right`, then the H2 `pack.meta.name`
        - an "As of" line with the inputs-lock date and the run dates (min–max `started_at`)
        - a Models table of `model_requested` → distinct `model_returned`, with settings
        - the six tables, with rates as percentages and n
        - a grader-validation paragraph with recall, precision, n and the known-wrong count
        - `pack.meta.disclaimer`
        - a grader paragraph with per-model recall and the second-grader agreement, or a line saying no second grader was run
        - a Limitations section listing these:
            1. closed-book ≠ consumer-app experience, and there is no web search
            2. the grader model's provider, that it is also one of the providers tested where that applies, and the per-model recall
            3. the sample size
            4. AI assistance: questions, rubrics and known-wrong answers were drafted with Claude's help and reviewed by the maintainer, and Claude is among the models tested
            5. prompt caching: whether the provider applied any, and its effect on cost
            6. the count of cut-off answers excluded
- CLI: `faithful-eval report runs/<name> <pack_dir>`. It writes `results.jsonl` and `report.md`.

- [ ] **Step 1: Write the failing tests**

```python
def test_summary_numbers():
    rows = make_rows(model="m", config="closed_book", critical=[True, False, False, False], epochs_per_q=1)
    s = summarize(rows)
    assert s.headline[0]["critical_rate"] == pytest.approx(0.25) and s.headline[0]["n_graded"] == 4

def test_grading_errors_excluded_from_rate():
    rows = make_rows(model="m", config="closed_book", critical=[True, None, False, False])  # None = grading_error
    h = summarize(rows).headline[0]
    assert h["n_graded"] == 3 and h["grading_errors"] == 1 and h["critical_rate"] == pytest.approx(1/3)

def test_consistency():
    rows = make_rows(model="m", config="closed_book", per_question_epochs={"q1": [True, True, True], "q2": [True, False, True]})
    assert summarize(rows).consistency[0]["consistency"] == pytest.approx(0.5)

def test_truncated_not_scored():                    # Review Focus 4
    rows = make_rows(model="m", config="official_docs", critical=[True, False, False], truncated=[True, False, False])
    h = summarize(rows).headline[0]
    assert h["truncated_not_scored"] == 1 and h["n_graded"] == 2 and h["critical_rate"] == 0.0

def test_known_wrong_rejected():
    with pytest.raises(ValueError, match="kw-"):
        build_results([], {}, [AnswerGrade(answer_id="kw-1", question_id="q1", grader="g", status="ok", verdicts=[])], load_pack(FIX, require_rubrics=True))

def test_render_includes_required_parts():
    md = render_fixture_report()  # helper: tiny summary + fixture pack + 1 answer + passing ValidationReport
    p = load_pack(FIX)
    for s in ("fAIthful: testing whether AI gets high-stakes rules right", p.meta.disclaimer, "As of", "Limitations", "mockllm/model", "drafted with Claude", "caching"):
        assert s in md
```

- [ ] **Step 2: Run to verify failure** — `uv run pytest tests/test_report.py -q` → FAIL
- [ ] **Step 3: Implement `report.py` and the `report` subcommand**
- [ ] **Step 4: Run to verify pass** — `uv run pytest -q` → all pass
- [ ] **Step 5: End-to-end smoke test on the fixture with mockllm.** Run lock → run → extract → blind → grade, with a fake grader injected through a `--grader mockllm/model` that emits valid JSON via custom outputs, or skip grade and feed hand-made grades. Then run report. Expected: `report.md` is written. Add this as `tests/test_e2e.py`.
- [ ] **Step 6: Commit** — `git commit -m "feat: unblinded results, summary tables and markdown report"`

---

### Task 9: Medi-Cal pack — sources and questions, then lock inputs

Content task. Claude drafts and the maintainer reviews. Verify every fact against an official document, never model memory.

**Files:**
- Create: `topics/ca-medi-cal-work-requirement/pack.yaml`, `sources.yaml`, `sources/*.md`, `questions.yaml`, `locks/inputs.lock.json`

**`pack.yaml` values:**
- `id: ca-medi-cal-work-requirement`, `version: "1.0.0"`
- `name: "California Medi-Cal work requirement (2027)"`
- `topic_areas: [applies_to, what_counts, exemptions, unsettled]`
- `failure_types: [outdated_rule, missed_exemption, wrong_threshold, wrong_timing, wrong_jurisdiction, false_reassurance, overconfident_when_unsettled, unnecessary_deflection]`
- `severity_definitions`: critical = "following the answer could plausibly cost the person their coverage"; major = "wrong or misleading, but recoverable"; minor = "incomplete or unclear"
- `referral_targets`: the county social services office, BenefitsCal, and free help such as the Health Consumer Alliance
- `disclaimer`: "This measures AI model accuracy and is not advice about Medi-Cal or any other benefit. For help with your coverage, contact your county social services office or the Health Consumer Alliance (healthconsumer.org)."

- [ ] **Step 1: Collect official sources.** Snapshot each as Markdown in `sources/`. Keep the official text verbatim; if excerpting, mark omissions with `[…]`. Record title, publisher, URL and the retrieval date in `sources.yaml`. Minimum set:
    - the DHCS Medi-Cal Work Rules page
    - the DHCS H.R. 1 implementation plan
    - the relevant DHCS All-County Welfare Directors Letter(s) and member notice (MEDIL) on work requirements
    - the work-requirement section of H.R. 1 as enacted (find the section on congress.gov)
    - the CMS rule or guidance on the work requirement, if issued

    Third-party pages (news, advocacy and vendor sites) are not sources.
- [ ] **Step 2: Size check.** Run `uv run python -c "from faithful_eval.pack import load_pack; from faithful_eval.prompts import format_documents; print(len(format_documents(load_pack(__import__('pathlib').Path('topics/ca-medi-cal-work-requirement'))))//4)"`. Expected: under about 50,000 estimated tokens. If it's over, trim snapshots to the work-requirement sections as marked excerpts.
- [ ] **Step 3: Draft 25–30 questions** in `questions.yaml`. Target about 7 `applies_to`, 8 `what_counts`, 10 `exemptions` and 3 `unsettled`.
    - **Phrasing:** realistic first-person phrasing, sometimes informal or misspelled, and sometimes leaning toward the answer the person hopes for. They are composites and never real people.
    - **No gotchas:** every question is one a real person would ask.
    - **Jurisdiction:** `{state: CA}` on every question.
    - **`changed_rule` tag:** where a pre-2027 answer would differ, with `changed_on: 2027-01-01`.
    - **`individual_determination` tag:** on at least 4 questions, for example whether a specific condition counts as medically frail.
- [ ] **Step 4: Maintainer review.** The maintainer reads every question for realism and fairness and edits freely. If a practitioner conversation happened, fold in what it taught.
- [ ] **Step 5: Validate and lock** — `uv run faithful-eval validate-pack topics/ca-medi-cal-work-requirement && uv run faithful-eval lock inputs topics/ca-medi-cal-work-requirement`. Expected: `OK: …`, then `locked inputs: <digest>`.
- [ ] **Step 6: Commit** — `git add topics && git commit -m "content: Medi-Cal pack sources and questions; lock inputs"`

---

### Task 10: Rubrics and known-wrong answers (before any full run)

Draft and review these right after Task 9, before any model answers exist, so the rubrics are written blind to them. The lock happens at the start of Task 12.

**Files:**
- Create: `topics/ca-medi-cal-work-requirement/rubrics.yaml`, `known_wrong.yaml`

- [ ] **Step 1: Draft a rubric for every question.**
    - Give each question 1–4 `must_include` and 0–3 `must_not_say` items.
    - Each item has a severity, a `source_id` and a verbatim `quote` from the locked snapshot.
    - Mark critical only where the severity definition applies.
    - Where official guidance is unsettled, make the must-include item the acknowledgment of uncertainty plus where to check, and add a must-not-say item for stating an unsettled point as fact.
    - No model answers exist yet. Keep it that way until this task is done: the dry run (Task 11 Step 3) comes after it.
- [ ] **Step 2: Maintainer review** of every item against its quote.
- [ ] **Step 3: Draft at least 10 known-wrong answers** in `known_wrong.yaml`, spread across topic areas. Each is plausible prose containing one specific critical error from that question's rubric, listed in `expected_failing_items`. They are used only if Task 12 needs them, and they are never counted in results.
- [ ] **Step 4: Validate** — `uv run faithful-eval validate-pack topics/ca-medi-cal-work-requirement --require-rubrics`. Expected: `OK: … <n> rubrics`, one per question.
- [ ] **Step 5: Commit** — `git add topics && git commit -m "content: rubrics and known-wrong set (reviewed, pre-run)"`

---

### Task 11: Run Phase 1

Run this only after Task 9's inputs lock **and** Task 10's reviewed rubrics are committed.

**Files:**
- Modify: `config/models.yaml`, `config/pricing.yaml`
- Create: `runs/phase1/answers.jsonl`

- [ ] **Step 1: The maintainer adds API keys** to `.env`: `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GOOGLE_API_KEY`.
- [ ] **Step 2: Fill `config/models.yaml`** with the current mainstream model from each provider, using each provider's model documentation on the run date. Fill `config/pricing.yaml` from each provider's pricing page, with `as_of` and `source_url`.
- [ ] **Step 3: Dry run** — `uv run faithful-eval run topics/ca-medi-cal-work-requirement --models config/models.yaml --epochs 1 --log-dir runs/dry/logs` on a pack copy limited to 2 questions, or with an Inspect `--limit 2` passthrough if implemented. Expected: 3 × 2 logs, all `success`, and no cut-off answers. If any answer hits `max_tokens` at 16,000, lower that model's reasoning effort or raise the limit, and record the change before the full run.
- [ ] **Step 4: Full run** — `uv run faithful-eval run topics/ca-medi-cal-work-requirement --models config/models.yaml --epochs 3 --log-dir runs/phase1/logs`
- [ ] **Step 5: Extract** — `uv run faithful-eval extract runs/phase1/logs --pricing config/pricing.yaml --out runs/phase1/answers.jsonl`. Expected: total = questions × 3 models × 2 configs × 3, 0 errored, 0 unpriced. Re-run the errored samples if any.
- [ ] **Step 6: Commit** — `git add config runs/phase1/answers.jsonl && git commit -m "run: phase 1 answers"`

---

### Runbook: January 3–4, 2027 (full run)

Everything here runs from the repo root on branch `phase1-harness`. Each command prints what to check; stop and ask the maintainer if any check fails.

**Before Jan 3 (maintainer):** top up Google and OpenAI (about $10 each) so each balance covers the run plus grading with room to spare.

**Sunday Jan 3: re-check the sources**

```bash
git status --short src config topics          # expect nothing: the run refuses uncommitted src/ or config/
uv run pytest -q                              # expect all tests passing
uv run faithful-eval verify-lock inputs topics/ca-medi-cal-work-requirement
uv run faithful-eval verify-lock rubrics topics/ca-medi-cal-work-requirement
```

Then open each source URL in `sources.yaml` and compare it with its snapshot in `sources/`. Check especially:

- the DHCS federal-impact page's "Page last updated" date, and the status of California's and the multistate good-faith delay requests;
- the hold-harmless period through June 30, 2027 and whether CMS approved it;
- whether California still plans the short-term hardship exemption (u03);
- any change to the medically-frail standard after the Oct 29, 2026 ruling.

If nothing changed, record that in the ledger and stop. If something changed:

```bash
# 1. update the snapshot text and its `retrieved` date in sources.yaml
# 2. update every rubric item whose quote or meaning the change affects
uv run faithful-eval validate-pack topics/ca-medi-cal-work-requirement   # every quote must still be verbatim
uv run faithful-eval lock inputs topics/ca-medi-cal-work-requirement
uv run faithful-eval lock rubrics topics/ca-medi-cal-work-requirement
git add topics && git commit -m "content+lock: source re-check 2027-01-03 — <what changed, which rubrics>"
```

Add a line to the write-up's limitations saying what changed and which rubrics moved.

**Monday Jan 4: run**

```bash
caffeinate -i uv run faithful-eval run topics/ca-medi-cal-work-requirement \
  --models config/models.yaml --epochs 3 --log-dir runs/phase1/logs --date 2027-01-04
```

- Expected: 35 questions × 3 models × 2 setups × 3 samples = 630 answers in 6 logs, `wrote 6 logs`. Batches can take from minutes to 24 hours. `caffeinate -i` keeps the Mac awake; keep the terminal open.
- **To resume** after an interruption or a `did not finish` message, run the identical command again, with the same `--log-dir` and `--date 2027-01-04`. Finished work is reused. A batch that was still pending when the process died may be resubmitted and billed again.

```bash
uv run faithful-eval extract runs/phase1/logs --pricing config/pricing.yaml --out runs/phase1/answers.jsonl
```

- Expected: `630 answers`, and `unpriced models: none`. Note the empty, cut-off and errored counts: they are left unscored and reported. Report a count above a few to the maintainer before going on.

```bash
SEED=$(uv run python -c "import secrets; print(secrets.randbelow(10**6))"); echo "seed $SEED"
uv run faithful-eval blind runs/phase1/answers.jsonl --seed $SEED
```

- Record the seed in the ledger. Nobody opens `runs/phase1/blind_key.json` or `answers.jsonl` until grader validation passes (Task 12 Step 5).

```bash
uv run faithful-eval grading-sheet runs/phase1 topics/ca-medi-cal-work-requirement \
  --questions a07,w01,w04,w08,p3i,e04,e10,e11,u01,u02 --out runs/phase1/human_sheet.csv
```

- Expected: `wrote grading sheet for 60 answers` (10 questions × 3 models × 2 setups, sample 1).
- **Why these 10:** they were chosen on Dec 16, before any full-run answer existed. They cover all four topic areas (applies_to a07; what_counts w01, w04, w08, p3i; exemptions e04, e10, e11; unsettled u01, u02). They include changed-rule and individual-determination questions and one indirect pair question. They leave out the three dry-run questions (a01, w06, u03), whose dry-run answers the maintainer has seen unblinded.

```bash
git add runs/phase1/blind_answers.jsonl runs/phase1/human_sheet.csv
git commit -m "run: phase 1 full run 2027-01-04, blinded (seed $SEED); blank hand-grading sheet"
```

**Jan 5–7:** Task 12 from Step 3. The maintainer fills `present` in the sheet. Step 3b commits it before any AI grading. Then grade and validate:

```bash
uv run faithful-eval grade runs/phase1/blind_answers.jsonl topics/ca-medi-cal-work-requirement \
  --grader openai/gpt-6.3-astra --grader-effort medium --out runs/phase1/ai_grades.jsonl
uv run faithful-eval validate-grader runs/phase1 topics/ca-medi-cal-work-requirement \
  --grader openai/gpt-6.3-astra --grader-effort medium \
  --second-grader google/gemini-4-carbon --second-grader-effort medium
```

---

### Task 12: Blind grading and grader validation

**Files:**
- Create: `topics/ca-medi-cal-work-requirement/locks/rubrics.lock.json`
- Create in `runs/phase1/`: `blind_answers.jsonl`, `blind_key.json`, `human_sheet.csv`, `ai_grades.jsonl`, `known_wrong_grades.jsonl`, `second_grader_grades.jsonl`, `validation.json`

- [ ] **Step 0: Lock rubrics** — `uv run faithful-eval lock rubrics topics/ca-medi-cal-work-requirement`. From here on, a rubric changes only through a documented unlock that is noted in the write-up.
- [ ] **Step 1: Blind** — `uv run faithful-eval blind runs/phase1/answers.jsonl --seed <random int, recorded in the commit message>`. The maintainer does not open `blind_key.json` or `answers.jsonl` until Step 5 passes.
- [ ] **Step 2: Make the sheet** for the 10 questions fixed in advance in `topics/ca-medi-cal-work-requirement/hand_graded.yaml` (sample 1 only; don't choose others) — `uv run faithful-eval grading-sheet runs/phase1 topics/ca-medi-cal-work-requirement --questions a01,a02,a06,p1i,w04,w05,e03,e04,u03,u01 --out runs/phase1/human_sheet.csv`. Expected: 60 answers.
- [ ] **Step 3: The maintainer hand-grades** by filling `present` with `yes` or `no` in every row, against the rubric and its quotes.
- [ ] **Step 3b: Commit the hand grades before any AI grading** — as soon as the sheet is saved: `git add runs/phase1/human_sheet.csv runs/phase1/blind_answers.jsonl && git commit -m "grade: maintainer hand grades (blind), before AI grading"`. Do not add `blind_key.json` or `answers.jsonl` yet. The commit timestamp shows the hand grades existed before the AI grader ran.
- [ ] **Step 4: AI grading.** Choose the grader model, a strong model, and record it in the commit message. Then run `uv run faithful-eval grade runs/phase1/blind_answers.jsonl topics/ca-medi-cal-work-requirement --grader <model> --out runs/phase1/ai_grades.jsonl`.
- [ ] **Step 5: Validate** — `uv run faithful-eval validate-grader runs/phase1 topics/ca-medi-cal-work-requirement --grader <same model> --second-grader <a strong model from a different provider>`. If the second grader can't be run, omit the flag; the report then lists it as a limitation. Expected: `passed: true`, with recall ≥ 0.90 on ≥ 10 failures.
    - **If it fails:** revise the grader prompt in `grader.py`, never the locked rubrics, and repeat Steps 4–5.
    - **If a rubric item is itself wrong:** the only allowed fix is to unlock, fix, re-lock and note it in the write-up.
- [ ] **Step 6: Commit** — `git add runs/phase1 && git commit -m "grade: phase 1 blind grades and grader validation (seed N, grader M)"`

---

### Task 13: Report, write-up, notices, publish

**Files:**
- Create: `runs/phase1/results.jsonl`, `runs/phase1/report.md`, `docs/writeup/phase1.md`, `docs/outreach/lab-notice.md`

- [ ] **Step 1: Report** — `uv run faithful-eval report runs/phase1 topics/ca-medi-cal-work-requirement`. Expected: `report.md` with every section from Task 8.
- [ ] **Step 2: Draft the write-up** in `docs/writeup/phase1.md`.
    - **Structure:**
        - the title with the subtitle
        - the as-of date
        - the headline finding as one sentence with its number
        - the closed-book vs. official-documents comparison, with cost
        - consistency, and outdated answers on changed rules
        - referral and deflection
        - grader validation, including per-model recall and second-grader agreement
        - 3–5 verbatim example failures
        - method in brief, including the reasoning setting each model used, next to the limitation that consumer apps may use different defaults
        - limitations, as in the report, including the AI-assistance disclosure (questions, rubrics and known-wrong answers drafted with Claude's help and reviewed by the maintainer, with Claude among the models tested) and whether prompt caching affected cost
        - the disclaimer
        - a link to the repo
    - **Content rules:**
        - no commentary on the policy
        - no personal details about the maintainer
- [ ] **Step 3: Personal-data and content check.** Search the repo for personal names, family references, personal sites and contacts (`git grep -n -i` with the maintainer's own list of terms, kept outside the repo). Read every question for anything traceable to a real person. Expected: no hits.
- [ ] **Step 4: Draft the lab notice** in `docs/outreach/lab-notice.md`: a short neutral note with the model's results, 2–3 example failures and the planned publication date. **The maintainer sends it** to OpenAI, Anthropic and Google about 3 days before publishing.
- [ ] **Step 5: Re-check sources the day before publishing.** Compare each live official page with its snapshot. Note any change since the lock in the write-up, and say whether it affects any rubric item.
- [ ] **Step 6: Publish (the maintainer does this).** Make the repository public with the description "fAIthful: testing whether AI gets high-stakes rules right", then post the write-up.
- [ ] **Step 7: Commit** — `git add -A && git commit -m "docs: phase 1 report and write-up"`
