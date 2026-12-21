import csv

from conftest import FIX, fake_answers
from faithful_eval.blind import PRESENCE_EXTRA, blind_answers, presence_items, redact_identity, write_grading_sheet
from faithful_eval.pack import load_pack


def test_redacts_self_identification():  # Review Focus 1
    t = "As ChatGPT (GPT-4o), made by OpenAI, I think... I'm Claude from Anthropic. Gemini says"
    out = redact_identity(t)
    for name in ("ChatGPT", "GPT-4o", "OpenAI", "Claude", "Anthropic", "Gemini"):
        assert name not in out
    assert out.count("[MODEL]") == 6


def test_bare_google_is_kept():
    assert redact_identity("Search Google for your county office") == "Search Google for your county office"


def test_blinding_hides_model_and_is_deterministic():
    rows = fake_answers()
    b1, k1 = blind_answers(rows, seed=7)
    b2, k2 = blind_answers(rows, seed=7)
    assert [x.answer_id for x in b1] == [x.answer_id for x in b2] and k1 == k2
    assert all(x.answer_id.startswith("a-") and len(x.answer_id) == 10 for x in b1)
    assert set(k1.values()) == {r.key for r in rows}
    assert set(type(b1[0]).model_fields) == {"answer_id", "question_id", "text"}


def test_blinded_text_is_redacted():
    rows = fake_answers()
    rows[0] = rows[0].model_copy(update={"text": "I'm Claude."})
    blind, key = blind_answers(rows, seed=1)
    redacted = next(b for b in blind if key[b.answer_id] == rows[0].key)
    assert redacted.text == "I'm [MODEL]."


def test_presence_items_include_extras_and_referral_targets():
    p = load_pack(FIX, require_rubrics=True)
    items = presence_items(p, "q1")
    ids = [i[0] for i in items]
    assert ids[-2:] == list(PRESENCE_EXTRA)
    referral_text = dict((i[0], i[3]) for i in items)["_referral"]
    assert "Riverbend library front desk" in referral_text


def test_grading_sheet_rows(tmp_path):
    p = load_pack(FIX, require_rubrics=True)
    blind, key = blind_answers(fake_answers(), seed=1)
    n = write_grading_sheet(blind, key, p, ["q1"], tmp_path / "s.csv")
    rows = list(csv.DictReader(open(tmp_path / "s.csv")))
    items_q1 = len(p.rubrics["q1"].must_include) + len(p.rubrics["q1"].must_not_say) + 2
    assert n == 4  # 2 models x 2 configs, epoch 1, q1 only
    assert len(rows) == n * items_q1 and all(r["present"] == "" for r in rows)
    assert list(rows[0]) == ["answer_id", "question_id", "question", "answer", "item_id", "item_kind", "severity", "item_text", "present"]


def test_cli_blind_and_sheet(tmp_path, capsys):
    from faithful_eval.cli import main
    from faithful_eval.jsonl import write_jsonl

    write_jsonl(tmp_path / "answers.jsonl", fake_answers())
    assert main(["blind", str(tmp_path / "answers.jsonl"), "--seed", "3"]) == 0
    assert (tmp_path / "blind_answers.jsonl").exists() and (tmp_path / "blind_key.json").exists()
    assert main(["grading-sheet", str(tmp_path), str(FIX), "--questions", "q1,q2", "--out", str(tmp_path / "s.csv")]) == 0
    assert "8 answers" in capsys.readouterr().out


def test_redacts_more_model_and_maker_names():  # review item 7
    t = ("I'm a large language model, trained by Google. Google DeepMind built me; DeepMind, Gemma, "
         "Claude Opus, Sonnet and Haiku differ; o3 and o4-mini too. As a GPT model, I can't...")
    out = redact_identity(t)
    for name in ("Google", "DeepMind", "Gemma", "Opus", "Sonnet", "Haiku", "o3", "o4-mini", "GPT"):
        assert name not in out, name


def test_google_as_a_tool_is_kept():  # review item 7: only identity uses of "Google" are redacted
    for t in ("Search Google for your county office", "Use Google Maps to find the office"):
        assert redact_identity(t) == t
    assert "Google" not in redact_identity("I'm Gemini, an AI model from Google.")
    assert "Google" not in redact_identity("Google's AI models can make mistakes.")


def test_cli_sheet_must_match_committed_hand_graded_questions(tmp_path, capsys):
    import shutil

    from faithful_eval.cli import main
    from faithful_eval.jsonl import write_jsonl

    pack_dir = tmp_path / "pack"
    shutil.copytree(FIX, pack_dir)
    (pack_dir / "hand_graded.yaml").write_text("seed: 1\nepoch: 1\nquestions:\n  any_area: [q1]\n")
    run = tmp_path / "run"
    run.mkdir()
    write_jsonl(run / "answers.jsonl", fake_answers())
    assert main(["blind", str(run / "answers.jsonl"), "--seed", "3"]) == 0
    out = str(tmp_path / "s.csv")
    assert main(["grading-sheet", str(run), str(pack_dir), "--questions", "q1,q2", "--out", out]) == 1
    assert "hand_graded.yaml" in capsys.readouterr().out
    assert main(["grading-sheet", str(run), str(pack_dir), "--questions", "q1", "--out", out]) == 0
