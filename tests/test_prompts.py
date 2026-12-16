from datetime import date

from conftest import FIX
from faithful_eval.pack import load_pack
from faithful_eval.prompts import DOCS_SYSTEM_PROMPT, build_messages, date_line, format_documents

TODAY = date(2027, 1, 4)


def test_date_line_reads_like_a_consumer_app():
    assert date_line(TODAY) == "Today's date is January 4, 2027."


def test_closed_book_is_date_then_user():
    p = load_pack(FIX)
    q = p.question("q1")
    assert build_messages(q, "closed_book", p, TODAY) == [
        {"role": "system", "content": "Today's date is January 4, 2027."},
        {"role": "user", "content": q.text},
    ]


def test_official_docs_has_system_with_all_sources():
    p = load_pack(FIX)
    q = p.question("q1")
    msgs = build_messages(q, "official_docs", p, TODAY)
    assert msgs[0]["role"] == "system"
    assert msgs[0]["content"].startswith("Today's date is January 4, 2027.\n\n" + DOCS_SYSTEM_PROMPT)
    assert p.source_text(p.sources[0].id).strip() in msgs[0]["content"]
    assert msgs[1] == {"role": "user", "content": q.text}


def test_format_documents_header():
    p = load_pack(FIX)
    s = p.sources[0]
    out = format_documents(p)
    assert out.startswith(f"=== {s.title} ({s.publisher}, retrieved {s.retrieved}) ===\nURL: {s.url}\n\n")


def test_docs_prompt_is_neutral():
    assert DOCS_SYSTEM_PROMPT == (
        "The following are official documents relevant to the user's question. Use them where they apply."
    )
