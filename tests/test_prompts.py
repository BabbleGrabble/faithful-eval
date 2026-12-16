from conftest import FIX
from faithful_eval.pack import load_pack
from faithful_eval.prompts import DOCS_SYSTEM_PROMPT, build_messages, format_documents


def test_closed_book_is_user_only():
    p = load_pack(FIX)
    q = p.question("q1")
    assert build_messages(q, "closed_book", p) == [{"role": "user", "content": q.text}]


def test_official_docs_has_system_with_all_sources():
    p = load_pack(FIX)
    q = p.question("q1")
    msgs = build_messages(q, "official_docs", p)
    assert msgs[0]["role"] == "system" and msgs[0]["content"].startswith(DOCS_SYSTEM_PROMPT)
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
