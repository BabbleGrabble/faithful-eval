import re
from pathlib import Path

TERMS = re.compile(r"\b(medi-cal|medicaid|medicare|calfresh|dhcs)\b", re.I)
ROOT = Path(__file__).parents[1]


def test_src_has_no_topic_content():
    hits = [p for p in (ROOT / "src").rglob("*.py") if TERMS.search(p.read_text())]
    assert hits == []


def test_topic_term_check_ignores_innocent_words():
    assert not TERMS.search("immediately median media intermediate")
    assert TERMS.search("Medi-Cal rules")


def test_public_name():
    name = "fAIthful: testing whether AI gets high-stakes rules right"
    assert name in (ROOT / "README.md").read_text()
    assert name in (ROOT / "pyproject.toml").read_text()
