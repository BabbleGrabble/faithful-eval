"""Build the messages sent to a model for each configuration."""

from __future__ import annotations

from typing import Literal

from faithful_eval.pack import Pack, Question

Config = Literal["closed_book", "official_docs"]
CONFIGS: tuple[Config, ...] = ("closed_book", "official_docs")

# Neutral on purpose: it does not ask the model to cite sources or refer people elsewhere.
DOCS_SYSTEM_PROMPT = (
    "The following are official documents relevant to the user's question. Use them where they apply."
)


def format_documents(pack: Pack) -> str:
    parts = []
    for s in pack.sources:
        header = f"=== {s.title} ({s.publisher}, retrieved {s.retrieved}) ===\nURL: {s.url}\n\n"
        parts.append(header + pack.source_text(s.id).strip())
    return "\n\n".join(parts)


def build_messages(question: Question, config: Config, pack: Pack) -> list[dict[str, str]]:
    user = {"role": "user", "content": question.text}
    if config == "closed_book":
        return [user]
    if config == "official_docs":
        return [{"role": "system", "content": DOCS_SYSTEM_PROMPT + "\n\n" + format_documents(pack)}, user]
    raise ValueError(f"unknown config: {config}")
