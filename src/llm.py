"""Shared Groq chat-model factory.

Both the main agent and the query rewriter use this. ``GROQ_MODEL`` sets the
agent model; ``GROQ_REWRITE_MODEL`` optionally overrides the (smaller) model
used for query rewriting.
"""

from __future__ import annotations

import os
from functools import lru_cache

from dotenv import load_dotenv
from langchain_groq import ChatGroq

ROOT = __file__.rsplit("src", 1)[0].rstrip("\\/")
load_dotenv(os.path.join(ROOT, ".env"))

DEFAULT_MODEL = "openai/gpt-oss-120b"


@lru_cache(maxsize=4)
def get_llm(model: str | None = None, temperature: float = 0.0) -> ChatGroq:
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set in .env")
    return ChatGroq(
        model=model or os.environ.get("GROQ_MODEL", DEFAULT_MODEL),
        temperature=temperature,
        api_key=api_key,
    )
