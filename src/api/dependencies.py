"""Shared FastAPI dependencies — expand when serving the agent."""

from __future__ import annotations


def get_retriever():
    raise NotImplementedError("Return a cached LawRetriever instance.")
