"""Policy / refusal checks before returning an answer — stub."""

from __future__ import annotations


def check(response: str) -> tuple[bool, str]:
    return True, response
