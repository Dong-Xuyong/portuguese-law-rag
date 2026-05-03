"""Agent stubs — add behaviour once LangGraph is wired."""

from __future__ import annotations

import pytest

from src.agents.safety_agent import check


def test_safety_agent_pass_through() -> None:
    ok, text = check("test")
    assert ok and text == "test"


def test_orchestrator_not_implemented() -> None:
    from src.agents.orchestrator import run

    with pytest.raises(NotImplementedError):
        run("q")
