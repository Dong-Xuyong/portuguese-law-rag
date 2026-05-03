"""Mem0 wrapper placeholder: ``pip install mem0ai`` when you wire user memory."""

from __future__ import annotations


class UserMemory:
    """Thin façade over mem0 Memory — implement when you add sessions."""

    def __init__(self) -> None:
        raise NotImplementedError("Install mem0ai and configure API keys in config/.env")
