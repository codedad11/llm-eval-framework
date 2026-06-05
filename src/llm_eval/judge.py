"""Judge provider abstraction for LLM-as-Judge scoring."""

from __future__ import annotations

from abc import ABC, abstractmethod


class JudgeProvider(ABC):
    """Interface: given a test case, return a score 0.0-1.0 and a reason."""

    @abstractmethod
    def judge(self, question: str, answer: str, context: str | None = None) -> tuple[float, str]:
        """Return (score, reason)."""


class MockJudgeProvider(JudgeProvider):
    """Deterministic mock judge: scores based on keyword overlap for offline tests."""

    def judge(self, question: str, answer: str, context: str | None = None) -> tuple[float, str]:
        q_words = set(question.lower().split())
        a_words = set(answer.lower().split())
        overlap = len(q_words & a_words) / max(len(q_words), 1)
        score = min(1.0, overlap * 2 + 0.2)
        reason = f"keyword overlap {overlap:.2f}"
        return score, reason
