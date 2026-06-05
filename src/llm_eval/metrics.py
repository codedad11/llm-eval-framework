"""Evaluation metrics using a judge provider."""

from __future__ import annotations

from dataclasses import dataclass

from .judge import JudgeProvider


@dataclass
class MetricResult:
    name: str
    score: float
    reason: str


def correctness(question: str, answer: str, judge: JudgeProvider) -> MetricResult:
    """Is the answer factually correct relative to the question?"""
    score, reason = judge.judge(question, answer)
    return MetricResult(name="correctness", score=score, reason=reason)


def faithfulness(question: str, answer: str, context: str, judge: JudgeProvider) -> MetricResult:
    """Is the answer supported by the provided context (no hallucination)?"""
    prompt = f"Question: {question}\nAnswer: {answer}\nContext: {context}"
    score, reason = judge.judge(question, answer, context)
    return MetricResult(name="faithfulness", score=score, reason=reason)


def relevance(question: str, answer: str, judge: JudgeProvider) -> MetricResult:
    """Does the answer address the question asked?"""
    score, reason = judge.judge(question, answer)
    return MetricResult(name="relevance", score=score, reason=reason)
