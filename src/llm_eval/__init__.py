"""LLM Evaluation Framework.

Offline-first scaffold: run LLM-as-Judge metrics (correctness, faithfulness,
relevance) over Q&A datasets and export reports. Pluggable judge provider.
"""

from .judge import JudgeProvider, MockJudgeProvider
from .metrics import correctness, faithfulness, relevance
from .runner import EvaluationRunner, TestCase, MetricResult, EvaluationReport

__all__ = [
    "JudgeProvider",
    "MockJudgeProvider",
    "correctness",
    "faithfulness",
    "relevance",
    "EvaluationRunner",
    "TestCase",
    "MetricResult",
    "EvaluationReport",
]
__version__ = "0.1.0"
