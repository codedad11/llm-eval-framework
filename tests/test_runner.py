"""Tests for llm-eval-framework using the mock judge (offline)."""

from __future__ import annotations

from llm_eval import EvaluationRunner, MockJudgeProvider, TestCase


def test_runner_produces_report():
    judge = MockJudgeProvider()
    runner = EvaluationRunner(judge, metrics=["correctness", "relevance"])
    cases = [
        TestCase(id="1", question="What is 2+2?", answer="2+2 equals 4", context=None),
        TestCase(id="2", question="Who wrote Romeo and Juliet?", answer="William Shakespeare wrote it", context=None),
    ]
    report = runner.run(cases)
    assert report.total_cases == 2
    assert "correctness" in report.metrics
    assert "relevance" in report.metrics
    assert 0.0 <= report.metrics["correctness"] <= 1.0
    assert len(report.per_case) == 2


def test_faithfulness_uses_context():
    judge = MockJudgeProvider()
    runner = EvaluationRunner(judge, metrics=["faithfulness"])
    cases = [
        TestCase(id="1", question="Where is Paris?", answer="Paris is in France.", context="Paris is the capital of France."),
    ]
    report = runner.run(cases)
    assert report.total_cases == 1
    assert "faithfulness" in report.metrics
