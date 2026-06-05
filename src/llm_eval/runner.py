"""Evaluation runner: applies metrics over a dataset and produces a report."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List

from .judge import JudgeProvider
from .metrics import MetricResult, correctness, faithfulness, relevance


@dataclass
class TestCase:
    id: str
    question: str
    answer: str
    context: str | None = None
    expected: str | None = None


@dataclass
class MetricResult:
    name: str
    score: float
    reason: str


@dataclass
class EvaluationReport:
    total_cases: int
    metrics: dict[str, float] = field(default_factory=dict)
    per_case: list[dict] = field(default_factory=list)

    def summary(self) -> str:
        lines = [f"Evaluated {self.total_cases} case(s)"]
        for name, avg in self.metrics.items():
            lines.append(f"  {name}: {avg:.3f}")
        return "\n".join(lines)


METRICS: dict[str, Callable] = {
    "correctness": correctness,
    "faithfulness": faithfulness,
    "relevance": relevance,
}


class EvaluationRunner:
    def __init__(self, judge: JudgeProvider, metrics: list[str] | None = None):
        self.judge = judge
        self.metrics = metrics or ["correctness", "faithfulness", "relevance"]

    def run(self, cases: List[TestCase]) -> EvaluationReport:
        per_case: list[dict] = []
        sums: dict[str, float] = {m: 0.0 for m in self.metrics}

        for case in cases:
            case_results: dict[str, MetricResult] = {}
            for metric_name in self.metrics:
                fn = METRICS[metric_name]
                if metric_name == "faithfulness":
                    res = fn(case.question, case.answer, case.context or "", self.judge)
                else:
                    res = fn(case.question, case.answer, self.judge)
                case_results[metric_name] = res
                sums[metric_name] += res.score

            per_case.append(
                {
                    "id": case.id,
                    "question": case.question,
                    "results": {k: v.score for k, v in case_results.items()},
                }
            )

        n = len(cases) or 1
        avg_metrics = {m: round(sums[m] / n, 4) for m in self.metrics}
        return EvaluationReport(total_cases=len(cases), metrics=avg_metrics, per_case=per_case)
