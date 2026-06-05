# llm-eval-framework

LLM evaluation framework: LLM-as-Judge scoring for correctness, faithfulness, and relevance over Q&A datasets.

> Pilot project — offline-first mock judge. No API key required to run the tests.

## Metrics

| Metric | What it measures |
| --- | --- |
| correctness | Is the answer factually correct relative to the question? |
| faithfulness | Is the answer supported by the provided context (no hallucination)? |
| relevance | Does the answer address the question asked? |

## Install

```bash
pip install -e .
```

## Quick start

```python
from llm_eval import EvaluationRunner, MockJudgeProvider, TestCase

judge = MockJudgeProvider()
runner = EvaluationRunner(judge, metrics=["correctness", "faithfulness", "relevance"])

cases = [
    TestCase(id="1", question="What is 2+2?", answer="4", context=None),
]
report = runner.run(cases)
print(report.summary())
```

## Run tests

```bash
pip install pytest
pytest
```

## Roadmap

- Real judge provider (OpenAI / Anthropic / local LLM)
- More metrics (BLEU, ROUGE, semantic similarity)
- Batch evaluation and CSV/HTML report export
- Comparison across model providers
