import json
from pathlib import Path

import pytest

from evaluation.metrics import retrieval_metrics


def test_metrics_known_ranks():
    result = retrieval_metrics(["x", "b", "a"], {"a": 3, "b": 1}, 3)
    assert result["precision@k"] == pytest.approx(2 / 3)
    assert result["recall@k"] == 1
    assert result["mrr"] == 0.5
    assert 0 < result["ndcg@k"] < 1
    assert result["hit_rate@k"] == 1


def test_metrics_empty_and_duplicates():
    assert retrieval_metrics([], {"a": 1}, 5)["recall@k"] == 0
    assert retrieval_metrics(["a", "a"], {"a": 1, "b": 1}, 2)["recall@k"] == 0.5


def test_dataset_references_exist_and_splits_disjoint():
    root = Path(__file__).parent.parent / "evaluation"
    corpus = json.loads((root / "corpus.json").read_text(encoding="utf-8"))
    keys = {(s["content_id"], s["segment_index"]) for s in corpus}
    cases = [
        json.loads(line)
        for line in (root / "sports.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len({c["category"] for c in cases}) >= 10
    assert len({c["id"] for c in cases}) == len(cases)
    for case in cases:
        assert case["reference"]
        for r in case["relevant"]:
            assert (r["content_id"], r["index"]) in keys


async def test_answer_evaluation_uses_production_coverage_and_actual_model(settings):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from app.models import Coverage, Evidence, SearchRequest
    from evaluation.run import evaluate_answer
    from tests.conftest import make_segment

    settings.chat_provider = "gemini"
    settings.gemini_model = "configured-gemini-model"
    coverage = Coverage(
        mode="whole_match",
        scanned_segments=1,
        included_segments=1,
        complete=False,
        content_ids=["one"],
        note="Partial evidence",
    )
    items = [Evidence(citation=1, kind="timeline", text="Result unknown", segment=make_segment())]
    retriever = SimpleNamespace(prepare=AsyncMock(return_value=(items, coverage)))
    received = []

    async def answer(query, history, evidence, coverage=None):
        received.append(coverage)
        yield "Insufficient evidence"

    ai = SimpleNamespace(settings=settings, answer=answer)
    request = SearchRequest(query="Final score?", content_ids=["one"])
    row = await evaluate_answer(retriever, ai, request, {"reference": "Unknown"})
    retriever.prepare.assert_awaited_once_with(request, [])
    assert received == [coverage]
    assert row["coverage"]["mode"] == "whole_match"
    assert row["answer_metadata"]["provider"] == "gemini"
    assert row["answer_metadata"]["model"] == "configured-gemini-model"


async def test_answer_evaluation_without_evidence_does_not_call_model(settings):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock

    from app.models import Coverage, SearchRequest
    from evaluation.run import evaluate_answer

    coverage = Coverage(
        mode="whole_match",
        scanned_segments=0,
        included_segments=0,
        complete=False,
        content_ids=["missing"],
        note="No evidence",
    )
    retriever = SimpleNamespace(prepare=AsyncMock(return_value=([], coverage)))
    ai = SimpleNamespace(
        settings=settings, answer=Mock(side_effect=AssertionError("No model call"))
    )
    request = SearchRequest(query="Final score?", content_ids=["missing"])
    row = await evaluate_answer(retriever, ai, request, {"reference": "Unknown"})
    ai.answer.assert_not_called()
    assert row["response"] == (
        "There is not enough evidence in the selected sources to answer. "
        "Add a source or specify the match and moment."
    )
    assert row["retrieved_contexts"] == []
