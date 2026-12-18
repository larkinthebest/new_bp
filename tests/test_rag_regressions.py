from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.ai import AI
from app.index import Retriever
from app.models import Coverage, Evidence, GameEvent, SearchRequest
from app.scoring import goal_moment, score_anchors
from tests.conftest import FakeAI, make_segment, seed
from tests.test_scoring import evidence


@pytest.mark.parametrize(
    "scores",
    [
        [(0, 0), (1, 0), (0, 0), (0, 1)],
        [(0, 0), (8, 0), (1, 0), (1, 1)],
        [(0, 0), (1, 0), (0, 0), (1, 0)],
    ],
)
def test_score_corrections_do_not_confirm_disputed_goals(scores):
    game = score_anchors(evidence(scores, final=True))[0]
    assert game["final"]["score"] == list(scores[-1])
    assert not game["transitions"]
    assert any("Conflicting" in gap for gap in game["gaps"])


def test_goal_events_are_consumed_once_even_with_duplicate_overlap():
    items = evidence([(0, 0), (1, 0), (2, 0)], final=True)
    for item, times in zip(items, [[5], [5, 11], [11]], strict=True):
        item.segment.events = [
            GameEvent(
                file_time=t,
                event_type="goal",
                description="Goal",
                team="PIT",
                player=None,
                is_replay=False,
                certainty="observed",
            )
            for t in times
        ]
    transitions = score_anchors(items)[0]["transitions"]
    used = set()
    assert [goal_moment(t, items, "one", used)[0] for t in transitions] == [5, 11]
    assert goal_moment(transitions[-1], items, "one", used) is None


async def test_answer_represents_scored_draw_spoken_and_missing_files(settings):
    items = evidence([(0, 0), (1, 0)], final=True)
    draw = evidence([(0, 0)], final=True)[0]
    draw.segment.content_id = "draw"
    draw.citation = 3
    spoken = Evidence(
        citation=4,
        kind="timeline",
        text="Final two nil",
        segment=make_segment(content="spoken", text="Final two nil"),
    )
    spoken.segment.source = "Spoken match"
    items += [draw, spoken]
    coverage = Coverage(
        mode="whole_match",
        scanned_segments=4,
        included_segments=4,
        complete=False,
        content_ids=["one", "draw", "spoken", "missing"],
        note="partial",
    )
    ai = AI(settings)
    ai.parse_answer = AsyncMock(
        return_value=SimpleNamespace(
            goal_1=SimpleNamespace(
                scorer=None,
                mechanism="Observed goal",
                citations=[2],
            )
        )
    )
    try:
        answer = "".join([part async for part in ai.answer("Final score?", [], items, coverage)])
        assert "1–0" in answer and "0–0" in answer
        assert "Spoken match" in answer and "Selected source 4" in answer
        assert "(one)" not in answer and "(spoken)" not in answer and "missing" not in answer
        assert "Insufficient confirmed" in answer and "partial" in answer
        assert ai.parse_answer.await_count == 1
    finally:
        await ai.close()


async def test_zero_zero_answer_does_not_call_goal_model(settings):
    items = evidence([(0, 0)], final=True)
    ai = AI(settings)
    ai.parse_answer = AsyncMock(side_effect=AssertionError("no goals to explain"))
    try:
        result = await ai.explain_goals("Final score?", items, score_anchors(items))
        assert "0–0" in result
        ai.parse_answer.assert_not_called()
    finally:
        await ai.close()


async def test_capped_timeline_uses_actual_tails_per_file_and_filters(index):
    segments = [
        make_segment(content=c, i=i, start=i * 6)
        for c in ("one", "two", "excluded")
        for i in range(40)
    ]
    await seed(index, segments)
    selected, complete = await index.timeline(["one", "two"], limit=20)
    assert not complete and len(selected) == 20
    assert {s.content_id for s in selected} == {"one", "two"}
    for content in ("one", "two"):
        indices = [s.segment_index for s in selected if s.content_id == content]
        assert indices == list(range(5)) + list(range(35, 40))


async def test_missing_and_budget_excluded_files_remain_in_coverage(settings, index):
    await seed(index, [make_segment(content="one", i=i, start=i * 6) for i in range(4)])
    request = SearchRequest(query="Final score?", content_ids=["one", "missing"])
    items, coverage = await Retriever(settings, FakeAI(), index).prepare(request)
    assert items and not coverage.complete
    assert coverage.content_ids == ["one", "missing"]
    settings.timeline_context_tokens = 1
    items, coverage = await Retriever(settings, FakeAI(), index).prepare(request)
    assert not items and not coverage.complete
    assert coverage.content_ids == ["one", "missing"]


async def test_unscoped_timeline_discovers_files_before_applying_cap(index):
    await seed(
        index,
        [make_segment(content=c, i=i, start=i * 6) for c in ("one", "two") for i in range(30)],
    )
    selected, complete = await index.timeline(limit=20)
    assert not complete
    assert {(s.content_id, s.segment_index) for s in selected if s.segment_index == 29} == {
        ("one", 29),
        ("two", 29),
    }


async def test_whole_match_document_result_uses_grounded_completion(settings):
    import json

    item = Evidence(
        citation=1,
        kind="timeline",
        text="Final score: Blue 2, Red 0.",
        segment=make_segment(content="document-private-id", text="Final score: Blue 2, Red 0."),
    )
    item.segment.content_type = "document"
    coverage = Coverage(
        mode="whole_match",
        scanned_segments=1,
        included_segments=1,
        complete=False,
        content_ids=["document-private-id", "missing-private-id"],
        note="Missing selected file",
    )
    ai = AI(settings)
    ai.explain_goals = AsyncMock(side_effect=AssertionError("No scoreboard anchors"))

    class Stream:
        async def __aiter__(self):
            yield SimpleNamespace(type="response.output_text.delta", delta="Blue won 2–0 [1].")
            yield SimpleNamespace(type="response.completed")

        close = AsyncMock()

    stream = Stream()
    ai.answer_client.responses.create = AsyncMock(return_value=stream)
    try:
        answer = "".join([text async for text in ai.answer("Final score?", [], [item], coverage)])
        assert answer == "Blue won 2–0 [1]."
        ai.explain_goals.assert_not_called()
        call = ai.answer_client.responses.create.call_args.kwargs
        payload = json.loads(call["input"])
        assert payload["evidence"][0]["transcript"] == item.segment.transcript
        assert payload["selected_sources_without_evidence"] == [
            {"content_id": "missing-private-id", "label": "Selected source 2"}
        ]
        assert "explicitly state that its result is unavailable" in call["instructions"]
        stream.close.assert_awaited_once()
    finally:
        await ai.close()
