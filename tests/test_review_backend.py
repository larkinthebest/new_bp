import asyncio
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from app.ingestion import Ingestor, write_checkpoint
from app.main import create_app
from app.models import Coverage, Metadata, VideoObservation
from app.storage import ChatDeletedError, Storage
from app.upload_limits import MULTIPART_OVERHEAD_BYTES
from tests.conftest import FakeAI


@pytest.fixture
async def backend(settings):
    app = create_app(settings)
    store = Storage(settings.data_dir / "synthetic.sqlite")
    await store.initialize()
    calls = []

    async def prepare(body, history):
        calls.append((body.model_dump(), history))
        return [], Coverage(
            mode="local",
            scanned_segments=0,
            included_segments=0,
            complete=False,
            content_ids=body.content_ids,
            note="synthetic",
        )

    app.state.storage = store
    app.state.retriever = SimpleNamespace(prepare=prepare)
    app.state.ai = FakeAI()
    app.state.chat_gate = asyncio.Semaphore(3)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        yield app, client, calls


async def add_source(app, content_id):
    await app.state.storage.run(
        "INSERT INTO contents(id,name,path,metadata,status) VALUES (?,?,?,'{}','ready')",
        (content_id, content_id + ".txt", content_id + ".txt"),
    )


def chat_event(response):
    return json.loads(
        next(
            e.split("data: ", 1)[1]
            for e in response.text.split("\n\n")
            if e.startswith("event: chat")
        )
    )


async def test_chat_scope_snapshot_restore_and_reject_changed_filter(backend):
    app, client, calls = backend
    await add_source(app, "one")
    await add_source(app, "two")
    response = await client.post(
        "/api/chat", json={"query": "score", "all_sources": True, "match_id": "match-a"}
    )
    event = chat_event(response)
    chat_id = event["id"]
    assert event["scope"] == {
        "content_ids": ["one", "two"],
        "all_sources": False,
        "match_id": "match-a",
    }
    scope = (await client.get(f"/api/chats/{chat_id}/scope")).json()
    assert scope == {**event["scope"], "available": True, "usable": True}
    await add_source(app, "three")
    assert (
        await client.post("/api/chat", json={"query": "followup", "chat_id": chat_id})
    ).status_code == 200
    assert calls[-1][0]["content_ids"] == ["one", "two"]
    assert calls[-1][0]["match_id"] == "match-a"
    count = len(calls)
    for changed in [
        {"content_ids": []},
        {"content_ids": [""]},
        {"content_ids": ["three"]},
        {"all_sources": True},
        {"match_id": "match-b"},
        {"match_id": None},
    ]:
        result = await client.post(
            "/api/chat", json={"query": "followup", "chat_id": chat_id, **changed}
        )
        assert result.status_code == 409
    assert len(calls) == count
    # Source order/duplicates represent the same immutable set.
    assert (
        await client.post(
            "/api/chat",
            json={"query": "followup", "chat_id": chat_id, "content_ids": ["two", "one", "one"]},
        )
    ).status_code == 200
    await app.state.storage.run("DELETE FROM contents WHERE id='one'")
    scope = (await client.get(f"/api/chats/{chat_id}/scope")).json()
    assert scope["available"] is True and scope["usable"] is False
    assert scope["content_ids"] == ["one", "two"]
    assert (
        await client.post("/api/chat", json={"query": "followup", "chat_id": chat_id})
    ).status_code == 404


async def test_legacy_chat_scope_never_inferred_from_citations(backend):
    app, client, calls = backend
    await add_source(app, "one")
    chat = await app.state.storage.create_chat("legacy")
    await app.state.storage.save_turn(chat, "q", "a", [{"segment": {"content_id": "one"}}])
    scope = (await client.get(f"/api/chats/{chat}/scope")).json()
    assert scope == {
        "content_ids": [],
        "all_sources": False,
        "match_id": None,
        "available": False,
        "usable": False,
    }
    response = await client.post(
        "/api/chat", json={"query": "followup", "chat_id": chat, "content_ids": ["one"]}
    )
    assert response.status_code == 409 and "new analysis" in response.json()["detail"]
    assert calls == []
    assert len((await client.get(f"/api/chats/{chat}")).json()) == 2


async def test_all_sources_over_request_limit_rejected_before_chat_creation(backend):
    app, client, calls = backend
    for i in range(31):
        await add_source(app, f"source-{i}")
    response = await client.post("/api/chat", json={"query": "score", "all_sources": True})
    assert response.status_code == 422 and "30" in response.json()["detail"]
    assert calls == [] and (await client.get("/api/chats")).json() == []


async def test_generation_timeout_does_not_save_partial_turn(backend):
    app, client, _ = backend
    await add_source(app, "one")

    async def timed_out(body, history):
        raise TimeoutError("synthetic provider deadline")

    app.state.retriever.prepare = timed_out
    response = await client.post("/api/chat", json={"query": "score", "content_ids": ["one"]})
    assert "event: error" in response.text and "event: done" not in response.text
    assert await app.state.storage.messages(chat_event(response)["id"]) == []


async def test_chat_deleted_during_generation_cannot_return_or_persist(backend):
    app, client, _ = backend
    await add_source(app, "one")
    chat = await app.state.storage.create_chat(
        "race", {"content_ids": ["one"], "all_sources": False}
    )
    started, release = asyncio.Event(), asyncio.Event()
    original = app.state.retriever.prepare

    async def paused(body, history):
        started.set()
        await release.wait()
        return await original(body, history)

    app.state.retriever.prepare = paused
    task = asyncio.create_task(
        client.post("/api/chat", json={"query": "q", "chat_id": chat, "content_ids": ["one"]})
    )
    try:
        await asyncio.wait_for(started.wait(), 3)
        assert (await client.delete(f"/api/chats/{chat}")).status_code == 204
        release.set()
        response = await asyncio.wait_for(task, 3)
    finally:
        release.set()
        if not task.done():
            task.cancel()
    assert "event: error" in response.text and "event: done" not in response.text
    assert "deleted" in response.text
    assert (await client.get(f"/api/chats/{chat}")).status_code == 404
    assert (await client.get(f"/api/chats/{chat}/scope")).status_code == 404
    assert await app.state.storage.messages(chat) == []
    assert (await client.delete(f"/api/chats/{chat}")).status_code == 204
    with pytest.raises(ChatDeletedError):
        await app.state.storage.message(chat, "user", "late")
    with pytest.raises(ChatDeletedError):
        await app.state.storage.save_turn(chat, "late", "answer", [])


async def test_chat_delete_transaction_rolls_back_both_tables(backend):
    app, _, _ = backend
    store = app.state.storage
    chat = await store.create_chat("rollback")
    await store.save_turn(chat, "q", "a", [])
    await store.run(
        "CREATE TRIGGER fail_delete BEFORE DELETE ON chats BEGIN SELECT RAISE(ABORT, 'synthetic failure'); END"
    )
    with pytest.raises(sqlite3.IntegrityError):
        await store.delete_chat(chat)
    assert len((await store.chat_snapshot(chat))["messages"]) == 2
    await store.run("DROP TRIGGER fail_delete")
    await store.delete_chat(chat)
    assert await store.chat_snapshot(chat) is None


async def test_additive_scope_migration_preserves_legacy_data(tmp_path):
    path = tmp_path / "legacy.sqlite"
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(
            "CREATE TABLE chats(id TEXT PRIMARY KEY,title TEXT NOT NULL,created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)"
        )
        db.execute("INSERT INTO chats(id,title) VALUES ('legacy','keep')")
    store = Storage(path)
    await store.initialize()
    await store.initialize()
    rows = await store.run("SELECT * FROM chats", fetch=True)
    assert len(rows) == 1 and rows[0]["title"] == "keep" and rows[0]["scope"] is None
    # Explicitly closed SQLite connections allow immediate Windows file removal.
    path.unlink()


async def test_scope_endpoints_and_upload_reject_unauthorized_before_read(backend, settings):
    app, client, _ = backend
    chat = await app.state.storage.create_chat("protected")
    settings.app_token = "synthetic-token"
    assert (await client.get(f"/api/chats/{chat}/scope")).status_code == 401
    assert (await client.delete(f"/api/chats/{chat}")).status_code == 401
    read = []

    async def body():
        read.append(True)
        yield b"upload"

    assert (await client.post("/api/contents", content=body())).status_code == 401
    assert read == [] and await app.state.storage.chat_snapshot(chat) is not None


async def test_upload_content_length_rejected_without_multipart_spool(
    backend, settings, monkeypatch
):
    _, client, _ = backend
    settings.max_upload_mb = 1
    spools = []
    monkeypatch.setattr(
        "starlette.formparsers.SpooledTemporaryFile", lambda **kwargs: spools.append(kwargs)
    )
    response = await client.post(
        "/api/contents",
        content=b"synthetic",
        headers={
            "content-length": str(2 * 1024 * 1024),
            "content-type": "multipart/form-data; boundary=synthetic",
        },
    )
    assert response.status_code == 413 and spools == []


async def test_chunked_upload_stops_receiving_and_closes_spool(backend, settings, monkeypatch):
    app, client, _ = backend
    settings.max_upload_mb = 1
    import starlette.formparsers as parsers

    original = parsers.SpooledTemporaryFile
    spools = []

    def spool(**kwargs):
        file = original(**kwargs)
        spools.append(file)
        return file

    monkeypatch.setattr(parsers, "SpooledTemporaryFile", spool)
    received = []
    header = b'--synthetic\r\nContent-Disposition: form-data; name="file"; filename="test.txt"\r\nContent-Type: text/plain\r\n\r\n'

    async def chunks():
        yield header
        for i in range(64):
            received.append(i)
            yield b"x" * (64 * 1024)
        yield b"\r\n--synthetic--\r\n"

    response = await client.post(
        "/api/contents",
        content=chunks(),
        headers={"content-type": "multipart/form-data; boundary=synthetic"},
    )
    assert response.status_code == 413
    assert len(received) * 64 * 1024 <= 1024 * 1024 + MULTIPART_OVERHEAD_BYTES + 64 * 1024
    assert len(received) < 64 and spools and all(s.closed for s in spools)
    assert await app.state.storage.run("SELECT * FROM contents", fetch=True) == []
    assert not (settings.data_dir / "uploads").exists()


async def test_exact_file_limit_accepts_bounded_multipart_overhead(backend, settings):
    app, client, _ = backend
    settings.max_upload_mb = 1
    response = await client.post(
        "/api/contents", files={"file": ("exact.txt", b"x" * 1024 * 1024)}, data={"metadata": "{}"}
    )
    assert response.status_code == 202
    row = await app.state.storage.content(response.json()["id"])
    assert Path(row["path"]).stat().st_size == 1024 * 1024
    response = await client.post(
        "/api/contents", files={"file": ("over.txt", b"x" * (1024 * 1024 + 1))}
    )
    assert response.status_code == 413
    assert len(await app.state.storage.run("SELECT * FROM contents", fetch=True)) == 1
    assert len(list((settings.data_dir / "uploads").iterdir())) == 1


@pytest.mark.parametrize("stage", ["speech", "vision"])
@pytest.mark.parametrize("corrupt", ["{", "{}", '{"start": "wrong", "end": -1, "text": 3}'])
async def test_corrupt_or_schema_invalid_checkpoint_recomputed(
    settings, monkeypatch, stage, corrupt
):
    calls = {"speech": 0, "vision": 0}

    class MediaAI:
        async def transcribe(self, target, offset):
            calls["speech"] += 1
            return [{"start": 0, "end": 1, "text": "synthetic speech"}]

        async def vision(self, frames, metadata):
            calls["vision"] += 1
            return VideoObservation(
                sport="football", description="synthetic video", scores=[], events=[]
            )

    async def command(*args, **kwargs):
        return json.dumps(
            {
                "format": {"duration": "1"},
                "streams": [{"codec_type": "audio"}, {"codec_type": "video"}],
            }
        ).encode()

    async def frames(settings, path, root, index, start, end):
        target = root / "synthetic.jpg"
        target.write_bytes(b"frame")
        return [(0.0, target)]

    async def run(*args, **kwargs):
        pass

    monkeypatch.setattr("app.ingestion.command", command)
    monkeypatch.setattr("app.ingestion.extract_frames", frames)
    path = settings.data_dir / "synthetic.mp4"
    path.write_bytes(b"synthetic")
    content = {"id": "synthetic", "name": "synthetic.mp4", "path": str(path)}
    ingestor = Ingestor(settings, MediaAI(), None, SimpleNamespace(run=run))
    first = await ingestor.media(content, Metadata())
    cache = next((settings.data_dir / "checkpoints" / "synthetic").iterdir())
    checkpoint = cache / ("speech-0.json" if stage == "speech" else "vision-0.json")
    checkpoint.write_text(corrupt, encoding="utf-8")
    assert await ingestor.media(content, Metadata()) == first
    assert calls[stage] == 2 and calls["vision" if stage == "speech" else "speech"] == 1
    assert await ingestor.media(content, Metadata()) == first
    assert calls[stage] == 2
    assert not list(cache.glob("*.tmp"))


@pytest.mark.parametrize("failure", ["replace", "fsync"])
def test_atomic_checkpoint_failure_preserves_previous_valid_file(tmp_path, monkeypatch, failure):
    path = tmp_path / "speech.json"
    path.write_text('[{"text":"keep"}]', encoding="utf-8")

    def fail(*args):
        raise OSError("synthetic write failure")

    monkeypatch.setattr(f"app.ingestion.os.{failure}", fail)
    with pytest.raises(OSError):
        write_checkpoint(path, [{"text": "replace"}])
    assert json.loads(path.read_text(encoding="utf-8")) == [{"text": "keep"}]
    assert list(tmp_path.iterdir()) == [path]
