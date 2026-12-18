import asyncio
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from uuid import uuid4


class ChatDeletedError(ValueError):
    pass


class ScopeUnavailableError(ValueError):
    pass


def normalize_scope(scope):
    """Source order and duplicate IDs do not change the conversation scope."""
    if (
        not isinstance(scope, dict)
        or not {"content_ids", "all_sources"} <= set(scope)
        or set(scope) - {"content_ids", "all_sources", "match_id"}
    ):
        raise ValueError("Invalid chat scope")
    ids, all_sources = scope["content_ids"], scope["all_sources"]
    if (
        not isinstance(ids, list)
        or not all(isinstance(value, str) and value for value in ids)
        or not isinstance(all_sources, bool)
        or (all_sources and ids)
        or (not all_sources and not ids)
        or (scope.get("match_id") is not None and not isinstance(scope["match_id"], str))
    ):
        raise ValueError("Invalid chat scope")
    return {
        "content_ids": sorted(set(ids)),
        "all_sources": all_sources,
        "match_id": scope.get("match_id"),
    }


class Storage:
    """One local workspace. Short WAL transactions, durable ingestion queue."""

    def __init__(self, path: Path):
        self.path = path

    def _run(self, sql, args=(), fetch=False):
        with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
            db.row_factory = sqlite3.Row
            cursor = db.execute(sql, args)
            return [dict(r) for r in cursor.fetchall()] if fetch else None

    async def run(self, sql, args=(), fetch=False):
        return await asyncio.to_thread(self._run, sql, args, fetch)

    async def initialize(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        await self.run("PRAGMA journal_mode=WAL")
        await self.run("""CREATE TABLE IF NOT EXISTS contents (
            id TEXT PRIMARY KEY, name TEXT NOT NULL, path TEXT NOT NULL,
            metadata TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'queued',
            progress TEXT NOT NULL DEFAULT 'Queued', error TEXT,
            segments INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""")
        await self.run("""CREATE TABLE IF NOT EXISTS chats (
            id TEXT PRIMARY KEY, title TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""")
        columns = await self.run("PRAGMA table_info(chats)", fetch=True)
        if not any(c["name"] == "scope" for c in columns):
            await self.run("ALTER TABLE chats ADD COLUMN scope TEXT")
        await self.run("CREATE TABLE IF NOT EXISTS deleted_contents (id TEXT PRIMARY KEY)")
        await self.run("""CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT, chat_id TEXT NOT NULL,
            role TEXT NOT NULL, content TEXT NOT NULL, sources TEXT NOT NULL DEFAULT '[]')""")
        columns = await self.run("PRAGMA table_info(messages)", fetch=True)
        if not any(c["name"] == "coverage" for c in columns):
            await self.run("ALTER TABLE messages ADD COLUMN coverage TEXT")
        await self.run(
            "UPDATE contents SET status='queued', progress='Resuming' WHERE status='running'"
        )

    async def content(self, content_id):
        rows = await self.run("SELECT * FROM contents WHERE id=?", (content_id,), True)
        return rows[0] if rows else None

    async def mark_deleting(self, content_id):
        def commit():
            with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
                db.execute("INSERT OR IGNORE INTO deleted_contents(id) VALUES (?)", (content_id,))
                db.execute(
                    "UPDATE contents SET status='deleting',progress='Deleting source',error=NULL WHERE id=?",
                    (content_id,),
                )

        await asyncio.to_thread(commit)

    async def delete_content(self, content_id):
        """Remove the library entry and stored evidence copies in one transaction."""

        def commit():
            with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
                db.execute("BEGIN IMMEDIATE")
                for message_id, raw in db.execute("SELECT id,sources FROM messages"):
                    sources = json.loads(raw)
                    kept = [
                        s for s in sources if s.get("segment", {}).get("content_id") != content_id
                    ]
                    if len(kept) != len(sources):
                        db.execute(
                            "UPDATE messages SET sources=?,coverage=NULL WHERE id=?",
                            (json.dumps(kept, ensure_ascii=False), message_id),
                        )
                db.execute("DELETE FROM contents WHERE id=?", (content_id,))

        await asyncio.to_thread(commit)

    async def create_chat(self, title, scope=None):
        chat_id = str(uuid4())
        scope = normalize_scope(scope) if scope is not None else None
        raw_scope = json.dumps(scope) if scope is not None else None

        def commit():
            with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
                db.execute("BEGIN IMMEDIATE")
                if scope and not scope["all_sources"]:
                    ready = {
                        r[0] for r in db.execute("SELECT id FROM contents WHERE status='ready'")
                    }
                    if not set(scope["content_ids"]) <= ready:
                        raise ScopeUnavailableError("Selected sources are no longer ready")
                db.execute(
                    "INSERT INTO chats(id,title,scope) VALUES (?,?,?)",
                    (chat_id, title[:80], raw_scope),
                )

        await asyncio.to_thread(commit)
        return chat_id

    async def chat_snapshot(self, chat_id):
        """Read existence, scope, availability and messages from one SQL snapshot."""

        def read():
            with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
                db.row_factory = sqlite3.Row
                db.execute("BEGIN")
                row = db.execute("SELECT * FROM chats WHERE id=?", (chat_id,)).fetchone()
                if row is None:
                    return None
                scope = None
                if row["scope"] is not None:
                    try:
                        scope = normalize_scope(json.loads(row["scope"]))
                    except (ValueError, TypeError):
                        pass
                ready = {r[0] for r in db.execute("SELECT id FROM contents WHERE status='ready'")}
                available = bool(scope) and (
                    bool(ready) if scope["all_sources"] else set(scope["content_ids"]) <= ready
                )
                messages = [
                    dict(r)
                    for r in db.execute(
                        "SELECT * FROM messages WHERE chat_id=? ORDER BY id", (chat_id,)
                    )
                ]
                return {
                    "scope": scope,
                    "available": scope is not None,
                    "usable": available,
                    "messages": messages,
                }

        snapshot = await asyncio.to_thread(read)
        if snapshot:
            self._decode_messages(snapshot["messages"])
        return snapshot

    async def delete_chat(self, chat_id):
        def commit():
            with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
                db.execute("BEGIN IMMEDIATE")
                db.execute("DELETE FROM messages WHERE chat_id=?", (chat_id,))
                db.execute("DELETE FROM chats WHERE id=?", (chat_id,))

        await asyncio.to_thread(commit)

    @staticmethod
    def _decode_messages(rows):
        for row in rows:
            row["sources"] = json.loads(row["sources"])
            row["coverage"] = json.loads(row["coverage"]) if row.get("coverage") else None

    async def messages(self, chat_id):
        rows = await self.run(
            "SELECT * FROM messages WHERE chat_id=? ORDER BY id", (chat_id,), True
        )
        self._decode_messages(rows)
        return rows

    async def message(self, chat_id, role, content, sources=None):
        def commit():
            with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
                db.execute("BEGIN IMMEDIATE")
                if not db.execute("SELECT id FROM chats WHERE id=?", (chat_id,)).fetchone():
                    raise ChatDeletedError("Chat was deleted")
                db.execute(
                    "INSERT INTO messages(chat_id,role,content,sources) VALUES (?,?,?,?)",
                    (chat_id, role, content, json.dumps(sources or [], ensure_ascii=False)),
                )

        await asyncio.to_thread(commit)

    async def save_turn(self, chat_id, question, answer, sources, coverage=None):
        def commit():
            with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
                db.execute("BEGIN IMMEDIATE")
                if not db.execute("SELECT id FROM chats WHERE id=?", (chat_id,)).fetchone():
                    raise ChatDeletedError("Chat was deleted")
                deleted = {row[0] for row in db.execute("SELECT id FROM deleted_contents")}
                kept = [s for s in sources if s.get("segment", {}).get("content_id") not in deleted]
                db.executemany(
                    "INSERT INTO messages(chat_id,role,content,sources,coverage) VALUES (?,?,?,?,?)",
                    [
                        (chat_id, "user", question, "[]", None),
                        (
                            chat_id,
                            "assistant",
                            answer,
                            json.dumps(kept, ensure_ascii=False),
                            json.dumps(coverage)
                            if coverage and len(kept) == len(sources)
                            else None,
                        ),
                    ],
                )

        await asyncio.to_thread(commit)
