"""Crash-safe, SIGBUS-safe multi-process dual-slab store (SQLite WAL + FTS5 + mmap int8/norm/b192 slabs).

Pure Python stdlib + fixed package-dir `libcuendillar.so` (with pure-Python fallback).
"""
from __future__ import annotations

import ctypes
import fcntl
import json
import math
import mmap
import os
import pathlib
import sqlite3
import struct
import sys
import uuid
from contextlib import contextmanager
from typing import Any, Iterator, Optional

from .lexicon import CDLXEncoder
from .models import (
    MAX_CONTENT_CHARS,
    MemoryRecord,
    extract_fts_tokens,
    make_summary,
    normalize_hash,
    utc_now_iso,
)

SCHEMA_VERSION = 1
SLAB_HEADER_SIZE = 64
SLAB_HEADER_FMT = "<4sIIIQ40s"  # magic(4), version(4), dim(4), record_size(4), generation(8), reserved(40)

MAGIC_I8 = b"CDV8"
MAGIC_F32 = b"CDNF"
MAGIC_B192 = b"CDB2"
SLAB_VERSION = 1

_LIB_CACHE: Optional[ctypes.CDLL] = None
_LIB_TRIED = False


def _load_c_kernel() -> Optional[ctypes.CDLL]:
    """Load libcuendillar.so strictly from this package directory (never LD_LIBRARY_PATH/CWD)."""
    global _LIB_CACHE, _LIB_TRIED
    if _LIB_TRIED:
        return _LIB_CACHE
    _LIB_TRIED = True
    lib_path = pathlib.Path(__file__).resolve().parent / "libcuendillar.so"
    if not lib_path.exists():
        return None
    try:
        lib = ctypes.CDLL(str(lib_path))
        if lib.cdl_is_little_endian() != 1:
            return None
        lib.cdl_cosine_topk_i8.argtypes = [
            ctypes.POINTER(ctypes.c_int8),
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_int8),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.cdl_cosine_topk_i8.restype = ctypes.c_size_t

        lib.cdl_cosine_subset_i8.argtypes = [
            ctypes.POINTER(ctypes.c_int8),
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_int8),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.cdl_cosine_subset_i8.restype = None

        lib.cdl_hamming_scan_b192.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint16),
        ]
        lib.cdl_hamming_scan_b192.restype = None
        _LIB_CACHE = lib
    except OSError:
        _LIB_CACHE = None
    return _LIB_CACHE


def _pack_slab_header(magic: bytes, dim: int, record_size: int, generation: int) -> bytes:
    return struct.pack(SLAB_HEADER_FMT, magic, SLAB_VERSION, dim, record_size, generation, b"\x00" * 40)


def _read_slab_header(path: pathlib.Path, expected_magic: bytes, expected_dim: int, expected_rec: int) -> int:
    data = path.read_bytes()[:SLAB_HEADER_SIZE]
    if len(data) < SLAB_HEADER_SIZE:
        raise ValueError(f"Slab header truncated: {path}")
    magic, ver, dim, rec_sz, gen, _ = struct.unpack(SLAB_HEADER_FMT, data)
    if magic != expected_magic or ver != SLAB_VERSION or dim != expected_dim or rec_sz != expected_rec:
        raise ValueError(
            f"Slab header mismatch in {path}: got {(magic, ver, dim, rec_sz)} expected {(expected_magic, SLAB_VERSION, expected_dim, expected_rec)}"
        )
    return int(gen)


def _fsync_dir(directory: pathlib.Path) -> None:
    try:
        fd = os.open(str(directory), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


class _MappedSlab:
    """SIGBUS-safe mmap wrapper that re-stats inode+size before every read."""

    def __init__(self, path: pathlib.Path, magic: bytes, dim: int, rec_size: int) -> None:
        self.path = path
        self.magic = magic
        self.dim = dim
        self.rec_size = rec_size
        self._fp: Optional[Any] = None
        self._mm: Optional[mmap.mmap] = None
        self._ino: int = -1
        self._size: int = 0
        self.generation: int = 1

    def close(self) -> None:
        if self._mm is not None:
            try:
                self._mm.close()
            finally:
                self._mm = None
        if self._fp is not None:
            try:
                self._fp.close()
            finally:
                self._fp = None
        self._ino = -1
        self._size = 0

    def ensure_mapped(self) -> tuple[Optional[mmap.mmap], int]:
        """Re-stat file; remap on inode change (compaction) or growth. Returns `(mm, slot_count)`."""
        st = os.stat(self.path)
        if self._mm is not None and st.st_ino == self._ino and st.st_size == self._size:
            slots = max(0, (self._size - SLAB_HEADER_SIZE) // self.rec_size)
            return self._mm, slots

        self.close()
        if st.st_size < SLAB_HEADER_SIZE:
            raise ValueError(f"Corrupt slab {self.path}: size {st.st_size}")

        self._fp = self.path.open("rb")
        self._ino = st.st_ino
        self._size = st.st_size
        self._mm = mmap.mmap(self._fp.fileno(), st.st_size, access=mmap.ACCESS_COPY)
        magic, ver, dim, rec_sz, gen, _ = struct.unpack_from(SLAB_HEADER_FMT, self._mm, 0)
        if magic != self.magic or ver != SLAB_VERSION or dim != self.dim or rec_sz != self.rec_size:
            self.close()
            raise ValueError(f"Invalid slab header in {self.path}")
        self.generation = int(gen)
        slots = max(0, (self._size - SLAB_HEADER_SIZE) // self.rec_size)
        return self._mm, slots


class CuendillarStore:
    """Authoritative SQLite WAL+FTS5 catalog + crash-safe mmap vector slabs."""

    def __init__(self, data_dir: str | pathlib.Path, *, dim: int = 192) -> None:
        if sys.byteorder != "little":
            raise RuntimeError("CuendillarStore requires a little-endian host")
        self.data_dir = pathlib.Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.dim = int(dim)
        self.b_size = self.dim // 8

        self.db_path = self.data_dir / "memories.db"
        self.lock_path = self.data_dir / ".slab.lock"
        self.i8_path = self.data_dir / "vectors.i8"
        self.f32_path = self.data_dir / "norms.f32"
        self.b192_path = self.data_dir / "vectors.b192"

        self._lib = _load_c_kernel()
        self._conn = self._open_db()
        self._ensure_slabs_initialized()

        self._slab_i8 = _MappedSlab(self.i8_path, MAGIC_I8, self.dim, self.dim)
        self._slab_f32 = _MappedSlab(self.f32_path, MAGIC_F32, self.dim, 4)
        self._slab_b192 = _MappedSlab(self.b192_path, MAGIC_B192, self.dim, self.b_size)

    def __enter__(self) -> "CuendillarStore":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        for s in (getattr(self, "_slab_i8", None), getattr(self, "_slab_f32", None), getattr(self, "_slab_b192", None)):
            if s is not None:
                s.close()
        conn = getattr(self, "_conn", None)
        if conn is not None:
            try:
                conn.close()
            finally:
                self._conn = None

    @contextmanager
    def _write_lock(self) -> Iterator[None]:
        fd = os.open(str(self.lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)

    def _open_db(self) -> sqlite3.Connection:
        with self._write_lock():
            conn = sqlite3.connect(str(self.db_path), timeout=15.0, isolation_level=None)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA busy_timeout=10000")
            uv = conn.execute("PRAGMA user_version").fetchone()[0]
            if uv > SCHEMA_VERSION:
                conn.close()
                raise RuntimeError(f"Unsupported schema user_version={uv} > {SCHEMA_VERSION}")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'general',
                    tags TEXT NOT NULL DEFAULT '[]',
                    session_id TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    created_ts REAL NOT NULL,
                    updated_at TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'active',
                    content_hash TEXT NOT NULL,
                    vector_slot INTEGER NOT NULL DEFAULT -1,
                    synced INTEGER NOT NULL DEFAULT 0
                );
                CREATE INDEX IF NOT EXISTS idx_mem_created_ts ON memories(created_ts);
                CREATE INDEX IF NOT EXISTS idx_mem_category ON memories(category);
                CREATE INDEX IF NOT EXISTS idx_mem_status_hash ON memories(status, content_hash);
                CREATE INDEX IF NOT EXISTS idx_mem_status_synced ON memories(status, synced);
                CREATE INDEX IF NOT EXISTS idx_mem_slot ON memories(vector_slot);

                CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
                    content, summary, tags, category,
                    content='memories',
                    content_rowid='rowid',
                    tokenize='unicode61'
                );

                CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
                    INSERT INTO memories_fts(rowid, content, summary, tags, category)
                    VALUES (new.rowid, new.content, new.summary, new.tags, new.category);
                END;
                CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
                    INSERT INTO memories_fts(memories_fts, rowid, content, summary, tags, category)
                    VALUES ('delete', old.rowid, old.content, old.summary, old.tags, old.category);
                END;
                CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE OF content, summary, tags, category ON memories BEGIN
                    INSERT INTO memories_fts(memories_fts, rowid, content, summary, tags, category)
                    VALUES ('delete', old.rowid, old.content, old.summary, old.tags, old.category);
                    INSERT INTO memories_fts(rowid, content, summary, tags, category)
                    VALUES (new.rowid, new.content, new.summary, new.tags, new.category);
                END;
                """
            )
            if uv == 0:
                conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
            return conn

    def _ensure_slabs_initialized(self) -> None:
        with self._write_lock():
            for path, magic, rec_sz in (
                (self.i8_path, MAGIC_I8, self.dim),
                (self.f32_path, MAGIC_F32, 4),
                (self.b192_path, MAGIC_B192, self.b_size),
            ):
                if not path.exists():
                    tmp = path.with_suffix(path.suffix + f".init.{os.getpid()}")
                    with tmp.open("wb") as f:
                        f.write(_pack_slab_header(magic, self.dim, rec_sz, generation=1))
                        f.flush()
                        os.fsync(f.fileno())
                    os.replace(tmp, path)
                    _fsync_dir(self.data_dir)
                else:
                    _read_slab_header(path, magic, self.dim, rec_sz)

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> MemoryRecord:
        try:
            tags = json.loads(row["tags"] or "[]")
        except json.JSONDecodeError:
            tags = []
        return MemoryRecord(
            id=row["id"],
            content=row["content"],
            summary=row["summary"],
            category=row["category"],
            tags=tags,
            session_id=row["session_id"],
            created_at=row["created_at"],
            created_ts=float(row["created_ts"]),
            updated_at=row["updated_at"],
            status=row["status"],
            content_hash=row["content_hash"],
            vector_slot=int(row["vector_slot"]),
            synced=int(row["synced"]),
        )

    def find_active_by_hash(self, content_hash: str) -> Optional[MemoryRecord]:
        row = self._conn.execute(
            "SELECT * FROM memories WHERE status='active' AND content_hash=? LIMIT 1",
            (content_hash,),
        ).fetchone()
        return self._row_to_record(row) if row else None

    def get_by_id(self, memory_id: str) -> Optional[MemoryRecord]:
        row = self._conn.execute("SELECT * FROM memories WHERE id=?", (memory_id,)).fetchone()
        return self._row_to_record(row) if row else None

    def get_by_slots(self, slots: list[int]) -> dict[int, MemoryRecord]:
        if not slots:
            return {}
        placeholders = ",".join("?" for _ in slots)
        rows = self._conn.execute(
            f"SELECT * FROM memories WHERE vector_slot IN ({placeholders})",
            slots,
        ).fetchall()
        return {int(r["vector_slot"]): self._row_to_record(r) for r in rows}

    def _next_slot_locked(self) -> int:
        row = self._conn.execute("SELECT MAX(vector_slot) AS m FROM memories WHERE synced=1 AND vector_slot >= 0").fetchone()
        db_next = 0 if row["m"] is None else int(row["m"]) + 1
        i8_slots = (self.i8_path.stat().st_size - SLAB_HEADER_SIZE) // self.dim
        f32_slots = (self.f32_path.stat().st_size - SLAB_HEADER_SIZE) // 4
        b_slots = (self.b192_path.stat().st_size - SLAB_HEADER_SIZE) // self.b_size
        # If any slab had trailing torn bytes beyond committed db_next, trim them safely under lock before append
        if i8_slots != db_next or f32_slots != db_next or b_slots != db_next:
            committed = min(db_next, i8_slots, f32_slots, b_slots)
            if (self.i8_path.stat().st_size != SLAB_HEADER_SIZE + committed * self.dim):
                os.truncate(self.i8_path, SLAB_HEADER_SIZE + committed * self.dim)
            if (self.f32_path.stat().st_size != SLAB_HEADER_SIZE + committed * 4):
                os.truncate(self.f32_path, SLAB_HEADER_SIZE + committed * 4)
            if (self.b192_path.stat().st_size != SLAB_HEADER_SIZE + committed * self.b_size):
                os.truncate(self.b192_path, SLAB_HEADER_SIZE + committed * self.b_size)
            return committed
        return db_next

    def insert_memory(
        self,
        content: str,
        summary: str,
        category: str,
        tags: list[str],
        session_id: str,
        vec_i8: bytes,
        norm_f32: float,
        bits_b192: bytes,
        *,
        created_at: Optional[str] = None,
        created_ts: Optional[float] = None,
    ) -> MemoryRecord:
        if len(content) > MAX_CONTENT_CHARS:
            raise ValueError(f"content exceeds max length ({MAX_CONTENT_CHARS} chars)")
        if len(vec_i8) != self.dim or len(bits_b192) != self.b_size:
            raise ValueError("vector size mismatch")

        now = created_at or utc_now_iso()
        if created_ts is None:
            from .models import parse_iso_to_ts
            created_ts = parse_iso_to_ts(now)
        mid = f"cdl_{uuid.uuid4().hex[:12]}"
        chash = normalize_hash(content)
        tags_json = json.dumps(list(tags or []), ensure_ascii=False)
        summ = make_summary(content, summary)

        with self._write_lock():
            # Step 1: Commit authoritative SQLite row first (synced=0, vector_slot=-1)
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    """
                    INSERT INTO memories(id, content, summary, category, tags, session_id,
                                         created_at, created_ts, updated_at, status, content_hash, vector_slot, synced)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, -1, 0)
                    """,
                    (mid, content, summ, category, tags_json, session_id, now, created_ts, now, chash),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

            # Step 2: Append to all 3 slabs at exact committed slot + fsync
            slot = self._next_slot_locked()
            for path, payload in (
                (self.i8_path, vec_i8),
                (self.f32_path, struct.pack("<f", float(norm_f32))),
                (self.b192_path, bits_b192),
            ):
                with path.open("r+b") as f:
                    f.seek(0, os.SEEK_END)
                    f.write(payload)
                    f.flush()
                    os.fsync(f.fileno())

            # Step 3: Mark synced=1 with assigned vector_slot
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    "UPDATE memories SET vector_slot=?, synced=1 WHERE id=?",
                    (slot, mid),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

        return MemoryRecord(
            id=mid,
            content=content,
            summary=summ,
            category=category,
            tags=list(tags or []),
            session_id=session_id,
            created_at=now,
            created_ts=created_ts,
            updated_at=now,
            status="active",
            content_hash=chash,
            vector_slot=slot,
            synced=1,
        )

    def insert_batch(
        self,
        items: list[tuple[str, str, str, list[str], str, str, float, bytes, float, bytes]],
    ) -> list[str]:
        """High-throughput bulk insert: `(content, summary, category, tags, session_id, created_at, created_ts, vec_i8, norm_f32, bits_b192)`."""
        if not items:
            return []
        ids: list[str] = []
        with self._write_lock():
            start_slot = self._next_slot_locked()
            rows_sql = []
            buf_i8 = bytearray()
            buf_f32 = bytearray()
            buf_b2 = bytearray()

            for offset, (content, summary, category, tags, session_id, created_at, created_ts, v8, nf, b2) in enumerate(items):
                mid = f"cdl_{uuid.uuid4().hex[:12]}"
                ids.append(mid)
                chash = normalize_hash(content)
                summ = make_summary(content, summary)
                tags_json = json.dumps(list(tags or []), ensure_ascii=False)
                slot = start_slot + offset
                rows_sql.append((mid, content, summ, category, tags_json, session_id, created_at, created_ts, created_at, chash, slot))
                buf_i8.extend(v8)
                buf_f32.extend(struct.pack("<f", float(nf)))
                buf_b2.extend(b2)

            # Append slabs + fsync first under lock, then commit SQLite transaction atomically
            for path, payload in ((self.i8_path, buf_i8), (self.f32_path, buf_f32), (self.b192_path, buf_b2)):
                with path.open("r+b") as f:
                    f.seek(0, os.SEEK_END)
                    f.write(payload)
                    f.flush()
                    os.fsync(f.fileno())

            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.executemany(
                    """
                    INSERT INTO memories(id, content, summary, category, tags, session_id,
                                         created_at, created_ts, updated_at, status, content_hash, vector_slot, synced)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, ?, 1)
                    """,
                    rows_sql,
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
        return ids

    def insert_unsynced_for_test(self, content: str, category: str = "general") -> str:
        """Helper for crash-recovery testing: inserts an unsynced SQLite row without writing slabs."""
        now = utc_now_iso()
        from .models import parse_iso_to_ts
        mid = f"cdl_{uuid.uuid4().hex[:12]}"
        self._conn.execute("BEGIN IMMEDIATE")
        self._conn.execute(
            """
            INSERT INTO memories(id, content, summary, category, tags, session_id,
                                 created_at, created_ts, updated_at, status, content_hash, vector_slot, synced)
            VALUES (?, ?, ?, ?, '[]', '', ?, ?, ?, 'active', ?, -1, 0)
            """,
            (mid, content, make_summary(content), category, now, parse_iso_to_ts(now), now, normalize_hash(content)),
        )
        self._conn.execute("COMMIT")
        return mid

    def archive(self, memory_id: str) -> bool:
        with self._write_lock():
            self._conn.execute("BEGIN IMMEDIATE")
            cur = self._conn.execute(
                "UPDATE memories SET status='archived', updated_at=? WHERE id=? AND status='active'",
                (utc_now_iso(), memory_id),
            )
            self._conn.execute("COMMIT")
            return cur.rowcount > 0

    def reconcile(self, encoder: CDLXEncoder) -> dict[str, int]:
        """Idempotently repair torn slab appends and encode any unsynced SQLite rows."""
        with self._write_lock():
            # Close own mmaps before possible truncation
            self._slab_i8.close()
            self._slab_f32.close()
            self._slab_b192.close()

            row = self._conn.execute("SELECT MAX(vector_slot) AS m FROM memories WHERE synced=1 AND vector_slot >= 0").fetchone()
            db_slots = 0 if row["m"] is None else int(row["m"]) + 1
            i8_slots = max(0, (self.i8_path.stat().st_size - SLAB_HEADER_SIZE) // self.dim)
            f32_slots = max(0, (self.f32_path.stat().st_size - SLAB_HEADER_SIZE) // 4)
            b_slots = max(0, (self.b192_path.stat().st_size - SLAB_HEADER_SIZE) // self.b_size)
            committed = min(db_slots, i8_slots, f32_slots, b_slots)

            # Mark any rows claiming a slot >= committed as unsynced so they get cleanly re-appended
            self._conn.execute("BEGIN IMMEDIATE")
            self._conn.execute(
                "UPDATE memories SET synced=0, vector_slot=-1 WHERE synced=1 AND vector_slot >= ?",
                (committed,),
            )
            self._conn.execute("COMMIT")

            # Trim trailing torn bytes via atomic copy-or-truncate (here safe under lock + db bound)
            for path, rec_sz in ((self.i8_path, self.dim), (self.f32_path, 4), (self.b192_path, self.b_size)):
                target = SLAB_HEADER_SIZE + committed * rec_sz
                if path.stat().st_size != target:
                    os.truncate(path, target)

            unsynced = self._conn.execute(
                "SELECT id, content, tags FROM memories WHERE status='active' AND synced=0 ORDER BY rowid ASC"
            ).fetchall()
            repaired = 0
            slot = committed
            for urow in unsynced:
                try:
                    tlist = json.loads(urow["tags"] or "[]")
                except json.JSONDecodeError:
                    tlist = []
                emb_txt = f"{urow['content']} {' '.join(tlist)}" if tlist else urow["content"]
                v8, nf, b2 = encoder.encode(emb_txt)
                for path, payload in (
                    (self.i8_path, v8),
                    (self.f32_path, struct.pack("<f", float(nf))),
                    (self.b192_path, b2),
                ):
                    with path.open("r+b") as f:
                        f.seek(0, os.SEEK_END)
                        f.write(payload)
                        f.flush()
                        os.fsync(f.fileno())
                self._conn.execute("BEGIN IMMEDIATE")
                self._conn.execute("UPDATE memories SET vector_slot=?, synced=1 WHERE id=?", (slot, urow["id"]))
                self._conn.execute("COMMIT")
                slot += 1
                repaired += 1

            return {"repaired": repaired, "active_slots": slot}

    def compact(self, encoder: CDLXEncoder) -> dict[str, int]:
        """SIGBUS-safe atomic copy-and-rename compaction of slabs (drops archived slots, bumps generation)."""
        with self._write_lock():
            old_gen = _read_slab_header(self.i8_path, MAGIC_I8, self.dim, self.dim)
            new_gen = old_gen + 1

            rows = self._conn.execute(
                "SELECT id, content, tags FROM memories WHERE status='active' ORDER BY rowid ASC"
            ).fetchall()

            pid = os.getpid()
            tmp_i8 = self.data_dir / f"vectors.i8.compact.{pid}"
            tmp_f32 = self.data_dir / f"norms.f32.compact.{pid}"
            tmp_b2 = self.data_dir / f"vectors.b192.compact.{pid}"

            updates: list[tuple[int, str]] = []
            with tmp_i8.open("wb") as fi8, tmp_f32.open("wb") as ff32, tmp_b2.open("wb") as fb2:
                fi8.write(_pack_slab_header(MAGIC_I8, self.dim, self.dim, new_gen))
                ff32.write(_pack_slab_header(MAGIC_F32, self.dim, 4, new_gen))
                fb2.write(_pack_slab_header(MAGIC_B192, self.dim, self.b_size, new_gen))
                for slot, r in enumerate(rows):
                    try:
                        tlist = json.loads(r["tags"] or "[]")
                    except json.JSONDecodeError:
                        tlist = []
                    emb_txt = f"{r['content']} {' '.join(tlist)}" if tlist else r["content"]
                    v8, nf, b2 = encoder.encode(emb_txt)
                    fi8.write(v8)
                    ff32.write(struct.pack("<f", float(nf)))
                    fb2.write(b2)
                    updates.append((slot, r["id"]))
                for f in (fi8, ff32, fb2):
                    f.flush()
                    os.fsync(f.fileno())

            # Close our own mmaps before replacing; other processes keep reading old inode safely until remap
            self._slab_i8.close()
            self._slab_f32.close()
            self._slab_b192.close()

            os.replace(tmp_i8, self.i8_path)
            os.replace(tmp_f32, self.f32_path)
            os.replace(tmp_b2, self.b192_path)
            _fsync_dir(self.data_dir)

            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute("UPDATE memories SET vector_slot=-1, synced=0 WHERE status!='active'")
                self._conn.executemany("UPDATE memories SET vector_slot=?, synced=1 WHERE id=?", updates)
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

            return {"active_slots": len(updates), "generation": new_gen}

    def build_slot_mask(
        self,
        n_slots: int,
        *,
        category: Optional[str] = None,
        date_from_ts: Optional[float] = None,
        date_to_ts: Optional[float] = None,
        include_archived: bool = False,
    ) -> Optional[bytearray]:
        """Build a pre-scan uint8 mask (`1=eligible, 0=skip`) so filters never starve top-K."""
        if n_slots <= 0:
            return bytearray()
        # Fast path: no metadata filters & zero archived/unsynced holes -> NULL mask (skip mask check in C!)
        if category is None and date_from_ts is None and date_to_ts is None:
            if include_archived:
                return None
            hole = self._conn.execute(
                "SELECT 1 FROM memories WHERE status!='active' AND vector_slot >= 0 LIMIT 1"
            ).fetchone()
            if hole is None:
                return None

        mask = bytearray(n_slots)
        clauses = ["synced=1", "vector_slot >= 0", "vector_slot < ?"]
        params: list[Any] = [n_slots]
        if not include_archived:
            clauses.append("status='active'")
        if category is not None:
            clauses.append("category=?")
            params.append(category)
        if date_from_ts is not None:
            clauses.append("created_ts >= ?")
            params.append(date_from_ts)
        if date_to_ts is not None:
            clauses.append("created_ts <= ?")
            params.append(date_to_ts)

        sql = f"SELECT vector_slot FROM memories WHERE {' AND '.join(clauses)}"
        for (slot,) in self._conn.execute(sql, params):
            mask[int(slot)] = 1
        return mask

    def _committed_slot_count(self, i8_slots: int, f32_slots: int, b_slots: int) -> int:
        row = self._conn.execute("SELECT MAX(vector_slot) AS m FROM memories WHERE synced=1 AND vector_slot >= 0").fetchone()
        db_slots = 0 if row["m"] is None else int(row["m"]) + 1
        return min(db_slots, i8_slots, f32_slots, b_slots)

    def cosine_topk(
        self,
        query_i8: bytes,
        q_norm: float,
        *,
        top_k: int = 10,
        mask: Optional[bytearray] = None,
    ) -> list[tuple[int, float]]:
        if q_norm <= 0.0 or top_k <= 0:
            return []
        mm_i8, n_i8 = self._slab_i8.ensure_mapped()
        mm_f32, n_f32 = self._slab_f32.ensure_mapped()
        mm_b2, n_b2 = self._slab_b192.ensure_mapped()
        n = self._committed_slot_count(n_i8, n_f32, n_b2)
        if n == 0 or mm_i8 is None or mm_f32 is None:
            return []

        if mask is not None and len(mask) > n:
            mask = mask[:n]
        k = min(top_k, n)

        if self._lib is not None:
            # Tightly scoped ctypes views — always released before method returns so future remap/close never raises BufferError
            q_arr = (ctypes.c_int8 * self.dim).from_buffer_copy(query_i8)
            c_view = (ctypes.c_int8 * (n * self.dim)).from_buffer(mm_i8, SLAB_HEADER_SIZE)
            n_view = (ctypes.c_float * n).from_buffer(mm_f32, SLAB_HEADER_SIZE)
            m_view = (ctypes.c_uint8 * n).from_buffer(mask) if mask is not None else None
            out_idx = (ctypes.c_int32 * k)()
            out_sc = (ctypes.c_float * k)()
            try:
                got = self._lib.cdl_cosine_topk_i8(
                    q_arr,
                    ctypes.c_float(q_norm),
                    c_view,
                    n_view,
                    m_view,
                    n,
                    self.dim,
                    k,
                    out_idx,
                    out_sc,
                )
                return [(int(out_idx[i]), float(out_sc[i])) for i in range(got)]
            finally:
                del c_view, n_view, m_view

        # Pure-Python fallback when C library is absent
        q_vals = struct.unpack(f"<{self.dim}b", query_i8)
        row_unpack = struct.Struct(f"<{self.dim}b").unpack_from
        f32_unpack = struct.Struct("<f").unpack_from
        scored: list[tuple[float, int]] = []
        for i in range(n):
            if mask is not None and not mask[i]:
                continue
            (dn,) = f32_unpack(mm_f32, SLAB_HEADER_SIZE + i * 4)
            if dn <= 0.0:
                continue
            rv = row_unpack(mm_i8, SLAB_HEADER_SIZE + i * self.dim)
            dot = sum(a * b for a, b in zip(q_vals, rv))
            scored.append((dot / (q_norm * dn), i))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [(idx, sc) for sc, idx in scored[:k]]

    def cosine_for_slots(self, query_i8: bytes, q_norm: float, slots: list[int]) -> dict[int, float]:
        if q_norm <= 0.0 or not slots:
            return {s: 0.0 for s in slots}
        mm_i8, n_i8 = self._slab_i8.ensure_mapped()
        mm_f32, n_f32 = self._slab_f32.ensure_mapped()
        _, n_b2 = self._slab_b192.ensure_mapped()
        n = self._committed_slot_count(n_i8, n_f32, n_b2)
        if n == 0 or mm_i8 is None or mm_f32 is None:
            return {s: 0.0 for s in slots}

        if self._lib is not None:
            q_arr = (ctypes.c_int8 * self.dim).from_buffer_copy(query_i8)
            c_view = (ctypes.c_int8 * (n * self.dim)).from_buffer(mm_i8, SLAB_HEADER_SIZE)
            n_view = (ctypes.c_float * n).from_buffer(mm_f32, SLAB_HEADER_SIZE)
            s_arr = (ctypes.c_int32 * len(slots))(*slots)
            out_sc = (ctypes.c_float * len(slots))()
            try:
                self._lib.cdl_cosine_subset_i8(
                    q_arr,
                    ctypes.c_float(q_norm),
                    c_view,
                    n_view,
                    s_arr,
                    len(slots),
                    n,
                    self.dim,
                    out_sc,
                )
                return {slots[i]: float(out_sc[i]) for i in range(len(slots))}
            finally:
                del c_view, n_view

        q_vals = struct.unpack(f"<{self.dim}b", query_i8)
        row_unpack = struct.Struct(f"<{self.dim}b").unpack_from
        f32_unpack = struct.Struct("<f").unpack_from
        out: dict[int, float] = {}
        for s in slots:
            if s < 0 or s >= n:
                out[s] = 0.0
                continue
            (dn,) = f32_unpack(mm_f32, SLAB_HEADER_SIZE + s * 4)
            if dn <= 0.0:
                out[s] = 0.0
                continue
            rv = row_unpack(mm_i8, SLAB_HEADER_SIZE + s * self.dim)
            out[s] = sum(a * b for a, b in zip(q_vals, rv)) / (q_norm * dn)
        return out

    def hamming_candidates(
        self,
        query_bits: bytes,
        *,
        top_m: int = 512,
        mask: Optional[bytearray] = None,
    ) -> list[int]:
        """Optional 192-bit Hamming prefilter returning top-M slot indices (used in benchmark / huge corpora)."""
        mm_b2, n_b2 = self._slab_b192.ensure_mapped()
        _, n_i8 = self._slab_i8.ensure_mapped()
        _, n_f32 = self._slab_f32.ensure_mapped()
        n = self._committed_slot_count(n_i8, n_f32, n_b2)
        if n == 0 or mm_b2 is None:
            return []
        if mask is not None and len(mask) > n:
            mask = mask[:n]

        if self._lib is not None:
            q_arr = (ctypes.c_uint8 * self.b_size).from_buffer_copy(query_bits)
            b_view = (ctypes.c_uint8 * (n * self.b_size)).from_buffer(mm_b2, SLAB_HEADER_SIZE)
            m_view = (ctypes.c_uint8 * n).from_buffer(mask) if mask is not None else None
            out_dist = (ctypes.c_uint16 * n)()
            try:
                self._lib.cdl_hamming_scan_b192(
                    ctypes.byref(q_arr),
                    ctypes.byref(b_view),
                    m_view,
                    n,
                    out_dist,
                )
                # Bucket counting sort (distances are strictly 0..192!) — O(N) exact top-M!
                buckets: list[list[int]] = [[] for _ in range(self.dim + 1)]
                for i in range(n):
                    d = out_dist[i]
                    if d <= self.dim:
                        buckets[d].append(i)
                out: list[int] = []
                for b in buckets:
                    if not b:
                        continue
                    need = top_m - len(out)
                    if need <= 0:
                        break
                    out.extend(b[:need])
                return out
            finally:
                del b_view, m_view

        return list(range(min(n, top_m)))

    def fts_search(
        self,
        query: str,
        *,
        limit: int = 40,
        category: Optional[str] = None,
        date_from_ts: Optional[float] = None,
        date_to_ts: Optional[float] = None,
        include_archived: bool = False,
    ) -> list[tuple[MemoryRecord, float]]:
        """SQLite FTS5 BM25 search with properly inverted/calibrated positive [0, 1] score."""
        from .models import clean_query_text, light_stem

        tokens = extract_fts_tokens(clean_query_text(query))
        if not tokens:
            tokens = extract_fts_tokens(query)
        if not tokens:
            return []

        # Quote each token safely for FTS5; emit both original & light stem for >=4-char alpha tokens
        # (so "garasjen" matches "garasje" & "garasjeporten" while 2-3 char tokens never over-match)
        parts: list[str] = []
        seen_terms: set[str] = set()
        for t in tokens[:12]:
            safe = t.replace('"', "")
            if len(safe) >= 4 and safe.isalpha():
                for cand in (safe, light_stem(safe)):
                    if len(cand) >= 4 and cand not in seen_terms:
                        seen_terms.add(cand)
                        parts.append(f'"{cand}"*')
            elif safe not in seen_terms:
                seen_terms.add(safe)
                parts.append(f'"{safe}"')
        fts_expr = " OR ".join(parts)
        clauses = ["memories_fts MATCH ?"]
        params: list[Any] = [fts_expr]
        if not include_archived:
            clauses.append("m.status = 'active'")
        if category is not None:
            clauses.append("m.category = ?")
            params.append(category)
        if date_from_ts is not None:
            clauses.append("m.created_ts >= ?")
            params.append(date_from_ts)
        if date_to_ts is not None:
            clauses.append("m.created_ts <= ?")
            params.append(date_to_ts)
        params.append(int(limit))

        sql = f"""
            SELECT m.*, bm25(memories_fts, 1.0, 0.8, 1.5, 0.4) AS bm25_raw
            FROM memories_fts
            JOIN memories m ON m.rowid = memories_fts.rowid
            WHERE {' AND '.join(clauses)}
            ORDER BY bm25_raw ASC
            LIMIT ?
        """
        rows = self._conn.execute(sql, params).fetchall()
        out: list[tuple[MemoryRecord, float]] = []
        for r in rows:
            # SQLite FTS5 bm25() is negative (more negative = better match).
            # Convert cleanly to bounded positive score in (0, 1): strength = -bm25_raw; s / (s + 4.0)
            raw = float(r["bm25_raw"])
            strength = max(0.0, -raw)
            cal_score = strength / (strength + 4.0)
            out.append((self._row_to_record(r), cal_score))
        return out

    def stats(self) -> dict[str, Any]:
        tot = self._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
        act = self._conn.execute("SELECT COUNT(*) FROM memories WHERE status='active'").fetchone()[0]
        arch = self._conn.execute("SELECT COUNT(*) FROM memories WHERE status='archived'").fetchone()[0]
        unsync = self._conn.execute("SELECT COUNT(*) FROM memories WHERE status='active' AND synced=0").fetchone()[0]
        i8_slots = max(0, (self.i8_path.stat().st_size - SLAB_HEADER_SIZE) // self.dim)
        f32_slots = max(0, (self.f32_path.stat().st_size - SLAB_HEADER_SIZE) // 4)
        b_slots = max(0, (self.b192_path.stat().st_size - SLAB_HEADER_SIZE) // self.b_size)
        gen = _read_slab_header(self.i8_path, MAGIC_I8, self.dim, self.dim)
        disk_bytes = sum(
            p.stat().st_size for p in (self.db_path, self.i8_path, self.f32_path, self.b192_path) if p.exists()
        )
        return {
            "total": int(tot),
            "active": int(act),
            "archived": int(arch),
            "unsynced": int(unsync),
            "slab_slots": int(min(i8_slots, f32_slots, b_slots)),
            "generation": int(gen),
            "sync_ok": unsync == 0 and i8_slots == f32_slots == b_slots,
            "c_kernel": self._lib is not None,
            "disk_mb": round(disk_bytes / (1024 * 1024), 2),
        }
