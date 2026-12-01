"""CuendillarEngine: Ultra-lightweight hybrid memory engine (C99 SSE2 int8 + SQLite FTS5 + temporal boost)."""
from __future__ import annotations

import math
import os
import pathlib
import time
from typing import Any, Optional

from .lexicon import CDLXEncoder
from .models import (
    DEFAULT_MIN_SCORE,
    DEFAULT_TOP_K,
    MAX_CONTENT_CHARS,
    MemoryRecord,
    RecallHit,
    extract_temporal_hint,
    factual_fingerprint,
    make_summary,
    negation_count,
    normalize_hash,
    parse_iso_to_ts,
    utc_now_iso,
)
from .store import CuendillarStore

DEFAULT_LEXICON_PATH = pathlib.Path(__file__).resolve().parents[2] / "data" / "cuendillar_lex_no_en.bin"


def resolve_default_data_dir() -> pathlib.Path:
    env_dir = os.environ.get("CUENDILLAR_DATA_DIR")
    if env_dir:
        return pathlib.Path(env_dir).expanduser()
    return pathlib.Path.home() / ".cuendillar"


def resolve_default_lexicon(lexicon_path: Optional[str | pathlib.Path] = None) -> pathlib.Path:
    if lexicon_path is not None:
        return pathlib.Path(lexicon_path).expanduser()
    env_lex = os.environ.get("CUENDILLAR_LEXICON")
    if env_lex:
        return pathlib.Path(env_lex).expanduser()
    return DEFAULT_LEXICON_PATH


class CuendillarEngine:
    """Zero-LLM, zero-ONNX, zero-ChromaDB photographic long-term memory engine."""

    def __init__(
        self,
        data_dir: Optional[str | pathlib.Path] = None,
        *,
        lexicon_path: Optional[str | pathlib.Path] = None,
    ) -> None:
        self.data_dir = pathlib.Path(data_dir).expanduser() if data_dir else resolve_default_data_dir()
        self.lexicon_path = resolve_default_lexicon(lexicon_path)
        self.encoder = CDLXEncoder(self.lexicon_path)
        self.store = CuendillarStore(self.data_dir, dim=self.encoder.dim)

    def __enter__(self) -> "CuendillarEngine":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        try:
            self.store.close()
        finally:
            self.encoder.close()

    def remember(
        self,
        content: str,
        *,
        summary: Optional[str] = None,
        category: str = "general",
        tags: Optional[list[str]] = None,
        session_id: str = "",
        created_at: Optional[str] = None,
        check_semantic_flag: bool = True,
    ) -> dict[str, Any]:
        text = (content or "").strip()
        if not text:
            raise ValueError("content must not be empty")
        if len(text) > MAX_CONTENT_CHARS:
            raise ValueError(f"content exceeds max length ({MAX_CONTENT_CHARS} chars)")

        chash = normalize_hash(text)
        existing = self.store.find_active_by_hash(chash)
        if existing is not None:
            return {"action": "duplicate", "id": existing.id, "summary": existing.summary}

        tag_list = list(tags or [])
        embed_input = f"{text} {' '.join(tag_list)}" if tag_list else text
        vec_i8, norm_f32, bits_b192 = self.encoder.encode(embed_input, is_query=False)

        # Conservative flag-only semantic duplicate detection (never silently auto-drops!)
        possible_dup_id: Optional[str] = None
        if check_semantic_flag and norm_f32 > 0.0:
            st = self.store.stats()
            if 0 < st["active"] <= 20_000:
                mask = self.store.build_slot_mask(st["slab_slots"], include_archived=False)
                top1 = self.store.cosine_topk(vec_i8, norm_f32, top_k=1, mask=mask)
                if top1 and top1[0][1] >= 0.94:
                    cand_map = self.store.get_by_slots([top1[0][0]])
                    cand = cand_map.get(top1[0][0])
                    if (
                        cand is not None
                        and cand.category == category
                        and factual_fingerprint(cand.content) == factual_fingerprint(text)
                        and negation_count(cand.content) == negation_count(text)
                    ):
                        possible_dup_id = cand.id

        now = created_at or utc_now_iso()
        ts = parse_iso_to_ts(now)
        rec = self.store.insert_memory(
            content=text,
            summary=make_summary(text, summary),
            category=category or "general",
            tags=list(tags or []),
            session_id=session_id or "",
            vec_i8=vec_i8,
            norm_f32=norm_f32,
            bits_b192=bits_b192,
            created_at=now,
            created_ts=ts,
        )
        out: dict[str, Any] = {"action": "stored", "id": rec.id, "summary": rec.summary, "slot": rec.vector_slot}
        if possible_dup_id is not None:
            out["possible_duplicate_id"] = possible_dup_id
        return out

    def remember_batch(
        self,
        records: list[dict[str, Any]],
    ) -> list[str]:
        """Near-linear bulk ingestion for large corpora (skips O(N^2) per-row semantic dedup)."""
        packed = []
        for item in records:
            text = (item.get("content") or "").strip()
            if not text:
                continue
            now = item.get("created_at") or utc_now_iso()
            ts = parse_iso_to_ts(now)
            tag_list = list(item.get("tags") or [])
            embed_input = f"{text} {' '.join(tag_list)}" if tag_list else text
            v8, nf, b2 = self.encoder.encode(embed_input, is_query=False)
            packed.append((
                text,
                make_summary(text, item.get("summary")),
                item.get("category") or "general",
                list(item.get("tags") or []),
                item.get("session_id") or "",
                now,
                ts,
                v8,
                nf,
                b2,
            ))
        return self.store.insert_batch(packed)

    def recall(
        self,
        query: str,
        *,
        top_k: int = DEFAULT_TOP_K,
        min_score: float = DEFAULT_MIN_SCORE,
        category: Optional[str] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        include_archived: bool = False,
        hybrid: bool = True,
        use_hamming: bool = False,
        hamming_m: int = 2048,
    ) -> list[RecallHit]:
        if top_k <= 0:
            return []
        q_text = (query or "").strip()
        if not q_text:
            return []

        df_ts = parse_iso_to_ts(date_from) if date_from else None
        dt_ts = parse_iso_to_ts(date_to) if date_to else None
        if date_to and len(date_to.strip()) == 10 and dt_ts is not None:
            dt_ts += 86399.0

        q_vec, q_norm, q_bits, lex_cov = self.encoder.encode_with_coverage(q_text, is_query=True)
        cov_scale = math.sqrt(lex_cov) if 0.0 < lex_cov < 1.0 else 1.0

        # Pre-scan eligibility mask: ensures archived/category/date filters NEVER starve top-K
        _, n_i8 = self.store._slab_i8.ensure_mapped()
        _, n_f32 = self.store._slab_f32.ensure_mapped()
        _, n_b2 = self.store._slab_b192.ensure_mapped()
        n_committed = self.store._committed_slot_count(n_i8, n_f32, n_b2)
        mask = self.store.build_slot_mask(
            n_committed,
            category=category,
            date_from_ts=df_ts,
            date_to_ts=dt_ts,
            include_archived=include_archived,
        )

        cand_k = max(top_k * 8, 64)
        dense_scores: dict[int, float] = {}
        if q_norm > 0.0 and n_committed > 0:
            if use_hamming and n_committed > hamming_m:
                cand_slots = self.store.hamming_candidates(q_bits, top_m=hamming_m, mask=mask)
                scored = self.store.cosine_for_slots(q_vec, q_norm, cand_slots)
                top_dense = sorted(scored.items(), key=lambda kv: (-kv[1], kv[0]))[:cand_k]
            else:
                top_dense = self.store.cosine_topk(q_vec, q_norm, top_k=cand_k, mask=mask)
            dense_scores = {slot: sc for slot, sc in top_dense}

        # Union FTS5 BM25 candidates BEFORE final rerank (always run on hybrid=True OR all-OOV q_norm==0)
        fts_records: dict[str, tuple[MemoryRecord, float]] = {}
        if hybrid or q_norm <= 0.0:
            for rec, fscore in self.store.fts_search(
                q_text,
                limit=max(top_k * 8, 40),
                category=category,
                date_from_ts=df_ts,
                date_to_ts=dt_ts,
                include_archived=include_archived,
            ):
                fts_records[rec.id] = (rec, fscore)

        # Hydrate dense candidates and score FTS-only slots with exact cosine
        slot_records = self.store.get_by_slots(list(dense_scores.keys()))
        fts_only_slots = [
            rec.vector_slot
            for rec, _ in fts_records.values()
            if rec.vector_slot >= 0 and rec.vector_slot not in dense_scores
        ]
        if fts_only_slots and q_norm > 0.0:
            extra_dense = self.store.cosine_for_slots(q_vec, q_norm, fts_only_slots)
            dense_scores.update(extra_dense)

        # Build unified candidate map keyed by record id
        unified: dict[str, tuple[MemoryRecord, float, float]] = {}
        for slot, rec in slot_records.items():
            if not include_archived and rec.status != "active":
                continue
            if category is not None and rec.category != category:
                continue
            if df_ts is not None and rec.created_ts < df_ts:
                continue
            if dt_ts is not None and rec.created_ts > dt_ts:
                continue
            sem = max(0.0, dense_scores.get(slot, 0.0))
            fts = fts_records[rec.id][1] if rec.id in fts_records else 0.0
            unified[rec.id] = (rec, sem, fts)

        for rid, (rec, fts) in fts_records.items():
            if rid not in unified:
                sem = max(0.0, dense_scores.get(rec.vector_slot, 0.0)) if rec.vector_slot >= 0 else 0.0
                unified[rid] = (rec, sem, fts)

        hint = extract_temporal_hint(q_text)
        now_ts = time.time()
        hits: list[RecallHit] = []
        for rec, sem_raw, fts in unified.values():
            sem = sem_raw * cov_scale
            if sem > 0.0 and fts > 0.0:
                base = min(1.0, max(sem, fts) + 0.18 * min(sem, fts))
                src = "hybrid"
            elif sem > 0.0:
                base = sem
                src = "cdlx_int8"
            else:
                base = fts
                src = "sqlite_fts5"

            # Gentle temporal boost ONLY on already relevant candidates (never lets noise beat matches)
            score = base
            if hint is not None and base >= 0.28:
                target_days, sigma_days = hint
                age_days = max(0.0, (now_ts - rec.created_ts) / 86400.0)
                diff = (age_days - target_days) / max(1.0, sigma_days)
                score = min(1.0, base + 0.08 * math.exp(-0.5 * diff * diff))

            if score >= min_score:
                hits.append(RecallHit(record=rec, score=score, source=src, semantic_score=sem, fts_score=fts))

        hits.sort(key=lambda h: (-h.score, -h.record.created_ts, h.record.id))
        return hits[:top_k]

    def archive(self, memory_id: str) -> dict[str, Any]:
        changed = self.store.archive(memory_id)
        return {"id": memory_id, "archived": changed}

    def reconcile(self) -> dict[str, int]:
        return self.store.reconcile(self.encoder)

    def compact(self) -> dict[str, int]:
        return self.store.compact(self.encoder)

    def stats(self) -> dict[str, Any]:
        st = self.store.stats()
        st["data_dir"] = str(self.data_dir)
        st["lexicon_path"] = str(self.lexicon_path)
        st["lexicon_words"] = self.encoder.n_words
        st["dim"] = self.encoder.dim
        return st
