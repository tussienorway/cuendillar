"""Zero-dependency standalone CLI for Cuendillar long-term memory."""
from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Optional

from .engine import CuendillarEngine
from .models import DEFAULT_MIN_SCORE, DEFAULT_TOP_K


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="cuendillar", description="Cuendillar ultra-lightweight long-term memory")
    parser.add_argument("--data-dir", default=None, help="Data directory (default: $CUENDILLAR_DATA_DIR or ~/.cuendillar)")
    parser.add_argument("--lexicon", default=None, help="Path to CDLX v1 lexicon binary")
    sub = parser.add_subparsers(dest="cmd")

    p_st = sub.add_parser("status", help="Show storage & sync health")
    p_st.add_argument("--json", action="store_true")

    p_rem = sub.add_parser("remember", help="Store a memory")
    p_rem.add_argument("--category", default="general")
    p_rem.add_argument("--tags", default="")
    p_rem.add_argument("--summary", default=None)
    p_rem.add_argument("--session-id", default="")
    p_rem.add_argument("--created-at", default=None)
    p_rem.add_argument("--json", action="store_true")
    p_rem.add_argument("text", nargs="+")

    p_rec = sub.add_parser("recall", help="Hybrid semantic + FTS5 recall")
    p_rec.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    p_rec.add_argument("--min-score", type=float, default=DEFAULT_MIN_SCORE)
    p_rec.add_argument("--category", default=None)
    p_rec.add_argument("--date-from", default=None)
    p_rec.add_argument("--date-to", default=None)
    p_rec.add_argument("--include-archived", action="store_true")
    p_rec.add_argument("--no-hybrid", action="store_true")
    p_rec.add_argument("--json", action="store_true")
    p_rec.add_argument("query", nargs="+")

    p_arc = sub.add_parser("archive", help="Soft-archive a memory by ID")
    p_arc.add_argument("--json", action="store_true")
    p_arc.add_argument("memory_id")

    p_rc = sub.add_parser("reconcile", help="Repair slab/SQLite sync idempotently")
    p_rc.add_argument("--json", action="store_true")

    p_cp = sub.add_parser("compact", help="SIGBUS-safe atomic compaction of vector slabs")
    p_cp.add_argument("--json", action="store_true")

    args = parser.parse_args(argv)
    cmd = args.cmd or "status"
    as_json = bool(getattr(args, "json", False))

    with CuendillarEngine(args.data_dir, lexicon_path=args.lexicon) as eng:
        if cmd == "status":
            st = eng.stats()
            if as_json:
                print(json.dumps(st, ensure_ascii=False))
            else:
                print(
                    f"Cuendillar v1 | active={st['active']} archived={st['archived']} "
                    f"slots={st['slab_slots']} gen={st['generation']} unsynced={st['unsynced']} "
                    f"sync={'OK' if st['sync_ok'] else 'DEGRADED'} c_kernel={st['c_kernel']} "
                    f"disk={st['disk_mb']}MB lexicon={st['lexicon_words']}w"
                )
            return 0

        if cmd == "remember":
            tags = [t.strip() for t in args.tags.split(",") if t.strip()]
            out = eng.remember(
                " ".join(args.text),
                summary=args.summary,
                category=args.category,
                tags=tags,
                session_id=args.session_id,
                created_at=args.created_at,
            )
            if as_json:
                print(json.dumps(out, ensure_ascii=False))
            else:
                print(f"[{out['action']}] {out['id']} — {out['summary']}")
            return 0

        if cmd == "recall":
            t0 = time.perf_counter()
            hits = eng.recall(
                " ".join(args.query),
                top_k=args.top_k,
                min_score=args.min_score,
                category=args.category,
                date_from=args.date_from,
                date_to=args.date_to,
                include_archived=args.include_archived,
                hybrid=not args.no_hybrid,
            )
            ms = (time.perf_counter() - t0) * 1000.0
            payload = {
                "count": len(hits),
                "latency_ms": round(ms, 2),
                "results": [{**h.record.to_public(), "score": round(h.score, 4), "source": h.source} for h in hits],
            }
            if as_json:
                print(json.dumps(payload, ensure_ascii=False))
            else:
                print(f"Found {len(hits)} hit(s) in {ms:.2f} ms:")
                for i, r in enumerate(payload["results"], 1):
                    print(f"  {i}. [{r['score']:.3f} {r['source']}] ({r['date']}) {r['id']}: {r['summary']}")
            return 0

        if cmd == "archive":
            out = eng.archive(args.memory_id)
            print(json.dumps(out, ensure_ascii=False) if as_json else f"archived={out['archived']} id={out['id']}")
            return 0

        if cmd == "reconcile":
            out = eng.reconcile()
            print(json.dumps(out, ensure_ascii=False) if as_json else f"repaired={out['repaired']} active_slots={out['active_slots']}")
            return 0

        if cmd == "compact":
            out = eng.compact()
            print(json.dumps(out, ensure_ascii=False) if as_json else f"active_slots={out['active_slots']} generation={out['generation']}")
            return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
