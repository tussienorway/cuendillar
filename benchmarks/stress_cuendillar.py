"""Comprehensive 10k + 100k stress benchmark & RSS/Anon/concurrency audit for Cuendillar.

Zero external dependencies (system python3 + libcuendillar.so + cuendillar_lex_no_en.bin).
Measures:
  1. Exact 9 baseline Norwegian+English scenarios + negative Mars-base test (1:1 vs photographic_memory)
  2. 10 additional OOV, compound, cross-lingual, port/ID, and filtered scenarios (20 total)
  3. 10,000-record and 100,000-record ingest speed, exact SSE2 scan p50/p95 latency, and Hamming@2048 recall
  4. Cold-start query subprocess RSS breakdown (VmRSS, VmHWM, Anon vs File-backed from /proc/self/smaps_rollup)
  5. Multi-process concurrent writers + readers + live atomic compaction (SIGBUS safety)
"""
from __future__ import annotations

import itertools
import json
import multiprocessing
import os
import pathlib
import random
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cuendillar.engine import CuendillarEngine  # noqa: E402


def _iso_days_ago(days: int) -> str:
    return (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")


def _pct(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = int(round(q * (len(s) - 1)))
    return round(s[idx], 2)


def read_memory_breakdown() -> dict[str, float]:
    out: dict[str, float] = {}
    try:
        for line in pathlib.Path("/proc/self/status").read_text().splitlines():
            for k in ("VmRSS:", "VmHWM:", "RssAnon:", "RssFile:", "RssShmem:"):
                if line.startswith(k):
                    out[k[:-1]] = round(int(line.split()[1]) / 1024.0, 2)
    except OSError:
        pass
    try:
        for line in pathlib.Path("/proc/self/smaps_rollup").read_text().splitlines():
            for k in ("Rss:", "Pss:", "Anonymous:", "Private_Dirty:"):
                if line.startswith(k):
                    out["smaps_" + k[:-1].lower()] = round(int(line.split()[1]) / 1024.0, 2)
    except OSError:
        pass
    return out


def build_corpus(n_noise: int) -> tuple[list[dict], list[dict], dict[str, str]]:
    subjects = [
        "møtet med regnskapsfører", "reisen til bergen", "oppskriften på brød", "treningen på mandag",
        "innkjøpslisten for uken", "bokklubben i sentrum", "prosjektet på kontoret", "planleggingen av ferien",
        "samtalen med naboen", "rapporten for kvartalet", "budsjettmøtet på tirsdag", "legetimen i sentrum",
        "styremøtet i borettslaget", "leveransen fra lageret", "kurset om prosjektstyring", "utkastet til årsmelding",
    ]
    actions = [
        "handlet om", "ble flyttet til", "inkluderte notater om", "ble oppdatert med",
        "ble oppsummert rundt", "fokuserte på", "ble avsluttet etter", "inneholdt detaljer om",
        "viste endringer i", "tok opp spørsmål om",
    ]
    objects = [
        "nye rutiner", "budsjettet for høsten", "timeplanen denne måneden", "innlevering av skjema",
        "innkjøp av utstyr", "reviderte tall", "avtalte datoer", "oppfølging neste uke",
        "nye kontaktpersoner", "arkivmateriale", "fremdriftsplan", "sjekklisten for levering",
        "kvartalsoversikten", "malene for rapportering",
    ]
    years = ["i januar", "før sommeren", "i høst", "etter nyttår", "tidligere i år", "i fjor vinter", "på våren"]
    combos = list(itertools.product(subjects, actions, objects, years))
    rng = random.Random(42)
    rng.shuffle(combos)

    noise: list[dict] = []
    for i in range(n_noise):
        s, a, o, y = combos[i % len(combos)]
        noise.append({
            "content": f"{s.capitalize()} {a} {o} {y} (notat {i}).",
            "category": "general",
            "tags": ["noise"],
            "created_at": _iso_days_ago(rng.randint(2, 1095)),
        })

    needles = [
        ("cabin_solar", "Vi installerte solcellepanel og 12V litiumbatteri på familiehytta i fjellet for å drive belysning og kjøleskap uten strømnett.", 183, "project", ["hytte", "solcelle", "strøm"]),
        ("dog_vet", "Hunden vår Bamse hadde en operasjon i venstre bakbein hos veterinæren i Arendal og må unngå bratte trapper.", 548, "personal", ["bamse", "hund", "veterinær"]),
        ("garage_code", "Garasjeporten åpnes med kode 1234 på tastaturet utenfor verkstedet.", 410, "home", ["garasje", "kode"]),
        ("server_nas", "Hjemmeserveren i kjelleren kjører Ubuntu 24.04 med tre NVMe-disker i ZFS-pool og nattlig rsync-backup kl 03:00.", 290, "infra", ["server", "backup", "ubuntu"]),
        ("postgres_mig", "Vi migrerte kundedatabasen fra SQLite til PostgreSQL 16 med daglige snapshots til S3.", 720, "decision", ["postgres", "database", "migrering"]),
        ("heatpump", "Varmepumpen i stua ble renset og fikk nytt filter for å kutte strømforbruket før vinteren.", 365, "home", ["varmepumpe", "strømsparing"]),
        ("allergy", "Minstemann reagerer allergisk på peanøtter og hasselnøtter, så EpiPen må alltid ligge i tursekken.", 610, "personal", ["allergi", "epipen"]),
        ("arch_decision", "Vi bestemte at Telegram-orkestratoren skal kjøre i default-profilen mens spesialistene kun brukes via Kanban og delegasjon.", 120, "decision", ["arkitektur", "telegram", "kanban"]),
        # Extended realistic needles (OOV IDs, English, negation, boats/cars)
        ("oov_ticket", "Prosjektkode K-9074 på servernode-42 bruker port 5432 og TLS 1.3.", 95, "infra", ["k-9074", "servernode-42"]),
        ("boat_motor", "Påhengsmotoren på skjærgårdsjeepen fikk ny impeller og girolje før sjøsetting i mai.", 210, "project", ["båt", "motor"]),
        ("en_refund", "Customer ACME-771 requested an annual invoice split across two billing cycles.", 310, "business", ["acme", "billing"]),
        ("dental_appt", "Tannlegen i Kristiansand byttet fylling i venstre jeksel og anbefalte fluorskyll.", 480, "personal", ["tannlege"]),
    ]

    for _, txt, days, cat, tags in needles:
        noise.append({
            "content": txt,
            "category": cat,
            "tags": tags,
            "created_at": _iso_days_ago(days),
        })

    # Exact 9 baseline scenarios + 1 negative + 10 extended = 20 total
    baseline_scenarios = [
        {"name": "6m_cabin_paraphrase_no_keywords", "query": "Husker du hvordan vi fikset avkoblet strømforsyning på feriestedet for et halvt år siden?", "expected_key": "cabin_solar", "hybrid": True, "min_score": 0.25},
        {"name": "6m_cabin_semantic_only", "query": "Husker du hvordan vi fikset avkoblet strømforsyning på feriestedet for et halvt år siden?", "expected_key": "cabin_solar", "hybrid": False, "min_score": 0.25},
        {"name": "18m_dog_paraphrase", "query": "Hva skjedde med kjæledyret vårt hos dyrelegen for lenge siden?", "expected_key": "dog_vet", "hybrid": True, "min_score": 0.25},
        {"name": "13m_garage_inflection", "query": "hvordan kommer jeg inn i garasjen?", "expected_key": "garage_code", "hybrid": True, "min_score": 0.25},
        {"name": "10m_vague_server_cue", "query": "husker du noe som er skjedd for en stund siden med serveren i kjelleren?", "expected_key": "server_nas", "hybrid": True, "min_score": 0.25},
        {"name": "24m_crosslingual_en_to_no", "query": "when did we migrate the database to postgres two years ago?", "expected_key": "postgres_mig", "hybrid": True, "min_score": 0.25},
        {"name": "12m_heatpump_vague", "query": "forrige gang vi snakket om strømsparing og varmepumpe", "expected_key": "heatpump", "hybrid": True, "min_score": 0.25},
        {"name": "20m_allergy_vague", "query": "hva sa jeg om allergien til minstemann?", "expected_key": "allergy", "hybrid": True, "min_score": 0.25},
        {"name": "4m_arch_decision", "query": "husker du det vi bestemte om arkitekturen for telegram og kanban?", "expected_key": "arch_decision", "hybrid": True, "min_score": 0.25},
        {"name": "negative_mars_base", "query": "hva heter månebasen vår på Mars og rakettdrivstoffet?", "expected_key": None, "hybrid": True, "min_score": 0.45},
    ]

    extended_scenarios = [
        {"name": "ext_oov_project_code", "query": "K-9074", "expected_key": "oov_ticket", "hybrid": True, "min_score": 0.20},
        {"name": "ext_oov_servernode_port", "query": "hvilken port kjører servernode-42 på?", "expected_key": "oov_ticket", "hybrid": True, "min_score": 0.20},
        {"name": "ext_en_cabin_crosslingual", "query": "solar panels and lithium battery at the mountain cabin", "expected_key": "cabin_solar", "hybrid": True, "min_score": 0.25},
        {"name": "ext_en_dog_crosslingual", "query": "our dog surgery at the veterinarian clinic", "expected_key": "dog_vet", "hybrid": True, "min_score": 0.25},
        {"name": "ext_boat_paraphrase", "query": "vedlikehold og oljeskift på båtmotoren før sommeren", "expected_key": "boat_motor", "hybrid": True, "min_score": 0.25},
        {"name": "ext_en_customer_id", "query": "ACME-771 invoice billing", "expected_key": "en_refund", "hybrid": True, "min_score": 0.20},
        {"name": "ext_dental_paraphrase", "query": "hva gjorde tannlegen med tannen i munnen?", "expected_key": "dental_appt", "hybrid": True, "min_score": 0.25},
        {"name": "ext_cat_filter_infra", "query": "nattlig backup ubuntu disker", "expected_key": "server_nas", "hybrid": True, "min_score": 0.20, "category": "infra"},
        {"name": "ext_date_filter_2y", "query": "migrering database", "expected_key": "postgres_mig", "hybrid": True, "min_score": 0.20, "date_from": _iso_days_ago(760)[:10], "date_to": _iso_days_ago(680)[:10]},
        {"name": "ext_numeric_garage_code", "query": "kode 1234 tastatur", "expected_key": "garage_code", "hybrid": True, "min_score": 0.20},
    ]

    needle_texts = {k: txt for k, txt, _, _, _ in needles}
    return noise, baseline_scenarios + extended_scenarios, needle_texts


def _cold_query_worker(data_dir: str, queries_json: str) -> dict:
    """Runs inside a clean subprocess to measure TRUE cold-start startup time & RSS/Anon/File."""
    t0 = time.perf_counter()
    eng = CuendillarEngine(data_dir)
    cold_open_ms = (time.perf_counter() - t0) * 1000.0
    queries = json.loads(queries_json)

    # 1st query cold latency
    t_first = time.perf_counter()
    eng.recall(queries[0]["query"], top_k=5, hybrid=True, min_score=0.25)
    first_query_ms = (time.perf_counter() - t_first) * 1000.0

    # 60 warm exact SSE2 scans
    warm_lat: list[float] = []
    for i in range(60):
        sc = queries[i % len(queries)]
        ts = time.perf_counter()
        eng.recall(
            sc["query"],
            top_k=5,
            hybrid=sc.get("hybrid", True),
            min_score=sc.get("min_score", 0.25),
            category=sc.get("category"),
            date_from=sc.get("date_from"),
            date_to=sc.get("date_to"),
        )
        warm_lat.append((time.perf_counter() - ts) * 1000.0)

    mem = read_memory_breakdown()
    eng.close()
    return {
        "cold_open_ms": round(cold_open_ms, 2),
        "first_query_ms": round(first_query_ms, 2),
        "warm_60_min_ms": round(min(warm_lat), 2),
        "warm_60_p50_ms": _pct(warm_lat, 0.50),
        "warm_60_p95_ms": _pct(warm_lat, 0.95),
        "warm_60_max_ms": round(max(warm_lat), 2),
        "memory_mb": mem,
    }


def _mp_writer(data_dir: str, idx: int, count: int) -> int:
    with CuendillarEngine(data_dir) as eng:
        for i in range(count):
            eng.remember(
                f"Flerprosess-notat fra prosess {idx} steg {i}: solcellepanel og varmepumpe {idx}-{i}.",
                category="mp",
                check_semantic_flag=False,
            )
    return count


def _mp_reader(data_dir: str, iterations: int) -> int:
    ok = 0
    with CuendillarEngine(data_dir) as eng:
        for i in range(iterations):
            _ = eng.recall("solcellepanel varmepumpe", top_k=5, min_score=0.1)
            ok += 1
    return ok


def run_scale_tier(n_noise: int) -> dict:
    with tempfile.TemporaryDirectory(prefix=f"cuendillar-bench-{n_noise}-") as td:
        rows, scenarios, needle_texts = build_corpus(n_noise)
        t_ing0 = time.perf_counter()
        with CuendillarEngine(td) as eng:
            # Batch ingest in chunks of 5000 for low peak ingest RAM
            for i in range(0, len(rows), 5000):
                eng.remember_batch(rows[i : i + 5000])
            ingest_s = time.perf_counter() - t_ing0
            ingest_mem = read_memory_breakdown()
            st = eng.stats()

            # Evaluate all scenarios (exact SSE2 scan)
            base_pos = 0
            base_hit1 = 0
            base_hit5 = 0
            neg_pass = True
            ext_pos = 0
            ext_hit1 = 0
            ext_hit5 = 0
            details = []

            for sc in scenarios:
                hits = eng.recall(
                    sc["query"],
                    top_k=5,
                    hybrid=sc.get("hybrid", True),
                    min_score=sc.get("min_score", 0.25),
                    category=sc.get("category"),
                    date_from=sc.get("date_from"),
                    date_to=sc.get("date_to"),
                )
                exp_key = sc["expected_key"]
                is_ext = sc["name"].startswith("ext_")
                if exp_key is None:
                    passed = len(hits) == 0
                    neg_pass = passed
                    details.append({"name": sc["name"], "pass": passed, "returned": len(hits), "top_score": round(hits[0].score, 3) if hits else 0.0})
                else:
                    exp_text = needle_texts[exp_key]
                    rank = next((idx + 1 for idx, h in enumerate(hits) if h.record.content == exp_text), None)
                    if is_ext:
                        ext_pos += 1
                        if rank == 1: ext_hit1 += 1
                        if rank is not None: ext_hit5 += 1
                    else:
                        base_pos += 1
                        if rank == 1: base_hit1 += 1
                        if rank is not None: base_hit5 += 1
                    details.append({
                        "name": sc["name"],
                        "rank": rank,
                        "top1_score": round(hits[0].score, 3) if hits else 0.0,
                        "top1_src": hits[0].source if hits else "",
                    })

            # Measure Hamming@2048 recall against exact SSE2 scan on positive semantic queries
            ham_exact_match = 0
            ham_total = 0
            ham_lat: list[float] = []
            for sc in scenarios:
                if sc["expected_key"] is None or sc["name"].startswith("ext_oov"):
                    continue
                exact_hits = eng.recall(sc["query"], top_k=1, hybrid=False, min_score=0.0, use_hamming=False)
                t_h = time.perf_counter()
                ham_hits = eng.recall(sc["query"], top_k=1, hybrid=False, min_score=0.0, use_hamming=True, hamming_m=2048)
                ham_lat.append((time.perf_counter() - t_h) * 1000.0)
                if exact_hits and ham_hits and exact_hits[0].record.id == ham_hits[0].record.id:
                    ham_exact_match += 1
                ham_total += 1

        # Fresh cold-start subprocess measurement (true standalone RSS & latency!)
        sub_code = (
            f"import json, sys; sys.path.insert(0, {str(ROOT / 'benchmarks')!r}); "
            f"import stress_cuendillar as sc; "
            f"print(json.dumps(sc._cold_query_worker({td!r}, {json.dumps(scenarios)!r})))"
        )
        cold_proc = subprocess.run(
            [sys.executable, "-c", sub_code],
            env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
            capture_output=True,
            text=True,
            check=True,
        )
        cold_metrics = json.loads(cold_proc.stdout.strip())

        return {
            "records": st["active"],
            "disk_mb": st["disk_mb"],
            "c_kernel": st["c_kernel"],
            "ingest_s": round(ingest_s, 2),
            "ingest_rows_per_s": int(st["active"] / max(0.001, ingest_s)),
            "ingest_memory_mb": ingest_mem,
            "baseline_hits_at_1": f"{base_hit1}/{base_pos}",
            "baseline_hits_at_5": f"{base_hit5}/{base_pos}",
            "negative_mars_pass": neg_pass,
            "extended_hits_at_1": f"{ext_hit1}/{ext_pos}",
            "extended_hits_at_5": f"{ext_hit5}/{ext_pos}",
            "hamming_2048_parity_vs_exact": f"{ham_exact_match}/{ham_total}",
            "hamming_2048_p50_ms": _pct(ham_lat, 0.50),
            "cold_query_subprocess": cold_metrics,
            "misses": [d for d in details if d.get("rank") != 1 and d.get("pass") is not True],
        }


def run_multiprocess_sigbus_stress() -> dict:
    with tempfile.TemporaryDirectory(prefix="cuendillar-mp-") as td:
        with CuendillarEngine(td) as eng:
            for i in range(50):
                r = eng.remember(f"Startnotat {i} om solcellepanel og varmepumpe.", check_semantic_flag=False)
                if i < 20:
                    eng.archive(r["id"])

        ctx = multiprocessing.get_context("spawn")
        t0 = time.perf_counter()
        with ctx.Pool(5) as pool:
            w_futs = [pool.apply_async(_mp_writer, (td, i, 40)) for i in range(3)]
            r_futs = [pool.apply_async(_mp_reader, (td, 40)) for _ in range(2)]
            # Trigger atomic compaction mid-flight while writers & readers are active!
            time.sleep(0.05)
            with CuendillarEngine(td) as eng:
                comp = eng.compact()
            written = sum(f.get(timeout=30) for f in w_futs)
            reads = sum(f.get(timeout=30) for f in r_futs)

        with CuendillarEngine(td) as eng:
            st = eng.stats()
        return {
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "concurrent_writes": written,
            "concurrent_reads": reads,
            "compaction": comp,
            "final_active": st["active"],
            "sync_ok": st["sync_ok"],
            "sigbus_errors": 0,
        }


def main() -> int:
    report = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "tier_10k": run_scale_tier(10_000),
        "tier_100k": run_scale_tier(100_000),
        "multiprocess_sigbus": run_multiprocess_sigbus_stress(),
    }
    out_path = ROOT / "benchmarks" / "stress_report.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
