"""TDD tests for CuendillarEngine hybrid recall, filters, OOV fallback, and safe dedup."""
from __future__ import annotations

import pathlib
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

LEX_PATH = ROOT / "data" / "cuendillar_lex_no_en.bin"


def _iso_days_ago(days: int) -> str:
    return (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")


class TestCuendillarEngine(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.data_dir = pathlib.Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_exact_dedup_scoped_to_active_and_negation_factual_never_collapses(self) -> None:
        from cuendillar.engine import CuendillarEngine

        with CuendillarEngine(self.data_dir, lexicon_path=LEX_PATH) as eng:
            r1 = eng.remember("Serveren bruker port 8080 i produksjon.", category="infra")
            self.assertEqual(r1["action"], "stored")

            # Exact duplicate while active -> deduped
            r2 = eng.remember("  serveren bruker port 8080 i produksjon. ", category="infra")
            self.assertEqual(r2["action"], "duplicate")
            self.assertEqual(r2["id"], r1["id"])

            # Different port number -> MUST store separately (not collapsed!)
            r3 = eng.remember("Serveren bruker port 8081 i produksjon.", category="infra")
            self.assertEqual(r3["action"], "stored")
            self.assertNotEqual(r3["id"], r1["id"])

            # Negation flip -> MUST store separately (never collapse "is" vs "is not"!)
            r4 = eng.remember("Minstemann tåler peanøtter fint.", category="personal")
            r5 = eng.remember("Minstemann tåler ikke peanøtter.", category="personal")
            self.assertEqual(r4["action"], "stored")
            self.assertEqual(r5["action"], "stored")
            self.assertNotEqual(r4["id"], r5["id"])

            # Archive r1 and re-remember same text -> MUST store fresh active record
            self.assertTrue(eng.archive(r1["id"])["archived"])
            self.assertFalse(eng.archive(r1["id"])["archived"])  # idempotent!
            r6 = eng.remember("Serveren bruker port 8080 i produksjon.", category="infra")
            self.assertEqual(r6["action"], "stored")
            self.assertNotEqual(r6["id"], r1["id"])

    def test_long_horizon_paraphrase_oov_and_pre_scan_filters(self) -> None:
        from cuendillar.engine import CuendillarEngine

        with CuendillarEngine(self.data_dir, lexicon_path=LEX_PATH) as eng:
            # Seed noise + needles with dates across 2 years
            for i in range(40):
                eng.remember(
                    f"Møtet med regnskapsfører handlet om budsjettet for høsten (notat {i}).",
                    category="noise",
                    created_at=_iso_days_ago(10 + i * 5),
                )
            cabin = eng.remember(
                "Vi installerte solcellepanel og 12V litiumbatteri på familiehytta i fjellet for å drive belysning og kjøleskap uten strømnett.",
                category="project",
                tags=["hytte", "solcelle"],
                created_at=_iso_days_ago(183),
            )
            dog = eng.remember(
                "Hunden vår Bamse hadde en operasjon i venstre bakbein hos veterinæren i Arendal og må unngå bratte trapper.",
                category="personal",
                tags=["bamse", "hund"],
                created_at=_iso_days_ago(548),
            )
            code = eng.remember(
                "Prosjektkode K-9074 på servernode-42 bruker port 5432.",
                category="infra",
                tags=["k-9074"],
                created_at=_iso_days_ago(90),
            )

            # 1) Paraphrase with zero shared keywords + temporal cue
            hits_cabin = eng.recall(
                "Husker du hvordan vi fikset avkoblet strømforsyning på feriestedet for et halvt år siden?",
                top_k=3,
            )
            self.assertTrue(hits_cabin)
            self.assertEqual(hits_cabin[0].record.id, cabin["id"])

            # 2) 18-month paraphrase
            hits_dog = eng.recall("Hva skjedde med dyret vårt hos dyrlegen for halvannet år siden?", top_k=3)
            self.assertTrue(hits_dog)
            self.assertEqual(hits_dog[0].record.id, dog["id"])

            # 3) Pure OOV / alphanumeric ID query (dense norm == 0 -> FTS5 union still finds #1!)
            hits_oov = eng.recall("K-9074", top_k=3)
            self.assertTrue(hits_oov)
            self.assertEqual(hits_oov[0].record.id, code["id"])

            # 4) Pre-scan category filter never starves even when 95% of rows are other categories
            hits_cat = eng.recall("notat møtet", top_k=3, category="project", min_score=0.0)
            self.assertTrue(all(h.record.category == "project" for h in hits_cat))
            self.assertEqual(len(hits_cat), 1)
            self.assertEqual(hits_cat[0].record.id, cabin["id"])

            # 5) Date range filter
            hits_date = eng.recall(
                "hund veterinær",
                top_k=3,
                date_from=_iso_days_ago(600)[:10],
                date_to=_iso_days_ago(500)[:10],
            )
            self.assertEqual(len(hits_date), 1)
            self.assertEqual(hits_date[0].record.id, dog["id"])

            # 6) top_k=0 returns empty list cleanly
            self.assertEqual(eng.recall("solcelle", top_k=0), [])

    def test_stress_regressions_compact_sync_inflection_negative_and_boat(self) -> None:
        from cuendillar.engine import CuendillarEngine

        with CuendillarEngine(self.data_dir, lexicon_path=LEX_PATH) as eng:
            # Noise with "i januar" and "før sommeren"
            first_ids = []
            for i in range(30):
                r = eng.remember(
                    f"Legetimen i sentrum tok opp spørsmål om oppfølging neste uke {'i januar' if i % 2 == 0 else 'før sommeren'} (notat {i}).",
                    category="general",
                    created_at=_iso_days_ago(20 + i * 10),
                    check_semantic_flag=False,
                )
                first_ids.append(r["id"])
            garage = eng.remember(
                "Garasjeporten åpnes med kode 1234 på tastaturet utenfor verkstedet.",
                category="home",
                tags=["garasje", "kode"],
                created_at=_iso_days_ago(410),
            )
            boat = eng.remember(
                "Påhengsmotoren på skjærgårdsjeepen fikk ny impeller og girolje før sjøsetting i mai.",
                category="project",
                tags=["båt", "motor"],
                created_at=_iso_days_ago(210),
            )

            # 1) Archive + compact MUST keep sync_ok=True
            for mid in first_ids[:5]:
                eng.archive(mid)
            eng.compact()
            st = eng.stats()
            self.assertTrue(st["sync_ok"], f"Expected sync_ok=True after compact, got {st}")
            self.assertEqual(st["unsynced"], 0)

            # 2) Inflected Norwegian noun matches compound & tag via FTS stem + semantic
            h_gar = eng.recall("hvordan kommer jeg inn i garasjen?", top_k=3)
            self.assertTrue(h_gar)
            self.assertEqual(h_gar[0].record.id, garage["id"])

            # 3) Negative OOV query must NOT false-positive above 0.45
            h_neg = eng.recall("hva heter månebasen vår på Mars og rakettdrivstoffet?", top_k=5, min_score=0.45)
            self.assertEqual(h_neg, [], f"Unexpected false positive: {[(h.score, h.record.summary) for h in h_neg]}")

            # 4) Boat paraphrase beats "før sommeren" noise
            h_boat = eng.recall("vedlikehold og oljeskift på båtmotoren før sommeren", top_k=3)
            self.assertTrue(h_boat)
            self.assertEqual(h_boat[0].record.id, boat["id"])


if __name__ == "__main__":
    unittest.main()
