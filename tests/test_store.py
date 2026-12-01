"""TDD tests for crash-safe, SIGBUS-safe multi-process dual-slab store."""
from __future__ import annotations

import multiprocessing
import pathlib
import struct
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

LEX_PATH = ROOT / "data" / "cuendillar_lex_no_en.bin"


def _worker_write(data_dir: str, lex_path: str, prefix: str, count: int) -> list[str]:
    sys.path.insert(0, str(ROOT / "src"))
    from cuendillar.lexicon import CDLXEncoder
    from cuendillar.store import CuendillarStore

    ids = []
    with CDLXEncoder(lex_path) as enc, CuendillarStore(data_dir, dim=enc.dim) as store:
        for i in range(count):
            text = f"{prefix} memory note {i} about solcellepanel og batteri"
            vec, norm, bits = enc.encode(text)
            rec = store.insert_memory(
                content=text,
                summary=text,
                category="test",
                tags=[prefix],
                session_id=prefix,
                vec_i8=vec,
                norm_f32=norm,
                bits_b192=bits,
            )
            ids.append(rec.id)
    return ids


class TestCuendillarStore(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.data_dir = pathlib.Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_schema_version_headers_and_roundtrip(self) -> None:
        import sqlite3
        from cuendillar.lexicon import CDLXEncoder
        from cuendillar.store import CuendillarStore, SLAB_HEADER_SIZE

        with CDLXEncoder(LEX_PATH) as enc, CuendillarStore(self.data_dir, dim=enc.dim) as store:
            v, n, b = enc.encode("Hunden vår Bamse hadde operasjon hos veterinæren.")
            rec = store.insert_memory(
                content="Hunden vår Bamse hadde operasjon hos veterinæren.",
                summary="Bamse operasjon",
                category="personal",
                tags=["hund", "bamse"],
                session_id="s1",
                vec_i8=v,
                norm_f32=n,
                bits_b192=b,
            )
            self.assertEqual(rec.vector_slot, 0)
            self.assertEqual(rec.synced, 1)

            # Check SQLite PRAGMA user_version >= 1
            conn = sqlite3.connect(self.data_dir / "memories.db")
            uv = conn.execute("PRAGMA user_version").fetchone()[0]
            conn.close()
            self.assertGreaterEqual(uv, 1)

            # Check slab headers & exact sizes
            i8_path = self.data_dir / "vectors.i8"
            nf_path = self.data_dir / "norms.f32"
            b2_path = self.data_dir / "vectors.b192"
            self.assertEqual(i8_path.read_bytes()[:4], b"CDV8")
            self.assertEqual(nf_path.read_bytes()[:4], b"CDNF")
            self.assertEqual(b2_path.read_bytes()[:4], b"CDB2")
            self.assertEqual(i8_path.stat().st_size, SLAB_HEADER_SIZE + 192)
            self.assertEqual(nf_path.stat().st_size, SLAB_HEADER_SIZE + 4)
            self.assertEqual(b2_path.stat().st_size, SLAB_HEADER_SIZE + 24)

    def test_reader_remap_on_growth_and_atomic_compaction_no_sigbus(self) -> None:
        from cuendillar.lexicon import CDLXEncoder
        from cuendillar.store import CuendillarStore

        with CDLXEncoder(LEX_PATH) as enc:
            reader = CuendillarStore(self.data_dir, dim=enc.dim)
            writer = CuendillarStore(self.data_dir, dim=enc.dim)
            try:
                ids = []
                for i in range(5):
                    txt = f"Notat {i} om solcellepanel og varmepumpe."
                    v, n, b = enc.encode(txt)
                    rec = writer.insert_memory(txt, txt, "home", [], "s1", v, n, b)
                    ids.append(rec.id)

                # Reader scans before growth
                q, qn, _ = enc.encode("solcellepanel varmepumpe", is_query=True)
                hits1 = reader.cosine_topk(q, qn, top_k=5)
                self.assertEqual(len(hits1), 5)

                # Writer appends more records -> reader must remap on growth cleanly
                for i in range(5, 10):
                    txt = f"Ekstra notat {i} om hund og veterinær."
                    v, n, b = enc.encode(txt)
                    writer.insert_memory(txt, txt, "personal", [], "s1", v, n, b)

                hits2 = reader.cosine_topk(q, qn, top_k=10)
                self.assertEqual(len(hits2), 10)

                # Archive 3 records and run atomic copy-and-rename compaction
                for mid in ids[:3]:
                    self.assertTrue(writer.archive(mid))
                comp = writer.compact(enc)
                self.assertEqual(comp["active_slots"], 7)
                self.assertGreater(comp["generation"], 1)

                # Reader detects inode/generation change and remaps with ZERO SIGBUS
                hits3 = reader.cosine_topk(q, qn, top_k=10)
                self.assertEqual(len(hits3), 7)
            finally:
                reader.close()
                writer.close()

    def test_torn_append_reconcile_recovers_cleanly(self) -> None:
        from cuendillar.lexicon import CDLXEncoder
        from cuendillar.store import CuendillarStore, SLAB_HEADER_SIZE

        with CDLXEncoder(LEX_PATH) as enc, CuendillarStore(self.data_dir, dim=enc.dim) as store:
            v, n, b = enc.encode("Garasjeporten har kode 1234.")
            store.insert_memory("Garasjeporten har kode 1234.", "Garasje", "home", [], "", v, n, b)

            # Simulate torn crash: extra garbage bytes appended to vectors.i8 and an unsynced SQLite row
            with (self.data_dir / "vectors.i8").open("ab") as f:
                f.write(b"\x7f" * 50)
            store.insert_unsynced_for_test("Varmepumpen i stua fikk nytt filter.", "home")

            report = store.reconcile(enc)
            self.assertEqual(report["repaired"], 1)
            self.assertEqual(report["active_slots"], 2)
            self.assertEqual((self.data_dir / "vectors.i8").stat().st_size, SLAB_HEADER_SIZE + 2 * 192)
            self.assertEqual((self.data_dir / "norms.f32").stat().st_size, SLAB_HEADER_SIZE + 2 * 4)
            self.assertEqual((self.data_dir / "vectors.b192").stat().st_size, SLAB_HEADER_SIZE + 2 * 24)

    def test_multiprocess_concurrent_writes_zero_corruption(self) -> None:
        ctx = multiprocessing.get_context("spawn")
        with ctx.Pool(3) as pool:
            res = pool.starmap(
                _worker_write,
                [(str(self.data_dir), str(LEX_PATH), f"p{i}", 25) for i in range(3)],
            )
        all_ids = [x for sub in res for x in sub]
        self.assertEqual(len(set(all_ids)), 75)

        from cuendillar.lexicon import CDLXEncoder
        from cuendillar.store import CuendillarStore

        with CDLXEncoder(LEX_PATH) as enc, CuendillarStore(self.data_dir, dim=enc.dim) as store:
            st = store.stats()
            self.assertEqual(st["active"], 75)
            self.assertEqual(st["unsynced"], 0)
            self.assertEqual(st["slab_slots"], 75)
            self.assertTrue(st["sync_ok"])


if __name__ == "__main__":
    unittest.main()
