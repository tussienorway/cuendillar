"""TDD tests for CDLX v1 zero-copy mmap lexicon & Norwegian/English encoder."""
from __future__ import annotations

import math
import pathlib
import sys
import time
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

LEX_PATH = ROOT / "data" / "cuendillar_lex_no_en.bin"


def _cosine_i8(a: bytes, na: float, b: bytes, nb: float) -> float:
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    import struct
    va = struct.unpack(f"<{len(a)}b", a)
    vb = struct.unpack(f"<{len(b)}b", b)
    dot = sum(x * y for x, y in zip(va, vb))
    return dot / (na * nb)


class TestCDLXLexicon(unittest.TestCase):
    def test_mmap_open_fast_and_header_valid(self) -> None:
        from cuendillar.lexicon import CDLXEncoder

        t0 = time.perf_counter()
        enc = CDLXEncoder(LEX_PATH)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        try:
            self.assertEqual(enc.dim, 192)
            self.assertGreater(enc.n_words, 100_000)
            self.assertLess(elapsed_ms, 50.0, f"mmap open should be <50ms, got {elapsed_ms:.1f}ms")
            self.assertIsNotNone(enc.lookup_index("solcelle"))
            self.assertIsNotNone(enc.lookup_index("battery"))
            self.assertIsNotNone(enc.lookup_index("veterinær"))
        finally:
            enc.close()

    def test_oov_and_empty_queries_return_zero_norm_without_div0(self) -> None:
        from cuendillar.lexicon import CDLXEncoder

        with CDLXEncoder(LEX_PATH) as enc:
            vec, norm, bits = enc.encode("")
            self.assertEqual(len(vec), 192)
            self.assertEqual(norm, 0.0)
            self.assertEqual(len(bits), 24)

            vec2, norm2, bits2 = enc.encode("zxqvbnm 987654 K-000")
            self.assertEqual(len(vec2), 192)
            self.assertEqual(norm2, 0.0)
            self.assertEqual(len(bits2), 24)

    def test_compound_splitting_and_paraphrase_similarity(self) -> None:
        from cuendillar.lexicon import CDLXEncoder

        with CDLXEncoder(LEX_PATH) as enc:
            # Conservative compound handling: solcellepanel should resolve (not return 0)
            v_comp, n_comp, _ = enc.encode("solcellepanel familiehytta")
            self.assertGreater(n_comp, 0.0)
            # Must not shred valid inflected words like "installerte" into nonsense short parts
            parts = enc.resolve_word_indices("installerte")
            self.assertTrue(len(parts) >= 1)

            # Norwegian cross-paraphrase similarity (zero shared keywords!)
            v_doc, n_doc, _ = enc.encode(
                "Vi installerte solcellepanel og 12V litiumbatteri på familiehytta i fjellet for å drive belysning og kjøleskap uten strømnett."
            )
            v_q, n_q, _ = enc.encode(
                "Husker du hvordan vi fikset avkoblet strømforsyning på feriestedet for et halvt år siden?",
                is_query=True,
            )
            v_noise, n_noise, _ = enc.encode(
                "Møtet med regnskapsfører handlet om nye rutiner i januar (notat 42)."
            )
            sim_pos = _cosine_i8(v_doc, n_doc, v_q, n_q)
            sim_neg = _cosine_i8(v_noise, n_noise, v_q, n_q)
            self.assertGreater(sim_pos, sim_neg + 0.10, f"pos={sim_pos:.3f} vs neg={sim_neg:.3f}")

            # Verify max-abs quantization uses dynamic range (max abs near 127)
            import struct
            vals = struct.unpack("<192b", v_doc)
            self.assertGreaterEqual(max(abs(x) for x in vals), 120)
            self.assertAlmostEqual(n_doc, math.sqrt(sum(x * x for x in vals)), places=3)


if __name__ == "__main__":
    unittest.main()
