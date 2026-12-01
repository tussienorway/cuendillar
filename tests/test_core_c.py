"""TDD tests for libcuendillar.so C99 SSE2-only SIMD kernel & scalar parity."""
from __future__ import annotations

import ctypes
import math
import pathlib
import random
import subprocess
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
LIB_PATH = ROOT / "src" / "cuendillar" / "libcuendillar.so"


def _load_lib() -> ctypes.CDLL:
    if not LIB_PATH.exists():
        raise FileNotFoundError(f"Missing compiled C library: {LIB_PATH}")
    lib = ctypes.CDLL(str(LIB_PATH))
    lib.cdl_is_little_endian.argtypes = []
    lib.cdl_is_little_endian.restype = ctypes.c_int

    lib.cdl_has_sse2.argtypes = []
    lib.cdl_has_sse2.restype = ctypes.c_int

    lib.cdl_score_int8_scalar.argtypes = [
        ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_int8),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.cdl_score_int8_scalar.restype = None

    lib.cdl_score_int8_sse2.argtypes = [
        ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_int8),
        ctypes.c_size_t,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.cdl_score_int8_sse2.restype = None

    lib.cdl_cosine_topk_i8.argtypes = [
        ctypes.POINTER(ctypes.c_int8),    # query
        ctypes.c_float,                    # q_norm
        ctypes.POINTER(ctypes.c_int8),    # corpus
        ctypes.POINTER(ctypes.c_float),   # doc_norms
        ctypes.POINTER(ctypes.c_uint8),   # mask (nullable: 1=active, 0=skip)
        ctypes.c_size_t,                  # n
        ctypes.c_size_t,                  # dim
        ctypes.c_size_t,                  # top_k
        ctypes.POINTER(ctypes.c_int32),   # out_idx
        ctypes.POINTER(ctypes.c_float),   # out_scores
    ]
    lib.cdl_cosine_topk_i8.restype = ctypes.c_size_t

    lib.cdl_hamming_scan_b192.argtypes = [
        ctypes.c_void_p,                  # query_bits (24 bytes)
        ctypes.c_void_p,                  # corpus_bits (n * 24 bytes)
        ctypes.POINTER(ctypes.c_uint8),   # mask (nullable)
        ctypes.c_size_t,                  # n
        ctypes.POINTER(ctypes.c_uint16),  # out_dist
    ]
    lib.cdl_hamming_scan_b192.restype = None
    return lib


class TestCuendillarCoreC(unittest.TestCase):
    def test_library_builds_strict_sse2_no_ssse3_or_popcnt(self) -> None:
        self.assertTrue(LIB_PATH.exists(), f"{LIB_PATH} must be compiled")
        # Verify objdump contains NO SSSE3/SSE4/POPCNT/AVX instructions (true 2010 Core 2 SSE2)
        out = subprocess.check_output(["objdump", "-d", str(LIB_PATH)], text=True)
        forbidden = ("pmaddubsw", "popcnt", "vpmadd", "vpadd", "pmuldq")
        for ins in forbidden:
            self.assertNotIn(ins, out, f"Forbidden non-SSE2 instruction found: {ins}")

    def test_little_endian_and_sse2_parity_random_and_extremes(self) -> None:
        lib = _load_lib()
        self.assertEqual(lib.cdl_is_little_endian(), 1)
        rng = random.Random(2026)

        for dim in (16, 17, 31, 32, 64, 192):
            for n in (1, 3, 7, 15, 16, 17, 65):
                q = [rng.randint(-127, 127) for _ in range(dim)]
                corpus = [rng.randint(-127, 127) for _ in range(n * dim)]
                # Inject ±127 extremes into row 0 and last row
                if n >= 1:
                    q_ext = [127 if i % 2 == 0 else -127 for i in range(dim)]
                    for i in range(dim):
                        corpus[i] = 127 if i % 2 == 0 else -127
                        corpus[(n - 1) * dim + i] = -127 if i % 2 == 0 else 127
                    q = q_ext

                q_arr = (ctypes.c_int8 * dim)(*q)
                c_arr = (ctypes.c_int8 * (n * dim))(*corpus)
                out_scalar = (ctypes.c_int32 * n)()
                out_sse2 = (ctypes.c_int32 * n)()

                lib.cdl_score_int8_scalar(q_arr, c_arr, n, dim, out_scalar)
                lib.cdl_score_int8_sse2(q_arr, c_arr, n, dim, out_sse2)

                for r in range(n):
                    expected = sum(q[j] * corpus[r * dim + j] for j in range(dim))
                    self.assertEqual(out_scalar[r], expected, f"scalar mismatch dim={dim} n={n} r={r}")
                    self.assertEqual(out_sse2[r], expected, f"sse2 mismatch dim={dim} n={n} r={r}")

    def test_cosine_topk_respects_mask_before_topk_and_handles_zero_norm(self) -> None:
        lib = _load_lib()
        dim = 192
        n = 20
        rng = random.Random(7)
        q = [rng.randint(-100, 100) for _ in range(dim)]
        q_norm = math.sqrt(sum(x * x for x in q))

        corpus = []
        norms = []
        for r in range(n):
            if r == 3:
                row = list(q)  # perfect match, but we will mask it out!
            elif r == 11:
                row = [x // 2 for x in q]  # strong active match
            elif r == 15:
                row = [0] * dim  # zero norm doc
            else:
                row = [rng.randint(-100, 100) for _ in range(dim)]
            corpus.extend(row)
            norms.append(math.sqrt(sum(x * x for x in row)))

        mask = [1] * n
        mask[3] = 0  # archived/filtered out

        q_arr = (ctypes.c_int8 * dim)(*q)
        c_arr = (ctypes.c_int8 * (n * dim))(*corpus)
        n_arr = (ctypes.c_float * n)(*norms)
        m_arr = (ctypes.c_uint8 * n)(*mask)
        out_idx = (ctypes.c_int32 * 5)()
        out_sc = (ctypes.c_float * 5)()

        got = lib.cdl_cosine_topk_i8(q_arr, ctypes.c_float(q_norm), c_arr, n_arr, m_arr, n, dim, 5, out_idx, out_sc)
        self.assertEqual(got, 5)
        self.assertNotIn(3, list(out_idx[:got]))
        self.assertEqual(out_idx[0], 11)
        self.assertGreater(out_sc[0], 0.99)

        # Zero query norm -> returns 0 cleanly (no NaN/div0)
        got_zero = lib.cdl_cosine_topk_i8(q_arr, ctypes.c_float(0.0), c_arr, n_arr, m_arr, n, dim, 5, out_idx, out_sc)
        self.assertEqual(got_zero, 0)

    def test_hamming_scan_b192_swar_unaligned_safe_and_exact(self) -> None:
        lib = _load_lib()
        rng = random.Random(99)
        q_bytes = bytes(rng.getrandbits(8) for _ in range(24))
        n = 17
        # Place corpus at an odd byte offset (+1) to prove unaligned safety!
        raw_rows = [bytes(rng.getrandbits(8) for _ in range(24)) for _ in range(n)]
        buf = bytearray(b"\xAA") + b"".join(raw_rows)
        c_buf = (ctypes.c_uint8 * len(buf)).from_buffer(buf)
        q_buf = (ctypes.c_uint8 * 24).from_buffer_copy(q_bytes)
        mask = (ctypes.c_uint8 * n)(*([1] * n))
        mask[5] = 0
        out_dist = (ctypes.c_uint16 * n)()

        lib.cdl_hamming_scan_b192(
            ctypes.byref(q_buf),
            ctypes.c_void_p(ctypes.addressof(c_buf) + 1),
            mask,
            n,
            out_dist,
        )
        for i, row in enumerate(raw_rows):
            if i == 5:
                self.assertEqual(out_dist[i], 0xFFFF)
            else:
                expected = sum((a ^ b).bit_count() for a, b in zip(q_bytes, row))
                self.assertEqual(out_dist[i], expected)


if __name__ == "__main__":
    unittest.main()
