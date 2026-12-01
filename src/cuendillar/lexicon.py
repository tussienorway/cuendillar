"""CDLX v1 zero-copy mmap lexicon reader & lightweight Norwegian/English text encoder.

Pure Python stdlib (mmap, struct, math, re, sys). Zero external dependencies.
"""
from __future__ import annotations

import math
import mmap
import pathlib
import re
import struct
import sys
from typing import Optional

from .models import STOPWORDS, clean_query_text

CDLX_MAGIC = b"CDLX"
CDLX_VERSION = 1
CDLX_HEADER_FMT = "<4sIIII12s"
CDLX_HEADER_SIZE = 32

_TOKEN_RE = re.compile(r"[A-Za-zÆØÅæøå]{3,}")

# Inflection suffixes ordered longest-first for Norwegian + English
_SUFFIXES = (
    "hetene", "elsene", "ingene", "lighet", "ninger", "ning",
    "erte", "ende", "else", "ene", "ane", "het", "ing", "tion", "ment",
    "er", "en", "et", "te", "de", "es", "ed", "ly", "s", "a", "e",
)

# Linking letters used in Norwegian compound words (e.g. fuge-s, fuge-e)
_COMPOUND_LINKS = ("", "s", "e")


class CDLXEncoder:
    """Zero-copy memory-mapped static multilingual int8 encoder (`CDLX v1`)."""

    def __init__(self, path: str | pathlib.Path) -> None:
        if sys.byteorder != "little":
            raise RuntimeError("CDLX v1 requires a little-endian host")
        self.path = pathlib.Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"CDLX lexicon not found: {self.path}")
        self._fp = self.path.open("rb")
        self._mm = mmap.mmap(self._fp.fileno(), 0, access=mmap.ACCESS_READ)
        self._size = len(self._mm)
        if self._size < CDLX_HEADER_SIZE:
            self.close()
            raise ValueError(f"Truncated CDLX file: {self._size} bytes")

        magic, version, n_words, dim, pool_padded_len, _ = struct.unpack_from(CDLX_HEADER_FMT, self._mm, 0)
        if magic != CDLX_MAGIC:
            self.close()
            raise ValueError(f"Invalid CDLX magic: {magic!r}")
        if version != CDLX_VERSION:
            self.close()
            raise ValueError(f"Unsupported CDLX version: {version}")
        if dim <= 0 or dim % 8 != 0:
            self.close()
            raise ValueError(f"Unsupported CDLX dim: {dim}")

        self.n_words = int(n_words)
        self.dim = int(dim)
        self._offsets_pos = CDLX_HEADER_SIZE
        self._offsets_end = self._offsets_pos + (self.n_words + 1) * 4
        self._priors_pos = self._offsets_end
        self._priors_end = self._priors_pos + self.n_words * 2
        self._pool_pos = self._priors_end
        self._pool_end = self._pool_pos + int(pool_padded_len)
        meta_pad = (-self._pool_end) % 64
        self._vecs_pos = self._pool_end + meta_pad

        expected_size = self._vecs_pos + self.n_words * self.dim
        if self._size < expected_size:
            self.close()
            raise ValueError(f"CDLX file truncated: got {self._size}, need {expected_size}")

        # Pre-cached struct unpacker for a single int8 vector row
        self._vec_struct = struct.Struct(f"<{self.dim}b")
        self._pack_i8 = self._vec_struct.pack
        self._zero_vec = bytes(self.dim)
        self._zero_bits = bytes(self.dim // 8)
        # Small LRU-bounded word->index cache for hot tokens (no RAM bloat)
        self._cache: dict[str, Optional[int]] = {}
        self._cache_max = 4096

    def __enter__(self) -> "CDLXEncoder":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        mm = getattr(self, "_mm", None)
        if mm is not None:
            try:
                mm.close()
            finally:
                self._mm = None
        fp = getattr(self, "_fp", None)
        if fp is not None:
            try:
                fp.close()
            finally:
                self._fp = None

    def _word_bytes(self, idx: int) -> bytes:
        s_off, e_off = struct.unpack_from("<II", self._mm, self._offsets_pos + idx * 4)
        return self._mm[self._pool_pos + s_off : self._pool_pos + e_off]

    def _prior(self, idx: int) -> float:
        (val,) = struct.unpack_from("<H", self._mm, self._priors_pos + idx * 2)
        return val / 1000.0

    def lookup_index(self, word: str) -> Optional[int]:
        if not word:
            return None
        cached = self._cache.get(word, -1)
        if cached != -1:
            return cached  # type: ignore[return-value]

        target = word.encode("utf-8")
        lo = 0
        hi = self.n_words - 1
        found: Optional[int] = None
        mm = self._mm
        off_pos = self._offsets_pos
        pool_pos = self._pool_pos
        unpack_u4x2 = struct.unpack_from

        while lo <= hi:
            mid = (lo + hi) >> 1
            s_off, e_off = unpack_u4x2("<II", mm, off_pos + mid * 4)
            cand = mm[pool_pos + s_off : pool_pos + e_off]
            if cand == target:
                found = mid
                break
            if cand < target:
                lo = mid + 1
            else:
                hi = mid - 1

        if len(self._cache) >= self._cache_max:
            self._cache.clear()
        self._cache[word] = found
        return found

    def _stem_lookup(self, word: str) -> Optional[int]:
        idx = self.lookup_index(word)
        if idx is not None:
            return idx
        # Try stripping common Norwegian/English inflections (prioritized ahead of compound splitting!)
        for suf in _SUFFIXES:
            if len(word) > len(suf) + 3 and word.endswith(suf):
                stem = word[: -len(suf)]
                idx = self.lookup_index(stem)
                if idx is not None:
                    return idx
                # Norwegian verbs/nouns sometimes recover trailing 'e' (installerte -> installere)
                idx = self.lookup_index(stem + "e")
                if idx is not None:
                    return idx
        return None

    def resolve_word_indices(self, word: str) -> list[tuple[int, float]]:
        """Resolve a lowercase word to `(lexicon_idx, weight_scale)` entries.

        Priority:
        1. Exact or inflected stem match (prevents shredding valid inflected words like `installerte`).
        2. Conservative 2-part compound split (both parts must resolve via stem lookup,
           each part >= 4 chars, and combined specificity prior check).
        """
        idx = self._stem_lookup(word)
        if idx is not None:
            return [(idx, 1.0)]

        # Conservative compound splitting only for long OOV words (>= 8 chars)
        wlen = len(word)
        if wlen < 8:
            return []

        best_pair: Optional[tuple[float, int, int]] = None
        for split in range(4, wlen - 3):
            left = word[:split]
            li = self._stem_lookup(left)
            if li is None:
                continue
            for link in _COMPOUND_LINKS:
                rstart = split + len(link)
                if rstart > wlen - 4:
                    continue
                if link and word[split:rstart] != link:
                    continue
                right = word[rstart:]
                ri = self._stem_lookup(right)
                if ri is None:
                    continue
                # Score by combined Zipf specificity + longer coverage (prefer clean 2-part nouns)
                score = self._prior(li) + self._prior(ri) + (0.2 if not link else 0.0)
                if best_pair is None or score > best_pair[0]:
                    best_pair = (score, li, ri)

        if best_pair is not None:
            _, li, ri = best_pair
            return [(li, 0.72), (ri, 0.72)]
        return []

    def encode(self, text: str, *, is_query: bool = False) -> tuple[bytes, float, bytes]:
        """Encode text into `(vec_i8_bytes[dim], l2_norm_f32, bits_b192[dim//8])`.

        Returns `(zero_bytes, 0.0, zero_bits)` cleanly on empty / all-OOV text.
        """
        v8, nf, b2, _ = self.encode_with_coverage(text, is_query=is_query)
        return v8, nf, b2

    def encode_with_coverage(self, text: str, *, is_query: bool = False) -> tuple[bytes, float, bytes, float]:
        """Encode text and also return lexical coverage ratio in `[0.0, 1.0]`."""
        if not text:
            return self._zero_vec, 0.0, self._zero_bits, 0.0

        work = clean_query_text(text) if is_query else text
        tokens = [t.lower() for t in _TOKEN_RE.findall(work)]
        if is_query and not tokens:
            tokens = [t.lower() for t in _TOKEN_RE.findall(text)]

        # Deduplicate slightly with log-tf damping so repeated noise words don't dominate
        tf: dict[str, int] = {}
        for tok in tokens:
            if tok in STOPWORDS:
                continue
            tf[tok] = tf.get(tok, 0) + 1

        if not tf:
            return self._zero_vec, 0.0, self._zero_bits, 0.0

        dim = self.dim
        acc = [0.0] * dim
        hit_tokens = 0
        mm = self._mm
        vecs_pos = self._vecs_pos
        unpack_vec = self._vec_struct.unpack_from

        for tok, count in tf.items():
            resolved = self.resolve_word_indices(tok)
            if not resolved:
                continue
            hit_tokens += 1
            tf_w = 1.0 + 0.5 * math.log(count)
            for idx, scale in resolved:
                w = self._prior(idx) * scale * tf_w
                row = unpack_vec(mm, vecs_pos + idx * dim)
                for j in range(dim):
                    acc[j] += w * row[j]

        if hit_tokens == 0:
            return self._zero_vec, 0.0, self._zero_bits, 0.0

        coverage = hit_tokens / float(len(tf))
        max_abs = max(abs(x) for x in acc)
        if max_abs <= 1e-9:
            return self._zero_vec, 0.0, self._zero_bits, 0.0

        # Max-abs per-vector quantization into [-127, 127] (~7 bits/dim precision)
        q_scale = 127.0 / max_abs
        q_vals = [max(-127, min(127, int(round(x * q_scale)))) for x in acc]
        norm_sq = sum(v * v for v in q_vals)
        if norm_sq <= 0:
            return self._zero_vec, 0.0, self._zero_bits, 0.0
        norm_f32 = math.sqrt(float(norm_sq))
        vec_bytes = self._pack_i8(*q_vals)

        # Mean-centered 192-bit binary signature (reduces sign-bit anisotropy)
        mean_v = sum(acc) / dim
        n_bytes = dim // 8
        bits = bytearray(n_bytes)
        for j in range(dim):
            if acc[j] >= mean_v:
                bits[j >> 3] |= 1 << (j & 7)

        return vec_bytes, norm_f32, bytes(bits), coverage
