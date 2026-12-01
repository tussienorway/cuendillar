"""Build the distilled static int8 multilingual lexicon (`cuendillar_lex.bin`, CDLX v1).

Teacher: local ONNX MiniLM (`paraphrase-multilingual-MiniLM-L12-v2`).
Runtime requirement: ZERO (pure int8 lookup + mmap).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import struct
import time

import numpy as np
from fastembed import TextEmbedding

MAGIC = b"CDLX"
VERSION = 1
DIM = 192
SKIP_TOP = 1
WHITEN_POW = 0.25


def _load_vocab() -> tuple[list[str], dict[str, int]]:
    snap = next(
        pathlib.Path(
            "/home/tussie/.cache/hermes-photographic-memory/models/"
            "models--Qdrant--paraphrase-multilingual-MiniLM-L12-v2-onnx-Q/snapshots"
        ).iterdir()
    )
    tok_json = json.loads((snap / "tokenizer.json").read_text(encoding="utf-8"))
    raw_vocab = tok_json["model"]["vocab"]

    xlmr_logp: dict[str, float] = {}
    xlmr_top: set[str] = set()
    xlmr_all: set[str] = set()
    for idx, (w, logp) in enumerate(raw_vocab):
        if idx < 4 or not w.startswith("▁"):
            continue
        s = w[1:].lower()
        if 3 <= len(s) <= 15 and s.isalpha() and all(ord(c) < 0x0250 for c in s):
            xlmr_all.add(s)
            if s not in xlmr_logp:
                xlmr_logp[s] = float(logp)
            if len(xlmr_top) < 25_000:
                xlmr_top.add(s)

    no_all = {
        line.split("/")[0].strip().lower()
        for line in pathlib.Path("/usr/share/hunspell/nb_NO.dic").read_text(encoding="latin-1").splitlines()[1:]
    }
    en_all = {
        line.split("/")[0].strip().lower()
        for line in pathlib.Path("/usr/share/hunspell/en_US.dic").read_text(encoding="latin-1").splitlines()[1:]
    }

    no_keep = {w for w in no_all if 3 <= len(w) <= 10 and w.isalpha()}
    en_keep = {w for w in en_all if 3 <= len(w) <= 9 and w.isalpha()}
    xlmr_keep = xlmr_top | (xlmr_all & (no_all | en_all))

    words = sorted(no_keep | en_keep | xlmr_keep)
    # Zipf specificity prior scaled to uint16 (1000..9000)
    priors: dict[str, int] = {}
    for w in words:
        if w in xlmr_logp:
            # logp ranges roughly -3.5 (common) to -15.0 (rare)
            val = int(round(max(1.0, min(9.0, -xlmr_logp[w] - 3.0)) * 1000.0))
        elif len(w) >= 7:
            val = 6500
        else:
            val = 5000
        priors[w] = val
    return words, priors


def write_cdlx(out_path: pathlib.Path, words: list[str], priors: list[int], vecs: np.ndarray) -> None:
    assert vecs.dtype == np.int8 and vecs.shape == (len(words), DIM)
    encoded = [w.encode("utf-8") for w in words]
    # Ensure strict UTF-8 byte sort order for binary search in C/Python
    order = sorted(range(len(encoded)), key=encoded.__getitem__)
    encoded = [encoded[i] for i in order]
    priors_sorted = [priors[i] for i in order]
    vecs_sorted = np.ascontiguousarray(vecs[order], dtype=np.int8)

    offsets = [0]
    for b in encoded:
        offsets.append(offsets[-1] + len(b))
    pool = b"".join(encoded)
    pad = (-len(pool)) % 64
    pool_padded = pool + (b"\x00" * pad)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack("<4sIIII12s", MAGIC, VERSION, len(encoded), DIM, len(pool_padded), b"\x00" * 12)
    off_arr = np.asarray(offsets, dtype="<u4")
    pri_arr = np.asarray(priors_sorted, dtype="<u2")
    with out_path.open("wb") as f:
        f.write(header)
        f.write(off_arr.tobytes())
        f.write(pri_arr.tobytes())
        # Pad metadata to 64-byte boundary before int8 vectors
        pos = len(header) + off_arr.nbytes + pri_arr.nbytes + len(pool_padded)
        meta_pad = (-pos) % 64
        f.write(pool_padded)
        if meta_pad:
            f.write(b"\x00" * meta_pad)
        f.write(vecs_sorted.tobytes())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/home/tussie/projects/cuendillar/data/cuendillar_lex_no_en.bin")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    t0 = time.perf_counter()
    words, prior_map = _load_vocab()
    print(f"Distilling {len(words)} words -> {DIM}-dim int8 (skip={SKIP_TOP}, whiten={WHITEN_POW})...", flush=True)

    emb = TextEmbedding(
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        cache_dir="/home/tussie/.cache/hermes-photographic-memory/models",
        threads=args.threads,
    )
    chunks = []
    for i in range(0, len(words), 8192):
        sub = words[i : i + 8192]
        chunks.append(np.array(list(emb.passage_embed(sub, batch_size=256)), dtype=np.float32))
        print(f"  {min(i + 8192, len(words))}/{len(words)} ({time.perf_counter() - t0:.1f}s)", flush=True)
    vecs = np.vstack(chunks)

    mean = vecs.mean(axis=0, keepdims=True)
    Xc = vecs - mean
    cov = (Xc.T @ Xc) / len(Xc)
    eigvals, eigvecs = np.linalg.eigh(cov)
    idx_desc = np.argsort(eigvals)[::-1]
    evals = eigvals[idx_desc]
    Vt = eigvecs[:, idx_desc].T

    proj = Vt[SKIP_TOP : SKIP_TOP + DIM].T
    scale = 1.0 / ((evals[SKIP_TOP : SKIP_TOP + DIM] + 1e-4) ** WHITEN_POW)
    W = (Xc @ proj) * scale
    W /= np.linalg.norm(W, axis=1, keepdims=True) + 1e-8
    Q = np.clip(np.round(W * 127.0), -127, 127).astype(np.int8)

    priors = [prior_map[w] for w in words]
    out_path = pathlib.Path(args.out)
    write_cdlx(out_path, words, priors, Q)
    print(
        f"Done in {time.perf_counter() - t0:.1f}s: {out_path} ({out_path.stat().st_size / 1e6:.2f} MB, {len(words)} words)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
