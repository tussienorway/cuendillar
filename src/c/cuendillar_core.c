/*
 * cuendillar_core.c — Portable C99 + baseline SSE2 vector scan kernel.
 *
 * Strictly baseline SSE2 on x86-64 (no SSSE3, SSE4.x, POPCNT, or AVX) so it runs
 * natively on 2009-2010 Core 2 CPUs as well as modern x86-64 and ARM/mobile (scalar).
 * Zero external library dependencies (libc only).
 */
#include <stdint.h>
#include <stddef.h>
#include <string.h>

#if defined(__x86_64__) || defined(_M_X64) || defined(__SSE2__)
#include <emmintrin.h>
#define CDL_BUILD_SSE2 1
#else
#define CDL_BUILD_SSE2 0
#endif

int cdl_is_little_endian(void) {
    const uint16_t x = 1;
    return *((const uint8_t *)&x) == 1 ? 1 : 0;
}

int cdl_has_sse2(void) {
    return CDL_BUILD_SSE2;
}

static inline int32_t dot_i8_scalar_one(const int8_t *q, const int8_t *d, size_t dim) {
    int32_t acc = 0;
    for (size_t j = 0; j < dim; ++j) {
        acc += (int32_t)q[j] * (int32_t)d[j];
    }
    return acc;
}

void cdl_score_int8_scalar(
    const int8_t *query,
    const int8_t *corpus,
    size_t n,
    size_t dim,
    int32_t *out_scores
) {
    for (size_t i = 0; i < n; ++i) {
        out_scores[i] = dot_i8_scalar_one(query, corpus + i * dim, dim);
    }
}

#if CDL_BUILD_SSE2
static inline int32_t hsum_epi32_sse2(__m128i v) {
    __m128i hi64 = _mm_unpackhi_epi64(v, v);
    __m128i sum64 = _mm_add_epi32(v, hi64);
    __m128i hi32 = _mm_shufflelo_epi16(sum64, _MM_SHUFFLE(1, 0, 3, 2));
    __m128i sum32 = _mm_add_epi32(sum64, hi32);
    return _mm_cvtsi128_si32(sum32);
}

static inline int32_t dot_i8_sse2_preunpacked(
    const int16_t *q16,
    const int8_t *q8,
    const int8_t *d,
    size_t dim
) {
    const __m128i zero = _mm_setzero_si128();
    __m128i acc = _mm_setzero_si128();
    size_t j = 0;
    for (; j + 16 <= dim; j += 16) {
        __m128i dv = _mm_loadu_si128((const __m128i *)(const void *)(d + j));
        __m128i dsign = _mm_cmpgt_epi8(zero, dv);
        __m128i dlo = _mm_unpacklo_epi8(dv, dsign);
        __m128i dhi = _mm_unpackhi_epi8(dv, dsign);

        __m128i qlo = _mm_loadu_si128((const __m128i *)(const void *)(q16 + j));
        __m128i qhi = _mm_loadu_si128((const __m128i *)(const void *)(q16 + j + 8));

        __m128i prod_lo = _mm_madd_epi16(qlo, dlo);
        __m128i prod_hi = _mm_madd_epi16(qhi, dhi);
        acc = _mm_add_epi32(acc, _mm_add_epi32(prod_lo, prod_hi));
    }
    int32_t total = hsum_epi32_sse2(acc);
    for (; j < dim; ++j) {
        total += (int32_t)q8[j] * (int32_t)d[j];
    }
    return total;
}

static inline int32_t dot_i8_sse2_one(const int8_t *q, const int8_t *d, size_t dim) {
    const __m128i zero = _mm_setzero_si128();
    __m128i acc = _mm_setzero_si128();
    size_t j = 0;
    for (; j + 16 <= dim; j += 16) {
        __m128i qv = _mm_loadu_si128((const __m128i *)(const void *)(q + j));
        __m128i dv = _mm_loadu_si128((const __m128i *)(const void *)(d + j));
        __m128i qsign = _mm_cmpgt_epi8(zero, qv);
        __m128i dsign = _mm_cmpgt_epi8(zero, dv);
        __m128i qlo = _mm_unpacklo_epi8(qv, qsign);
        __m128i qhi = _mm_unpackhi_epi8(qv, qsign);
        __m128i dlo = _mm_unpacklo_epi8(dv, dsign);
        __m128i dhi = _mm_unpackhi_epi8(dv, dsign);
        acc = _mm_add_epi32(acc, _mm_add_epi32(_mm_madd_epi16(qlo, dlo), _mm_madd_epi16(qhi, dhi)));
    }
    int32_t total = hsum_epi32_sse2(acc);
    for (; j < dim; ++j) {
        total += (int32_t)q[j] * (int32_t)d[j];
    }
    return total;
}
#endif

void cdl_score_int8_sse2(
    const int8_t *query,
    const int8_t *corpus,
    size_t n,
    size_t dim,
    int32_t *out_scores
) {
#if CDL_BUILD_SSE2
    if (dim <= 512) {
        int16_t q16[512];
        for (size_t j = 0; j < dim; ++j) {
            q16[j] = (int16_t)query[j];
        }
        for (size_t i = 0; i < n; ++i) {
            out_scores[i] = dot_i8_sse2_preunpacked(q16, query, corpus + i * dim, dim);
        }
        return;
    }
    for (size_t i = 0; i < n; ++i) {
        out_scores[i] = dot_i8_sse2_one(query, corpus + i * dim, dim);
    }
#else
    cdl_score_int8_scalar(query, corpus, n, dim, out_scores);
#endif
}

/* Min-heap helpers for top-K selection (bounded stack/caller buffers, no heap alloc). */
static inline void heap_sift_down(int32_t *idxs, float *scores, size_t size, size_t root) {
    for (;;) {
        size_t left = 2 * root + 1;
        if (left >= size) break;
        size_t smallest = left;
        size_t right = left + 1;
        if (right < size && scores[right] < scores[left]) {
            smallest = right;
        }
        if (scores[root] <= scores[smallest]) break;
        float ts = scores[root]; scores[root] = scores[smallest]; scores[smallest] = ts;
        int32_t ti = idxs[root]; idxs[root] = idxs[smallest]; idxs[smallest] = ti;
        root = smallest;
    }
}

static inline void heap_sift_up(int32_t *idxs, float *scores, size_t child) {
    while (child > 0) {
        size_t parent = (child - 1) / 2;
        if (scores[parent] <= scores[child]) break;
        float ts = scores[parent]; scores[parent] = scores[child]; scores[child] = ts;
        int32_t ti = idxs[parent]; idxs[parent] = idxs[child]; idxs[child] = ti;
        child = parent;
    }
}

size_t cdl_cosine_topk_i8(
    const int8_t *query,
    float q_norm,
    const int8_t *corpus,
    const float *doc_norms,
    const uint8_t *mask,
    size_t n,
    size_t dim,
    size_t top_k,
    int32_t *out_idx,
    float *out_scores
) {
    if (q_norm <= 0.0f || n == 0 || dim == 0 || top_k == 0) {
        return 0;
    }
    const float inv_q = 1.0f / q_norm;
    size_t heap_sz = 0;

#if CDL_BUILD_SSE2
    int16_t q16[512];
    const int use_pre = (dim <= 512);
    if (use_pre) {
        for (size_t j = 0; j < dim; ++j) {
            q16[j] = (int16_t)query[j];
        }
    }
#endif

    for (size_t i = 0; i < n; ++i) {
        if (mask && mask[i] == 0) continue;
        float dn = doc_norms[i];
        if (dn <= 0.0f) continue;

        int32_t dot;
#if CDL_BUILD_SSE2
        dot = use_pre
            ? dot_i8_sse2_preunpacked(q16, query, corpus + i * dim, dim)
            : dot_i8_sse2_one(query, corpus + i * dim, dim);
#else
        dot = dot_i8_scalar_one(query, corpus + i * dim, dim);
#endif
        float score = ((float)dot * inv_q) / dn;

        if (heap_sz < top_k) {
            out_idx[heap_sz] = (int32_t)i;
            out_scores[heap_sz] = score;
            heap_sift_up(out_idx, out_scores, heap_sz);
            heap_sz++;
        } else if (score > out_scores[0]) {
            out_idx[0] = (int32_t)i;
            out_scores[0] = score;
            heap_sift_down(out_idx, out_scores, heap_sz, 0);
        }
    }

    /* Sort heap descending by score (insertion sort — top_k is small). */
    for (size_t i = 1; i < heap_sz; ++i) {
        float ks = out_scores[i];
        int32_t ki = out_idx[i];
        size_t j = i;
        while (j > 0 && (out_scores[j - 1] < ks ||
                         (out_scores[j - 1] == ks && out_idx[j - 1] > ki))) {
            out_scores[j] = out_scores[j - 1];
            out_idx[j] = out_idx[j - 1];
            j--;
        }
        out_scores[j] = ks;
        out_idx[j] = ki;
    }
    return heap_sz;
}

void cdl_cosine_subset_i8(
    const int8_t *query,
    float q_norm,
    const int8_t *corpus,
    const float *doc_norms,
    const int32_t *slots,
    size_t n_slots,
    size_t n_total,
    size_t dim,
    float *out_scores
) {
    if (q_norm <= 0.0f || dim == 0) {
        for (size_t k = 0; k < n_slots; ++k) out_scores[k] = 0.0f;
        return;
    }
    const float inv_q = 1.0f / q_norm;
#if CDL_BUILD_SSE2
    int16_t q16[512];
    const int use_pre = (dim <= 512);
    if (use_pre) {
        for (size_t j = 0; j < dim; ++j) q16[j] = (int16_t)query[j];
    }
#endif
    for (size_t k = 0; k < n_slots; ++k) {
        int32_t s = slots[k];
        if (s < 0 || (size_t)s >= n_total) {
            out_scores[k] = 0.0f;
            continue;
        }
        float dn = doc_norms[s];
        if (dn <= 0.0f) {
            out_scores[k] = 0.0f;
            continue;
        }
        int32_t dot;
#if CDL_BUILD_SSE2
        dot = use_pre
            ? dot_i8_sse2_preunpacked(q16, query, corpus + (size_t)s * dim, dim)
            : dot_i8_sse2_one(query, corpus + (size_t)s * dim, dim);
#else
        dot = dot_i8_scalar_one(query, corpus + (size_t)s * dim, dim);
#endif
        out_scores[k] = ((float)dot * inv_q) / dn;
    }
}

/* Portable 64-bit SWAR popcount (zero hardware POPCNT instruction required). */
static inline uint32_t swar_popcount64(uint64_t x) {
    x -= (x >> 1) & 0x5555555555555555ULL;
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
    return (uint32_t)((x * 0x0101010101010101ULL) >> 56);
}

void cdl_hamming_scan_b192(
    const void *query_bits,
    const void *corpus_bits,
    const uint8_t *mask,
    size_t n,
    uint16_t *out_dist
) {
    uint64_t q0, q1, q2;
    const uint8_t *qb = (const uint8_t *)query_bits;
    memcpy(&q0, qb, 8);
    memcpy(&q1, qb + 8, 8);
    memcpy(&q2, qb + 16, 8);

    const uint8_t *cb = (const uint8_t *)corpus_bits;
    for (size_t i = 0; i < n; ++i) {
        if (mask && mask[i] == 0) {
            out_dist[i] = 0xFFFFu;
            continue;
        }
        uint64_t d0, d1, d2;
        const uint8_t *row = cb + i * 24;
        memcpy(&d0, row, 8);
        memcpy(&d1, row + 8, 8);
        memcpy(&d2, row + 16, 8);
        uint32_t dist = swar_popcount64(q0 ^ d0) + swar_popcount64(q1 ^ d1) + swar_popcount64(q2 ^ d2);
        out_dist[i] = (uint16_t)dist;
    }
}
