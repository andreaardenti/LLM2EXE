/*
 * Kernel AVX-512 (+ VNNI) per CPU che li supportano (es. Zen 4, Intel Ice Lake+).
 * Compilato a parte con /arch:AVX512 e scelto a runtime (vedi quant.c).
 *
 * Rispetto ad AVX2: un registro da 512 bit contiene due sotto-blocchi da 32
 * pesi, e le loro 64 attivazioni Q8_K sono contigue in memoria, quindi una
 * sola maddubs copre entrambi. _mm512_dpwssd_epi32 (VNNI) fonde la
 * moltiplicazione per la scala e l'accumulo.
 *
 * xN: una riga di pesi per nt <= 4 vettori di attivazioni y0 + t * ystride.
 */
#include <immintrin.h>
#include "quant.h"
#include "util.h"

static inline void get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4)  | ((q[j]     >> 6) << 4);
    }
}

static inline __m512i join256(__m256i lo, __m256i hi) {
    return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
}

static inline __m256i fold512(__m512i v) {
    return _mm256_add_epi32(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64(v, 1));
}

static inline float hsum256(__m256 v) {
    __m128 lo = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_add_ss(lo, _mm_movehdup_ps(lo));
    return _mm_cvtss_f32(lo);
}

void dot_q4_K_xN_avx512(int64_t n, const block_q4_K *x, const block_q8_K *y0, size_t ystride, int nt, float *out) {
    const int64_t nb = n / QK_K;
    const __m256i m4 = _mm256_set1_epi8(0xF);
    __m256 acc[4] = { _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps() };
    for (int64_t i = 0; i < nb; i++) {
        const float dx = fp16_to_fp32(x[i].d), dminx = fp16_to_fp32(x[i].dmin);
        uint8_t sc[8], mn[8];
        for (int j = 0; j < 8; j++) get_scale_min_k4(j, x[i].scales, &sc[j], &mn[j]);
        __m512i w[4], s[4];
        for (int j = 0; j < 4; j++) {
            const __m256i bits = _mm256_loadu_si256((const __m256i *)(x[i].qs + 32 * j));
            w[j] = join256(_mm256_and_si256(bits, m4), _mm256_and_si256(_mm256_srli_epi16(bits, 4), m4));
            s[j] = join256(_mm256_set1_epi16(sc[2 * j]), _mm256_set1_epi16(sc[2 * j + 1]));
        }
        __m128i mv = _mm_loadl_epi64((const __m128i *)mn);
        const __m256i mins16 = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(mv, mv));
        for (int t = 0; t < nt; t++) {
            const block_q8_K *y = y0 + t * ystride + i;
            __m512i sumi = _mm512_setzero_si512();
            for (int j = 0; j < 4; j++) {
                const __m512i p = _mm512_maddubs_epi16(w[j], _mm512_loadu_si512((const void *)(y->qs + 64 * j)));
                sumi = _mm512_dpwssd_epi32(sumi, p, s[j]);
            }
            const __m256i mins = _mm256_madd_epi16(_mm256_loadu_si256((const __m256i *)y->bsums), mins16);
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y->d), _mm256_cvtepi32_ps(fold512(sumi)), acc[t]);
            acc[t] = _mm256_fnmadd_ps(_mm256_set1_ps(dminx * y->d), _mm256_cvtepi32_ps(mins), acc[t]);
        }
    }
    for (int t = 0; t < nt; t++) out[t] = hsum256(acc[t]);
}

void dot_q6_K_xN_avx512(int64_t n, const block_q6_K *x, const block_q8_K *y0, size_t ystride, int nt, float *out) {
    const int64_t nb = n / QK_K;
    const __m512i m4 = _mm512_set1_epi8(0xF);
    const __m512i m3 = _mm512_set1_epi8(3);
    __m256 acc[4] = { _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps() };
    for (int64_t i = 0; i < nb; i++) {
        const float dx = fp16_to_fp32(x[i].d);
        const int8_t *sc = x[i].scales;
        /* per meta' h: [w0|w1] e [w2|w3], cioe' 4 gruppi da 32 pesi in 2 registri */
        __m512i w[4], s[4];
        for (int h = 0; h < 2; h++) {
            const uint8_t *ql = x[i].ql + 64 * h, *qh = x[i].qh + 32 * h;
            const __m512i L  = _mm512_loadu_si512((const void *)ql);                 /* [l0 | l1] */
            const __m256i hb = _mm256_loadu_si256((const __m256i *)qh);
            const __m512i H  = join256(hb, _mm256_srli_epi16(hb, 2));                /* [hb | hb>>2] */
            w[2 * h]     = _mm512_or_si512(_mm512_and_si512(L, m4),
                                           _mm512_slli_epi16(_mm512_and_si512(H, m3), 4));
            w[2 * h + 1] = _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(L, 4), m4),
                                           _mm512_slli_epi16(_mm512_and_si512(_mm512_srli_epi16(H, 4), m3), 4));
            const int8_t *s8 = sc + 8 * h;
            /* w[2h]   copre i gruppi 0,1 della meta' -> scale s8[0..3]
               w[2h+1] copre i gruppi 2,3            -> scale s8[4..7] */
            s[2 * h]     = _mm512_set_epi16(s8[3], s8[3], s8[3], s8[3], s8[3], s8[3], s8[3], s8[3],
                                            s8[2], s8[2], s8[2], s8[2], s8[2], s8[2], s8[2], s8[2],
                                            s8[1], s8[1], s8[1], s8[1], s8[1], s8[1], s8[1], s8[1],
                                            s8[0], s8[0], s8[0], s8[0], s8[0], s8[0], s8[0], s8[0]);
            s[2 * h + 1] = _mm512_set_epi16(s8[7], s8[7], s8[7], s8[7], s8[7], s8[7], s8[7], s8[7],
                                            s8[6], s8[6], s8[6], s8[6], s8[6], s8[6], s8[6], s8[6],
                                            s8[5], s8[5], s8[5], s8[5], s8[5], s8[5], s8[5], s8[5],
                                            s8[4], s8[4], s8[4], s8[4], s8[4], s8[4], s8[4], s8[4]);
        }
        const __m256i sc16 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)sc));
        for (int t = 0; t < nt; t++) {
            const block_q8_K *y = y0 + t * ystride + i;
            /* attivazioni: gruppi 0,1 = qs[0..63], gruppi 2,3 = qs[64..127] (meta' 0), poi +128 */
            __m512i sumi = _mm512_setzero_si512();
            for (int h = 0; h < 2; h++) {
                const __m512i p0 = _mm512_maddubs_epi16(w[2 * h],     _mm512_loadu_si512((const void *)(y->qs + 128 * h)));
                const __m512i p1 = _mm512_maddubs_epi16(w[2 * h + 1], _mm512_loadu_si512((const void *)(y->qs + 128 * h + 64)));
                sumi = _mm512_dpwssd_epi32(sumi, p0, s[2 * h]);
                sumi = _mm512_dpwssd_epi32(sumi, p1, s[2 * h + 1]);
            }
            const __m256i corr = _mm256_slli_epi32(_mm256_madd_epi16(_mm256_loadu_si256((const __m256i *)y->bsums), sc16), 5);
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y->d), _mm256_cvtepi32_ps(_mm256_sub_epi32(fold512(sumi), corr)), acc[t]);
        }
    }
    for (int t = 0; t < nt; t++) out[t] = hsum256(acc[t]);
}
