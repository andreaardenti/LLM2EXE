/*
 * Kernel di (de)quantizzazione e prodotti scalari per Q4_K, Q6_K, Q8_K.
 * Le versioni *_ref sono scritte per essere leggibili e servono da riferimento;
 * le versioni *_avx2 sono quelle veloci e vengono verificate contro le prime.
 */
#include <immintrin.h>
#include <intrin.h>
#include <math.h>
#include <omp.h>
#include <stdlib.h>
#include <string.h>
#include "gguf.h"
#include "quant.h"
#include "util.h"

/* Estrae scala e minimo (6 bit ciascuno) del sotto-blocco j di un Q4_K. */
static inline void get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4)  | ((q[j]     >> 6) << 4);
    }
}

/* ======================================================== dequantizzazione */

void dequantize_row_q4_K(const block_q4_K *x, float *y, int64_t k) {
    const int64_t nb = k / QK_K;
    for (int64_t i = 0; i < nb; i++) {
        const uint8_t *q = x[i].qs;
        const float d   = fp16_to_fp32(x[i].d);
        const float min = fp16_to_fp32(x[i].dmin);
        int is = 0;
        uint8_t sc, m;
        for (int j = 0; j < QK_K; j += 64) {
            get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
            const float d1 = d * sc, m1 = min * m;
            get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
            const float d2 = d * sc, m2 = min * m;
            for (int l = 0; l < 32; l++) *y++ = d1 * (q[l] & 0xF) - m1;
            for (int l = 0; l < 32; l++) *y++ = d2 * (q[l] >> 4)  - m2;
            q += 32;
            is += 2;
        }
    }
}

void dequantize_row_q6_K(const block_q6_K *x, float *y, int64_t k) {
    const int64_t nb = k / QK_K;
    for (int64_t i = 0; i < nb; i++) {
        const float d = fp16_to_fp32(x[i].d);
        const uint8_t *ql = x[i].ql;
        const uint8_t *qh = x[i].qh;
        const int8_t  *sc = x[i].scales;
        for (int n = 0; n < QK_K; n += 128) {
            for (int l = 0; l < 32; l++) {
                const int is = l / 16;
                const int8_t q1 = (int8_t)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int8_t q3 = (int8_t)((ql[l +  0] >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int8_t q4 = (int8_t)((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l +  0] = d * sc[is + 0] * q1;
                y[l + 32] = d * sc[is + 2] * q2;
                y[l + 64] = d * sc[is + 4] * q3;
                y[l + 96] = d * sc[is + 6] * q4;
            }
            y  += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

void dequantize_row_q8_K(const block_q8_K *x, float *y, int64_t k) {
    const int64_t nb = k / QK_K;
    for (int64_t i = 0; i < nb; i++)
        for (int j = 0; j < QK_K; j++) *y++ = x[i].d * x[i].qs[j];
}

void dequantize_row_q5_K(const block_q5_K *x, float *y, int64_t k) {
    const int64_t nb = k / QK_K;
    for (int64_t i = 0; i < nb; i++) {
        const uint8_t *ql = x[i].qs;
        const uint8_t *qh = x[i].qh;
        const float d   = fp16_to_fp32(x[i].d);
        const float min = fp16_to_fp32(x[i].dmin);
        uint8_t sc, m, u1 = 1, u2 = 2;
        for (int j = 0, is = 0; j < QK_K; j += 64, is += 2) {
            get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
            const float d1 = d * sc, m1 = min * m;
            get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
            const float d2 = d * sc, m2 = min * m;
            for (int l = 0; l < 32; l++) *y++ = d1 * ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
            for (int l = 0; l < 32; l++) *y++ = d2 * ((ql[l] >> 4)  + (qh[l] & u2 ? 16 : 0)) - m2;
            ql += 32;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

void dequantize_row_q8_0(const block_q8_0 *x, float *y, int64_t k) {
    const int64_t nb = k / QK8_0;
    for (int64_t i = 0; i < nb; i++) {
        const float d = fp16_to_fp32(x[i].d);
        for (int j = 0; j < QK8_0; j++) *y++ = d * x[i].qs[j];
    }
}

int dequantize_row(uint32_t type, const void *src, float *dst, int64_t k) {
    switch (type) {
    case GGML_TYPE_Q5_K: dequantize_row_q5_K(src, dst, k); return 0;
    case GGML_TYPE_Q8_0: dequantize_row_q8_0(src, dst, k); return 0;
    case GGML_TYPE_F32:  memcpy(dst, src, (size_t)k * 4); return 0;
    case GGML_TYPE_F16:  { const uint16_t *s = src; for (int64_t i = 0; i < k; i++) dst[i] = fp16_to_fp32(s[i]); return 0; }
    case GGML_TYPE_BF16: { const uint16_t *s = src; for (int64_t i = 0; i < k; i++) dst[i] = bf16_to_fp32(s[i]); return 0; }
    case GGML_TYPE_Q4_K: dequantize_row_q4_K(src, dst, k); return 0;
    case GGML_TYPE_Q6_K: dequantize_row_q6_K(src, dst, k); return 0;
    default: return -1;
    }
}

/* ================================================ quantizzazione attivazioni */

void quantize_row_q8_K(const float *x, block_q8_K *y, int64_t k) {
    const int64_t nb = k / QK_K;
    for (int64_t i = 0; i < nb; i++) {
        float max = 0, amax = 0;
        for (int j = 0; j < QK_K; j++) {
            const float ax = fabsf(x[j]);
            if (ax > amax) { amax = ax; max = x[j]; }
        }
        if (amax == 0) {
            memset(&y[i], 0, sizeof(block_q8_K));
            x += QK_K;
            continue;
        }
        /* come in ggml: il valore di modulo massimo va a -127 */
        const float iscale = -127.f / max;
        for (int j = 0; j < QK_K; j++) {
            int v = (int)lrintf(iscale * x[j]);
            y[i].qs[j] = (int8_t)(v > 127 ? 127 : v);
        }
        for (int j = 0; j < QK_K / 16; j++) {
            int sum = 0;
            for (int ii = 0; ii < 16; ii++) sum += y[i].qs[j * 16 + ii];
            y[i].bsums[j] = (int16_t)sum;
        }
        y[i].d = 1 / iscale;
        x += QK_K;
    }
}

/* ============================================= prodotti scalari: riferimento */

float vec_dot_q4_K_q8_K_ref(int64_t n, const block_q4_K *x, const block_q8_K *y) {
    const int64_t nb = n / QK_K;
    float sum = 0;
    for (int64_t i = 0; i < nb; i++) {
        const float d    = fp16_to_fp32(x[i].d)    * y[i].d;
        const float dmin = fp16_to_fp32(x[i].dmin) * y[i].d;
        const uint8_t *q = x[i].qs;
        const int8_t  *a = y[i].qs;
        int32_t sumi = 0, summ = 0;
        for (int j = 0; j < 4; j++) {          /* 4 gruppi da 64 = 2 sotto-blocchi */
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(2 * j + 0, x[i].scales, &sc1, &m1);
            get_scale_min_k4(2 * j + 1, x[i].scales, &sc2, &m2);
            int32_t s1 = 0, s2 = 0;
            for (int l = 0; l < 32; l++) {
                s1 += (q[l] & 0xF) * a[l];
                s2 += (q[l] >> 4)  * a[l + 32];
            }
            sumi += sc1 * s1 + sc2 * s2;
            /* contributo dei minimi: min * somma delle attivazioni del sotto-blocco */
            summ += m1 * (y[i].bsums[4 * j + 0] + y[i].bsums[4 * j + 1])
                  + m2 * (y[i].bsums[4 * j + 2] + y[i].bsums[4 * j + 3]);
            q += 32;
            a += 64;
        }
        sum += d * (float)sumi - dmin * (float)summ;
    }
    return sum;
}

float vec_dot_q6_K_q8_K_ref(int64_t n, const block_q6_K *x, const block_q8_K *y) {
    const int64_t nb = n / QK_K;
    float sum = 0;
    for (int64_t i = 0; i < nb; i++) {
        const float d = fp16_to_fp32(x[i].d) * y[i].d;
        const uint8_t *ql = x[i].ql;
        const uint8_t *qh = x[i].qh;
        const int8_t  *sc = x[i].scales;
        const int8_t  *a  = y[i].qs;
        int32_t sumi = 0;
        for (int n2 = 0; n2 < QK_K; n2 += 128) {
            for (int l = 0; l < 32; l++) {
                const int is = l / 16;
                const int q1 = (int)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int q2 = (int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int q3 = (int)((ql[l +  0] >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int q4 = (int)((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32;
                sumi += sc[is + 0] * q1 * a[l +  0]
                      + sc[is + 2] * q2 * a[l + 32]
                      + sc[is + 4] * q3 * a[l + 64]
                      + sc[is + 6] * q4 * a[l + 96];
            }
            a  += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
        sum += d * (float)sumi;
    }
    return sum;
}

float vec_dot_q5_K_q8_K_ref(int64_t n, const block_q5_K *x, const block_q8_K *y) {
    const int64_t nb = n / QK_K;
    float sum = 0;
    for (int64_t i = 0; i < nb; i++) {
        const float d    = fp16_to_fp32(x[i].d)    * y[i].d;
        const float dmin = fp16_to_fp32(x[i].dmin) * y[i].d;
        const uint8_t *q = x[i].qs, *qh = x[i].qh;
        const int8_t  *a = y[i].qs;
        int32_t sumi = 0, summ = 0;
        for (int j = 0; j < 4; j++) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(2 * j + 0, x[i].scales, &sc1, &m1);
            get_scale_min_k4(2 * j + 1, x[i].scales, &sc2, &m2);
            int32_t s1 = 0, s2 = 0;
            for (int l = 0; l < 32; l++) {
                s1 += ((q[l] & 0xF) | (((qh[l] >> (2 * j))     & 1) << 4)) * a[l];
                s2 += ((q[l] >> 4)  | (((qh[l] >> (2 * j + 1)) & 1) << 4)) * a[l + 32];
            }
            sumi += sc1 * s1 + sc2 * s2;
            summ += m1 * (y[i].bsums[4 * j + 0] + y[i].bsums[4 * j + 1])
                  + m2 * (y[i].bsums[4 * j + 2] + y[i].bsums[4 * j + 3]);
            q += 32;
            a += 64;
        }
        sum += d * (float)sumi - dmin * (float)summ;
    }
    return sum;
}

/* Q8_0 per Q8_K: 8 blocchi Q8_0 per ogni super-blocco Q8_K */
float vec_dot_q8_0_q8_K_ref(int64_t n, const block_q8_0 *x, const block_q8_K *y) {
    const int64_t nb = n / QK8_0;
    float sum = 0;
    for (int64_t b = 0; b < nb; b++) {
        const block_q8_K *yb = &y[b / 8];
        const int8_t *a = yb->qs + (b % 8) * QK8_0;
        int32_t s = 0;
        for (int l = 0; l < QK8_0; l++) s += x[b].qs[l] * a[l];
        sum += fp16_to_fp32(x[b].d) * yb->d * (float)s;
    }
    return sum;
}

/* ====================================================== prodotti scalari: AVX2 */

static inline float hsum_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_add_ss(lo, _mm_movehdup_ps(lo));
    return _mm_cvtss_f32(lo);
}

static inline __m256i set_halves_epi16(int16_t lo, int16_t hi) {
    return _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_set1_epi16(lo)), _mm_set1_epi16(hi), 1);
}

/* 8 minimi a 8 bit -> 16 interi a 16 bit, ognuno ripetuto due volte (m0 m0 m1 m1 ...) */
static inline __m256i mins_dup16(const uint8_t mn[8]) {
    __m128i v = _mm_loadl_epi64((const __m128i *)mn);
    return _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(v, v));
}

/* Q4_K: per ogni sotto-blocco j (8 corsie) min[j] * somma delle 32 attivazioni */
static inline __m256i q4_mins(const uint8_t mn[8], const int16_t *bsums) {
    return _mm256_madd_epi16(_mm256_loadu_si256((const __m256i *)bsums), mins_dup16(mn));
}

/* Q6_K: 32 * scala[k] * bsums[k], sommati a coppie su 8 corsie */
static inline __m256i q6_corr(const int8_t *scales, const int16_t *bsums) {
    const __m256i s = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)scales));
    return _mm256_slli_epi32(_mm256_madd_epi16(_mm256_loadu_si256((const __m256i *)bsums), s), 5);
}

/*
 * Idea: _mm256_maddubs_epi16 moltiplica 32 byte senza segno (pesi) per 32 byte
 * con segno (attivazioni) e somma a coppie -> 16 interi a 16 bit.
 * _mm256_madd_epi16 per la scala del sotto-blocco li porta a 8 interi a 32 bit.
 */
float vec_dot_q4_K_q8_K_avx2(int64_t n, const block_q4_K *x, const block_q8_K *y) {
    const int64_t nb = n / QK_K;
    const __m256i m4 = _mm256_set1_epi8(0xF);
    __m256 acc = _mm256_setzero_ps();
    for (int64_t i = 0; i < nb; i++) {
        const float d    = fp16_to_fp32(x[i].d)    * y[i].d;
        const float dmin = fp16_to_fp32(x[i].dmin) * y[i].d;
        uint8_t sc[8], mn[8];
        for (int j = 0; j < 8; j++) get_scale_min_k4(j, x[i].scales, &sc[j], &mn[j]);
        acc = _mm256_fnmadd_ps(_mm256_set1_ps(dmin), _mm256_cvtepi32_ps(q4_mins(mn, y[i].bsums)), acc);

        const uint8_t *q4 = x[i].qs;
        const int8_t  *q8 = y[i].qs;
        __m256i sumi = _mm256_setzero_si256();
        for (int j = 0; j < 4; j++) {
            const __m256i bits = _mm256_loadu_si256((const __m256i *)q4);
            const __m256i lo = _mm256_and_si256(bits, m4);
            const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(bits, 4), m4);
            const __m256i a0 = _mm256_loadu_si256((const __m256i *)(q8 + 0));
            const __m256i a1 = _mm256_loadu_si256((const __m256i *)(q8 + 32));
            __m256i p0 = _mm256_maddubs_epi16(lo, a0);
            __m256i p1 = _mm256_maddubs_epi16(hi, a1);
            p0 = _mm256_madd_epi16(p0, _mm256_set1_epi16(sc[2 * j + 0]));
            p1 = _mm256_madd_epi16(p1, _mm256_set1_epi16(sc[2 * j + 1]));
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p0, p1));
            q4 += 32;
            q8 += 64;
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
    }
    return hsum_ps(acc);
}

/*
 * Q6_K: i valori sono con segno (-32..31) ma maddubs vuole il primo operando
 * senza segno. Usiamo q+32 (0..63) e poi sottraiamo 32 * somma(attivazioni),
 * che conosciamo gia' grazie a bsums.
 */
float vec_dot_q6_K_q8_K_avx2(int64_t n, const block_q6_K *x, const block_q8_K *y) {
    const int64_t nb = n / QK_K;
    const __m256i m4 = _mm256_set1_epi8(0xF);
    const __m256i m3 = _mm256_set1_epi8(3);
    __m256 acc = _mm256_setzero_ps();
    for (int64_t i = 0; i < nb; i++) {
        const float d = fp16_to_fp32(x[i].d) * y[i].d;
        const uint8_t *ql = x[i].ql;
        const uint8_t *qh = x[i].qh;
        const int8_t  *sc = x[i].scales;
        const int8_t  *q8 = y[i].qs;

        /* correzione -32 * sum(scala * bsums), fatta in vettore e sottratta da sumi */
        __m256i sumi = _mm256_sub_epi32(_mm256_setzero_si256(), q6_corr(x[i].scales, y[i].bsums));
        for (int h = 0; h < 2; h++) {
            const __m256i l0 = _mm256_loadu_si256((const __m256i *)(ql + 0));
            const __m256i l1 = _mm256_loadu_si256((const __m256i *)(ql + 32));
            const __m256i hb = _mm256_loadu_si256((const __m256i *)qh);

            const __m256i h0 = _mm256_slli_epi16(_mm256_and_si256(hb, m3), 4);
            const __m256i h1 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hb, 2), m3), 4);
            const __m256i h2 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hb, 4), m3), 4);
            const __m256i h3 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hb, 6), m3), 4);

            const __m256i q0 = _mm256_or_si256(_mm256_and_si256(l0, m4), h0);
            const __m256i q1 = _mm256_or_si256(_mm256_and_si256(l1, m4), h1);
            const __m256i q2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l0, 4), m4), h2);
            const __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l1, 4), m4), h3);

            __m256i p0 = _mm256_maddubs_epi16(q0, _mm256_loadu_si256((const __m256i *)(q8 +  0)));
            __m256i p1 = _mm256_maddubs_epi16(q1, _mm256_loadu_si256((const __m256i *)(q8 + 32)));
            __m256i p2 = _mm256_maddubs_epi16(q2, _mm256_loadu_si256((const __m256i *)(q8 + 64)));
            __m256i p3 = _mm256_maddubs_epi16(q3, _mm256_loadu_si256((const __m256i *)(q8 + 96)));

            /* ogni gruppo di 32 valori usa 2 scale: una per i primi 16, una per i secondi 16 */
            p0 = _mm256_madd_epi16(p0, set_halves_epi16(sc[0], sc[1]));
            p1 = _mm256_madd_epi16(p1, set_halves_epi16(sc[2], sc[3]));
            p2 = _mm256_madd_epi16(p2, set_halves_epi16(sc[4], sc[5]));
            p3 = _mm256_madd_epi16(p3, set_halves_epi16(sc[6], sc[7]));

            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(_mm256_add_epi32(p0, p1), _mm256_add_epi32(p2, p3)));
            ql += 64;
            qh += 32;
            sc += 8;
            q8 += 128;
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
    }
    return hsum_ps(acc);
}

/* Q5_K: come Q4_K, il quinto bit (qh) va a 16 nel byte: q in 0..31 */
static inline void q5_unpack(const block_q5_K *x, __m256i w[8]) {
    const __m256i m4 = _mm256_set1_epi8(0xF);
    const __m256i m1 = _mm256_set1_epi8(1);
    const __m256i hb = _mm256_loadu_si256((const __m256i *)x->qh);
    for (int j = 0; j < 4; j++) {
        const __m256i bits = _mm256_loadu_si256((const __m256i *)(x->qs + 32 * j));
        const __m256i h0 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hb, 2 * j), m1), 4);
        const __m256i h1 = _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hb, 2 * j + 1), m1), 4);
        w[2 * j]     = _mm256_or_si256(_mm256_and_si256(bits, m4), h0);
        w[2 * j + 1] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(bits, 4), m4), h1);
    }
}

float vec_dot_q5_K_q8_K_avx2(int64_t n, const block_q5_K *x, const block_q8_K *y) {
    const int64_t nb = n / QK_K;
    __m256 acc = _mm256_setzero_ps();
    for (int64_t i = 0; i < nb; i++) {
        const float d    = fp16_to_fp32(x[i].d)    * y[i].d;
        const float dmin = fp16_to_fp32(x[i].dmin) * y[i].d;
        uint8_t sc[8], mn[8];
        for (int j = 0; j < 8; j++) get_scale_min_k4(j, x[i].scales, &sc[j], &mn[j]);
        acc = _mm256_fnmadd_ps(_mm256_set1_ps(dmin), _mm256_cvtepi32_ps(q4_mins(mn, y[i].bsums)), acc);
        __m256i w[8];
        q5_unpack(&x[i], w);
        __m256i sumi = _mm256_setzero_si256();
        for (int j = 0; j < 8; j++) {
            __m256i p = _mm256_maddubs_epi16(w[j], _mm256_loadu_si256((const __m256i *)(y[i].qs + 32 * j)));
            sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(p, _mm256_set1_epi16(sc[j])));
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
    }
    return hsum_ps(acc);
}

/* prodotto int8 con segno x int8 con segno su 32 byte -> 8 int32 (trucco abs/sign) */
static inline __m256i dot_i8_32(__m256i w, __m256i a) {
    const __m256i p = _mm256_maddubs_epi16(_mm256_sign_epi8(w, w), _mm256_sign_epi8(a, w));
    return _mm256_madd_epi16(p, _mm256_set1_epi16(1));
}

float vec_dot_q8_0_q8_K_avx2(int64_t n, const block_q8_0 *x, const block_q8_K *y) {
    const int64_t nb = n / QK8_0;
    __m256 acc = _mm256_setzero_ps();
    for (int64_t b = 0; b < nb; b++) {
        const block_q8_K *yb = &y[b / 8];
        const __m256i w = _mm256_loadu_si256((const __m256i *)x[b].qs);
        const __m256i a = _mm256_loadu_si256((const __m256i *)(yb->qs + (b % 8) * QK8_0));
        acc = _mm256_fmadd_ps(_mm256_set1_ps(fp16_to_fp32(x[b].d) * yb->d), _mm256_cvtepi32_ps(dot_i8_32(w, a)), acc);
    }
    return hsum_ps(acc);
}

/*
 * Versioni "x4": una riga di pesi per 4 vettori di attivazioni. I pesi vengono
 * scompattati (nibble, bit alti, scale) una volta sola e riusati per i 4
 * token: nell'elaborazione del prompt e' il lavoro che domina.
 * y[t] = y0 + t * ystride (in blocchi Q8_K).
 */
static void vec_dot_q4_K_q8_K_x4(int64_t n, const block_q4_K *x, const block_q8_K *y0, size_t ystride, float *out) {
    const int64_t nb = n / QK_K;
    const __m256i m4 = _mm256_set1_epi8(0xF);
    __m256 acc[4] = { _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps() };
    for (int64_t i = 0; i < nb; i++) {
        const float dx = fp16_to_fp32(x[i].d), dminx = fp16_to_fp32(x[i].dmin);
        uint8_t sc[8], mn[8];
        for (int j = 0; j < 8; j++) get_scale_min_k4(j, x[i].scales, &sc[j], &mn[j]);
        __m256i w[8], s16[8];
        for (int j = 0; j < 4; j++) {
            const __m256i bits = _mm256_loadu_si256((const __m256i *)(x[i].qs + 32 * j));
            w[2 * j]     = _mm256_and_si256(bits, m4);
            w[2 * j + 1] = _mm256_and_si256(_mm256_srli_epi16(bits, 4), m4);
        }
        for (int j = 0; j < 8; j++) s16[j] = _mm256_set1_epi16(sc[j]);
        const __m256i mins16 = mins_dup16(mn);
        for (int t = 0; t < 4; t++) {
            const block_q8_K *y = y0 + t * ystride + i;
            acc[t] = _mm256_fnmadd_ps(_mm256_set1_ps(dminx * y->d), _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_loadu_si256((const __m256i *)y->bsums), mins16)), acc[t]);
            __m256i sumi = _mm256_setzero_si256();
            for (int j = 0; j < 8; j++) {
                __m256i p = _mm256_maddubs_epi16(w[j], _mm256_loadu_si256((const __m256i *)(y->qs + 32 * j)));
                sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(p, s16[j]));
            }
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y->d), _mm256_cvtepi32_ps(sumi), acc[t]);
        }
    }
    for (int t = 0; t < 4; t++) out[t] = hsum_ps(acc[t]);
}

static void vec_dot_q6_K_q8_K_x4(int64_t n, const block_q6_K *x, const block_q8_K *y0, size_t ystride, float *out) {
    const int64_t nb = n / QK_K;
    const __m256i m4 = _mm256_set1_epi8(0xF);
    const __m256i m3 = _mm256_set1_epi8(3);
    __m256 acc[4] = { _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps() };
    for (int64_t i = 0; i < nb; i++) {
        const float dx = fp16_to_fp32(x[i].d);
        const int8_t *sc = x[i].scales;
        __m256i w[8], s16[8];
        for (int h = 0; h < 2; h++) {
            const uint8_t *ql = x[i].ql + 64 * h, *qh = x[i].qh + 32 * h;
            const __m256i l0 = _mm256_loadu_si256((const __m256i *)ql);
            const __m256i l1 = _mm256_loadu_si256((const __m256i *)(ql + 32));
            const __m256i hb = _mm256_loadu_si256((const __m256i *)qh);
            w[4 * h + 0] = _mm256_or_si256(_mm256_and_si256(l0, m4), _mm256_slli_epi16(_mm256_and_si256(hb, m3), 4));
            w[4 * h + 1] = _mm256_or_si256(_mm256_and_si256(l1, m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hb, 2), m3), 4));
            w[4 * h + 2] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l0, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hb, 4), m3), 4));
            w[4 * h + 3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l1, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hb, 6), m3), 4));
        }
        for (int j = 0; j < 8; j++) s16[j] = set_halves_epi16(sc[2 * j], sc[2 * j + 1]);
        const __m256i sc16 = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)sc));
        for (int t = 0; t < 4; t++) {
            const block_q8_K *y = y0 + t * ystride + i;
            __m256i sumi = _mm256_sub_epi32(_mm256_setzero_si256(), _mm256_slli_epi32(_mm256_madd_epi16(_mm256_loadu_si256((const __m256i *)y->bsums), sc16), 5));
            for (int j = 0; j < 8; j++) {
                __m256i p = _mm256_maddubs_epi16(w[j], _mm256_loadu_si256((const __m256i *)(y->qs + 32 * j)));
                sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(p, s16[j]));
            }
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y->d), _mm256_cvtepi32_ps(sumi), acc[t]);
        }
    }
    for (int t = 0; t < 4; t++) out[t] = hsum_ps(acc[t]);
}

static void vec_dot_q5_K_q8_K_x4(int64_t n, const block_q5_K *x, const block_q8_K *y0, size_t ystride, float *out) {
    const int64_t nb = n / QK_K;
    __m256 acc[4] = { _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps() };
    for (int64_t i = 0; i < nb; i++) {
        const float dx = fp16_to_fp32(x[i].d), dminx = fp16_to_fp32(x[i].dmin);
        uint8_t sc[8], mn[8];
        for (int j = 0; j < 8; j++) get_scale_min_k4(j, x[i].scales, &sc[j], &mn[j]);
        __m256i w[8], s16[8];
        q5_unpack(&x[i], w);
        for (int j = 0; j < 8; j++) s16[j] = _mm256_set1_epi16(sc[j]);
        const __m256i mins16 = mins_dup16(mn);
        for (int t = 0; t < 4; t++) {
            const block_q8_K *y = y0 + t * ystride + i;
            acc[t] = _mm256_fnmadd_ps(_mm256_set1_ps(dminx * y->d), _mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_loadu_si256((const __m256i *)y->bsums), mins16)), acc[t]);
            __m256i sumi = _mm256_setzero_si256();
            for (int j = 0; j < 8; j++) {
                __m256i p = _mm256_maddubs_epi16(w[j], _mm256_loadu_si256((const __m256i *)(y->qs + 32 * j)));
                sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(p, s16[j]));
            }
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y->d), _mm256_cvtepi32_ps(sumi), acc[t]);
        }
    }
    for (int t = 0; t < 4; t++) out[t] = hsum_ps(acc[t]);
}

static void vec_dot_q8_0_q8_K_x4(int64_t n, const block_q8_0 *x, const block_q8_K *y0, size_t ystride, float *out) {
    const int64_t nb = n / QK8_0;
    __m256 acc[4] = { _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps() };
    for (int64_t b = 0; b < nb; b++) {
        const __m256i w  = _mm256_loadu_si256((const __m256i *)x[b].qs);
        const __m256i aw = _mm256_sign_epi8(w, w);
        const float dx = fp16_to_fp32(x[b].d);
        for (int t = 0; t < 4; t++) {
            const block_q8_K *y = y0 + t * ystride + b / 8;
            const __m256i a = _mm256_loadu_si256((const __m256i *)(y->qs + (b % 8) * QK8_0));
            const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(a, w)), _mm256_set1_epi16(1));
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y->d), _mm256_cvtepi32_ps(p), acc[t]);
        }
    }
    for (int t = 0; t < 4; t++) out[t] = hsum_ps(acc[t]);
}

void vec_dot_x4(uint32_t type, int64_t n, const void *x, const block_q8_K *y0, size_t ystride, float *out) {
    switch (type) {
    case GGML_TYPE_Q4_K: vec_dot_q4_K_q8_K_x4(n, x, y0, ystride, out); break;
    case GGML_TYPE_Q5_K: vec_dot_q5_K_q8_K_x4(n, x, y0, ystride, out); break;
    case GGML_TYPE_Q6_K: vec_dot_q6_K_q8_K_x4(n, x, y0, ystride, out); break;
    case GGML_TYPE_Q8_0: vec_dot_q8_0_q8_K_x4(n, x, y0, ystride, out); break;
    default: abort();
    }
}

/* un vettore: dispatch per tipo dei pesi quantizzati */
static inline float vec_dot_q(uint32_t type, int64_t n, const void *x, const block_q8_K *y) {
    switch (type) {
    case GGML_TYPE_Q4_K: return vec_dot_q4_K_q8_K_avx2(n, x, y);
    case GGML_TYPE_Q5_K: return vec_dot_q5_K_q8_K_avx2(n, x, y);
    case GGML_TYPE_Q6_K: return vec_dot_q6_K_q8_K_avx2(n, x, y);
    case GGML_TYPE_Q8_0: return vec_dot_q8_0_q8_K_avx2(n, x, y);
    default: abort();
    }
}

static inline int is_quant_type(uint32_t t) {
    return t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K || t == GGML_TYPE_Q6_K || t == GGML_TYPE_Q8_0;
}

/* una riga float per 4 vettori float */
static void vec_dot_f32_x4(int64_t n, const float *w, const float *x0, size_t xstride, float *out) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    const float *x1 = x0 + xstride, *x2 = x1 + xstride, *x3 = x2 + xstride;
    for (int64_t i = 0; i < n; i += 8) {
        const __m256 wv = _mm256_loadu_ps(w + i);
        a0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x0 + i), a0);
        a1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x1 + i), a1);
        a2 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x2 + i), a2);
        a3 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x3 + i), a3);
    }
    out[0] = hsum_ps(a0); out[1] = hsum_ps(a1); out[2] = hsum_ps(a2); out[3] = hsum_ps(a3);
}

float vec_dot_f32(int64_t n, const float *x, const float *y) {
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(x + i),     _mm256_loadu_ps(y + i),     acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(x + i + 8), _mm256_loadu_ps(y + i + 8), acc1);
    }
    float s = hsum_ps(_mm256_add_ps(acc0, acc1));
    for (; i < n; i++) s += x[i] * y[i];
    return s;
}

/* ================================================== matrice per vettore */

void matvec_q8(uint32_t type, const void *W, size_t row_bytes, int64_t rows, int64_t cols,
               const block_q8_K *xq, float *y) {
    const uint8_t *w = (const uint8_t *)W;
    const int nrows = (int)rows;
    int r;
    if (!is_quant_type(type)) abort(); /* tipo non gestito qui */
    #pragma omp parallel for schedule(static)
    for (r = 0; r < nrows; r++)
        y[r] = vec_dot_q(type, cols, w + (size_t)r * row_bytes, xq);
}

/*
 * Tutti i lavori vengono spezzati in "compiti" da al piu' MM_CHUNK righe; i
 * thread se li prendono dinamicamente. Cosi' una sola regione parallela
 * copre molte matrici (es. gate+up di 8 esperti) e il costo di avvio dei
 * thread si paga una volta sola.
 */
#define MM_CHUNK 32

typedef struct { int job, r0, r1; } mm_task;

static int cpu_has_avx512_vnni(void) {
    int r[4];
    __cpuid(r, 1);
    if (!((r[2] >> 27) & 1)) return 0;                       /* OSXSAVE */
    __cpuidex(r, 7, 0);
    const int f = (r[1] >> 16) & 1, bw = (r[1] >> 30) & 1, vl = (r[1] >> 31) & 1, vnni = (r[2] >> 11) & 1;
    if (!(f && bw && vl && vnni)) return 0;
    return (_xgetbv(0) & 0xE6) == 0xE6;                      /* il SO salva i registri a 512 bit */
}

int quant_have_avx512(void) {
    static int v = -1;
    /* opzionale (L2E_AVX512=1): su Zen 4 questi kernel sono risultati piu' lenti di AVX2 */
    if (v < 0) v = (getenv("L2E_AVX512") && atoi(getenv("L2E_AVX512"))) ? cpu_has_avx512_vnni() : 0;
    return v;
}

static void run_task(const mm_job *j, int r0, int r1) {
    if (quant_have_avx512() && (j->type == GGML_TYPE_Q4_K || j->type == GGML_TYPE_Q6_K)) {
        float o4[4];
        for (int r = r0; r < r1; r++) {
            const uint8_t *w = j->W + (size_t)r * j->row_bytes;
            for (int b = 0; b < j->n_tok; b += 4) {
                const int nt = j->n_tok - b < 4 ? j->n_tok - b : 4;
                if (j->type == GGML_TYPE_Q4_K)
                    dot_q4_K_xN_avx512(j->cols, (const block_q4_K *)w, j->xq + b * j->xq_stride, j->xq_stride, nt, o4);
                else
                    dot_q6_K_xN_avx512(j->cols, (const block_q6_K *)w, j->xq + b * j->xq_stride, j->xq_stride, nt, o4);
                for (int t = 0; t < nt; t++) j->y[(b + t) * j->y_stride + r] = o4[t];
            }
        }
        return;
    }
    for (int r = r0; r < r1; r++) {
        const uint8_t *w = j->W + (size_t)r * j->row_bytes;
        int b = 0;
        float o4[4];
        if (is_quant_type(j->type)) {
            for (; b + 4 <= j->n_tok; b += 4) {
                vec_dot_x4(j->type, j->cols, w, j->xq + b * j->xq_stride, j->xq_stride, o4);
                for (int t = 0; t < 4; t++) j->y[(b + t) * j->y_stride + r] = o4[t];
            }
        } else if (j->type == GGML_TYPE_F32 && j->cols % 8 == 0) {
            for (; b + 4 <= j->n_tok; b += 4) {
                vec_dot_f32_x4(j->cols, (const float *)w, j->xf + b * j->xf_stride, j->xf_stride, o4);
                for (int t = 0; t < 4; t++) j->y[(b + t) * j->y_stride + r] = o4[t];
            }
        }
        for (; b < j->n_tok; b++) {
            j->y[b * j->y_stride + r] = j->type == GGML_TYPE_F32
                ? vec_dot_f32(j->cols, (const float *)w, j->xf + b * j->xf_stride)
                : vec_dot_q(j->type, j->cols, w, j->xq + b * j->xq_stride);
        }
    }
}

void matmul_jobs(const mm_job *jobs, int n_jobs) {
    static mm_task *tasks = NULL;
    static int cap = 0;
    /* righe per compito: MM_CHUNK; solo se il lavoro totale e' poco (es. il
       router da solo, 256 righe) i compiti si fanno piu' piccoli, cosi' tutti
       i thread hanno qualcosa da fare */
    const int nth = omp_get_max_threads();
    long total = 0;
    for (int k = 0; k < n_jobs; k++) total += jobs[k].rows;
    int c = MM_CHUNK;
    if (total / MM_CHUNK < 2 * nth) {
        c = (int)(total / (4 * nth));
        if (c < 4) c = 4;
        if (c > MM_CHUNK) c = MM_CHUNK;
    }
    int n = 0;
    for (int k = 0; k < n_jobs; k++) n += (jobs[k].rows + c - 1) / c;
    if (n > cap) { free(tasks); cap = n * 2; tasks = (mm_task *)malloc(sizeof(mm_task) * (size_t)cap); }
    n = 0;
    for (int k = 0; k < n_jobs; k++) {
        for (int r = 0; r < jobs[k].rows; r += c) {
            tasks[n].job = k;
            tasks[n].r0 = r;
            tasks[n].r1 = r + c < jobs[k].rows ? r + c : jobs[k].rows;
            n++;
        }
    }
    int t;
    #pragma omp parallel for schedule(dynamic, 1)
    for (t = 0; t < n; t++) run_task(&jobs[tasks[t].job], tasks[t].r0, tasks[t].r1);
}

void matvec(uint32_t type, const void *W, size_t row_bytes, int64_t rows, int64_t cols,
            const float *x, float *y) {
    const uint8_t *w = (const uint8_t *)W;
    const int nrows = (int)rows;
    int r;
    if (type == GGML_TYPE_F32) {
        #pragma omp parallel for schedule(static)
        for (r = 0; r < nrows; r++)
            y[r] = vec_dot_f32(cols, (const float *)(w + (size_t)r * row_bytes), x);
        return;
    }
    block_q8_K *xq = (block_q8_K *)l2e_alloc(sizeof(block_q8_K) * (size_t)(cols / QK_K));
    quantize_row_q8_K(x, xq, cols);
    matvec_q8(type, W, row_bytes, rows, cols, xq, y);
    l2e_free(xq);
}
