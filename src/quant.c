/*
 * Kernel di (de)quantizzazione e prodotti scalari per Q4_K, Q6_K, Q8_K.
 * Le versioni *_ref sono scritte per essere leggibili e servono da riferimento;
 * le versioni *_avx2 sono quelle veloci e vengono verificate contro le prime.
 */
#include <immintrin.h>
#include <math.h>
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

int dequantize_row(uint32_t type, const void *src, float *dst, int64_t k) {
    switch (type) {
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

/*
 * Idea: _mm256_maddubs_epi16 moltiplica 32 byte senza segno (pesi) per 32 byte
 * con segno (attivazioni) e somma a coppie -> 16 interi a 16 bit.
 * _mm256_madd_epi16 per la scala del sotto-blocco li porta a 8 interi a 32 bit.
 */
float vec_dot_q4_K_q8_K_avx2(int64_t n, const block_q4_K *x, const block_q8_K *y) {
    const int64_t nb = n / QK_K;
    const __m256i m4 = _mm256_set1_epi8(0xF);
    __m256 acc = _mm256_setzero_ps();
    float summs = 0;
    for (int64_t i = 0; i < nb; i++) {
        const float d    = fp16_to_fp32(x[i].d)    * y[i].d;
        const float dmin = fp16_to_fp32(x[i].dmin) * y[i].d;
        uint8_t sc[8], mn[8];
        for (int j = 0; j < 8; j++) get_scale_min_k4(j, x[i].scales, &sc[j], &mn[j]);
        int32_t sm = 0;
        for (int j = 0; j < 8; j++) sm += mn[j] * (y[i].bsums[2 * j] + y[i].bsums[2 * j + 1]);
        summs += dmin * (float)sm;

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
    return hsum_ps(acc) - summs;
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
    float corr_total = 0;
    for (int64_t i = 0; i < nb; i++) {
        const float d = fp16_to_fp32(x[i].d) * y[i].d;
        const uint8_t *ql = x[i].ql;
        const uint8_t *qh = x[i].qh;
        const int8_t  *sc = x[i].scales;
        const int8_t  *q8 = y[i].qs;

        int32_t corr = 0;
        for (int k = 0; k < 16; k++) corr += x[i].scales[k] * y[i].bsums[k];
        corr_total += d * 32.0f * (float)corr;

        __m256i sumi = _mm256_setzero_si256();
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
    return hsum_ps(acc) - corr_total;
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
    if (type == GGML_TYPE_Q4_K) {
        #pragma omp parallel for schedule(static)
        for (r = 0; r < nrows; r++)
            y[r] = vec_dot_q4_K_q8_K_avx2(cols, (const block_q4_K *)(w + (size_t)r * row_bytes), xq);
    } else if (type == GGML_TYPE_Q6_K) {
        #pragma omp parallel for schedule(static)
        for (r = 0; r < nrows; r++)
            y[r] = vec_dot_q6_K_q8_K_avx2(cols, (const block_q6_K *)(w + (size_t)r * row_bytes), xq);
    } else {
        abort(); /* tipo non gestito qui */
    }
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
