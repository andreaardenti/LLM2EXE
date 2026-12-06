#pragma once
#include <stdint.h>
#include <stddef.h>

/*
 * Formati di quantizzazione "K" di ggml. Ogni super-blocco contiene QK_K = 256 pesi.
 *
 * Q4_K (4,5 bit/peso): 8 sotto-blocchi da 32 pesi.
 *     peso = d * scala[s] * q - dmin * min[s],  q in 0..15, scala/min a 6 bit
 * Q6_K (6,56 bit/peso): 16 sotto-blocchi da 16 pesi.
 *     peso = d * scala[s] * q,                  q in -32..31, scala int8
 * Q8_K: formato delle ATTIVAZIONI (non dei pesi). Il vettore di ingresso viene
 *     quantizzato a 8 bit una volta, poi i prodotti scalari si fanno in interi:
 *     e' molto piu' veloce che dequantizzare i pesi in float.
 */
#define QK_K 256

typedef struct {
    uint16_t d;            /* fp16: scala delle scale */
    uint16_t dmin;         /* fp16: scala dei minimi */
    uint8_t  scales[12];   /* 8 scale + 8 minimi a 6 bit, impacchettati */
    uint8_t  qs[QK_K / 2]; /* 256 valori a 4 bit */
} block_q4_K;

typedef struct {
    uint8_t  ql[QK_K / 2]; /* 4 bit bassi */
    uint8_t  qh[QK_K / 4]; /* 2 bit alti */
    int8_t   scales[QK_K / 16];
    uint16_t d;            /* fp16 */
} block_q6_K;

/* Q5_K (5,5 bit/peso): come Q4_K ma con un quinto bit per peso in qh.
 *     peso = d * scala[s] * q - dmin * min[s],  q in 0..31 */
typedef struct {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qh[QK_K / 8]; /* bit alto: bit 2j per i nibble bassi del gruppo j, 2j+1 per gli alti */
    uint8_t  qs[QK_K / 2];
} block_q5_K;

/* Q8_0 (8,5 bit/peso): blocchi da 32 pesi int8 con una scala fp16. */
#define QK8_0 32
typedef struct {
    uint16_t d;
    int8_t   qs[QK8_0];
} block_q8_0;

typedef struct {
    float    d;
    int8_t   qs[QK_K];
    int16_t  bsums[QK_K / 16]; /* somme di gruppi da 16: servono per i minimi */
} block_q8_K;

_Static_assert(sizeof(block_q4_K) == 144, "block_q4_K");
_Static_assert(sizeof(block_q6_K) == 210, "block_q6_K");
_Static_assert(sizeof(block_q5_K) == 176, "block_q5_K");
_Static_assert(sizeof(block_q8_0) == 34,  "block_q8_0");
_Static_assert(sizeof(block_q8_K) == 292, "block_q8_K");

/* Dequantizzazione di una riga di k elementi in float (k multiplo del blocco). */
void dequantize_row_q4_K(const block_q4_K *x, float *y, int64_t k);
void dequantize_row_q6_K(const block_q6_K *x, float *y, int64_t k);
void dequantize_row_q8_K(const block_q8_K *x, float *y, int64_t k);
void dequantize_row_q5_K(const block_q5_K *x, float *y, int64_t k);
void dequantize_row_q8_0(const block_q8_0 *x, float *y, int64_t k);
/* Dispatch per tipo ggml (F32, F16, BF16, Q4_K, Q5_K, Q6_K, Q8_0). 0 = ok */
int  dequantize_row(uint32_t type, const void *src, float *dst, int64_t k);

/* Quantizza un vettore di attivazioni in Q8_K (k multiplo di 256). */
void quantize_row_q8_K(const float *x, block_q8_K *y, int64_t k);

/* Prodotti scalari peso(riga) . attivazione(Q8_K), n = numero di elementi. */
float vec_dot_q4_K_q8_K_ref (int64_t n, const block_q4_K *x, const block_q8_K *y);
float vec_dot_q6_K_q8_K_ref (int64_t n, const block_q6_K *x, const block_q8_K *y);
float vec_dot_q4_K_q8_K_avx2(int64_t n, const block_q4_K *x, const block_q8_K *y);
float vec_dot_q6_K_q8_K_avx2(int64_t n, const block_q6_K *x, const block_q8_K *y);
float vec_dot_q5_K_q8_K_ref (int64_t n, const block_q5_K *x, const block_q8_K *y);
float vec_dot_q8_0_q8_K_ref (int64_t n, const block_q8_0 *x, const block_q8_K *y);
float vec_dot_q5_K_q8_K_avx2(int64_t n, const block_q5_K *x, const block_q8_K *y);
float vec_dot_q8_0_q8_K_avx2(int64_t n, const block_q8_0 *x, const block_q8_K *y);
/* una riga per 4 vettori di attivazioni, y[t] = y0 + t*ystride (blocchi Q8_K) */
void  vec_dot_x4(uint32_t type, int64_t n, const void *x, const block_q8_K *y0, size_t ystride, float *out);
float vec_dot_f32(int64_t n, const float *x, const float *y);

/*
 * Prodotto matrice-vettore: y[r] = W[r,:] . x  per r in [0, rows).
 * W e' nel formato del file (Q4_K, Q6_K, F32), una riga ogni row_bytes byte.
 * x e' in float: viene quantizzato in Q8_K internamente se serve.
 * Parallelizzato sulle righe con OpenMP.
 */
void matvec(uint32_t type, const void *W, size_t row_bytes, int64_t rows, int64_t cols,
            const float *x, float *y);

/* Variante con x gia' quantizzato (per riusarlo su piu' matrici). */
void matvec_q8(uint32_t type, const void *W, size_t row_bytes, int64_t rows, int64_t cols,
               const block_q8_K *xq, float *y);

/*
 * Lavoro di moltiplicazione per piu' token: per ogni riga r della matrice e
 * ogni token b:  y[b * y_stride + r] = W[r,:] . x_b
 * x_b e' xq + b * xq_stride (blocchi Q8_K) per pesi quantizzati, oppure
 * xf + b * xf_stride (float) per pesi F32.
 * Ogni riga dei pesi viene letta una volta e usata per tutti i token.
 */
typedef struct {
    uint32_t          type;
    const uint8_t    *W;
    size_t            row_bytes;
    int               rows, cols;
    int               n_tok;
    const block_q8_K *xq;  size_t xq_stride;
    const float      *xf;  size_t xf_stride;
    float            *y;   size_t y_stride;
} mm_job;

/* Esegue tutti i lavori in un'unica regione parallela. */
void matmul_jobs(const mm_job *jobs, int n_jobs);

/* 1 se L2E_AVX512=1 e la CPU supporta AVX-512 BW/VL + VNNI (default: spento, AVX2 e' piu' veloce su Zen 4). */
int quant_have_avx512(void);

/* kernel AVX-512 (quant_avx512.c): una riga per nt <= 4 vettori di attivazioni */
void dot_q4_K_xN_avx512(int64_t n, const block_q4_K *x, const block_q8_K *y0, size_t ystride, int nt, float *out);
void dot_q6_K_xN_avx512(int64_t n, const block_q6_K *x, const block_q8_K *y0, size_t ystride, int nt, float *out);
