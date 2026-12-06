/*
 * test_kernels [file.gguf]
 *
 * 1. Blocchi casuali: il prodotto scalare AVX2 deve coincidere con quello di
 *    riferimento, ed entrambi con dequantizza-e-moltiplica in float.
 * 2. Pesi veri (se si passa il GGUF): matvec quantizzato contro matvec float
 *    sui pesi dequantizzati. Qui l'errore misura la quantizzazione Q8_K delle
 *    attivazioni, che e' lo stesso compromesso fatto da llama.cpp.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "gguf.h"
#include "quant.h"
#include "util.h"

static int failures = 0;

static void check(const char *what, double got, double ref, double tol) {
    double err = fabs(got - ref) / (fabs(ref) > 1e-6 ? fabs(ref) : 1e-6);
    int ok = err <= tol;
    if (!ok) failures++;
    printf("  [%s] %-38s got=% .6e ref=% .6e  rel.err=%.2e\n", ok ? " OK " : "FAIL", what, got, ref, err);
}

static void random_q4_K(block_q4_K *b, int nb, uint64_t *s) {
    for (int i = 0; i < nb; i++) {
        uint8_t *p = (uint8_t *)&b[i];
        for (size_t j = 0; j < sizeof(block_q4_K); j++) p[j] = (uint8_t)l2e_rand_u64(s);
        b[i].d    = fp32_to_fp16(0.001f + 0.01f * fabsf(l2e_rand_f32(s)));
        b[i].dmin = fp32_to_fp16(0.001f + 0.01f * fabsf(l2e_rand_f32(s)));
    }
}

static void random_q6_K(block_q6_K *b, int nb, uint64_t *s) {
    for (int i = 0; i < nb; i++) {
        uint8_t *p = (uint8_t *)&b[i];
        for (size_t j = 0; j < sizeof(block_q6_K); j++) p[j] = (uint8_t)l2e_rand_u64(s);
        b[i].d = fp32_to_fp16(0.0005f + 0.005f * fabsf(l2e_rand_f32(s)));
    }
}

static void random_q5_K(block_q5_K *b, int nb, uint64_t *s) {
    for (int i = 0; i < nb; i++) {
        uint8_t *p = (uint8_t *)&b[i];
        for (size_t j = 0; j < sizeof(block_q5_K); j++) p[j] = (uint8_t)l2e_rand_u64(s);
        b[i].d    = fp32_to_fp16(0.001f + 0.01f * fabsf(l2e_rand_f32(s)));
        b[i].dmin = fp32_to_fp16(0.001f + 0.01f * fabsf(l2e_rand_f32(s)));
    }
}

static void random_q8_0(block_q8_0 *b, int nb, uint64_t *s) {
    for (int i = 0; i < nb; i++) {
        for (int j = 0; j < QK8_0; j++) b[i].qs[j] = (int8_t)l2e_rand_u64(s); /* anche -128 */
        b[i].d = fp32_to_fp16(0.0005f + 0.005f * fabsf(l2e_rand_f32(s)));
    }
}

static double dot_d(const float *a, const float *b, int n) {
    double s = 0;
    for (int i = 0; i < n; i++) s += (double)a[i] * b[i];
    return s;
}

static void test_random(void) {
    enum { N = 2048, NB = N / QK_K };
    uint64_t s = 0x9E3779B97F4A7C15ull;
    block_q4_K q4[NB];
    block_q6_K q6[NB];
    block_q5_K q5[NB];
    block_q8_0 q80[N / QK8_0];
    block_q8_K q8[NB];
    static float x[N], w[N], xd[N];

    printf("Test con blocchi casuali (%d elementi, 5 ripetizioni)\n", N);
    for (int rep = 0; rep < 5; rep++) {
        for (int i = 0; i < N; i++) x[i] = l2e_rand_f32(&s) * (1 + 3 * (rep % 2));
        quantize_row_q8_K(x, q8, N);
        dequantize_row_q8_K(q8, xd, N);

        random_q4_K(q4, NB, &s);
        dequantize_row_q4_K(q4, w, N);
        double ref = dot_d(w, xd, N);
        check("Q4_K ref vs float", vec_dot_q4_K_q8_K_ref(N, q4, q8), ref, 1e-4);
        check("Q4_K avx2 vs ref", vec_dot_q4_K_q8_K_avx2(N, q4, q8), vec_dot_q4_K_q8_K_ref(N, q4, q8), 1e-4);

        random_q6_K(q6, NB, &s);
        dequantize_row_q6_K(q6, w, N);
        ref = dot_d(w, xd, N);
        check("Q6_K ref vs float", vec_dot_q6_K_q8_K_ref(N, q6, q8), ref, 1e-4);
        check("Q6_K avx2 vs ref", vec_dot_q6_K_q8_K_avx2(N, q6, q8), vec_dot_q6_K_q8_K_ref(N, q6, q8), 1e-4);

        random_q5_K(q5, NB, &s);
        dequantize_row_q5_K(q5, w, N);
        ref = dot_d(w, xd, N);
        check("Q5_K ref vs float", vec_dot_q5_K_q8_K_ref(N, q5, q8), ref, 1e-4);
        check("Q5_K avx2 vs ref", vec_dot_q5_K_q8_K_avx2(N, q5, q8), vec_dot_q5_K_q8_K_ref(N, q5, q8), 1e-4);

        random_q8_0(q80, N / QK8_0, &s);
        dequantize_row_q8_0(q80, w, N);
        ref = dot_d(w, xd, N);
        check("Q8_0 ref vs float", vec_dot_q8_0_q8_K_ref(N, q80, q8), ref, 1e-4);
        check("Q8_0 avx2 vs ref", vec_dot_q8_0_q8_K_avx2(N, q80, q8), vec_dot_q8_0_q8_K_ref(N, q80, q8), 1e-4);
    }

    /* x4: una riga per 4 vettori, contro il prodotto singolo di riferimento */
    static block_q8_K y4[4][NB];
    for (int t = 0; t < 4; t++) {
        for (int i = 0; i < N; i++) x[i] = l2e_rand_f32(&s) * (1 + t);
        quantize_row_q8_K(x, y4[t], N);
    }
    float o[4];
    vec_dot_x4(GGML_TYPE_Q4_K, N, q4, y4[0], NB, o);
    for (int t = 0; t < 4; t++) check("Q4_K x4 vs ref", o[t], vec_dot_q4_K_q8_K_ref(N, q4, y4[t]), 1e-4);
    vec_dot_x4(GGML_TYPE_Q5_K, N, q5, y4[0], NB, o);
    for (int t = 0; t < 4; t++) check("Q5_K x4 vs ref", o[t], vec_dot_q5_K_q8_K_ref(N, q5, y4[t]), 1e-4);
    vec_dot_x4(GGML_TYPE_Q6_K, N, q6, y4[0], NB, o);
    for (int t = 0; t < 4; t++) check("Q6_K x4 vs ref", o[t], vec_dot_q6_K_q8_K_ref(N, q6, y4[t]), 1e-4);
    vec_dot_x4(GGML_TYPE_Q8_0, N, q80, y4[0], NB, o);
    for (int t = 0; t < 4; t++) check("Q8_0 x4 vs ref", o[t], vec_dot_q8_0_q8_K_ref(N, q80, y4[t]), 1e-4);
}

static void test_real(const char *path) {
    gguf_file f;
    if (gguf_open(&f, path)) { failures++; return; }
    const char *names[] = {
        "blk.0.ffn_gate_exps.weight",  /* Q4_K */
        "blk.0.ffn_down_exps.weight",  /* Q6_K */
        "blk.0.attn_qkv.weight",       /* Q6_K */
        "blk.39.ffn_up_exps.weight",   /* Q6_K */
        "blk.3.attn_output.weight",    /* Q4_K (35B) / Q8_0 (397B) */
        "blk.0.ffn_gate_shexp.weight", /* Q8_0 (397B) */
        "token_embd.weight",
    };
    uint64_t s = 12345;
    printf("\nTest con pesi reali: matvec Q8_K vs float (512 righe per tensore)\n");
    for (int k = 0; k < (int)(sizeof(names) / sizeof(names[0])); k++) {
        const gguf_tensor *t = gguf_find_tensor(&f, names[k]);
        if (!t) { printf("  (manca %s)\n", names[k]); continue; }
        const int cols = (int)t->ne[0];
        const int rows = 512;
        const uint64_t r0 = (l2e_rand_u64(&s) % (t->n_rows - rows));
        float *x = l2e_alloc(sizeof(float) * cols), *w = l2e_alloc(sizeof(float) * cols);
        float *y = l2e_alloc(sizeof(float) * rows);
        for (int i = 0; i < cols; i++) x[i] = l2e_rand_f32(&s);
        matvec(t->type, t->data + r0 * t->row_bytes, t->row_bytes, rows, cols, x, y);
        double num = 0, den = 0;
        for (int r = 0; r < rows; r++) {
            dequantize_row(t->type, t->data + (r0 + r) * t->row_bytes, w, cols);
            double ref = dot_d(w, x, cols);
            num += (y[r] - ref) * (y[r] - ref);
            den += ref * ref;
        }
        double rel = sqrt(num / den);
        int ok = rel < 2e-2;
        if (!ok) failures++;
        printf("  [%s] %-30s %-5s righe %llu..  errore relativo RMS = %.2e\n", ok ? " OK " : "FAIL",
               names[k], ggml_type_name(t->type), r0, rel);
        l2e_free(x); l2e_free(w); l2e_free(y);
    }
    gguf_close(&f);
}

/* kernel AVX-512 (1 e 4 vettori) contro quelli di riferimento */
static void test_avx512(void) {
    if (!quant_have_avx512()) { printf("\n(AVX-512 spento o non disponibile: test saltato; L2E_AVX512=1 per provarlo)\n"); return; }
    enum { N = 2048, NB = N / QK_K };
    uint64_t s = 777;
    block_q4_K q4[NB];
    block_q6_K q6[NB];
    static block_q8_K q8[4][NB];
    static float x[N];
    printf("\nTest kernel AVX-512 + VNNI (1 e 4 vettori)\n");
    for (int rep = 0; rep < 3; rep++) {
        for (int t = 0; t < 4; t++) {
            for (int i = 0; i < N; i++) x[i] = l2e_rand_f32(&s) * (1 + t);
            quantize_row_q8_K(x, q8[t], N);
        }
        random_q4_K(q4, NB, &s);
        random_q6_K(q6, NB, &s);
        float o[4];
        dot_q4_K_xN_avx512(N, q4, q8[0], NB, 1, o);
        check("Q4_K avx512 x1 vs ref", o[0], vec_dot_q4_K_q8_K_ref(N, q4, q8[0]), 1e-4);
        dot_q4_K_xN_avx512(N, q4, q8[0], NB, 4, o);
        for (int t = 0; t < 4; t++) check("Q4_K avx512 x4 vs ref", o[t], vec_dot_q4_K_q8_K_ref(N, q4, q8[t]), 1e-4);
        dot_q6_K_xN_avx512(N, q6, q8[0], NB, 1, o);
        check("Q6_K avx512 x1 vs ref", o[0], vec_dot_q6_K_q8_K_ref(N, q6, q8[0]), 1e-4);
        dot_q6_K_xN_avx512(N, q6, q8[0], NB, 4, o);
        for (int t = 0; t < 4; t++) check("Q6_K avx512 x4 vs ref", o[t], vec_dot_q6_K_q8_K_ref(N, q6, q8[t]), 1e-4);
    }
}

int main(int argc, char **argv) {
    l2e_require_cpu();
    test_random();
    test_avx512();
    if (argc > 1) test_real(argv[1]);
    printf("\n%s (%d errori)\n", failures ? "TEST FALLITI" : "TUTTI I TEST OK", failures);
    return failures != 0;
}
