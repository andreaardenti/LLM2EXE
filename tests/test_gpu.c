/*
 * test_gpu [--device N]
 *
 * 1. Dequantizzazione GPU (Q4_K, Q5_K, Q6_K, Q8_0) contro quella della CPU
 *    (src/quant.c): deve essere identica bit per bit.
 * 2. Prodotto GPU (pesi quantizzati x float) contro un riferimento in double
 *    sui pesi dequantizzati.
 * 3. Matrice x vettore (generazione) contro lo stesso riferimento.
 * 4. Prodotto int8: attivazioni quantizzate sulla GPU, poi il prodotto contro
 *    un riferimento in double sulle stesse attivazioni quantizzate (deve
 *    essere esatto a meno degli arrotondamenti float) e contro X originale.
 * 5. Velocita' sulle dimensioni del 397B, e un layer MoE intero (512 esperti)
 *    per un blocco di prompt.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "gguf.h"
#include "gpu.h"
#include "quant.h"
#include "util.h"

static int failures = 0;
static uint64_t S = 0x9E3779B97F4A7C15ull;

/* pesi casuali ma con scale realistiche */
static void random_weights(uint32_t type, uint8_t *w, size_t rows, size_t row_bytes) {
    const size_t n = rows * row_bytes;
    for (size_t i = 0; i < n; i++) w[i] = (uint8_t)l2e_rand_u64(&S);
    const size_t bs = (size_t)ggml_type_size(type), nb = n / bs;
    for (size_t i = 0; i < nb; i++) {
        uint8_t *b = w + i * bs;
        const uint16_t d = fp32_to_fp16(0.0005f + 0.002f * fabsf(l2e_rand_f32(&S)));
        const uint16_t m = fp32_to_fp16(0.0005f + 0.002f * fabsf(l2e_rand_f32(&S)));
        switch (type) {
        case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: memcpy(b, &d, 2); memcpy(b + 2, &m, 2); break;
        case GGML_TYPE_Q6_K: memcpy(b + 208, &d, 2); break;
        case GGML_TYPE_Q8_0: memcpy(b, &d, 2); break;
        }
    }
}

/* carica dati sulla GPU passando da un buffer visibile dalla CPU */
static gpu_buf *upload(const void *p, size_t n) {
    gpu_buf *h = gpu_alloc(n, 1), *d = gpu_alloc(n, 0);
    if (!h || !d) exit(1);
    memcpy(gpu_map(h), p, n);
    gpu_begin(); gpu_copy(d, 0, h, 0, n); gpu_end();
    gpu_free(h);
    return d;
}

static void download(gpu_buf *d, void *p, size_t n) {
    gpu_buf *h = gpu_alloc(n, 1);
    gpu_begin(); gpu_copy(h, 0, d, 0, n); gpu_end();
    memcpy(p, gpu_map(h), n);
    gpu_free(h);
}

static const uint32_t TYPES[4] = { GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0 };

static void test_dequant(void) {
    printf("1) Dequantizzazione GPU contro CPU (256 righe x 4096)\n");
    const int rows = 256, cols = 4096;
    for (int k = 0; k < 4; k++) {
        const uint32_t t = TYPES[k];
        const size_t rb = ggml_row_size(t, cols);
        uint8_t *w = malloc(rows * rb);
        random_weights(t, w, rows, rb);
        float *ref = malloc(sizeof(float) * rows * cols), *got = malloc(sizeof(float) * rows * cols);
        for (int r = 0; r < rows; r++) dequantize_row(t, w + r * rb, ref + (size_t)r * cols, cols);
        gpu_buf *dw = upload(w, rows * rb), *dy = gpu_alloc(sizeof(float) * rows * cols, 0);
        gpu_begin(); gpu_dequant(t, dw, 0, rb, rows, cols, dy, 0); gpu_end();
        download(dy, got, sizeof(float) * rows * cols);
        size_t diff = 0;
        for (size_t i = 0; i < (size_t)rows * cols; i++) diff += memcmp(&ref[i], &got[i], 4) != 0;
        if (diff) failures++;
        printf("  [%s] %-5s valori diversi: %zu su %d\n", diff ? "FAIL" : " OK ", ggml_type_name(t), diff, rows * cols);
        gpu_free(dw); gpu_free(dy); free(w); free(ref); free(got);
    }
}

static void test_matmul(void) {
    printf("\n2) Prodotto GPU contro riferimento in double\n");
    const int M = 200, K = 4096;
    const int Ns[] = { 1, 5, 64, 130 };
    for (int k = 0; k < 4; k++) {
        const uint32_t t = TYPES[k];
        const size_t rb = ggml_row_size(t, K);
        uint8_t *w = malloc(M * rb);
        random_weights(t, w, M, rb);
        float *wf = malloc(sizeof(float) * M * K);
        for (int r = 0; r < M; r++) dequantize_row(t, w + r * rb, wf + (size_t)r * K, K);
        gpu_buf *dw = upload(w, M * rb);
        for (int q = 0; q < 4; q++) {
            const int N = Ns[q];
            float *x = malloc(sizeof(float) * N * K), *y = malloc(sizeof(float) * N * M);
            for (int i = 0; i < N * K; i++) x[i] = l2e_rand_f32(&S);
            gpu_buf *dx = upload(x, sizeof(float) * N * K), *dy = gpu_alloc(sizeof(float) * N * M, 0);
            gpu_begin(); gpu_matmul(t, dw, 0, rb, M, K, dx, 0, K, N, dy, 0, M); gpu_end();
            download(dy, y, sizeof(float) * N * M);
            double num = 0, den = 0;
            for (int n = 0; n < N; n++)
                for (int m = 0; m < M; m++) {
                    double s = 0;
                    for (int i = 0; i < K; i++) s += (double)wf[(size_t)m * K + i] * x[(size_t)n * K + i];
                    num += (y[n * M + m] - s) * (y[n * M + m] - s);
                    den += s * s;
                }
            const double rel = sqrt(num / den);
            const int ok = rel < 1e-5;
            if (!ok) failures++;
            printf("  [%s] %-5s %4d x %d, %3d token: errore relativo RMS %.2e\n", ok ? " OK " : "FAIL", ggml_type_name(t), M, K, N, rel);
            gpu_free(dx); gpu_free(dy); free(x); free(y);
        }
        gpu_free(dw); free(w); free(wf);
    }
}

/* errore relativo RMS di y[N][M] contro W (float, M x K) per X (N x K) */
static double rel_err(const float *wf, const float *x, const float *y, int M, int K, int N) {
    double num = 0, den = 0;
    for (int n = 0; n < N; n++)
        for (int m = 0; m < M; m++) {
            double s = 0;
            for (int i = 0; i < K; i++) s += (double)wf[(size_t)m * K + i] * x[(size_t)n * K + i];
            num += (y[n * M + m] - s) * (y[n * M + m] - s);
            den += s * s;
        }
    return sqrt(num / den);
}

static void test_matvec(void) {
    printf("\n3) Matrice x vettore GPU contro riferimento in double\n");
    const int M = 300, K = 4096;
    for (int k = 0; k < 4; k++) {
        const uint32_t t = TYPES[k];
        const size_t rb = ggml_row_size(t, K);
        uint8_t *w = malloc(M * rb);
        random_weights(t, w, M, rb);
        float *wf = malloc(sizeof(float) * M * K);
        for (int r = 0; r < M; r++) dequantize_row(t, w + r * rb, wf + (size_t)r * K, K);
        gpu_buf *dw = upload(w, M * rb);
        for (int N = 1; N <= 4; N += 3) {
            float *x = malloc(sizeof(float) * N * K), *y = malloc(sizeof(float) * N * M);
            for (int i = 0; i < N * K; i++) x[i] = l2e_rand_f32(&S);
            gpu_buf *dx = upload(x, sizeof(float) * N * K), *dy = gpu_alloc(sizeof(float) * N * M, 0);
            gpu_begin(); gpu_matvec(t, dw, 0, rb, M, K, dx, 0, K, N, dy, 0, M); gpu_end();
            download(dy, y, sizeof(float) * N * M);
            const double rel = rel_err(wf, x, y, M, K, N);
            const int ok = rel < 1e-5;
            if (!ok) failures++;
            printf("  [%s] %-5s %4d x %d, %d token: errore relativo RMS %.2e\n", ok ? " OK " : "FAIL", ggml_type_name(t), M, K, N, rel);
            gpu_free(dx); gpu_free(dy); free(x); free(y);
        }
        gpu_free(dw); free(w); free(wf);
    }
}

static void test_mmq(void) {
    printf("\n4) Prodotto int8 contro riferimento in double\n");
    const int M = 200, K = 4096;
    const int Ns[] = { 1, 5, 20, 64, 130 };
    for (int k = 0; k < 4; k++) {
        const uint32_t t = TYPES[k];
        const size_t rb = ggml_row_size(t, K);
        uint8_t *w = malloc(M * rb);
        random_weights(t, w, M, rb);
        float *wf = malloc(sizeof(float) * M * K);
        for (int r = 0; r < M; r++) dequantize_row(t, w + r * rb, wf + (size_t)r * K, K);
        gpu_buf *dw = upload(w, M * rb);
        for (int q = 0; q < 5; q++) {
            const int N = Ns[q], T0 = 3;   /* i primi T0 token di xq non si usano */
            const int NT = N + T0;
            float *x = malloc(sizeof(float) * NT * K), *xr = malloc(sizeof(float) * N * K), *y = malloc(sizeof(float) * N * M);
            for (int i = 0; i < NT * K; i++) x[i] = l2e_rand_f32(&S);
            int8_t *xq = malloc((size_t)NT * K);
            float *xd = malloc(sizeof(float) * 2 * NT * K / 32);
            gpu_buf *dx = upload(x, sizeof(float) * NT * K), *dy = gpu_alloc(sizeof(float) * N * M, 0);
            gpu_buf *dq = gpu_alloc((size_t)NT * K, 0), *dd = gpu_alloc(sizeof(float) * 2 * NT * K / 32, 0);
            gpu_begin();
            gpu_quantize_x(dx, 0, K, K, NT, dq, dd);
            gpu_matmul_q8(t, dw, 0, rb, M, K, dq, dd, T0, N, dy, 0, M);
            gpu_end();
            download(dy, y, sizeof(float) * N * M);
            download(dq, xq, (size_t)NT * K);
            download(dd, xd, sizeof(float) * 2 * NT * K / 32);
            /* attivazioni come le vede la GPU: d * q */
            double qn = 0, qd = 0;
            for (int i = 0; i < N * K; i++) {
                const int j = T0 * K + i;
                xr[i] = xd[2 * (j / 32)] * xq[j];
                qn += (double)(xr[i] - x[j]) * (xr[i] - x[j]);
                qd += (double)x[j] * x[j];
            }
            const double rel = rel_err(wf, xr, y, M, K, N), relx = rel_err(wf, x + T0 * K, y, M, K, N);
            const int ok = rel < 1e-5 && relx < 2e-2 && sqrt(qn / qd) < 1e-2;
            if (!ok) failures++;
            printf("  [%s] %-5s %4d x %d, %3d token: errore %.2e (su X quantizzata), %.2e (su X originale)\n",
                   ok ? " OK " : "FAIL", ggml_type_name(t), M, K, N, rel, relx);
            gpu_free(dx); gpu_free(dy); gpu_free(dq); gpu_free(dd);
            free(x); free(xr); free(y); free(xq); free(xd);
        }
        gpu_free(dw); free(w); free(wf);
    }
}

static void bench(void) {
    const int int8 = gpu_get_info()->int_dot;
    printf("\n5) Velocita': fp32 = dequantizzazione al volo in float, int8 = prodotto int8, mv = matrice x vettore\n");
    struct { const char *name; int M, K; uint32_t t; } sh[] = {
        { "esperto gate/up 1024x4096 Q4_K", 1024, 4096, GGML_TYPE_Q4_K },
        { "esperto down    4096x1024 Q5_K", 4096, 1024, GGML_TYPE_Q5_K },
        { "DeltaNet qkv   12288x4096 Q8_0", 12288, 4096, GGML_TYPE_Q8_0 },
        { "DeltaNet out    4096x8192 Q8_0", 4096, 8192, GGML_TYPE_Q8_0 },
        { "output (vocab) 16384x4096 Q6_K", 16384, 4096, GGML_TYPE_Q6_K },
    };
    const int Ns[] = { 1, 40, 512, 2048 };
    const int maxN = 2048, maxK = 8192, maxM = 16384;
    float *x = malloc(sizeof(float) * (size_t)maxN * maxK);
    for (size_t i = 0; i < (size_t)maxN * maxK; i++) x[i] = l2e_rand_f32(&S);
    gpu_buf *dx = upload(x, sizeof(float) * (size_t)maxN * maxK);
    gpu_buf *dy = gpu_alloc(sizeof(float) * (size_t)maxN * maxM, 0);
    gpu_buf *dq = gpu_alloc((size_t)maxN * maxK, 0), *dd = gpu_alloc(sizeof(float) * 2 * (size_t)maxN * maxK / 32, 0);
    free(x);
    for (int s = 0; s < (int)(sizeof(sh) / sizeof(sh[0])); s++) {
        const size_t rb = ggml_row_size(sh[s].t, sh[s].K);
        uint8_t *w = malloc(sh[s].M * rb);
        random_weights(sh[s].t, w, sh[s].M, rb);
        gpu_buf *dw = upload(w, sh[s].M * rb);
        free(w);
        const int M = sh[s].M, K = sh[s].K;
        const uint32_t ty = sh[s].t;
        for (int N = 1; N <= 4; N *= 4) {
            const int R = 50;
            gpu_begin(); gpu_matvec(ty, dw, 0, rb, M, K, dx, 0, K, N, dy, 0, M); gpu_end();
            gpu_begin();
            for (int r = 0; r < R; r++) gpu_matvec(ty, dw, 0, rb, M, K, dx, 0, K, N, dy, 0, M);
            const double t = gpu_end_timed() / R;
            printf("  %-32s %5d token mv   %9.3f ms %6.1f GB/s\n", sh[s].name, N, t * 1e3, M * rb / t / 1e9);
        }
        for (int q = 0; q < 4; q++) {
            const int N = Ns[q], R = N >= 512 ? 3 : 20;
            gpu_begin(); gpu_matmul(ty, dw, 0, rb, M, K, dx, 0, K, N, dy, 0, M); gpu_end();
            gpu_begin();
            for (int r = 0; r < R; r++) gpu_matmul(ty, dw, 0, rb, M, K, dx, 0, K, N, dy, 0, M);
            const double t = gpu_end_timed() / R;
            printf("  %-32s %5d token fp32 %9.3f ms %5.2f TFLOPS\n", sh[s].name, N, t * 1e3, 2.0 * M * K * N / t / 1e12);
            if (!int8) continue;
            gpu_begin(); gpu_quantize_x(dx, 0, K, K, N, dq, dd); gpu_end();
            gpu_begin();
            for (int r = 0; r < R; r++) gpu_matmul_q8(ty, dw, 0, rb, M, K, dq, dd, 0, N, dy, 0, M);
            const double t8 = gpu_end_timed() / R;
            printf("  %-32s %5d token int8 %9.3f ms %5.2f TOPS\n", sh[s].name, N, t8 * 1e3, 2.0 * M * K * N / t8 / 1e12);
        }
        gpu_free(dw);
    }

    printf("\n6) Un layer MoE del 397B (512 esperti: gate/up Q4_K, down Q5_K) per un blocco di prompt\n");
    const int NE = 8;
    const size_t gb = ggml_row_size(GGML_TYPE_Q4_K, 4096) * 1024, db = ggml_row_size(GGML_TYPE_Q5_K, 1024) * 4096;
    uint8_t *w = malloc((2 * gb + db) * NE);
    for (int e = 0; e < NE; e++) {
        uint8_t *p = w + e * (2 * gb + db);
        random_weights(GGML_TYPE_Q4_K, p, 2048, gb / 1024);
        random_weights(GGML_TYPE_Q5_K, p + 2 * gb, 4096, db / 4096);
    }
    gpu_buf *dw = upload(w, (2 * gb + db) * NE);
    free(w);
    for (int B = 512; B <= 4096; B *= 2) {
        const int Ne = B * 10 / 512;
        gpu_begin();
        for (int e = 0; e < 512; e++) {
            const size_t o = (size_t)(e % NE) * (2 * gb + db);
            gpu_matmul(GGML_TYPE_Q4_K, dw, o,          gb / 1024, 1024, 4096, dx, 0, 4096, Ne, dy, 0, 1024);
            gpu_matmul(GGML_TYPE_Q4_K, dw, o + gb,     gb / 1024, 1024, 4096, dx, 0, 4096, Ne, dy, (size_t)Ne * 1024, 1024);
            gpu_matmul(GGML_TYPE_Q5_K, dw, o + 2 * gb, db / 4096, 4096, 1024, dx, 0, 1024, Ne, dy, 0, 4096);
        }
        const double t = gpu_end_timed();
        double t8 = 0, tp = 0;
        if (int8) {
            /* come nel motore: ingresso quantizzato una volta; tutti i gate/up insieme
               (senza barriere tra un esperto e l'altro), poi tutti i down */
            gpu_buf *dh = gpu_alloc(sizeof(float) * (size_t)512 * Ne * 2048, 0);
            gpu_buf *hq = gpu_alloc((size_t)512 * Ne * 1024, 0), *hd = gpu_alloc(sizeof(float) * 2 * (size_t)512 * Ne * 1024 / 32, 0);
            for (int par = 0; par < 2; par++) {
                gpu_begin();
                gpu_quantize_x(dx, 0, 4096, 4096, B, dq, dd);
                gpu_set_auto_barrier(!par);
                for (int e = 0; e < 512; e++) {
                    const size_t o = (size_t)(e % NE) * (2 * gb + db), h = (size_t)e * Ne * 2048;
                    gpu_matmul_q8(GGML_TYPE_Q4_K, dw, o,      gb / 1024, 1024, 4096, dq, dd, 0, Ne, dh, h, 2048);
                    gpu_matmul_q8(GGML_TYPE_Q4_K, dw, o + gb, gb / 1024, 1024, 4096, dq, dd, 0, Ne, dh, h + 1024, 2048);
                }
                gpu_barrier();
                gpu_set_auto_barrier(1);
                gpu_quantize_x(dh, 0, 2048, 1024, 512 * Ne, hq, hd);
                gpu_set_auto_barrier(!par);
                for (int e = 0; e < 512; e++) {
                    const size_t o = (size_t)(e % NE) * (2 * gb + db);
                    gpu_matmul_q8(GGML_TYPE_Q5_K, dw, o + 2 * gb, db / 4096, 4096, 1024, hq, hd, e * Ne, Ne, dy, 0, 4096);
                }
                if (par) tp = gpu_end_timed(); else t8 = gpu_end_timed();
            }
            gpu_free(dh); gpu_free(hq); gpu_free(hd);
        }
        printf("  blocco %4d token (%3d per esperto): fp32 %7.1f ms, int8 %7.1f ms, int8 senza barriere %7.1f ms per layer\n", B, Ne, t * 1e3, t8 * 1e3, tp * 1e3);
    }
    gpu_free(dw); gpu_free(dx); gpu_free(dy); gpu_free(dq); gpu_free(dd);
}

int main(int argc, char **argv) {
    l2e_require_cpu();
    int device = -1;
    for (int i = 1; i < argc; i++)
        if (!strcmp(argv[i], "--device") && i + 1 < argc) device = atoi(argv[++i]);
    fprintf(stderr, "GPU Vulkan disponibili:\n");
    gpu_list();
    if (gpu_init(device)) return 1;
    const gpu_info *gi = gpu_get_info();
    printf("Uso: %s (%s, %.1f GB, subgroup %u, int8 %s)\n\n", gi->name, gi->discrete ? "dedicata" : "integrata",
           gi->vram / 1073741824.0, gi->subgroup, gi->int_dot ? "si'" : "no");
    test_dequant();
    test_matmul();
    test_matvec();
    if (gi->int_dot) test_mmq();
    else printf("\n4) Prodotto int8: non supportato da questa GPU\n");
    bench();
    gpu_shutdown();
    printf("\n%s (%d errori)\n", failures ? "TEST FALLITI" : "TUTTI I TEST OK", failures);
    return failures != 0;
}
