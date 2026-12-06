/*
 * l2e_bench <file.gguf> [thread...]
 *
 * 1. Banda di lettura della RAM (limite fisico per la generazione su CPU).
 * 2. Pre-caricamento del modello in RAM tramite mmap (velocita' disco -> RAM).
 * 3. "Token simulato": esegue tutti i prodotti matrice-vettore che servono per
 *    generare un token (parti fisse di tutti i 40 layer + 8 esperti casuali per
 *    layer + matrice di output). Mancano solo i calcoli leggeri (attention,
 *    DeltaNet, norme), quindi e' un limite superiore realistico dei token/s.
 */
#include <omp.h>
#include <immintrin.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "gguf.h"
#include "quant.h"
#include "util.h"

static double ram_bandwidth(void) {
    const size_t n = (size_t)2 << 30;            /* 2 GB, molto piu' della cache L3 */
    uint8_t *buf = (uint8_t *)l2e_alloc(n);
    const int64_t nchunks = (int64_t)(n / 64);
    int64_t i;
    #pragma omp parallel for
    for (i = 0; i < (int64_t)(n / 4096); i++) memset(buf + i * 4096, (int)i, 4096);
    double best = 0;
    for (int rep = 0; rep < 5; rep++) {
        double t0 = l2e_time();
        __m256i total = _mm256_setzero_si256();
        #pragma omp parallel
        {
            __m256i acc = _mm256_setzero_si256();
            int64_t j;
            #pragma omp for
            for (j = 0; j < nchunks; j++) {
                const __m256i *p = (const __m256i *)(buf + j * 64);
                acc = _mm256_xor_si256(acc, _mm256_xor_si256(_mm256_load_si256(p), _mm256_load_si256(p + 1)));
            }
            #pragma omp critical
            total = _mm256_xor_si256(total, acc);
        }
        double dt = l2e_time() - t0;
        volatile int sink = _mm256_extract_epi32(total, 0); (void)sink;
        double gbs = n / dt / 1e9;
        if (gbs > best) best = gbs;
    }
    l2e_free(buf);
    return best;
}

/* tocca una pagina ogni 4 KB di tutti i tensori: li porta dal disco alla RAM */
static void prefault(const gguf_file *f) {
    const int64_t pages = (int64_t)((f->size - f->data_offset) / 4096);
    const volatile uint8_t *base = f->base + f->data_offset;
    double t0 = l2e_time();
    uint64_t sum = 0;
    int64_t i;
    #pragma omp parallel for reduction(+:sum) schedule(dynamic, 4096)
    for (i = 0; i < pages; i++) sum += base[i * 4096];
    double dt = l2e_time() - t0;
    printf("  modello caricato in RAM: %.2f GB in %.1f s (%.2f GB/s)%s\n",
           (f->size - f->data_offset) / 1e9, dt, (f->size - f->data_offset) / dt / 1e9,
           dt < 3 ? "  [era gia' nella cache di Windows]" : "");
    (void)sum;
}

typedef struct { const gguf_tensor *t; int is_expert; } wt;

static int is_matrix(const gguf_tensor *t) {
    return t->n_dims >= 2 && t->ne[1] > 1 &&
           (t->type == GGML_TYPE_Q4_K || t->type == GGML_TYPE_Q6_K || t->type == GGML_TYPE_F32);
}

int main(int argc, char **argv) {
    l2e_require_cpu();
    if (argc < 2) { fprintf(stderr, "uso: %s <file.gguf> [thread...]\n", argv[0]); return 1; }
    gguf_file f;
    if (gguf_open(&f, argv[1])) return 1;

    const int n_layer  = (int)gguf_get_int(&f, "qwen35moe.block_count", 40);
    const int n_expert = (int)gguf_get_int(&f, "qwen35moe.expert_count", 256);
    const int n_used   = (int)gguf_get_int(&f, "qwen35moe.expert_used_count", 8);

    printf("Banda di lettura RAM (%d thread): ", omp_get_max_threads());
    fflush(stdout);
    double bw = ram_bandwidth();
    printf("%.1f GB/s\n\n", bw);

    printf("Pre-caricamento:\n");
    prefault(&f);

    /* raccoglie le matrici da usare per un token */
    wt *list = (wt *)calloc((size_t)f.n_tensors, sizeof(wt));
    int nlist = 0;
    uint64_t max_cols = 0, max_rows = 0;
    for (uint64_t i = 0; i < f.n_tensors; i++) {
        const gguf_tensor *t = &f.tensors[i];
        if (!is_matrix(t) || strcmp(t->name, "token_embd.weight") == 0) continue;
        list[nlist].t = t;
        list[nlist].is_expert = strstr(t->name, "_exps.") != NULL;
        nlist++;
        if (t->ne[0] > max_cols) max_cols = t->ne[0];
        if (t->ne[1] > max_rows) max_rows = t->ne[1];
    }
    float *x = (float *)l2e_alloc(sizeof(float) * max_cols);
    float *y = (float *)l2e_alloc(sizeof(float) * max_rows);
    block_q8_K *xq = (block_q8_K *)l2e_alloc(sizeof(block_q8_K) * (max_cols / QK_K));
    uint64_t s = 42;
    for (uint64_t i = 0; i < max_cols; i++) x[i] = l2e_rand_f32(&s);

    int threads[8], nthreads = 0;
    for (int a = 2; a < argc && nthreads < 8; a++) threads[nthreads++] = atoi(argv[a]);
    if (!nthreads) { threads[0] = 8; threads[1] = 16; nthreads = 2; }

    printf("\nToken simulato (%d layer, %d esperti su %d per layer):\n", n_layer, n_used, n_expert);
    for (int ti = 0; ti < nthreads; ti++) {
        omp_set_num_threads(threads[ti]);
        double best = 1e9, bytes = 0;
        for (int rep = 0; rep < 6; rep++) {
            bytes = 0;
            double t0 = l2e_time();
            for (int k = 0; k < nlist; k++) {
                const gguf_tensor *t = list[k].t;
                const int64_t cols = (int64_t)t->ne[0], rows = (int64_t)t->ne[1];
                if (t->type != GGML_TYPE_F32) quantize_row_q8_K(x, xq, cols);
                if (!list[k].is_expert) {
                    if (t->type == GGML_TYPE_F32) matvec(t->type, t->data, t->row_bytes, rows, cols, x, y);
                    else matvec_q8(t->type, t->data, t->row_bytes, rows, cols, xq, y);
                    bytes += (double)t->nbytes;
                } else {
                    const size_t expert_bytes = t->row_bytes * (size_t)rows;
                    for (int e = 0; e < n_used; e++) {
                        const int ex = (int)(l2e_rand_u64(&s) % (uint64_t)n_expert);
                        matvec_q8(t->type, t->data + (size_t)ex * expert_bytes, t->row_bytes, rows, cols, xq, y);
                        bytes += (double)expert_bytes;
                    }
                }
            }
            double dt = l2e_time() - t0;
            if (rep > 0 && dt < best) best = dt;   /* la prima ripetizione fa da riscaldamento */
        }
        printf("  %2d thread: %6.1f ms/token  ->  %5.1f token/s  (%.2f GB letti, %.1f GB/s = %.0f%% della banda RAM)\n",
               threads[ti], best * 1e3, 1.0 / best, bytes / 1e9, bytes / best / 1e9, 100.0 * bytes / best / 1e9 / bw);
    }

    l2e_free(x); l2e_free(y); l2e_free(xq); free(list);
    gguf_close(&f);
    return 0;
}
