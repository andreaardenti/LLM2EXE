/*
 * l2e_inspect <file.gguf>
 * Stampa metadati e tensori, e divide i byte del modello in "parti fisse"
 * (lette per ogni token) e "esperti" (di cui serve solo una piccola parte).
 */
#include <stdio.h>
#include <string.h>
#include "gguf.h"
#include "util.h"

int main(int argc, char **argv) {
    l2e_require_cpu();
    if (argc < 2) { fprintf(stderr, "uso: %s <file.gguf> [-v]\n", argv[0]); return 1; }
    int verbose = argc > 2 && strcmp(argv[2], "-v") == 0;

    gguf_file f;
    if (gguf_open(&f, argv[1])) return 1;

    printf("GGUF v%u  |  %llu metadati  |  %llu tensori  |  %.2f GB\n\n",
           f.version, f.n_kv, f.n_tensors, f.total_size / 1e9);

    for (uint64_t i = 0; i < f.n_kv; i++) {
        const gguf_kv *kv = &f.kv[i];
        if (strncmp(kv->key, "tokenizer.chat_template", 23) == 0) continue;
        printf("  %-45s ", kv->key);
        if (kv->type == GGUF_STRING)     printf("%.*s\n", (int)(kv->str_len > 80 ? 80 : kv->str_len), kv->str);
        else if (kv->type == GGUF_ARRAY) printf("[array di %llu elementi, tipo %u]\n", kv->arr_len, kv->arr_type);
        else if (kv->type == GGUF_F32 || kv->type == GGUF_F64) printf("%g\n", kv->f);
        else                             printf("%lld\n", kv->i);
    }

    int64_t n_expert = gguf_get_int(&f, "qwen35moe.expert_count", 0);
    int64_t n_used   = gguf_get_int(&f, "qwen35moe.expert_used_count", 0);
    int64_t n_layer  = gguf_get_int(&f, "qwen35moe.block_count", 0);

    double bytes_exp = 0, bytes_fixed = 0, bytes_embd = 0;
    double bytes_type[64] = {0};
    for (uint64_t i = 0; i < f.n_tensors; i++) {
        const gguf_tensor *t = &f.tensors[i];
        if (verbose)
            printf("  %-40s %-5s [%llu, %llu, %llu]  %.1f MB\n", t->name, ggml_type_name(t->type),
                   t->ne[0], t->ne[1], t->ne[2], t->nbytes / 1e6);
        if (t->type < 64) bytes_type[t->type] += (double)t->nbytes;
        if (strstr(t->name, "_exps."))                     bytes_exp   += (double)t->nbytes;
        else if (strcmp(t->name, "token_embd.weight") == 0) bytes_embd += (double)t->nbytes;
        else                                               bytes_fixed += (double)t->nbytes;
    }

    printf("\nByte per tipo:\n");
    for (int t = 0; t < 64; t++)
        if (bytes_type[t] > 0) printf("  %-5s %8.2f GB\n", ggml_type_name(t), bytes_type[t] / 1e9);

    printf("\nRipartizione:\n");
    printf("  embedding (1 riga per token)  %8.2f GB\n", bytes_embd / 1e9);
    printf("  parti fisse (sempre lette)    %8.2f GB\n", bytes_fixed / 1e9);
    printf("  esperti                       %8.2f GB\n", bytes_exp / 1e9);
    if (n_expert && n_layer) {
        double per_expert = bytes_exp / (double)(n_expert * n_layer);
        printf("  -> un esperto (gate+up+down)  %8.2f MB\n", per_expert / 1e6);
        printf("  -> esperti letti per token    %8.2f GB  (%lld su %lld per layer)\n",
               per_expert * (double)(n_used * n_layer) / 1e9, n_used, n_expert);
        printf("  -> totale letto per token     %8.2f GB\n",
               (bytes_fixed + per_expert * (double)(n_used * n_layer)) / 1e9);
    }
    gguf_close(&f);
    return 0;
}
