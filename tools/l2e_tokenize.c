/*
 * l2e_tokenize <file.gguf> (-p "testo" | -f file.txt) [--no-parse-special] [--decode] [--roundtrip] [--bench N]
 *
 * Stampa gli id nel formato di `llama-tokenize --ids`: [1, 2, 3]
 * --decode    stampa invece ogni token con il suo testo
 * --roundtrip verifica che decode(encode(testo)) == testo
 * --bench N ripete la tokenizzazione N volte e misura la velocita'
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "gguf.h"
#include "tokenizer.h"
#include "util.h"

static char *read_file(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *buf = (char *)malloc((size_t)n + 1);
    *len = fread(buf, 1, (size_t)n, f);
    buf[*len] = 0;
    fclose(f);
    return buf;
}

int main(int argc, char **argv) {
    l2e_require_cpu();
    if (argc < 4) {
        fprintf(stderr, "uso: %s <gguf> (-p testo | -f file) [--no-parse-special] [--decode] [--bench N]\n", argv[0]);
        return 1;
    }
    const char *text = NULL;
    char *owned = NULL;
    size_t len = 0;
    int parse_special = 1, decode = 0, bench = 0, roundtrip = 0;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "-p") && i + 1 < argc) { text = argv[++i]; len = strlen(text); }
        else if (!strcmp(argv[i], "-f") && i + 1 < argc) {
            owned = read_file(argv[++i], &len);
            if (!owned) { fprintf(stderr, "impossibile leggere %s\n", argv[i]); return 1; }
            text = owned;
        }
        else if (!strcmp(argv[i], "--no-parse-special")) parse_special = 0;
        else if (!strcmp(argv[i], "--decode")) decode = 1;
        else if (!strcmp(argv[i], "--roundtrip")) roundtrip = 1;
        else if (!strcmp(argv[i], "--bench") && i + 1 < argc) bench = atoi(argv[++i]);
    }
    if (!text) { fprintf(stderr, "manca il testo (-p o -f)\n"); return 1; }

    gguf_file f;
    if (gguf_open(&f, argv[1])) return 1;
    double t0 = l2e_time();
    tokenizer *tk = tok_load(&f);
    if (!tk) { fprintf(stderr, "tokenizer non trovato nel file\n"); return 1; }
    double t_load = l2e_time() - t0;

    int cap = (int)len + 16;
    int32_t *ids = (int32_t *)malloc(sizeof(int32_t) * (size_t)cap);
    int n = tok_encode(tk, text, len, parse_special, ids, cap);

    if (bench > 0) {
        t0 = l2e_time();
        for (int r = 0; r < bench; r++) tok_encode(tk, text, len, parse_special, ids, cap);
        double dt = (l2e_time() - t0) / bench;
        fprintf(stderr, "caricamento %.0f ms | %zu byte -> %d token in %.2f ms (%.1f MB/s)\n",
                t_load * 1e3, len, n, dt * 1e3, len / dt / 1e6);
    }

    if (roundtrip) {
        /* decodifica tutti i token e confronta con il testo originale */
        char *back = (char *)malloc(len * 2 + 64);
        size_t pos = 0;
        for (int i = 0; i < n; i++) {
            int k = tok_decode(tk, ids[i], back + pos, (int)(len * 2 + 64 - pos));
            if (k > 0) pos += (size_t)k;
        }
        int ok = pos == len && memcmp(back, text, len) == 0;
        printf("roundtrip %s (%zu byte -> %d token -> %zu byte)\n", ok ? "OK" : "FALLITO", len, n, pos);
        free(back);
        return ok ? 0 : 2;
    }
    if (decode) {
        char buf[512];
        for (int i = 0; i < n; i++) {
            int k = tok_decode(tk, ids[i], buf, (int)sizeof(buf));
            printf("%7d -> '", ids[i]);
            fwrite(buf, 1, k > 0 ? (size_t)k : 0, stdout);
            printf("'\n");
        }
    } else {
        printf("[");
        for (int i = 0; i < n; i++) printf(i ? ", %d" : "%d", ids[i]);
        printf("]\n");
    }
    free(ids);
    free(owned);
    tok_free(tk);
    gguf_close(&f);
    return 0;
}
