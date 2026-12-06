/*
 * l2e_dump <file.gguf> <tensore> <riga_iniziale> <n_righe> <out.bin>
 * Dequantizza n righe di un tensore e le scrive come float32 grezzi.
 * Serve a confrontare i nostri kernel con un'implementazione indipendente.
 */
#include <stdio.h>
#include <stdlib.h>
#include "gguf.h"
#include "quant.h"
#include "util.h"

int main(int argc, char **argv) {
    l2e_require_cpu();
    if (argc < 6) { fprintf(stderr, "uso: %s <gguf> <tensore> <riga> <n> <out.bin>\n", argv[0]); return 1; }
    gguf_file f;
    if (gguf_open(&f, argv[1])) return 1;
    const gguf_tensor *t = gguf_find_tensor(&f, argv[2]);
    if (!t) { fprintf(stderr, "tensore non trovato: %s\n", argv[2]); return 1; }
    uint64_t r0 = _strtoui64(argv[3], NULL, 10), n = _strtoui64(argv[4], NULL, 10);
    if (r0 + n > t->n_rows) { fprintf(stderr, "righe fuori range (max %llu)\n", t->n_rows); return 1; }

    float *row = (float *)l2e_alloc(sizeof(float) * t->ne[0]);
    FILE *out = fopen(argv[5], "wb");
    if (!out) { fprintf(stderr, "impossibile scrivere %s\n", argv[5]); return 1; }
    for (uint64_t r = r0; r < r0 + n; r++) {
        if (dequantize_row(t->type, t->data + r * t->row_bytes, row, (int64_t)t->ne[0])) {
            fprintf(stderr, "tipo %s non supportato\n", ggml_type_name(t->type));
            return 1;
        }
        fwrite(row, sizeof(float), t->ne[0], out);
    }
    fclose(out);
    printf("%s %s: righe %llu..%llu (%llu valori per riga) scritte\n", argv[2], ggml_type_name(t->type),
           r0, r0 + n - 1, t->ne[0]);
    l2e_free(row);
    gguf_close(&f);
    return 0;
}
