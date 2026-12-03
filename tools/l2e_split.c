/*
 * l2e_split <modello.gguf> <esperti.l2ex>
 *
 * Copia gli esperti MoE (ffn_gate/up/down_exps di ogni layer) in un file
 * separato, un record allineato a 4096 byte per esperto: gate, up e down di
 * un esperto stanno vicini e si leggono con una sola richiesta all'SSD.
 * Il GGUF resta invariato: il resto dei pesi continua a venire da li'.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "expert_store.h"
#include "gguf.h"
#include "util.h"

static uint64_t round_up(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "uso: %s <modello.gguf> <esperti.l2ex>\n", argv[0]); return 1; }
    gguf_file f;
    if (gguf_open(&f, argv[1])) return 1;

    char key[128];
    char arch[64] = {0};
    gguf_get_str(&f, "general.architecture", arch, sizeof(arch));
    snprintf(key, sizeof(key), "%s.block_count", arch);
    const int n_layer = (int)gguf_get_int(&f, key, 0);
    snprintf(key, sizeof(key), "%s.expert_count", arch);
    const int n_expert = (int)gguf_get_int(&f, key, 0);
    if (n_layer <= 0 || n_expert <= 0) { fprintf(stderr, "il modello non e' un MoE (%s)\n", arch); return 1; }

    xs_header h;
    memset(&h, 0, sizeof(h));
    memcpy(h.magic, XS_MAGIC, 8);
    h.version = 1; h.n_layer = (uint32_t)n_layer; h.n_expert = (uint32_t)n_expert;
    h.source_size = f.size;
    h.data_offset = round_up(sizeof(xs_header) + sizeof(xs_layer_desc) * (uint64_t)n_layer, XS_ALIGN);

    xs_layer_desc *D = (xs_layer_desc *)calloc((size_t)n_layer, sizeof(xs_layer_desc));
    const gguf_tensor *T[256][3];
    static const char *names[3] = { "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps" };
    uint64_t off = h.data_offset;
    for (int il = 0; il < n_layer; il++) {
        uint64_t rec = 0;
        for (int p = 0; p < 3; p++) {
            char name[128];
            snprintf(name, sizeof(name), "blk.%d.%s.weight", il, names[p]);
            const gguf_tensor *t = gguf_find_tensor(&f, name);
            if (!t || t->ne[2] != (uint64_t)n_expert) { fprintf(stderr, "manca o non valido: %s\n", name); return 1; }
            T[il][p] = t;
            D[il].type[p] = t->type;
            D[il].cols[p] = (uint32_t)t->ne[0];
            D[il].rows[p] = (uint32_t)t->ne[1];
            D[il].row_bytes[p] = (uint32_t)t->row_bytes;
            D[il].part_off[p] = rec;
            rec += round_up(t->row_bytes * t->ne[1], 64);
        }
        D[il].stride = round_up(rec, XS_ALIGN);
        D[il].offset = off;
        off += D[il].stride * (uint64_t)n_expert;
    }
    printf("%d layer x %d esperti, record da %.2f MB, totale %.2f GB\n", n_layer, n_expert,
           D[0].stride / 1048576.0, (off - h.data_offset) / 1073741824.0);

    FILE *o = fopen(argv[2], "wb");
    if (!o) { fprintf(stderr, "impossibile creare %s\n", argv[2]); return 1; }
    setvbuf(o, NULL, _IOFBF, 1 << 24);
    uint8_t *page = (uint8_t *)calloc(1, h.data_offset);
    memcpy(page, &h, sizeof(h));
    memcpy(page + sizeof(h), D, sizeof(xs_layer_desc) * (size_t)n_layer);
    fwrite(page, 1, h.data_offset, o);

    size_t max_stride = 0;
    for (int il = 0; il < n_layer; il++) if (D[il].stride > max_stride) max_stride = D[il].stride;
    uint8_t *buf = (uint8_t *)malloc(max_stride);
    double t0 = l2e_time();
    for (int il = 0; il < n_layer; il++) {
        for (int e = 0; e < n_expert; e++) {
            memset(buf, 0, D[il].stride);
            for (int p = 0; p < 3; p++) {
                const gguf_tensor *t = T[il][p];
                const size_t eb = t->row_bytes * t->ne[1];
                memcpy(buf + D[il].part_off[p], t->data + (size_t)e * eb, eb);
            }
            if (fwrite(buf, 1, D[il].stride, o) != D[il].stride) { fprintf(stderr, "errore di scrittura\n"); return 1; }
        }
        printf("\rlayer %d/%d  (%.0f s)", il + 1, n_layer, l2e_time() - t0);
        fflush(stdout);
    }
    fclose(o);
    printf("\nscritto %s\n", argv[2]);
    free(buf); free(page); free(D);
    gguf_close(&f);
    return 0;
}
