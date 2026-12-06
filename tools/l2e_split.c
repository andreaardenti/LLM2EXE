/*
 * l2e_split <modello.gguf> <esperti.l2ex> [--base base.gguf] [--no-experts]
 *
 * Copia gli esperti MoE (ffn_gate/up/down_exps di ogni layer) in un file
 * separato, un record allineato a 4096 byte per esperto: gate, up e down di
 * un esperto stanno vicini e si leggono con una sola richiesta all'SSD.
 *
 * --base scrive anche un GGUF "base" con tutto il resto (metadati, tokenizer,
 * pesi non esperti): base + .l2ex bastano per usare il modello, e il GGUF
 * originale non serve piu'. Il base ricorda la dimensione dell'originale
 * (l2e.source_size), cosi' si controlla che il .l2ex venga dallo stesso modello.
 * --no-experts salta la scrittura del .l2ex (se esiste gia').
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "expert_store.h"
#include "gguf.h"
#include "util.h"

static uint64_t round_up(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }

static int is_expert_tensor(const char *name) { return strstr(name, "_exps.") != NULL; }

/* metadati che non vanno nel base: quelli delle parti (il base e' un file solo) e i nostri */
static int skip_kv(const char *key) { return !strncmp(key, "split.", 6) || !strncmp(key, "l2e.", 4); }

static int put(FILE *o, const void *p, uint64_t n, uint64_t *pos) {
    if (n && fwrite(p, 1, (size_t)n, o) != (size_t)n) return -1;
    *pos += n;
    return 0;
}
static int put_u32(FILE *o, uint32_t v, uint64_t *pos) { return put(o, &v, 4, pos); }
static int put_u64(FILE *o, uint64_t v, uint64_t *pos) { return put(o, &v, 8, pos); }
static int put_str(FILE *o, const char *s, uint64_t *pos) {
    const uint64_t n = strlen(s);
    return put_u64(o, n, pos) || put(o, s, n, pos);
}
static int pad_to(FILE *o, uint64_t align, uint64_t *pos) {
    static const uint8_t zero[4096] = {0};
    uint64_t n = round_up(*pos, align) - *pos;
    while (n) {
        const uint64_t k = n < sizeof(zero) ? n : sizeof(zero);
        if (put(o, zero, k, pos)) return -1;
        n -= k;
    }
    return 0;
}

static int write_base(const gguf_file *f, const char *path) {
    const uint64_t align = f->alignment ? f->alignment : 32;
    uint64_t n_kv = 0, n_t = 0, data_bytes = 0;
    for (uint64_t k = 0; k < f->n_kv; k++) if (!skip_kv(f->kv[k].key)) n_kv++;
    for (uint64_t t = 0; t < f->n_tensors; t++)
        if (!is_expert_tensor(f->tensors[t].name)) { n_t++; data_bytes = round_up(data_bytes, align) + f->tensors[t].nbytes; }
    printf("GGUF base: %llu metadati, %llu tensori, %.2f GB\n",
           (unsigned long long)n_kv + 1, (unsigned long long)n_t, data_bytes / 1073741824.0);

    FILE *o = fopen(path, "wb");
    if (!o) { fprintf(stderr, "impossibile creare %s\n", path); return -1; }
    setvbuf(o, NULL, _IOFBF, 1 << 24);
    uint64_t pos = 0;
    int err = put(o, "GGUF", 4, &pos) || put_u32(o, 3, &pos) || put_u64(o, n_t, &pos) || put_u64(o, n_kv + 1, &pos);
    for (uint64_t k = 0; k < f->n_kv && !err; k++)
        if (!skip_kv(f->kv[k].key)) err = put(o, f->kv[k].raw, f->kv[k].raw_len, &pos);
    err = err || put_str(o, "l2e.source_size", &pos) || put_u32(o, GGUF_U64, &pos) || put_u64(o, f->total_size, &pos);

    uint64_t off = 0;
    for (uint64_t t = 0; t < f->n_tensors && !err; t++) {
        const gguf_tensor *ti = &f->tensors[t];
        if (is_expert_tensor(ti->name)) continue;
        off = round_up(off, align);
        err = put_str(o, ti->name, &pos) || put_u32(o, (uint32_t)ti->n_dims, &pos);
        for (int d = 0; d < ti->n_dims && !err; d++) err = put_u64(o, ti->ne[d], &pos);
        err = err || put_u32(o, ti->type, &pos) || put_u64(o, off, &pos);
        off += ti->nbytes;
    }
    err = err || pad_to(o, align, &pos);
    for (uint64_t t = 0; t < f->n_tensors && !err; t++) {
        const gguf_tensor *ti = &f->tensors[t];
        if (is_expert_tensor(ti->name)) continue;
        /* data0 e' allineato, quindi allineare pos equivale ad allineare l'offset */
        err = pad_to(o, align, &pos) || put(o, ti->data, ti->nbytes, &pos);
    }
    if (fclose(o) || err) { fprintf(stderr, "errore di scrittura su %s\n", path); return -1; }
    printf("scritto %s (%.2f GB)\n", path, pos / 1073741824.0);
    return 0;
}

static int write_experts(const gguf_file *f, const char *path) {
    char key[128];
    char arch[64] = {0};
    gguf_get_str(f, "general.architecture", arch, sizeof(arch));
    snprintf(key, sizeof(key), "%s.block_count", arch);
    const int n_layer = (int)gguf_get_int(f, key, 0);
    snprintf(key, sizeof(key), "%s.expert_count", arch);
    const int n_expert = (int)gguf_get_int(f, key, 0);
    if (n_layer <= 0 || n_expert <= 0) { fprintf(stderr, "il modello non e' un MoE (%s)\n", arch); return -1; }
    if (n_layer > 256) { fprintf(stderr, "troppi layer (%d)\n", n_layer); return -1; }

    xs_header h;
    memset(&h, 0, sizeof(h));
    memcpy(h.magic, XS_MAGIC, 8);
    h.version = 1; h.n_layer = (uint32_t)n_layer; h.n_expert = (uint32_t)n_expert;
    h.source_size = f->total_size;
    h.data_offset = round_up(sizeof(xs_header) + sizeof(xs_layer_desc) * (uint64_t)n_layer, XS_ALIGN);

    xs_layer_desc *D = (xs_layer_desc *)calloc((size_t)n_layer, sizeof(xs_layer_desc));
    static const gguf_tensor *T[256][3];
    static const char *names[3] = { "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps" };
    uint64_t off = h.data_offset;
    for (int il = 0; il < n_layer; il++) {
        uint64_t rec = 0;
        for (int p = 0; p < 3; p++) {
            char name[128];
            snprintf(name, sizeof(name), "blk.%d.%s.weight", il, names[p]);
            const gguf_tensor *t = gguf_find_tensor(f, name);
            if (!t || t->ne[2] != (uint64_t)n_expert) { fprintf(stderr, "manca o non valido: %s\n", name); return -1; }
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

    FILE *o = fopen(path, "wb");
    if (!o) { fprintf(stderr, "impossibile creare %s\n", path); return -1; }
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
            if (fwrite(buf, 1, D[il].stride, o) != D[il].stride) { fprintf(stderr, "errore di scrittura\n"); return -1; }
        }
        printf("\rlayer %d/%d  (%.0f s)", il + 1, n_layer, l2e_time() - t0);
        fflush(stdout);
    }
    if (fclose(o)) { fprintf(stderr, "errore di scrittura su %s\n", path); return -1; }
    printf("\nscritto %s\n", path);
    free(buf); free(page); free(D);
    return 0;
}

int main(int argc, char **argv) {
    l2e_require_cpu();
    if (argc < 3) {
        fprintf(stderr, "uso: %s <modello.gguf> <esperti.l2ex> [--base base.gguf] [--no-experts]\n", argv[0]);
        return 1;
    }
    const char *base = NULL;
    int no_experts = 0;
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "--base") && i + 1 < argc) base = argv[++i];
        else if (!strcmp(argv[i], "--no-experts")) no_experts = 1;
        else { fprintf(stderr, "opzione sconosciuta: %s\n", argv[i]); return 1; }
    }
    gguf_file f;
    if (gguf_open(&f, argv[1])) return 1;
    if (gguf_find_kv(&f, "l2e.source_size")) { fprintf(stderr, "%s e' gia' un GGUF base\n", argv[1]); return 1; }
    if (!no_experts && write_experts(&f, argv[2])) return 1;
    if (base && write_base(&f, base)) return 1;
    gguf_close(&f);
    return 0;
}
