/*
 * l2e_split <modello.gguf> <esperti.l2ex> [--base base.gguf] [--no-experts] [--part-size GB]
 * l2e_split <esperti.l2ex> <nuovo.l2ex> --part-size GB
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
 * --part-size GB divide il .l2ex in parti da al massimo GB gigabyte
 * (nuovo-00001-of-0000N.l2ex, ...), per i siti che limitano la dimensione dei
 * file. Il motore si apre dalla prima parte e trova le altre.
 *
 * Con un .l2ex come primo argomento lo ricopia con un'altra divisione:
 * --part-size GB per dividerlo, --part-size 0 per riunire le parti in un file.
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

/* ---------------------------------------------------------------- uscita in parti */

typedef struct {
    char     path[1024];      /* nome dato dall'utente */
    int      n, cur;          /* parti, parte aperta (0..n-1) */
    uint64_t cut[XS_MAX_PARTS + 1];   /* inizio di ogni parte nel file unico; cut[n] = fine */
    uint64_t source_size, written;
    FILE    *o;
    char     name[1024];
} pout;

/* sceglie i tagli: tra un record e l'altro, parti al massimo di limit byte (0 = file unico) */
static int plan_parts(pout *w, const xs_header *h, const xs_layer_desc *D, uint64_t limit) {
    const uint64_t total = xs_total_size(h, D);
    w->n = 1; w->cut[0] = 0;
    if (limit) {
        if (limit < 2 * (uint64_t)XS_ALIGN + h->data_offset) { fprintf(stderr, "--part-size troppo piccolo\n"); return -1; }
        uint64_t cs = 0;
        for (uint32_t il = 0; il < h->n_layer; il++)
            for (uint32_t e = 0; e < h->n_expert; e++) {
                const uint64_t r = D[il].offset + (uint64_t)e * D[il].stride;
                const uint64_t skip = w->n > 1 ? XS_ALIGN : 0;
                if (r > cs && r + D[il].stride - cs + skip > limit) {
                    if (w->n == XS_MAX_PARTS) { fprintf(stderr, "troppe parti: aumenta --part-size\n"); return -1; }
                    w->cut[w->n++] = cs = r;
                }
            }
    }
    w->cut[w->n] = total;
    return 0;
}

static int open_part(pout *w, int p) {
    if (w->o && fclose(w->o)) { fprintf(stderr, "errore di scrittura su %s\n", w->name); return -1; }
    w->o = NULL;
    w->cur = p;
    if (w->n == 1) snprintf(w->name, sizeof(w->name), "%s", w->path);
    else xs_part_path(w->path, p + 1, w->n, w->name, sizeof(w->name));
    w->o = fopen(w->name, "wb");
    if (!w->o) { fprintf(stderr, "impossibile creare %s\n", w->name); return -1; }
    setvbuf(w->o, NULL, _IOFBF, 1 << 24);
    if (p > 0) {
        static uint8_t page[XS_ALIGN];
        xs_part_header ph;
        memset(page, 0, sizeof(page));
        memset(&ph, 0, sizeof(ph));
        memcpy(ph.magic, XS_PART_MAGIC, 8);
        ph.part = (uint32_t)p + 1; ph.n_parts = (uint32_t)w->n;
        ph.source_size = w->source_size; ph.start = w->cut[p]; ph.end = w->cut[p + 1];
        memcpy(page, &ph, sizeof(ph));
        if (fwrite(page, 1, XS_ALIGN, w->o) != XS_ALIGN) { fprintf(stderr, "errore di scrittura su %s\n", w->name); return -1; }
    }
    return 0;
}

/* scrive n byte che nel file unico iniziano a pos (sempre all'inizio di un record o dell'intestazione) */
static int pout_write(pout *w, uint64_t pos, const void *p, size_t n) {
    if (w->cur + 1 < w->n && pos >= w->cut[w->cur + 1] && open_part(w, w->cur + 1)) return -1;
    if (fwrite(p, 1, n, w->o) != n) { fprintf(stderr, "errore di scrittura su %s\n", w->name); return -1; }
    w->written += n;
    return 0;
}

static int pout_close(pout *w) {
    if (w->o && fclose(w->o)) { fprintf(stderr, "errore di scrittura su %s\n", w->name); return -1; }
    w->o = NULL;
    return 0;
}

static int write_header(pout *w, const xs_header *h0, const xs_layer_desc *D) {
    xs_header h = *h0;
    h.n_parts = w->n > 1 ? (uint32_t)w->n : 0;
    uint8_t *page = (uint8_t *)calloc(1, h.data_offset);
    memcpy(page, &h, sizeof(h));
    memcpy(page + sizeof(h), D, sizeof(xs_layer_desc) * (size_t)h.n_layer);
    const int err = open_part(w, 0) || pout_write(w, 0, page, h.data_offset);
    free(page);
    return err ? -1 : 0;
}

static void print_parts(const pout *w) {
    if (w->n == 1) { printf("scritto %s\n", w->path); return; }
    for (int p = 0; p < w->n; p++) {
        char name[1024];
        xs_part_path(w->path, p + 1, w->n, name, sizeof(name));
        /* in GB da 10^9 byte, come --part-size e i limiti dei siti */
        printf("scritto %s (%.2f GB)\n", name, ((p ? XS_ALIGN : 0) + w->cut[p + 1] - w->cut[p]) / 1e9);
    }
}

/* ---------------------------------------------------------------- dal GGUF */

static int write_experts(const gguf_file *f, const char *path, uint64_t part_limit) {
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
    h.version = XS_VERSION; h.n_layer = (uint32_t)n_layer; h.n_expert = (uint32_t)n_expert;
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

    static pout w;
    memset(&w, 0, sizeof(w));
    snprintf(w.path, sizeof(w.path), "%s", path);
    w.source_size = h.source_size;
    if (plan_parts(&w, &h, D, part_limit) || write_header(&w, &h, D)) return -1;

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
            if (pout_write(&w, D[il].offset + (uint64_t)e * D[il].stride, buf, D[il].stride)) return -1;
        }
        printf("\rlayer %d/%d  (%.0f s)", il + 1, n_layer, l2e_time() - t0);
        fflush(stdout);
    }
    if (pout_close(&w)) return -1;
    printf("\n");
    print_parts(&w);
    free(buf); free(D);
    return 0;
}

/* ---------------------------------------------------------------- da un .l2ex */

static int is_l2ex(const char *path) {
    FILE *fp = fopen(path, "rb");
    char m[8] = {0};
    if (!fp) return 0;
    const int ok = fread(m, 1, 8, fp) == 8;
    fclose(fp);
    return ok && (!memcmp(m, XS_MAGIC, 8) || !memcmp(m, XS_PART_MAGIC, 8));
}

static int resplit(const char *in, const char *out, uint64_t part_limit) {
    xs_header h;
    xs_layer_desc *D;
    if (xs_read_header(in, &h, &D)) return -1;
    const int n_in = h.n_parts > 1 ? (int)h.n_parts : 1;
    const uint64_t total = xs_total_size(&h, D);

    static pout w;
    memset(&w, 0, sizeof(w));
    snprintf(w.path, sizeof(w.path), "%s", out);
    w.source_size = h.source_size;
    if (plan_parts(&w, &h, D, part_limit)) return -1;
    /* non sovrascrivere l'ingresso */
    for (int p = 0; p < w.n; p++) {
        char o[1024];
        if (w.n == 1) snprintf(o, sizeof(o), "%s", out); else xs_part_path(out, p + 1, w.n, o, sizeof(o));
        for (int q = 0; q < n_in; q++) {
            char i[1024];
            if (n_in == 1) snprintf(i, sizeof(i), "%s", in); else xs_part_path(in, q + 1, n_in, i, sizeof(i));
            if (!_stricmp(o, i)) { fprintf(stderr, "l'uscita %s coincide con l'ingresso\n", o); return -1; }
        }
    }
    printf("%s: %d parti in ingresso, %d in uscita, %.2f GB\n", in, n_in, w.n, total / 1073741824.0);
    if (write_header(&w, &h, D)) return -1;

    /* copia dei record in ordine: un flusso continuo attraverso le parti d'ingresso */
    size_t max_stride = 0;
    for (uint32_t il = 0; il < h.n_layer; il++) if (D[il].stride > max_stride) max_stride = D[il].stride;
    uint8_t *buf = (uint8_t *)malloc(max_stride);
    FILE *fi = NULL;
    int q = -1;
    uint64_t q_end = 0;
    double t0 = l2e_time();
    for (uint32_t il = 0; il < h.n_layer; il++) {
        for (uint32_t e = 0; e < h.n_expert; e++) {
            const uint64_t r = D[il].offset + (uint64_t)e * D[il].stride;
            while (!fi || r >= q_end) {   /* passa alla parte d'ingresso successiva */
                if (fi) fclose(fi);
                char name[1024];
                q++;
                if (q >= n_in) { fprintf(stderr, "ingresso incompleto\n"); return -1; }
                if (n_in == 1) snprintf(name, sizeof(name), "%s", in); else xs_part_path(in, q + 1, n_in, name, sizeof(name));
                fi = fopen(name, "rb");
                if (!fi) { fprintf(stderr, "impossibile aprire %s\n", name); return -1; }
                setvbuf(fi, NULL, _IOFBF, 1 << 24);
                uint64_t start = 0;
                if (q == 0) { _fseeki64(fi, 0, SEEK_END); q_end = (uint64_t)_ftelli64(fi); }
                else {
                    xs_part_header ph;
                    if (fread(&ph, sizeof(ph), 1, fi) != 1 || memcmp(ph.magic, XS_PART_MAGIC, 8) || ph.part != (uint32_t)q + 1) {
                        fprintf(stderr, "%s non e' la parte %d\n", name, q + 1); return -1;
                    }
                    start = ph.start; q_end = ph.end;
                }
                if (r < start || r >= q_end) continue;
                _fseeki64(fi, (int64_t)(r - start + (q ? XS_ALIGN : 0)), SEEK_SET);
            }
            if (r + D[il].stride > q_end || fread(buf, 1, D[il].stride, fi) != D[il].stride) {
                fprintf(stderr, "errore di lettura (layer %u, esperto %u)\n", il, e); return -1;
            }
            if (pout_write(&w, r, buf, D[il].stride)) return -1;
        }
        printf("\rlayer %u/%u  (%.0f s, %.1f GB/s)", il + 1, h.n_layer, l2e_time() - t0,
               w.written / 1073741824.0 / (l2e_time() - t0 + 1e-9));
        fflush(stdout);
    }
    if (fi) fclose(fi);
    if (pout_close(&w)) return -1;
    printf("\n");
    print_parts(&w);
    free(buf); free(D);
    return 0;
}

int main(int argc, char **argv) {
    l2e_require_cpu();
    if (argc < 3) {
        fprintf(stderr, "uso: %s <modello.gguf> <esperti.l2ex> [--base base.gguf] [--no-experts] [--part-size GB]\n"
                        "     %s <esperti.l2ex> <nuovo.l2ex> --part-size GB   (0 = un file solo)\n", argv[0], argv[0]);
        return 1;
    }
    const char *base = NULL;
    int no_experts = 0, have_size = 0;
    uint64_t part_limit = 0;
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "--base") && i + 1 < argc) base = argv[++i];
        else if (!strcmp(argv[i], "--no-experts")) no_experts = 1;
        else if (!strcmp(argv[i], "--part-size") && i + 1 < argc) { part_limit = (uint64_t)(atof(argv[++i]) * 1e9); have_size = 1; }
        else { fprintf(stderr, "opzione sconosciuta: %s\n", argv[i]); return 1; }
    }
    if (is_l2ex(argv[1])) {
        if (base || no_experts || !have_size) { fprintf(stderr, "con un .l2ex in ingresso serve solo --part-size GB\n"); return 1; }
        return resplit(argv[1], argv[2], part_limit) ? 1 : 0;
    }
    gguf_file f;
    if (gguf_open(&f, argv[1])) return 1;
    if (gguf_find_kv(&f, "l2e.source_size")) { fprintf(stderr, "%s e' gia' un GGUF base\n", argv[1]); return 1; }
    if (!no_experts && write_experts(&f, argv[2], part_limit)) return 1;
    if (base && write_base(&f, base)) return 1;
    gguf_close(&f);
    return 0;
}
