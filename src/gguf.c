/*
 * Lettore GGUF minimale.
 *
 * Il file viene mappato in memoria (MapViewOfFile): i pesi non vengono letti
 * all'apertura, ma solo quando il codice li tocca. Il sistema operativo carica
 * le pagine dal disco su richiesta e le tiene nella cache finche' c'e' RAM.
 *
 * Struttura di un file GGUF (little endian):
 *   "GGUF" | version u32 | n_tensors u64 | n_kv u64
 *   n_kv     x (key string, type u32, value)
 *   n_tensors x (name string, n_dims u32, ne[n_dims] u64, type u32, offset u64)
 *   padding fino a "general.alignment" (default 32)
 *   sezione dati: i tensori, ognuno a data_offset + offset
 */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "gguf.h"

/* ---------------------------------------------------------------- tipi ggml */

typedef struct { const char *name; int blck; int size; } type_traits;

static type_traits traits(uint32_t t) {
    switch (t) {
    case GGML_TYPE_F32:  return (type_traits){"F32",  1,   4};
    case GGML_TYPE_F16:  return (type_traits){"F16",  1,   2};
    case GGML_TYPE_BF16: return (type_traits){"BF16", 1,   2};
    case GGML_TYPE_Q4_0: return (type_traits){"Q4_0", 32,  18};
    case GGML_TYPE_Q8_0: return (type_traits){"Q8_0", 32,  34};
    case GGML_TYPE_Q4_K: return (type_traits){"Q4_K", 256, 144};
    case GGML_TYPE_Q5_K: return (type_traits){"Q5_K", 256, 176};
    case GGML_TYPE_Q6_K: return (type_traits){"Q6_K", 256, 210};
    case GGML_TYPE_Q8_K: return (type_traits){"Q8_K", 256, 292};
    default:             return (type_traits){"?",    1,   0};
    }
}

const char *ggml_type_name(uint32_t t) { return traits(t).name; }
int ggml_block_size(uint32_t t)        { return traits(t).blck; }
int ggml_type_size(uint32_t t)         { return traits(t).size; }

size_t ggml_row_size(uint32_t t, uint64_t ne0) {
    type_traits tr = traits(t);
    return (size_t)(ne0 / (uint64_t)tr.blck) * (size_t)tr.size;
}

/* ------------------------------------------------------- cursore di lettura */

typedef struct { const uint8_t *p, *begin, *end; int err; } cursor;

static int need(cursor *c, uint64_t n) {
    if (c->err || (uint64_t)(c->end - c->p) < n) { c->err = 1; return 0; }
    return 1;
}
#define DEF_RD(T, NAME) \
    static T NAME(cursor *c) { T v = 0; if (need(c, sizeof(T))) { memcpy(&v, c->p, sizeof(T)); c->p += sizeof(T); } return v; }
DEF_RD(uint8_t,  rd_u8)
DEF_RD(uint16_t, rd_u16)
DEF_RD(uint32_t, rd_u32)
DEF_RD(uint64_t, rd_u64)
DEF_RD(float,    rd_f32)
DEF_RD(double,   rd_f64)

static const char *rd_str(cursor *c, uint64_t *len) {
    *len = rd_u64(c);
    if (!need(c, *len)) { *len = 0; return ""; }
    const char *s = (const char *)c->p;
    c->p += *len;
    return s;
}

static char *dup_str(const char *s, uint64_t n) {
    char *r = (char *)malloc((size_t)n + 1);
    memcpy(r, s, (size_t)n);
    r[n] = 0;
    return r;
}

static int scalar_size(uint32_t t) {
    switch (t) {
    case GGUF_U8: case GGUF_I8: case GGUF_BOOL: return 1;
    case GGUF_U16: case GGUF_I16: return 2;
    case GGUF_U32: case GGUF_I32: case GGUF_F32: return 4;
    case GGUF_U64: case GGUF_I64: case GGUF_F64: return 8;
    default: return 0;
    }
}

static void read_scalar(cursor *c, uint32_t t, gguf_kv *kv) {
    switch (t) {
    case GGUF_U8:   kv->i = rd_u8(c); break;
    case GGUF_I8:   kv->i = (int8_t)rd_u8(c); break;
    case GGUF_BOOL: kv->i = rd_u8(c) != 0; break;
    case GGUF_U16:  kv->i = rd_u16(c); break;
    case GGUF_I16:  kv->i = (int16_t)rd_u16(c); break;
    case GGUF_U32:  kv->i = rd_u32(c); break;
    case GGUF_I32:  kv->i = (int32_t)rd_u32(c); break;
    case GGUF_U64:  kv->i = (int64_t)rd_u64(c); break;
    case GGUF_I64:  kv->i = (int64_t)rd_u64(c); break;
    case GGUF_F32:  kv->f = rd_f32(c); kv->i = (int64_t)kv->f; return;
    case GGUF_F64:  kv->f = rd_f64(c); kv->i = (int64_t)kv->f; return;
    default: c->err = 1; return;
    }
    kv->f = (double)kv->i;
}

/* ---------------------------------------------------------------- apertura */

static int fail(gguf_file *f, const char *msg) {
    fprintf(stderr, "gguf: %s (%s)\n", msg, f->path ? f->path : "?");
    gguf_close(f);
    return -1;
}

int gguf_open(gguf_file *f, const char *path) {
    memset(f, 0, sizeof(*f));
    f->path = _strdup(path);

    HANDLE hf = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL, NULL);
    if (hf == INVALID_HANDLE_VALUE) return fail(f, "impossibile aprire il file");
    f->hfile = hf;

    LARGE_INTEGER sz;
    GetFileSizeEx(hf, &sz);
    f->size = (uint64_t)sz.QuadPart;

    HANDLE hm = CreateFileMappingA(hf, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!hm) return fail(f, "CreateFileMapping fallita");
    f->hmap = hm;

    f->base = (const uint8_t *)MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0);
    if (!f->base) return fail(f, "MapViewOfFile fallita");

    cursor c = { f->base, f->base, f->base + f->size, 0 };
    if (!need(&c, 4) || memcmp(c.p, "GGUF", 4) != 0) return fail(f, "magic non valido");
    c.p += 4;
    f->version   = rd_u32(&c);
    f->n_tensors = rd_u64(&c);
    f->n_kv      = rd_u64(&c);
    if (f->version < 2) return fail(f, "versione GGUF non supportata");

    /* metadati */
    f->alignment = 32;
    f->kv = (gguf_kv *)calloc((size_t)f->n_kv, sizeof(gguf_kv));
    for (uint64_t k = 0; k < f->n_kv && !c.err; k++) {
        gguf_kv *kv = &f->kv[k];
        uint64_t klen;
        const char *key = rd_str(&c, &klen);
        kv->key  = dup_str(key, klen);
        kv->type = rd_u32(&c);
        if (kv->type == GGUF_STRING) {
            kv->str = rd_str(&c, &kv->str_len);
        } else if (kv->type == GGUF_ARRAY) {
            kv->arr_type = rd_u32(&c);
            kv->arr_len  = rd_u64(&c);
            kv->arr_data = c.p;
            if (kv->arr_type == GGUF_STRING) {
                for (uint64_t j = 0; j < kv->arr_len && !c.err; j++) { uint64_t l; rd_str(&c, &l); }
            } else {
                int es = scalar_size(kv->arr_type);
                if (!es || !need(&c, kv->arr_len * (uint64_t)es)) c.err = 1;
                else c.p += kv->arr_len * (uint64_t)es;
            }
        } else {
            read_scalar(&c, kv->type, kv);
        }
        if (strcmp(kv->key, "general.alignment") == 0) f->alignment = (uint64_t)kv->i;
    }
    if (c.err) return fail(f, "metadati troncati o corrotti");

    /* descrittori dei tensori */
    f->tensors = (gguf_tensor *)calloc((size_t)f->n_tensors, sizeof(gguf_tensor));
    for (uint64_t t = 0; t < f->n_tensors && !c.err; t++) {
        gguf_tensor *ti = &f->tensors[t];
        uint64_t nlen;
        const char *name = rd_str(&c, &nlen);
        ti->name   = dup_str(name, nlen);
        ti->n_dims = (int)rd_u32(&c);
        if (ti->n_dims < 1 || ti->n_dims > 4) { c.err = 1; break; }
        for (int d = 0; d < 4; d++) ti->ne[d] = 1;
        for (int d = 0; d < ti->n_dims; d++) ti->ne[d] = rd_u64(&c);
        ti->type   = rd_u32(&c);
        ti->offset = rd_u64(&c);
    }
    if (c.err) return fail(f, "tabella dei tensori troncata");

    uint64_t pos = (uint64_t)(c.p - c.begin);
    f->data_offset = (pos + f->alignment - 1) / f->alignment * f->alignment;

    for (uint64_t t = 0; t < f->n_tensors; t++) {
        gguf_tensor *ti = &f->tensors[t];
        if (!ggml_type_size(ti->type)) {
            fprintf(stderr, "gguf: tipo %u non supportato nel tensore %s\n", ti->type, ti->name);
            return fail(f, "tipo di tensore non supportato");
        }
        ti->row_bytes = ggml_row_size(ti->type, ti->ne[0]);
        ti->n_rows    = ti->ne[1] * ti->ne[2] * ti->ne[3];
        ti->nbytes    = ti->row_bytes * (size_t)ti->n_rows;
        if (f->data_offset + ti->offset + ti->nbytes > f->size) return fail(f, "tensore oltre la fine del file");
        ti->data = f->base + f->data_offset + ti->offset;
    }
    return 0;
}

void gguf_close(gguf_file *f) {
    if (f->kv)      { for (uint64_t i = 0; i < f->n_kv; i++) free(f->kv[i].key); free(f->kv); }
    if (f->tensors) { for (uint64_t i = 0; i < f->n_tensors; i++) free(f->tensors[i].name); free(f->tensors); }
    if (f->base)  UnmapViewOfFile(f->base);
    if (f->hmap)  CloseHandle((HANDLE)f->hmap);
    if (f->hfile) CloseHandle((HANDLE)f->hfile);
    free(f->path);
    memset(f, 0, sizeof(*f));
}

/* ---------------------------------------------------------------- ricerca */

const gguf_kv *gguf_find_kv(const gguf_file *f, const char *key) {
    for (uint64_t i = 0; i < f->n_kv; i++)
        if (f->kv[i].key && strcmp(f->kv[i].key, key) == 0) return &f->kv[i];
    return NULL;
}

const gguf_tensor *gguf_find_tensor(const gguf_file *f, const char *name) {
    for (uint64_t i = 0; i < f->n_tensors; i++)
        if (strcmp(f->tensors[i].name, name) == 0) return &f->tensors[i];
    return NULL;
}

int64_t gguf_get_int(const gguf_file *f, const char *key, int64_t def) {
    const gguf_kv *kv = gguf_find_kv(f, key);
    return (kv && kv->type != GGUF_STRING && kv->type != GGUF_ARRAY) ? kv->i : def;
}

double gguf_get_float(const gguf_file *f, const char *key, double def) {
    const gguf_kv *kv = gguf_find_kv(f, key);
    return (kv && kv->type != GGUF_STRING && kv->type != GGUF_ARRAY) ? kv->f : def;
}

int gguf_get_str(const gguf_file *f, const char *key, char *out, size_t outsz) {
    const gguf_kv *kv = gguf_find_kv(f, key);
    if (!kv || kv->type != GGUF_STRING || outsz == 0) return -1;
    size_t n = (size_t)kv->str_len < outsz - 1 ? (size_t)kv->str_len : outsz - 1;
    memcpy(out, kv->str, n);
    out[n] = 0;
    return (int)n;
}
