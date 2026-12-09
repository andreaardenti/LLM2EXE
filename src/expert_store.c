/*
 * Cache degli esperti con letture dirette dall'SSD.
 *
 * La RAM concessa (cache_bytes) e' divisa in "slot" di dimensione fissa, uno
 * per esperto. Una tabella dice in quale slot si trova ogni (layer, esperto);
 * quando serve spazio si libera lo slot usato meno di recente (LRU), saltando
 * quelli in uso nel passo corrente ("pin").
 *
 * Le letture sono asincrone (OVERLAPPED) e senza buffer del sistema: si
 * avviano tutte insieme, cosi' l'SSD lavora con molte richieste in coda
 * (e' cosi' che un NVMe raggiunge la sua velocita' massima), poi si aspetta.
 */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "expert_store.h"
#include "util.h"

#define MAX_IO 2048   /* letture in volo: piu' di un layer intero (512 esperti), cosi' il prefetch non si blocca */

struct expert_store {
    int            n_parts;
    HANDLE        *h;                /* una per parte */
    uint64_t      *p_start, *p_end;  /* tratto del file unico contenuto in ogni parte */
    uint64_t      *p_skip;           /* byte prima dei dati nella parte (0 o XS_ALIGN) */
    xs_header      hd;
    xs_layer_desc *L;
    size_t         slot_bytes;
    int            n_slots, n_alloc;
    uint8_t       *mem;
    int           *slot_of;          /* chiave (layer*n_expert+e) -> slot, -1 se assente */
    int           *key_of;           /* slot -> chiave */
    int           *prev, *next;      /* lista LRU: head = usato piu' di recente */
    int            head, tail;
    uint32_t      *pin, epoch;
    int           *io_of;            /* slot -> indice della lettura in corso, -1 se pronto */
    uint8_t       *from_prefetch;    /* slot caricato da un prefetch e non ancora usato */
    OVERLAPPED     ov[MAX_IO];
    int            io_slot[MAX_IO];
    int            io_part[MAX_IO];
    uint64_t       io_seq[MAX_IO], seq;  /* ordine di avvio delle letture */
    int            io_free[MAX_IO], n_io_free;
    xs_stats       st;
};

static void die(const char *msg) {
    fprintf(stderr, "expert_store: %s (errore %lu)\n", msg, GetLastError());
    exit(1);
}

/* ---------------------------------------------------------------- lista LRU */

static void lru_remove(expert_store *s, int sl) {
    if (s->prev[sl] >= 0) s->next[s->prev[sl]] = s->next[sl]; else s->head = s->next[sl];
    if (s->next[sl] >= 0) s->prev[s->next[sl]] = s->prev[sl]; else s->tail = s->prev[sl];
    s->prev[sl] = s->next[sl] = -1;
}

static void lru_front(expert_store *s, int sl) {
    s->prev[sl] = -1;
    s->next[sl] = s->head;
    if (s->head >= 0) s->prev[s->head] = sl; else s->tail = sl;
    s->head = sl;
}

/* ---------------------------------------------------------------- letture */

static void wait_io(expert_store *s, int sl) {
    const int i = s->io_of[sl];
    if (i < 0) return;
    DWORD got = 0;
    if (!GetOverlappedResult(s->h[s->io_part[i]], &s->ov[i], &got, TRUE)) die("lettura fallita");
    s->io_of[sl] = -1;
    s->io_free[s->n_io_free++] = i;
}

static void start_read(expert_store *s, int sl, int key) {
    if (s->n_io_free == 0) {
        /* descrittori finiti (es. prefetch mai usati): libera quelli gia' completati,
           e solo se non ce ne sono aspetta la lettura piu' vecchia */
        int oldest = -1;
        for (int k = 0; k < MAX_IO; k++) {
            const int q = s->io_slot[k];
            if (q < 0 || s->io_of[q] != k) continue;
            if (HasOverlappedIoCompleted(&s->ov[k])) wait_io(s, q);
            else if (oldest < 0 || s->io_seq[k] < s->io_seq[oldest]) oldest = k;
        }
        if (s->n_io_free == 0) wait_io(s, s->io_slot[oldest]);
    }
    const int i = s->io_free[--s->n_io_free];
    const int layer = key / (int)s->hd.n_expert, e = key % (int)s->hd.n_expert;
    const xs_layer_desc *D = &s->L[layer];
    uint64_t off = D->offset + (uint64_t)e * D->stride;
    int p = 0;
    while (p + 1 < s->n_parts && off >= s->p_end[p]) p++;
    if (off < s->p_start[p] || off + D->stride > s->p_end[p]) die("record fuori dal file esperti");
    off = off - s->p_start[p] + s->p_skip[p];
    OVERLAPPED *o = &s->ov[i];
    HANDLE ev = o->hEvent;
    memset(o, 0, sizeof(*o));
    o->hEvent = ev;
    o->Offset = (DWORD)off;
    o->OffsetHigh = (DWORD)(off >> 32);
    s->io_slot[i] = sl;
    s->io_part[i] = p;
    s->io_of[sl] = i;
    s->io_seq[i] = s->seq++;
    if (!ReadFile(s->h[p], s->mem + (size_t)sl * s->slot_bytes, (DWORD)D->stride, NULL, o) &&
        GetLastError() != ERROR_IO_PENDING)
        die("ReadFile");
    s->st.bytes_read += D->stride;
}

/* trova uno slot per key (liberandone uno se serve) e avvia la lettura */
static int load(expert_store *s, int key) {
    int sl;
    if (s->n_alloc < s->n_slots) {
        sl = s->n_alloc++;
    } else {
        sl = s->tail;
        while (sl >= 0 && s->pin[sl] == s->epoch) sl = s->prev[sl];
        if (sl < 0) { fprintf(stderr, "expert_store: cache troppo piccola\n"); exit(1); }
        wait_io(s, sl);
        s->slot_of[s->key_of[sl]] = -1;
        lru_remove(s, sl);
    }
    s->key_of[sl] = key;
    s->slot_of[key] = sl;
    s->pin[sl] = s->epoch;
    s->from_prefetch[sl] = 0;
    lru_front(s, sl);
    start_read(s, sl, key);
    return sl;
}

/* ---------------------------------------------------------------- API */

void xs_part_path(const char *path, int idx, int n, char *out, size_t out_size) {
    const size_t len = strlen(path);
    const char *ext = strrchr(path, '.');
    const char *sl = strrchr(path, '\\'), *sl2 = strrchr(path, '/');
    if (sl2 > sl) sl = sl2;
    if (!ext || (sl && ext < sl)) ext = path + len;
    const char *stem_end = ext;
    /* gia' il nome di una parte: si toglie "-NNNNN-of-NNNNN" */
    int a, b;
    char c;
    if (ext - path >= 15 && ext[-15] == '-' && sscanf(ext - 15, "-%5d-of-%5d%c", &a, &b, &c) >= 2 && !strncmp(ext - 9, "-of-", 4))
        stem_end = ext - 15;
    snprintf(out, out_size, "%.*s-%05d-of-%05d%s", (int)(stem_end - path), path, idx, n, ext);
}

uint64_t xs_total_size(const xs_header *h, const xs_layer_desc *L) {
    uint64_t end = h->data_offset;
    for (uint32_t il = 0; il < h->n_layer; il++) {
        const uint64_t e = L[il].offset + L[il].stride * h->n_expert;
        if (e > end) end = e;
    }
    return end;
}

int xs_read_header(const char *path, xs_header *h, xs_layer_desc **L) {
    *L = NULL;
    FILE *fp = fopen(path, "rb");
    if (!fp) { fprintf(stderr, "expert_store: impossibile aprire %s\n", path); return -1; }
    if (fread(h, sizeof(*h), 1, fp) != 1 || memcmp(h->magic, XS_MAGIC, 8) != 0) {
        char m[8] = {0};
        memcpy(m, h->magic, 8);
        fclose(fp);
        if (!memcmp(m, XS_PART_MAGIC, 8))
            fprintf(stderr, "expert_store: %s non e' la prima parte: indica il file -00001-of-...\n", path);
        else
            fprintf(stderr, "expert_store: %s non e' un file esperti\n", path);
        return -1;
    }
    if (h->version != XS_VERSION) {
        fprintf(stderr, "expert_store: %s ha la versione %u del formato, questo programma legge la %d\n", path, h->version, XS_VERSION);
        fclose(fp); return -1;
    }
    if (h->n_layer == 0 || h->n_layer > 1024 || h->n_expert == 0 || h->n_parts > XS_MAX_PARTS) {
        fprintf(stderr, "expert_store: intestazione non valida in %s\n", path); fclose(fp); return -1;
    }
    *L = (xs_layer_desc *)calloc(h->n_layer, sizeof(xs_layer_desc));
    if (fread(*L, sizeof(xs_layer_desc), h->n_layer, fp) != h->n_layer) {
        fprintf(stderr, "expert_store: %s troncato\n", path); fclose(fp); free(*L); *L = NULL; return -1;
    }
    fclose(fp);
    return 0;
}

static uint64_t file_size(HANDLE h) {
    LARGE_INTEGER sz;
    return GetFileSizeEx(h, &sz) ? (uint64_t)sz.QuadPart : 0;
}

/* apre le parti (o il file unico) e controlla che coprano tutto il file */
static int open_parts(expert_store *s, const char *path) {
    const int n = s->hd.n_parts > 1 ? (int)s->hd.n_parts : 1;
    const uint64_t total = xs_total_size(&s->hd, s->L);
    s->n_parts = n;
    s->h = (HANDLE *)malloc(sizeof(HANDLE) * n);
    s->p_start = (uint64_t *)calloc(n, 8); s->p_end = (uint64_t *)calloc(n, 8); s->p_skip = (uint64_t *)calloc(n, 8);
    for (int p = 0; p < n; p++) s->h[p] = INVALID_HANDLE_VALUE;
    char name[1024];
    for (int p = 0; p < n; p++) {
        if (n == 1) snprintf(name, sizeof(name), "%s", path);
        else xs_part_path(path, p + 1, n, name, sizeof(name));
        if (p == 0 && n > 1) {
            /* il file indicato deve essere proprio la parte 1 */
            char first[1024];
            xs_part_path(path, 1, n, first, sizeof(first));
            if (_stricmp(first, path)) {
                fprintf(stderr, "expert_store: %s e' diviso in %d parti, indica la prima: %s\n", path, n, first);
                return -1;
            }
        }
        if (p > 0) {
            FILE *fp = fopen(name, "rb");
            xs_part_header ph;
            if (!fp) { fprintf(stderr, "expert_store: manca la parte %d di %d: %s\n", p + 1, n, name); return -1; }
            const int ok = fread(&ph, sizeof(ph), 1, fp) == 1;
            fclose(fp);
            if (!ok || memcmp(ph.magic, XS_PART_MAGIC, 8) || ph.part != (uint32_t)(p + 1) || ph.n_parts != (uint32_t)n ||
                ph.source_size != s->hd.source_size || ph.start != s->p_end[p - 1] || ph.end <= ph.start) {
                fprintf(stderr, "expert_store: %s non e' la parte %d di questo file esperti\n", name, p + 1);
                return -1;
            }
            s->p_start[p] = ph.start; s->p_end[p] = ph.end; s->p_skip[p] = XS_ALIGN;
        }
        s->h[p] = CreateFileA(name, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING,
                              FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, NULL);
        if (s->h[p] == INVALID_HANDLE_VALUE) { fprintf(stderr, "expert_store: impossibile aprire %s (errore %lu)\n", name, GetLastError()); return -1; }
        const uint64_t sz = file_size(s->h[p]);
        if (p == 0) { s->p_start[0] = 0; s->p_end[0] = sz; s->p_skip[0] = 0; }
        else if (sz != s->p_skip[p] + (s->p_end[p] - s->p_start[p])) {
            fprintf(stderr, "expert_store: %s ha una dimensione sbagliata (scaricamento incompleto?)\n", name); return -1;
        }
    }
    if (s->p_end[n - 1] < total) {
        fprintf(stderr, "expert_store: %s e' incompleto: %.2f GB invece di %.2f GB\n", path,
                s->p_end[n - 1] / 1073741824.0, total / 1073741824.0);
        return -1;
    }
    return 0;
}

expert_store *xs_open(const char *path, const gguf_file *src, size_t cache_bytes) {
    expert_store *s = (expert_store *)calloc(1, sizeof(expert_store));
    if (xs_read_header(path, &s->hd, &s->L)) { free(s); return NULL; }
    const int nl = (int)s->hd.n_layer, ne = (int)s->hd.n_expert;

    /* controllo: deve venire dallo stesso GGUF (un GGUF base ricorda la
       dimensione dell'originale in l2e.source_size) */
    if (src && s->hd.source_size != (uint64_t)gguf_get_int(src, "l2e.source_size", (int64_t)src->total_size)) {
        fprintf(stderr, "expert_store: %s e' stato creato da un altro GGUF (rifare l2e_split)\n", path);
        exit(1);
    }
    static const char *names[3] = { "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps" };
    for (int il = 0; src && il < nl; il++)
        for (int p = 0; p < 3; p++) {
            char name[128];
            snprintf(name, sizeof(name), "blk.%d.%s.weight", il, names[p]);
            const gguf_tensor *t = gguf_find_tensor(src, name);
            if (!t && gguf_find_kv(src, "l2e.source_size")) continue;  /* GGUF base: esperti solo nel .l2ex */
            if (!t || t->type != s->L[il].type[p] || t->ne[0] != s->L[il].cols[p] || t->ne[1] != s->L[il].rows[p]) {
                fprintf(stderr, "expert_store: %s non corrisponde al GGUF\n", name); exit(1);
            }
        }

    if (open_parts(s, path)) exit(1);
    if (s->n_parts > 1) fprintf(stderr, "[esperti: %d parti]\n", s->n_parts);

    for (int il = 0; il < nl; il++) if (s->L[il].stride > s->slot_bytes) s->slot_bytes = (size_t)s->L[il].stride;
    /* minimo: due layer interi (un blocco di prompt usa quasi tutti gli esperti
       di un layer, e il successivo si legge in anticipo) + un margine */
    const int min_slots = 2 * ne + 64;
    s->n_slots = (int)(cache_bytes / s->slot_bytes);
    if (s->n_slots < min_slots) s->n_slots = min_slots;
    if (s->n_slots > nl * ne) s->n_slots = nl * ne;
    const size_t total = (size_t)s->n_slots * s->slot_bytes;
    s->mem = (uint8_t *)VirtualAlloc(NULL, total, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!s->mem) die("VirtualAlloc (RAM insufficiente per la cache)");
    /* Le pagine appena allocate non esistono ancora: Windows le crea (e azzera)
       al primo accesso. Se il primo accesso e' una ReadFile, questo lavoro
       avviene li', su un solo thread, e rallenta molto le prime letture.
       Le tocchiamo subito, in parallelo. */
    const int64_t n_pages = (int64_t)(total / 4096);
    int64_t pg;
    #pragma omp parallel for schedule(static)
    for (pg = 0; pg < n_pages; pg++) s->mem[(size_t)pg * 4096] = 0;

    s->slot_of = (int *)malloc(sizeof(int) * (size_t)nl * ne);
    for (int k = 0; k < nl * ne; k++) s->slot_of[k] = -1;
    s->key_of = (int *)malloc(sizeof(int) * s->n_slots);
    s->prev   = (int *)malloc(sizeof(int) * s->n_slots);
    s->next   = (int *)malloc(sizeof(int) * s->n_slots);
    s->io_of  = (int *)malloc(sizeof(int) * s->n_slots);
    s->pin    = (uint32_t *)calloc(s->n_slots, sizeof(uint32_t));
    s->from_prefetch = (uint8_t *)calloc(s->n_slots, 1);
    for (int i = 0; i < s->n_slots; i++) { s->key_of[i] = -1; s->prev[i] = s->next[i] = -1; s->io_of[i] = -1; }
    s->head = s->tail = -1;
    s->epoch = 1;
    for (int i = 0; i < MAX_IO; i++) {
        s->ov[i].hEvent = CreateEventA(NULL, TRUE, FALSE, NULL);
        s->io_slot[i] = -1;
        s->io_free[i] = MAX_IO - 1 - i;
    }
    s->n_io_free = MAX_IO;
    return s;
}

void xs_close(expert_store *s) {
    if (!s) return;
    for (int sl = 0; sl < s->n_alloc; sl++) wait_io(s, sl);
    for (int i = 0; i < MAX_IO; i++) CloseHandle(s->ov[i].hEvent);
    for (int p = 0; p < s->n_parts; p++) CloseHandle(s->h[p]);
    free(s->h); free(s->p_start); free(s->p_end); free(s->p_skip);
    VirtualFree(s->mem, 0, MEM_RELEASE);
    free(s->slot_of); free(s->key_of); free(s->prev); free(s->next); free(s->io_of); free(s->pin);
    free(s->from_prefetch); free(s->L);
    free(s);
}

const xs_layer_desc *xs_layer(const expert_store *s, int layer) { return &s->L[layer]; }
int    xs_n_slots(const expert_store *s)    { return s->n_slots; }
size_t xs_slot_bytes(const expert_store *s) { return s->slot_bytes; }
xs_stats xs_get_stats(const expert_store *s) { return s->st; }

void xs_fetch(expert_store *s, int layer, const int *ids, int n, const uint8_t **ptrs) {
    const int base = layer * (int)s->hd.n_expert;
    s->epoch++;
    /* 1) quelli gia' presenti: segnali come in uso, cosi' non vengono scartati */
    for (int k = 0; k < n; k++) {
        const int sl = s->slot_of[base + ids[k]];
        if (sl < 0) continue;
        s->st.hits++;
        if (s->from_prefetch[sl]) { s->st.prefetch_used++; s->from_prefetch[sl] = 0; }
        s->pin[sl] = s->epoch;
        lru_remove(s, sl);
        lru_front(s, sl);
    }
    /* 2) i mancanti: tutte le letture partono insieme */
    for (int k = 0; k < n; k++)
        if (s->slot_of[base + ids[k]] < 0) { s->st.misses++; load(s, base + ids[k]); }
    /* 3) attesa e puntatori */
    double t0 = l2e_time();
    for (int k = 0; k < n; k++) {
        const int sl = s->slot_of[base + ids[k]];
        wait_io(s, sl);
        ptrs[k] = s->mem + (size_t)sl * s->slot_bytes;
    }
    s->st.t_wait += l2e_time() - t0;
}

double xs_warm(expert_store *s) {
    double t0 = l2e_time();
    const uint64_t b0 = s->st.bytes_read;
    const int total = (int)(s->hd.n_layer * s->hd.n_expert);
    for (int key = 0; key < total && s->n_alloc < s->n_slots; key++)
        if (s->slot_of[key] < 0) load(s, key);
    for (int sl = 0; sl < s->n_alloc; sl++) wait_io(s, sl);
    s->st.bytes_read = b0;
    return l2e_time() - t0;
}

void xs_prefetch(expert_store *s, int layer, const int *ids, int n) {
    const double t0 = l2e_time();
    const int base = layer * (int)s->hd.n_expert;
    for (int k = 0; k < n; k++) {
        if (s->slot_of[base + ids[k]] >= 0) continue;
        const int sl = load(s, base + ids[k]);
        s->from_prefetch[sl] = 1;
        s->st.prefetched++;
    }
    s->st.t_issue += l2e_time() - t0;
}
