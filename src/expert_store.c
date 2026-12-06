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
    HANDLE         h;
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
    if (!GetOverlappedResult(s->h, &s->ov[i], &got, TRUE)) die("lettura fallita");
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
    const uint64_t off = D->offset + (uint64_t)e * D->stride;
    OVERLAPPED *o = &s->ov[i];
    HANDLE ev = o->hEvent;
    memset(o, 0, sizeof(*o));
    o->hEvent = ev;
    o->Offset = (DWORD)off;
    o->OffsetHigh = (DWORD)(off >> 32);
    s->io_slot[i] = sl;
    s->io_of[sl] = i;
    s->io_seq[i] = s->seq++;
    if (!ReadFile(s->h, s->mem + (size_t)sl * s->slot_bytes, (DWORD)D->stride, NULL, o) &&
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

expert_store *xs_open(const char *path, const gguf_file *src, size_t cache_bytes) {
    FILE *fp = fopen(path, "rb");
    if (!fp) { fprintf(stderr, "expert_store: impossibile aprire %s\n", path); return NULL; }
    expert_store *s = (expert_store *)calloc(1, sizeof(expert_store));
    if (fread(&s->hd, sizeof(s->hd), 1, fp) != 1 || memcmp(s->hd.magic, XS_MAGIC, 8) != 0) {
        fprintf(stderr, "expert_store: %s non e' un file esperti\n", path); fclose(fp); free(s); return NULL;
    }
    const int nl = (int)s->hd.n_layer, ne = (int)s->hd.n_expert;
    s->L = (xs_layer_desc *)calloc((size_t)nl, sizeof(xs_layer_desc));
    if (fread(s->L, sizeof(xs_layer_desc), (size_t)nl, fp) != (size_t)nl) { fprintf(stderr, "expert_store: file troncato\n"); exit(1); }
    fclose(fp);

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

    s->h = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING,
                       FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, NULL);
    if (s->h == INVALID_HANDLE_VALUE) die("CreateFile");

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
    CloseHandle(s->h);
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
