#pragma once
#include <stdint.h>
#include <stddef.h>
#include "gguf.h"

/*
 * Esperti MoE su un file separato, letti dall'SSD solo quando servono.
 *
 * Formato del file (.l2ex), tutto little-endian:
 *   [0]      xs_header
 *   [64]     xs_layer_desc[n_layer]
 *   [allineato a 4096]  per ogni layer, per ogni esperto, un "record":
 *            [gate | up | down] (righe come nel GGUF), riempito fino a
 *            stride byte (multiplo di 4096).
 * L'allineamento a 4096 permette letture senza buffer del sistema operativo
 * (FILE_FLAG_NO_BUFFERING): i dati vanno dall'SSD direttamente nella nostra
 * cache, senza una seconda copia nella cache dei file di Windows.
 *
 * File diviso in parti (per siti con un limite alla dimensione dei file):
 *   nome-00001-of-0000N.l2ex ... nome-0000N-of-0000N.l2ex
 * Il contenuto e' lo stesso del file unico, tagliato tra un record e l'altro
 * (nessun record e' diviso tra due parti). La parte 1 e' l'inizio del file
 * unico, con n_parts nell'intestazione. Le altre iniziano con una pagina di
 * 4096 byte (xs_part_header) che dice quale tratto del file unico contengono.
 */

#define XS_MAGIC        "L2EXPRT1"
#define XS_PART_MAGIC   "L2EXPART"
#define XS_VERSION      1
#define XS_ALIGN        4096
#define XS_MAX_PARTS    999

typedef struct {
    char     magic[8];
    uint32_t version, n_layer, n_expert;
    uint32_t n_parts;         /* 0 o 1 = file unico */
    uint64_t source_size;     /* dimensione del GGUF di origine (controllo) */
    uint64_t data_offset;     /* inizio dei record */
    uint64_t pad[2];
} xs_header;                  /* 64 byte */

typedef struct {
    char     magic[8];        /* XS_PART_MAGIC */
    uint32_t part, n_parts;   /* part da 1 a n_parts */
    uint64_t source_size;     /* come nell'intestazione della parte 1 */
    uint64_t start, end;      /* tratto [start, end) del file unico */
} xs_part_header;             /* all'inizio di una pagina da XS_ALIGN byte */

typedef struct {
    uint64_t offset;          /* posizione del record dell'esperto 0 */
    uint64_t stride;          /* byte per record (multiplo di 4096) */
    uint64_t part_off[3];     /* gate, up, down dentro il record */
    uint32_t type[3], rows[3], cols[3], row_bytes[3];
} xs_layer_desc;              /* 88 byte */

enum { XS_GATE = 0, XS_UP = 1, XS_DOWN = 2 };

/* Nome della parte idx (1..n) a partire dal nome di una parte qualsiasi
   ("x-00001-of-00005.l2ex") o dal nome del file unico ("x.l2ex"). */
void xs_part_path(const char *path, int idx, int n, char *out, size_t out_size);

/* Dimensione del file unico: fine dell'ultimo record. */
uint64_t xs_total_size(const xs_header *h, const xs_layer_desc *L);

/* Legge intestazione e descrittori dei layer (L allocato con malloc) dalla
   parte 1 o dal file unico. 0 = ok; stampa il motivo se fallisce. */
int xs_read_header(const char *path, xs_header *h, xs_layer_desc **L);

typedef struct expert_store expert_store;

typedef struct {
    uint64_t hits, misses, prefetched, prefetch_used;
    uint64_t bytes_read;
    double   t_wait;          /* secondi passati ad aspettare l'SSD */
    double   t_issue;         /* secondi spesi ad avviare i prefetch */
} xs_stats;

/* Apre il file esperti con una cache di cache_bytes (0 = minimo indispensabile). */
expert_store *xs_open(const char *path, const gguf_file *src, size_t cache_bytes);
void xs_close(expert_store *s);

const xs_layer_desc *xs_layer(const expert_store *s, int layer);
int    xs_n_slots(const expert_store *s);
size_t xs_slot_bytes(const expert_store *s);

/*
 * Rende disponibili gli esperti ids[0..n) del layer: ptrs[k] punta al record
 * di ids[k] in RAM. I puntatori restano validi fino alla prossima xs_fetch.
 * Gli esperti mancanti vengono letti in parallelo (molte richieste in volo).
 */
void xs_fetch(expert_store *s, int layer, const int *ids, int n, const uint8_t **ptrs);

/* Avvia la lettura (senza aspettare) di esperti che probabilmente serviranno. */
void xs_prefetch(expert_store *s, int layer, const int *ids, int n);

/* Riempie la cache leggendo gli esperti in ordine (lettura sequenziale, alla
   massima velocita' dell'SSD). Utile quando la cache li contiene tutti o quasi.
   Ritorna i secondi impiegati. Non conta nelle statistiche di hit/miss. */
double xs_warm(expert_store *s);

xs_stats xs_get_stats(const expert_store *s);
