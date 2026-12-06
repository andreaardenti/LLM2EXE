#pragma once
#include <stdint.h>
#include <stddef.h>

/* Tipi di tensore GGML che ci interessano (numerazione ufficiale ggml). */
enum ggml_type {
    GGML_TYPE_F32  = 0,
    GGML_TYPE_F16  = 1,
    GGML_TYPE_Q4_0 = 2,
    GGML_TYPE_Q8_0 = 8,
    GGML_TYPE_Q4_K = 12,
    GGML_TYPE_Q5_K = 13,
    GGML_TYPE_Q6_K = 14,
    GGML_TYPE_Q8_K = 15,
    GGML_TYPE_BF16 = 30,
};

/* Tipi dei valori nei metadati GGUF. */
enum gguf_vtype {
    GGUF_U8 = 0, GGUF_I8, GGUF_U16, GGUF_I16, GGUF_U32, GGUF_I32, GGUF_F32,
    GGUF_BOOL, GGUF_STRING, GGUF_ARRAY, GGUF_U64, GGUF_I64, GGUF_F64,
};

typedef struct {
    char       *key;
    uint32_t    type;        /* enum gguf_vtype */
    int64_t     i;           /* valore se intero/bool */
    double      f;           /* valore se float (anche gli interi vi sono copiati) */
    const char *str;         /* stringa (NON terminata da \0) */
    uint64_t    str_len;
    uint32_t    arr_type;    /* per gli array: tipo degli elementi */
    uint64_t    arr_len;
    const uint8_t *arr_data; /* inizio dei dati dell'array dentro il file mappato */
    const uint8_t *raw;      /* la voce intera (chiave, tipo, valore) nel file: per ricopiarla */
    uint64_t    raw_len;
} gguf_kv;

typedef struct {
    char          *name;
    int            n_dims;
    uint64_t       ne[4];    /* ne[0] = lunghezza di una riga (dimensione contigua) */
    uint32_t       type;     /* enum ggml_type */
    uint64_t       offset;   /* rispetto all'inizio della sezione dati */
    const uint8_t *data;     /* puntatore nel file mappato */
    size_t         nbytes;
    size_t         row_bytes;
    uint64_t       n_rows;   /* prodotto di ne[1..] */
} gguf_tensor;

#define GGUF_MAX_PARTS 64

typedef struct {
    char          *path;
    void          *hfile, *hmap;   /* HANDLE Windows (primo file) */
    const uint8_t *base;           /* primo file mappato */
    uint64_t       size;           /* dimensione del primo file */
    uint32_t       version;
    uint64_t       n_kv, n_tensors;
    gguf_kv       *kv;             /* metadati (dal primo file) */
    gguf_tensor   *tensors;        /* tensori di tutte le parti */
    uint64_t       alignment;
    uint64_t       data_offset;    /* offset nel primo file della sezione dati */
    /* modelli divisi in piu' file (nome-00001-of-0000N.gguf): le altre parti */
    int            n_parts;
    void          *part_hfile[GGUF_MAX_PARTS], *part_hmap[GGUF_MAX_PARTS];
    const uint8_t *part_base[GGUF_MAX_PARTS];
    uint64_t       total_size;     /* somma delle dimensioni di tutte le parti */
} gguf_file;

/* Apre e mappa in memoria (mmap) un file GGUF; se e' la prima parte di un
   modello diviso, apre anche le altre. 0 = ok. */
int  gguf_open(gguf_file *f, const char *path);
void gguf_close(gguf_file *f);

const gguf_kv     *gguf_find_kv(const gguf_file *f, const char *key);
const gguf_tensor *gguf_find_tensor(const gguf_file *f, const char *name);

int64_t gguf_get_int(const gguf_file *f, const char *key, int64_t def);
double  gguf_get_float(const gguf_file *f, const char *key, double def);
/* Copia la stringa in out (terminata da \0). Ritorna la lunghezza o -1. */
int     gguf_get_str(const gguf_file *f, const char *key, char *out, size_t outsz);

/* Proprieta' dei tipi ggml */
const char *ggml_type_name(uint32_t type);
int         ggml_block_size(uint32_t type);   /* elementi per blocco */
int         ggml_type_size(uint32_t type);    /* byte per blocco, 0 se non supportato */
size_t      ggml_row_size(uint32_t type, uint64_t ne0);
