#pragma once
#include <stddef.h>
#include <stdint.h>

/*
 * GPU opzionale via Vulkan (src/gpu_vk.c). vulkan-1.dll si carica solo se
 * c'e': senza GPU o senza driver gpu_init fallisce e il motore resta sulla CPU.
 * Compilato senza Vulkan SDK, il modulo e' gpu_stub.c (gpu_init fallisce sempre).
 *
 * Le operazioni si registrano tra gpu_begin e gpu_end, che le invia alla GPU
 * e ne aspetta la fine. Dentro un gruppo le operazioni sono eseguite in ordine.
 */

typedef struct gpu_buf gpu_buf;

typedef struct {
    char     name[256];
    int      discrete;        /* 1 = scheda dedicata, 0 = integrata */
    uint64_t vram;            /* memoria della GPU (heap device-local piu' grande) */
    uint32_t subgroup;
    int      int_dot;         /* prodotto int8 accelerato */
} gpu_info;

/* device: -1 = la prima scheda dedicata, altrimenti l'indice di Vulkan.
   Le GPU integrate non si usano mai: senza scheda dedicata fallisce.
   0 = ok. Stampa su stderr il motivo se fallisce. */
int  gpu_init(int device);
void gpu_shutdown(void);
int  gpu_list(void);          /* stampa le GPU disponibili, ritorna quante */
const gpu_info *gpu_get_info(void);

/* host = 1: memoria visibile dalla CPU (per caricare/scaricare dati),
   host = 0: memoria della GPU */
gpu_buf *gpu_alloc(size_t bytes, int host);
void     gpu_free(gpu_buf *b);
void    *gpu_map(gpu_buf *b);           /* solo per host = 1 */
size_t   gpu_size(const gpu_buf *b);

void gpu_begin(void);
void gpu_end(void);                     /* invia e aspetta */
double gpu_end_timed(void);             /* come gpu_end, ritorna i secondi sulla GPU */

/* Esecuzione asincrona. gpu_submit invia il gruppo senza aspettare e ritorna
   il suo numero; gpu_wait(t) aspetta che il gruppo t sia finito. I gruppi si
   eseguono nell'ordine di invio e ognuno vede i risultati dei precedenti.
   Fino a 4 gruppi possono essere in volo. */
uint64_t gpu_submit(void);
void     gpu_wait(uint64_t t);

/* Copia sulla coda di trasferimento (in parallelo al calcolo, se la GPU ha un
   motore di copia): parte dopo il gruppo di calcolo 'after' (0 = subito) e
   ritorna il suo numero. gpu_after_upload(u) fa aspettare la copia u al gruppo
   in registrazione; gpu_wait_upload(u) la aspetta dalla CPU. */
uint64_t gpu_upload(gpu_buf *dst, size_t dst_off, gpu_buf *src, size_t src_off, size_t bytes, uint64_t after);
void     gpu_after_upload(uint64_t u);
void     gpu_wait_upload(uint64_t u);
/* senza aspettare: 1 se il gruppo t / la copia u sono finiti */
int      gpu_done(uint64_t t);
int      gpu_upload_done(uint64_t u);

/* Di norma dopo ogni operazione c'e' una barriera (la successiva ne vede i
   risultati). Con gpu_set_auto_barrier(0) le operazioni seguenti possono
   girare insieme (es. i prodotti di esperti diversi): poi gpu_barrier() prima
   di leggerne i risultati. gpu_begin rimette le barriere automatiche. */
void gpu_set_auto_barrier(int on);
void gpu_barrier(void);

void gpu_copy(gpu_buf *dst, size_t dst_off, gpu_buf *src, size_t src_off, size_t bytes);

/* dequantizza rows righe di cols valori (type ggml) in float */
void gpu_dequant(uint32_t type, gpu_buf *w, size_t w_off, size_t row_bytes, int rows, int cols,
                 gpu_buf *y, size_t y_off_floats);

/* Y[n][m] = W[m][:] . X[n][:]  per m < M, n < N (W quantizzato, X e Y in float) */
void gpu_matmul(uint32_t type, gpu_buf *w, size_t w_off, size_t row_bytes, int M, int K,
                gpu_buf *x, size_t x_off, size_t x_stride, int N,
                gpu_buf *y, size_t y_off, size_t y_stride);

/* come gpu_matmul per pochi token (N <= 4, generazione): limitato dalla banda */
void gpu_matvec(uint32_t type, gpu_buf *w, size_t w_off, size_t row_bytes, int M, int K,
                gpu_buf *x, size_t x_off, size_t x_stride, int N,
                gpu_buf *y, size_t y_off, size_t y_stride);

/* Prodotto int8 (solo se gpu_info.int_dot): prima si quantizzano le
   attivazioni a blocchi da 32 (xq: K/4 int per token, xd: K/32 vec2 per token),
   poi gpu_matmul_q8 usa i token x_tok0 .. x_tok0+N-1 di xq/xd. */
void gpu_quantize_x(gpu_buf *x, size_t x_off, size_t x_stride, int K, int N, gpu_buf *xq, gpu_buf *xd);
/* come sopra, ma la riga r di uscita e' il token idx[r] (uint32) di X */
void gpu_quantize_rows(gpu_buf *x, size_t x_stride, int K, int N, gpu_buf *idx, gpu_buf *xq, gpu_buf *xd);
/* MoE: righe [gate | up] da 2*ff float; quantizza silu(gate) * up delle righe
   row0 .. row0+N-1 nelle stesse righe di xq/xd */
void gpu_swiglu_quantize(gpu_buf *gu, int ff, int row0, int N, gpu_buf *xq, gpu_buf *xd);
/* MoE: out[t][:] = sum_s w[t*nu+s] * d[slot_of[t*nu+s]][:]  (slot_of uint32, E multiplo di 4) */
void gpu_moe_combine(gpu_buf *d, int E, gpu_buf *slot_of, gpu_buf *w, int n, int nu, gpu_buf *out);
void gpu_matmul_q8(uint32_t type, gpu_buf *w, size_t w_off, size_t row_bytes, int M, int K,
                   gpu_buf *xq, gpu_buf *xd, int x_tok0, int N,
                   gpu_buf *y, size_t y_off, size_t y_stride);

/* 1 se il tipo ggml e' gestito dagli shader */
int gpu_type_ok(uint32_t type);
