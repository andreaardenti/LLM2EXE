#pragma once
#include <stdint.h>
#include "gguf.h"
#include "quant.h"

/*
 * Modello qwen35moe (Qwen3.5 / Qwen3.6 MoE).
 *
 * Ogni layer: x += Mixer(RMSNorm(x));  x += MoE(RMSNorm(x))
 * Il Mixer e' di due tipi:
 *   - Gated DeltaNet (3 layer su 4): "attention lineare" con uno stato fisso
 *     per testa (matrice 128x128) aggiornato a ogni token. Costo costante.
 *   - Attention completa con gate (1 layer su 4): classica, con cache K/V.
 * Il MoE sceglie 8 esperti su 256 per token, piu' un esperto condiviso.
 *
 * Il forward lavora su blocchi di token: ogni peso letto dalla memoria viene
 * usato per tutti i token del blocco (fondamentale per elaborare il prompt).
 */

typedef struct {
    int   n_vocab, n_layer, n_embd;
    int   n_head, n_head_kv, head_dim, n_rot;    /* attention completa */
    float rope_base, rms_eps;
    int   n_expert, n_expert_used, expert_ff, shexp_ff;
    int   conv_kernel;                           /* DeltaNet */
    int   n_k_heads, n_v_heads, head_k_dim, head_v_dim;
    int   full_attn_interval;
} model_config;

typedef struct {
    int is_recurrent;
    int cache_idx;    /* indice nella cache K/V (attention) o negli stati (DeltaNet) */
    const gguf_tensor *attn_norm, *post_norm;
    /* attention completa */
    const gguf_tensor *wq, *wk, *wv, *wo, *q_norm, *k_norm;
    /* Gated DeltaNet */
    const gguf_tensor *wqkv, *wgate, *ssm_alpha, *ssm_beta, *ssm_conv1d, *ssm_dt, *ssm_a, *ssm_norm, *ssm_out;
    /* MoE */
    const gguf_tensor *gate_inp, *gate_exps, *up_exps, *down_exps;
    const gguf_tensor *gate_shexp, *up_shexp, *down_shexp, *gate_inp_shexp;
} layer_weights;

/* sotto-fasi per il profilo dettagliato */
enum { P_ATT_PROJ, P_ATT_CORE, P_ATT_OUT, P_DN_PROJ, P_DN_CONV, P_DN_REC, P_DN_OUT,
       P_MOE_ROUTER, P_MOE_IO, P_MOE_GATEUP, P_MOE_ACT, P_MOE_DOWN, P_MOE_COMB,
       P_GPU_STAGE, P_GPU_WAITUP, P_GPU_PROJ, P_COUNT };

typedef struct {
    double t_attn, t_delta, t_moe, t_output;     /* tempi cumulati per profilo */
    double sub[P_COUNT];
} model_timing;

extern const char *model_prof_names[P_COUNT];

typedef struct model_buffers model_buffers;

typedef struct {
    model_config   c;
    gguf_file     *f;
    layer_weights *layers;
    const gguf_tensor *tok_embd, *output_norm, *output;

    int    max_ctx, max_batch;
    int    n_attn_layers, n_rec_layers;
    float *k_cache, *v_cache;   /* [n_attn_layers][max_ctx][n_head_kv*head_dim] */
    float *ssm_state;           /* [n_rec][n_v_heads][head_v_dim][head_k_dim] */
    float *conv_state;          /* [n_rec][conv_kernel-1][conv_dim] */

    model_buffers *b;           /* buffer di lavoro, dimensionati su max_batch */
    model_timing   timing;

    struct expert_store *xs;    /* esperti da file separato (NULL = dal GGUF in memoria) */
    int  prefetch;              /* esperti da pre-caricare per il layer successivo (0 = no) */

    struct moe_gpu *gpu;        /* esperti MoE sulla GPU per i blocchi lunghi (NULL = solo CPU) */
    int  gpu_min_batch;         /* token minimi per usare la GPU */
} model;

enum { LOGITS_NONE = 0, LOGITS_LAST = 1, LOGITS_ALL = 2 };

/* Carica il modello. max_ctx = contesto massimo, max_batch = token per blocco. */
model *model_load(gguf_file *f, int max_ctx, int max_batch);
void   model_free(model *m);
/* Azzera gli stati ricorrenti (nuova conversazione). */
void   model_reset(model *m);

/*
 * Stato di una conversazione = cache K/V (per posizione) + stati ricorrenti
 * DeltaNet (ssm + conv, dimensione fissa). Gli stati ricorrenti non si possono
 * "accorciare": per tornare a una posizione precedente serve una copia salvata.
 */
size_t model_rec_state_bytes(const model *m);
void   model_rec_state_save(const model *m, void *dst);
void   model_rec_state_load(model *m, const void *src);
size_t model_kv_bytes(const model *m);   /* byte di k_cache (uguale per v_cache) */
/* 1 se il GGUF contiene gli esperti; 0 se e' un GGUF base (servono da --experts) */
int    model_has_experts(const model *m);

/*
 * Elabora n token (n <= max_batch) alle posizioni pos0 .. pos0+n-1.
 * logits_mode: LOGITS_LAST -> ritorna n_vocab float per l'ultimo token;
 *              LOGITS_ALL  -> ritorna n * n_vocab float; LOGITS_NONE -> NULL.
 */
float *model_forward_batch(model *m, const int32_t *tokens, int n, int pos0, int logits_mode);

/*
 * GPU per il prompt (Vulkan, src/gpu.h): gli esperti MoE dei blocchi di almeno
 * min_batch token si calcolano sulla GPU; i pesi passano dalla cache in RAM
 * alla memoria della GPU a gruppi, con la copia sovrapposta al calcolo.
 * device -1 = automatico. 0 = ok; se fallisce il modello resta solo CPU.
 */
int    model_gpu_init(model *m, int device, int min_batch);

/* Un solo token (generazione). */
float *model_forward(model *m, int32_t token, int pos);
