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

typedef struct {
    double t_attn, t_delta, t_moe, t_output;     /* tempi cumulati per profilo */
} model_timing;

typedef struct {
    model_config   c;
    gguf_file     *f;
    layer_weights *layers;
    const gguf_tensor *tok_embd, *output_norm, *output;

    int    max_ctx;
    int    n_attn_layers, n_rec_layers;
    float *k_cache, *v_cache;   /* [n_attn_layers][max_ctx][n_head_kv*head_dim] */
    float *ssm_state;           /* [n_rec][n_v_heads][head_v_dim][head_k_dim] */
    float *conv_state;          /* [n_rec][conv_kernel-1][conv_dim] */

    /* buffer di lavoro */
    float *x, *xn, *out, *tmp, *tmp2, *qkv, *z, *qfull, *att, *logits, *router, *ebuf;
    block_q8_K *xq, *hq;

    model_timing timing;
} model;

/* Carica il modello da un GGUF gia' aperto. max_ctx = lunghezza massima del contesto. */
model *model_load(gguf_file *f, int max_ctx);
void   model_free(model *m);
/* Azzera stati e cache (nuova conversazione). */
void   model_reset(model *m);
/* Elabora un token alla posizione pos; ritorna i logits (n_vocab float). */
float *model_forward(model *m, int32_t token, int pos);
