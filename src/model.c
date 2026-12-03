/*
 * Forward pass di qwen35moe, un token alla volta.
 * Riferimento: llama.cpp src/models/qwen35moe.cpp e delta-net-base.cpp (MIT).
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "model.h"
#include "util.h"

/* ================================================================ caricamento */

static const gguf_tensor *need_t(gguf_file *f, const char *fmt, int il) {
    char name[128];
    snprintf(name, sizeof(name), fmt, il);
    const gguf_tensor *t = gguf_find_tensor(f, name);
    if (!t) { fprintf(stderr, "model: manca il tensore %s\n", name); exit(1); }
    return t;
}

static int64_t kv_int(gguf_file *f, const char *key) {
    char full[128];
    snprintf(full, sizeof(full), "qwen35moe.%s", key);
    const gguf_kv *kv = gguf_find_kv(f, full);
    if (!kv) { fprintf(stderr, "model: manca il metadato %s\n", full); exit(1); }
    return kv->i;
}

static void *zalloc(size_t n) {
    void *p = l2e_alloc(n);
    memset(p, 0, n);
    return p;
}

model *model_load(gguf_file *f, int max_ctx) {
    char arch[64] = {0};
    gguf_get_str(f, "general.architecture", arch, sizeof(arch));
    if (strcmp(arch, "qwen35moe") != 0) {
        fprintf(stderr, "model: architettura '%s' non supportata (serve qwen35moe)\n", arch);
        return NULL;
    }
    model *m = (model *)calloc(1, sizeof(model));
    model_config *c = &m->c;
    m->f = f;
    c->n_layer       = (int)kv_int(f, "block_count");
    c->n_embd        = (int)kv_int(f, "embedding_length");
    c->n_head        = (int)kv_int(f, "attention.head_count");
    c->n_head_kv     = (int)kv_int(f, "attention.head_count_kv");
    c->head_dim      = (int)kv_int(f, "attention.key_length");
    c->n_rot         = (int)kv_int(f, "rope.dimension_count");
    c->rope_base     = (float)gguf_get_float(f, "qwen35moe.rope.freq_base", 10000.0);
    c->rms_eps       = (float)gguf_get_float(f, "qwen35moe.attention.layer_norm_rms_epsilon", 1e-6);
    c->n_expert      = (int)kv_int(f, "expert_count");
    c->n_expert_used = (int)kv_int(f, "expert_used_count");
    c->expert_ff     = (int)kv_int(f, "expert_feed_forward_length");
    c->shexp_ff      = (int)kv_int(f, "expert_shared_feed_forward_length");
    c->conv_kernel   = (int)kv_int(f, "ssm.conv_kernel");
    c->head_k_dim    = (int)kv_int(f, "ssm.state_size");
    c->n_k_heads     = (int)kv_int(f, "ssm.group_count");
    c->n_v_heads     = (int)kv_int(f, "ssm.time_step_rank");
    c->head_v_dim    = (int)kv_int(f, "ssm.inner_size") / c->n_v_heads;
    c->full_attn_interval = (int)gguf_get_int(f, "qwen35moe.full_attention_interval", 4);

    m->tok_embd    = need_t(f, "token_embd.weight", 0);
    m->output_norm = need_t(f, "output_norm.weight", 0);
    m->output      = need_t(f, "output.weight", 0);
    c->n_vocab     = (int)m->output->ne[1];

    m->layers = (layer_weights *)calloc((size_t)c->n_layer, sizeof(layer_weights));
    for (int il = 0; il < c->n_layer; il++) {
        layer_weights *L = &m->layers[il];
        L->is_recurrent = ((il + 1) % c->full_attn_interval) != 0;
        L->attn_norm = need_t(f, "blk.%d.attn_norm.weight", il);
        L->post_norm = need_t(f, "blk.%d.post_attention_norm.weight", il);
        if (L->is_recurrent) {
            L->cache_idx  = m->n_rec_layers++;
            L->wqkv       = need_t(f, "blk.%d.attn_qkv.weight", il);
            L->wgate      = need_t(f, "blk.%d.attn_gate.weight", il);
            L->ssm_alpha  = need_t(f, "blk.%d.ssm_alpha.weight", il);
            L->ssm_beta   = need_t(f, "blk.%d.ssm_beta.weight", il);
            L->ssm_conv1d = need_t(f, "blk.%d.ssm_conv1d.weight", il);
            L->ssm_dt     = need_t(f, "blk.%d.ssm_dt.bias", il);
            L->ssm_a      = need_t(f, "blk.%d.ssm_a", il);
            L->ssm_norm   = need_t(f, "blk.%d.ssm_norm.weight", il);
            L->ssm_out    = need_t(f, "blk.%d.ssm_out.weight", il);
        } else {
            L->cache_idx = m->n_attn_layers++;
            L->wq     = need_t(f, "blk.%d.attn_q.weight", il);
            L->wk     = need_t(f, "blk.%d.attn_k.weight", il);
            L->wv     = need_t(f, "blk.%d.attn_v.weight", il);
            L->wo     = need_t(f, "blk.%d.attn_output.weight", il);
            L->q_norm = need_t(f, "blk.%d.attn_q_norm.weight", il);
            L->k_norm = need_t(f, "blk.%d.attn_k_norm.weight", il);
        }
        L->gate_inp       = need_t(f, "blk.%d.ffn_gate_inp.weight", il);
        L->gate_exps      = need_t(f, "blk.%d.ffn_gate_exps.weight", il);
        L->up_exps        = need_t(f, "blk.%d.ffn_up_exps.weight", il);
        L->down_exps      = need_t(f, "blk.%d.ffn_down_exps.weight", il);
        L->gate_shexp     = need_t(f, "blk.%d.ffn_gate_shexp.weight", il);
        L->up_shexp       = need_t(f, "blk.%d.ffn_up_shexp.weight", il);
        L->down_shexp     = need_t(f, "blk.%d.ffn_down_shexp.weight", il);
        L->gate_inp_shexp = need_t(f, "blk.%d.ffn_gate_inp_shexp.weight", il);
    }

    /* cache e stati */
    m->max_ctx = max_ctx;
    const size_t kv_dim   = (size_t)c->n_head_kv * c->head_dim;
    const size_t conv_dim = (size_t)c->n_k_heads * c->head_k_dim * 2 + (size_t)c->n_v_heads * c->head_v_dim;
    m->k_cache    = zalloc(sizeof(float) * m->n_attn_layers * (size_t)max_ctx * kv_dim);
    m->v_cache    = zalloc(sizeof(float) * m->n_attn_layers * (size_t)max_ctx * kv_dim);
    m->ssm_state  = zalloc(sizeof(float) * m->n_rec_layers * (size_t)c->n_v_heads * c->head_v_dim * c->head_k_dim);
    m->conv_state = zalloc(sizeof(float) * m->n_rec_layers * (size_t)(c->conv_kernel - 1) * conv_dim);

    /* buffer: dimensionati sul massimo che serve */
    const size_t big = 16384;
    m->x      = zalloc(sizeof(float) * c->n_embd);
    m->xn     = zalloc(sizeof(float) * c->n_embd);
    m->out    = zalloc(sizeof(float) * c->n_embd);
    m->tmp    = zalloc(sizeof(float) * big);
    m->tmp2   = zalloc(sizeof(float) * big);
    m->qkv    = zalloc(sizeof(float) * big);
    m->z      = zalloc(sizeof(float) * big);
    m->qfull  = zalloc(sizeof(float) * big);
    m->att    = zalloc(sizeof(float) * (size_t)c->n_head * max_ctx);
    m->router = zalloc(sizeof(float) * c->n_expert);
    m->ebuf   = zalloc(sizeof(float) * big);
    m->logits = zalloc(sizeof(float) * c->n_vocab);
    m->xq     = zalloc(sizeof(block_q8_K) * (big / QK_K));
    m->hq     = zalloc(sizeof(block_q8_K) * (big / QK_K));
    return m;
}

void model_free(model *m) {
    if (!m) return;
    l2e_free(m->k_cache); l2e_free(m->v_cache); l2e_free(m->ssm_state); l2e_free(m->conv_state);
    l2e_free(m->x); l2e_free(m->xn); l2e_free(m->out); l2e_free(m->tmp); l2e_free(m->tmp2);
    l2e_free(m->qkv); l2e_free(m->z); l2e_free(m->qfull); l2e_free(m->att); l2e_free(m->router);
    l2e_free(m->ebuf); l2e_free(m->logits); l2e_free(m->xq); l2e_free(m->hq);
    free(m->layers);
    free(m);
}

void model_reset(model *m) {
    const model_config *c = &m->c;
    const size_t conv_dim = (size_t)c->n_k_heads * c->head_k_dim * 2 + (size_t)c->n_v_heads * c->head_v_dim;
    memset(m->ssm_state, 0, sizeof(float) * m->n_rec_layers * (size_t)c->n_v_heads * c->head_v_dim * c->head_k_dim);
    memset(m->conv_state, 0, sizeof(float) * m->n_rec_layers * (size_t)(c->conv_kernel - 1) * conv_dim);
}

/* ============================================================ blocchi base */

static inline const float *F(const gguf_tensor *t) { return (const float *)t->data; }

static void rmsnorm(float *o, const float *x, const float *w, int n, float eps) {
    double ss = 0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * x[i];
    const float s = 1.0f / sqrtf((float)(ss / n) + eps);
    for (int i = 0; i < n; i++) o[i] = x[i] * s * w[i];
}

static inline float silu(float x)     { return x / (1.0f + expf(-x)); }
static inline float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float softplus(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

/* Modalita' di debug L2E_EXACT=1: pesi dequantizzati in float, attivazioni non quantizzate. */
static int exact_mode(void) {
    static int v = -1;
    if (v < 0) v = getenv("L2E_EXACT") ? atoi(getenv("L2E_EXACT")) : 0;
    return v;
}

static void matvec_exact(uint32_t type, const uint8_t *w, size_t row_bytes, int rows, int cols, const float *x, float *y) {
    #pragma omp parallel
    {
        float *row = (float *)malloc(sizeof(float) * (size_t)cols);
        int r;
        #pragma omp for
        for (r = 0; r < rows; r++) {
            dequantize_row(type, w + (size_t)r * row_bytes, row, cols);
            double s = 0;
            for (int i = 0; i < cols; i++) s += (double)row[i] * x[i];
            y[r] = (float)s;
        }
        free(row);
    }
}

/* y = W x. xq e' x gia' quantizzato in Q8_K (usato con pesi quantizzati). */
static void linear(const gguf_tensor *W, const float *x, const block_q8_K *xq, float *y) {
    if (exact_mode() && W->type != GGML_TYPE_F32)
        matvec_exact(W->type, W->data, W->row_bytes, (int)W->ne[1], (int)W->ne[0], x, y);
    else if (W->type == GGML_TYPE_F32)
        matvec(W->type, W->data, W->row_bytes, (int64_t)W->ne[1], (int64_t)W->ne[0], x, y);
    else
        matvec_q8(W->type, W->data, W->row_bytes, (int64_t)W->ne[1], (int64_t)W->ne[0], xq, y);
}

/* Esperto e di un tensore 3D [cols, rows, n_expert] */
static void linear_expert(const gguf_tensor *W, int e, const float *x, const block_q8_K *xq, float *y) {
    const size_t expert_bytes = W->row_bytes * (size_t)W->ne[1];
    const uint8_t *w = W->data + (size_t)e * expert_bytes;
    if (exact_mode())
        matvec_exact(W->type, w, W->row_bytes, (int)W->ne[1], (int)W->ne[0], x, y);
    else
        matvec_q8(W->type, w, W->row_bytes, (int64_t)W->ne[1], (int64_t)W->ne[0], xq, y);
}

/* RoPE in stile NEOX sulle prime n_rot dimensioni: coppie (i, i + n_rot/2) */
static void rope_neox(float *v, int n_rot, int pos, float base) {
    const int half = n_rot / 2;
    for (int i = 0; i < half; i++) {
        const float theta = (float)pos * powf(base, -2.0f * (float)i / (float)n_rot);
        const float cs = cosf(theta), sn = sinf(theta);
        const float x0 = v[i], x1 = v[i + half];
        v[i]        = x0 * cs - x1 * sn;
        v[i + half] = x0 * sn + x1 * cs;
    }
}

/* ======================================================== attention completa */

static void attention(model *m, const layer_weights *L, int pos) {
    const model_config *c = &m->c;
    const int hd = c->head_dim, nh = c->n_head, nkv = c->n_head_kv;
    const int kv_dim = nkv * hd;
    const int group = nh / nkv;
    float *kc = m->k_cache + ((size_t)L->cache_idx * m->max_ctx + pos) * kv_dim;
    float *vc = m->v_cache + ((size_t)L->cache_idx * m->max_ctx + pos) * kv_dim;

    quantize_row_q8_K(m->xn, m->xq, c->n_embd);
    linear(L->wq, m->xn, m->xq, m->qfull);   /* per testa: [q(256) | gate(256)] */
    linear(L->wk, m->xn, m->xq, kc);
    linear(L->wv, m->xn, m->xq, vc);

    /* norme per testa e RoPE */
    float *q = m->tmp;                        /* [nh][hd] */
    for (int h = 0; h < nh; h++) {
        rmsnorm(q + h * hd, m->qfull + h * 2 * hd, F(L->q_norm), hd, c->rms_eps);
        rope_neox(q + h * hd, c->n_rot, pos, c->rope_base);
    }
    for (int h = 0; h < nkv; h++) {
        rmsnorm(kc + h * hd, kc + h * hd, F(L->k_norm), hd, c->rms_eps);
        rope_neox(kc + h * hd, c->n_rot, pos, c->rope_base);
    }

    const float scale = 1.0f / sqrtf((float)hd);
    const float *kbase = m->k_cache + (size_t)L->cache_idx * m->max_ctx * kv_dim;
    const float *vbase = m->v_cache + (size_t)L->cache_idx * m->max_ctx * kv_dim;
    float *o = m->tmp2;                       /* [nh][hd] */
    int h;
    #pragma omp parallel for schedule(static)
    for (h = 0; h < nh; h++) {
        const int kvh = h / group;            /* GQA: 8 teste Q per ogni testa K/V */
        const float *qh = q + h * hd;
        float *att = m->att + (size_t)h * m->max_ctx;
        float mx = -INFINITY;
        for (int t = 0; t <= pos; t++) {
            att[t] = vec_dot_f32(hd, qh, kbase + (size_t)t * kv_dim + kvh * hd) * scale;
            if (att[t] > mx) mx = att[t];
        }
        float sum = 0;
        for (int t = 0; t <= pos; t++) { att[t] = expf(att[t] - mx); sum += att[t]; }
        float *oh = o + h * hd;
        memset(oh, 0, sizeof(float) * hd);
        for (int t = 0; t <= pos; t++) {
            const float p = att[t] / sum;
            const float *vt = vbase + (size_t)t * kv_dim + kvh * hd;
            for (int d = 0; d < hd; d++) oh[d] += p * vt[d];
        }
        const float *gate = m->qfull + h * 2 * hd + hd;
        for (int d = 0; d < hd; d++) oh[d] *= sigmoidf(gate[d]);
    }

    quantize_row_q8_K(o, m->hq, nh * hd);
    linear(L->wo, o, m->hq, m->out);
}

/* ============================================================ Gated DeltaNet */

static void delta_net(model *m, const layer_weights *L) {
    const model_config *c = &m->c;
    const int dk = c->head_k_dim, dv = c->head_v_dim;
    const int nk = c->n_k_heads, nv = c->n_v_heads;
    const int key_dim = nk * dk, value_dim = nv * dv;
    const int conv_dim = 2 * key_dim + value_dim;
    const int K = c->conv_kernel;

    quantize_row_q8_K(m->xn, m->xq, c->n_embd);
    linear(L->wqkv, m->xn, m->xq, m->qkv);     /* [q | k | v] = 2048 + 2048 + 4096 */
    linear(L->wgate, m->xn, m->xq, m->z);      /* gate z, 4096 */
    float beta[64], alpha[64];
    linear(L->ssm_beta, m->xn, m->xq, beta);
    linear(L->ssm_alpha, m->xn, m->xq, alpha);

    /* convoluzione causale (kernel 4) per canale, poi SiLU.
       Lo stato conserva gli ultimi K-1 ingressi, dal piu' vecchio. */
    float *cs = m->conv_state + (size_t)L->cache_idx * (K - 1) * conv_dim;
    const float *w = F(L->ssm_conv1d);         /* [conv_dim][K] */
    float *y = m->tmp;
    for (int ch = 0; ch < conv_dim; ch++) {
        float s = w[ch * K + (K - 1)] * m->qkv[ch];
        for (int k = 0; k < K - 1; k++) s += w[ch * K + k] * cs[k * conv_dim + ch];
        y[ch] = silu(s);
    }
    for (int k = 0; k < K - 2; k++) memcpy(cs + k * conv_dim, cs + (k + 1) * conv_dim, sizeof(float) * conv_dim);
    memcpy(cs + (K - 2) * conv_dim, m->qkv, sizeof(float) * conv_dim);

    float *q = y, *k = y + key_dim, *v = y + 2 * key_dim;

    /* normalizzazione L2 di q e k per testa */
    for (int h = 0; h < 2 * nk; h++) {
        float *p = y + h * dk;
        double ss = 0;
        for (int i = 0; i < dk; i++) ss += (double)p[i] * p[i];
        const float inv = 1.0f / sqrtf((float)ss + c->rms_eps);
        for (int i = 0; i < dk; i++) p[i] *= inv;
    }

    const float scale = 1.0f / sqrtf((float)dv);
    const float *dt_bias = F(L->ssm_dt), *ssm_a = F(L->ssm_a), *norm_w = F(L->ssm_norm);
    float *S_all = m->ssm_state + (size_t)L->cache_idx * nv * dv * dk;
    float *o_all = m->tmp2;
    int h;
    #pragma omp parallel for schedule(static)
    for (h = 0; h < nv; h++) {
        /* Teste V "a mosaico": il convertitore GGUF riordina le teste V in modo che
           la testa h usi la testa K h % nk (in HuggingFace sarebbe h / 2). */
        const int kh = h % nk;
        const float *qh = q + kh * dk, *kh_ = k + kh * dk, *vh = v + h * dv;
        const float b     = sigmoidf(beta[h]);
        const float decay = expf(softplus(alpha[h] + dt_bias[h]) * ssm_a[h]);
        float *S = S_all + (size_t)h * dv * dk;  /* S[j][i]: j = valore, i = chiave */
        float *o = o_all + h * dv;
        for (int j = 0; j < dv; j++) {
            float *Sj = S + (size_t)j * dk;
            for (int i = 0; i < dk; i++) Sj[i] *= decay;                 /* oblio */
            const float kv = vec_dot_f32(dk, Sj, kh_);                    /* cosa ricorda per k */
            const float delta = (vh[j] - kv) * b;                         /* regola delta */
            for (int i = 0; i < dk; i++) Sj[i] += delta * kh_[i];         /* scrittura */
            o[j] = vec_dot_f32(dk, Sj, qh) * scale;                       /* lettura con q */
        }
        /* RMSNorm con gate: norm(o) * w * silu(z) */
        double ss = 0;
        for (int j = 0; j < dv; j++) ss += (double)o[j] * o[j];
        const float inv = 1.0f / sqrtf((float)(ss / dv) + c->rms_eps);
        const float *zh = m->z + h * dv;
        for (int j = 0; j < dv; j++) o[j] = o[j] * inv * norm_w[j] * silu(zh[j]);
    }

    quantize_row_q8_K(o_all, m->hq, value_dim);
    linear(L->ssm_out, o_all, m->hq, m->out);
}

/* ======================================================================= MoE */

static void swiglu_expert(const gguf_tensor *G, const gguf_tensor *U, const gguf_tensor *D, int e,
                          const float *x, const block_q8_K *xq, float *g, float *u, block_q8_K *hq, float *out) {
    const int ff = (int)G->ne[1];
    if (e >= 0) { linear_expert(G, e, x, xq, g); linear_expert(U, e, x, xq, u); }
    else        { linear(G, x, xq, g);           linear(U, x, xq, u); }
    for (int i = 0; i < ff; i++) g[i] = silu(g[i]) * u[i];
    quantize_row_q8_K(g, hq, ff);
    if (e >= 0) linear_expert(D, e, g, hq, out);
    else        linear(D, g, hq, out);
}

static void moe(model *m, const layer_weights *L) {
    const model_config *c = &m->c;
    const int n = c->n_embd, ne = c->n_expert, nu = c->n_expert_used;

    /* router: softmax sui 256 esperti, si tengono gli 8 migliori e si rinormalizza */
    linear(L->gate_inp, m->xn, NULL, m->router);
    int   sel[64];
    float wsel[64];
    for (int s = 0; s < nu; s++) {
        int best = -1;
        for (int e = 0; e < ne; e++) {
            int taken = 0;
            for (int t = 0; t < s; t++) taken |= sel[t] == e;
            if (!taken && (best < 0 || m->router[e] > m->router[best])) best = e;
        }
        sel[s] = best;
    }
    float mx = m->router[sel[0]], sum = 0;
    for (int s = 0; s < nu; s++) { wsel[s] = expf(m->router[sel[s]] - mx); sum += wsel[s]; }
    for (int s = 0; s < nu; s++) wsel[s] /= sum;

    quantize_row_q8_K(m->xn, m->xq, n);
    float *g = m->ebuf, *u = m->ebuf + 4096, *d = m->ebuf + 8192;
    memset(m->out, 0, sizeof(float) * n);
    for (int s = 0; s < nu; s++) {
        swiglu_expert(L->gate_exps, L->up_exps, L->down_exps, sel[s], m->xn, m->xq, g, u, m->hq, d);
        for (int i = 0; i < n; i++) m->out[i] += wsel[s] * d[i];
    }

    /* esperto condiviso, pesato da sigmoid(w . x) */
    swiglu_expert(L->gate_shexp, L->up_shexp, L->down_shexp, -1, m->xn, m->xq, g, u, m->hq, d);
    const float sg = sigmoidf(vec_dot_f32(n, F(L->gate_inp_shexp), m->xn));
    for (int i = 0; i < n; i++) m->out[i] += sg * d[i];
}

/* ================================================================== forward */

float *model_forward(model *m, int32_t token, int pos) {
    const model_config *c = &m->c;
    const int n = c->n_embd;
    if (pos >= m->max_ctx) { fprintf(stderr, "model: contesto pieno (%d)\n", m->max_ctx); exit(1); }

    dequantize_row(m->tok_embd->type, m->tok_embd->data + (size_t)token * m->tok_embd->row_bytes, m->x, n);

    for (int il = 0; il < c->n_layer; il++) {
        const layer_weights *L = &m->layers[il];
        double t0 = l2e_time();
        rmsnorm(m->xn, m->x, F(L->attn_norm), n, c->rms_eps);
        if (L->is_recurrent) delta_net(m, L);
        else                 attention(m, L, pos);
        for (int i = 0; i < n; i++) m->x[i] += m->out[i];
        double t1 = l2e_time();
        if (L->is_recurrent) m->timing.t_delta += t1 - t0; else m->timing.t_attn += t1 - t0;

        rmsnorm(m->xn, m->x, F(L->post_norm), n, c->rms_eps);
        moe(m, L);
        for (int i = 0; i < n; i++) m->x[i] += m->out[i];
        m->timing.t_moe += l2e_time() - t1;
    }

    double t0 = l2e_time();
    rmsnorm(m->xn, m->x, F(m->output_norm), n, c->rms_eps);
    quantize_row_q8_K(m->xn, m->xq, n);
    linear(m->output, m->xn, m->xq, m->logits);
    m->timing.t_output += l2e_time() - t0;
    return m->logits;
}
