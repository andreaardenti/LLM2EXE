/*
 * Forward pass di qwen35moe su blocchi di token.
 * Riferimento: llama.cpp src/models/qwen35moe.cpp e delta-net-base.cpp (MIT).
 */
#include <immintrin.h>
#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "expert_store.h"
#include "gpu.h"
#include "model.h"
#include "util.h"

/* ============================================================ buffer */

struct model_buffers {
    int    bpr;                          /* blocchi Q8_K per riga di n_embd */
    float *x, *xn, *out;                 /* [B][n_embd] */
    block_q8_K *xq;                      /* [B][bpr] */
    float *qfull, *q;                    /* attention: [B][2*nh*hd], [B][nh*hd] */
    float *ao;  block_q8_K *aoq;         /* uscita mixer: [B][4096] */
    float *qkv, *conv, *z;               /* DeltaNet: [B][conv_dim], [B][conv_dim], [B][value_dim] */
    float *beta, *alpha;                 /* [B][n_v_heads] */
    float *att;                          /* punteggi attention: [thread][max_ctx] */
    float *router;                       /* [B][n_expert] */
    int   *sel, *slot_of;  float *wsel;  /* [B][n_used] */
    int   *slot_tok;                     /* [B*n_used] */
    block_q8_K *xe;  float *xef;         /* ingressi raccolti per esperto: [B*n_used][...] */
    float *g, *u, *d;  block_q8_K *hq;   /* [B*n_used][ff], [B*n_used][n_embd] */
    float *sg, *su, *sd; block_q8_K *shq;/* esperto condiviso: [B][ff], [B][n_embd] */
    float *logits;                       /* [B][n_vocab] */
    float *pf_x, *pf_r;                  /* prefetch: [B][n_embd], [B][n_expert] */
};

struct moe_gpu;
static void moe_gpu_free(struct moe_gpu *g);
/* una proiezione da fare sulla GPU: y[t][0..rows) = W . x[t] */
typedef struct { const gguf_tensor *W; float *y; size_t y_stride; } gproj;
static int gpu_proj(model *m, const float *x, int n, int K, const gproj *P, int np);

static void *zalloc(size_t n) {
    void *p = l2e_alloc(n);
    memset(p, 0, n);
    return p;
}

/* ================================================================ caricamento */

static const gguf_tensor *need_t(gguf_file *f, const char *fmt, int il) {
    char name[128];
    snprintf(name, sizeof(name), fmt, il);
    const gguf_tensor *t = gguf_find_tensor(f, name);
    if (!t) { fprintf(stderr, "model: manca il tensore %s\n", name); exit(1); }
    return t;
}

/* come need_t, ma il tensore puo' mancare (GGUF base senza esperti) */
static const gguf_tensor *opt_t(gguf_file *f, const char *fmt, int il) {
    char name[128];
    snprintf(name, sizeof(name), fmt, il);
    return gguf_find_tensor(f, name);
}

static int64_t kv_int(gguf_file *f, const char *key) {
    char full[128];
    snprintf(full, sizeof(full), "qwen35moe.%s", key);
    const gguf_kv *kv = gguf_find_kv(f, full);
    if (!kv) { fprintf(stderr, "model: manca il metadato %s\n", full); exit(1); }
    return kv->i;
}

static int conv_dim_of(const model_config *c) {
    return 2 * c->n_k_heads * c->head_k_dim + c->n_v_heads * c->head_v_dim;
}

model *model_load(gguf_file *f, int max_ctx, int max_batch) {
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
        /* nel GGUF base mancano: allora vengono dal file esperti (--experts) */
        L->gate_exps      = opt_t(f, "blk.%d.ffn_gate_exps.weight", il);
        L->up_exps        = opt_t(f, "blk.%d.ffn_up_exps.weight", il);
        L->down_exps      = opt_t(f, "blk.%d.ffn_down_exps.weight", il);
        L->gate_shexp     = need_t(f, "blk.%d.ffn_gate_shexp.weight", il);
        L->up_shexp       = need_t(f, "blk.%d.ffn_up_shexp.weight", il);
        L->down_shexp     = need_t(f, "blk.%d.ffn_down_shexp.weight", il);
        L->gate_inp_shexp = need_t(f, "blk.%d.ffn_gate_inp_shexp.weight", il);
    }

    /* cache e stati */
    m->max_ctx = max_ctx;
    m->max_batch = max_batch;
    const size_t kv_dim = (size_t)c->n_head_kv * c->head_dim;
    const size_t cdim   = (size_t)conv_dim_of(c);
    m->k_cache    = zalloc(sizeof(float) * m->n_attn_layers * (size_t)max_ctx * kv_dim);
    m->v_cache    = zalloc(sizeof(float) * m->n_attn_layers * (size_t)max_ctx * kv_dim);
    m->ssm_state  = zalloc(sizeof(float) * m->n_rec_layers * (size_t)c->n_v_heads * c->head_v_dim * c->head_k_dim);
    m->conv_state = zalloc(sizeof(float) * m->n_rec_layers * (size_t)(c->conv_kernel - 1) * cdim);

    /* buffer di lavoro */
    model_buffers *b = (model_buffers *)calloc(1, sizeof(model_buffers));
    m->b = b;
    const size_t B = (size_t)max_batch, E = (size_t)c->n_embd;
    const size_t BU = B * (size_t)c->n_expert_used;
    const size_t ff = (size_t)(c->expert_ff > c->shexp_ff ? c->expert_ff : c->shexp_ff);
    const size_t mix = (size_t)c->n_head * c->head_dim > (size_t)c->n_v_heads * c->head_v_dim
                     ? (size_t)c->n_head * c->head_dim : (size_t)c->n_v_heads * c->head_v_dim;
    b->bpr     = (int)(E / QK_K);
    b->x       = zalloc(sizeof(float) * B * E);
    b->xn      = zalloc(sizeof(float) * B * E);
    b->out     = zalloc(sizeof(float) * B * E);
    b->xq      = zalloc(sizeof(block_q8_K) * B * b->bpr);
    b->qfull   = zalloc(sizeof(float) * B * 2 * (size_t)c->n_head * c->head_dim);
    b->q       = zalloc(sizeof(float) * B * (size_t)c->n_head * c->head_dim);
    b->ao      = zalloc(sizeof(float) * B * mix);
    b->aoq     = zalloc(sizeof(block_q8_K) * B * (mix / QK_K));
    b->qkv     = zalloc(sizeof(float) * B * cdim);
    b->conv    = zalloc(sizeof(float) * B * cdim);
    b->z       = zalloc(sizeof(float) * B * (size_t)c->n_v_heads * c->head_v_dim);
    b->beta    = zalloc(sizeof(float) * B * (size_t)c->n_v_heads);
    b->alpha   = zalloc(sizeof(float) * B * (size_t)c->n_v_heads);
    b->att     = zalloc(sizeof(float) * (size_t)omp_get_max_threads() * (size_t)max_ctx);
    b->router  = zalloc(sizeof(float) * B * (size_t)c->n_expert);
    b->sel     = zalloc(sizeof(int) * BU);
    b->slot_of = zalloc(sizeof(int) * BU);
    b->wsel    = zalloc(sizeof(float) * BU);
    b->slot_tok= zalloc(sizeof(int) * BU);
    b->xe      = zalloc(sizeof(block_q8_K) * BU * b->bpr);
    b->xef     = zalloc(sizeof(float) * BU * E);
    b->g       = zalloc(sizeof(float) * BU * ff);
    b->u       = zalloc(sizeof(float) * BU * ff);
    b->hq      = zalloc(sizeof(block_q8_K) * BU * (ff / QK_K));
    b->d       = zalloc(sizeof(float) * BU * E);
    b->sg      = zalloc(sizeof(float) * B * ff);
    b->su      = zalloc(sizeof(float) * B * ff);
    b->shq     = zalloc(sizeof(block_q8_K) * B * (ff / QK_K));
    b->sd      = zalloc(sizeof(float) * B * E);
    b->logits  = zalloc(sizeof(float) * B * (size_t)c->n_vocab);
    b->pf_x    = zalloc(sizeof(float) * B * E);
    b->pf_r    = zalloc(sizeof(float) * B * (size_t)c->n_expert);
    return m;
}

void model_free(model *m) {
    if (!m) return;
    model_buffers *b = m->b;
    void *bufs[] = { b->x, b->xn, b->out, b->xq, b->qfull, b->q, b->ao, b->aoq, b->qkv, b->conv, b->z,
                     b->beta, b->alpha, b->att, b->router, b->sel, b->slot_of, b->wsel, b->slot_tok,
                     b->xe, b->xef, b->g, b->u, b->hq, b->d, b->sg, b->su, b->shq, b->sd, b->logits,
                     b->pf_x, b->pf_r };
    for (size_t i = 0; i < sizeof(bufs) / sizeof(bufs[0]); i++) l2e_free(bufs[i]);
    free(b);
    if (m->gpu) { moe_gpu_free(m->gpu); gpu_shutdown(); }
    l2e_free(m->k_cache); l2e_free(m->v_cache); l2e_free(m->ssm_state); l2e_free(m->conv_state);
    free(m->layers);
    free(m);
}

static size_t ssm_bytes(const model *m) {
    const model_config *c = &m->c;
    return sizeof(float) * m->n_rec_layers * (size_t)c->n_v_heads * c->head_v_dim * c->head_k_dim;
}
static size_t conv_bytes(const model *m) {
    return sizeof(float) * m->n_rec_layers * (size_t)(m->c.conv_kernel - 1) * conv_dim_of(&m->c);
}
size_t model_rec_state_bytes(const model *m) { return ssm_bytes(m) + conv_bytes(m); }
void model_rec_state_save(const model *m, void *dst) {
    memcpy(dst, m->ssm_state, ssm_bytes(m));
    memcpy((char *)dst + ssm_bytes(m), m->conv_state, conv_bytes(m));
}
void model_rec_state_load(model *m, const void *src) {
    memcpy(m->ssm_state, src, ssm_bytes(m));
    memcpy(m->conv_state, (const char *)src + ssm_bytes(m), conv_bytes(m));
}
int model_has_experts(const model *m) {
    for (int il = 0; il < m->c.n_layer; il++) {
        const layer_weights *L = &m->layers[il];
        if (!L->gate_exps || !L->up_exps || !L->down_exps) return 0;
    }
    return 1;
}

size_t model_kv_bytes(const model *m) {
    return sizeof(float) * m->n_attn_layers * (size_t)m->max_ctx * m->c.n_head_kv * m->c.head_dim;
}

void model_reset(model *m) {
    const model_config *c = &m->c;
    memset(m->ssm_state, 0, sizeof(float) * m->n_rec_layers * (size_t)c->n_v_heads * c->head_v_dim * c->head_k_dim);
    memset(m->conv_state, 0, sizeof(float) * m->n_rec_layers * (size_t)(c->conv_kernel - 1) * conv_dim_of(c));
}

/* ============================================================ blocchi base */

static inline const float *F(const gguf_tensor *t) { return (const float *)t->data; }

const char *model_prof_names[P_COUNT] = {
    "att proiezioni", "att nucleo", "att uscita", "DN proiezioni", "DN conv+norm", "DN ricorrenza", "DN uscita",
    "MoE router+gruppi", "MoE attesa SSD", "MoE gate/up", "MoE attivazione", "MoE down", "MoE somma", "GPU copia in appoggio", "GPU attesa PCIe", "GPU proiezioni",
};

/* cronometro delle sotto-fasi: accumula il tempo trascorso dall'ultimo PROF */
#define PROF(i) do { double _now = l2e_time(); m->timing.sub[i] += _now - prof_t; prof_t = _now; } while (0)

static void rmsnorm(float *o, const float *x, const float *w, int n, float eps) {
    double ss = 0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * x[i];
    const float s = 1.0f / sqrtf((float)(ss / n) + eps);
    for (int i = 0; i < n; i++) o[i] = x[i] * s * w[i];
}

static inline float silu(float x)     { return x / (1.0f + expf(-x)); }
static inline float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float softplus(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

static inline float hsum8(__m256 v) {
    __m128 lo = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_add_ss(lo, _mm_movehdup_ps(lo));
    return _mm_cvtss_f32(lo);
}

/* y += a * x  (n multiplo di 8) */
static inline void axpy8(int n, float a, const float *x, float *y) {
    const __m256 va = _mm256_set1_ps(a);
    for (int i = 0; i < n; i += 8)
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(va, _mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
}

/* quantizza n righe da cols float in Q8_K */
static void quant_rows(const float *x, int n, int cols, block_q8_K *xq) {
    int r;
    #pragma omp parallel for if (n > 4)
    for (r = 0; r < n; r++) quantize_row_q8_K(x + (size_t)r * cols, xq + (size_t)r * (cols / QK_K), cols);
}

/* Prepara un lavoro di moltiplicazione da un tensore (e = esperto, -1 se 2D). */
static mm_job job(const gguf_tensor *W, int e, int n_tok,
                  const block_q8_K *xq, const float *xf, size_t x_stride, float *y, size_t y_stride) {
    mm_job j;
    j.type = W->type;
    j.row_bytes = W->row_bytes;
    j.rows = (int)W->ne[1];
    j.cols = (int)W->ne[0];
    j.W = W->data + (e > 0 ? (size_t)e * W->row_bytes * (size_t)W->ne[1] : 0);
    j.n_tok = n_tok;
    j.xq = xq;  j.xq_stride = x_stride / QK_K;
    j.xf = xf;  j.xf_stride = x_stride;
    j.y = y;    j.y_stride = y_stride;
    return j;
}

/* Lavoro su una parte (gate/up/down) di un esperto letto dal file esperti. */
static mm_job job_xs(const xs_layer_desc *D, int part, const uint8_t *rec, int n_tok,
                     const block_q8_K *xq, const float *xf, size_t x_stride, float *y, size_t y_stride) {
    mm_job j;
    j.type = D->type[part];
    j.row_bytes = D->row_bytes[part];
    j.rows = (int)D->rows[part];
    j.cols = (int)D->cols[part];
    j.W = rec + D->part_off[part];
    j.n_tok = n_tok;
    j.xq = xq;  j.xq_stride = x_stride / QK_K;
    j.xf = xf;  j.xf_stride = x_stride;
    j.y = y;    j.y_stride = y_stride;
    return j;
}

/* Modalita' di debug L2E_EXACT=1: pesi dequantizzati in float, attivazioni non quantizzate. */
static int exact_mode(void) {
    static int v = -1;
    if (v < 0) v = getenv("L2E_EXACT") ? atoi(getenv("L2E_EXACT")) : 0;
    return v;
}

static void run_jobs(const mm_job *jobs, int n) {
    if (!exact_mode()) { matmul_jobs(jobs, n); return; }
    for (int k = 0; k < n; k++) {
        const mm_job *j = &jobs[k];
        int r;
        #pragma omp parallel
        {
            float *row = (float *)malloc(sizeof(float) * (size_t)j->cols);
            #pragma omp for
            for (r = 0; r < j->rows; r++) {
                dequantize_row(j->type, j->W + (size_t)r * j->row_bytes, row, j->cols);
                for (int t = 0; t < j->n_tok; t++) {
                    const float *x = j->xf + t * j->xf_stride;
                    double s = 0;
                    for (int i = 0; i < j->cols; i++) s += (double)row[i] * x[i];
                    j->y[t * j->y_stride + r] = (float)s;
                }
            }
            free(row);
        }
    }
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

/* exp vettoriale (polinomio di Cephes, errore relativo ~1e-7) */
static inline __m256 exp256(__m256 x) {
    x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.3f)), _mm256_set1_ps(88.3f));
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693359375f), x);
    x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(-2.12194440e-4f), x);
    __m256 y = _mm256_set1_ps(1.9875691500e-4f);
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.3981999507e-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(8.3334519073e-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(4.1665795894e-2f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.6666665459e-1f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(5.0000001201e-1f));
    y = _mm256_fmadd_ps(y, _mm256_mul_ps(x, x), _mm256_add_ps(x, _mm256_set1_ps(1.0f)));
    const __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(y, _mm256_castsi256_ps(e));
}

/* versione semplice (una testa alla volta), usata con L2E_EXACT=1 come riferimento */
static void attention_core_ref(model *m, int n, int pos0, const float *kbase, const float *vbase) {
    const model_config *c = &m->c;
    model_buffers *b = m->b;
    const int hd = c->head_dim, nh = c->n_head, kv_dim = c->n_head_kv * hd, group = nh / c->n_head_kv;
    const float scale = 1.0f / sqrtf((float)hd);
    int idx;
    #pragma omp parallel for schedule(dynamic, 1)
    for (idx = 0; idx < n * nh; idx++) {
        const int tk = idx / nh, h = idx % nh, p = pos0 + tk, kvh = h / group;
        const float *qh = b->q + (size_t)tk * nh * hd + h * hd;
        float *att = b->att + (size_t)omp_get_thread_num() * m->max_ctx;
        float mx = -INFINITY;
        for (int s = 0; s <= p; s++) {
            att[s] = vec_dot_f32(hd, qh, kbase + (size_t)s * kv_dim + kvh * hd) * scale;
            if (att[s] > mx) mx = att[s];
        }
        float sum = 0;
        for (int s = 0; s <= p; s++) { att[s] = expf(att[s] - mx); sum += att[s]; }
        float *oh = b->ao + (size_t)tk * nh * hd + h * hd;
        memset(oh, 0, sizeof(float) * hd);
        const float inv = 1.0f / sum;
        for (int s = 0; s <= p; s++) axpy8(hd, att[s] * inv, vbase + (size_t)s * kv_dim + kvh * hd, oh);
    }
}

/*
 * Attention "a blocchi" (stile flash attention). Un compito = una testa K/V,
 * fino a ATT_TQ token (cioe' ATT_TQ * 8 righe di query, perche' 8 teste Q
 * condividono la stessa testa K/V) e un intervallo di posizioni. Ogni riga di
 * K e V si legge una volta per compito e serve a tutte le righe di query.
 * Softmax "online": massimo e somma si aggiornano blocco per blocco, cosi' non
 * serve tenere tutti i punteggi. Se i token sono pochi (generazione), le
 * posizioni si dividono in pezzi su piu' thread e i risultati si uniscono.
 */
#define ATT_TQ 8      /* token per compito */
#define ATT_SC 64     /* posizioni per blocco interno */
#define ATT_MAXR (ATT_TQ * 16)

typedef struct { int kvh, t0, t1, s0, s1; } att_task;

static void attention_core(model *m, int n, int pos0, const float *kbase, const float *vbase) {
    const model_config *c = &m->c;
    model_buffers *b = m->b;
    const int hd = c->head_dim, nh = c->n_head, nkv = c->n_head_kv, kv_dim = nkv * hd, group = nh / nkv;
    const float scale = 1.0f / sqrtf((float)hd);
    const int tq = n < ATT_TQ ? n : ATT_TQ;
    const int n_tiles = (n + tq - 1) / tq;
    const int nth = omp_get_max_threads();
    const int max_pos = pos0 + n;                       /* posizioni 0 .. max_pos-1 */
    /* pezzi di posizioni: abbastanza compiti per tutti i thread, ma non pezzi minuscoli */
    int n_chunks = 1;
    if (n_tiles * nkv < 2 * nth) {
        n_chunks = (2 * nth + n_tiles * nkv - 1) / (n_tiles * nkv);
        const int lim = (max_pos + 255) / 256;
        if (n_chunks > lim) n_chunks = lim;
        if (n_chunks < 1) n_chunks = 1;
    }
    const int n_tasks = n_tiles * nkv * n_chunks;
    const int R = tq * group;                           /* righe per compito */
    static float *part = NULL;                          /* [task][R][hd] + [task][R] m, l */
    static size_t part_cap = 0;
    const size_t need = (size_t)n_tasks * R * (hd + 2);
    if (need > part_cap) { l2e_free(part); part = (float *)l2e_alloc(sizeof(float) * need); part_cap = need; }
    float *pm = part + (size_t)n_tasks * R * hd, *pl = pm + (size_t)n_tasks * R;

    int task;
    #pragma omp parallel for schedule(dynamic, 1)
    for (task = 0; task < n_tasks; task++) {
        const int ch = task % n_chunks, rest = task / n_chunks;
        const int kvh = rest % nkv, tile = rest / nkv;
        const int t0 = tile * tq, t1 = t0 + tq < n ? t0 + tq : n;
        const int nr = (t1 - t0) * group;
        const int end = pos0 + t1;                      /* posizioni viste dall'ultimo token del gruppo */
        const int s0 = (int)((long long)end * ch / n_chunks), s1 = (int)((long long)end * (ch + 1) / n_chunks);
        float *O = part + (size_t)task * R * hd, *M = pm + (size_t)task * R, *Lr = pl + (size_t)task * R;
        const float *Q[ATT_MAXR];
        int lim[ATT_MAXR];
        for (int r = 0; r < nr; r++) {
            const int t = t0 + r / group, h = kvh * group + r % group;
            Q[r] = b->q + (size_t)t * nh * hd + h * hd;
            lim[r] = pos0 + t + 1;                      /* posizioni valide: s < lim */
            M[r] = -INFINITY; Lr[r] = 0;
        }
        memset(O, 0, sizeof(float) * nr * hd);
        float S[ATT_MAXR][ATT_SC];

        for (int sb = s0; sb < s1; sb += ATT_SC) {
            const int se = sb + ATT_SC < s1 ? sb + ATT_SC : s1, ns = se - sb;
            /* 1) punteggi q.k: 4 righe x 2 posizioni alla volta */
            for (int s = 0; s < ns; s += 2) {
                const float *k0 = kbase + (size_t)(sb + s) * kv_dim + kvh * hd;
                const float *k1 = s + 1 < ns ? k0 + kv_dim : k0;
                for (int r = 0; r < nr; r += 4) {
                    __m256 a[4][2];
                    for (int i = 0; i < 4; i++) a[i][0] = a[i][1] = _mm256_setzero_ps();
                    for (int d = 0; d < hd; d += 8) {
                        const __m256 kv0 = _mm256_loadu_ps(k0 + d), kv1 = _mm256_loadu_ps(k1 + d);
                        for (int i = 0; i < 4; i++) {
                            const __m256 q = _mm256_loadu_ps(Q[r + i] + d);
                            a[i][0] = _mm256_fmadd_ps(q, kv0, a[i][0]);
                            a[i][1] = _mm256_fmadd_ps(q, kv1, a[i][1]);
                        }
                    }
                    for (int i = 0; i < 4; i++) {
                        S[r + i][s] = hsum8(a[i][0]) * scale;
                        if (s + 1 < ns) S[r + i][s + 1] = hsum8(a[i][1]) * scale;
                    }
                }
            }
            /* 2) softmax online per riga; posizioni oltre il limite (causale) = 0 */
            for (int r = 0; r < nr; r++) {
                int nv = lim[r] - sb;
                if (nv > ns) nv = ns;
                if (nv <= 0) { memset(S[r], 0, sizeof(float) * ns); continue; }
                float mx = S[r][0];
                for (int s = 1; s < nv; s++) if (S[r][s] > mx) mx = S[r][s];
                const float mnew = mx > M[r] ? mx : M[r];
                if (mnew > M[r] && Lr[r] > 0) {
                    const float corr = expf(M[r] - mnew);
                    Lr[r] *= corr;
                    const __m256 vc = _mm256_set1_ps(corr);
                    float *o = O + (size_t)r * hd;
                    for (int d = 0; d < hd; d += 8) _mm256_storeu_ps(o + d, _mm256_mul_ps(vc, _mm256_loadu_ps(o + d)));
                }
                M[r] = mnew;
                const __m256 vm = _mm256_set1_ps(mnew);
                __m256 acc = _mm256_setzero_ps();
                int s = 0;
                for (; s + 8 <= nv; s += 8) {
                    const __m256 p = exp256(_mm256_sub_ps(_mm256_loadu_ps(S[r] + s), vm));
                    _mm256_storeu_ps(S[r] + s, p);
                    acc = _mm256_add_ps(acc, p);
                }
                float sum = hsum8(acc);
                for (; s < nv; s++) { S[r][s] = expf(S[r][s] - mnew); sum += S[r][s]; }
                for (s = nv; s < ns; s++) S[r][s] = 0;
                Lr[r] += sum;
            }
            /* 3) O += P V: 2 righe x 32 dimensioni alla volta */
            for (int r = 0; r < nr; r += 2) {
                for (int d = 0; d < hd; d += 32) {
                    float *o0 = O + (size_t)r * hd + d, *o1 = o0 + hd;
                    __m256 a0[4], a1[4];
                    for (int i = 0; i < 4; i++) { a0[i] = _mm256_loadu_ps(o0 + 8 * i); a1[i] = _mm256_loadu_ps(o1 + 8 * i); }
                    for (int s = 0; s < ns; s++) {
                        const float *v = vbase + (size_t)(sb + s) * kv_dim + kvh * hd + d;
                        const __m256 p0 = _mm256_set1_ps(S[r][s]), p1 = _mm256_set1_ps(S[r + 1][s]);
                        for (int i = 0; i < 4; i++) {
                            const __m256 vv = _mm256_loadu_ps(v + 8 * i);
                            a0[i] = _mm256_fmadd_ps(p0, vv, a0[i]);
                            a1[i] = _mm256_fmadd_ps(p1, vv, a1[i]);
                        }
                    }
                    for (int i = 0; i < 4; i++) { _mm256_storeu_ps(o0 + 8 * i, a0[i]); _mm256_storeu_ps(o1 + 8 * i, a1[i]); }
                }
            }
        }
    }

    /* unione dei pezzi: O = sum_c O_c e^(m_c - M) / sum_c l_c e^(m_c - M) */
    int rr;
    #pragma omp parallel for if (n > 1)
    for (rr = 0; rr < n * nh; rr++) {
        const int t = rr / nh, h = rr % nh, kvh = h / group, tile = t / tq;
        const int r = (t - tile * tq) * group + h % group;
        const int base = (tile * nkv + kvh) * n_chunks;
        float Mx = -INFINITY;
        for (int ch = 0; ch < n_chunks; ch++) if (pl[(size_t)(base + ch) * R + r] > 0 && pm[(size_t)(base + ch) * R + r] > Mx) Mx = pm[(size_t)(base + ch) * R + r];
        float *out = b->ao + (size_t)t * nh * hd + h * hd;
        memset(out, 0, sizeof(float) * hd);
        float Ls = 0;
        for (int ch = 0; ch < n_chunks; ch++) {
            const size_t k = (size_t)(base + ch) * R + r;
            if (pl[k] <= 0) continue;
            const float w = expf(pm[k] - Mx);
            Ls += pl[k] * w;
            axpy8(hd, w, part + k * hd, out);
        }
        const __m256 inv = _mm256_set1_ps(1.0f / Ls);
        for (int d = 0; d < hd; d += 8) _mm256_storeu_ps(out + d, _mm256_mul_ps(inv, _mm256_loadu_ps(out + d)));
    }
}

static void attention(model *m, const layer_weights *L, int n, int pos0) {
    double prof_t = l2e_time();
    const model_config *c = &m->c;
    model_buffers *b = m->b;
    const int E = c->n_embd, hd = c->head_dim, nh = c->n_head, nkv = c->n_head_kv;
    const int kv_dim = nkv * hd, qf_dim = 2 * nh * hd, group = nh / nkv;
    float *kbase = m->k_cache + (size_t)L->cache_idx * m->max_ctx * kv_dim;
    float *vbase = m->v_cache + (size_t)L->cache_idx * m->max_ctx * kv_dim;
    float *kc = kbase + (size_t)pos0 * kv_dim, *vc = vbase + (size_t)pos0 * kv_dim;

    const gproj gp[3] = { { L->wq, b->qfull, (size_t)qf_dim }, { L->wk, kc, (size_t)kv_dim }, { L->wv, vc, (size_t)kv_dim } };
    if (gpu_proj(m, b->xn, n, E, gp, 3)) {
        quant_rows(b->xn, n, E, b->xq);
        mm_job jobs[3] = {
            job(L->wq, -1, n, b->xq, b->xn, E, b->qfull, qf_dim),   /* per testa: [q | gate] */
            job(L->wk, -1, n, b->xq, b->xn, E, kc, kv_dim),
            job(L->wv, -1, n, b->xq, b->xn, E, vc, kv_dim),
        };
        run_jobs(jobs, 3);
    }
    PROF(P_ATT_PROJ);

    /* norme per testa e RoPE */
    int t;
    #pragma omp parallel for if (n > 1)
    for (t = 0; t < n; t++) {
        for (int h = 0; h < nh; h++) {
            float *qh = b->q + (size_t)t * nh * hd + h * hd;
            rmsnorm(qh, b->qfull + (size_t)t * qf_dim + h * 2 * hd, F(L->q_norm), hd, c->rms_eps);
            rope_neox(qh, c->n_rot, pos0 + t, c->rope_base);
        }
        for (int h = 0; h < nkv; h++) {
            float *kh = kc + (size_t)t * kv_dim + h * hd;
            rmsnorm(kh, kh, F(L->k_norm), hd, c->rms_eps);
            rope_neox(kh, c->n_rot, pos0 + t, c->rope_base);
        }
    }

    /* attention causale: il token t vede le posizioni 0 .. pos0+t */
    static int att_ref = -1;   /* L2E_ATT_REF=1: nucleo semplice, per confronto */
    if (att_ref < 0) att_ref = getenv("L2E_ATT_REF") ? atoi(getenv("L2E_ATT_REF")) : 0;
    if (exact_mode() || att_ref) attention_core_ref(m, n, pos0, kbase, vbase);
    else              attention_core(m, n, pos0, kbase, vbase);
    /* uscita per il gate: o * sigmoid(gate) */
    #pragma omp parallel for if (n > 1)
    for (t = 0; t < n; t++)
        for (int h = 0; h < nh; h++) {
            float *oh = b->ao + (size_t)t * nh * hd + h * hd;
            const float *gate = b->qfull + (size_t)t * qf_dim + h * 2 * hd + hd;
            for (int d = 0; d < hd; d++) oh[d] *= sigmoidf(gate[d]);
        }
    (void)group;

    PROF(P_ATT_CORE);
    const gproj go = { L->wo, b->out, (size_t)E };
    if (gpu_proj(m, b->ao, n, nh * hd, &go, 1)) {
        quant_rows(b->ao, n, nh * hd, b->aoq);
        mm_job jo = job(L->wo, -1, n, b->aoq, b->ao, (size_t)nh * hd, b->out, E);
        run_jobs(&jo, 1);
    }
    PROF(P_ATT_OUT);
}

/* ============================================================ Gated DeltaNet */

static void delta_net(model *m, const layer_weights *L, int n) {
    double prof_t = l2e_time();
    const model_config *c = &m->c;
    model_buffers *b = m->b;
    const int E = c->n_embd;
    const int dk = c->head_k_dim, dv = c->head_v_dim, nk = c->n_k_heads, nv = c->n_v_heads;
    const int key_dim = nk * dk, value_dim = nv * dv, cdim = conv_dim_of(c);
    const int K = c->conv_kernel;

    const gproj gp[4] = { { L->wqkv, b->qkv, (size_t)cdim }, { L->wgate, b->z, (size_t)value_dim },
                          { L->ssm_beta, b->beta, (size_t)nv }, { L->ssm_alpha, b->alpha, (size_t)nv } };
    if (gpu_proj(m, b->xn, n, E, gp, 4)) {
        quant_rows(b->xn, n, E, b->xq);
        mm_job jobs[4] = {
            job(L->wqkv,      -1, n, b->xq, b->xn, E, b->qkv,   cdim),   /* [q | k | v] */
            job(L->wgate,     -1, n, b->xq, b->xn, E, b->z,     value_dim),
            job(L->ssm_beta,  -1, n, b->xq, b->xn, E, b->beta,  nv),
            job(L->ssm_alpha, -1, n, b->xq, b->xn, E, b->alpha, nv),
        };
        run_jobs(jobs, 4);
    }
    PROF(P_DN_PROJ);

    /* convoluzione causale per canale (kernel K) + SiLU; lo stato tiene gli
       ultimi K-1 ingressi, dal piu' vecchio */
    float *cs = m->conv_state + (size_t)L->cache_idx * (K - 1) * cdim;
    const float *w = F(L->ssm_conv1d);       /* [cdim][K] */
    /* gruppi di CB canali: dentro un gruppo si scorrono i token e, per ogni
       token, i canali contigui in memoria */
    enum { CB = 64 };
    int cb;
    #pragma omp parallel for schedule(static) if (n > 1)
    for (cb = 0; cb < cdim / CB; cb++) {
        float hist[16][CB];
        const int c0 = cb * CB;
        for (int k = 0; k < K - 1; k++) memcpy(hist[k], cs + (size_t)k * cdim + c0, sizeof(float) * CB);
        for (int t = 0; t < n; t++) {
            const float *xin = b->qkv + (size_t)t * cdim + c0;
            float *yo = b->conv + (size_t)t * cdim + c0;
            for (int c = 0; c < CB; c++) {
                const float *wc = w + (size_t)(c0 + c) * K;
                float s = wc[K - 1] * xin[c];
                for (int k = 0; k < K - 1; k++) s += wc[k] * hist[k][c];
                yo[c] = silu(s);
            }
            for (int k = 0; k < K - 2; k++) memcpy(hist[k], hist[k + 1], sizeof(float) * CB);
            memcpy(hist[K - 2], xin, sizeof(float) * CB);
        }
        for (int k = 0; k < K - 1; k++) memcpy(cs + (size_t)k * cdim + c0, hist[k], sizeof(float) * CB);
    }

    /* normalizzazione L2 di q e k per testa */
    int t;
    #pragma omp parallel for if (n > 1)
    for (t = 0; t < n; t++) {
        for (int h = 0; h < 2 * nk; h++) {
            float *p = b->conv + (size_t)t * cdim + h * dk;
            double ss = 0;
            for (int i = 0; i < dk; i++) ss += (double)p[i] * p[i];
            const float inv = 1.0f / sqrtf((float)ss + c->rms_eps);
            for (int i = 0; i < dk; i++) p[i] *= inv;
        }
    }

    PROF(P_DN_CONV);

    /* ricorrenza: ogni testa e' indipendente; i token vanno in ordine */
    const float scale = 1.0f / sqrtf((float)dk);
    const float *dt_bias = F(L->ssm_dt), *ssm_a = F(L->ssm_a), *norm_w = F(L->ssm_norm);
    float *S_all = m->ssm_state + (size_t)L->cache_idx * nv * dv * dk;
    int h;
    #pragma omp parallel for schedule(static)
    for (h = 0; h < nv; h++) {
        /* Teste V "a mosaico": il convertitore GGUF riordina le teste V in modo che
           la testa h usi la testa K h % nk (in HuggingFace sarebbe h / 2). */
        const int kh = h % nk;
        float *S = S_all + (size_t)h * dv * dk;  /* S[j][i]: j = valore, i = chiave */
        for (int tk = 0; tk < n; tk++) {
            const float *row = b->conv + (size_t)tk * cdim;
            const float *qv = row + kh * dk, *kv = row + key_dim + kh * dk, *vv = row + 2 * key_dim + h * dv;
            const float beta  = sigmoidf(b->beta[(size_t)tk * nv + h]);
            const float decay = expf(softplus(b->alpha[(size_t)tk * nv + h] + dt_bias[h]) * ssm_a[h]);
            float *o = b->ao + (size_t)tk * value_dim + h * dv;
            const __m256 vdec = _mm256_set1_ps(decay);
            for (int j = 0; j < dv; j++) {
                float *Sj = S + (size_t)j * dk;
                /* lettura: quanto lo stato (dopo l'oblio) "ricorda" per la chiave k */
                __m256 acc = _mm256_setzero_ps();
                for (int i = 0; i < dk; i += 8) acc = _mm256_fmadd_ps(_mm256_loadu_ps(Sj + i), _mm256_loadu_ps(kv + i), acc);
                const float delta = (vv[j] - decay * hsum8(acc)) * beta;     /* regola delta */
                /* scrittura S = decay*S + delta*k, e lettura con q */
                const __m256 vdel = _mm256_set1_ps(delta);
                __m256 acq = _mm256_setzero_ps();
                for (int i = 0; i < dk; i += 8) {
                    __m256 s = _mm256_fmadd_ps(_mm256_loadu_ps(Sj + i), vdec, _mm256_mul_ps(vdel, _mm256_loadu_ps(kv + i)));
                    _mm256_storeu_ps(Sj + i, s);
                    acq = _mm256_fmadd_ps(s, _mm256_loadu_ps(qv + i), acq);
                }
                o[j] = hsum8(acq) * scale;
            }
            /* RMSNorm con gate: norm(o) * w * silu(z) */
            double ss = 0;
            for (int j = 0; j < dv; j++) ss += (double)o[j] * o[j];
            const float inv = 1.0f / sqrtf((float)(ss / dv) + c->rms_eps);
            const float *zh = b->z + (size_t)tk * value_dim + h * dv;
            for (int j = 0; j < dv; j++) o[j] = o[j] * inv * norm_w[j] * silu(zh[j]);
        }
    }

    PROF(P_DN_REC);
    const gproj go = { L->ssm_out, b->out, (size_t)E };
    if (gpu_proj(m, b->ao, n, value_dim, &go, 1)) {
        quant_rows(b->ao, n, value_dim, b->aoq);
        mm_job jo = job(L->ssm_out, -1, n, b->aoq, b->ao, value_dim, b->out, E);
        run_jobs(&jo, 1);
    }
    PROF(P_DN_OUT);
}

/* ======================================================================= MoE */

/* indici dei k valori piu' grandi di r[0..ne), dal maggiore (a parita', l'indice
   piu' basso, come la ricerca lineare usata prima); k <= 64 */
static void top_k(const float *r, int ne, int k, int *out) {
    float v[64];
    int nk = 0;
    for (int e = 0; e < ne; e++) {
        if (nk == k && !(r[e] > v[k - 1])) continue;
        int p = nk < k ? nk++ : k - 1;
        while (p > 0 && r[e] > v[p - 1]) { v[p] = v[p - 1]; out[p] = out[p - 1]; p--; }
        v[p] = r[e];
        out[p] = e;
    }
}

/*
 * Prefetch degli esperti del layer il1: il suo router applicato allo stato
 * attuale (b->x, normalizzato con il post_norm di il1) indovina gran parte
 * degli esperti che sceglieranno i token. La lettura parte subito e si
 * sovrappone al calcolo.
 *   1 token: i migliori m->prefetch esperti, in ordine di punteggio.
 *   blocco:  l'unione dei migliori max(prefetch, n_used) di ogni token; con un
 *            prompt lungo e' quasi tutto il layer, con uno corto molto meno.
 * Serve spazio in cache per due layer interi, altrimenti il prefetch
 * scarterebbe esperti ancora utili.
 */
static void prefetch_guess(model *m, int il1, int n) {
    const model_config *c = &m->c;
    model_buffers *b = m->b;
    const int E = c->n_embd, ne = c->n_expert;
    if (!m->xs || m->prefetch <= 0 || xs_n_slots(m->xs) < 2 * ne + 64) return;
    const layer_weights *L1 = &m->layers[il1];
    const gguf_tensor *R = L1->gate_inp;
    int k = n == 1 || m->prefetch > c->n_expert_used ? m->prefetch : c->n_expert_used;
    if (k > 64) k = 64;
    if (n * k > 4 * ne) {
        /* blocco lungo: l'unione sarebbe quasi tutto il layer, e calcolarla
           costa un secondo router su tutti i token */
        int all[1024];
        for (int e = 0; e < ne; e++) all[e] = e;
        xs_prefetch(m->xs, il1, all, ne);
        return;
    }
    int t;
    #pragma omp parallel for if (n > 4)
    for (t = 0; t < n; t++) rmsnorm(b->pf_x + (size_t)t * E, b->x + (size_t)t * E, F(L1->post_norm), E, c->rms_eps);
    if (n == 1 || R->type != GGML_TYPE_F32) {
        for (t = 0; t < n; t++)
            matvec(R->type, R->data, R->row_bytes, ne, E, b->pf_x + (size_t)t * E, b->pf_r + (size_t)t * ne);
    } else {
        mm_job j = job(R, -1, n, NULL, b->pf_x, E, b->pf_r, ne);
        run_jobs(&j, 1);
    }
    /* i migliori k di ogni token (in ordine), messi in b->pf_x come interi */
    int *top = (int *)b->pf_x;
    #pragma omp parallel for if (n > 16)
    for (t = 0; t < n; t++) top_k(b->pf_r + (size_t)t * ne, ne, k, top + (size_t)t * k);
    int ids[1024], np = 0;
    uint8_t mark[1024] = {0};
    for (int i = 0; i < n * k; i++)
        if (!mark[top[i]]) { mark[top[i]] = 1; ids[np++] = top[i]; }
    xs_prefetch(m->xs, il1, ids, np);
}

/* ===================================================== esperti sulla GPU */

/*
 * Per un blocco lungo quasi tutti gli esperti di un layer sono attivi: i loro
 * pesi (gia' in RAM nella cache dell'expert store) passano sulla GPU a gruppi
 * di MG_CHUNK esperti. Due buffer sulla GPU e due di appoggio in RAM visibile
 * dalla GPU: mentre la GPU calcola un gruppo, la CPU copia il successivo in
 * appoggio e il motore di copia lo trasferisce su PCIe.
 * Attivazioni: X raccolta per esperto e quantizzata in int8 sulla GPU, poi
 * gate/up, silu(gate)*up, down e la somma pesata per token; alla CPU torna
 * solo la somma (n x n_embd).
 */
enum { MG_CHUNK = 64 };

struct moe_gpu {
    size_t stride;                       /* byte tra un esperto e l'altro nei buffer dei pesi */
    gpu_buf *hx, *hidx, *hslot, *hw, *hout, *hy;     /* visibili dalla CPU */
    size_t max_in, max_out;              /* float per token: ingresso e uscite delle proiezioni */
    gpu_buf *xq, *xd, *gu, *hq, *hd, *d;             /* sulla GPU */
    gpu_buf *dx, *didx, *dslot, *dw, *dout;          /* copie sulla GPU dei buffer visibili dalla CPU:
                                                        gli shader non leggono attraverso il PCIe */
    gpu_buf *wdev[2], *wst[2];
    uint64_t up[2], comp[2];
    /* ritmi misurati (medie mobili), per dividere gli esperti tra CPU e GPU */
    double t_tok;                        /* CPU: secondi per token-esperto */
    double t_exp;                        /* CPU: secondi fissi per esperto */
    double t_gpu;                        /* GPU: secondi per esperto (PCIe + calcolo) */
    double t_shared;                     /* CPU: esperto condiviso */
};

static size_t xs_rec_bytes(const xs_layer_desc *D) {
    size_t r = 0;
    for (int p = 0; p < 3; p++) {
        const size_t e = D->part_off[p] + (size_t)D->rows[p] * D->row_bytes[p];
        if (e > r) r = e;
    }
    return r;
}

static void moe_gpu_free(struct moe_gpu *g) {
    if (!g) return;
    gpu_buf *bs[] = { g->dx, g->didx, g->dslot, g->dw, g->dout, g->hx, g->hidx, g->hslot, g->hw, g->hout, g->hy, g->xq, g->xd, g->gu, g->hq, g->hd, g->d,
                      g->wdev[0], g->wdev[1], g->wst[0], g->wst[1] };
    for (size_t i = 0; i < sizeof(bs) / sizeof(bs[0]); i++) gpu_free(bs[i]);
    free(g);
}

int model_gpu_init(model *m, int device, int min_batch) {
    const model_config *c = &m->c;
    if (!m->xs) { fprintf(stderr, "gpu: per ora serve il file esperti (--experts)\n"); return -1; }
    if (gpu_init(device)) return -1;
    const gpu_info *gi = gpu_get_info();
    if (!gi->int_dot) { fprintf(stderr, "gpu: %s non ha il prodotto int8\n", gi->name); gpu_shutdown(); return -1; }
    size_t stride = 0;
    for (int il = 0; il < c->n_layer; il++) {
        const xs_layer_desc *D = xs_layer(m->xs, il);
        for (int p = 0; p < 3; p++)
            if (!gpu_type_ok(D->type[p])) {
                fprintf(stderr, "gpu: tipo %s degli esperti non gestito\n", ggml_type_name(D->type[p]));
                gpu_shutdown();
                return -1;
            }
        const size_t r = (xs_rec_bytes(D) + 255) & ~(size_t)255;
        if (r > stride) stride = r;
    }
    struct moe_gpu *g = (struct moe_gpu *)calloc(1, sizeof(*g));
    g->stride = stride;
    const size_t B = (size_t)m->max_batch, E = (size_t)c->n_embd, ff = (size_t)c->expert_ff;
    const size_t BU = B * (size_t)c->n_expert_used;
    int ok = 1;
#define GA(v, n, h) do { if (ok && !((v) = gpu_alloc((n), (h)))) ok = 0; } while (0)
    /* proiezioni del mixer: ingresso fino a n_head*head_dim o n_v_heads*head_v_dim,
       uscite di un gruppo (qkv + gate + beta + alpha, oppure q + k + v) */
    const size_t mix_in = (size_t)c->n_head * c->head_dim > (size_t)c->n_v_heads * c->head_v_dim
                        ? (size_t)c->n_head * c->head_dim : (size_t)c->n_v_heads * c->head_v_dim;
    const size_t out_dn = (size_t)conv_dim_of(c) + (size_t)c->n_v_heads * c->head_v_dim + 2 * (size_t)c->n_v_heads;
    const size_t out_at = 2 * (size_t)c->n_head * c->head_dim + 2 * (size_t)c->n_head_kv * c->head_dim;
    g->max_in = mix_in > E ? mix_in : E;
    g->max_out = out_dn > out_at ? out_dn : out_at;
    if (g->max_out < E) g->max_out = E;
    if (g->max_out > BU * E / B) { fprintf(stderr, "gpu: uscite delle proiezioni troppo grandi\n"); free(g); gpu_shutdown(); return -1; }
    GA(g->hx, sizeof(float) * B * g->max_in, 1);
    GA(g->hy, sizeof(float) * B * g->max_out, 1);
    GA(g->dx, sizeof(float) * B * g->max_in, 0);
    GA(g->didx, sizeof(int) * BU, 0);
    GA(g->dslot, sizeof(int) * BU, 0);
    GA(g->dw, sizeof(float) * BU, 0);
    GA(g->dout, sizeof(float) * B * E, 0);
    GA(g->hidx, sizeof(int) * BU, 1);
    GA(g->hslot, sizeof(int) * BU, 1);
    GA(g->hw, sizeof(float) * BU, 1);
    GA(g->hout, sizeof(float) * B * E, 1);
    GA(g->xq, BU * E, 0);
    GA(g->xd, sizeof(float) * 2 * BU * (E / 32), 0);
    GA(g->gu, sizeof(float) * BU * 2 * ff, 0);
    GA(g->hq, BU * ff, 0);
    GA(g->hd, sizeof(float) * 2 * BU * (ff / 32), 0);
    GA(g->d, sizeof(float) * BU * E, 0);
    for (int i = 0; i < 2; i++) {
        GA(g->wdev[i], MG_CHUNK * stride, 0);
        GA(g->wst[i], MG_CHUNK * stride, 1);
    }
#undef GA
    if (!ok) { moe_gpu_free(g); gpu_shutdown(); return -1; }
    const double act = (BU * E + sizeof(float) * 2 * BU * (E / 32) + sizeof(float) * BU * 2 * ff + BU * ff
                        + sizeof(float) * 2 * BU * (ff / 32) + sizeof(float) * BU * E) / 1073741824.0;
    fprintf(stderr, "[gpu: %s, %.2f GB per le attivazioni + %.2f GB per i pesi (2 gruppi da %d esperti), da %d token]\n",
            gi->name, act, 2.0 * MG_CHUNK * stride / 1073741824.0, MG_CHUNK, min_batch);
    g->t_tok = 40e-6;
    g->t_exp = 0.1e-3;
    g->t_gpu = 1.2e-3;
    g->t_shared = 0.04;
    m->gpu = g;
    m->gpu_min_batch = min_batch;
    return 0;
}

/* Esperti attivi ids[0..na) (in ordine crescente: i loro slot sono contigui).
   Invia tutto il lavoro alla GPU e ritorna il gruppo da aspettare; il
   risultato (somma pesata degli esperti per token) sara' in m->gpu->hout. */
static uint64_t moe_gpu_run(model *m, const layer_weights *L, int n, const int *ids, int na,
                            const int *offset, const int *count, const uint8_t *const *rec, int n_slots,
                            const unsigned char *on_cpu, int (*cpu_task)(void *), void *cpu_ctx) {
    const model_config *c = &m->c;
    model_buffers *b = m->b;
    struct moe_gpu *g = m->gpu;
    const int E = c->n_embd, ff = c->expert_ff, nu = c->n_expert_used;
    const xs_layer_desc *D = xs_layer(m->xs, (int)(L - m->layers));
    const size_t rb = xs_rec_bytes(D), st = g->stride;

    memcpy(gpu_map(g->hx), b->xn, sizeof(float) * (size_t)n * E);
    memcpy(gpu_map(g->hidx), b->slot_tok, sizeof(int) * (size_t)n_slots);
    memcpy(gpu_map(g->hslot), b->slot_of, sizeof(int) * (size_t)n * nu);
    float *hw = (float *)gpu_map(g->hw);
    memcpy(hw, b->wsel, sizeof(float) * (size_t)n * nu);
    /* peso 0: l'esperto lo somma la CPU */
    for (int i = 0; i < n * nu; i++) if (on_cpu[b->sel[i]]) hw[i] = 0.0f;
    gpu_begin();
    gpu_set_auto_barrier(0);
    gpu_copy(g->dx, 0, g->hx, 0, sizeof(float) * (size_t)n * E);
    gpu_copy(g->didx, 0, g->hidx, 0, sizeof(int) * (size_t)n_slots);
    gpu_copy(g->dslot, 0, g->hslot, 0, sizeof(int) * (size_t)n * nu);
    gpu_copy(g->dw, 0, g->hw, 0, sizeof(float) * (size_t)n * nu);
    gpu_barrier();
    gpu_set_auto_barrier(1);
    gpu_quantize_rows(g->dx, E, E, n_slots, g->didx, g->xq, g->xd);
    gpu_submit();

    for (int c0 = 0, ch = 0; c0 < na; c0 += MG_CHUNK, ch++) {
        const int nk = na - c0 < MG_CHUNK ? na - c0 : MG_CHUNK, s = ch & 1;
        /* appoggio s libero (la sua copia precedente e' finita), poi i pesi del gruppo */
        /* finche' il buffer di appoggio non e' libero, la CPU fa la sua parte */
        while (!gpu_upload_done(g->up[s]) && cpu_task(cpu_ctx)) {}
        double tw = l2e_time();
        gpu_wait_upload(g->up[s]);
        double tc = l2e_time();
        m->timing.sub[P_GPU_WAITUP] += tc - tw;
        uint8_t *dst = (uint8_t *)gpu_map(g->wst[s]);
        int k;
        #pragma omp parallel for
        for (k = 0; k < nk; k++) memcpy(dst + (size_t)k * st, rec[ids[c0 + k]], rb);
        m->timing.sub[P_GPU_STAGE] += l2e_time() - tc;
        /* la copia aspetta che la GPU abbia finito il gruppo che usava lo stesso buffer */
        g->up[s] = gpu_upload(g->wdev[s], 0, g->wst[s], 0, (size_t)(nk - 1) * st + rb, g->comp[s]);

        gpu_begin();
        gpu_after_upload(g->up[s]);
        gpu_set_auto_barrier(0);   /* esperti diversi: prodotti indipendenti */
        for (k = 0; k < nk; k++) {
            const int e = ids[c0 + k];
            const size_t o = (size_t)k * st;
            gpu_matmul_q8(D->type[XS_GATE], g->wdev[s], o + D->part_off[XS_GATE], D->row_bytes[XS_GATE], ff, E,
                          g->xq, g->xd, offset[e], count[e], g->gu, (size_t)offset[e] * 2 * ff, 2 * (size_t)ff);
            gpu_matmul_q8(D->type[XS_UP], g->wdev[s], o + D->part_off[XS_UP], D->row_bytes[XS_UP], ff, E,
                          g->xq, g->xd, offset[e], count[e], g->gu, (size_t)offset[e] * 2 * ff + ff, 2 * (size_t)ff);
        }
        gpu_barrier();
        gpu_set_auto_barrier(1);
        const int first = ids[c0], last = ids[c0 + nk - 1];
        const int slot0 = offset[first], slot1 = offset[last] + count[last];
        gpu_swiglu_quantize(g->gu, ff, slot0, slot1 - slot0, g->hq, g->hd);
        gpu_set_auto_barrier(0);
        for (k = 0; k < nk; k++) {
            const int e = ids[c0 + k];
            const size_t o = (size_t)k * st;
            gpu_matmul_q8(D->type[XS_DOWN], g->wdev[s], o + D->part_off[XS_DOWN], D->row_bytes[XS_DOWN], E, ff,
                          g->hq, g->hd, offset[e], count[e], g->d, (size_t)offset[e] * E, (size_t)E);
        }
        gpu_barrier();
        gpu_set_auto_barrier(1);
        g->comp[s] = gpu_submit();
    }

    gpu_begin();
    gpu_moe_combine(g->d, E, g->dslot, g->dw, n, nu, g->dout);
    gpu_copy(g->hout, 0, g->dout, 0, sizeof(float) * (size_t)n * E);
    return gpu_submit();
}

/*
 * Proiezioni con la stessa X (n token da K float): pesi dal GGUF base (in RAM)
 * copiati sulla GPU, X quantizzata in int8, un prodotto per peso, uscite
 * riportate in RAM. -1 se non si puo' (tipo non gestito, troppo grande): allora
 * il chiamante usa la CPU.
 */
static int gpu_proj(model *m, const float *x, int n, int K, const gproj *P, int np) {
    struct moe_gpu *g = m->gpu;
    const double t_start = l2e_time();
    static int off = -1;   /* L2E_GPU_PROJ=0: proiezioni del mixer sulla CPU (per confronto) */
    if (off < 0) off = getenv("L2E_GPU_PROJ") && atoi(getenv("L2E_GPU_PROJ")) == 0;
    if (!g || off || n < m->gpu_min_batch || exact_mode() || (size_t)K > g->max_in || K % 32) return -1;
    size_t wbytes = 0, outs = 0, woff[8], yoff[8];
    if (np > 8) return -1;
    for (int i = 0; i < np; i++) {
        const gguf_tensor *W = P[i].W;
        if (!gpu_type_ok(W->type) || W->ne[0] != K) return -1;
        woff[i] = wbytes;
        wbytes += (W->row_bytes * (size_t)W->ne[1] + 255) & ~(size_t)255;
        yoff[i] = outs;
        outs += (size_t)n * W->ne[1];
    }
    if (wbytes > MG_CHUNK * g->stride || outs > (size_t)n * g->max_out) return -1;

    /* pesi nel buffer di appoggio 0 (libero: tutto il lavoro precedente e' finito) */
    gpu_wait_upload(g->up[0]);
    uint8_t *dst = (uint8_t *)gpu_map(g->wst[0]);
    enum { PIECE = 1 << 22 };
    for (int i = 0; i < np; i++) {
        const gguf_tensor *W = P[i].W;
        const size_t nb = W->row_bytes * (size_t)W->ne[1];
        const int npc = (int)((nb + PIECE - 1) / PIECE);
        int k;
        #pragma omp parallel for
        for (k = 0; k < npc; k++) {
            const size_t o = (size_t)k * PIECE, len = nb - o < PIECE ? nb - o : PIECE;
            memcpy(dst + woff[i] + o, W->data + o, len);
        }
    }
    memcpy(gpu_map(g->hx), x, sizeof(float) * (size_t)n * K);
    g->up[0] = gpu_upload(g->wdev[0], 0, g->wst[0], 0, wbytes, g->comp[0]);

    gpu_begin();
    gpu_after_upload(g->up[0]);
    gpu_copy(g->dx, 0, g->hx, 0, sizeof(float) * (size_t)n * K);
    gpu_quantize_x(g->dx, 0, (size_t)K, K, n, g->xq, g->xd);
    gpu_set_auto_barrier(0);
    for (int i = 0; i < np; i++) {
        const gguf_tensor *W = P[i].W;
        gpu_matmul_q8(W->type, g->wdev[0], woff[i], W->row_bytes, (int)W->ne[1], K, g->xq, g->xd, 0, n,
                      g->d, yoff[i], (size_t)W->ne[1]);
    }
    gpu_barrier();
    gpu_set_auto_barrier(1);
    gpu_copy(g->hy, 0, g->d, 0, sizeof(float) * outs);
    g->comp[0] = gpu_submit();
    gpu_wait(g->comp[0]);

    const float *hy = (const float *)gpu_map(g->hy);
    for (int i = 0; i < np; i++) {
        const int rows = (int)P[i].W->ne[1];
        int t;
        #pragma omp parallel for if (n > 16)
        for (t = 0; t < n; t++)
            memcpy(P[i].y + (size_t)t * P[i].y_stride, hy + yoff[i] + (size_t)t * rows, sizeof(float) * rows);
    }
    m->timing.sub[P_GPU_PROJ] += l2e_time() - t_start;
    return 0;
}

/*
 * Esperti calcolati dalla CPU mentre la GPU fa gli altri, a piccoli compiti
 * (gruppi di esperti) da eseguire nelle attese del PCIe:
 *   0 .. ng-1: gate/up di un gruppo (il primo raccoglie anche gli ingressi)
 *   ng:        silu(gate) * up e quantizzazione
 *   ng+1 .. 2ng: down di un gruppo
 *   2ng+1:     esperto condiviso (attivazione + down)
 */
enum { CPU_GROUP = 8 };
typedef struct {
    model *m;
    const layer_weights *L;
    const xs_layer_desc *D;
    const uint8_t *const *rec;
    const int *offset, *count;
    int ids[1024], ne;       /* esperti della CPU */
    int n, ng, next;
    double t_kind[4];        /* tempo per tipo di compito: gate/up, attivazione, down, condiviso */
    int tokens;              /* token-esperto della CPU */
} cpu_part;

static int cpu_part_task(void *ctx) {
    cpu_part *P = (cpu_part *)ctx;
    model *m = P->m;
    model_buffers *b = m->b;
    const model_config *c = &m->c;
    const int E = c->n_embd, ff = c->expert_ff, sff = c->shexp_ff, bpr = b->bpr, ng = P->ng;
    const int i = P->next;
    if (i > 2 * ng + 1) return 0;
    P->next++;
    const double t0 = l2e_time();
    const int kind = i < ng ? 0 : i == ng ? 1 : i <= 2 * ng ? 2 : 3;
    static mm_job jobs[2 * CPU_GROUP];
    int nj = 0;
    if (i < ng || (i > ng && i <= 2 * ng)) {
        const int down = i > ng, g0 = (down ? i - ng - 1 : i) * CPU_GROUP;
        const int g1 = g0 + CPU_GROUP < P->ne ? g0 + CPU_GROUP : P->ne;
        if (i == 0) {
            /* ingressi raccolti per esperto (Q8_K), solo per gli slot della CPU */
            int k;
            #pragma omp parallel for schedule(dynamic)
            for (k = 0; k < P->ne; k++) {
                const int e = P->ids[k];
                for (int sl = P->offset[e]; sl < P->offset[e] + P->count[e]; sl++)
                    memcpy(b->xe + (size_t)sl * bpr, b->xq + (size_t)b->slot_tok[sl] * bpr, sizeof(block_q8_K) * bpr);
            }
        }
        for (int k = g0; k < g1; k++) {
            const int e = P->ids[k];
            const size_t o = (size_t)P->offset[e];
            if (!down) {
                jobs[nj++] = job_xs(P->D, XS_GATE, P->rec[e], P->count[e], b->xe + o * bpr, b->xef + o * E, E, b->g + o * ff, ff);
                jobs[nj++] = job_xs(P->D, XS_UP,   P->rec[e], P->count[e], b->xe + o * bpr, b->xef + o * E, E, b->u + o * ff, ff);
            } else {
                jobs[nj++] = job_xs(P->D, XS_DOWN, P->rec[e], P->count[e], b->hq + o * (ff / QK_K), b->g + o * ff, ff, b->d + o * E, E);
            }
        }
        if (nj) run_jobs(jobs, nj);
    } else if (i == ng) {
        int k;
        #pragma omp parallel for schedule(dynamic)
        for (k = 0; k < P->ne; k++) {
            const int e = P->ids[k];
            for (int sl = P->offset[e]; sl < P->offset[e] + P->count[e]; sl++) {
                float *g = b->g + (size_t)sl * ff;
                const float *u = b->u + (size_t)sl * ff;
                for (int j = 0; j < ff; j++) g[j] = silu(g[j]) * u[j];
                quantize_row_q8_K(g, b->hq + (size_t)sl * (ff / QK_K), ff);
            }
        }
    } else {
        int t;
        #pragma omp parallel for if (P->n > 4)
        for (t = 0; t < P->n; t++) {
            float *g = b->sg + (size_t)t * sff;
            const float *u = b->su + (size_t)t * sff;
            for (int j = 0; j < sff; j++) g[j] = silu(g[j]) * u[j];
            quantize_row_q8_K(g, b->shq + (size_t)t * (sff / QK_K), sff);
        }
        mm_job js = job(P->L->down_shexp, -1, P->n, b->shq, b->sg, sff, b->sd, E);
        run_jobs(&js, 1);
    }
    P->t_kind[kind] += l2e_time() - t0;
    return 1;
}

/*
 * Diagnostica (L2E_MOE_CHECK=1): per 4 token del blocco ricalcola la somma
 * degli esperti in double con pesi dequantizzati e attivazioni float, e la
 * confronta con quella del motore (out - parte condivisa).
 */
static void moe_check(model *m, const layer_weights *L, int n, const uint8_t *const *rec, const xs_layer_desc *D,
                      const char *what) {
    const model_config *c = &m->c;
    model_buffers *b = m->b;
    const int E = c->n_embd, ff = c->expert_ff, nu = c->n_expert_used;
    static double num_tot[2], den_tot[2];
    const int wi = what[0] == 'G';
    double num = 0, den = 0;
    float *row = (float *)malloc(sizeof(float) * (E > ff ? E : ff));
    double *h = (double *)malloc(sizeof(double) * ff), *ref = (double *)malloc(sizeof(double) * E);
    for (int k = 0; k < 4; k++) {
        const int t = (int)((long long)n * k / 4 + n / 8);
        const float *x = b->xn + (size_t)t * E;
        for (int i = 0; i < E; i++) ref[i] = 0;
        for (int s2 = 0; s2 < nu; s2++) {
            const int e = b->sel[t * nu + s2];
            const double w = b->wsel[t * nu + s2];
            const uint8_t *r0 = rec[e];
            for (int r = 0; r < ff; r++) {
                double g = 0, u = 0;
                dequantize_row(D->type[XS_GATE], r0 + D->part_off[XS_GATE] + (size_t)r * D->row_bytes[XS_GATE], row, E);
                for (int i = 0; i < E; i++) g += (double)row[i] * x[i];
                dequantize_row(D->type[XS_UP], r0 + D->part_off[XS_UP] + (size_t)r * D->row_bytes[XS_UP], row, E);
                for (int i = 0; i < E; i++) u += (double)row[i] * x[i];
                h[r] = g / (1.0 + exp(-g)) * u;
            }
            for (int r = 0; r < E; r++) {
                dequantize_row(D->type[XS_DOWN], r0 + D->part_off[XS_DOWN] + (size_t)r * D->row_bytes[XS_DOWN], row, ff);
                double v = 0;
                for (int i = 0; i < ff; i++) v += (double)row[i] * h[i];
                ref[r] += w * v;
            }
        }
        const float sgate = sigmoidf(vec_dot_f32(E, F(L->gate_inp_shexp), x));
        for (int i = 0; i < E; i++) {
            const double got = b->out[(size_t)t * E + i] - (double)sgate * b->sd[(size_t)t * E + i];
            num += (got - ref[i]) * (got - ref[i]);
            den += ref[i] * ref[i];
        }
    }
    num_tot[wi] += num; den_tot[wi] += den;
    fprintf(stderr, "[controllo MoE %s layer %d: errore relativo %.2e, media %.2e]\n", what, (int)(L - m->layers),
            sqrt(num / den), sqrt(num_tot[wi] / den_tot[wi]));
    free(row); free(h); free(ref);
}

static int moe_check_on(void) {
    static int v = -1;
    if (v < 0) v = getenv("L2E_MOE_CHECK") ? atoi(getenv("L2E_MOE_CHECK")) : 0;
    return v;
}

static void moe(model *m, const layer_weights *L, int n) {
    double prof_t = l2e_time();
    const model_config *c = &m->c;
    model_buffers *b = m->b;
    const int E = c->n_embd, ne = c->n_expert, nu = c->n_expert_used, ff = c->expert_ff, sff = c->shexp_ff;
    const int bpr = b->bpr;

    /* 1) router + gate/up dell'esperto condiviso, per tutti i token */
    quant_rows(b->xn, n, E, b->xq);
    mm_job j1[3] = {
        job(L->gate_inp,   -1, n, b->xq, b->xn, E, b->router, ne),
        job(L->gate_shexp, -1, n, b->xq, b->xn, E, b->sg, sff),
        job(L->up_shexp,   -1, n, b->xq, b->xn, E, b->su, sff),
    };
    run_jobs(j1, 3);
    PROF(P_MOE_ROUTER);

    /* 2) per token: i migliori nu esperti, pesi = softmax sui selezionati */
    int count[1024] = {0};
    int t;
    #pragma omp parallel for if (n > 16)
    for (t = 0; t < n; t++) {
        const float *r = b->router + (size_t)t * ne;
        int *sel = b->sel + t * nu;
        float *ws = b->wsel + t * nu;
        top_k(r, ne, nu, sel);
        float sum = 0;
        for (int s = 0; s < nu; s++) { ws[s] = expf(r[sel[s]] - r[sel[0]]); sum += ws[s]; }
        for (int s = 0; s < nu; s++) ws[s] /= sum;
    }
    for (int i = 0; i < n * nu; i++) count[b->sel[i]]++;

    /* 3) raggruppa per esperto: ogni esperto attivo viene letto una volta sola
          per tutti i token che lo usano */
    int offset[1024], fill[1024];
    int n_slots = 0;
    for (int e = 0; e < ne; e++) { offset[e] = n_slots; fill[e] = 0; n_slots += count[e]; }
    for (int t = 0; t < n; t++)
        for (int s = 0; s < nu; s++) {
            const int e = b->sel[t * nu + s];
            const int slot = offset[e] + fill[e]++;
            b->slot_of[t * nu + s] = slot;
            b->slot_tok[slot] = t;
        }
    /* copia in float solo se serve (esperti F32 o L2E_EXACT): con un blocco
       lungo sono centinaia di MB per layer */
    const int il_ = (int)(L - m->layers);
    const uint32_t gtype = m->xs ? xs_layer(m->xs, il_)->type[XS_GATE] : L->gate_exps->type;
    const int need_f = exact_mode() || gtype == GGML_TYPE_F32;
    const int use_gpu = m->gpu && m->xs && n >= m->gpu_min_batch && !exact_mode();
    int sl;
    #pragma omp parallel for if (n_slots > 16)
    for (sl = 0; sl < (use_gpu ? 0 : n_slots); sl++) {
        const int t = b->slot_tok[sl];
        memcpy(b->xe + (size_t)sl * bpr, b->xq + (size_t)t * bpr, sizeof(block_q8_K) * bpr);
        if (need_f) memcpy(b->xef + (size_t)sl * E, b->xn + (size_t)t * E, sizeof(float) * E);
    }

    /* esperti dal file separato: quelli mancanti si leggono dall'SSD */
    const int il = (int)(L - m->layers);
    const xs_layer_desc *D = m->xs ? xs_layer(m->xs, il) : NULL;
    static const uint8_t *rec[1024];
    if (m->xs) {
        int ids[1024], na = 0;
        for (int e = 0; e < ne; e++) if (count[e]) ids[na++] = e;
        PROF(P_MOE_ROUTER);
        const uint8_t *p[1024];
        xs_fetch(m->xs, il, ids, na, p);
        for (int k = 0; k < na; k++) rec[ids[k]] = p[k];
        PROF(P_MOE_IO);
        /* prefetch: il router del layer successivo applicato allo stato attuale
           indovina quasi sempre gran parte dei suoi esperti; la lettura parte
           subito e si sovrappone al calcolo di questo layer e del prossimo mixer */
        if (il + 1 < c->n_layer) prefetch_guess(m, il + 1, n);
    }

    if (use_gpu) {
        /* Divisione degli esperti: la GPU paga il PCIe (uguale per ogni esperto),
           la CPU il calcolo (cresce con i token). Alla CPU vanno gli esperti con
           meno token, fino a una quota cpu_frac del costo, adattata layer per layer
           in modo che CPU e GPU finiscano insieme. */
        struct moe_gpu *G = m->gpu;
        static cpu_part P;
        static unsigned char on_cpu[1024];
        memset(on_cpu, 0, sizeof(on_cpu));
        int by_cnt[1024], nb = 0;
        for (int cnt = 1; cnt <= n; cnt++)          /* esperti in ordine di token crescenti */
            for (int e = 0; e < ne; e++) if (count[e] == cnt) by_cnt[nb++] = e;
        /* k esperti piu' leggeri alla CPU: si sceglie k che minimizza il piu' lento dei due */
        int best_k = 0;
        double best = 1e30, cpu_t = G->t_shared;
        for (int k = 0; k <= nb; k++) {
            if (k > 0) cpu_t += G->t_exp + G->t_tok * count[by_cnt[k - 1]];
            const double gpu_t = G->t_gpu * (nb - k);
            const double tt = cpu_t > gpu_t ? cpu_t : gpu_t;
            if (tt < best) { best = tt; best_k = k; }
        }
        if (getenv("L2E_GPU_ALL")) best_k = 0;   /* tutti gli esperti sulla GPU (per confronto) */
        for (int k = 0; k < best_k; k++) on_cpu[by_cnt[k]] = 1;
        int ids[1024], na = 0;
        P.m = m; P.L = L; P.D = D; P.rec = rec; P.offset = offset; P.count = count;
        P.n = n; P.ne = 0; P.next = 0; P.tokens = 0;
        memset(P.t_kind, 0, sizeof(P.t_kind));
        for (int e = 0; e < ne; e++) {
            if (!count[e]) continue;
            if (on_cpu[e]) { P.ids[P.ne++] = e; P.tokens += count[e]; } else ids[na++] = e;
        }
        P.ng = (P.ne + CPU_GROUP - 1) / CPU_GROUP;
        PROF(P_MOE_ROUTER);
        const double t_start = l2e_time();
        const uint64_t done = moe_gpu_run(m, L, n, ids, na, offset, count, rec, n_slots, on_cpu, cpu_part_task, &P);
        PROF(P_MOE_GATEUP);
        /* il resto della parte CPU; si annota quando la GPU finisce */
        double t_gpu_end = 0;
        while (cpu_part_task(&P))
            if (!t_gpu_end && gpu_done(done)) t_gpu_end = l2e_time();
        PROF(P_MOE_ACT);
        gpu_wait(done);
        if (!t_gpu_end) t_gpu_end = l2e_time();
        PROF(P_MOE_DOWN);
        /* aggiornamento dei ritmi (media mobile) */
        {
            const double a = 0.3;
            const double tc = P.t_kind[0] + P.t_kind[1] + P.t_kind[2];
            if (P.tokens > 0) {
                /* il fisso per esperto resta stimato, si corregge il costo per token */
                const double per_tok = (tc - G->t_exp * P.ne) / P.tokens;
                if (per_tok > 0) G->t_tok = (1 - a) * G->t_tok + a * per_tok;
            }
            G->t_shared = (1 - a) * G->t_shared + a * P.t_kind[3];
            /* fine della GPU vista tra un compito CPU e l'altro: precisa a meno di un compito */
            if (na > 0) {
                const double tg = (t_gpu_end - t_start) / na;
                G->t_gpu = (1 - a) * G->t_gpu + a * tg;
            }
            if (getenv("L2E_GPU_LOG"))
                fprintf(stderr, "[gpu layer %d: CPU %d esperti %d token %.0f ms (+condiviso %.0f), GPU %d esperti %.0f ms; per token CPU %.1f us, per esperto GPU %.2f ms]\n",
                        il, P.ne, P.tokens, tc * 1e3, P.t_kind[3] * 1e3, na, (t_gpu_end - t_start) * 1e3,
                        G->t_tok * 1e6, G->t_gpu * 1e3);
        }
        const float *ho = (const float *)gpu_map(G->hout);
        #pragma omp parallel for if (n > 4)
        for (t = 0; t < n; t++) {
            float *out = b->out + (size_t)t * E;
            const float sgate = sigmoidf(vec_dot_f32(E, F(L->gate_inp_shexp), b->xn + (size_t)t * E));
            const float *sd = b->sd + (size_t)t * E, *h = ho + (size_t)t * E;
            for (int i = 0; i < E; i++) out[i] = sgate * sd[i] + h[i];
            for (int s2 = 0; s2 < nu; s2++)
                if (on_cpu[b->sel[t * nu + s2]])
                    axpy8(E, b->wsel[t * nu + s2], b->d + (size_t)b->slot_of[t * nu + s2] * E, out);
        }
        PROF(P_MOE_COMB);
        if (moe_check_on()) moe_check(m, L, n, rec, D, "GPU");
        return;
    }

    static mm_job jobs[2 * 1024 + 1];
    int nj = 0;
    for (int e = 0; e < ne; e++) {
        if (!count[e]) continue;
        const size_t o = (size_t)offset[e];
        if (D) {
            jobs[nj++] = job_xs(D, XS_GATE, rec[e], count[e], b->xe + o * bpr, b->xef + o * E, E, b->g + o * ff, ff);
            jobs[nj++] = job_xs(D, XS_UP,   rec[e], count[e], b->xe + o * bpr, b->xef + o * E, E, b->u + o * ff, ff);
        } else {
            jobs[nj++] = job(L->gate_exps, e, count[e], b->xe + o * bpr, b->xef + o * E, E, b->g + o * ff, ff);
            jobs[nj++] = job(L->up_exps,   e, count[e], b->xe + o * bpr, b->xef + o * E, E, b->u + o * ff, ff);
        }
    }
    PROF(P_MOE_ROUTER);
    run_jobs(jobs, nj);
    PROF(P_MOE_GATEUP);

    /* 4) SwiGLU: silu(gate) * up, poi quantizzazione per la proiezione down */
    #pragma omp parallel for if (n_slots > 16)
    for (sl = 0; sl < n_slots; sl++) {
        float *g = b->g + (size_t)sl * ff;
        const float *u = b->u + (size_t)sl * ff;
        for (int i = 0; i < ff; i++) g[i] = silu(g[i]) * u[i];
        quantize_row_q8_K(g, b->hq + (size_t)sl * (ff / QK_K), ff);
    }
    #pragma omp parallel for if (n > 4)
    for (t = 0; t < n; t++) {
        float *g = b->sg + (size_t)t * sff;
        const float *u = b->su + (size_t)t * sff;
        for (int i = 0; i < sff; i++) g[i] = silu(g[i]) * u[i];
        quantize_row_q8_K(g, b->shq + (size_t)t * (sff / QK_K), sff);
    }

    PROF(P_MOE_ACT);
    /* 5) proiezioni down di tutti gli esperti attivi e di quello condiviso */
    nj = 0;
    for (int e = 0; e < ne; e++) {
        if (!count[e]) continue;
        const size_t o = (size_t)offset[e];
        if (D) jobs[nj++] = job_xs(D, XS_DOWN, rec[e], count[e], b->hq + o * (ff / QK_K), b->g + o * ff, ff, b->d + o * E, E);
        else   jobs[nj++] = job(L->down_exps, e, count[e], b->hq + o * (ff / QK_K), b->g + o * ff, ff, b->d + o * E, E);
    }
    jobs[nj++] = job(L->down_shexp, -1, n, b->shq, b->sg, sff, b->sd, E);
    run_jobs(jobs, nj);
    PROF(P_MOE_DOWN);

    /* 6) combinazione: somma pesata degli esperti + condiviso * sigmoid(w . x) */
    #pragma omp parallel for if (n > 4)
    for (t = 0; t < n; t++) {
        float *out = b->out + (size_t)t * E;
        const float sgate = sigmoidf(vec_dot_f32(E, F(L->gate_inp_shexp), b->xn + (size_t)t * E));
        const float *sd = b->sd + (size_t)t * E;
        for (int i = 0; i < E; i++) out[i] = sgate * sd[i];
        for (int s = 0; s < nu; s++)
            axpy8(E, b->wsel[t * nu + s], b->d + (size_t)b->slot_of[t * nu + s] * E, out);
    }
    PROF(P_MOE_COMB);
    if (moe_check_on() && D && n >= 16) moe_check(m, L, n, rec, D, "CPU");
}

/* ================================================================== forward */

float *model_forward_batch(model *m, const int32_t *tokens, int n, int pos0, int logits_mode) {
    const model_config *c = &m->c;
    model_buffers *b = m->b;
    const int E = c->n_embd;
    if (n < 1 || n > m->max_batch) { fprintf(stderr, "model: blocco di %d token non valido\n", n); exit(1); }
    if (pos0 + n > m->max_ctx) { fprintf(stderr, "model: contesto pieno (%d)\n", m->max_ctx); exit(1); }

    for (int t = 0; t < n; t++)
        dequantize_row(m->tok_embd->type, m->tok_embd->data + (size_t)tokens[t] * m->tok_embd->row_bytes,
                       b->x + (size_t)t * E, E);
    /* il layer 0 si legge mentre si calcola il suo mixer (stima dagli embedding) */
    if (m->xs) prefetch_guess(m, 0, n);

    int t;
    for (int il = 0; il < c->n_layer; il++) {
        const layer_weights *L = &m->layers[il];
        double t0 = l2e_time();
        #pragma omp parallel for if (n > 4)
        for (t = 0; t < n; t++) rmsnorm(b->xn + (size_t)t * E, b->x + (size_t)t * E, F(L->attn_norm), E, c->rms_eps);
        if (L->is_recurrent) delta_net(m, L, n);
        else                 attention(m, L, n, pos0);
        for (size_t i = 0; i < (size_t)n * E; i++) b->x[i] += b->out[i];
        double t1 = l2e_time();
        if (L->is_recurrent) m->timing.t_delta += t1 - t0; else m->timing.t_attn += t1 - t0;

        #pragma omp parallel for if (n > 4)
        for (t = 0; t < n; t++) rmsnorm(b->xn + (size_t)t * E, b->x + (size_t)t * E, F(L->post_norm), E, c->rms_eps);
        moe(m, L, n);
        for (size_t i = 0; i < (size_t)n * E; i++) b->x[i] += b->out[i];
        m->timing.t_moe += l2e_time() - t1;
    }

    if (logits_mode == LOGITS_NONE) return NULL;
    double t0 = l2e_time();
    const int first = logits_mode == LOGITS_LAST ? n - 1 : 0;
    const int nl = n - first;
    for (t = 0; t < nl; t++)
        rmsnorm(b->xn + (size_t)t * E, b->x + (size_t)(first + t) * E, F(m->output_norm), E, c->rms_eps);
    quant_rows(b->xn, nl, E, b->xq);
    mm_job jo = job(m->output, -1, nl, b->xq, b->xn, E, b->logits, (size_t)c->n_vocab);
    run_jobs(&jo, 1);
    m->timing.t_output += l2e_time() - t0;
    return b->logits;
}

float *model_forward(model *m, int32_t token, int pos) {
    return model_forward_batch(m, &token, 1, pos, LOGITS_LAST);
}
