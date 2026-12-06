/*
 * l2e_run <file.gguf> (-p testo | -f file) [opzioni]
 *
 * Genera testo con decodifica greedy (sempre il token piu' probabile).
 *   -n N         token da generare (default 64)
 *   -c N         contesto massimo (default 4096)
 *   -t N         thread (default 8)
 *   -b N         token per blocco nell'elaborazione del prompt (default 64)
 *   --max-prompt N  tronca il prompt a N token (per benchmark confrontabili)
 *   --chat       avvolge il testo nel template di chat (senza "thinking")
 *   --dump FILE  scrive per ogni passo i top-K token con log-probabilita' (JSON lines)
 *   --top K      K per --dump (default 10)
 *   --ppl N      calcola la perplexity del testo a blocchi di N token (come llama-perplexity)
 *   --chunks K   numero massimo di blocchi per --ppl
 *   --experts F  esperti dal file separato F (creato con l2e_split), letti dall'SSD
 *   --cache GB   RAM per la cache degli esperti (default 8; 0 = minimo)
 *   --warm       riempie subito la cache leggendo gli esperti in sequenza
 *   --prefetch K esperti del layer successivo da pre-caricare in generazione (default 8, 0 = no)
 *   --gpu        esperti MoE dei blocchi lunghi sulla GPU (Vulkan; richiede --experts)
 *   --gpu-device N  scheda dedicata da usare (default: la prima; le integrate non si usano)
 *   --gpu-min N  token minimi di un blocco per usare la GPU (default 256)
 */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "gguf.h"
#include "expert_store.h"
#include "model.h"
#include "tokenizer.h"
#include "util.h"

static char *read_file(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *buf = (char *)malloc((size_t)n + 1);
    *len = fread(buf, 1, (size_t)n, f);
    buf[*len] = 0;
    fclose(f);
    return buf;
}

static int argmax(const float *x, int n) {
    int b = 0;
    for (int i = 1; i < n; i++) if (x[i] > x[b]) b = i;
    return b;
}

/* scrive i top-K come log-probabilita' (log-softmax calcolato in double) */
static void dump_top(FILE *f, int step, int chosen, const float *logits, int n, int K) {
    double mx = logits[0];
    for (int i = 1; i < n; i++) if (logits[i] > mx) mx = logits[i];
    double sum = 0;
    for (int i = 0; i < n; i++) sum += exp((double)logits[i] - mx);
    const double lse = mx + log(sum);
    int top[64];
    for (int k = 0; k < K; k++) {
        int best = -1;
        for (int i = 0; i < n; i++) {
            int taken = 0;
            for (int t = 0; t < k; t++) taken |= top[t] == i;
            if (!taken && (best < 0 || logits[i] > logits[best])) best = i;
        }
        top[k] = best;
    }
    fprintf(f, "{\"step\": %d, \"chosen\": %d, \"top\": [", step, chosen);
    for (int k = 0; k < K; k++) fprintf(f, "%s[%d, %.6f]", k ? ", " : "", top[k], logits[top[k]] - lse);
    fprintf(f, "]}\n");
    fflush(f);
}

/* statistiche della cache esperti (differenza rispetto a "prima", se data) */
static void print_xs(const char *what, xs_stats s, const xs_stats *prima) {
    if (prima) {
        s.hits -= prima->hits; s.misses -= prima->misses; s.prefetched -= prima->prefetched;
        s.prefetch_used -= prima->prefetch_used; s.bytes_read -= prima->bytes_read; s.t_wait -= prima->t_wait; s.t_issue -= prima->t_issue;
    }
    const double tot = (double)(s.hits + s.misses);
    fprintf(stderr, "[%s: %.1f%% trovati in RAM (%llu/%llu), prefetch %llu di cui usati %llu, letti %.2f GB, attesa SSD %.2f s, avvio prefetch %.2f s]\n",
            what, tot > 0 ? 100.0 * s.hits / tot : 0.0, s.hits, (unsigned long long)tot, s.prefetched, s.prefetch_used,
            s.bytes_read / 1073741824.0, s.t_wait, s.t_issue);
}

int main(int argc, char **argv) {
    l2e_require_cpu();
    if (argc < 4) {
        fprintf(stderr, "uso: %s <gguf> (-p testo | -f file) [-n N] [-c N] [-t N] [--chat] [--dump FILE] [--top K]\n", argv[0]);
        return 1;
    }
    SetConsoleOutputCP(CP_UTF8);
    /* I thread OpenMP restano attivi tra una regione parallela e l'altra invece
       di addormentarsi: per ogni token ci sono centinaia di regioni brevi. */
    if (!getenv("OMP_WAIT_POLICY")) _putenv_s("OMP_WAIT_POLICY", "ACTIVE");
    const char *text = NULL;
    char *owned = NULL;
    size_t len = 0;
    int n_gen = 64, n_ctx = 4096, threads = 8, chat = 0, topk = 10, ppl_ctx = 0, ppl_chunks = 0, batch = 64, max_prompt = 0;
    const char *dump_path = NULL, *experts_path = NULL;
    double cache_gb = 8;
    int prefetch = 8, warm = 0, use_gpu = 0, gpu_dev = -1, gpu_min = 256;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "-p") && i + 1 < argc) { text = argv[++i]; len = strlen(text); }
        else if (!strcmp(argv[i], "-f") && i + 1 < argc) {
            owned = read_file(argv[++i], &len);
            if (!owned) { fprintf(stderr, "impossibile leggere %s\n", argv[i]); return 1; }
            text = owned;
        }
        else if (!strcmp(argv[i], "-n") && i + 1 < argc) n_gen = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-c") && i + 1 < argc) n_ctx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-t") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-b") && i + 1 < argc) batch = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--max-prompt") && i + 1 < argc) max_prompt = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--chat")) chat = 1;
        else if (!strcmp(argv[i], "--dump") && i + 1 < argc) dump_path = argv[++i];
        else if (!strcmp(argv[i], "--top") && i + 1 < argc) topk = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ppl") && i + 1 < argc) ppl_ctx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--chunks") && i + 1 < argc) ppl_chunks = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--experts") && i + 1 < argc) experts_path = argv[++i];
        else if (!strcmp(argv[i], "--cache") && i + 1 < argc) cache_gb = atof(argv[++i]);
        else if (!strcmp(argv[i], "--prefetch") && i + 1 < argc) prefetch = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--warm")) warm = 1;
        else if (!strcmp(argv[i], "--gpu")) use_gpu = 1;
        else if (!strcmp(argv[i], "--gpu-device") && i + 1 < argc) { use_gpu = 1; gpu_dev = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "--gpu-min") && i + 1 < argc) gpu_min = atoi(argv[++i]);
    }
    if (!text) { fprintf(stderr, "manca il testo (-p o -f)\n"); return 1; }
    if (topk > 64) topk = 64;
    omp_set_num_threads(threads);

    double t0 = l2e_time();
    gguf_file f;
    if (gguf_open(&f, argv[1])) return 1;
    tokenizer *tk = tok_load(&f);
    model *m = model_load(&f, n_ctx, batch);
    if (!tk || !m) return 1;
    if (!experts_path && !model_has_experts(m)) {
        fprintf(stderr, "questo e' un GGUF base senza esperti: serve --experts <file.l2ex>\n");
        return 1;
    }
    if (experts_path) {
        m->xs = xs_open(experts_path, &f, (size_t)(cache_gb * 1073741824.0));
        if (!m->xs) return 1;
        m->prefetch = prefetch;
        fprintf(stderr, "[esperti da %s: cache %d slot = %.2f GB, prefetch %d]\n", experts_path,
                xs_n_slots(m->xs), xs_n_slots(m->xs) * (double)xs_slot_bytes(m->xs) / 1073741824.0, prefetch);
        if (warm) {
            const double tw = xs_warm(m->xs);
            const double gb = xs_n_slots(m->xs) * (double)xs_slot_bytes(m->xs) / 1073741824.0;
            fprintf(stderr, "[cache riempita in %.2f s (%.1f GB/s)]\n", tw, gb / tw);
        }
    }
    if (use_gpu && model_gpu_init(m, gpu_dev, gpu_min)) fprintf(stderr, "[GPU non disponibile: solo CPU]\n");
    fprintf(stderr, "[modello pronto in %.2f s, %d thread]\n", l2e_time() - t0, threads);

    if (ppl_ctx > 0) {
        /* Perplexity come llama-perplexity: blocchi di ppl_ctx token, ognuno
           valutato da zero; si conta solo la seconda meta' di ogni blocco. */
        int32_t *toks = (int32_t *)malloc(sizeof(int32_t) * (len + 16));
        int nt = tok_encode(tk, text, len, 0, toks, (int)len + 16);
        int n_chunk = nt / ppl_ctx;
        if (ppl_chunks > 0 && ppl_chunks < n_chunk) n_chunk = ppl_chunks;
        if (n_chunk < 1 || ppl_ctx > n_ctx) { fprintf(stderr, "testo troppo corto o contesto troppo piccolo\n"); return 1; }
        const int first = ppl_ctx / 2;
        double nll = 0;
        int count = 0;
        double t = l2e_time();
        printf("perplexity: %d token, %d blocchi da %d\n", nt, n_chunk, ppl_ctx);
        for (int ch = 0; ch < n_chunk; ch++) {
            model_reset(m);
            const int32_t *tk_ch = toks + (size_t)ch * ppl_ctx;
            for (int j0 = 0; j0 < ppl_ctx - 1; j0 += batch) {
                const int nb = (ppl_ctx - 1 - j0) < batch ? (ppl_ctx - 1 - j0) : batch;
                const int need = j0 + nb > first;
                const float *all = model_forward_batch(m, tk_ch + j0, nb, j0, need ? LOGITS_ALL : LOGITS_NONE);
                if (!need) continue;
                for (int jj = 0; jj < nb; jj++) {
                    const int j = j0 + jj;
                    if (j < first) continue;
                    const float *lg = all + (size_t)jj * m->c.n_vocab;
                    double mx = lg[0];
                    for (int i = 1; i < m->c.n_vocab; i++) if (lg[i] > mx) mx = lg[i];
                    double sum = 0;
                    for (int i = 0; i < m->c.n_vocab; i++) sum += exp((double)lg[i] - mx);
                    nll += (mx + log(sum)) - lg[tk_ch[j + 1]];
                    count++;
                }
            }
            printf("[%d]%.4f ", ch + 1, exp(nll / count));
            fflush(stdout);
        }
        printf("\nPPL finale = %.4f  (%d token valutati, %.1f s)\n", exp(nll / count), count, l2e_time() - t);
        if (m->xs) print_xs("esperti", xs_get_stats(m->xs), NULL);
        free(toks);
        return 0;
    }

    /* prompt */
    char *prompt = (char *)text;
    size_t plen = len;
    if (chat) {
        const char *pre = "<|im_start|>user\n";
        const char *post = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        plen = strlen(pre) + len + strlen(post);
        prompt = (char *)malloc(plen + 1);
        snprintf(prompt, plen + 1, "%s%.*s%s", pre, (int)len, text, post);
    }
    int32_t *ids = (int32_t *)malloc(sizeof(int32_t) * (plen + 16 + (size_t)n_gen));
    int n_prompt = tok_encode(tk, prompt, plen, 1, ids, (int)plen + 16);
    if (max_prompt > 0 && n_prompt > max_prompt) n_prompt = max_prompt;
    if (n_prompt + n_gen > n_ctx) { fprintf(stderr, "prompt troppo lungo per il contesto\n"); return 1; }

    FILE *dump = dump_path ? fopen(dump_path, "w") : NULL;
    const int32_t eos = tok_eos(tk), im_end = tok_find(tk, "<|im_end|>");

    /* elaborazione del prompt a blocchi di 'batch' token */
    fwrite(prompt, 1, plen, stdout);
    fflush(stdout);
    double tp = l2e_time();
    float *logits = NULL;
    for (int i = 0; i < n_prompt; i += batch) {
        const int nb = n_prompt - i < batch ? n_prompt - i : batch;
        logits = model_forward_batch(m, ids + i, nb, i, i + nb == n_prompt ? LOGITS_LAST : LOGITS_NONE);
    }
    tp = l2e_time() - tp;
    model_timing tim_prompt = m->timing;
    xs_stats xs_prompt = {0};
    if (m->xs) xs_prompt = xs_get_stats(m->xs);

    /* generazione */
    double tg = l2e_time();
    int n_done = 0;
    char piece[512];
    for (int s = 0; s < n_gen; s++) {
        int next = argmax(logits, m->c.n_vocab);
        if (dump) dump_top(dump, s, next, logits, m->c.n_vocab, topk);
        if (next == eos || next == im_end) break;
        int k = tok_decode(tk, next, piece, (int)sizeof(piece));
        if (k > 0) { fwrite(piece, 1, (size_t)k, stdout); fflush(stdout); }
        n_done++;
        if (s + 1 < n_gen) logits = model_forward(m, next, n_prompt + s);
    }
    tg = l2e_time() - tg;
    printf("\n");

    /* profilo della sola generazione */
    model_timing tt = m->timing;
    tt.t_attn -= tim_prompt.t_attn; tt.t_delta -= tim_prompt.t_delta;
    tt.t_moe -= tim_prompt.t_moe;   tt.t_output -= tim_prompt.t_output;
    double tot = tt.t_attn + tt.t_delta + tt.t_moe + tt.t_output;
    fprintf(stderr, "\n[prompt: %d token in %.2f s = %.1f token/s]\n", n_prompt, tp, n_prompt / tp);
    {
        const model_timing *p = &tim_prompt;
        double pt = p->t_attn + p->t_delta + p->t_moe + p->t_output;
        fprintf(stderr, "[tempo prompt: attention %.0f%%, DeltaNet %.0f%%, MoE %.0f%%, output %.0f%%]\n",
                100 * p->t_attn / pt, 100 * p->t_delta / pt, 100 * p->t_moe / pt, 100 * p->t_output / pt);
        if (getenv("L2E_PROF")) {
            fprintf(stderr, "[dettaglio prompt, ms]");
            for (int i = 0; i < P_COUNT; i++) fprintf(stderr, " %s=%.0f", model_prof_names[i], p->sub[i] * 1e3);
            fprintf(stderr, "\n");
        }
    }
    fprintf(stderr, "[generazione: %d token in %.2f s = %.1f token/s]\n", n_done, tg, n_done > 0 ? n_done / tg : 0.0);
    fprintf(stderr, "[tempo: attention %.0f%%, DeltaNet %.0f%%, MoE %.0f%%, output %.0f%%]\n",
            100 * tt.t_attn / tot, 100 * tt.t_delta / tot, 100 * tt.t_moe / tot, 100 * tt.t_output / tot);

    if (m->xs) {
        print_xs("esperti, prompt", xs_prompt, NULL);
        print_xs("esperti, generazione", xs_get_stats(m->xs), &xs_prompt);
    }

    if (dump) fclose(dump);
    if (chat) free(prompt);
    free(ids); free(owned);
    if (m->xs) xs_close(m->xs);
    model_free(m);
    tok_free(tk);
    gguf_close(&f);
    return 0;
}
