/*
 * l2e_server <modello.gguf> [opzioni]
 *
 * Server HTTP compatibile con l'API OpenAI (quella usata da opencode tramite
 * @ai-sdk/openai-compatible, e da llama-server):
 *   GET  /v1/models
 *   POST /v1/chat/completions   (stream SSE o risposta unica; tools; reasoning_content)
 *   GET  /health
 *
 * Opzioni:
 *   --host H       indirizzo (default 127.0.0.1)
 *   --port P       porta (default 8091)
 *   -c N           contesto massimo per conversazione (default 32768)
 *   -t N           thread (default 16)
 *   -b N           token per blocco nel prompt (default 512)
 *   --slots N      conversazioni tenute in memoria contemporaneamente (default 2)
 *   --name ID      nome del modello nelle risposte (default: nome del file)
 *   --experts F --cache GB --prefetch K --warm   esperti dall'SSD (vedi l2e_run)
 *   --gpu [--gpu-device N] [--gpu-min N]         prompt lunghi sulla GPU (vedi l2e_run)
 *
 * Riuso del prompt: ogni richiesta riparte dal punto piu' lungo gia' calcolato.
 * Gli stati DeltaNet non si possono riavvolgere, quindi si salvano copie
 * ("checkpoint") in punti utili: fine del prompt di sistema e inizio della
 * risposta dell'assistente. Alla richiesta successiva della stessa
 * conversazione si riparte da li' invece che da zero.
 *
 * Le richieste si servono una alla volta (il modello usa gia' tutti i core).
 */
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "chat.h"
#include "expert_store.h"
#include "gguf.h"
#include "json.h"
#include "model.h"
#include "tokenizer.h"
#include "util.h"
#include "l2e_chat_page.h"

#pragma comment(lib, "ws2_32.lib")

#define N_CP 4

typedef struct { int n; void *rec; uint64_t used; } checkpoint;

typedef struct {
    float   *k, *v, *ssm, *conv;
    int32_t *tok;          /* tok[0..n) = token gia' elaborati nello stato */
    int      n;
    checkpoint cp[N_CP];
    uint64_t used;
} slot;

static struct {
    model     *m;
    tokenizer *tk;
    slot      *slots;
    int        n_slots, batch, ctx;
    char       name[256];
    int32_t    im_start, im_end, eos;
    uint64_t   clock;
    uint64_t   rng;
} S;

/* ================================================================ HTTP */

static int send_all(SOCKET s, const char *p, size_t n) {
    while (n > 0) {
        int k = send(s, p, n > (1 << 20) ? (1 << 20) : (int)n, 0);
        if (k <= 0) return 0;
        p += k; n -= (size_t)k;
    }
    return 1;
}

static int send_str(SOCKET s, const char *p) { return send_all(s, p, strlen(p)); }

static void respond(SOCKET s, int code, const char *type, const char *body) {
    char h[256];
    const char *msg = code == 200 ? "OK" : code == 400 ? "Bad Request" : code == 404 ? "Not Found" : "Error";
    snprintf(h, sizeof(h), "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n",
             code, msg, type, strlen(body));
    send_str(s, h);
    send_str(s, body);
}

static void respond_error(SOCKET s, int code, const char *message) {
    sbuf b = {0};
    sb_puts(&b, "{\"error\":{\"message\":");
    sb_json_str(&b, message, strlen(message));
    sb_printf(&b, ",\"type\":\"%s\",\"code\":%d}}", code == 400 ? "invalid_request_error" : "server_error", code);
    respond(s, code, "application/json", b.p);
    sb_free(&b);
}

typedef struct { char method[16], path[512]; char *body; size_t body_len; } http_req;

static const char *find_header(const char *hdr, const char *name) {
    const size_t n = strlen(name);
    for (const char *p = hdr; (p = strchr(p, '\n')) != NULL; ) {
        p++;
        if (!_strnicmp(p, name, n) && p[n] == ':') {
            p += n + 1;
            while (*p == ' ') p++;
            return p;
        }
    }
    return NULL;
}

/* legge una richiesta completa (intestazioni + corpo, anche "chunked") */
static int read_request(SOCKET s, http_req *r) {
    sbuf b = {0};
    char tmp[65536];
    size_t hdr_end = 0;
    while (!hdr_end) {
        int k = recv(s, tmp, sizeof(tmp), 0);
        if (k <= 0) { sb_free(&b); return 0; }
        sb_put(&b, tmp, (size_t)k);
        char *e = strstr(b.p, "\r\n\r\n");
        if (e) hdr_end = (size_t)(e - b.p) + 4;
        if (b.n > (1 << 20) && !hdr_end) { sb_free(&b); return 0; }
    }
    b.p[hdr_end - 2] = 0;
    if (sscanf(b.p, "%15s %511s", r->method, r->path) != 2) { sb_free(&b); return 0; }
    const char *cl = find_header(b.p, "Content-Length");
    const char *te = find_header(b.p, "Transfer-Encoding");
    sbuf body = {0};
    sb_put(&body, b.p + hdr_end, b.n - hdr_end);
    if (cl) {
        const size_t want = (size_t)_strtoui64(cl, NULL, 10);
        if (want > ((size_t)256 << 20)) { sb_free(&b); sb_free(&body); return 0; }
        while (body.n < want) {
            int k = recv(s, tmp, sizeof(tmp), 0);
            if (k <= 0) break;
            sb_put(&body, tmp, (size_t)k);
        }
        if (body.n > want) body.n = want;
    } else if (te && !_strnicmp(te, "chunked", 7)) {
        sbuf out = {0};
        size_t pos = 0;
        for (;;) {
            char *crlf;
            while (!(crlf = body.p ? strstr(body.p + pos, "\r\n") : NULL)) {
                int k = recv(s, tmp, sizeof(tmp), 0);
                if (k <= 0) goto done;
                sb_put(&body, tmp, (size_t)k);
            }
            const size_t len = strtoul(body.p + pos, NULL, 16);
            pos = (size_t)(crlf - body.p) + 2;
            if (len == 0) break;
            while (body.n < pos + len + 2) {
                int k = recv(s, tmp, sizeof(tmp), 0);
                if (k <= 0) goto done;
                sb_put(&body, tmp, (size_t)k);
            }
            sb_put(&out, body.p + pos, len);
            pos += len + 2;
        }
    done:
        sb_free(&body);
        body = out;
    }
    sb_free(&b);
    if (!body.p) sb_put(&body, "", 0);
    r->body = body.p;
    r->body_len = body.n;
    return 1;
}

/* ================================================================ campionamento */

typedef struct {
    double temperature, top_p, min_p, presence, frequency;
    int    top_k;
} sampling;

static double rnd(void) {
    S.rng ^= S.rng << 13; S.rng ^= S.rng >> 7; S.rng ^= S.rng << 17;
    return (double)(S.rng >> 11) / 9007199254740992.0;
}

static int sample(float *logits, int nv, const sampling *sp, const int *counts) {
    if (counts && (sp->presence != 0 || sp->frequency != 0))
        for (int i = 0; i < nv; i++)
            if (counts[i]) logits[i] -= (float)(sp->presence + sp->frequency * counts[i]);
    if (sp->temperature <= 0) {
        int b = 0;
        for (int i = 1; i < nv; i++) if (logits[i] > logits[b]) b = i;
        return b;
    }
    /* i K migliori, in ordine decrescente */
    int K = sp->top_k > 0 ? sp->top_k : 256;
    if (K > 1024) K = 1024;
    int idx[1024], n = 0;
    for (int i = 0; i < nv; i++) {
        if (n == K && logits[i] <= logits[idx[n - 1]]) continue;
        int j = n < K ? n++ : n - 1;
        while (j > 0 && logits[idx[j - 1]] < logits[i]) { idx[j] = idx[j - 1]; j--; }
        idx[j] = i;
    }
    double p[1024], sum = 0;
    for (int j = 0; j < n; j++) { p[j] = exp((logits[idx[j]] - logits[idx[0]]) / sp->temperature); sum += p[j]; }
    int keep = n;
    if (sp->min_p > 0) {
        for (int j = 1; j < keep; j++) if (p[j] < sp->min_p * p[0]) { keep = j; break; }
    }
    if (sp->top_p < 1) {
        double c = 0, tot = 0;
        for (int j = 0; j < keep; j++) tot += p[j];
        for (int j = 0; j < keep; j++) { c += p[j]; if (c >= sp->top_p * tot) { keep = j + 1; break; } }
    }
    sum = 0;
    for (int j = 0; j < keep; j++) sum += p[j];
    double r = rnd() * sum;
    for (int j = 0; j < keep; j++) { r -= p[j]; if (r <= 0) return idx[j]; }
    return idx[keep - 1];
}

/* ================================================================ slot e riuso */

static void use_slot(slot *s) {
    model *m = S.m;
    m->k_cache = s->k; m->v_cache = s->v; m->ssm_state = s->ssm; m->conv_state = s->conv;
    s->used = ++S.clock;
}

static int common_prefix(const int32_t *a, int na, const int32_t *b, int nb) {
    int i = 0;
    while (i < na && i < nb && a[i] == b[i]) i++;
    return i;
}

/* da dove si puo' ripartire in questo slot per il prompt T (al massimo nt-1) */
static int resume_point(const slot *s, const int32_t *T, int nt, int *cp_index) {
    const int p = common_prefix(s->tok, s->n, T, nt);
    int best = 0;
    *cp_index = -2;                                    /* -2: da zero, -1: stato attuale */
    if (p == s->n && s->n < nt) { best = s->n; *cp_index = -1; }
    for (int k = 0; k < N_CP; k++) {
        const checkpoint *c = &s->cp[k];
        if (c->n > 0 && c->n <= p && c->n < nt && c->n > best) { best = c->n; *cp_index = k; }
    }
    return best;
}

static void save_checkpoint(slot *s, int n) {
    for (int k = 0; k < N_CP; k++) if (s->cp[k].n == n) { s->cp[k].used = ++S.clock; model_rec_state_save(S.m, s->cp[k].rec); return; }
    int w = 0;
    for (int k = 1; k < N_CP; k++) if (s->cp[k].n == 0 || (s->cp[w].n != 0 && s->cp[k].used < s->cp[w].used)) w = k;
    s->cp[w].n = n;
    s->cp[w].used = ++S.clock;
    model_rec_state_save(S.m, s->cp[w].rec);
}

/* elabora T[from..to) nello slot; ritorna i logits dell'ultimo se richiesti */
static float *eval(slot *s, const int32_t *T, int from, int to, int want_logits) {
    float *lg = NULL;
    for (int i = from; i < to; i += S.batch) {
        const int nb = to - i < S.batch ? to - i : S.batch;
        memcpy(s->tok + i, T + i, sizeof(int32_t) * (size_t)nb);
        lg = model_forward_batch(S.m, T + i, nb, i, (want_logits && i + nb == to) ? LOGITS_LAST : LOGITS_NONE);
        s->n = i + nb;
    }
    return lg;
}

/* ================================================================ chat */

/* trattiene la coda di UTF-8 incompleta (un token puo' contenere mezzo carattere) */
static size_t utf8_complete(const char *s, size_t n) {
    size_t i = n;
    int back = 0;
    while (i > 0 && back < 4) {
        const unsigned char c = (unsigned char)s[i - 1];
        if ((c & 0xC0) == 0x80) { i--; back++; continue; }
        int need = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
        return (back + 1 >= need) ? n : i - 1;
    }
    return n;
}

static void put_chunk_head(sbuf *b, const char *id, long long created) {
    sb_puts(b, "data: {\"id\":\"");
    sb_puts(b, id);
    sb_printf(b, "\",\"object\":\"chat.completion.chunk\",\"created\":%lld,\"model\":", created);
    sb_json_str(b, S.name, strlen(S.name));
    sb_puts(b, ",\"choices\":[{\"index\":0,\"delta\":{");
}

static void put_tool_call(sbuf *b, const chat_tool_call *c, int index, int with_index) {
    char id[32];
    const uint64_t r1 = (uint64_t)(rnd() * 4294967296.0), r2 = (uint64_t)(rnd() * 4294967296.0);
    snprintf(id, sizeof(id), "call_%08llx%08llx", (unsigned long long)r1, (unsigned long long)r2);
    sb_puts(b, "{");
    if (with_index) sb_printf(b, "\"index\":%d,", index);
    sb_printf(b, "\"id\":\"%s\",\"type\":\"function\",\"function\":{\"name\":", id);
    sb_json_str(b, c->name, strlen(c->name));
    sb_puts(b, ",\"arguments\":");
    sb_json_str(b, c->arguments, strlen(c->arguments));
    sb_puts(b, "}}");
}

static void handle_chat(SOCKET sock, const http_req *r) {
    char err[256] = {0};
    jval *req = json_parse(r->body, r->body_len, err, sizeof(err));
    if (!req) { respond_error(sock, 400, err[0] ? err : "JSON non valido"); return; }
    const jval *messages = json_get(req, "messages");
    const jval *tools = json_get(req, "tools");
    const jval *tc = json_get(req, "tool_choice");
    if (tc && tc->t == J_STR && !strcmp(tc->s, "none")) tools = NULL;
    const int stream = json_bool(json_get(req, "stream"), 0);
    const int usage_in_stream = json_bool(json_get(json_get(req, "stream_options"), "include_usage"), 0);
    int thinking = json_bool(json_get(json_get(req, "chat_template_kwargs"), "enable_thinking"), 1);
    sampling sp;
    sp.temperature = json_num(json_get(req, "temperature"), 0.6);
    sp.top_p       = json_num(json_get(req, "top_p"), 0.95);
    sp.top_k       = (int)json_num(json_get(req, "top_k"), 20);
    sp.min_p       = json_num(json_get(req, "min_p"), 0.0);
    sp.presence    = json_num(json_get(req, "presence_penalty"), 0.0);
    sp.frequency   = json_num(json_get(req, "frequency_penalty"), 0.0);
    int max_tokens = (int)json_num(json_get(req, "max_completion_tokens"), json_num(json_get(req, "max_tokens"), -1));
    const jval *seed = json_get(req, "seed");
    if (seed && seed->t == J_NUM) S.rng = (uint64_t)seed->n * 2654435761ull + 1;

    char *prompt = chat_render(messages, tools, thinking, err, sizeof(err));
    if (!prompt) { respond_error(sock, 400, err); json_free(req); return; }
    const size_t plen = strlen(prompt);
    int32_t *T = (int32_t *)malloc(sizeof(int32_t) * (plen + 16));
    const int nt = tok_encode(S.tk, prompt, plen, 1, T, (int)plen + 16);
    free(prompt);
    if (nt >= S.ctx - 1) {
        snprintf(err, sizeof(err), "prompt di %d token oltre il contesto (%d): avviare il server con -c piu' grande", nt, S.ctx);
        respond_error(sock, 400, err); free(T); json_free(req); return;
    }
    if (max_tokens <= 0 || nt + max_tokens > S.ctx) max_tokens = S.ctx - nt;

    /* slot con il punto di ripresa piu' lungo (altrimenti il meno usato di recente) */
    int best = -1, best_res = 0, best_cp = -2;
    for (int i = 0; i < S.n_slots; i++) {
        int cpi;
        const int rp = resume_point(&S.slots[i], T, nt, &cpi);
        if (rp > best_res) { best = i; best_res = rp; best_cp = cpi; }
    }
    if (best < 0) {
        best = 0;
        for (int i = 1; i < S.n_slots; i++) if (S.slots[i].used < S.slots[best].used) best = i;
        best_res = 0; best_cp = -2;
    }
    slot *s = &S.slots[best];
    use_slot(s);
    const int p = common_prefix(s->tok, s->n, T, nt);
    for (int k = 0; k < N_CP; k++) if (s->cp[k].n > p) s->cp[k].n = 0;   /* checkpoint di un'altra strada */
    if (best_cp >= 0) model_rec_state_load(S.m, s->cp[best_cp].rec);
    else if (best_cp == -2) model_reset(S.m);
    s->n = best_res;

    /* intestazioni subito: il client sa che la richiesta e' partita */
    const long long created = (long long)time(NULL);
    char id[48];
    snprintf(id, sizeof(id), "chatcmpl-%llx", (unsigned long long)(S.rng = S.rng * 6364136223846793005ull + 1));
    int alive = 1;
    if (stream)
        alive = send_str(sock, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n");

    /* prompt: checkpoint all'inizio del 2o messaggio e all'inizio della risposta */
    double t0 = l2e_time();
    int marks[2] = { -1, -1 }, n_im = 0;
    for (int i = 0; i < nt; i++) if (T[i] == S.im_start) { if (++n_im == 2) marks[0] = i; marks[1] = i; }
    int pos = best_res;
    for (int k = 0; k < 2; k++)
        if (marks[k] > pos) { eval(s, T, pos, marks[k], 0); pos = marks[k]; save_checkpoint(s, pos); }
    float *logits = eval(s, T, pos, nt, 1);
    const double t_prompt = l2e_time() - t0;

    /* generazione */
    chat_parser cp;
    chat_parse_init(&cp, thinking, tools);
    sbuf all_reasoning = {0}, all_content = {0}, pending = {0};
    int *counts = (int *)calloc((size_t)S.m->c.n_vocab, sizeof(int));
    const char *finish = "length";
    int n_gen = 0, first = 1;
    t0 = l2e_time();
    char piece[512];
    while (alive && n_gen < max_tokens) {
        const int next = sample(logits, S.m->c.n_vocab, &sp, counts);
        if (next == S.eos || next == S.im_end) { finish = "stop"; break; }
        counts[next]++;
        n_gen++;
        const int k = tok_decode(S.tk, next, piece, (int)sizeof(piece));
        if (k > 0) sb_put(&pending, piece, (size_t)k);
        const size_t ok = utf8_complete(pending.p ? pending.p : "", pending.n);
        chat_delta d = {0};
        if (ok > 0) {
            chat_parse_feed(&cp, pending.p, ok, &d);
            memmove(pending.p, pending.p + ok, pending.n - ok);
            pending.n -= ok;
        }
        if (d.reasoning.n) sb_put(&all_reasoning, d.reasoning.p, d.reasoning.n);
        if (d.content.n) sb_put(&all_content, d.content.p, d.content.n);
        if (stream && (d.reasoning.n || d.content.n || d.n_new_calls || first)) {
            sbuf o = {0};
            put_chunk_head(&o, id, created);
            int any = 0;
            if (first) { sb_puts(&o, "\"role\":\"assistant\""); any = 1; first = 0; }
            if (d.reasoning.n) { if (any) sb_puts(&o, ","); sb_puts(&o, "\"reasoning_content\":"); sb_json_str(&o, d.reasoning.p, d.reasoning.n); any = 1; }
            if (d.content.n) { if (any) sb_puts(&o, ","); sb_puts(&o, "\"content\":"); sb_json_str(&o, d.content.p, d.content.n); any = 1; }
            if (d.n_new_calls) {
                if (any) sb_puts(&o, ",");
                sb_puts(&o, "\"tool_calls\":[");
                for (int c = cp.n_calls - d.n_new_calls; c < cp.n_calls; c++) {
                    if (c > cp.n_calls - d.n_new_calls) sb_puts(&o, ",");
                    put_tool_call(&o, &cp.calls[c], c, 1);
                }
                sb_puts(&o, "]");
            }
            sb_puts(&o, "},\"finish_reason\":null}]}\n\n");
            alive = send_all(sock, o.p, o.n);
            sb_free(&o);
        }
        sb_free(&d.reasoning); sb_free(&d.content);
        s->tok[s->n] = next;
        logits = model_forward(S.m, next, s->n);
        s->n++;
    }
    /* coda */
    chat_delta d = {0};
    if (pending.n) chat_parse_feed(&cp, pending.p, pending.n, &d);
    chat_parse_end(&cp, &d);
    if (d.reasoning.n) sb_put(&all_reasoning, d.reasoning.p, d.reasoning.n);
    if (d.content.n) sb_put(&all_content, d.content.p, d.content.n);
    if (cp.n_calls > 0 && strcmp(finish, "length")) finish = "tool_calls";
    const double t_gen = l2e_time() - t0;

    if (stream && alive) {
        sbuf o = {0};
        if (d.reasoning.n || d.content.n || d.n_new_calls) {
            put_chunk_head(&o, id, created);
            int any = 0;
            if (d.reasoning.n) { sb_puts(&o, "\"reasoning_content\":"); sb_json_str(&o, d.reasoning.p, d.reasoning.n); any = 1; }
            if (d.content.n) { if (any) sb_puts(&o, ","); sb_puts(&o, "\"content\":"); sb_json_str(&o, d.content.p, d.content.n); any = 1; }
            if (d.n_new_calls) {
                if (any) sb_puts(&o, ",");
                sb_puts(&o, "\"tool_calls\":[");
                for (int c = cp.n_calls - d.n_new_calls; c < cp.n_calls; c++) {
                    if (c > cp.n_calls - d.n_new_calls) sb_puts(&o, ",");
                    put_tool_call(&o, &cp.calls[c], c, 1);
                }
                sb_puts(&o, "]");
            }
            sb_puts(&o, "},\"finish_reason\":null}]}\n\n");
        }
        put_chunk_head(&o, id, created);
        sb_printf(&o, "},\"finish_reason\":\"%s\"}]}\n\n", finish);
        if (usage_in_stream)
            sb_printf(&o, "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%lld,\"model\":\"%s\",\"choices\":[],"
                          "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d}}\n\n",
                      id, created, S.name, nt, n_gen, nt + n_gen);
        sb_puts(&o, "data: [DONE]\n\n");
        send_all(sock, o.p, o.n);
        sb_free(&o);
    } else if (!stream) {
        sbuf o = {0};
        sb_printf(&o, "{\"id\":\"%s\",\"object\":\"chat.completion\",\"created\":%lld,\"model\":", id, created);
        sb_json_str(&o, S.name, strlen(S.name));
        sb_puts(&o, ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
        if (all_content.n || !cp.n_calls) sb_json_str(&o, all_content.p ? all_content.p : "", all_content.n); else sb_puts(&o, "null");
        if (all_reasoning.n) { sb_puts(&o, ",\"reasoning_content\":"); sb_json_str(&o, all_reasoning.p, all_reasoning.n); }
        if (cp.n_calls) {
            sb_puts(&o, ",\"tool_calls\":[");
            for (int c = 0; c < cp.n_calls; c++) { if (c) sb_puts(&o, ","); put_tool_call(&o, &cp.calls[c], c, 0); }
            sb_puts(&o, "]");
        }
        sb_printf(&o, "},\"finish_reason\":\"%s\"}],\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d}}",
                  finish, nt, n_gen, nt + n_gen);
        respond(sock, 200, "application/json", o.p);
        sb_free(&o);
    }
    fprintf(stderr, "[slot %d] prompt %d token (riusati %d, calcolati %d in %.1f s = %.1f t/s) | risposta %d token in %.1f s = %.1f t/s | %s%s\n",
            best, nt, best_res, nt - best_res, t_prompt, (nt - best_res) / (t_prompt > 0 ? t_prompt : 1),
            n_gen, t_gen, n_gen / (t_gen > 0 ? t_gen : 1), finish, alive ? "" : " (client disconnesso)");
    sb_free(&d.reasoning); sb_free(&d.content);
    sb_free(&all_reasoning); sb_free(&all_content); sb_free(&pending);
    chat_parse_free(&cp);
    free(counts); free(T);
    json_free(req);
}

static void handle(SOCKET sock) {
    http_req r = {0};
    if (!read_request(sock, &r)) return;
    if (!strcmp(r.method, "OPTIONS")) {
        send_str(sock, "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nConnection: close\r\n\r\n");
    } else if (!strcmp(r.method, "GET") && (!strcmp(r.path, "/v1/models") || !strcmp(r.path, "/models"))) {
        sbuf b = {0};
        sb_puts(&b, "{\"object\":\"list\",\"data\":[{\"id\":");
        sb_json_str(&b, S.name, strlen(S.name));
        sb_printf(&b, ",\"object\":\"model\",\"created\":%lld,\"owned_by\":\"llm2exe\"}]}", (long long)time(NULL));
        respond(sock, 200, "application/json", b.p);
        sb_free(&b);
    } else if (!strcmp(r.method, "GET") && !strcmp(r.path, "/health")) {
        respond(sock, 200, "application/json", "{\"status\":\"ok\"}");
    } else if (!strcmp(r.method, "GET") && (!strcmp(r.path, "/") || !strncmp(r.path, "/?", 2) || !strcmp(r.path, "/index.html"))) {
        /* pagina di chat: llama-swap apre la radice del server del modello */
        respond(sock, 200, "text/html; charset=utf-8", L2E_CHAT_PAGE);
    } else if (!strcmp(r.method, "POST") && (!strcmp(r.path, "/v1/chat/completions") || !strcmp(r.path, "/chat/completions"))) {
        handle_chat(sock, &r);
    } else {
        respond_error(sock, 404, "percorso non supportato");
    }
    free(r.body);
}

/* ================================================================ main */

int main(int argc, char **argv) {
    l2e_require_cpu();
    if (argc < 2) { fprintf(stderr, "uso: %s <modello.gguf> [--port P] [-c N] [-t N] [--experts F --cache GB]\n", argv[0]); return 1; }
    SetConsoleOutputCP(CP_UTF8);
    if (!getenv("OMP_WAIT_POLICY")) _putenv_s("OMP_WAIT_POLICY", "ACTIVE");
    const char *host = "127.0.0.1", *experts = NULL;
    int port = 8091, threads = 16, prefetch = 8, warm = 0, use_gpu = 0, gpu_dev = -1, gpu_min = 256;
    double cache_gb = 8;
    S.ctx = 32768; S.batch = 512; S.n_slots = 2;
    S.name[0] = 0;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--host") && i + 1 < argc) host = argv[++i];
        else if (!strcmp(argv[i], "--port") && i + 1 < argc) port = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-c") && i + 1 < argc) S.ctx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-t") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-b") && i + 1 < argc) S.batch = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--slots") && i + 1 < argc) S.n_slots = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--name") && i + 1 < argc) snprintf(S.name, sizeof(S.name), "%s", argv[++i]);
        else if (!strcmp(argv[i], "--experts") && i + 1 < argc) experts = argv[++i];
        else if (!strcmp(argv[i], "--cache") && i + 1 < argc) cache_gb = atof(argv[++i]);
        else if (!strcmp(argv[i], "--prefetch") && i + 1 < argc) prefetch = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--warm")) warm = 1;
        else if (!strcmp(argv[i], "--gpu")) use_gpu = 1;
        else if (!strcmp(argv[i], "--gpu-device") && i + 1 < argc) { use_gpu = 1; gpu_dev = atoi(argv[++i]); }
        else if (!strcmp(argv[i], "--gpu-min") && i + 1 < argc) gpu_min = atoi(argv[++i]);
        else { fprintf(stderr, "opzione sconosciuta: %s\n", argv[i]); return 1; }
    }
    if (S.n_slots < 1) S.n_slots = 1;
    if (!S.name[0]) {
        const char *b = strrchr(argv[1], '\\'); b = b ? b + 1 : argv[1];
        const char *b2 = strrchr(b, '/'); if (b2) b = b2 + 1;
        snprintf(S.name, sizeof(S.name), "%s", b);
        char *dot = strstr(S.name, ".gguf"); if (dot) *dot = 0;
    }
    omp_set_num_threads(threads);

    static gguf_file f;
    if (gguf_open(&f, argv[1])) return 1;
    {
        const gguf_kv *kv = gguf_find_kv(&f, "tokenizer.chat_template");
        if (kv && kv->type == GGUF_STRING) chat_set_template(kv->str, (size_t)kv->str_len);
    }
    S.tk = tok_load(&f);
    S.m = model_load(&f, S.ctx, S.batch);
    if (!S.tk || !S.m) return 1;
    S.im_start = tok_find(S.tk, "<|im_start|>");
    S.im_end = tok_find(S.tk, "<|im_end|>");
    S.eos = tok_eos(S.tk);
    S.rng = (uint64_t)time(NULL) * 2654435761ull + 12345;
    if (!experts && !model_has_experts(S.m)) {
        fprintf(stderr, "questo e' un GGUF base senza esperti: serve --experts <file.l2ex>\n");
        return 1;
    }
    if (experts) {
        S.m->xs = xs_open(experts, &f, (size_t)(cache_gb * 1073741824.0));
        if (!S.m->xs) return 1;
        S.m->prefetch = prefetch;
        if (warm) fprintf(stderr, "[cache esperti riempita in %.1f s]\n", xs_warm(S.m->xs));
    }
    if (use_gpu && model_gpu_init(S.m, gpu_dev, gpu_min)) fprintf(stderr, "[GPU non disponibile: solo CPU]\n");

    /* slot: il primo usa la memoria gia' allocata dal modello */
    const size_t kvb = model_kv_bytes(S.m), recb = model_rec_state_bytes(S.m);
    S.slots = (slot *)calloc((size_t)S.n_slots, sizeof(slot));
    for (int i = 0; i < S.n_slots; i++) {
        slot *s = &S.slots[i];
        if (i == 0) { s->k = S.m->k_cache; s->v = S.m->v_cache; s->ssm = S.m->ssm_state; s->conv = S.m->conv_state; }
        else {
            s->k = (float *)l2e_alloc(kvb); s->v = (float *)l2e_alloc(kvb);
            /* ssm e conv separati (recb basta per ciascuno: e' la loro somma) */
            s->ssm = (float *)l2e_alloc(recb);  memset(s->ssm, 0, recb);
            s->conv = (float *)l2e_alloc(recb); memset(s->conv, 0, recb);
        }
        s->tok = (int32_t *)malloc(sizeof(int32_t) * (size_t)S.ctx);
        for (int k = 0; k < N_CP; k++) s->cp[k].rec = l2e_alloc(recb);
    }
    fprintf(stderr, "[%s: contesto %d, %d slot, K/V %.2f GB per slot, checkpoint %.0f MB l'uno]\n", S.name, S.ctx, S.n_slots,
            2.0 * kvb / 1073741824.0, recb / 1048576.0);

    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa)) { fprintf(stderr, "WSAStartup fallito\n"); return 1; }
    SOCKET ls = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    BOOL yes = TRUE;
    setsockopt(ls, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, (const char *)&yes, sizeof(yes));
    struct sockaddr_in a = {0};
    a.sin_family = AF_INET;
    a.sin_port = htons((u_short)port);
    if (inet_pton(AF_INET, host, &a.sin_addr) != 1) { fprintf(stderr, "indirizzo non valido: %s\n", host); return 1; }
    if (bind(ls, (struct sockaddr *)&a, sizeof(a)) || listen(ls, 16)) {
        fprintf(stderr, "impossibile ascoltare su %s:%d (porta occupata?)\n", host, port);
        return 1;
    }
    fprintf(stderr, "[in ascolto su http://%s:%d/v1  modello \"%s\"]\n", host, port, S.name);
    for (;;) {
        SOCKET c = accept(ls, NULL, NULL);
        if (c == INVALID_SOCKET) continue;
        BOOL nd = TRUE;
        setsockopt(c, IPPROTO_TCP, TCP_NODELAY, (const char *)&nd, sizeof(nd));
        handle(c);
        shutdown(c, SD_SEND);
        closesocket(c);
    }
}
