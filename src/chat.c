#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "chat.h"

/* ================================================================ stringhe */

static int is_ws(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f'; }

/* copia di s[0..n) senza spazi ai bordi (come str.strip di Python) */
static char *strip_dup(const char *s, size_t n) {
    size_t a = 0, b = n;
    while (a < b && is_ws(s[a])) a++;
    while (b > a && is_ws(s[b - 1])) b--;
    char *o = (char *)malloc(b - a + 1);
    memcpy(o, s + a, b - a);
    o[b - a] = 0;
    return o;
}

static const char *find_last(const char *s, const char *needle) {
    const char *r = NULL, *q = s;
    while ((q = strstr(q, needle)) != NULL) { r = q; q++; }
    return r;
}

/* render_content(...)|trim: stringa, lista di parti {type:text,text} o null.
   Le parti si uniscono con "\n", come fa llama-server prima di applicare il template. */
static char *content_text(const jval *c) {
    sbuf b = {0};
    if (c && c->t == J_STR) sb_put(&b, c->s, c->slen);
    else if (c && c->t == J_ARR) {
        int k = 0;
        for (int i = 0; i < c->n_items; i++) {
            const char *t = json_str(json_get(c->items[i], "text"), NULL);
            if (!t) continue;
            if (k++) sb_puts(&b, "\n");
            sb_puts(&b, t);
        }
    }
    char *r = strip_dup(b.p ? b.p : "", b.n);
    sb_free(&b);
    return r;
}

static const char *role_of(const jval *m) { return json_str(json_get(m, "role"), ""); }

/* ================================================================ template */

static int g_args_str = 0;   /* 1 = variante Qwen3.5 (scalari con |string) */

void chat_set_template(const char *tmpl, size_t len) {
    static const char key[] = "args_value is mapping or (args_value is sequence";
    g_args_str = 0;
    if (!tmpl) return;
    for (size_t i = 0; i + sizeof(key) - 1 <= len; i++)
        if (!memcmp(tmpl + i, key, sizeof(key) - 1)) { g_args_str = 1; return; }
}

static const char *TOOLS_HELP =
    "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";

char *chat_render(const jval *messages, const jval *tools, int enable_thinking, char *err, size_t errsz) {
    if (!messages || messages->t != J_ARR || messages->n_items == 0) { snprintf(err, errsz, "No messages provided."); return NULL; }
    const int nm = messages->n_items;
    sbuf o = {0};
    const int first_system = !strcmp(role_of(messages->items[0]), "system");

    if (tools && tools->t == J_ARR && tools->n_items > 0) {
        sb_puts(&o, "<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>");
        for (int i = 0; i < tools->n_items; i++) {
            sb_puts(&o, "\n");
            json_write(&o, tools->items[i], 1);
        }
        sb_puts(&o, "\n</tools>");
        sb_puts(&o, TOOLS_HELP);
        if (first_system) {
            char *c = content_text(json_get(messages->items[0], "content"));
            if (c[0]) { sb_puts(&o, "\n\n"); sb_puts(&o, c); }
            free(c);
        }
        sb_puts(&o, "<|im_end|>\n");
    } else if (first_system) {
        char *c = content_text(json_get(messages->items[0], "content"));
        sb_puts(&o, "<|im_start|>system\n"); sb_puts(&o, c); sb_puts(&o, "<|im_end|>\n");
        free(c);
    }

    /* ultima domanda "vera" dell'utente (non una risposta di strumento) */
    int last_query = -1;
    for (int i = nm - 1; i >= 0; i--) {
        if (strcmp(role_of(messages->items[i]), "user")) continue;
        char *c = content_text(json_get(messages->items[i], "content"));
        const size_t n = strlen(c);
        const int is_resp = n >= 31 && !strncmp(c, "<tool_response>", 15) && !strcmp(c + n - 16, "</tool_response>");
        free(c);
        if (!is_resp) { last_query = i; break; }
    }
    if (last_query < 0) { snprintf(err, errsz, "No user query found in messages."); sb_free(&o); return NULL; }

    for (int i = 0; i < nm; i++) {
        const jval *msg = messages->items[i];
        const char *role = role_of(msg);
        char *content = content_text(json_get(msg, "content"));
        if (!strcmp(role, "system")) {
            if (i != 0) { snprintf(err, errsz, "System message must be at the beginning."); free(content); sb_free(&o); return NULL; }
        } else if (!strcmp(role, "user")) {
            sb_puts(&o, "<|im_start|>user\n"); sb_puts(&o, content); sb_puts(&o, "<|im_end|>\n");
        } else if (!strcmp(role, "assistant")) {
            char *reasoning;
            const char *rc = json_str(json_get(msg, "reasoning_content"), NULL);
            if (rc) reasoning = strip_dup(rc, strlen(rc));
            else {
                const char *end = strstr(content, "</think>");
                if (end) {
                    /* content.split('</think>')[0].rstrip('\n').split('<think>')[-1].lstrip('\n') */
                    size_t n0 = (size_t)(end - content);
                    while (n0 > 0 && content[n0 - 1] == '\n') n0--;
                    char *head = (char *)malloc(n0 + 1);
                    memcpy(head, content, n0); head[n0] = 0;
                    const char *st = find_last(head, "<think>");
                    const char *r = st ? st + 7 : head;
                    while (*r == '\n') r++;
                    reasoning = strip_dup(r, strlen(r));
                    free(head);
                    /* content.split('</think>')[-1].lstrip('\n') */
                    const char *tail = find_last(content, "</think>") + 8;
                    while (*tail == '\n') tail++;
                    char *nc = (char *)malloc(strlen(tail) + 1);
                    strcpy(nc, tail);
                    free(content);
                    content = nc;
                } else reasoning = strip_dup("", 0);
            }
            sb_puts(&o, "<|im_start|>assistant\n");
            if (i > last_query) { sb_puts(&o, "<think>\n"); sb_puts(&o, reasoning); sb_puts(&o, "\n</think>\n\n"); }
            sb_puts(&o, content);
            free(reasoning);
            const jval *tcs = json_get(msg, "tool_calls");
            if (tcs && tcs->t == J_ARR) {
                char *ct = strip_dup(content, strlen(content));
                for (int k = 0; k < tcs->n_items; k++) {
                    const jval *tc = tcs->items[k];
                    if (json_get(tc, "function")) tc = json_get(tc, "function");
                    const char *name = json_str(json_get(tc, "name"), "");
                    if (k == 0) sb_puts(&o, ct[0] ? "\n\n<tool_call>\n<function=" : "<tool_call>\n<function=");
                    else        sb_puts(&o, "\n<tool_call>\n<function=");
                    sb_puts(&o, name); sb_puts(&o, ">\n");
                    /* arguments: nel formato OpenAI e' una stringa JSON */
                    const jval *a = json_get(tc, "arguments");
                    jval *parsed = NULL;
                    if (a && a->t == J_STR) { char e2[64]; parsed = json_parse(a->s, a->slen, e2, sizeof(e2)); a = parsed; }
                    if (a && a->t == J_OBJ)
                        for (int q = 0; q < a->n_items; q++) {
                            sb_puts(&o, "<parameter="); sb_puts(&o, a->keys[q]); sb_puts(&o, ">\n");
                            const jval *v = a->items[q];
                            if (v->t == J_STR) sb_put(&o, v->s, v->slen);
                            else if (g_args_str && v->t == J_BOOL) sb_puts(&o, v->b ? "True" : "False");
                            else if (g_args_str && v->t == J_NULL) sb_puts(&o, "None");
                            else json_write(&o, v, 1);
                            sb_puts(&o, "\n</parameter>\n");
                        }
                    json_free(parsed);
                    sb_puts(&o, "</function>\n</tool_call>");
                }
                free(ct);
            }
            sb_puts(&o, "<|im_end|>\n");
        } else if (!strcmp(role, "tool")) {
            if (i > 0 && strcmp(role_of(messages->items[i - 1]), "tool")) sb_puts(&o, "<|im_start|>user");
            sb_puts(&o, "\n<tool_response>\n"); sb_puts(&o, content); sb_puts(&o, "\n</tool_response>");
            if (i == nm - 1 || strcmp(role_of(messages->items[i + 1]), "tool")) sb_puts(&o, "<|im_end|>\n");
        } else {
            snprintf(err, errsz, "Unexpected message role: %s", role);
            free(content); sb_free(&o);
            return NULL;
        }
        free(content);
    }
    sb_puts(&o, "<|im_start|>assistant\n");
    sb_puts(&o, enable_thinking ? "<think>\n" : "<think>\n\n</think>\n\n");
    return sb_take(&o);
}

/* ================================================================ uscita */

void chat_parse_init(chat_parser *p, int thinking, const jval *tools) {
    memset(p, 0, sizeof(*p));
    p->state = thinking ? CH_REASONING : CH_CONTENT;
    p->tools = tools;
}

void chat_parse_free(chat_parser *p) {
    for (int i = 0; i < p->n_calls; i++) { free(p->calls[i].name); free(p->calls[i].arguments); }
    free(p->calls);
    sb_free(&p->pend);
}

/* tipo del parametro nello schema dello strumento: 1 = stringa, 0 = altro/ignoto */
static int param_is_string(const jval *tools, const char *fn, const char *key, int *known) {
    *known = 0;
    if (!tools || tools->t != J_ARR) return 1;
    for (int i = 0; i < tools->n_items; i++) {
        const jval *f = json_get(tools->items[i], "function");
        if (!f) f = tools->items[i];
        if (strcmp(json_str(json_get(f, "name"), ""), fn)) continue;
        const jval *t = json_get(json_get(json_get(json_get(f, "parameters"), "properties"), key), "type");
        if (!t) return 1;
        *known = 1;
        if (t->t == J_STR) return !strcmp(t->s, "string");
        if (t->t == J_ARR) {
            for (int k = 0; k < t->n_items; k++) if (!strcmp(json_str(t->items[k], ""), "string")) return 1;
            return 0;
        }
        return 1;
    }
    return 1;
}

/* testo tra <tool_call> e </tool_call> -> nome e argomenti JSON */
static int parse_call(chat_parser *p, const char *s) {
    const char *f = strstr(s, "<function=");
    if (!f) return 0;
    f += 10;
    const char *fe = strchr(f, '>');
    if (!fe) return 0;
    char *name = strip_dup(f, (size_t)(fe - f));
    sbuf args = {0};
    sb_puts(&args, "{");
    int n = 0;
    const char *q = fe + 1;
    while ((q = strstr(q, "<parameter=")) != NULL) {
        q += 11;
        const char *ke = strchr(q, '>');
        if (!ke) break;
        char *key = strip_dup(q, (size_t)(ke - q));
        const char *v = ke + 1;
        const char *ve = strstr(v, "</parameter>");
        const char *next = ve ? ve + 12 : NULL;
        if (!ve) {                                     /* parametro non chiuso: fino a </function> */
            ve = strstr(v, "</function>");
            if (!ve) ve = v + strlen(v);
        }
        if (v < ve && *v == '\n') v++;
        if (ve > v && ve[-1] == '\n') ve--;
        if (n++) sb_puts(&args, ", ");
        sb_json_str(&args, key, strlen(key));
        sb_puts(&args, ": ");
        int known;
        int as_string = param_is_string(p->tools, name, key, &known);
        jval *parsed = NULL;
        if (!as_string) { char e[32]; parsed = json_parse(v, (size_t)(ve - v), e, sizeof(e)); }
        if (parsed) json_write(&args, parsed, 0); else sb_json_str(&args, v, (size_t)(ve - v));
        json_free(parsed);
        free(key);
        if (!next) break;
        q = next;
    }
    sb_puts(&args, "}");
    p->calls = (chat_tool_call *)realloc(p->calls, sizeof(chat_tool_call) * (size_t)(p->n_calls + 1));
    p->calls[p->n_calls].name = name;
    p->calls[p->n_calls].arguments = sb_take(&args);
    p->n_calls++;
    return 1;
}

/* quanti byte finali di s[0..n) potrebbero essere l'inizio di tag */
static size_t partial_tail(const char *s, size_t n, const char *tag) {
    const size_t t = strlen(tag);
    for (size_t k = t - 1; k > 0; k--)
        if (k <= n && !memcmp(s + n - k, tag, k)) return k;
    return 0;
}

static void consume(sbuf *b, size_t k) {
    memmove(b->p, b->p + k, b->n - k);
    b->n -= k;
    b->p[b->n] = 0;
}

static void step(chat_parser *p, chat_delta *d, int final) {
    for (;;) {
        sbuf *b = &p->pend;
        if (b->n == 0) return;
        if (p->state == CH_REASONING) {
            const char *e = strstr(b->p, "</think>");
            if (e) {
                size_t r = (size_t)(e - b->p);
                while (r > 0 && b->p[r - 1] == '\n') r--;      /* a capo prima di </think> */
                sb_put(&d->reasoning, b->p, r);
                consume(b, (size_t)(e - b->p) + 8);
                p->state = CH_CONTENT;
                p->skip_nl = 1;
                continue;
            }
            size_t emit = b->n - (final ? 0 : partial_tail(b->p, b->n, "</think>"));
            if (!final) while (emit > 0 && b->p[emit - 1] == '\n') emit--;   /* potrebbero precedere </think> */
            sb_put(&d->reasoning, b->p, emit);
            consume(b, emit);
            return;
        }
        if (p->state == CH_CONTENT) {
            if (p->skip_nl) {
                size_t k = 0;
                while (k < b->n && b->p[k] == '\n') k++;
                consume(b, k);
                if (b->n == 0) return;
                p->skip_nl = 0;
            }
            const char *e = strstr(b->p, "<tool_call>");
            if (e) {
                size_t pre = (size_t)(e - b->p);
                /* gli spazi prima di una chiamata non sono testo per l'utente */
                size_t pre_t = pre;
                while (pre_t > 0 && is_ws(b->p[pre_t - 1])) pre_t--;
                if (p->n_calls == 0) sb_put(&d->content, b->p, pre_t);
                consume(b, pre + 11);
                p->state = CH_TOOL;
                continue;
            }
            /* dopo una chiamata si ignorano gli spazi tra un blocco e l'altro */
            size_t keep = final ? 0 : partial_tail(b->p, b->n, "<tool_call>");
            size_t emit = b->n - keep;
            if (!final) {                              /* trattiene gli spazi finali: potrebbero precedere <tool_call> */
                while (emit > 0 && is_ws(b->p[emit - 1])) emit--;
            }
            int all_ws = 1;
            for (size_t k = 0; k < emit; k++) if (!is_ws(b->p[k])) { all_ws = 0; break; }
            if (!(p->n_calls > 0 && all_ws)) sb_put(&d->content, b->p, emit);
            consume(b, emit);
            return;
        }
        /* CH_TOOL */
        const char *e = strstr(b->p, "</tool_call>");
        if (!e && !final) return;
        if (e) *(char *)e = 0;
        if (parse_call(p, b->p)) d->n_new_calls++;
        else sb_puts(&d->content, b->p);               /* non interpretabile: lo si mostra */
        consume(b, e ? (size_t)(e - b->p) + 12 : b->n);
        p->state = CH_CONTENT;
        if (!e) return;
    }
}

void chat_parse_feed(chat_parser *p, const char *text, size_t n, chat_delta *d) {
    sb_put(&p->pend, text, n);
    step(p, d, 0);
}

void chat_parse_end(chat_parser *p, chat_delta *d) {
    if (!p->pend.p) return;
    step(p, d, 1);
}
