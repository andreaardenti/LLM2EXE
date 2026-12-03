#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "json.h"

/* ================================================================ sbuf */

void sb_put(sbuf *b, const char *s, size_t n) {
    if (b->n + n + 1 > b->cap) {
        size_t c = b->cap ? b->cap : 256;
        while (c < b->n + n + 1) c *= 2;
        b->p = (char *)realloc(b->p, c);
        b->cap = c;
    }
    memcpy(b->p + b->n, s, n);
    b->n += n;
    b->p[b->n] = 0;
}

void sb_puts(sbuf *b, const char *s) { sb_put(b, s, strlen(s)); }

void sb_printf(sbuf *b, const char *fmt, ...) {
    char tmp[1024];
    va_list ap;
    va_start(ap, fmt);
    int k = vsnprintf(tmp, sizeof(tmp), fmt, ap);
    va_end(ap);
    if (k < 0) return;
    if ((size_t)k < sizeof(tmp)) { sb_put(b, tmp, (size_t)k); return; }
    char *big = (char *)malloc((size_t)k + 1);
    va_start(ap, fmt);
    vsnprintf(big, (size_t)k + 1, fmt, ap);
    va_end(ap);
    sb_put(b, big, (size_t)k);
    free(big);
}

void sb_free(sbuf *b) { free(b->p); b->p = NULL; b->n = b->cap = 0; }

char *sb_take(sbuf *b) {
    if (!b->p) sb_put(b, "", 0);
    char *p = b->p;
    b->p = NULL; b->n = b->cap = 0;
    return p;
}

void sb_json_str(sbuf *b, const char *s, size_t n) {
    sb_put(b, "\"", 1);
    size_t run = 0;
    for (size_t i = 0; i < n; i++) {
        const unsigned char c = (unsigned char)s[i];
        const char *esc = NULL;
        char u[8];
        switch (c) {
        case '"':  esc = "\\\""; break;
        case '\\': esc = "\\\\"; break;
        case '\n': esc = "\\n"; break;
        case '\r': esc = "\\r"; break;
        case '\t': esc = "\\t"; break;
        case '\b': esc = "\\b"; break;
        case '\f': esc = "\\f"; break;
        default:
            if (c < 0x20) { snprintf(u, sizeof(u), "\\u%04x", c); esc = u; }
        }
        if (esc) {
            sb_put(b, s + i - run, run);
            run = 0;
            sb_puts(b, esc);
        } else run++;
    }
    sb_put(b, s + n - run, run);
    sb_put(b, "\"", 1);
}

void json_write(sbuf *b, const jval *v, int spaced) {
    if (!v) { sb_puts(b, "null"); return; }
    switch (v->t) {
    case J_NULL: sb_puts(b, "null"); break;
    case J_BOOL: sb_puts(b, v->b ? "true" : "false"); break;
    case J_NUM:  sb_put(b, v->s, v->slen); break;
    case J_STR:  sb_json_str(b, v->s, v->slen); break;
    case J_ARR:
        sb_put(b, "[", 1);
        for (int i = 0; i < v->n_items; i++) {
            if (i) sb_puts(b, spaced ? ", " : ",");
            json_write(b, v->items[i], spaced);
        }
        sb_put(b, "]", 1);
        break;
    case J_OBJ:
        sb_put(b, "{", 1);
        for (int i = 0; i < v->n_items; i++) {
            if (i) sb_puts(b, spaced ? ", " : ",");
            sb_json_str(b, v->keys[i], strlen(v->keys[i]));
            sb_puts(b, spaced ? ": " : ":");
            json_write(b, v->items[i], spaced);
        }
        sb_put(b, "}", 1);
        break;
    }
}

/* ================================================================ parser */

typedef struct { const char *p, *end; char *err; size_t errsz; int depth; } jp;

static void fail(jp *P, const char *msg) {
    if (P->err && !P->err[0]) snprintf(P->err, P->errsz, "%s", msg);
}

static void ws(jp *P) {
    while (P->p < P->end && (*P->p == ' ' || *P->p == '\t' || *P->p == '\n' || *P->p == '\r')) P->p++;
}

static jval *newv(jtype t) {
    jval *v = (jval *)calloc(1, sizeof(jval));
    v->t = t;
    return v;
}

static void put_utf8(sbuf *b, unsigned cp) {
    char o[4];
    int n;
    if (cp < 0x80) { o[0] = (char)cp; n = 1; }
    else if (cp < 0x800) { o[0] = (char)(0xC0 | (cp >> 6)); o[1] = (char)(0x80 | (cp & 63)); n = 2; }
    else if (cp < 0x10000) { o[0] = (char)(0xE0 | (cp >> 12)); o[1] = (char)(0x80 | ((cp >> 6) & 63)); o[2] = (char)(0x80 | (cp & 63)); n = 3; }
    else { o[0] = (char)(0xF0 | (cp >> 18)); o[1] = (char)(0x80 | ((cp >> 12) & 63)); o[2] = (char)(0x80 | ((cp >> 6) & 63)); o[3] = (char)(0x80 | (cp & 63)); n = 4; }
    sb_put(b, o, (size_t)n);
}

static int hex4(jp *P, unsigned *out) {
    if (P->end - P->p < 4) return 0;
    unsigned v = 0;
    for (int i = 0; i < 4; i++) {
        const char c = P->p[i];
        v <<= 4;
        if (c >= '0' && c <= '9') v |= (unsigned)(c - '0');
        else if (c >= 'a' && c <= 'f') v |= (unsigned)(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') v |= (unsigned)(c - 'A' + 10);
        else return 0;
    }
    P->p += 4;
    *out = v;
    return 1;
}

/* legge una stringa (P->p sulla virgoletta d'apertura) */
static char *parse_string(jp *P, size_t *len) {
    P->p++;
    sbuf b = {0};
    while (P->p < P->end && *P->p != '"') {
        const char c = *P->p++;
        if (c != '\\') { sb_put(&b, &c, 1); continue; }
        if (P->p >= P->end) break;
        const char e = *P->p++;
        switch (e) {
        case '"': case '\\': case '/': sb_put(&b, &e, 1); break;
        case 'n': sb_put(&b, "\n", 1); break;
        case 'r': sb_put(&b, "\r", 1); break;
        case 't': sb_put(&b, "\t", 1); break;
        case 'b': sb_put(&b, "\b", 1); break;
        case 'f': sb_put(&b, "\f", 1); break;
        case 'u': {
            unsigned cp;
            if (!hex4(P, &cp)) { fail(P, "\\u non valido"); sb_free(&b); return NULL; }
            if (cp >= 0xD800 && cp < 0xDC00 && P->end - P->p >= 6 && P->p[0] == '\\' && P->p[1] == 'u') {
                P->p += 2;
                unsigned lo;
                if (!hex4(P, &lo)) { fail(P, "\\u non valido"); sb_free(&b); return NULL; }
                cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
            }
            put_utf8(&b, cp);
            break;
        }
        default: fail(P, "escape non valido"); sb_free(&b); return NULL;
        }
    }
    if (P->p >= P->end) { fail(P, "stringa non chiusa"); sb_free(&b); return NULL; }
    P->p++;
    *len = b.n;
    return sb_take(&b);
}

static jval *parse_value(jp *P);

static void add_item(jval *v, char *key, jval *item) {
    v->items = (jval **)realloc(v->items, sizeof(jval *) * (size_t)(v->n_items + 1));
    if (v->t == J_OBJ) {
        v->keys = (char **)realloc(v->keys, sizeof(char *) * (size_t)(v->n_items + 1));
        v->keys[v->n_items] = key;
    }
    v->items[v->n_items++] = item;
}

static jval *parse_value(jp *P) {
    ws(P);
    if (P->p >= P->end) { fail(P, "fine inattesa"); return NULL; }
    if (++P->depth > 200) { fail(P, "troppo annidato"); return NULL; }
    jval *v = NULL;
    const char c = *P->p;
    if (c == '{' || c == '[') {
        const int obj = c == '{';
        v = newv(obj ? J_OBJ : J_ARR);
        P->p++;
        ws(P);
        if (P->p < P->end && *P->p == (obj ? '}' : ']')) { P->p++; P->depth--; return v; }
        for (;;) {
            char *key = NULL;
            if (obj) {
                ws(P);
                size_t kl;
                if (P->p >= P->end || *P->p != '"' || !(key = parse_string(P, &kl))) { fail(P, "chiave attesa"); json_free(v); return NULL; }
                ws(P);
                if (P->p >= P->end || *P->p != ':') { free(key); fail(P, "':' atteso"); json_free(v); return NULL; }
                P->p++;
            }
            jval *it = parse_value(P);
            if (!it) { free(key); json_free(v); return NULL; }
            add_item(v, key, it);
            ws(P);
            if (P->p < P->end && *P->p == ',') { P->p++; continue; }
            if (P->p < P->end && *P->p == (obj ? '}' : ']')) { P->p++; break; }
            fail(P, obj ? "',' o '}' attesi" : "',' o ']' attesi");
            json_free(v);
            return NULL;
        }
    } else if (c == '"') {
        v = newv(J_STR);
        if (!(v->s = parse_string(P, &v->slen))) { free(v); return NULL; }
    } else if (c == 't' && P->end - P->p >= 4 && !memcmp(P->p, "true", 4))  { v = newv(J_BOOL); v->b = 1; P->p += 4; }
    else if (c == 'f' && P->end - P->p >= 5 && !memcmp(P->p, "false", 5))  { v = newv(J_BOOL); P->p += 5; }
    else if (c == 'n' && P->end - P->p >= 4 && !memcmp(P->p, "null", 4))   { v = newv(J_NULL); P->p += 4; }
    else if (c == '-' || (c >= '0' && c <= '9')) {
        const char *s = P->p;
        if (*P->p == '-') P->p++;
        while (P->p < P->end && ((*P->p >= '0' && *P->p <= '9') || *P->p == '.' || *P->p == 'e' || *P->p == 'E' || *P->p == '+' || *P->p == '-')) P->p++;
        v = newv(J_NUM);
        v->slen = (size_t)(P->p - s);
        v->s = (char *)malloc(v->slen + 1);
        memcpy(v->s, s, v->slen);
        v->s[v->slen] = 0;
        char *endp;
        v->n = strtod(v->s, &endp);
        if (endp != v->s + v->slen || (v->slen == 1 && *s == '-')) { fail(P, "numero non valido"); json_free(v); return NULL; }
    } else {
        fail(P, "valore non valido");
        return NULL;
    }
    P->depth--;
    return v;
}

jval *json_parse(const char *text, size_t len, char *err, size_t errsz) {
    jp P = { text, text + len, err, errsz, 0 };
    if (err && errsz) err[0] = 0;
    jval *v = parse_value(&P);
    if (!v) return NULL;
    ws(&P);
    if (P.p != P.end) { fail(&P, "testo dopo il JSON"); json_free(v); return NULL; }
    return v;
}

void json_free(jval *v) {
    if (!v) return;
    for (int i = 0; i < v->n_items; i++) {
        json_free(v->items[i]);
        if (v->keys) free(v->keys[i]);
    }
    free(v->items); free(v->keys); free(v->s);
    free(v);
}

const jval *json_get(const jval *obj, const char *key) {
    if (!obj || obj->t != J_OBJ) return NULL;
    for (int i = 0; i < obj->n_items; i++) if (!strcmp(obj->keys[i], key)) return obj->items[i];
    return NULL;
}

const char *json_str(const jval *v, const char *def) { return v && v->t == J_STR ? v->s : def; }
double json_num(const jval *v, double def) { return v && v->t == J_NUM ? v->n : def; }
int json_bool(const jval *v, int def) { return v && v->t == J_BOOL ? v->b : def; }
