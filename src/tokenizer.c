#include <stdlib.h>
#include <string.h>
#include "tokenizer.h"
#include "unicode_tables.h"

/* ================================================================ strutture */

typedef struct { const char *s; uint32_t len; } str_ref;
typedef struct { uint64_t key; int32_t rank; int32_t result; } merge_ent;

struct tokenizer {
    int32_t   n_vocab;
    str_ref  *text;          /* testo di ogni token (punta nel file mappato) */
    int32_t  *type;
    int32_t  *vhash;         /* tabella hash testo -> id (indirizzamento aperto) */
    uint32_t  vmask;
    merge_ent *mhash;        /* tabella hash (id_sinistro, id_destro) -> rango, risultato */
    uint32_t  mmask;
    int32_t   n_merges;
    int32_t   specials[128]; /* token speciali, ordinati per lunghezza decrescente */
    int       n_specials;
    int32_t   eos;
    int32_t   byte_id[256];  /* token del singolo byte */
    uint8_t   byte_utf8[256][3];
    uint8_t   byte_utf8_len[256];
    int16_t   cp_to_byte[512];
};

/* ===================================================== byte <-> unicode GPT-2 */

/*
 * Il BPE "byte-level" lavora sui byte, ma per poterli scrivere come testo
 * GPT-2 associa a ogni byte un carattere Unicode stampabile: i byte gia'
 * stampabili restano uguali, gli altri (spazio, \n, controlli...) diventano
 * U+0100 e seguenti. Per questo lo spazio appare come 'Ġ' e \n come 'Ċ'.
 */
static void init_byte_map(tokenizer *t) {
    int n = 0;
    for (int i = 0; i < 512; i++) t->cp_to_byte[i] = -1;
    for (int b = 0; b < 256; b++) {
        int printable = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
        int cp = printable ? b : 256 + n++;
        t->cp_to_byte[cp] = (int16_t)b;
        if (cp < 0x80) { t->byte_utf8[b][0] = (uint8_t)cp; t->byte_utf8_len[b] = 1; }
        else {
            t->byte_utf8[b][0] = (uint8_t)(0xC0 | (cp >> 6));
            t->byte_utf8[b][1] = (uint8_t)(0x80 | (cp & 0x3F));
            t->byte_utf8_len[b] = 2;
        }
    }
}

/* ===================================================================== hash */

static uint32_t hash_bytes(const char *s, size_t n) {
    uint32_t h = 2166136261u;                       /* FNV-1a */
    for (size_t i = 0; i < n; i++) { h ^= (uint8_t)s[i]; h *= 16777619u; }
    return h;
}

static uint32_t hash_u64(uint64_t k) {
    k ^= k >> 33; k *= 0xff51afd7ed558ccdull; k ^= k >> 33;
    return (uint32_t)k;
}

static int32_t vocab_lookup(const tokenizer *t, const char *s, size_t n) {
    uint32_t h = hash_bytes(s, n) & t->vmask;
    for (;;) {
        int32_t id = t->vhash[h];
        if (id < 0) return -1;
        if (t->text[id].len == n && memcmp(t->text[id].s, s, n) == 0) return id;
        h = (h + 1) & t->vmask;
    }
}

static const merge_ent *merge_lookup(const tokenizer *t, int32_t a, int32_t b) {
    uint64_t key = ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
    uint32_t h = hash_u64(key) & t->mmask;
    for (;;) {
        const merge_ent *e = &t->mhash[h];
        if (e->rank < 0) return NULL;
        if (e->key == key) return e;
        h = (h + 1) & t->mmask;
    }
}

static uint32_t pow2_at_least(uint64_t n) {
    uint32_t p = 1;
    while (p < n) p <<= 1;
    return p;
}

/* ============================================================== caricamento */

static const uint8_t *read_gguf_str(const uint8_t *p, str_ref *out) {
    uint64_t len;
    memcpy(&len, p, 8);
    out->s = (const char *)(p + 8);
    out->len = (uint32_t)len;
    return p + 8 + len;
}

tokenizer *tok_load(const gguf_file *f) {
    const gguf_kv *kt = gguf_find_kv(f, "tokenizer.ggml.tokens");
    const gguf_kv *ky = gguf_find_kv(f, "tokenizer.ggml.token_type");
    const gguf_kv *km = gguf_find_kv(f, "tokenizer.ggml.merges");
    if (!kt || !km || kt->arr_type != GGUF_STRING || km->arr_type != GGUF_STRING) return NULL;

    tokenizer *t = (tokenizer *)calloc(1, sizeof(tokenizer));
    t->n_vocab = (int32_t)kt->arr_len;
    t->text = (str_ref *)malloc(sizeof(str_ref) * (size_t)t->n_vocab);
    t->type = (int32_t *)malloc(sizeof(int32_t) * (size_t)t->n_vocab);
    t->eos  = (int32_t)gguf_get_int(f, "tokenizer.ggml.eos_token_id", -1);
    init_byte_map(t);

    const uint8_t *p = kt->arr_data;
    for (int32_t i = 0; i < t->n_vocab; i++) p = read_gguf_str(p, &t->text[i]);
    for (int32_t i = 0; i < t->n_vocab; i++)
        t->type[i] = (ky && ky->arr_type == GGUF_I32 && (uint64_t)i < ky->arr_len)
                   ? ((const int32_t *)ky->arr_data)[i] : TOK_NORMAL;

    /* vocabolario -> hash */
    uint32_t vsize = pow2_at_least((uint64_t)t->n_vocab * 2);
    t->vmask = vsize - 1;
    t->vhash = (int32_t *)malloc(sizeof(int32_t) * vsize);
    memset(t->vhash, 0xFF, sizeof(int32_t) * vsize);
    for (int32_t i = 0; i < t->n_vocab; i++) {
        uint32_t h = hash_bytes(t->text[i].s, t->text[i].len) & t->vmask;
        while (t->vhash[h] >= 0) h = (h + 1) & t->vmask;
        t->vhash[h] = i;
    }

    /* token di un singolo byte */
    for (int b = 0; b < 256; b++)
        t->byte_id[b] = vocab_lookup(t, (const char *)t->byte_utf8[b], t->byte_utf8_len[b]);

    /* merges "A B" -> (id(A), id(B)) con rango = posizione nella lista */
    uint32_t msize = pow2_at_least(km->arr_len * 2);
    t->mmask = msize - 1;
    t->mhash = (merge_ent *)malloc(sizeof(merge_ent) * msize);
    for (uint32_t i = 0; i < msize; i++) t->mhash[i].rank = -1;
    p = km->arr_data;
    char buf[1024];
    for (uint64_t i = 0; i < km->arr_len; i++) {
        str_ref m;
        p = read_gguf_str(p, &m);
        const char *sp = memchr(m.s, ' ', m.len);
        if (!sp || m.len >= sizeof(buf)) continue;
        size_t la = (size_t)(sp - m.s), lb = m.len - la - 1;
        int32_t a = vocab_lookup(t, m.s, la);
        int32_t b = vocab_lookup(t, sp + 1, lb);
        memcpy(buf, m.s, la);
        memcpy(buf + la, sp + 1, lb);
        int32_t r = vocab_lookup(t, buf, la + lb);
        if (a < 0 || b < 0 || r < 0) continue;
        uint64_t key = ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
        uint32_t h = hash_u64(key) & t->mmask;
        while (t->mhash[h].rank >= 0 && t->mhash[h].key != key) h = (h + 1) & t->mmask;
        if (t->mhash[h].rank >= 0) continue;          /* duplicato: vale il primo */
        t->mhash[h].key = key;
        t->mhash[h].rank = (int32_t)i;
        t->mhash[h].result = r;
        t->n_merges++;
    }

    /* token speciali (controllo e definiti dall'utente), dal piu' lungo */
    for (int32_t i = 0; i < t->n_vocab && t->n_specials < 128; i++)
        if ((t->type[i] == TOK_CONTROL || t->type[i] == TOK_USER_DEFINED) && t->text[i].len > 0)
            t->specials[t->n_specials++] = i;
    for (int i = 1; i < t->n_specials; i++)          /* insertion sort */
        for (int j = i; j > 0 && t->text[t->specials[j]].len > t->text[t->specials[j - 1]].len; j--) {
            int32_t tmp = t->specials[j]; t->specials[j] = t->specials[j - 1]; t->specials[j - 1] = tmp;
        }
    return t;
}

void tok_free(tokenizer *t) {
    if (!t) return;
    free(t->text); free(t->type); free(t->vhash); free(t->mhash); free(t);
}

int32_t tok_n_vocab(const tokenizer *t) { return t->n_vocab; }
int32_t tok_eos(const tokenizer *t)     { return t->eos; }
int32_t tok_type(const tokenizer *t, int32_t id) { return (id >= 0 && id < t->n_vocab) ? t->type[id] : 0; }
int32_t tok_find(const tokenizer *t, const char *s) { return vocab_lookup(t, s, strlen(s)); }

/* ====================================================== classi dei codepoint */

enum { CF_VALID = 1, CF_LETTER = 2, CF_NUMBER = 4, CF_MARK = 8, CF_SPACE = 16 };

static int is_unicode_space(uint32_t c) {   /* proprieta' Unicode White_Space */
    return (c >= 0x09 && c <= 0x0D) || c == 0x20 || c == 0x85 || c == 0xA0 || c == 0x1680 ||
           (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F ||
           c == 0x205F || c == 0x3000;
}

static int cpt_flags(uint32_t c) {
    int f = CF_VALID;
    if (is_unicode_space(c)) f |= CF_SPACE;
    int lo = 0, hi = UCAT_N_RANGES - 1;
    while (lo <= hi) {
        int mid = (lo + hi) / 2;
        if (c < UCAT_RANGES[mid].first) hi = mid - 1;
        else if (c > UCAT_RANGES[mid].last) lo = mid + 1;
        else {
            switch (UCAT_RANGES[mid].cls) {
            case 1: f |= CF_LETTER; break;
            case 2: f |= CF_NUMBER; break;
            case 3: f |= CF_MARK; break;
            }
            break;
        }
    }
    return f;
}

/* Decodifica UTF-8; un byte non valido diventa U+FFFD lungo 1 byte. */
static uint32_t utf8_next(const uint8_t *s, size_t n, size_t *adv) {
    uint8_t c = s[0];
    if (c < 0x80) { *adv = 1; return c; }
    int len = (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
    if (len == 0 || (size_t)len > n) { *adv = 1; return 0xFFFD; }
    uint32_t cp = c & (0x7F >> len);
    for (int i = 1; i < len; i++) {
        if ((s[i] & 0xC0) != 0x80) { *adv = 1; return 0xFFFD; }
        cp = (cp << 6) | (s[i] & 0x3F);
    }
    *adv = (size_t)len;
    return cp;
}

/* ================================================= pre-tokenizer qwen35 */

/*
 * Regola (regex) di Qwen3.5, implementata a mano come in llama.cpp:
 *   (?i:'s|'t|'re|'ve|'m|'ll|'d)
 *   | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
 *   | \p{N}
 *   |  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
 *   | \s*[\r\n]+
 *   | \s+(?!\S)
 *   | \s+
 * Le alternative si provano in ordine; vince la prima che corrisponde.
 */
#define OUT_OF_RANGE 0xFFFFFFFFu

typedef struct {
    uint32_t *cp;
    uint8_t  *fl;
    size_t   *off;   /* offset in byte di ogni codepoint (+1 finale) */
    size_t    n;
} cpt_buf;

static inline uint32_t gcp(const cpt_buf *b, size_t i) { return i < b->n ? b->cp[i] : OUT_OF_RANGE; }
static inline int      gfl(const cpt_buf *b, size_t i) { return i < b->n ? b->fl[i] : 0; }
static inline uint32_t lower_ascii(uint32_t c) { return (c >= 'A' && c <= 'Z') ? c + 32 : c; }

/* Riempie ends[] con le posizioni (in codepoint) di fine di ogni parola. */
static size_t split_qwen35(const cpt_buf *b, size_t *ends) {
    size_t n_words = 0, pos = 0;
    while (pos < b->n) {
        const uint32_t cpt = gcp(b, pos);
        const int flags = gfl(b, pos);

        /* contrazioni inglesi: 's 't 're 've 'm 'll 'd */
        if (cpt == '\'' && pos + 1 < b->n) {
            uint32_t c1 = lower_ascii(gcp(b, pos + 1));
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') { pos += 2; ends[n_words++] = pos; continue; }
            if (pos + 2 < b->n) {
                uint32_t c2 = lower_ascii(gcp(b, pos + 2));
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                    pos += 3; ends[n_words++] = pos; continue;
                }
            }
        }

        /* [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ : parola, con al piu' un carattere davanti */
        if (!(cpt == '\r' || cpt == '\n' || (flags & CF_NUMBER))) {
            if ((flags & (CF_LETTER | CF_MARK)) || (gfl(b, pos + 1) & (CF_LETTER | CF_MARK))) {
                pos++;
                while (gfl(b, pos) & (CF_LETTER | CF_MARK)) pos++;
                ends[n_words++] = pos;
                continue;
            }
        }

        /* \p{N} : una cifra alla volta */
        if (flags & CF_NUMBER) { pos++; ends[n_words++] = pos; continue; }

        /*  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]* : punteggiatura e simboli */
        int flags2 = (cpt == ' ') ? gfl(b, pos + 1) : flags;
        if (!(flags2 & (CF_SPACE | CF_LETTER | CF_MARK | CF_NUMBER)) && flags) {
            pos += (cpt == ' ');
            while (!(flags2 & (CF_SPACE | CF_LETTER | CF_MARK | CF_NUMBER)) && flags2) flags2 = gfl(b, ++pos);
            uint32_t c2 = gcp(b, pos);
            while (c2 == '\r' || c2 == '\n') c2 = gcp(b, ++pos);
            ends[n_words++] = pos;
            continue;
        }

        /* \s*[\r\n]+ : spazi che terminano con a capo */
        size_t n_ws = 0, last_rn = 0;
        while (gfl(b, pos + n_ws) & CF_SPACE) {
            uint32_t c2 = gcp(b, pos + n_ws);
            if (c2 == '\r' || c2 == '\n') last_rn = pos + n_ws + 1;
            n_ws++;
        }
        if (last_rn > 0) { pos = last_rn; ends[n_words++] = pos; continue; }

        /* \s+(?!\S) : spazi, lasciando l'ultimo alla parola che segue */
        if (n_ws > 1 && gcp(b, pos + n_ws) != OUT_OF_RANGE) { pos += n_ws - 1; ends[n_words++] = pos; continue; }

        /* \s+ */
        if (n_ws > 0) { pos += n_ws; ends[n_words++] = pos; continue; }

        /* nessuna regola: un carattere da solo */
        pos++;
        ends[n_words++] = pos;
    }
    return n_words;
}

/* ====================================================================== BPE */

typedef struct { int32_t *out; int max_out; int n; } emit_ctx;

static void emit(emit_ctx *e, int32_t id) {
    if (e->n < e->max_out) e->out[e->n] = id;
    e->n++;
}

/*
 * Una parola parte da un token per byte; a ogni passo si fonde la coppia
 * adiacente con il rango piu' basso (la regola imparata per prima), a parita'
 * quella piu' a sinistra. Si ripete finche' non ci sono piu' coppie fondibili.
 */
static void bpe_word(const tokenizer *t, const uint8_t *s, size_t n, int32_t *sym, emit_ctx *e) {
    if (n == 0) return;
    size_t m = n;
    for (size_t i = 0; i < n; i++) sym[i] = t->byte_id[s[i]];
    while (m > 1) {
        int32_t best_rank = INT32_MAX, best_res = -1;
        size_t best_i = 0;
        for (size_t i = 0; i + 1 < m; i++) {
            const merge_ent *me = merge_lookup(t, sym[i], sym[i + 1]);
            if (me && me->rank < best_rank) { best_rank = me->rank; best_res = me->result; best_i = i; }
        }
        if (best_res < 0) break;
        sym[best_i] = best_res;
        memmove(&sym[best_i + 1], &sym[best_i + 2], (m - best_i - 2) * sizeof(int32_t));
        m--;
    }
    for (size_t i = 0; i < m; i++) emit(e, sym[i]);
}

static void encode_plain(const tokenizer *t, const uint8_t *s, size_t n, emit_ctx *e) {
    if (n == 0) return;
    cpt_buf b;
    b.cp  = (uint32_t *)malloc(sizeof(uint32_t) * n);
    b.fl  = (uint8_t *)malloc(n);
    b.off = (size_t *)malloc(sizeof(size_t) * (n + 1));
    size_t *ends = (size_t *)malloc(sizeof(size_t) * n);
    int32_t *sym = (int32_t *)malloc(sizeof(int32_t) * n);

    b.n = 0;
    for (size_t i = 0; i < n;) {
        size_t adv;
        uint32_t c = utf8_next(s + i, n - i, &adv);
        b.off[b.n] = i;
        b.cp[b.n] = c;
        b.fl[b.n] = (uint8_t)cpt_flags(c);
        b.n++;
        i += adv;
    }
    b.off[b.n] = n;

    size_t nw = split_qwen35(&b, ends);
    size_t start = 0;
    for (size_t w = 0; w < nw; w++) {
        size_t a = b.off[start], z = b.off[ends[w]];
        bpe_word(t, s + a, z - a, sym, e);
        start = ends[w];
    }
    free(b.cp); free(b.fl); free(b.off); free(ends); free(sym);
}

int tok_encode(const tokenizer *t, const char *text, size_t len, int parse_special,
               int32_t *out, int max_out) {
    emit_ctx e = { out, max_out, 0 };
    const uint8_t *s = (const uint8_t *)text;
    size_t plain_start = 0, i = 0;
    while (i < len) {
        int32_t found = -1;
        for (int k = 0; k < t->n_specials; k++) {
            const int32_t id = t->specials[k];
            if (!parse_special && t->type[id] == TOK_CONTROL) continue;
            const str_ref *sr = &t->text[id];
            if (sr->len <= len - i && (uint8_t)sr->s[0] == s[i] && memcmp(sr->s, s + i, sr->len) == 0) {
                found = id;
                break;   /* sono ordinati dal piu' lungo */
            }
        }
        if (found >= 0) {
            encode_plain(t, s + plain_start, i - plain_start, &e);
            emit(&e, found);
            i += t->text[found].len;
            plain_start = i;
        } else {
            i++;
        }
    }
    encode_plain(t, s + plain_start, len - plain_start, &e);
    return e.n;
}

/* =================================================================== decode */

int tok_decode(const tokenizer *t, int32_t id, char *buf, int bufsz) {
    if (id < 0 || id >= t->n_vocab) return 0;
    const str_ref *sr = &t->text[id];
    if (t->type[id] != TOK_NORMAL) {             /* speciali: testo cosi' com'e' */
        if ((int)sr->len > bufsz) return -(int)sr->len;
        memcpy(buf, sr->s, sr->len);
        return (int)sr->len;
    }
    int n = 0;
    for (size_t i = 0; i < sr->len;) {
        size_t adv;
        uint32_t c = utf8_next((const uint8_t *)sr->s + i, sr->len - i, &adv);
        int byte = (c < 512) ? t->cp_to_byte[c] : -1;
        if (byte >= 0) {
            if (n + 1 > bufsz) return -(int)(sr->len);
            buf[n++] = (char)byte;
        } else {                                  /* non dovrebbe capitare */
            if (n + (int)adv > bufsz) return -(int)(sr->len + 4);
            memcpy(buf + n, sr->s + i, adv);
            n += (int)adv;
        }
        i += adv;
    }
    return n;
}
