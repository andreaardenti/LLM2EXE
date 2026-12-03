#pragma once
#include <stddef.h>

/*
 * JSON minimale: parser ad albero e funzioni di scrittura.
 * I numeri conservano il testo originale, cosi' si riscrivono identici.
 */

typedef enum { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ } jtype;

typedef struct jval jval;
struct jval {
    jtype   t;
    int     b;          /* J_BOOL */
    double  n;          /* J_NUM */
    char   *s;          /* J_STR: testo decodificato (UTF-8, con \0); J_NUM: testo originale */
    size_t  slen;
    int     n_items;    /* J_ARR / J_OBJ */
    jval  **items;
    char  **keys;       /* J_OBJ */
};

/* NULL se il testo non e' JSON valido (err descrive il problema). */
jval *json_parse(const char *text, size_t len, char *err, size_t errsz);
void  json_free(jval *v);

const jval *json_get(const jval *obj, const char *key);     /* NULL se assente */
const char *json_str(const jval *v, const char *def);      /* stringa o def */
double      json_num(const jval *v, double def);
int         json_bool(const jval *v, int def);

/* buffer di testo che cresce */
typedef struct { char *p; size_t n, cap; } sbuf;
void sb_put(sbuf *b, const char *s, size_t n);
void sb_puts(sbuf *b, const char *s);
void sb_printf(sbuf *b, const char *fmt, ...);
void sb_free(sbuf *b);
char *sb_take(sbuf *b);                                     /* stringa con \0, il buffer si svuota */

/* stringa JSON tra virgolette (UTF-8 lasciato com'e', come ensure_ascii=False) */
void sb_json_str(sbuf *b, const char *s, size_t n);
/* serializza un valore; spaced=1 usa i separatori ", " e ": " come json.dumps di Python */
void json_write(sbuf *b, const jval *v, int spaced);
