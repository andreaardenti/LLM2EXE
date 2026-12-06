/*
 * test_chat render <richiesta.json> [template.jinja]
 *     -> stampa il prompt (messages + tools); il template, se dato, sceglie la variante
 * test_chat parse  <uscita.txt> [richiesta.json] [pezzo]
 *     -> legge il testo generato a pezzi di "pezzo" byte (default 3) e
 *        stampa ragionamento, testo e chiamate a strumenti come JSON
 */
#include <fcntl.h>
#include <io.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "chat.h"
#include "json.h"
#include "util.h"

static char *slurp(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "impossibile leggere %s\n", path); exit(1); }
    fseek(f, 0, SEEK_END);
    long k = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *b = (char *)malloc((size_t)k + 1);
    *n = fread(b, 1, (size_t)k, f);
    b[*n] = 0;
    fclose(f);
    return b;
}

int main(int argc, char **argv) {
    l2e_require_cpu();
    if (argc < 3) { fprintf(stderr, "uso: test_chat render|parse <file> [...]\n"); return 1; }
    char err[256];
    _setmode(_fileno(stdout), _O_BINARY);
    if (!strcmp(argv[1], "render")) {
        size_t n;
        char *t = slurp(argv[2], &n);
        jval *req = json_parse(t, n, err, sizeof(err));
        if (!req) { fprintf(stderr, "JSON: %s\n", err); return 1; }
        if (argc > 3) { size_t tn; char *tt = slurp(argv[3], &tn); chat_set_template(tt, tn); }
        const jval *kw = json_get(req, "chat_template_kwargs");
        const int thinking = json_bool(json_get(kw, "enable_thinking"), 1);
        char *p = chat_render(json_get(req, "messages"), json_get(req, "tools"), thinking, err, sizeof(err));
        if (!p) { fprintf(stderr, "template: %s\n", err); return 1; }
        fwrite(p, 1, strlen(p), stdout);
        return 0;
    }
    size_t n, rn = 0;
    char *t = slurp(argv[2], &n);
    jval *req = NULL;
    if (argc > 3 && strcmp(argv[3], "-")) { char *r = slurp(argv[3], &rn); req = json_parse(r, rn, err, sizeof(err)); }
    const int piece = argc > 4 ? atoi(argv[4]) : 3;
    chat_parser p;
    chat_parse_init(&p, 1, json_get(req, "tools"));
    sbuf R = {0}, C = {0};
    for (size_t i = 0; i < n; i += (size_t)piece) {
        chat_delta d = {0};
        chat_parse_feed(&p, t + i, (n - i) < (size_t)piece ? n - i : (size_t)piece, &d);
        if (d.reasoning.n) sb_put(&R, d.reasoning.p, d.reasoning.n);
        if (d.content.n) sb_put(&C, d.content.p, d.content.n);
        sb_free(&d.reasoning); sb_free(&d.content);
    }
    chat_delta d = {0};
    chat_parse_end(&p, &d);
    if (d.reasoning.n) sb_put(&R, d.reasoning.p, d.reasoning.n);
    if (d.content.n) sb_put(&C, d.content.p, d.content.n);
    sbuf o = {0};
    sb_puts(&o, "{\"reasoning\": ");
    sb_json_str(&o, R.p ? R.p : "", R.n);
    sb_puts(&o, ", \"content\": ");
    sb_json_str(&o, C.p ? C.p : "", C.n);
    sb_puts(&o, ", \"calls\": [");
    for (int i = 0; i < p.n_calls; i++) {
        if (i) sb_puts(&o, ", ");
        sb_puts(&o, "{\"name\": ");
        sb_json_str(&o, p.calls[i].name, strlen(p.calls[i].name));
        sb_puts(&o, ", \"arguments\": ");
        sb_puts(&o, p.calls[i].arguments);
        sb_puts(&o, "}");
    }
    sb_puts(&o, "]}\n");
    fwrite(o.p, 1, o.n, stdout);
    return 0;
}
