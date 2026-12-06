#pragma once
#include "json.h"

/*
 * Template di chat di Qwen3.5/3.6 (quello nel GGUF, riscritto in C) e lettura
 * dell'uscita del modello: ragionamento <think>, testo e chiamate a strumenti
 * nel formato
 *   <tool_call>\n<function=nome>\n<parameter=chiave>\nvalore\n</parameter>\n</function>\n</tool_call>
 */

/* Adatta i dettagli alla variante del template trovata nel GGUF
   (tokenizer.chat_template): Qwen3.5 scrive i parametri scalari non stringa
   con |string ("True", "None"), Qwen3.6 con |tojson ("true", "null"). */
void chat_set_template(const char *tmpl, size_t len);

/* messages e tools nel formato OpenAI. Ritorna il prompt (da liberare) o NULL con err. */
char *chat_render(const jval *messages, const jval *tools, int enable_thinking, char *err, size_t errsz);

typedef enum { CH_REASONING, CH_CONTENT, CH_TOOL } ch_state;

typedef struct {
    char *name;
    char *arguments;     /* oggetto JSON come testo */
} chat_tool_call;

/* eventi prodotti da chat_parse_feed / chat_parse_end */
typedef struct {
    sbuf reasoning, content;          /* nuovo testo da inviare */
    int  n_new_calls;                 /* chiamate complete appena aggiunte in fondo a calls */
} chat_delta;

typedef struct {
    ch_state state;
    int      skip_nl;                 /* dopo </think>: salta gli a capo iniziali */
    sbuf     pend;                    /* testo non ancora classificato */
    const jval *tools;                /* per convertire i parametri secondo lo schema */
    chat_tool_call *calls;
    int      n_calls;
} chat_parser;

void chat_parse_init(chat_parser *p, int thinking, const jval *tools);
void chat_parse_feed(chat_parser *p, const char *text, size_t n, chat_delta *d);
void chat_parse_end(chat_parser *p, chat_delta *d);
void chat_parse_free(chat_parser *p);
