#pragma once
#include <stddef.h>
#include <stdint.h>
#include "gguf.h"

/*
 * Tokenizer BPE "byte-level" (stile GPT-2) con il pre-tokenizer di Qwen3.5/3.6.
 *
 * Encode:
 *   1. il testo viene diviso sui token speciali (<|im_start|>, <think>, ...)
 *   2. ogni pezzo viene spezzato in "parole" dal pre-tokenizer (regola qwen35)
 *   3. ogni parola parte da un token per byte e viene fusa con le regole BPE
 *      (merges) in ordine di priorita'
 */

/* Tipi di token nel GGUF */
enum { TOK_NORMAL = 1, TOK_UNKNOWN = 2, TOK_CONTROL = 3, TOK_USER_DEFINED = 4, TOK_UNUSED = 5, TOK_BYTE = 6 };

typedef struct tokenizer tokenizer;

tokenizer *tok_load(const gguf_file *f);
void       tok_free(tokenizer *t);

int32_t    tok_n_vocab(const tokenizer *t);
int32_t    tok_eos(const tokenizer *t);
int32_t    tok_type(const tokenizer *t, int32_t id);
/* Cerca un token dal suo testo esatto (es. "<|im_end|>"). -1 se assente. */
int32_t    tok_find(const tokenizer *t, const char *text);

/*
 * Tokenizza len byte di testo UTF-8. parse_special: riconosce anche i token di
 * controllo (<|im_start|>...); quelli "user defined" (<think>...) sono sempre
 * riconosciuti, come in llama.cpp. Ritorna il numero di token; se supera
 * max_out ne scrive solo max_out ma ritorna comunque il totale.
 */
int tok_encode(const tokenizer *t, const char *text, size_t len, int parse_special,
               int32_t *out, int max_out);

/* Testo (byte) di un token. Ritorna i byte scritti, o -(necessari) se buf e' piccolo. */
int tok_decode(const tokenizer *t, int32_t id, char *buf, int bufsz);
