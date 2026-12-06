#pragma once
#include <stdint.h>
#include <stddef.h>
#include <string.h>

/* Conversione half (IEEE fp16) -> float, senza dipendere da F16C. */
static inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    uint32_t exp  = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else { /* subnormale: normalizza */
            int e = -1;
            do { mant <<= 1; e++; } while (!(mant & 0x400));
            mant &= 0x3FF;
            bits = sign | ((uint32_t)(127 - 15 - e) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

/* Il programma e' compilato per AVX2 + FMA: su una CPU senza, esce con un
   messaggio chiaro invece di chiudersi con "istruzione non valida". */
void l2e_require_cpu(void);

/* float -> fp16 (arrotondamento al piu' vicino), usato solo nei test. */
uint16_t fp32_to_fp16(float f);

static inline float bf16_to_fp32(uint16_t h) {
    uint32_t bits = (uint32_t)h << 16;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

double l2e_time(void);                 /* secondi, alta risoluzione */
void  *l2e_alloc(size_t n);            /* allocazione allineata a 64 byte */
void   l2e_free(void *p);

/* PRNG xorshift per test e benchmark */
uint64_t l2e_rand_u64(uint64_t *state);
float    l2e_rand_f32(uint64_t *state); /* uniforme in [-1, 1) */
