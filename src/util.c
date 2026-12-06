#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <malloc.h>
#include <math.h>
#include "util.h"
#include <intrin.h>
#include <stdio.h>
#include <stdlib.h>

void l2e_require_cpu(void) {
    int r[4];
    __cpuid(r, 0);
    const int max_leaf = r[0];
    __cpuid(r, 1);
    const int fma = (r[2] >> 12) & 1, osxsave = (r[2] >> 27) & 1, avx = (r[2] >> 28) & 1, f16c = (r[2] >> 29) & 1;
    int avx2 = 0;
    if (max_leaf >= 7) { __cpuidex(r, 7, 0); avx2 = (r[1] >> 5) & 1; }
    const int os = osxsave && (_xgetbv(0) & 6) == 6;          /* il SO salva i registri AVX */
    if (avx && avx2 && fma && f16c && os) return;
    fprintf(stderr, "Questa CPU non supporta AVX2/FMA, richiesti da LLM2EXE "
                    "(Intel dal 2013 - Haswell, AMD dal 2015 - Excavator/Zen).\n");
    exit(1);
}

double l2e_time(void) {
    static LARGE_INTEGER freq;
    LARGE_INTEGER t;
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart / (double)freq.QuadPart;
}

void *l2e_alloc(size_t n) { return _aligned_malloc(n ? n : 1, 64); }
void  l2e_free(void *p)   { _aligned_free(p); }

uint64_t l2e_rand_u64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    return *s = x;
}

float l2e_rand_f32(uint64_t *s) {
    return (float)((l2e_rand_u64(s) >> 40) * (1.0 / 16777216.0)) * 2.0f - 1.0f;
}

uint16_t fp32_to_fp16(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000;
    int32_t  exp  = (int32_t)((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = x & 0x7FFFFF;
    if (exp <= 0) {                       /* subnormale o zero */
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x800000;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t m = mant >> shift;
        if ((mant >> (shift - 1)) & 1) m++;
        return (uint16_t)(sign | m);
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00);
    uint32_t h = sign | ((uint32_t)exp << 10) | (mant >> 13);
    if (mant & 0x1000) h++;               /* arrotondamento */
    return (uint16_t)h;
}
