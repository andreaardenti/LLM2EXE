// Lettura dei pesi quantizzati ggml dentro gli shader.
// I pesi sono un buffer di byte (estensione 8-bit storage): i blocchi Q6_K
// (210 byte) e Q8_0 (34 byte) non sono allineati a 4 byte.
// Il tipo si sceglie alla compilazione con -DQ4_K, -DQ5_K, -DQ6_K o -DQ8_0.
// Le formule seguono src/quant.c nello stesso ordine delle operazioni
// (precise: niente fusioni in fma), cosi' la dequantizzazione e' identica.

#extension GL_EXT_shader_8bit_storage : require

layout(std430, binding = 0) readonly buffer BufW { uint8_t wb[]; };
layout(std430, binding = 0) readonly buffer BufW32 { uint ww[]; };   // stesso buffer, a parole

uint b8(uint o) { return uint(wb[o]); }
int  i8(uint o) { int v = int(wb[o]); return v > 127 ? v - 256 : v; }
float f16(uint o) { return unpackHalf2x16(b8(o) | (b8(o + 1) << 8)).x; }

// scala e minimo a 6 bit del sotto-blocco j di Q4_K / Q5_K
void scale_min_k4(uint q, uint j, out uint d, out uint m) {
    if (j < 4) { d = b8(q + j) & 63; m = b8(q + j + 4) & 63; }
    else {
        d = (b8(q + j + 4) & 0xF) | ((b8(q + j - 4) >> 6) << 4);
        m = (b8(q + j + 4) >> 4)  | ((b8(q + j) >> 6) << 4);
    }
}

#if defined(Q4_K)
const uint QK = 256, BLK = 144;
#elif defined(Q5_K)
const uint QK = 256, BLK = 176;
#elif defined(Q6_K)
const uint QK = 256, BLK = 210;
#elif defined(Q8_0)
const uint QK = 32, BLK = 34;
#else
#error "tipo non definito"
#endif

// 8 byte consecutivi da un indirizzo qualsiasi (letti a parole da 32 bit;
// gpu_alloc arrotonda i buffer, quindi leggere fino a 3 byte oltre e' sicuro)
uvec2 load8b(uint addr) {
    const uint a = addr >> 2, sh = (addr & 3) * 8;
    if (sh == 0) return uvec2(ww[a], ww[a + 1]);
    const uint w0 = ww[a], w1 = ww[a + 1], w2 = ww[a + 2];
    return uvec2((w0 >> sh) | (w1 << (32 - sh)), (w1 >> sh) | (w2 << (32 - sh)));
}

// --- forma intera -----------------------------------------------------------
// I pesi di un blocco da 32 colonne sono q interi (int8) con
//   valore = dw * q - mw   (Q6_K: dw.x per i primi 16 valori, dw.y per i secondi)
// load8q: gli 8 q dalla colonna k0 (multiplo di 8), 4 per parola, int8 con segno.
uvec2 load8q(uint rb, uint k0) {
    const uint base = rb + (k0 / QK) * BLK;
    const uint w = k0 % QK;
#if defined(Q4_K)
    const uint j = w / 32;
    const uvec2 v = load8b(base + 16 + (j / 2) * 32 + w % 32);
    return (j & 1) != 0 ? (v >> 4) & 0x0F0F0F0Fu : v & 0x0F0F0F0Fu;
#elif defined(Q5_K)
    const uint j = w / 32, l0 = w % 32;
    const uvec2 v = load8b(base + 48 + (j / 2) * 32 + l0), h = load8b(base + 16 + l0);
    const uvec2 lo = (j & 1) != 0 ? (v >> 4) & 0x0F0F0F0Fu : v & 0x0F0F0F0Fu;
    return lo | (((h >> j) & 0x01010101u) << 4);
#elif defined(Q6_K)
    const uint h = w / 128, r = w % 128, g = r / 32, l0 = r % 32;
    const uvec2 ql = load8b(base + h * 64 + l0 + (g & 1) * 32), qh = load8b(base + 128 + h * 32 + l0);
    const uvec2 lo = g < 2 ? ql & 0x0F0F0F0Fu : (ql >> 4) & 0x0F0F0F0Fu;
    const uvec2 u = lo | (((qh >> (2 * g)) & 0x03030303u) << 4);          // 0..63
    return ((u | 0x80808080u) - 0x20202020u) ^ 0x80808080u;              // -32 per byte
#elif defined(Q8_0)
    return load8b(base + 2 + w);
#endif
}

int q_at(uvec2 p, uint i) { return bitfieldExtract(int(i < 4 ? p.x : p.y), int(8 * (i & 3)), 8); }

// (dw primi 16, dw secondi 16, mw) del blocco da 32 che contiene k0
vec3 scales32(uint rb, uint k0) {
    const uint base = rb + (k0 / QK) * BLK;
    const uint w = k0 % QK;
#if defined(Q4_K) || defined(Q5_K)
    uint sc, mn;
    scale_min_k4(base + 4, w / 32, sc, mn);
    const float d = f16(base) * float(sc);
    return vec3(d, d, f16(base + 2) * float(mn));
#elif defined(Q6_K)
    const uint h = w / 128, g = (w % 128) / 32;
    const float d = f16(base + 208);
    return vec3(d * float(i8(base + 192 + h * 8 + 2 * g)), d * float(i8(base + 192 + h * 8 + 2 * g + 1)), 0.0);
#elif defined(Q8_0)
    const float d = f16(base);
    return vec3(d, d, 0.0);
#endif
}

// 8 valori float consecutivi dalla colonna k0 (multiplo di 8): stesse
// operazioni di src/quant.c, risultato identico bit per bit
void load8(uint rb, uint k0, out float v[8]) {
    const uint base = rb + (k0 / QK) * BLK;
    const uint w = k0 % QK;
    const uvec2 p = load8q(rb, k0);
#if defined(Q4_K) || defined(Q5_K)
    uint sc, mn;
    scale_min_k4(base + 4, w / 32, sc, mn);
    precise float d1 = f16(base) * float(sc);
    precise float m1 = f16(base + 2) * float(mn);
    for (uint i = 0; i < 8; i++) { precise float r = d1 * float(q_at(p, i)) - m1; v[i] = r; }
#elif defined(Q6_K)
    const uint h = w / 128, r = w % 128, g = r / 32, l0 = r % 32;
    const float d = f16(base + 208);
    const int sc = i8(base + 192 + h * 8 + l0 / 16 + 2 * g);   // 8 valori: stesso gruppo da 16
    precise float ds = d * float(sc);
    for (uint i = 0; i < 8; i++) { precise float rv = ds * float(q_at(p, i)); v[i] = rv; }
#elif defined(Q8_0)
    const float d = f16(base);
    for (uint i = 0; i < 8; i++) { precise float rv = d * float(q_at(p, i)); v[i] = rv; }
#endif
}
