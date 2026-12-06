/*
 * gpu_probe [esperti.l2ex]
 *
 * Prova preliminare (fuori dal motore): quanto potrebbe dare una GPU NVIDIA
 * al prompt del 397B? Misura i due numeri che decidono tutto:
 *   1. trasferimento RAM -> GPU (e SSD -> RAM -> GPU dal file .l2ex)
 *   2. calcolo: pesi Q4_K/Q8_0 dequantizzati in fp16 sulla GPU + prodotto
 *      con cuBLAS, sulle dimensioni del 397B (esperti 1024x4096, DeltaNet...)
 * e la correttezza della dequantizzazione GPU contro quella CPU del motore.
 */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>

extern "C" void dequantize_row_q4_K(const void *x, float *y, int64_t k);   /* src/quant.c */
extern "C" void dequantize_row_q8_0(const void *x, float *y, int64_t k);

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA: %s (%s:%d)\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)
#define CB(x) do { cublasStatus_t s_ = (x); if (s_ != CUBLAS_STATUS_SUCCESS) { \
    fprintf(stderr, "cuBLAS: errore %d (%s:%d)\n", (int)s_, __FILE__, __LINE__); exit(1); } } while (0)

struct block_q4_K { uint16_t d, dmin; uint8_t scales[12]; uint8_t qs[128]; };
struct block_q8_0 { uint16_t d; int8_t qs[32]; };
static_assert(sizeof(block_q4_K) == 144, "q4_K");
static_assert(sizeof(block_q8_0) == 34, "q8_0");

static double now() { LARGE_INTEGER f, c; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&c); return (double)c.QuadPart / f.QuadPart; }

static uint64_t rng = 88172645463325252ull;
static uint32_t rnd() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (uint32_t)rng; }
static uint16_t f2h(float f) { __half h = __float2half(f); return *(uint16_t *)&h; }

/* ------------------------------------------------------------ dequantizzazione */

__device__ __forceinline__ void scale_min_k4(int j, const uint8_t *q, int &d, int &m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

/* un thread per valore: blocco b, sotto-blocco j (32 valori), posizione l */
__global__ void dq_q4_K(const block_q4_K *x, float *y, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const block_q4_K *b = &x[i >> 8];
    const int w = (int)(i & 255), j = w >> 5, l = w & 31;
    int sc, m;
    scale_min_k4(j, b->scales, sc, m);
    const uint8_t q = b->qs[(j >> 1) * 32 + l];
    const int v = (j & 1) ? (q >> 4) : (q & 0xF);
    const float d = __half2float(__ushort_as_half(b->d)), dmin = __half2float(__ushort_as_half(b->dmin));
    y[i] = d * sc * v - dmin * m;
}

__global__ void dq_q8_0(const block_q8_0 *x, float *y, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const block_q8_0 *b = &x[i >> 5];
    y[i] = __half2float(__ushort_as_half(b->d)) * b->qs[i & 31];
}

static void dequant(int type, const void *x, float *y, int64_t n, cudaStream_t s) {
    const int T = 256;
    const unsigned g = (unsigned)((n + T - 1) / T);
    if (type == 12) dq_q4_K<<<g, T, 0, s>>>((const block_q4_K *)x, y, n);
    else            dq_q8_0<<<g, T, 0, s>>>((const block_q8_0 *)x, y, n);
}

static void random_q4_K(block_q4_K *b, int64_t nb) {
    for (int64_t i = 0; i < nb; i++) {
        uint8_t *p = (uint8_t *)&b[i];
        for (size_t k = 0; k < sizeof(block_q4_K); k++) p[k] = (uint8_t)rnd();
        b[i].d = f2h(0.0005f + 0.001f * (rnd() % 1000) / 1000.f);
        b[i].dmin = f2h(0.0005f + 0.001f * (rnd() % 1000) / 1000.f);
    }
}
static void random_q8_0(block_q8_0 *b, int64_t nb) {
    for (int64_t i = 0; i < nb; i++) {
        for (int k = 0; k < 32; k++) b[i].qs[k] = (int8_t)rnd();
        b[i].d = f2h(0.0001f + 0.0002f * (rnd() % 1000) / 1000.f);
    }
}

/* ------------------------------------------------------------------- prodotto */

/* C[M x N] = W[M x K] . X[K x N]: W riga per riga (come nel GGUF), X un token per colonna.
   In colonne (cuBLAS): W e' K x M, quindi op(A) = trasposta. */
/* (su GTX 16xx cuBLAS in fp16 e' ~10 volte piu' lento che in fp32: niente tensor core) */
static void gemm(cublasHandle_t h, int M, int N, int K, const float *W, const float *X, float *C) {
    const float a = 1.f, b = 0.f;
    CB(cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, M, N, K, &a, W, K, X, K, &b, C, M));
}

/* -------------------------------------------------------------- trasferimenti */

static double h2d_gbs(void *dst, const void *src, size_t chunk, size_t total, cudaStream_t s) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    CK(cudaMemcpyAsync(dst, src, chunk, cudaMemcpyHostToDevice, s));   /* riscaldamento */
    CK(cudaEventRecord(a, s));
    for (size_t done = 0; done < total; done += chunk)
        CK(cudaMemcpyAsync(dst, (const uint8_t *)src + (done / chunk % ((256ull << 20) / chunk)) * chunk, chunk, cudaMemcpyHostToDevice, s));
    CK(cudaEventRecord(b, s));
    CK(cudaEventSynchronize(b));
    float ms; CK(cudaEventElapsedTime(&ms, a, b));
    return (double)total / (ms * 1e-3) / 1e9;
}

/* SSD -> RAM (pinned) -> GPU, a blocchi da 64 MB, letture asincrone senza
   cache di sistema come fa il motore; con to_gpu = 0 misura solo l'SSD */
static double ssd_pipeline(const char *path, uint64_t bytes, bool to_gpu, uint8_t *dev, cudaStream_t s) {
    HANDLE f = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING,
                           FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, NULL);
    if (f == INVALID_HANDLE_VALUE) { fprintf(stderr, "impossibile aprire %s\n", path); return 0; }
    enum { NB = 6 };
    const size_t CH = 64ull << 20;
    uint8_t *buf[NB]; OVERLAPPED ov[NB]; cudaEvent_t ev[NB]; int busy[NB] = {0};
    for (int i = 0; i < NB; i++) {
        CK(cudaHostAlloc((void **)&buf[i], CH, cudaHostAllocDefault));
        CK(cudaEventCreate(&ev[i]));
        memset(&ov[i], 0, sizeof(ov[i]));
        ov[i].hEvent = CreateEventA(NULL, TRUE, FALSE, NULL);
    }
    const uint64_t start = 1ull << 30;   /* salta l'inizio: e' gia' stato letto da altri test */
    const uint64_t n = bytes / CH;
    uint64_t issued = 0, done = 0;
    const double t0 = now();
    while (done < n) {
        for (int i = 0; i < NB && issued < n; i++) {
            if (busy[i]) continue;
            if (to_gpu) CK(cudaEventSynchronize(ev[i]));   /* il buffer e' stato copiato */
            const uint64_t off = start + issued * CH;
            ov[i].Offset = (DWORD)off; ov[i].OffsetHigh = (DWORD)(off >> 32);
            ResetEvent(ov[i].hEvent);
            if (!ReadFile(f, buf[i], (DWORD)CH, NULL, &ov[i]) && GetLastError() != ERROR_IO_PENDING) {
                fprintf(stderr, "ReadFile: errore %lu\n", GetLastError()); exit(1);
            }
            busy[i] = 1 + (int)(issued % 1000000); issued++;
        }
        /* il piu' vecchio in volo */
        int k = -1;
        for (int i = 0; i < NB; i++) if (busy[i] && (k < 0 || busy[i] < busy[k])) k = i;
        DWORD got;
        if (!GetOverlappedResult(f, &ov[k], &got, TRUE) || got != CH) { fprintf(stderr, "lettura incompleta\n"); exit(1); }
        if (to_gpu) {
            CK(cudaMemcpyAsync(dev + (done & 1) * CH, buf[k], CH, cudaMemcpyHostToDevice, s));
            CK(cudaEventRecord(ev[k], s));
        }
        busy[k] = 0; done++;
    }
    CK(cudaStreamSynchronize(s));
    const double t = now() - t0;
    for (int i = 0; i < NB; i++) { cudaFreeHost(buf[i]); cudaEventDestroy(ev[i]); CloseHandle(ov[i].hEvent); }
    CloseHandle(f);
    return (double)(n * CH) / t / 1e9;
}

/* ---------------------------------------------------------------------- main */

int main(int argc, char **argv) {
    const char *l2ex = argc > 1 ? argv[1] : NULL;
    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, 0));
    size_t fr, tot;
    CK(cudaMemGetInfo(&fr, &tot));
    printf("GPU: %s, %d SM, compute %d.%d, VRAM libera %.2f / %.2f GB\n\n", p.name, p.multiProcessorCount,
           p.major, p.minor, fr / 1073741824.0, tot / 1073741824.0);

    cudaStream_t s; CK(cudaStreamCreate(&s));
    cublasHandle_t h; CB(cublasCreate(&h)); CB(cublasSetStream(h, s));
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));

    /* 1) trasferimenti */
    printf("1) Trasferimento RAM -> GPU\n");
    const size_t HB = 256ull << 20;
    uint8_t *hp, *dev;
    CK(cudaHostAlloc((void **)&hp, HB, cudaHostAllocDefault));
    CK(cudaMalloc((void **)&dev, 128ull << 20));
    memset(hp, 1, HB);
    const size_t rec = 7602176;   /* un esperto del 397B: 7,25 MB */
    printf("   memoria bloccata, blocchi da 7,25 MB (un esperto): %.2f GB/s\n", h2d_gbs(dev, hp, rec, 2ull << 30, s));
    printf("   memoria bloccata, blocchi da 64 MB:                %.2f GB/s\n", h2d_gbs(dev, hp, 64ull << 20, 2ull << 30, s));
    uint8_t *hn = (uint8_t *)malloc(HB); memset(hn, 1, HB);
    printf("   memoria normale, blocchi da 64 MB:                 %.2f GB/s\n", h2d_gbs(dev, hn, 64ull << 20, 1ull << 30, s));
    free(hn);
    if (l2ex) {
        printf("   SSD da solo (file .l2ex, 8 GB):                    %.2f GB/s\n", ssd_pipeline(l2ex, 8ull << 30, false, dev, s));
        printf("   SSD -> RAM -> GPU insieme (8 GB):                  %.2f GB/s\n", ssd_pipeline(l2ex, 8ull << 30, true, dev, s));
    }
    CK(cudaFreeHost(hp)); CK(cudaFree(dev));

    /* 2) correttezza della dequantizzazione GPU */
    printf("\n2) Dequantizzazione GPU contro CPU (src/quant.c)\n");
    {
        const int64_t n = 1024 * 4096;
        std::vector<block_q4_K> q4(n / 256); random_q4_K(q4.data(), n / 256);
        std::vector<block_q8_0> q8(n / 32);  random_q8_0(q8.data(), n / 32);
        std::vector<float> ref(n), got(n);
        void *dq; float *dy;
        CK(cudaMalloc(&dq, q8.size() * sizeof(block_q8_0))); CK(cudaMalloc((void **)&dy, n * sizeof(float)));
        for (int t = 0; t < 2; t++) {
            const int type = t ? 8 : 12;
            const void *src = t ? (const void *)q8.data() : (const void *)q4.data();
            const size_t bytes = t ? q8.size() * sizeof(block_q8_0) : q4.size() * sizeof(block_q4_K);
            CK(cudaMemcpy(dq, src, bytes, cudaMemcpyHostToDevice));
            dequant(type, dq, dy, n, s);
            CK(cudaMemcpy(got.data(), dy, n * sizeof(float), cudaMemcpyDeviceToHost));
            if (t) dequantize_row_q8_0(src, ref.data(), n); else dequantize_row_q4_K(src, ref.data(), n);
            double mx = 0, mref = 0;
            for (int64_t i = 0; i < n; i++) {
                mx = fmax(mx, fabs(got[i] - ref[i]));
                mref = fmax(mref, fabs(ref[i]));
            }
            printf("   %s: max |diff| %.2e su valori fino a %.2e (%s)\n", t ? "Q8_0" : "Q4_K", mx, mref,
                   mx <= 1e-6 * mref ? "OK" : "DIVERSO");
        }
        CK(cudaFree(dq)); CK(cudaFree(dy));
    }

    /* 3) calcolo */
    printf("\n3) Prodotti (dequantizzazione in fp32 + cuBLAS fp32), dimensioni del 397B\n");
    struct shape { const char *name; int M, K, type; };
    const shape S[] = {
        { "esperto gate/up 1024x4096 Q4_K", 1024, 4096, 12 },
        { "esperto down    4096x1024 Q4_K", 4096, 1024, 12 },
        { "DeltaNet qkv   12288x4096 Q8_0", 12288, 4096, 8 },
        { "DeltaNet out    4096x8192 Q8_0", 4096, 8192, 8 },
    };
    const int Ns[] = { 1, 40, 80, 512, 2048 };
    const int maxM = 12288, maxK = 8192, maxN = 2048;
    void *wq; float *wh, *xh, *cy;
    CK(cudaMalloc(&wq, (size_t)maxM * 4096 / 32 * 34 + 64));
    CK(cudaMalloc((void **)&wh, (size_t)maxM * 4096 * 4));
    CK(cudaMalloc((void **)&xh, (size_t)maxK * maxN * 4));
    CK(cudaMalloc((void **)&cy, (size_t)maxM * maxN * 4));
    {
        std::vector<float> x((size_t)maxK * maxN);
        for (auto &v : x) v = (int)(rnd() % 2001 - 1000) / 1000.f;
        CK(cudaMemcpy(xh, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    }
    printf("   %-32s %6s %10s %16s\n", "", "token", "dequant", "prodotto");
    for (const shape &sh : S) {
        const int64_t n = (int64_t)sh.M * sh.K;
        {
            std::vector<uint8_t> w(sh.type == 12 ? n / 256 * 144 : n / 32 * 34);
            if (sh.type == 12) random_q4_K((block_q4_K *)w.data(), n / 256); else random_q8_0((block_q8_0 *)w.data(), n / 32);
            CK(cudaMemcpy(wq, w.data(), w.size(), cudaMemcpyHostToDevice));
        }
        const int R = 20;
        float ms_dq;
        dequant(sh.type, wq, wh, n, s);
        CK(cudaEventRecord(e0, s));
        for (int r = 0; r < R; r++) dequant(sh.type, wq, wh, n, s);
        CK(cudaEventRecord(e1, s)); CK(cudaEventSynchronize(e1));
        CK(cudaEventElapsedTime(&ms_dq, e0, e1)); ms_dq /= R;
        for (int N : Ns) {
            float ms;
            gemm(h, sh.M, N, sh.K, wh, xh, cy);
            CK(cudaEventRecord(e0, s));
            for (int r = 0; r < R; r++) gemm(h, sh.M, N, sh.K, wh, xh, cy);
            CK(cudaEventRecord(e1, s)); CK(cudaEventSynchronize(e1));
            CK(cudaEventElapsedTime(&ms, e0, e1)); ms /= R;
            const double fl = 2.0 * sh.M * sh.K * N;
            printf("   %-32s %6d %8.3f ms %8.3f ms %4.1f TFLOPS\n", sh.name, N, ms_dq, ms, fl / ms / 1e9);
        }
    }

    /* 4) un layer MoE intero del 397B per un blocco di prompt: 512 esperti,
       ognuno con B*10/512 token in media; pesi di 8 esperti diversi a rotazione */
    printf("\n4) Un layer MoE del 397B (512 esperti) per un blocco di prompt, solo calcolo GPU\n");
    {
        const int NE = 8;
        const int64_t ng = 1024ll * 4096;
        const size_t qb = ng / 256 * 144;
        uint8_t *pool; CK(cudaMalloc((void **)&pool, qb * 3 * NE));
        std::vector<uint8_t> w(qb * 3 * NE);
        random_q4_K((block_q4_K *)w.data(), (int64_t)(w.size() / 144));
        CK(cudaMemcpy(pool, w.data(), w.size(), cudaMemcpyHostToDevice));
        float *g = wh, *u = wh + ng, *d = wh + 2 * ng;   /* wh ha spazio per 12288x4096 */
        for (int B : { 512, 2048, 4096, 8192 }) {
            const int Ne = B * 10 / 512;
            CK(cudaEventRecord(e0, s));
            for (int e = 0; e < 512; e++) {
                const uint8_t *q = pool + (size_t)(e % NE) * qb * 3;
                dequant(12, q, g, ng, s); dequant(12, q + qb, u, ng, s); dequant(12, q + 2 * qb, d, ng, s);
                gemm(h, 1024, Ne, 4096, g, xh, cy);
                gemm(h, 1024, Ne, 4096, u, xh, cy);
                gemm(h, 4096, Ne, 1024, d, xh, cy);
            }
            CK(cudaEventRecord(e1, s)); CK(cudaEventSynchronize(e1));
            float ms; CK(cudaEventElapsedTime(&ms, e0, e1));
            printf("   blocco %4d token (%3d per esperto): %7.1f ms per layer\n", B, Ne, ms);
        }
        CK(cudaFree(pool));
    }
    CK(cudaFree(wq)); CK(cudaFree(wh)); CK(cudaFree(xh)); CK(cudaFree(cy));
    cublasDestroy(h);
    return 0;
}
