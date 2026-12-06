/* gemm_peak: picco di cuBLAS su matrici quadrate grandi (fp32, fp16->fp32, fp16->fp16, int8->int32) */
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>

#define CK(x) do { if ((x) != cudaSuccess) { fprintf(stderr, "CUDA errore riga %d\n", __LINE__); exit(1); } } while (0)

int main() {
    const int n = 4096;
    void *a, *b, *c;
    CK(cudaMalloc(&a, (size_t)n * n * 4)); CK(cudaMalloc(&b, (size_t)n * n * 4)); CK(cudaMalloc(&c, (size_t)n * n * 4));
    CK(cudaMemset(a, 0, (size_t)n * n * 4)); CK(cudaMemset(b, 0, (size_t)n * n * 4));
    cublasHandle_t h; cublasCreate(&h);
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    const float af = 1, bf = 0; const __half ah = __float2half(1), bh = __float2half(0); const int ai = 1, bi = 0;
    struct { const char *name; cudaDataType ta, tc; cublasComputeType_t ct; const void *al, *be; } M[] = {
        { "fp32           ", CUDA_R_32F, CUDA_R_32F, CUBLAS_COMPUTE_32F, &af, &bf },
        { "fp16 -> acc fp32", CUDA_R_16F, CUDA_R_32F, CUBLAS_COMPUTE_32F, &af, &bf },
        { "fp16 -> acc fp16", CUDA_R_16F, CUDA_R_16F, CUBLAS_COMPUTE_16F, &ah, &bh },
        { "int8 -> acc int32", CUDA_R_8I, CUDA_R_32I, CUBLAS_COMPUTE_32I, &ai, &bi },
    };
    for (auto &m : M) {
        for (int r = 0; r < 2; r++) {   /* il primo giro e' di riscaldamento */
            cudaEventRecord(e0);
            const int R = 10;
            cublasStatus_t st = CUBLAS_STATUS_SUCCESS;
            for (int k = 0; k < R; k++)
                st = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, n, n, n, m.al, a, m.ta, n, b, m.ta, n, m.be, c, m.tc, n, m.ct, CUBLAS_GEMM_DEFAULT);
            cudaEventRecord(e1); cudaEventSynchronize(e1);
            float ms; cudaEventElapsedTime(&ms, e0, e1);
            if (r) printf("%s: %s %.2f TFLOPS\n", m.name, st ? "(errore)" : "", 2.0 * n * n * (double)n * R / (ms * 1e-3) / 1e12);
        }
    }
    return 0;
}
