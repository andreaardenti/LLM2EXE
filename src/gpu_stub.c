/* GPU non disponibile: compilato senza Vulkan SDK */
#include <stdio.h>
#include "gpu.h"

int  gpu_init(int device) { (void)device; fprintf(stderr, "gpu: compilato senza Vulkan\n"); return -1; }
void gpu_shutdown(void) {}
int  gpu_list(void) { return 0; }
const gpu_info *gpu_get_info(void) { return NULL; }
gpu_buf *gpu_alloc(size_t bytes, int host) { (void)bytes; (void)host; return NULL; }
void gpu_free(gpu_buf *b) { (void)b; }
void *gpu_map(gpu_buf *b) { (void)b; return NULL; }
size_t gpu_size(const gpu_buf *b) { (void)b; return 0; }
void gpu_begin(void) {}
void gpu_end(void) {}
double gpu_end_timed(void) { return 0; }
void gpu_copy(gpu_buf *d, size_t a, gpu_buf *s, size_t b, size_t n) { (void)d; (void)a; (void)s; (void)b; (void)n; }
void gpu_dequant(uint32_t t, gpu_buf *w, size_t o, size_t rb, int r, int c, gpu_buf *y, size_t yo) {
    (void)t; (void)w; (void)o; (void)rb; (void)r; (void)c; (void)y; (void)yo;
}
void gpu_matmul(uint32_t t, gpu_buf *w, size_t wo, size_t rb, int M, int K, gpu_buf *x, size_t xo, size_t xs, int N,
                gpu_buf *y, size_t yo, size_t ys) {
    (void)t; (void)w; (void)wo; (void)rb; (void)M; (void)K; (void)x; (void)xo; (void)xs; (void)N; (void)y; (void)yo; (void)ys;
}
void gpu_matvec(uint32_t t, gpu_buf *w, size_t wo, size_t rb, int M, int K, gpu_buf *x, size_t xo, size_t xs, int N,
                gpu_buf *y, size_t yo, size_t ys) {
    (void)t; (void)w; (void)wo; (void)rb; (void)M; (void)K; (void)x; (void)xo; (void)xs; (void)N; (void)y; (void)yo; (void)ys;
}
void gpu_quantize_x(gpu_buf *x, size_t xo, size_t xs, int K, int N, gpu_buf *q, gpu_buf *d) {
    (void)x; (void)xo; (void)xs; (void)K; (void)N; (void)q; (void)d;
}
void gpu_matmul_q8(uint32_t t, gpu_buf *w, size_t wo, size_t rb, int M, int K, gpu_buf *q, gpu_buf *d, int t0, int N,
                   gpu_buf *y, size_t yo, size_t ys) {
    (void)t; (void)w; (void)wo; (void)rb; (void)M; (void)K; (void)q; (void)d; (void)t0; (void)N; (void)y; (void)yo; (void)ys;
}
uint64_t gpu_submit(void) { return 0; }
void gpu_wait(uint64_t t) { (void)t; }
uint64_t gpu_upload(gpu_buf *d, size_t a, gpu_buf *s, size_t b, size_t n, uint64_t after) {
    (void)d; (void)a; (void)s; (void)b; (void)n; (void)after; return 0;
}
void gpu_after_upload(uint64_t u) { (void)u; }
void gpu_wait_upload(uint64_t u) { (void)u; }
int gpu_done(uint64_t t) { (void)t; return 1; }
int gpu_upload_done(uint64_t u) { (void)u; return 1; }
void gpu_quantize_rows(gpu_buf *x, size_t xs, int K, int N, gpu_buf *i, gpu_buf *q, gpu_buf *d) {
    (void)x; (void)xs; (void)K; (void)N; (void)i; (void)q; (void)d;
}
void gpu_swiglu_quantize(gpu_buf *g, int ff, int r0, int N, gpu_buf *q, gpu_buf *d) {
    (void)g; (void)ff; (void)r0; (void)N; (void)q; (void)d;
}
void gpu_moe_combine(gpu_buf *d, int E, gpu_buf *s, gpu_buf *w, int n, int nu, gpu_buf *o) {
    (void)d; (void)E; (void)s; (void)w; (void)n; (void)nu; (void)o;
}
void gpu_set_auto_barrier(int on) { (void)on; }
void gpu_barrier(void) {}
int gpu_type_ok(uint32_t t) { (void)t; return 0; }
