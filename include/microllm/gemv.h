/* GEMV laboratory: o[rows] = W[rows x cols] . x in several weight formats.
   Portable C references for every format (host tests and the PSP check) and, on the PSP, VFPU kernels.
   Packed formats use 4-row blocks so one lv.q brings the same columns of four rows:
     f16: block (4 rows x 4 cols) = 32 bytes, row j at bytes 8j..8j+7
     i8 : block (4 rows x 4 cols) = 16 bytes, row j at bytes 4j..4j+3
     i4 : block (4 rows x 8 cols) = 16 bytes, byte 4j+i = u[j][k+i] | u[j][k+4+i] << 4, u = q + 8
   Scales are symmetric absmax per (row, group of `group` columns): sc[(R * groups + g) * 4 + j].
   rows % 8 == 0, cols % group == 0, group % 8 == 0; buffers 16-byte aligned. */
#ifndef GEMV_H
#define GEMV_H
#include <stddef.h>
#include <stdint.h>

void gemv_f32_ref(float *o, const float *x, const float *w, int cols, int rows);

size_t gemv_f16_bytes(int cols, int rows);
void gemv_f16_pack(uint16_t *dst, const float *w, int cols, int rows);
void gemv_f16_ref(float *o, const float *x, const uint16_t *p, int cols, int rows);

size_t gemv_i8_bytes(int cols, int rows);
size_t gemv_scale_floats(int cols, int rows, int group);
void gemv_i8_pack(int8_t *dst, float *sc, const float *w, int cols, int rows, int group);
void gemv_i8_ref(float *o, const float *x, const int8_t *p, const float *sc, int cols, int rows, int group);
/* Four input vectors x4[v * cols + k] against one pass over W: o[v * rows + r] (prompt processing). */
void gemm4_i8_ref(float *o, const float *x4, const int8_t *p, const float *sc, int cols, int rows, int group);

size_t gemv_i4_bytes(int cols, int rows);
void gemv_i4_pack(uint8_t *dst, float *sc, const float *w, int cols, int rows, int group);
void gemv_i4_ref(float *o, const float *x, const uint8_t *p, const float *sc, int cols, int rows, int group);

#ifdef __psp__
/* The calling thread needs PSP_THREAD_ATTR_VFPU. */
void gemv_f32_vfpu4(float *o, const float *x, const float *w, int cols, int rows);   /* 0.8.1 kernel */
void gemv_f32_vfpu8(float *o, const float *x, const float *w, int cols, int rows);   /* one x load per 8 rows */
/* Four input vectors against one pass over W (prompt processing, speculative check): o[v * rows + r]. */
void gemm4_f32_vfpu(float *o, const float *x4, const float *w, int cols, int rows);  /* x4[v * cols + k] */
void gemv_f16_vfpu(float *o, const float *x, const uint16_t *p, int cols, int rows);
void gemv_i8_vfpu(float *o, const float *x, const int8_t *p, const float *sc, int cols, int rows, int group);
void gemv_i8x2_vfpu(float *o, const float *x, const int8_t *p, const float *sc, int cols, int rows, int group);   /* group % 8 == 0 */
/* gemm4_i8_ref on the VFPU: each int8 block is converted once for the four vectors. group % 8 == 0. */
void gemm4_i8_vfpu(float *o, const float *x4, const int8_t *p, const float *sc, int cols, int rows, int group);
/* tmp: groups * 4 floats, 16-byte aligned (8 * sum of x per group). */
void gemv_i4_vfpu(float *o, const float *x, const uint8_t *p, const float *sc, int cols, int rows, int group, float *tmp);
float mem_read_cpu(const void *buf, size_t bytes);     /* streaming read, returns a checksum */
float mem_read_vfpu(const void *buf, size_t bytes);
#endif

#endif
