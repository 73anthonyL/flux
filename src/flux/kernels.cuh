// What the CUDA kernels share. They take raw pointers and are loaded through ctypes, so they need nvcc
// but none of PyTorch's C++ headers. A thread block has GROUPS warps.

#pragma once

#ifndef FLUX_EMULATE
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#define LAUNCH_ON(threads, kernel, blocks, ...) \
  kernel<<<blocks, threads, 0, (cudaStream_t)stream>>>(__VA_ARGS__)
#endif
#ifdef LAUNCH_ON
#define LAUNCH(kernel, blocks, ...) LAUNCH_ON(GROUPS * 32, kernel, blocks, __VA_ARGS__)
#endif

constexpr unsigned ALL = 0xffffffffu;

// Neighbouring float16 values, read with one load instead of N. The declared alignment is what
// lets the compiler do that. It holds because PyTorch aligns every allocation to at least 64
// bytes and every offset that is used is a multiple of the size loaded.
template <int N>
struct alignas(2 * (N & -N)) Halves {
  __half at[N];
};

__device__ __forceinline__ float warp_sum(float x) {
  #pragma unroll
  for (int step = 16; step > 0; step /= 2) x += __shfl_xor_sync(ALL, x, step);
  return x;
}

// Adds the product of a 16 x 8 matrix `a` and an 8 x 8 matrix `b` to `c`, on the tensor cores. What
// each lane holds of them is explained in prompt_attention.cu.
#ifdef FLUX_ON_CPU
static void multiply_add(float (&c)[4], Halves<2> a0, Halves<2> a1, Halves<2> b);  // emulate.cpp
#else
__device__ __forceinline__ void multiply_add(float (&c)[4], Halves<2> a0, Halves<2> a1,
                                             Halves<2> b) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(*(unsigned*)&a0), "r"(*(unsigned*)&a1), "r"(*(unsigned*)&b));
}
#endif
