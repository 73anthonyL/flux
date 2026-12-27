// What the CUDA kernels share. They take raw pointers and are loaded through ctypes, so they need nvcc
// but none of PyTorch's C++ headers. A thread block has GROUPS warps.

#pragma once

#ifndef FLUX_EMULATE
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#define LAUNCH(kernel, blocks, ...) \
  kernel<<<blocks, GROUPS * 32, 0, (cudaStream_t)stream>>>(__VA_ARGS__)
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
