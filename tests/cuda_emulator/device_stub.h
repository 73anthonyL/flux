// Just enough of the CUDA headers to compile the kernel to PTX with plain clang.
#pragma once
#define FLUX_EMULATE
#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#define __shared__ __attribute__((shared))
#define __forceinline__ inline __attribute__((always_inline))
#define __restrict__ __restrict
#define INFINITY __builtin_inff()
// Nothing is launched here, but kernels that are templates only exist once something names them.
#define LAUNCH_ON(threads, kernel, blocks, ...) (void)&kernel
inline int cudaGetLastError() { return 0; }

struct alignas(16) uint4 { unsigned x, y, z, w; };
struct __half { unsigned short bits; };
__device__ inline float __half2float(__half x) {
  float y;
  asm("cvt.f32.f16 %0, %1;" : "=f"(y) : "h"(x.bits));
  return y;
}
__device__ inline __half __float2half(float x) {
  __half y;
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(y.bits) : "f"(x));
  return y;
}
__device__ inline float __uint_as_float(unsigned bits) { return __builtin_bit_cast(float, bits); }
__device__ inline float fmaxf(float a, float b) { return a > b ? a : b; }
__device__ inline float sqrtf(float x) { return __nvvm_sqrt_rn_f(x); }
__device__ float expf(float x);
__device__ inline int __shfl_sync(unsigned m, int x, int s) {
  return __nvvm_shfl_sync_idx_i32(m, x, s, 31);
}
__device__ inline float __shfl_sync(unsigned m, float x, int s) {
  return __nvvm_shfl_sync_idx_f32(m, x, s, 31);
}
struct ThreadX { __declspec(property(get = get)) int x;
  __device__ static int get() { return __nvvm_read_ptx_sreg_tid_x(); } };
struct BlockX { __declspec(property(get = get)) int x;
  __device__ static int get() { return __nvvm_read_ptx_sreg_ctaid_x(); } };
static __device__ ThreadX threadIdx;
static __device__ BlockX blockIdx;
__device__ inline float __shfl_xor_sync(unsigned m, float x, int bits) {
  return __shfl_sync(m, x, (threadIdx.x % 32) ^ bits);
}
