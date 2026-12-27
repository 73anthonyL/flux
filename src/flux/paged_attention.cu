// The same algorithm as paged_attention.metal, for NVIDIA GPUs. Read that file's header first.
//
// A thread block is a threadgroup and a warp is a SIMD group. CUDA has no built-in sum or
// maximum across a warp, so those are five rounds of shuffles. They run once per 32 tokens.
//
// This does not use tensor cores, and for decoding it should not need them. For Qwen2.5-1.5B,
// one token of history in one layer is 1024 bytes and 3072 multiply-adds. At a T4's peak rates
// that is 3.2 ns of reading (320 GB/s) and 0.8 ns of float32 arithmetic (8.1 TFLOPS). Converting
// from float16, loads and shuffles take part of that margin. Not yet measured on a T4.
//
// The small loops are unrolled explicitly. Without that, the running sums are arrays indexed at
// run time, which the compiler has to keep in memory and not in registers.
//
// Compiled with -DQUERIES -DDIM -DBLOCK -DGROUPS. It takes raw pointers and is loaded through
// ctypes, so it needs nvcc but none of PyTorch's C++ headers.

#ifndef FLUX_EMULATE
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

constexpr int WIDTH = DIM / 32;  // channels per lane
constexpr unsigned ALL = 0xffffffffu;

// Neighbouring float16 values, read with one load instead of N. The declared alignment is what
// lets the compiler do that. It holds because PyTorch aligns every allocation to at least 64
// bytes and every offset below is a multiple of the size loaded.
template <int N>
struct alignas(2 * (N & -N)) Halves {
  __half at[N];
};

__device__ __forceinline__ float warp_sum(float x) {
  #pragma unroll
  for (int step = 16; step > 0; step /= 2) x += __shfl_xor_sync(ALL, x, step);
  return x;
}

__device__ __forceinline__ float warp_max(float x) {
  #pragma unroll
  for (int step = 16; step > 0; step /= 2) x = fmaxf(x, __shfl_xor_sync(ALL, x, step));
  return x;
}

__global__ void paged_decode_kernel(
    const __half* __restrict__ q,       // [requests, kv_heads, QUERIES, DIM]
    const __half* __restrict__ keys,    // [slots, kv_heads, DIM]
    const __half* __restrict__ values,  // [slots, kv_heads, DIM]
    const int* __restrict__ blocks,     // [requests, table_width]
    const int* __restrict__ lengths,    // [requests]
    __half* __restrict__ out,           // [requests, kv_heads, QUERIES, DIM]
    int table_width, int kv_heads) {
  __shared__ float peaks[GROUPS][QUERIES];
  __shared__ float totals[GROUPS][QUERIES];
  __shared__ float partial[GROUPS][QUERIES * DIM];

  const int group = blockIdx.x;
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int request = group / kv_heads;
  const int head = group % kv_heads;
  const int length = lengths[request];
  const int* table = blocks + (long long)request * table_width;
  const __half* query = q + (long long)group * QUERIES * DIM;

  float sum[QUERIES][WIDTH];
  float peak[QUERIES];
  float total[QUERIES];
  #pragma unroll
  for (int h = 0; h < QUERIES; h++) {
    peak[h] = -INFINITY;
    total[h] = 0;
    #pragma unroll
    for (int c = 0; c < WIDTH; c++) sum[h][c] = 0;
  }

  const float scale = 1.0f / sqrtf((float)DIM);
  for (int first = warp * 32; first < length; first += GROUPS * 32) {
    // Lanes past the end of the history repeat the chunk's first token with zero weight.
    const bool valid = first + lane < length;
    const int mine = valid ? first + lane : first;
    const int slot = table[mine / BLOCK] * BLOCK + mine % BLOCK;
    const __half* key = keys + ((long long)slot * kv_heads + head) * DIM;
    float score[QUERIES];
    #pragma unroll
    for (int h = 0; h < QUERIES; h++) score[h] = 0;
    for (int c = 0; c < DIM; c += 8) {
      const Halves<8> k = *(const Halves<8>*)(key + c);
      #pragma unroll
      for (int h = 0; h < QUERIES; h++) {
        const Halves<8> p = *(const Halves<8>*)(query + h * DIM + c);
        #pragma unroll
        for (int i = 0; i < 8; i++) score[h] += __half2float(p.at[i]) * __half2float(k.at[i]);
      }
    }

    float weight[QUERIES];
    #pragma unroll
    for (int h = 0; h < QUERIES; h++) {
      const float s = valid ? score[h] * scale : -INFINITY;
      const float new_peak = fmaxf(peak[h], warp_max(s));
      const float keep = expf(peak[h] - new_peak);
      weight[h] = expf(s - new_peak);
      peak[h] = new_peak;
      total[h] = total[h] * keep + warp_sum(weight[h]);
      #pragma unroll
      for (int c = 0; c < WIDTH; c++) sum[h][c] *= keep;
    }

    for (int j = 0; j < 32; j++) {
      const long long row = (long long)__shfl_sync(ALL, slot, j) * kv_heads + head;
      const Halves<WIDTH> v = *(const Halves<WIDTH>*)(values + row * DIM + lane * WIDTH);
      #pragma unroll
      for (int h = 0; h < QUERIES; h++) {
        const float w = __shfl_sync(ALL, weight[h], j);
        #pragma unroll
        for (int c = 0; c < WIDTH; c++) sum[h][c] += w * __half2float(v.at[c]);
      }
    }
  }

  #pragma unroll
  for (int h = 0; h < QUERIES; h++) {
    if (lane == 0) {
      peaks[warp][h] = peak[h];
      totals[warp][h] = total[h];
    }
    #pragma unroll
    for (int c = 0; c < WIDTH; c++) partial[warp][h * DIM + lane * WIDTH + c] = sum[h][c];
  }
  __syncthreads();

  // Each thread now merges some of the QUERIES * DIM output channels.
  for (int i = threadIdx.x; i < QUERIES * DIM; i += GROUPS * 32) {
    const int h = i / DIM;
    float highest = -INFINITY;
    for (int g = 0; g < GROUPS; g++) highest = fmaxf(highest, peaks[g][h]);
    float numerator = 0;
    float denominator = 0;
    for (int g = 0; g < GROUPS; g++) {
      const float w = expf(peaks[g][h] - highest);  // 0 for a warp that had no tokens
      numerator += w * partial[g][i];
      denominator += w * totals[g][h];
    }
    out[(long long)group * QUERIES * DIM + i] = __float2half(numerator / denominator);
  }
}

#ifndef FLUX_EMULATE
extern "C" int paged_decode(const void* q, const void* keys, const void* values,
                            const int* blocks, const int* lengths, void* out, int requests,
                            int table_width, int kv_heads, void* stream) {
  paged_decode_kernel<<<requests * kv_heads, GROUPS * 32, 0, (cudaStream_t)stream>>>(
      (const __half*)q, (const __half*)keys, (const __half*)values, blocks, lengths, (__half*)out,
      table_width, kv_heads);
  return cudaGetLastError();
}
#endif
