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
// Two things differ from the Metal version, because a T4 has 40 processors to keep busy and long
// memory latency. A long history is split between several thread blocks, whose partial results a
// second kernel merges. And each warp starts several loads before it waits for the first.
//
// The small loops are unrolled explicitly. Without that, the running sums are arrays indexed at
// run time, which the compiler has to keep in memory and not in registers.
//
// Compiled with -DQUERIES -DDIM -DBLOCK -DGROUPS -DAHEAD. It takes raw pointers and is loaded through
// ctypes, so it needs nvcc but none of PyTorch's C++ headers.

#ifndef FLUX_EMULATE
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#define LAUNCH(kernel, blocks, ...) \
  kernel<<<blocks, GROUPS * 32, 0, (cudaStream_t)stream>>>(__VA_ARGS__)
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

// How much a partial result counts, given the largest score of all. 0 if it covers no tokens.
__device__ __forceinline__ float share(float peak, float highest) {
  return peak > -INFINITY ? expf(peak - highest) : 0.0f;
}

// The result of one split: softmax weights relative to its own largest score.
struct Partial {
  float peak[QUERIES];
  float total[QUERIES];
  float sum[QUERIES * DIM];
};

__global__ void scan_history(
    const __half* __restrict__ q,       // [requests, kv_heads, QUERIES, DIM]
    const __half* __restrict__ keys,    // [slots, kv_heads, DIM]
    const __half* __restrict__ values,  // [slots, kv_heads, DIM]
    const int* __restrict__ blocks,     // [requests, table_width]
    const int* __restrict__ lengths,    // [requests]
    __half* __restrict__ out,           // [requests, kv_heads, QUERIES, DIM]
    Partial* __restrict__ partials,     // [requests, kv_heads, splits], unused for one split
    int table_width, int kv_heads, int splits) {
  __shared__ float peaks[GROUPS][QUERIES];
  __shared__ float totals[GROUPS][QUERIES];
  __shared__ float partial[GROUPS][QUERIES * DIM];

  const int group = blockIdx.x / splits;
  const int split = blockIdx.x % splits;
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
  for (int first = (split * GROUPS + warp) * 32; first < length; first += splits * GROUPS * 32) {
    // Lanes past the end of the history repeat the chunk's first token with zero weight.
    const bool valid = first + lane < length;
    const int mine = valid ? first + lane : first;
    const int slot = table[mine / BLOCK] * BLOCK + mine % BLOCK;
    const __half* key = keys + ((long long)slot * kv_heads + head) * DIM;
    float score[QUERIES];
    #pragma unroll
    for (int h = 0; h < QUERIES; h++) score[h] = 0;
    for (int c = 0; c < DIM; c += 32) {
      Halves<8> k[4];
      #pragma unroll
      for (int a = 0; a < 4; a++) k[a] = *(const Halves<8>*)(key + c + a * 8);
      #pragma unroll
      for (int a = 0; a < 4; a++) {
        #pragma unroll
        for (int h = 0; h < QUERIES; h++) {
          const Halves<8> p = *(const Halves<8>*)(query + h * DIM + c + a * 8);
          #pragma unroll
          for (int i = 0; i < 8; i++) score[h] += __half2float(p.at[i]) * __half2float(k[a].at[i]);
        }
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

    for (int j = 0; j < 32; j += AHEAD) {
      Halves<WIDTH> v[AHEAD];
      #pragma unroll
      for (int a = 0; a < AHEAD; a++) {
        const long long row = (long long)__shfl_sync(ALL, slot, j + a) * kv_heads + head;
        v[a] = *(const Halves<WIDTH>*)(values + row * DIM + lane * WIDTH);
      }
      #pragma unroll
      for (int a = 0; a < AHEAD; a++) {
        #pragma unroll
        for (int h = 0; h < QUERIES; h++) {
          const float w = __shfl_sync(ALL, weight[h], j + a);
          #pragma unroll
          for (int c = 0; c < WIDTH; c++) sum[h][c] += w * __half2float(v[a].at[c]);
        }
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
  Partial* partial_out = partials + blockIdx.x;
  for (int i = threadIdx.x; i < QUERIES * DIM; i += GROUPS * 32) {
    const int h = i / DIM;
    float highest = -INFINITY;
    for (int g = 0; g < GROUPS; g++) highest = fmaxf(highest, peaks[g][h]);
    float numerator = 0;
    float denominator = 0;
    for (int g = 0; g < GROUPS; g++) {
      const float w = share(peaks[g][h], highest);
      numerator += w * partial[g][i];
      denominator += w * totals[g][h];
    }
    if (splits == 1) {
      out[(long long)group * QUERIES * DIM + i] = __float2half(numerator / denominator);
    } else {
      partial_out->sum[i] = numerator;
      if (i % DIM == 0) {
        partial_out->peak[h] = highest;
        partial_out->total[h] = denominator;
      }
    }
  }
}

// One thread block per (request, KV head). The same merge as above, between splits.
__global__ void merge_splits(const Partial* __restrict__ partials, __half* __restrict__ out,
                             int splits) {
  const Partial* mine = partials + (long long)blockIdx.x * splits;
  for (int i = threadIdx.x; i < QUERIES * DIM; i += GROUPS * 32) {
    const int h = i / DIM;
    float highest = -INFINITY;
    for (int s = 0; s < splits; s++) highest = fmaxf(highest, mine[s].peak[h]);
    float numerator = 0;
    float denominator = 0;
    for (int s = 0; s < splits; s++) {
      const float w = share(mine[s].peak[h], highest);
      numerator += w * mine[s].sum[i];
      denominator += w * mine[s].total[h];
    }
    out[(long long)blockIdx.x * QUERIES * DIM + i] = __float2half(numerator / denominator);
  }
}

#ifdef LAUNCH
extern "C" int partial_bytes() { return sizeof(Partial); }

extern "C" int paged_decode(const void* q, const void* keys, const void* values,
                            const int* blocks, const int* lengths, void* out, void* partials,
                            int requests, int table_width, int kv_heads, int splits,
                            void* stream) {
  const int groups = requests * kv_heads;
  LAUNCH(scan_history, groups * splits, (const __half*)q, (const __half*)keys,
         (const __half*)values, blocks, lengths, (__half*)out, (Partial*)partials, table_width,
         kv_heads, splits);
  if (splits > 1) LAUNCH(merge_splits, groups, (const Partial*)partials, (__half*)out, splits);
  return cudaGetLastError();
}
#endif
