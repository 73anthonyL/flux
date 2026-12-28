// What a layer does between its matrix products, in one pass over the data instead of eight.
//
// PyTorch launches a kernel for every small operation. Each reads its input from the GPU's memory and
// writes its result back, only for the next one to read it again. The arithmetic is next to nothing.
//
// Every number is rounded to float16 exactly where PyTorch 2.11 rounds it, so the results have the
// same bits as with its separate operations, and nothing that was measured about the answers changes.
// Products of two float16 are exact in float32, so it does not matter whether the compiler joins a
// product and a sum. Only the activation divides and needs exp(), and it has just 65,536 possible
// inputs, which `bench/passes.py` compares one by one on a GPU.
//
// Compiled with -DGROUPS.

#include "kernels.cuh"

constexpr int THREADS_PER_BLOCK = GROUPS * 32;
constexpr int PAIRS = 4;  // pairs of channels that a thread rotates at a time
constexpr int COPIED = 8;  // channels of a value that a thread copies at a time

// Rotates queries and keys by the angle of their position, and stores the keys and values where the
// request keeps its history. One thread block per token.
__global__ void rotate_and_store(
    const __half* __restrict__ qk,         // [tokens, qk_stride], first the queries, then the keys
    const __half* __restrict__ v,          // [tokens, v_stride]
    const __half* __restrict__ cos,        // [tokens, dim], both halves are equal
    const __half* __restrict__ sin,        // [tokens, dim], the first half is negative
    const long long* __restrict__ slots,   // [tokens]
    __half* __restrict__ q,                // [tokens, query_heads, dim]
    __half* __restrict__ keys,             // [slots, kv_heads, dim]
    __half* __restrict__ values,           // [slots, kv_heads, dim]
    int query_heads, int kv_heads, int dim, int qk_stride, int v_stride) {
  const long long token = blockIdx.x;
  const int half = dim / 2;
  const int rotations = (query_heads + kv_heads) * (half / PAIRS);
  const int copies = kv_heads * (dim / COPIED);
  const long long stored = slots[token] * kv_heads * dim;

  for (int i = threadIdx.x; i < rotations + copies; i += THREADS_PER_BLOCK) {
    if (i >= rotations) {
      const int at = (i - rotations) * COPIED;
      *(Halves<COPIED>*)(values + stored + at) = *(const Halves<COPIED>*)(v + token * v_stride + at);
      continue;
    }
    const int head = i / (half / PAIRS);
    const int channel = i % (half / PAIRS) * PAIRS;
    const __half* from = qk + token * qk_stride + (long long)head * dim + channel;
    const Halves<PAIRS> a = *(const Halves<PAIRS>*)from;
    const Halves<PAIRS> b = *(const Halves<PAIRS>*)(from + half);
    const Halves<PAIRS> c = *(const Halves<PAIRS>*)(cos + token * dim + channel);
    const Halves<PAIRS> s = *(const Halves<PAIRS>*)(sin + token * dim + channel + half);
    Halves<PAIRS> first, second;
    #pragma unroll
    for (int p = 0; p < PAIRS; p++) {
      const float x = __half2float(a.at[p]);
      const float y = __half2float(b.at[p]);
      const float cosine = __half2float(c.at[p]);
      const float sine = __half2float(s.at[p]);
      first.at[p] = __float2half(__half2float(__float2half(x * cosine)) - y * sine);
      second.at[p] = __float2half(__half2float(__float2half(y * cosine)) + x * sine);
    }
    __half* to = head < query_heads
        ? q + (token * query_heads + head) * dim + channel
        : keys + stored + (long long)(head - query_heads) * dim + channel;
    *(Halves<PAIRS>*)to = first;
    *(Halves<PAIRS>*)(to + half) = second;
  }
}

constexpr int WIDE = 8;  // results that a thread computes at a time

// silu(gate) * up, where silu(x) = x / (1 + exp(-x)).
__global__ void gated(const __half* __restrict__ both,  // [tokens, 2 * width], the gates come first
                      __half* __restrict__ out,         // [tokens, width]
                      int tokens, int width, int rounds) {
  const int across = width / WIDE;
  const long long count = (long long)tokens * across;
  long long i = (long long)blockIdx.x * THREADS_PER_BLOCK * rounds + threadIdx.x;
  for (int round = 0; round < rounds && i < count; round++, i += THREADS_PER_BLOCK) {
    const long long token = i / across;
    const long long column = i % across * WIDE;
    const __half* row = both + token * 2 * width + column;
    const Halves<WIDE> gate = *(const Halves<WIDE>*)row;
    const Halves<WIDE> up = *(const Halves<WIDE>*)(row + width);
    Halves<WIDE> result;
    #pragma unroll
    for (int c = 0; c < WIDE; c++) {
      const float x = __half2float(gate.at[c]);
      const float open = __half2float(__float2half(x / (1.0f + expf(-x))));
      result.at[c] = __float2half(open * __half2float(up.at[c]));
    }
    *(Halves<WIDE>*)(out + token * width + column) = result;
  }
}

#ifdef LAUNCH
extern "C" int launch_rotate_and_store(const void* qk, const void* v, const void* cos,
                                       const void* sin, const void* slots, void* q, void* keys,
                                       void* values, int tokens, int query_heads, int kv_heads,
                                       int dim, int qk_stride, int v_stride, void* stream) {
  LAUNCH(rotate_and_store, tokens, (const __half*)qk, (const __half*)v, (const __half*)cos,
         (const __half*)sin, (const long long*)slots, (__half*)q, (__half*)keys, (__half*)values,
         query_heads, kv_heads, dim, qk_stride, v_stride);
  return cudaGetLastError();
}

extern "C" int launch_gated(const void* both, void* out, int tokens, int width, int rounds,
                            void* stream) {
  const long long each = (long long)THREADS_PER_BLOCK * rounds * WIDE;
  const int blocks = ((long long)tokens * width + each - 1) / each;
  LAUNCH(gated, blocks, (const __half*)both, (__half*)out, tokens, width, rounds);
  return cudaGetLastError();
}
#endif
