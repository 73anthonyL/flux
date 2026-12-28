// Attention for a part of a prompt: many tokens in a row that look back at the same history.
//
// Here the arithmetic is the limit and not the memory, unlike in paged_attention.cu. For Qwen2.5-1.5B,
// 512 tokens behind 1024 others take 3.2 billion multiply-adds per layer. So this uses the tensor
// cores, which multiply small float16 matrices and are 8 times as fast as the other units on a T4.
//
// One instruction adds the product of a 16 x 8 and an 8 x 8 matrix to a 16 x 8 one. The 32 lanes of a
// warp hold these matrices together, as drawn in NVIDIA's "Parallel Thread Execution", section
// "Matrix Fragments for mma.m16n8k8". Two things follow from the drawings:
//
// - The result lies in the lanes just like the left input. Scores become weights and go into the next
//   product without leaving their registers.
// - The right input is a word of two numbers per lane. A block first copies a tile of the history from
//   its scattered pages into shared memory, so that the 32 words of each small matrix follow each
//   other. That avoids conflicts between lanes, and all warps of the block share it.
//
// Each warp has 16 queries of one head. The softmax is computed online, as in paged_attention.metal.
//
// Compiled with -DDIM -DGROUPS (which has no effect here).

#include "kernels.cuh"

constexpr int TILE = 32;         // tokens of history at a time
constexpr int PARTS = TILE / 8;  // small matrices along the tokens
constexpr int SLICES = DIM / 8;  // and along the channels
constexpr int ROWS = 16;         // queries per warp

__device__ __forceinline__ float quad_max(float x) {
  x = fmaxf(x, __shfl_xor_sync(ALL, x, 1));
  return fmaxf(x, __shfl_xor_sync(ALL, x, 2));
}

__device__ __forceinline__ float quad_sum(float x) {
  x += __shfl_xor_sync(ALL, x, 1);
  return x + __shfl_xor_sync(ALL, x, 2);
}

__device__ __forceinline__ int smaller(int a, int b) { return a < b ? a : b; }

template <int WARPS>
__global__ void attend(
    const __half* __restrict__ q,       // [tokens, kv_heads, queries, DIM]
    const __half* __restrict__ keys,    // [slots, kv_heads, DIM]
    const __half* __restrict__ values,  // [slots, kv_heads, DIM]
    const int* __restrict__ table,      // [blocks]
    __half* __restrict__ out,           // [tokens, kv_heads, queries, DIM]
    int start,                          // position of the first token
    int tokens, int kv_heads, int queries, int block_size) {
  __shared__ Halves<8> some_keys[SLICES][PARTS][8];      // 4 lanes each
  __shared__ Halves<2> some_values[SLICES][PARTS][32];   // 1 lane each
  constexpr int THREADS_PER_BLOCK = WARPS * 32;
  const int lane = threadIdx.x % 32;
  const int quad = lane / 4;       // a row of the left input, or a column of the right one
  const int column = lane % 4 * 2;

  // The warps of a block share a KV head and, as far as possible, their tokens.
  const int groups = (tokens + ROWS - 1) / ROWS;
  const int warps = groups * queries;
  const int blocks_per_head = (warps + WARPS - 1) / WARPS;
  const int head = blockIdx.x / blocks_per_head;
  const int first_warp = blockIdx.x % blocks_per_head * WARPS;
  const int warp = smaller(first_warp + threadIdx.x / 32, warps - 1);
  const int last_group = smaller(first_warp + WARPS - 1, warps - 1) / queries;
  const int context = start + smaller(tokens, (last_group + 1) * ROWS);

  int row[2];  // a lane has parts of two queries
  long long place[2];
  Halves<2> query[SLICES][2];
  float peak[2], total[2], sum[SLICES][4];
  #pragma unroll
  for (int r = 0; r < 2; r++) {
    // Rows past the end repeat the last token.
    row[r] = smaller(warp / queries * ROWS + quad + 8 * r, tokens - 1);
    place[r] = (((long long)row[r] * kv_heads + head) * queries + warp % queries) * DIM + column;
    peak[r] = -INFINITY;
    total[r] = 0;
    #pragma unroll
    for (int s = 0; s < SLICES; s++) {
      query[s][r] = *(const Halves<2>*)(q + place[r] + s * 8);
      sum[s][2 * r] = sum[s][2 * r + 1] = 0;
    }
  }

  const float scale = 1.0f / sqrtf((float)DIM);
  for (int first = 0; first < context; first += TILE) {
    for (int i = threadIdx.x; i < TILE * SLICES; i += THREADS_PER_BLOCK) {
      const int token = i / SLICES;
      const int slice = i % SLICES;
      const int at = smaller(first + token, context - 1);
      const long long slot = (long long)table[at / block_size] * block_size + at % block_size;
      const __half* from = keys + (slot * kv_heads + head) * DIM + slice * 8;
      some_keys[slice][token / 8][token % 8] = *(const Halves<8>*)from;
    }
    for (int i = threadIdx.x; i < TILE / 2 * SLICES; i += THREADS_PER_BLOCK) {
      const int token = i / SLICES * 2;
      const int slice = i % SLICES;
      Halves<8> two[2];
      #pragma unroll
      for (int t = 0; t < 2; t++) {
        const int at = smaller(first + token + t, context - 1);
        const long long slot = (long long)table[at / block_size] * block_size + at % block_size;
        two[t] = *(const Halves<8>*)(values + (slot * kv_heads + head) * DIM + slice * 8);
      }
      #pragma unroll
      for (int c = 0; c < 8; c++) {
        Halves<2> word;
        word.at[0] = two[0].at[c];
        word.at[1] = two[1].at[c];
        some_values[slice][token / 8][c * 4 + token % 8 / 2] = word;
      }
    }
    __syncthreads();

    float score[PARTS][4];
    #pragma unroll
    for (int p = 0; p < PARTS; p++) {
      #pragma unroll
      for (int i = 0; i < 4; i++) score[p][i] = 0;
    }
    #pragma unroll
    for (int s = 0; s < SLICES; s++) {
      #pragma unroll
      for (int p = 0; p < PARTS; p++) {
        multiply_add(score[p], query[s][0], query[s][1], ((const Halves<2>*)some_keys[s][p])[lane]);
      }
    }

    Halves<2> weight[PARTS][2];
    #pragma unroll
    for (int r = 0; r < 2; r++) {
      float highest = -INFINITY;
      #pragma unroll
      for (int p = 0; p < PARTS; p++) {
        #pragma unroll
        for (int i = 0; i < 2; i++) {
          // Nobody sees the tokens after its own.
          const bool visible = first + p * 8 + column + i <= start + row[r];
          float& x = score[p][2 * r + i];
          x = visible ? x * scale : -INFINITY;
          highest = fmaxf(highest, x);
        }
      }
      const float new_peak = fmaxf(peak[r], quad_max(highest));
      const float keep = expf(peak[r] - new_peak);
      float added = 0;
      #pragma unroll
      for (int p = 0; p < PARTS; p++) {
        #pragma unroll
        for (int i = 0; i < 2; i++) {
          weight[p][r].at[i] = __float2half(expf(score[p][2 * r + i] - new_peak));
          added += __half2float(weight[p][r].at[i]);
        }
      }
      total[r] = total[r] * keep + quad_sum(added);
      if (new_peak != peak[r]) {
        #pragma unroll
        for (int s = 0; s < SLICES; s++) {
          sum[s][2 * r] *= keep;
          sum[s][2 * r + 1] *= keep;
        }
      }
      peak[r] = new_peak;
    }
    #pragma unroll
    for (int s = 0; s < SLICES; s++) {
      #pragma unroll
      for (int p = 0; p < PARTS; p++) {
        multiply_add(sum[s], weight[p][0], weight[p][1], some_values[s][p][lane]);
      }
    }
    __syncthreads();  // before the next tile overwrites this one
  }

  #pragma unroll
  for (int r = 0; r < 2; r++) {
    #pragma unroll
    for (int s = 0; s < SLICES; s++) {
      Halves<2> result;
      result.at[0] = __float2half(sum[s][2 * r] / total[r]);
      result.at[1] = __float2half(sum[s][2 * r + 1] / total[r]);
      *(Halves<2>*)(out + place[r] + s * 8) = result;
    }
  }
}

#ifdef LAUNCH
extern "C" int launch_attend(const void* q, const void* keys, const void* values, const void* table,
                             void* out, int start, int tokens, int kv_heads, int queries,
                             int block_size, int warps, void* stream) {
  const int all = (tokens + ROWS - 1) / ROWS * queries;
#define ATTEND(WARPS)                                                                       \
  LAUNCH_ON(WARPS * 32, attend<WARPS>, (all + WARPS - 1) / WARPS * kv_heads,                \
            (const __half*)q, (const __half*)keys, (const __half*)values, (const int*)table, \
            (__half*)out, start, tokens, kv_heads, queries, block_size)
  if (warps == 8) ATTEND(8);
  if (warps == 4) ATTEND(4);
  if (warps == 2) ATTEND(2);
  if (warps == 1) ATTEND(1);
  return cudaGetLastError();
}
#endif
