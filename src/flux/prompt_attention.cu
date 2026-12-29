// Attention for parts of prompts: many tokens in a row that look back at the same history.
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
//   its scattered pages into shared memory, for all of its warps, so that the 32 words of each small
//   matrix follow each other.
//
// Shared memory has 32 banks, and lanes that want different words of the same bank take turns. So the
// lanes that copy at the same time write next to each other as well. And every thread starts all of
// its loads before it waits for the first. Without these two, a tile took more than twice as long.
//
// One launch computes the chunks of all prompts in a step. A short one behind a long history makes few
// blocks, which then run beside those of the others.
//
// Each warp has ROWS queries of one head. The softmax is computed online, as in paged_attention.metal.
//
// Compiled with -DDIM.

#define GROUPS 4  // for kernels.cuh, but the blocks here have WARPS warps
#include "kernels.cuh"

constexpr int TILE = 32;         // tokens of the history that are in shared memory at once
constexpr int PARTS = TILE / 8;  // small matrices along them
constexpr int SLICES = DIM / 8;  // and along the channels

template <int R, int W>
struct Shape {
  static constexpr int ROWS = R, WARPS = W;
};

__device__ __forceinline__ float quad_max(float x) {
  x = fmaxf(x, __shfl_xor_sync(ALL, x, 1));
  return fmaxf(x, __shfl_xor_sync(ALL, x, 2));
}

__device__ __forceinline__ float quad_sum(float x) {
  x += __shfl_xor_sync(ALL, x, 1);
  return x + __shfl_xor_sync(ALL, x, 2);
}

// Two tokens have two channels in each word. These have the two tokens of one channel.
__device__ __forceinline__ unsigned firsts(unsigned a, unsigned b) { return a & 0xffff | b << 16; }
__device__ __forceinline__ unsigned seconds(unsigned a, unsigned b) { return a >> 16 | b & ~0xffff; }

// Compilers may put a structure that is copied as a whole into memory, but not single words.
__device__ __forceinline__ void copy(unsigned (&to)[4], const uint4* from) {
  to[0] = from->x, to[1] = from->y, to[2] = from->z, to[3] = from->w;
}

__device__ __forceinline__ int smaller(int a, int b) { return a < b ? a : b; }

struct Chunk {
  const int* table;  // the blocks of its history, up to its last token
  int row;           // of its first token in q and out
  int tokens;
  int start;         // position of the first token
  int first_block;   // of those that compute it
};

constexpr int MOST_CHUNKS = 64;  // the arguments of a kernel must not exceed 4 KB
struct Chunks {
  int count;
  Chunk at[MOST_CHUNKS];
};

template <class Shape>
__global__ void attend(
    const __half* __restrict__ q,       // [tokens, kv_heads, queries, DIM]
    const __half* __restrict__ keys,    // [slots, kv_heads, DIM]
    const __half* __restrict__ values,  // [slots, kv_heads, DIM]
    __half* __restrict__ out,           // [tokens, kv_heads, queries, DIM]
    const Chunks chunks, int kv_heads, int queries, int block_size) {
  __shared__ uint4 some_keys[SLICES][PARTS][8];       // [token], for 4 lanes each
  __shared__ uint4 some_values[SLICES][PARTS][4][2];  // [pair of tokens][half of the channels]
  constexpr int ROWS = Shape::ROWS, WARPS = Shape::WARPS;
  constexpr int STACKS = ROWS / 16;  // small matrices along the queries of a warp
  constexpr int THREADS_PER_BLOCK = WARPS * 32;
  constexpr int KEY_LOADS = (TILE * SLICES + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
  constexpr int VALUE_LOADS = (TILE / 2 * SLICES + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
  const int lane = threadIdx.x % 32;
  const int quad = lane / 4;       // a row of the left input, or a column of the right one
  const int column = lane % 4 * 2;

  int c = chunks.count - 1;
  while (blockIdx.x < chunks.at[c].first_block) c--;
  const Chunk& chunk = chunks.at[c];
  const int* const table = chunk.table;
  const int tokens = chunk.tokens, start = chunk.start, block = blockIdx.x - chunk.first_block;

  // The warps of a block share a KV head and, as far as possible, their tokens.
  const int groups = (tokens + ROWS - 1) / ROWS;
  const int warps = groups * queries;
  const int blocks_per_head = (warps + WARPS - 1) / WARPS;
  const int head = block / blocks_per_head;
  const int first_warp = block % blocks_per_head * WARPS;
  const int warp = smaller(first_warp + threadIdx.x / 32, warps - 1);
  const int last_group = smaller(first_warp + WARPS - 1, warps - 1) / queries;
  const int context = start + smaller(tokens, (last_group + 1) * ROWS);

  int row[2 * STACKS];  // a lane has parts of two queries of 16
  long long place[2 * STACKS];
  Halves<2> query[SLICES][2 * STACKS];
  float peak[2 * STACKS], total[2 * STACKS], sum[SLICES][STACKS][4];
  #pragma unroll
  for (int r = 0; r < 2 * STACKS; r++) {
    // Rows past the end repeat the last token.
    row[r] = smaller(warp / queries * ROWS + quad + 8 * r, tokens - 1);
    const long long heads = (long long)(chunk.row + row[r]) * kv_heads + head;
    place[r] = (heads * queries + warp % queries) * DIM + column;
    peak[r] = -INFINITY;
    total[r] = 0;
    #pragma unroll
    for (int s = 0; s < SLICES; s++) {
      query[s][r] = *(const Halves<2>*)(q + place[r] + s * 8);
      sum[s][r / 2][r % 2 * 2] = sum[s][r / 2][r % 2 * 2 + 1] = 0;
    }
  }

  const float scale = 1.0f / sqrtf((float)DIM);
  unsigned key[KEY_LOADS][4], value[VALUE_LOADS][2][4];
  const auto place_of = [&](int token) {  // tokens past the end repeat the last one
    const int at = smaller(token, context - 1);
    const long long slot = (long long)table[at / block_size] * block_size + at % block_size;
    return (slot * kv_heads + head) * DIM;
  };
  const auto fetch = [&](int first) {
    #pragma unroll
    for (int n = 0; n < KEY_LOADS; n++) {
      const int i = n * THREADS_PER_BLOCK + threadIdx.x;
      const int slice = i / TILE % SLICES;
      copy(key[n], (const uint4*)(keys + place_of(first + i % TILE) + slice * 8));
    }
    #pragma unroll
    for (int n = 0; n < VALUE_LOADS; n++) {
      const int i = n * THREADS_PER_BLOCK + threadIdx.x;
      const int slice = i / (TILE / 2) % SLICES;
      #pragma unroll
      for (int t = 0; t < 2; t++) {
        const int token = first + i % (TILE / 2) * 2 + t;
        copy(value[n][t], (const uint4*)(values + place_of(token) + slice * 8));
      }
    }
  };

  fetch(0);
  for (int first = 0; first < context; first += TILE) {
    __syncthreads();  // until nobody needs the tile before
    #pragma unroll
    for (int n = 0; n < KEY_LOADS; n++) {
      const int i = n * THREADS_PER_BLOCK + threadIdx.x;
      const int token = i % TILE;
      const unsigned(&k)[4] = key[n];
      if (i < TILE * SLICES) some_keys[i / TILE][token / 8][token % 8] = {k[0], k[1], k[2], k[3]};
    }
    #pragma unroll
    for (int n = 0; n < VALUE_LOADS; n++) {
      const int i = n * THREADS_PER_BLOCK + threadIdx.x;
      const int pair = i % (TILE / 2);
      if (i < TILE / 2 * SLICES) {
        uint4* const pairs = some_values[i / (TILE / 2)][pair / 4][pair % 4];
        #pragma unroll
        for (int h = 0; h < 2; h++) {
          const unsigned a = value[n][0][2 * h], b = value[n][1][2 * h];
          const unsigned c = value[n][0][2 * h + 1], d = value[n][1][2 * h + 1];
          pairs[h] = {firsts(a, b), seconds(a, b), firsts(c, d), seconds(c, d)};
        }
      }
    }
    fetch(first + TILE);
    __syncthreads();

    float score[PARTS][STACKS][4];
    #pragma unroll
    for (int p = 0; p < PARTS; p++) {
      #pragma unroll
      for (int i = 0; i < 4 * STACKS; i++) score[p][i / 4][i % 4] = 0;
    }
    #pragma unroll
    for (int s = 0; s < SLICES; s++) {
      #pragma unroll
      for (int p = 0; p < PARTS; p++) {
        const Halves<2> right = ((const Halves<2>*)some_keys[s][p])[lane];
        #pragma unroll
        for (int k = 0; k < STACKS; k++) {
          multiply_add(score[p][k], query[s][2 * k], query[s][2 * k + 1], right);
        }
      }
    }

    Halves<2> weight[PARTS][2 * STACKS];
    #pragma unroll
    for (int r = 0; r < 2 * STACKS; r++) {
      float highest = -INFINITY;
      #pragma unroll
      for (int p = 0; p < PARTS; p++) {
        #pragma unroll
        for (int i = 0; i < 2; i++) {
          // Nobody sees the tokens after its own.
          const bool visible = first + p * 8 + column + i <= start + row[r];
          float& x = score[p][r / 2][r % 2 * 2 + i];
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
          const float x = score[p][r / 2][r % 2 * 2 + i];
          weight[p][r].at[i] = __float2half(expf(x - new_peak));
          added += __half2float(weight[p][r].at[i]);
        }
      }
      total[r] = total[r] * keep + quad_sum(added);
      if (new_peak != peak[r]) {
        #pragma unroll
        for (int s = 0; s < SLICES; s++) {
          sum[s][r / 2][r % 2 * 2] *= keep;
          sum[s][r / 2][r % 2 * 2 + 1] *= keep;
        }
      }
      peak[r] = new_peak;
    }
    #pragma unroll
    for (int s = 0; s < SLICES; s++) {
      #pragma unroll
      for (int p = 0; p < PARTS; p++) {
        const Halves<2> right = ((const Halves<2>*)some_values[s][p][lane % 4])[quad];
        #pragma unroll
        for (int k = 0; k < STACKS; k++) {
          multiply_add(sum[s][k], weight[p][2 * k], weight[p][2 * k + 1], right);
        }
      }
    }
  }

  #pragma unroll
  for (int r = 0; r < 2 * STACKS; r++) {
    #pragma unroll
    for (int s = 0; s < SLICES; s++) {
      Halves<2> result;
      result.at[0] = __float2half(sum[s][r / 2][r % 2 * 2] / total[r]);
      result.at[1] = __float2half(sum[s][r / 2][r % 2 * 2 + 1] / total[r]);
      *(Halves<2>*)(out + place[r] + s * 8) = result;
    }
  }
}

#ifdef LAUNCH
extern "C" int launch_attend(const void* q, const void* keys, const void* values, void* out,
                             const Chunk* chunk, int count, int kv_heads, int queries,
                             int block_size, int rows, int warps, void* stream) {
  Chunks chunks;
  chunks.count = count;
  int blocks = 0;
  for (int c = 0; c < count; c++) {
    chunks.at[c] = chunk[c];
    chunks.at[c].first_block = blocks;
    const int groups = (chunk[c].tokens + rows - 1) / rows;
    blocks += (groups * queries + warps - 1) / warps * kv_heads;
  }
#define ATTEND(shape)                                                                    \
  LAUNCH_ON(shape::WARPS * 32, attend<shape>, blocks, (const __half*)q, (const __half*)keys, \
            (const __half*)values, (__half*)out, chunks, kv_heads, queries, block_size)
  using Large = Shape<32, 8>;
  using Medium = Shape<16, 8>;
  using Small = Shape<16, 4>;
  if (rows == 32) {
    ATTEND(Large);
  } else if (warps == 8) {
    ATTEND(Medium);
  } else {
    ATTEND(Small);
  }
  return cudaGetLastError();
}
#endif
