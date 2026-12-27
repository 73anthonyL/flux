// The same algorithm as quantized.metal, for NVIDIA GPUs. Read quantized.py first.
//
// Each warp computes ROWS rows of the result for TOKENS tokens. A lane takes one word, 8 columns, at
// a time, so a warp reads 128 neighbouring bytes of each row at once.
//
// On a T4 a conversion from integer to float takes four times as long as an addition. Here the 4 bits
// go straight into the mantissa of a float instead. The bits of 2^23 + n are those of 2^23, or n, for
// every n below 2^23. So a mask, an "or" and a subtraction give n. If the number starts at bit 4i of
// the word, n is 16^i times too large, so the tokens' values are divided by that beforehand, once for
// all rows. Bits 20 to 31 do not fit below 2^23 and are shifted by 12 first.
//
// Compiled with -DGROUPS -DROWS.

#include "kernels.cuh"

constexpr int COLUMNS = 8;  // per word
constexpr int LINE = 4;     // words that share an offset and a scale

__device__ __forceinline__ float number(unsigned word, int i) {
  const unsigned bits = i < 5 ? word & (15u << (4 * i)) : (word >> 12) & (15u << (4 * i - 12));
  return __uint_as_float(bits | 0x4b000000u) - 8388608.0f;
}

__device__ __forceinline__ float divided(float x, int i) {
  return x * (1.0f / (1u << (i < 5 ? 4 * i : 4 * i - 12)));
}

template <int TOKENS>
__global__ void four_bit_product(
    const unsigned* __restrict__ words,   // [rows, columns / 8]
    const Halves<2>* __restrict__ lines,  // [rows, columns / 32], offset and scale
    const __half* __restrict__ x,         // [tiles * TOKENS, columns]
    __half* __restrict__ out,             // [tiles * TOKENS, rows]
    int columns, int rows, int blocks_per_tile) {
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int first_token = blockIdx.x / blocks_per_tile * TOKENS;
  const int first_row = (blockIdx.x % blocks_per_tile * GROUPS + warp) * ROWS;
  const int width = columns / COLUMNS;

  float sum[TOKENS][ROWS];
  #pragma unroll
  for (int t = 0; t < TOKENS; t++) {
    #pragma unroll
    for (int r = 0; r < ROWS; r++) sum[t][r] = 0;
  }

  for (int word = lane; word < width; word += 32) {
    // Start all loads before the first result is needed.
    unsigned packed[ROWS];
    Halves<2> line[ROWS];
    #pragma unroll
    for (int r = 0; r < ROWS; r++) {
      const int row = first_row + r < rows ? first_row + r : rows - 1;
      packed[r] = words[(long long)row * width + word];
      line[r] = lines[(long long)row * (width / LINE) + word / LINE];
    }
    float value[TOKENS][COLUMNS];
    float total[TOKENS];
    #pragma unroll
    for (int t = 0; t < TOKENS; t++) {
      const __half* from = x + (long long)(first_token + t) * columns + word * COLUMNS;
      const Halves<COLUMNS> h = *(const Halves<COLUMNS>*)from;
      total[t] = 0;
      #pragma unroll
      for (int i = 0; i < COLUMNS; i++) {
        const float v = __half2float(h.at[i]);
        total[t] += v;
        value[t][i] = divided(v, i);
      }
    }
    #pragma unroll
    for (int r = 0; r < ROWS; r++) {
      float product[TOKENS];
      #pragma unroll
      for (int t = 0; t < TOKENS; t++) product[t] = 0;
      #pragma unroll
      for (int i = 0; i < COLUMNS; i++) {
        const float n = number(packed[r], i);
        #pragma unroll
        for (int t = 0; t < TOKENS; t++) product[t] += value[t][i] * n;
      }
      const float offset = __half2float(line[r].at[0]);
      const float scale = __half2float(line[r].at[1]);
      #pragma unroll
      for (int t = 0; t < TOKENS; t++) sum[t][r] += scale * product[t] + offset * total[t];
    }
  }

  #pragma unroll
  for (int t = 0; t < TOKENS; t++) {
    #pragma unroll
    for (int r = 0; r < ROWS; r++) {
      const float all = warp_sum(sum[t][r]);
      if (lane == 0 && first_row + r < rows) {
        out[(long long)(first_token + t) * rows + first_row + r] = __float2half(all);
      }
    }
  }
}

constexpr int RUN = 32;  // words per thread

__global__ void restore(const unsigned* __restrict__ words, const Halves<2>* __restrict__ lines,
                        __half* __restrict__ out, int count) {
  const int threads = GROUPS * 32;
  int word = blockIdx.x * threads * RUN + threadIdx.x;
  for (int k = 0; k < RUN && word < count; k++, word += threads) {
    const unsigned packed = words[word];
    const Halves<2> line = lines[word / LINE];
    const float offset = __half2float(line.at[0]);
    const float scale = __half2float(line.at[1]);
    Halves<COLUMNS> whole;
    #pragma unroll
    for (int i = 0; i < COLUMNS; i++) {
      // Divided after the subtraction, which has no rounding either.
      whole.at[i] = __float2half(offset + scale * divided(number(packed, i), i));
    }
    *(Halves<COLUMNS>*)(out + (long long)word * COLUMNS) = whole;
  }
}

#ifdef LAUNCH
extern "C" int launch_product(const void* words, const void* lines, const void* x, void* out,
                              int columns, int rows, int tiles, int tokens, void* stream) {
  const int across = (rows + GROUPS * ROWS - 1) / (GROUPS * ROWS);
#define PRODUCT(TOKENS)                                                                      \
  LAUNCH(four_bit_product<TOKENS>, across * tiles, (const unsigned*)words,                   \
         (const Halves<2>*)lines, (const __half*)x, (__half*)out, columns, rows, across)
  if (tokens == 8) PRODUCT(8);
  if (tokens == 4) PRODUCT(4);
  if (tokens == 2) PRODUCT(2);
  if (tokens == 1) PRODUCT(1);
  return cudaGetLastError();
}

extern "C" int launch_restore(const void* words, const void* lines, void* out, int count,
                              void* stream) {
  const int each = GROUPS * 32 * RUN;
  LAUNCH(restore, (count + each - 1) / each, (const unsigned*)words, (const Halves<2>*)lines,
         (__half*)out, count);
  return cudaGetLastError();
}
#endif
