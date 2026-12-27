// Products with 4-bit weights, see quantized.py.
//
// One threadgroup computes 8 rows of the result for TOKENS tokens. Each of its two SIMD groups does
// 4 rows, and each lane takes 16 columns at a time. It reads their weights once and uses them for
// every token. Bits are masked and not shifted, so the tokens' values are divided by 1, 16, 256 and
// 4096 beforehand. That trick is from MLX (MIT licence), which has a kernel for one token.
//
// TOKENS is filled in when this is compiled.

#include <metal_stdlib>
using namespace metal;

constant int TOKENS = $TOKENS;
constant int ROWS = 4;      // per SIMD group
constant int COLUMNS = 16;  // per lane and round
constant int GROUP = 32;

kernel void four_bit_product(
    device const ushort4* words [[buffer(0)]],  // [rows, columns / 16], 4 numbers in each ushort
    device const half2* lines [[buffer(1)]],    // [rows, columns / GROUP], offset and scale
    device const half4* x [[buffer(2)]],        // [tokens, columns / 4]
    device half* out [[buffer(3)]],             // [tokens, rows]
    constant long& columns [[buffer(4)]],
    constant long& rows [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const int first_row = (group.x * 2 + simd) * ROWS;
  const int first_token = group.y * TOKENS;
  const int steps = columns / COLUMNS;
  const int here = min(ROWS, int(rows) - first_row);  // the last rows may not fill a group
  float sum[TOKENS][ROWS];
  for (int t = 0; t < TOKENS; t++)
    for (int r = 0; r < ROWS; r++) sum[t][r] = 0;

  for (int step = lane; step < steps; step += 32) {
    // By column of the 4 x 4 numbers: value[t][i] goes with bits 4i to 4i + 3 of the four ushorts.
    float4x4 value[TOKENS];
    float total[TOKENS];
    for (int t = 0; t < TOKENS; t++) {
      device const half4* from = x + long(first_token + t) * (columns / 4) + step * 4;
      float4x4 v = float4x4(float4(from[0]), float4(from[1]), float4(from[2]), float4(from[3]));
      total[t] = dot(v[0] + v[1] + v[2] + v[3], float4(1));
      v = transpose(v);
      value[t] = float4x4(v[0], v[1] / 16, v[2] / 256, v[3] / 4096);
    }
    for (int r = 0; r < here; r++) {
      const long row = first_row + r;
      const ushort4 packed = words[row * steps + step];
      const float2 line = float2(lines[row * (columns / GROUP) + step / (GROUP / COLUMNS)]);
      const float4 a = float4(packed & 0x000f);
      const float4 b = float4(packed & 0x00f0);
      const float4 c = float4(packed & 0x0f00);
      const float4 d = float4(packed & 0xf000);
      for (int t = 0; t < TOKENS; t++) {
        const float product = dot(value[t][0], a) + dot(value[t][1], b) + dot(value[t][2], c) +
                              dot(value[t][3], d);
        sum[t][r] += line.y * product + line.x * total[t];
      }
    }
  }
  for (int t = 0; t < TOKENS; t++) {
    for (int r = 0; r < here; r++) {
      const float all = simd_sum(sum[t][r]);
      if (lane == 0) out[(first_token + t) * rows + first_row + r] = half(all);
    }
  }
}

kernel void restore(
    device const uint* words [[buffer(0)]],
    device const half2* lines [[buffer(1)]],
    device half4* out [[buffer(2)]],
    uint word [[thread_position_in_grid]]) {
  const half2 line = lines[word / 4];
  const uint packed = words[word];
  out[word * 2] = line.x + line.y * half4((uint4(packed) >> uint4(0, 4, 8, 12)) & 15);
  out[word * 2 + 1] = line.x + line.y * half4((uint4(packed) >> uint4(16, 20, 24, 28)) & 15);
}
