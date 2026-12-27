// Attention for one new token per request, reading the KV history where it lies.
//
// One threadgroup handles one (request, KV head). Its SIMD groups take turns claiming chunks
// of 32 tokens. Within a chunk the 32 lanes split the work two ways:
//
//   scores   One token per lane: the dot products of its key with every query head that
//            shares it. No communication, and one exponential per token and head.
//   sums     A slice of the channels per lane: weight times value over the 32 tokens, with
//            each token's weights broadcast from the lane that computed them.
//
// The history is read once because the softmax is computed online: each SIMD group keeps the
// largest score it has seen and rescales its running sums when a chunk raises it, instead of
// finding the overall maximum first. The groups' partial results merge by the same rule.
//
// QUERIES, DIM, BLOCK, GROUPS are filled in when this is compiled. WIDTH = DIM / 32.

#include <metal_stdlib>
using namespace metal;

constant int QUERIES = $QUERIES;  // query heads per KV head
constant int DIM = $DIM;          // channels per head
constant int BLOCK = $BLOCK;      // tokens per KV block
constant int GROUPS = $GROUPS;    // SIMD groups per threadgroup
constant int WIDTH = DIM / 32;    // channels per lane

kernel void paged_decode(
    device const half* q [[buffer(0)]],       // [requests, kv_heads, QUERIES, DIM]
    device const half* keys [[buffer(1)]],    // [slots, kv_heads, DIM]
    device const half* values [[buffer(2)]],  // [slots, kv_heads, DIM]
    device const int* blocks [[buffer(3)]],   // [requests, table_width]
    device const int* lengths [[buffer(4)]],  // [requests]
    device half* out [[buffer(5)]],           // [requests, kv_heads, QUERIES, DIM]
    constant long& table_width [[buffer(6)]],
    constant long& kv_heads [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint thread_index [[thread_index_in_threadgroup]]) {
  threadgroup float peaks[GROUPS][QUERIES];
  threadgroup float totals[GROUPS][QUERIES];
  threadgroup float partial[GROUPS][QUERIES * DIM];

  const int request = group / kv_heads;
  const int head = group % kv_heads;
  const int length = lengths[request];
  device const int* table = blocks + request * table_width;

  float sum[QUERIES][WIDTH];
  float peak[QUERIES];
  float total[QUERIES];
  device const half4* q_group = (device const half4*)(q + long(group) * QUERIES * DIM);
  for (int h = 0; h < QUERIES; h++) {
    peak[h] = -INFINITY;
    total[h] = 0;
    for (int c = 0; c < WIDTH; c++) sum[h][c] = 0;
  }

  const float scale = rsqrt(float(DIM));
  for (int first = simd * 32; first < length; first += GROUPS * 32) {
    // Lanes past the end of the history repeat the chunk's first token with zero weight.
    const bool valid = first + int(lane) < length;
    const int mine = valid ? first + int(lane) : first;
    const int slot = table[mine / BLOCK] * BLOCK + mine % BLOCK;
    device const half4* key = (device const half4*)(keys + (long(slot) * kv_heads + head) * DIM);
    float score[QUERIES];
    for (int h = 0; h < QUERIES; h++) score[h] = 0;
    for (int c = 0; c < DIM / 4; c++) {
      const float4 k = float4(key[c]);
      for (int h = 0; h < QUERIES; h++) score[h] += dot(float4(q_group[h * (DIM / 4) + c]), k);
    }

    float weight[QUERIES];
    for (int h = 0; h < QUERIES; h++) {
      const float s = valid ? score[h] * scale : -INFINITY;
      const float new_peak = max(peak[h], simd_max(s));
      const float keep = exp(peak[h] - new_peak);
      weight[h] = exp(s - new_peak);
      peak[h] = new_peak;
      total[h] = total[h] * keep + simd_sum(weight[h]);
      for (int c = 0; c < WIDTH; c++) sum[h][c] *= keep;
    }

    for (ushort j = 0; j < 32; j++) {
      const long at = (long(simd_broadcast(slot, j)) * kv_heads + head) * DIM + lane * WIDTH;
      float value[WIDTH];
      for (int c = 0; c < WIDTH; c++) value[c] = values[at + c];
      for (int h = 0; h < QUERIES; h++) {
        const float w = simd_broadcast(weight[h], j);
        for (int c = 0; c < WIDTH; c++) sum[h][c] += w * value[c];
      }
    }
  }

  for (int h = 0; h < QUERIES; h++) {
    if (lane == 0) {
      peaks[simd][h] = peak[h];
      totals[simd][h] = total[h];
    }
    for (int c = 0; c < WIDTH; c++) partial[simd][h * DIM + lane * WIDTH + c] = sum[h][c];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Each thread now merges some of the QUERIES * DIM output channels.
  for (int i = thread_index; i < QUERIES * DIM; i += GROUPS * 32) {
    const int h = i / DIM;
    float highest = -INFINITY;
    for (int g = 0; g < GROUPS; g++) highest = max(highest, peaks[g][h]);
    float numerator = 0;
    float denominator = 0;
    for (int g = 0; g < GROUPS; g++) {
      const float weight = exp(peaks[g][h] - highest);  // 0 for a group that had no tokens
      numerator += weight * partial[g][i];
      denominator += weight * totals[g][h];
    }
    out[long(group) * QUERIES * DIM + i] = half(numerator / denominator);
  }
}
