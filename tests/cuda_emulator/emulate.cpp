// Runs the real kernel source on the CPU, so its logic can be tested without an NVIDIA GPU.
//
// Every CUDA thread of a block is a fiber: a function that can pause and let the others run.
// They take turns in a fixed order, and pause wherever a GPU thread would have to wait for its
// neighbours. This checks correctness only. It says nothing about speed, and it cannot catch
// mistakes in memory alignment or in how the kernel is launched.

#define _XOPEN_SOURCE 700
#include <ucontext.h>

#include <cmath>
#include <vector>

#define FLUX_EMULATE
#define __global__ static
#define __device__ static
#define __forceinline__ inline
#define __shared__ static  // one block runs at a time, so its threads share statics
#define __restrict__ __restrict

using __half = _Float16;
static float __half2float(__half x) { return x; }
static __half __float2half(float x) { return (__half)x; }

struct Index { int x; };
static Index threadIdx, blockIdx;

constexpr int THREADS = GROUPS * 32;
struct Fiber {
  ucontext_t context;
  std::vector<char> stack = std::vector<char>(256 * 1024);
  long barriers = 0;
  bool done = false;
};
static ucontext_t scheduler;
static std::vector<Fiber> fibers(THREADS);
static long arrivals;

static void pause_fiber() { swapcontext(&fibers[threadIdx.x].context, &scheduler); }

static void __syncthreads() {
  const long goal = ++fibers[threadIdx.x].barriers * THREADS;
  arrivals++;
  while (arrivals < goal) pause_fiber();
}

template <class T>
static T __shfl_sync(unsigned, T x, int source) {
  static T mailbox[GROUPS][32];
  T* box = mailbox[threadIdx.x / 32];
  box[threadIdx.x % 32] = x;
  pause_fiber();  // until every lane has written
  const T result = box[source];
  pause_fiber();  // until every lane has read
  return result;
}
template <class T>
static T __shfl_xor_sync(unsigned mask, T x, int bits) {
  return __shfl_sync(mask, x, (threadIdx.x % 32) ^ bits);
}

#include KERNEL_FILE

static struct {
  const __half *q, *keys, *values;
  const int *blocks, *lengths;
  __half* out;
  int table_width, kv_heads;
} args;

static void run_fiber() {
  paged_decode_kernel(args.q, args.keys, args.values, args.blocks, args.lengths, args.out,
                      args.table_width, args.kv_heads);
  fibers[threadIdx.x].done = true;
}

extern "C" int paged_decode(const void* q, const void* keys, const void* values,
                            const int* blocks, const int* lengths, void* out, int requests,
                            int table_width, int kv_heads, void*) {
  args = {(const __half*)q, (const __half*)keys, (const __half*)values, blocks, lengths,
          (__half*)out,     table_width,         kv_heads};
  for (blockIdx.x = 0; blockIdx.x < requests * kv_heads; blockIdx.x++) {
    arrivals = 0;
    for (Fiber& f : fibers) {
      f.barriers = 0;
      f.done = false;
      getcontext(&f.context);
      f.context.uc_stack.ss_sp = f.stack.data();
      f.context.uc_stack.ss_size = f.stack.size();
      f.context.uc_link = &scheduler;
      makecontext(&f.context, run_fiber, 0);
    }
    for (int running = THREADS; running > 0;) {
      running = 0;
      for (int t = 0; t < THREADS; t++) {
        if (fibers[t].done) continue;
        threadIdx.x = t;
        swapcontext(&scheduler, &fibers[t].context);
        running += !fibers[t].done;
      }
    }
  }
  return 0;
}
