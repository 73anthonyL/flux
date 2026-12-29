// Runs the real kernel source on the CPU, so its logic can be tested without an NVIDIA GPU.
//
// Every CUDA thread of a block is a fiber: a function that can pause and let the others run.
// They pause wherever a GPU thread would have to wait for its neighbours, and one warp after the
// other runs as far as it can. This checks correctness only. It says nothing about speed, and it cannot catch
// mistakes in memory alignment or in how the kernel is launched.

#define _XOPEN_SOURCE 700
#undef _FORTIFY_SOURCE  // it takes a jump to another stack for a mistake
#include <setjmp.h>
#include <ucontext.h>

#include <cmath>
#include <cstring>
#include <functional>
#include <vector>

#define FLUX_EMULATE
#define FLUX_ON_CPU
#define __global__ static
#define __device__ static
#define __forceinline__ inline
#define __shared__ static  // one block runs at a time, so its threads share statics
#define __restrict__ __restrict

struct alignas(16) uint4 { unsigned x, y, z, w; };
using __half = _Float16;
static float __half2float(__half x) { return x; }
static __half __float2half(float x) { return (__half)x; }
static float __uint_as_float(unsigned bits) {
  float x;
  std::memcpy(&x, &bits, 4);
  return x;
}

struct Index { int x; };
static Index threadIdx, blockIdx;

constexpr int MOST_THREADS = 256;
static int threads;  // of a block
struct Fiber {
  ucontext_t context;  // to start it
  jmp_buf resume;      // to go on, which is much faster since it skips a system call
  bool started = false;
  std::vector<char> stack = std::vector<char>(256 * 1024);
  long barriers = 0;
  bool waiting = false;  // at a barrier
  bool done = false;
};
static jmp_buf back;
static std::vector<Fiber> fibers(MOST_THREADS);
static long arrivals;

static void pause_fiber() {
  if (!_setjmp(fibers[threadIdx.x].resume)) _longjmp(back, 1);
}

__attribute__((noinline)) static void run_until_pause(Fiber& f) {
  if (_setjmp(back)) return;
  if (f.started) _longjmp(f.resume, 1);
  f.started = true;
  setcontext(&f.context);
}

static void __syncthreads() {
  const long goal = ++fibers[threadIdx.x].barriers * threads;
  arrivals++;
  fibers[threadIdx.x].waiting = true;
  while (arrivals < goal) pause_fiber();
  fibers[threadIdx.x].waiting = false;
}

template <class T>
static T __shfl_sync(unsigned, T x, int source) {
  static T mailbox[MOST_THREADS / 32][32];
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

static std::function<void()> body;
static void run_fiber() {
  body();
  fibers[threadIdx.x].done = true;
  _longjmp(back, 1);
}

static void emulate(int threads_per_block, int blocks, std::function<void()> kernel) {
  threads = threads_per_block;
  body = kernel;
  for (blockIdx.x = 0; blockIdx.x < blocks; blockIdx.x++) {
    arrivals = 0;
    for (Fiber& f : fibers) {
      f.barriers = 0;
      f.started = f.waiting = f.done = false;
      getcontext(&f.context);
      f.context.uc_stack.ss_sp = f.stack.data();
      f.context.uc_stack.ss_size = f.stack.size();
      makecontext(&f.context, run_fiber, 0);
    }
    // Each warp runs as far as it can before the next one starts, so that a kernel which forgets a
    // barrier reads what another warp has not written yet, or has already replaced.
    for (int running = threads; running > 0;) {
      running = 0;
      for (int warp = 0; warp < threads; warp += 32) {
        for (bool busy = true; busy;) {
          busy = false;
          for (int t = warp; t < warp + 32; t++) {
            Fiber& f = fibers[t];
            if (f.done) continue;
            threadIdx.x = t;
            run_until_pause(f);
            busy |= !f.done && !f.waiting;
          }
        }
        for (int t = warp; t < warp + 32; t++) running += !fibers[t].done;
      }
    }
  }
}

#define LAUNCH_ON(threads, kernel, blocks, ...) emulate(threads, blocks, [=] { kernel(__VA_ARGS__); })
static int cudaGetLastError() { return 0; }

#include KERNEL_FILE

// The tensor cores, after the tables in section "Matrix Fragments for mma.m16n8k8" of NVIDIA's
// "Parallel Thread Execution". Lane l has these numbers, where g = l / 4 and t = l % 4 * 2:
//     a0, a1    rows g and g + 8, columns t and t + 1
//     b         column g, rows t and t + 1
//     c         row g, columns t and t + 1, then the same of row g + 8
static void multiply_add(float (&c)[4], Halves<2> a0, Halves<2> a1, Halves<2> b) {
  struct Held { Halves<2> a[2], b; };
  static Held held[MOST_THREADS / 32][32];
  const Held* all = held[threadIdx.x / 32];
  const int lane = threadIdx.x % 32;
  held[threadIdx.x / 32][lane] = {{a0, a1}, b};
  pause_fiber();  // until every lane has written
  for (int i = 0; i < 4; i++) {
    const int column = lane % 4 * 2 + i % 2;
    for (int k = 0; k < 8; k++) {
      const float left = all[lane / 4 * 4 + k / 2].a[i / 2].at[k % 2];
      c[i] += left * (float)all[column * 4 + k / 2].b.at[k % 2];
    }
  }
  pause_fiber();  // until every lane has read
}
