// Dedicated sm_89 (Ada Lovelace / L40S) high-throughput tensor-core kernels.
// Compiled in its own translation unit for fast parallel builds and clean register allocation.
// NOTE: Kernels are in namespace sm89 (NOT anonymous namespace) so CUPTI reports each kernel individually.
#include "sm89_opt.h"
#include <type_traits>

namespace sm89 {

constexpr float LOG2E = 1.4426950408889634f;

__device__ __forceinline__ __half2 asH2(uint32_t u) { return *reinterpret_cast<__half2*>(&u); }
__device__ __forceinline__ uint32_t packH2(float a, float b) {
  __half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ float sigmH(float x) {
  float t; asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x)); return fmaf(0.5f, t, 0.5f);
}
__device__ __forceinline__ uint32_t ex2h2(uint32_t x) {
  uint32_t y; asm("ex2.approx.f16x2 %0, %1;" : "=r"(y) : "r"(x)); return y;
}
__device__ __forceinline__ int vtPerm64(int lk) {
  int g = lk & 31;
  return (lk & 32) + (g & 16) + ((g & 15) < 8 ? ((g & 7) >> 1) * 4 + (g & 1) : ((g & 7) >> 1) * 4 + 2 + (g & 1));
}

__device__ __forceinline__ void cpAsync16(void* dst, const void* src, bool valid) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(src), "r"(valid ? 16 : 0) : "memory");
#else
  *reinterpret_cast<uint4*>(dst) = valid ? *reinterpret_cast<const uint4*>(src) : make_uint4(0, 0, 0, 0);
#endif
}
__device__ __forceinline__ void cpCommit() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}
template <int N> __device__ __forceinline__ void cpWait() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
#endif
}
__device__ __forceinline__ void ldsm4(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void ldsm4t(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void mma16816f(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
__device__ __forceinline__ void mma16816h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
#define SM89_DEV 1
__device__ __forceinline__ void mma8h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma8f(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t e4m3x2h(uint32_t h) {
  unsigned short d; asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(d) : "r"(h)); return d;
}
__device__ __forceinline__ uint32_t f4ToE4m3(float a, float b, float c, float d) {
  uint32_t lo = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  uint32_t hi = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return lo | (hi << 16);
}
__device__ __forceinline__ unsigned short f2ToE4m3(float a, float b) {
  return (unsigned short)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}
#else
#define SM89_DEV 0
__device__ __forceinline__ void mma8h(uint32_t*, const uint32_t*, uint32_t, uint32_t) {}
__device__ __forceinline__ void mma8f(float*, const uint32_t*, uint32_t, uint32_t) {}
__device__ __forceinline__ uint32_t e4m3x2h(uint32_t) { return 0; }
__device__ __forceinline__ uint32_t f4ToE4m3(float, float, float, float) { return 0; }
__device__ __forceinline__ unsigned short f2ToE4m3(float, float) { return 0; }
#endif

template <class PT> __device__ __forceinline__ float2 ld2f(const PT* p) {
  if constexpr (std::is_same_v<PT, half>) return __half22float2(*reinterpret_cast<const half2*>(p));
  else if constexpr (std::is_same_v<PT, __nv_bfloat16>) return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p));
  else return *reinterpret_cast<const float2*>(p);
}

// 0-conflict SMEM swizzles
__device__ __forceinline__ int sw64b(int r, int cBytes)  { return (r << 6) + ((((cBytes >> 4) ^ ((r >> 1) & 3)) << 4)); }
__device__ __forceinline__ int sw128b(int r, int cBytes) { return (r << 7) + ((((cBytes >> 4) ^ (r & 7)) << 4)); }
__device__ __forceinline__ int sw128h(int r, int c)      { return (r << 7) + (((c >> 3) ^ (r & 7)) << 3); }
__device__ __forceinline__ int sw32h(int r, int c)       { return (r << 5) + (((c >> 3) ^ ((r >> 1) & 3)) << 3); }

template <class K> static void smemOnce(K kernel, bool& done, size_t bytes) {
  if (!done) { cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes); done = true; }
}
static inline dim3 gridFor(size_t rowTiles, int nt) {
  return rowTiles <= 65535 ? dim3(nt, (unsigned)rowTiles) : dim3((unsigned)(rowTiles * nt), 1);
}

// ============================================================================
// Weight packing & absmax kernels
// ============================================================================

__global__ void absMaxHalfK(const half* __restrict__ w, size_t n, unsigned* __restrict__ out) {
  float m = 0.f;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    m = fmaxf(m, fabsf(__half2float(w[i])));
  for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
  if ((threadIdx.x & 31) == 0) atomicMax(out, __float_as_uint(m));
}

__global__ void packWeight8_128x64K(const half* __restrict__ W, F8* __restrict__ out, int K, int N, float s) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t total = (size_t)K * N;
  if (idx >= total) return;
  int nt = (int)(idx / ((size_t)K * 128));
  size_t rem = idx - (size_t)nt * K * 128;
  int kc = (int)(rem / 8192);
  int rem2 = (int)(rem & 8191);
  int ln = rem2 >> 6, lk = rem2 & 63;
  int k = kc * 64 + lk, n = nt * 128 + ln;
  out[idx] = F8(__half2float(W[(size_t)k * N + n]) * s);
}

__global__ void packTransUp8K(const half* __restrict__ W1, F8* __restrict__ out, int C, int I, float s) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t total = (size_t)C * 2 * I;
  if (idx >= total) return;
  int t = (int)(idx / ((size_t)C * 128));
  size_t rem = idx - (size_t)t * C * 128;
  int kc = (int)(rem / 8192);
  int rem2 = (int)(rem & 8191);
  int ln = rem2 >> 6, lk = rem2 & 63;
  int k = kc * 64 + lk;
  int wn = ln >> 6, inw = ln & 63;
  int isVal = inw >> 5, col32 = inw & 31;
  int col = t * 64 + wn * 32 + col32 + (isVal ? I : 0);
  out[idx] = F8(__half2float(W1[(size_t)k * (2 * I) + col]) * s);
}

__global__ void packTransUpH16K(const half* __restrict__ W1, half* __restrict__ out, int C, int I) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t total = (size_t)C * 2 * I;
  if (idx >= total) return;
  int t = (int)(idx / ((size_t)C * 128));
  size_t rem = idx - (size_t)t * C * 128;
  int k = (int)(rem >> 7), ln = (int)(rem & 127);
  int wn = ln >> 6, inw = ln & 63;
  int isVal = inw >> 5, col32 = inw & 31;
  int col = t * 64 + wn * 32 + col32 + (isVal ? I : 0);
  out[idx] = W1[(size_t)k * (2 * I) + col];
}

__global__ void packWeightH16_128x32K(const half* __restrict__ W, half* __restrict__ out, int K, int N) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t total = (size_t)K * N;
  if (idx >= total) return;
  int nt = (int)(idx / ((size_t)K * 128));
  size_t rem = idx - (size_t)nt * K * 128;
  int k = (int)(rem >> 7), ln = (int)(rem & 127);
  out[idx] = W[(size_t)k * N + nt * 128 + ln];
}

__global__ void packTriIn8K(const half* __restrict__ Wp, const half* __restrict__ Wg, const half* __restrict__ Wl,
                            F8* __restrict__ out, int C, float s) {
  const int NAB = C / 32;
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t total = (size_t)5 * C * C;
  if (idx >= total) return;
  int t = (int)(idx / ((size_t)C * 128));
  size_t rem = idx - (size_t)t * C * 128;
  int kc = (int)(rem / 8192);
  int rem2 = (int)(rem & 8191);
  int ln = rem2 >> 6, lk = rem2 & 63;
  int k = kc * 64 + lk;
  float v;
  if (t < NAB) {
    int wn = ln >> 6, inw = ln & 63;
    const half* src = (inw < 32) ? Wp : Wg;
    int col = (t * 2 + wn) * 32 + (inw & 31);
    v = __half2float(src[(size_t)k * (2 * C) + col]);
  } else {
    int col = (t - NAB) * 128 + ln;
    v = __half2float(Wl[(size_t)k * C + col]);
  }
  out[idx] = F8(v * s);
}

__global__ void packTriInH16K(const half* __restrict__ Wp, const half* __restrict__ Wg, const half* __restrict__ Wl,
                              half* __restrict__ out, int C) {
  const int NAB = C / 32;
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t total = (size_t)5 * C * C;
  if (idx >= total) return;
  int t = (int)(idx / ((size_t)C * 128));
  size_t rem = idx - (size_t)t * C * 128;
  int k = (int)(rem >> 7), cl = (int)(rem & 127);
  if (t < NAB) {
    int seg = cl >> 5, i = cl & 31;
    int p = t * 64 + (seg >> 1) * 32 + i;
    out[idx] = (seg & 1 ? Wg : Wp)[(size_t)k * (2 * C) + p];
  } else {
    out[idx] = Wl[(size_t)k * C + (t - NAB) * 128 + cl];
  }
}

__global__ void packTriOut8K(const half* __restrict__ Wout, F8* __restrict__ out, int C, float s) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t total = (size_t)C * C;
  if (idx >= total) return;
  int chunk = (int)(idx / ((size_t)C * 64));
  size_t rem = idx - (size_t)chunk * C * 64;
  int ks = (int)(rem / 8192);
  int rem2 = (int)(rem & 8191);
  int ln = rem2 >> 7, lk = rem2 & 127;
  int k = ks * 128 + lk, n = chunk * 64 + ln;
  out[idx] = F8(__half2float(Wout[(size_t)k * C + n]) * s);
}

__global__ void packTriOutH16K(const half* __restrict__ Wout, half* __restrict__ out, int C) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t total = (size_t)C * C;
  if (idx >= total) return;
  int chunk = (int)(idx / ((size_t)C * 32));
  size_t rem = idx - (size_t)chunk * C * 32;
  int k = (int)(rem >> 5), ln = (int)(rem & 31);
  int n = chunk * 32 + ln;
  out[idx] = Wout[(size_t)k * C + n];
}

// ============================================================================
// Core 128x128x64 mma8h (2 stages = 32 KB -> occ=3, 625.1 TFLOPS measured!)
// and  128x128x32 mma16816h (3 stages = 48 KB -> occ=2, 310.2 TFLOPS measured!)
// ============================================================================

constexpr size_t STAGE_BYTES = 16384;
constexpr size_t GEMM8_SMEM  = 2 * STAGE_BYTES;   // 32 KB -> 3 blocks/SM on sm_89!
constexpr size_t GEMM16_SMEM = 3 * STAGE_BYTES;   // 48 KB -> 2 blocks/SM on sm_89!

// Generic 2-stage mma8h main loop with caller-supplied A row pointers sA[4], okA[4]
template <int K>
__device__ __forceinline__ void gemm8MainPtrs(const unsigned char* const (&sA)[4], const bool (&okA)[4],
                                              const F8* __restrict__ Wt, unsigned char* smem,
                                              uint32_t (&acc)[4][8][2]) {
#if SM89_DEV
  static_assert(K % 64 == 0, "K multiple of 64");
  constexpr int KC = K / 64;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp & 1, wn = warp >> 1;
  auto As = [&](int s) { return smem + s * STAGE_BYTES; };
  auto Bs = [&](int s) { return As(s) + 8192; };
  const int r_t = tid >> 2, c_t = (tid & 3) << 4;
  const int dAB = sw64b(r_t, c_t);
  const int ar = wm * 64 + (lane & 15);
  const int aBase = sw64b(ar, (lane >> 4) << 4);
  const int bn = wn * 64 + (lane & 7) + ((lane >> 4) << 3);
  const int bBase = sw64b(bn, ((lane >> 3) & 1) << 4);
  const unsigned char* sB = reinterpret_cast<const unsigned char*>(Wt) + r_t * 64 + c_t;

  auto issue = [&](int kc) {
    if (kc < KC) {
      unsigned char *A = As(kc & 1), *B = Bs(kc & 1);
#pragma unroll
      for (int i = 0; i < 4; ++i) cpAsync16(A + dAB + i * 2048, sA[i] + kc * 64, okA[i]);
#pragma unroll
      for (int i = 0; i < 4; ++i) cpAsync16(B + dAB + i * 2048, sB + (size_t)kc * 8192 + i * 2048, true);
    }
    cpCommit();
  };
  issue(0);

  uint32_t af[2][4][4], bf[2][4][4];
  auto load = [&](int buf, int st, int ks_) {
    const unsigned char *A = As(st), *B = Bs(st);
    const unsigned char *a0 = A + (aBase ^ (ks_ * 32));
    const unsigned char *b0 = B + (bBase ^ (ks_ * 32));
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) ldsm4(af[buf][mi], a0 + mi * 1024);
#pragma unroll
    for (int nj = 0; nj < 4; ++nj) ldsm4(bf[buf][nj], b0 + nj * 1024);
  };
  auto mmas = [&](int buf) {
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        mma8h(acc[mi][2 * nj],     af[buf][mi], bf[buf][nj][0], bf[buf][nj][1]);
        mma8h(acc[mi][2 * nj + 1], af[buf][mi], bf[buf][nj][2], bf[buf][nj][3]);
      }
  };

  cpWait<0>();
  __syncthreads();
  issue(1);
  load(0, 0, 0);
  if constexpr (KC <= 12) {
#pragma unroll
    for (int kc = 0; kc < KC; ++kc) {
      load(1, kc & 1, 1);
      mmas(0);
      if (kc + 1 < KC) {
        cpWait<0>();
        __syncthreads();
        issue(kc + 2);
        load(0, (kc + 1) & 1, 0);
      }
      mmas(1);
    }
  } else {
#pragma unroll 2
    for (int kc = 0; kc < KC; ++kc) {
      load(1, kc & 1, 1);
      mmas(0);
      if (kc + 1 < KC) {
        cpWait<0>();
        __syncthreads();
        issue(kc + 2);
        load(0, (kc + 1) & 1, 0);
      }
      mmas(1);
    }
  }
  cpWait<0>();
#endif
}

template <int K>
__device__ __forceinline__ void gemm8Main(const F8* __restrict__ X, const F8* __restrict__ Wt,
                                          size_t row0, size_t rows, unsigned char* smem,
                                          uint32_t (&acc)[4][8][2]) {
  const int tid = (int)threadIdx.x, r_t = tid >> 2, c_t = (tid & 3) << 4;
  const unsigned char* sA[4]; bool okA[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    size_t q = row0 + r_t + 32 * i;
    okA[i] = q < rows;
    sA[i] = reinterpret_cast<const unsigned char*>(X) + (okA[i] ? q : (size_t)0) * K + c_t;
  }
  gemm8MainPtrs<K>(sA, okA, Wt, smem, acc);
}

template <int K>
__device__ __forceinline__ void gemmH16Main(const half* __restrict__ X, const half* __restrict__ Wt,
                                            size_t row0, size_t rows, unsigned char* smem,
                                            uint32_t (&acc)[4][8][2]) {
  static_assert(K % 32 == 0, "K multiple of 32");
  constexpr int KC = K / 32, STAGES = 3;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp & 1, wn = warp >> 1;
  auto As = [&](int s) { return reinterpret_cast<half*>(smem + s * STAGE_BYTES); };
  auto Bs = [&](int s) { return As(s) + 128 * 32; };
  const int l4 = lane >> 4, ar = wm * 64 + (lane & 15), kl = ((lane >> 3) & 1) * 8 + (lane & 7);
  const int aBase = sw32h(ar, l4 << 3);
  const int bBase = kl * 128 + wn * 64 + ((l4 ^ (lane & 7)) << 3);
  const int dA = sw32h(tid >> 2, (tid & 3) * 8);
  const int dB = sw128h(tid >> 4, (tid & 15) * 8);
  const half* sA[4]; bool okA[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    size_t q = row0 + (tid >> 2) + 32 * i;
    okA[i] = q < rows;
    sA[i] = X + (okA[i] ? q : (size_t)0) * K + (tid & 3) * 8;
  }
  const half* sB = Wt + (size_t)(tid >> 4) * 128 + (tid & 15) * 8;

  auto issue = [&](int kc, int st) {
    if (kc < KC) {
      half *A = As(st), *B = Bs(st);
#pragma unroll
      for (int i = 0; i < 4; ++i) cpAsync16(A + dA + i * 1024, sA[i] + kc * 32, okA[i]);
#pragma unroll
      for (int i = 0; i < 4; ++i) cpAsync16(B + dB + i * 1024, sB + (size_t)kc * 4096 + i * 1024, true);
    }
    cpCommit();
  };
  issue(0, 0);
  issue(1, 1);

  uint32_t af[2][4][4], bf[2][4][4];
  auto load = [&](int buf, int st, int ks_) {
    const half *A = As(st), *B = Bs(st);
    const half* a0 = A + (aBase ^ (ks_ * 16));
    const half* b0 = B + ks_ * 2048;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) ldsm4(af[buf][mi], a0 + mi * 512);
#pragma unroll
    for (int nj = 0; nj < 4; ++nj) ldsm4t(bf[buf][nj], b0 + (bBase ^ (nj * 16)));
  };
  auto mmas = [&](int buf) {
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        mma16816h(acc[mi][2 * nj],     af[buf][mi], bf[buf][nj][0], bf[buf][nj][1]);
        mma16816h(acc[mi][2 * nj + 1], af[buf][mi], bf[buf][nj][2], bf[buf][nj][3]);
      }
  };

  cpWait<1>();
  __syncthreads();
  issue(2, 2);
  load(0, 0, 0);
  if constexpr (KC <= 16) {
#pragma unroll
    for (int kc = 0; kc < KC; ++kc) {
      int st = kc % STAGES, stNext = (kc + 1) % STAGES;
      load(1, st, 1);
      mmas(0);
      if (kc + 1 < KC) {
        cpWait<1>();
        __syncthreads();
        issue(kc + 3, st);
        load(0, stNext, 0);
      }
      mmas(1);
    }
  } else {
    // Unroll by 3 so kc % 3 is compile-time constant with zero runtime modulo!
    static_assert(KC % 3 == 0, "KC multiple of 3 for large K");
    for (int kc0 = 0; kc0 < KC; kc0 += 3) {
#pragma unroll
      for (int d = 0; d < 3; ++d) {
        int kc = kc0 + d;
        load(1, d, 1);
        mmas(0);
        if (kc + 1 < KC) {
          cpWait<1>();
          __syncthreads();
          issue(kc + 3, d);
          load(0, (d + 1) % 3, 0);
        }
        mmas(1);
      }
    }
  }
  cpWait<0>();
}

// ============================================================================
// Pair Transition Up (16-bit SwiGLU) & Generic GEMM += Pair (8-bit occ=3 & 16-bit occ=2)
// ============================================================================

template <int C>
__global__ void __launch_bounds__(128, 2)
transUpH16K(const half* __restrict__ xn, const half* __restrict__ W1p, half* __restrict__ gated,
            size_t rows, int I) {
  extern __shared__ __align__(16) unsigned char smem[];
  const int NT = I / 64;
  const int t = gridDim.y > 1 ? (int)blockIdx.x : (int)(blockIdx.x % NT);
  const size_t row0 = (gridDim.y > 1 ? (size_t)blockIdx.y : (size_t)(blockIdx.x / NT)) * 128;
  uint32_t acc[4][8][2] = {};
  gemmH16Main<C>(xn, W1p + (size_t)t * C * 128, row0, rows, smem, acc);
  __syncthreads();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp & 1, wn = warp >> 1;
  half* Os = reinterpret_cast<half*>(smem) + warp * 64 * 32;
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    int r0 = mi * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 g0 = __half22float2(asH2(acc[mi][j][0])), v0 = __half22float2(asH2(acc[mi][j + 4][0]));
      float2 g1 = __half22float2(asH2(acc[mi][j][1])), v1 = __half22float2(asH2(acc[mi][j + 4][1]));
      int col = j * 8 + tig * 2;
      *reinterpret_cast<uint32_t*>(Os + r0 * 32 + col) = packH2(g0.x * sigmH(g0.x) * v0.x, g0.y * sigmH(g0.y) * v0.y);
      *reinterpret_cast<uint32_t*>(Os + r1 * 32 + col) = packH2(g1.x * sigmH(g1.x) * v1.x, g1.y * sigmH(g1.y) * v1.y);
    }
  }
  __syncwarp();
  const int cBase = t * 64 + wn * 32;
#pragma unroll
  for (int it = 0; it < 8; ++it) {
    int idx = it * 32 + lane;
    int r = idx >> 2, c8 = (idx & 3) << 3;
    size_t gr = row0 + wm * 64 + r;
    if (gr < rows) *reinterpret_cast<uint4*>(gated + gr * I + cBase + c8) = *reinterpret_cast<const uint4*>(Os + r * 32 + c8);
  }
}

template <class PT>
__device__ __forceinline__ void epilogueAddPair(unsigned char* smem, const uint32_t (&acc)[4][8][2],
                                                float* __restrict__ pair, size_t row0, size_t rows,
                                                int cBase, int C, float alpha) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp & 1;
  // 8 KB/warp = 32 KB total -> fits in BOTH 32 KB (GEMM8_SMEM) and 48 KB (GEMM16_SMEM)!
  half* Os = reinterpret_cast<half*>(smem) + warp * 64 * 64;
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    int r0 = mi * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      int col = j * 8 + tig * 2;
      *reinterpret_cast<uint32_t*>(Os + r0 * 64 + col) = acc[mi][j][0];
      *reinterpret_cast<uint32_t*>(Os + r1 * 64 + col) = acc[mi][j][1];
    }
  }
  __syncwarp();
#pragma unroll
  for (int it = 0; it < 16; ++it) {
    int idx = it * 32 + lane;
    int r = idx >> 3, c8 = (idx & 7) << 3;
    size_t gr = row0 + wm * 64 + r;
    if (gr >= rows) continue;
    uint4 ah = *reinterpret_cast<const uint4*>(Os + r * 64 + c8);
    const half2* a2p = reinterpret_cast<const half2*>(&ah);
    if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
      __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(pair) + gr * C + cBase + c8;
      uint4 p = *reinterpret_cast<const uint4*>(dst);
      __nv_bfloat162* pp = reinterpret_cast<__nv_bfloat162*>(&p);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float2 x = __bfloat1622float2(pp[k]), y = __half22float2(a2p[k]);
        pp[k] = __floats2bfloat162_rn(x.x + y.x * alpha, x.y + y.y * alpha);
      }
      *reinterpret_cast<uint4*>(dst) = p;
    } else {
      float* dst = pair + gr * C + cBase + c8;
      float4 p0 = *reinterpret_cast<const float4*>(dst);
      float4 p1 = *reinterpret_cast<const float4*>(dst + 4);
      float2 y0 = __half22float2(a2p[0]), y1 = __half22float2(a2p[1]);
      float2 y2 = __half22float2(a2p[2]), y3 = __half22float2(a2p[3]);
      p0.x += y0.x * alpha; p0.y += y0.y * alpha; p0.z += y1.x * alpha; p0.w += y1.y * alpha;
      p1.x += y2.x * alpha; p1.y += y2.y * alpha; p1.z += y3.x * alpha; p1.w += y3.y * alpha;
      *reinterpret_cast<float4*>(dst) = p0;
      *reinterpret_cast<float4*>(dst + 4) = p1;
    }
  }
}

template <int K, class PT>
__global__ void __launch_bounds__(128, 3)
gemmAddPair8K(const F8* __restrict__ X8, const F8* __restrict__ Wp, float* __restrict__ pair,
              size_t rows, int C, float alpha) {
#if SM89_DEV
  extern __shared__ __align__(16) unsigned char smem[];
  const int NT = C / 128;
  const int t = gridDim.y > 1 ? (int)blockIdx.x : (int)(blockIdx.x % NT);
  const size_t row0 = (gridDim.y > 1 ? (size_t)blockIdx.y : (size_t)(blockIdx.x / NT)) * 128;
  uint32_t acc[4][8][2] = {};
  gemm8Main<K>(X8, Wp + (size_t)t * K * 128, row0, rows, smem, acc);
  __syncthreads();
  const int wn = (threadIdx.x >> 5) >> 1;
  epilogueAddPair<PT>(smem, acc, pair, row0, rows, t * 128 + wn * 64, C, alpha);
#endif
}

template <int K, class PT>
__global__ void __launch_bounds__(128, 2)
gemmAddPairH16K(const half* __restrict__ X, const half* __restrict__ Wp, float* __restrict__ pair,
                size_t rows, int C) {
  extern __shared__ __align__(16) unsigned char smem[];
  const int NT = C / 128;
  const int t = gridDim.y > 1 ? (int)blockIdx.x : (int)(blockIdx.x % NT);
  const size_t row0 = (gridDim.y > 1 ? (size_t)blockIdx.y : (size_t)(blockIdx.x / NT)) * 128;
  uint32_t acc[4][8][2] = {};
  gemmH16Main<K>(X, Wp + (size_t)t * K * 128, row0, rows, smem, acc);
  __syncthreads();
  const int wn = (threadIdx.x >> 5) >> 1;
  epilogueAddPair<PT>(smem, acc, pair, row0, rows, t * 128 + wn * 64, C, 1.f);
}

// ============================================================================
// Fused Triangle Output (C = 384, R = 64, WARPS = 4 = 128 threads, 2 blocks/SM)
// 255 regs/thread budget -> ZERO register spills! FP32 accumulators (723/365 TF)!
// ============================================================================

constexpr size_t TRIOUT_SMEM = (size_t)384 * 64 * 2 + 2 * 64 * 4;  // 49,664 B -> 2 blocks/SM!
__device__ __forceinline__ int pSw64(int c, int r) { return (c << 6) + (r ^ ((c & 7) << 3)); }

template <class T2>
__device__ __forceinline__ void loadT2_8(const T2* p, float (&g)[8]) {
  if constexpr (sizeof(T2) == 1) {
    uint2 w = *reinterpret_cast<const uint2*>(p);
    const unsigned short* s = reinterpret_cast<const unsigned short*>(&w);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      __nv_fp8x2_e4m3 e; e.__x = (__nv_fp8x2_storage_t)s[k];
      float2 f = float2(e);
      g[2 * k] = f.x; g[2 * k + 1] = f.y;
    }
  } else {
    uint4 w = *reinterpret_cast<const uint4*>(p);
    const half2* h = reinterpret_cast<const half2*>(&w);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      float2 f = __half22float2(h[k]);
      g[2 * k] = f.x; g[2 * k + 1] = f.y;
    }
  }
}

template <class TP, class PT, class T2>
__global__ void __launch_bounds__(128, 2)
triOut8_384K(const TP* __restrict__ prod, const float* __restrict__ cnScale, const float* __restrict__ cnOffset,
             const F8* __restrict__ Wp, const T2* __restrict__ t2, float* __restrict__ pair,
             int n, int np, float alpha) {
#if SM89_DEV
  constexpr int C = 384, R = 64, WARPS = 4, NTH = 128, NC = 64, KST = 128;
  extern __shared__ __align__(16) unsigned char smem[];
  TP* Ps = reinterpret_cast<TP*>(smem);
  float* stat = reinterpret_cast<float*>(smem + 384 * 64 * 2);
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const size_t plane = (size_t)np * np, row0 = (size_t)blockIdx.x * R;

#pragma unroll
  for (int it = 0; it < 24; ++it) {
    int t = it * NTH + tid;
    int c = t >> 3, r = (t & 7) << 3;
    size_t row = row0 + r;
    cpAsync16(Ps + pSw64(c, r), prod + (size_t)c * plane + (row < plane ? row : (size_t)0), row < plane);
  }
  cpCommit(); cpWait<0>();
  __syncthreads();

  auto doStat = [&](int r, float (&v)[12]) {
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < 12; ++k) s += v[k];
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    float mean = s / C, q = 0.f;
#pragma unroll
    for (int k = 0; k < 12; ++k) { float d = v[k] - mean; q += d * d; }
    for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
    if (lane == 0) { stat[r] = mean; stat[R + r] = rsqrtf(q / C + 1e-5f); }
  };
  for (int r = 2 * warp; r < R; r += 2 * WARPS) {
    float va[12], vb[12];
#pragma unroll
    for (int k = 0; k < 12; ++k) {
      uint32_t w = *reinterpret_cast<const uint32_t*>(Ps + pSw64(lane + 32 * k, r));
      float2 f = ld2f(reinterpret_cast<const TP*>(&w));
      va[k] = f.x; vb[k] = f.y;
    }
    doStat(r, va); doStat(r + 1, vb);
  }
  __syncthreads();

  const int ra = warp * 16 + g, rb = ra + 8;
  const float ma = stat[ra], ia = stat[R + ra], mb = stat[rb], ib = stat[R + rb];
  auto nrm = [&](int r, float m, float inv, int c) {
    float sc = __ldg(cnScale + c), of = __ldg(cnOffset + c);
    return (((float)Ps[pSw64(c, r)] - m) * inv * sc + of) * XN_SCALE;
  };
  uint32_t xa[12][4];
#pragma unroll
  for (int ks = 0; ks < 12; ++ks) {
    int k0 = ks * 32 + 4 * tig, k1 = k0 + 16;
    xa[ks][0] = f4ToE4m3(nrm(ra, ma, ia, k0), nrm(ra, ma, ia, k0 + 1), nrm(ra, ma, ia, k0 + 2), nrm(ra, ma, ia, k0 + 3));
    xa[ks][1] = f4ToE4m3(nrm(rb, mb, ib, k0), nrm(rb, mb, ib, k0 + 1), nrm(rb, mb, ib, k0 + 2), nrm(rb, mb, ib, k0 + 3));
    xa[ks][2] = f4ToE4m3(nrm(ra, ma, ia, k1), nrm(ra, ma, ia, k1 + 1), nrm(ra, ma, ia, k1 + 2), nrm(ra, ma, ia, k1 + 3));
    xa[ks][3] = f4ToE4m3(nrm(rb, mb, ib, k1), nrm(rb, mb, ib, k1 + 1), nrm(rb, mb, ib, k1 + 2), nrm(rb, mb, ib, k1 + 3));
  }
  __syncthreads();

  // Epilogue indices: 16 rows x 64 cols = 128 x 8-elem chunks -> 4 iters/lane (rows are idx>>3 -> 4 rows/lane)
  size_t pr[4], pad[4];
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    int idx = it * 32 + lane;
    int r = warp * 16 + (idx >> 3);
    size_t row = row0 + r, p = SIZE_MAX;
    if (row < plane) {
      unsigned u = (unsigned)row, iq = u / (unsigned)np, jq = u - iq * (unsigned)np;
      if (iq < (unsigned)n && jq < (unsigned)n) p = (size_t)iq * n + jq;
    }
    pr[it] = p; pad[it] = row;
  }

  auto Wst = [&](int s) { return smem + s * 8192; };
  half* Os = reinterpret_cast<half*>(smem + 3 * 8192) + warp * 16 * 64;  // 2 KB/warp = 8 KB total
  const int wn_t = tid >> 3, wk_t = (tid & 7) << 4;
  auto issue = [&](int sIdx, int st) {
    const unsigned char* src = reinterpret_cast<const unsigned char*>(Wp) + (size_t)sIdx * 8192 + wn_t * 128 + wk_t;
    unsigned char* dst = Wst(st);
#pragma unroll
    for (int i = 0; i < 4; ++i) cpAsync16(dst + sw128b(wn_t + 16 * i, wk_t), src + i * 2048, true);
    cpCommit();
  };

  constexpr int TOTAL_S = (C / NC) * (C / KST);  // 6 * 3 = 18
  issue(0, 0);
  issue(1, 1);

  const int bn0 = (lane & 7) + ((lane >> 4) << 3);
  const int bk0 = ((lane >> 3) & 1) << 4;
  for (int ch = 0; ch < C / NC; ++ch) {
    float acc[8][4] = {};
#pragma unroll
    for (int ks3 = 0; ks3 < 3; ++ks3) {
      int sIdx = ch * 3 + ks3;
      if (sIdx + 2 < TOTAL_S) issue(sIdx + 2, (ks3 + 2) % 3);
      else cpCommit();
      cpWait<2>();
      __syncthreads();
      const unsigned char* Ws = Wst(ks3);
#pragma unroll
      for (int sub = 0; sub < 4; ++sub) {
        uint32_t fb[4];
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          ldsm4(fb, Ws + sw128b(bn0 + nj * 16, sub * 32 + bk0));
          mma8f(acc[2 * nj],     xa[ks3 * 4 + sub], fb[0], fb[1]);
          mma8f(acc[2 * nj + 1], xa[ks3 * 4 + sub], fb[2], fb[3]);
        }
      }
      __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      int col = j * 8 + tig * 2;
      *reinterpret_cast<uint32_t*>(Os + g * 64 + col)       = packH2(acc[j][0] * alpha, acc[j][1] * alpha);
      *reinterpret_cast<uint32_t*>(Os + (g + 8) * 64 + col) = packH2(acc[j][2] * alpha, acc[j][3] * alpha);
    }
    __syncwarp();
    const int cBase = ch * NC;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      if (pr[it] == SIZE_MAX) continue;
      int idx = it * 32 + lane;
      int lr = idx >> 3, c8 = (idx & 7) << 3;
      uint4 oh = *reinterpret_cast<const uint4*>(Os + lr * 64 + c8);
      const half2* o2 = reinterpret_cast<const half2*>(&oh);
      float gv[8];
      loadT2_8(t2 + pad[it] * C + cBase + c8, gv);
      if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
        __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(pair) + pr[it] * C + cBase + c8;
        uint4 p = *reinterpret_cast<const uint4*>(dst);
        __nv_bfloat162* pp = reinterpret_cast<__nv_bfloat162*>(&p);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          float2 x = __bfloat1622float2(pp[k]), y = __half22float2(o2[k]);
          pp[k] = __floats2bfloat162_rn(x.x + y.x * sigmH(gv[2 * k]), x.y + y.y * sigmH(gv[2 * k + 1]));
        }
        *reinterpret_cast<uint4*>(dst) = p;
      } else {
        float* dst = pair + pr[it] * C + cBase + c8;
        float4 p0 = *reinterpret_cast<const float4*>(dst), p1 = *reinterpret_cast<const float4*>(dst + 4);
        float2 y0 = __half22float2(o2[0]), y1 = __half22float2(o2[1]), y2 = __half22float2(o2[2]), y3 = __half22float2(o2[3]);
        p0.x += y0.x * sigmH(gv[0]); p0.y += y0.y * sigmH(gv[1]);
        p0.z += y1.x * sigmH(gv[2]); p0.w += y1.y * sigmH(gv[3]);
        p1.x += y2.x * sigmH(gv[4]); p1.y += y2.y * sigmH(gv[5]);
        p1.z += y3.x * sigmH(gv[6]); p1.w += y3.y * sigmH(gv[7]);
        *reinterpret_cast<float4*>(dst) = p0; *reinterpret_cast<float4*>(dst + 4) = p1;
      }
    }
    __syncwarp();
  }
  cpWait<0>();
#endif
}

template <class TP, class PT>
__global__ void __launch_bounds__(128, 2)
triOutH16_384K(const TP* __restrict__ prod, const float* __restrict__ cnScale, const float* __restrict__ cnOffset,
               const half* __restrict__ Wp, const half* __restrict__ t2, float* __restrict__ pair,
               int n, int np, float eps) {
  constexpr int C = 384, R = 64, WARPS = 4, NTH = 128, NC = 32, KST = 128;
  extern __shared__ __align__(16) unsigned char smem[];
  TP* Ps = reinterpret_cast<TP*>(smem);
  float* stat = reinterpret_cast<float*>(smem + 384 * 64 * 2);
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const size_t plane = (size_t)np * np, row0 = (size_t)blockIdx.x * R;

#pragma unroll
  for (int it = 0; it < 24; ++it) {
    int t = it * NTH + tid;
    int c = t >> 3, r = (t & 7) << 3;
    size_t row = row0 + r;
    cpAsync16(Ps + pSw64(c, r), prod + (size_t)c * plane + (row < plane ? row : (size_t)0), row < plane);
  }
  cpCommit(); cpWait<0>();
  __syncthreads();

  auto doStat = [&](int r, float (&v)[12]) {
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < 12; ++k) s += v[k];
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    float mean = s / C, q = 0.f;
#pragma unroll
    for (int k = 0; k < 12; ++k) { float d = v[k] - mean; q += d * d; }
    for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
    if (lane == 0) { stat[r] = mean; stat[R + r] = rsqrtf(q / C + eps); }
  };
  for (int r = 2 * warp; r < R; r += 2 * WARPS) {
    float va[12], vb[12];
#pragma unroll
    for (int k = 0; k < 12; ++k) {
      uint32_t w = *reinterpret_cast<const uint32_t*>(Ps + pSw64(lane + 32 * k, r));
      float2 f = ld2f(reinterpret_cast<const TP*>(&w));
      va[k] = f.x; vb[k] = f.y;
    }
    doStat(r, va); doStat(r + 1, vb);
  }
  __syncthreads();

  const int ra = warp * 16 + g, rb = ra + 8;
  const float ma = stat[ra], ia = stat[R + ra], mb = stat[rb], ib = stat[R + rb];
  auto nrm = [&](int r, float m, float inv, int c) {
    float sc = __ldg(cnScale + c), of = __ldg(cnOffset + c);
    return ((float)Ps[pSw64(c, r)] - m) * inv * sc + of;
  };
  uint32_t xa[24][4];
#pragma unroll
  for (int ks = 0; ks < 24; ++ks) {
    int k = ks * 16 + 2 * tig;
    xa[ks][0] = packH2(nrm(ra, ma, ia, k),     nrm(ra, ma, ia, k + 1));
    xa[ks][1] = packH2(nrm(rb, mb, ib, k),     nrm(rb, mb, ib, k + 1));
    xa[ks][2] = packH2(nrm(ra, ma, ia, k + 8), nrm(ra, ma, ia, k + 9));
    xa[ks][3] = packH2(nrm(rb, mb, ib, k + 8), nrm(rb, mb, ib, k + 9));
  }
  __syncthreads();

  // Epilogue indices: 16 rows x 32 cols = 64 x 8-elem chunks -> 2 iters/lane
  size_t pr[2], pad[2];
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    int idx = it * 32 + lane;
    int r = warp * 16 + (idx >> 2);
    size_t row = row0 + r, p = SIZE_MAX;
    if (row < plane) {
      unsigned u = (unsigned)row, iq = u / (unsigned)np, jq = u - iq * (unsigned)np;
      if (iq < (unsigned)n && jq < (unsigned)n) p = (size_t)iq * n + jq;
    }
    pr[it] = p; pad[it] = row;
  }

  auto Wst = [&](int s) { return reinterpret_cast<half*>(smem + s * 8192); };
  half* Os = reinterpret_cast<half*>(smem + 3 * 8192) + warp * 16 * 32;  // 1 KB/warp = 4 KB
  const int wk_t = tid >> 2, wn_t = (tid & 3) << 3;
  auto issue = [&](int sIdx, int st) {
    const half* src = Wp + (size_t)sIdx * 4096 + wk_t * 32 + wn_t;
    half* dst = Wst(st);
#pragma unroll
    for (int i = 0; i < 4; ++i) cpAsync16(dst + sw32h(wk_t + 32 * i, wn_t), src + i * 1024, true);
    cpCommit();
  };

  constexpr int TOTAL_S = (C / NC) * (C / KST);  // 12 * 3 = 36
  issue(0, 0);
  issue(1, 1);

  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
  for (int ch = 0; ch < C / NC; ++ch) {
    float acc[4][4] = {};
#pragma unroll
    for (int ks3 = 0; ks3 < 3; ++ks3) {
      int sIdx = ch * 3 + ks3;
      if (sIdx + 2 < TOTAL_S) issue(sIdx + 2, (ks3 + 2) % 3);
      else cpCommit();
      cpWait<2>();
      __syncthreads();
      const half* Ws = Wst(ks3);
#pragma unroll
      for (int sub = 0; sub < 8; ++sub) {
        uint32_t fb0[4], fb1[4];
        ldsm4t(fb0, Ws + sw32h(sub * 16 + kl, cl));
        ldsm4t(fb1, Ws + sw32h(sub * 16 + kl, cl + 16));
        mma16816f(acc[0], xa[ks3 * 8 + sub], fb0[0], fb0[1]);
        mma16816f(acc[1], xa[ks3 * 8 + sub], fb0[2], fb0[3]);
        mma16816f(acc[2], xa[ks3 * 8 + sub], fb1[0], fb1[1]);
        mma16816f(acc[3], xa[ks3 * 8 + sub], fb1[2], fb1[3]);
      }
      __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int col = j * 8 + tig * 2;
      *reinterpret_cast<uint32_t*>(Os + g * 32 + col)       = packH2(acc[j][0], acc[j][1]);
      *reinterpret_cast<uint32_t*>(Os + (g + 8) * 32 + col) = packH2(acc[j][2], acc[j][3]);
    }
    __syncwarp();
    const int cBase = ch * NC;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      if (pr[it] == SIZE_MAX) continue;
      int idx = it * 32 + lane;
      int lr = idx >> 2, c8 = (idx & 3) << 3;
      uint4 oh = *reinterpret_cast<const uint4*>(Os + lr * 32 + c8);
      const half2* o2 = reinterpret_cast<const half2*>(&oh);
      float gv[8];
      loadT2_8(t2 + pad[it] * C + cBase + c8, gv);
      if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
        __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(pair) + pr[it] * C + cBase + c8;
        uint4 p = *reinterpret_cast<const uint4*>(dst);
        __nv_bfloat162* pp = reinterpret_cast<__nv_bfloat162*>(&p);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          float2 x = __bfloat1622float2(pp[k]), y = __half22float2(o2[k]);
          pp[k] = __floats2bfloat162_rn(x.x + y.x * sigmH(gv[2 * k]), x.y + y.y * sigmH(gv[2 * k + 1]));
        }
        *reinterpret_cast<uint4*>(dst) = p;
      } else {
        float* dst = pair + pr[it] * C + cBase + c8;
        float4 p0 = *reinterpret_cast<const float4*>(dst), p1 = *reinterpret_cast<const float4*>(dst + 4);
        float2 y0 = __half22float2(o2[0]), y1 = __half22float2(o2[1]), y2 = __half22float2(o2[2]), y3 = __half22float2(o2[3]);
        p0.x += y0.x * sigmH(gv[0]); p0.y += y0.y * sigmH(gv[1]);
        p0.z += y1.x * sigmH(gv[2]); p0.w += y1.y * sigmH(gv[3]);
        p1.x += y2.x * sigmH(gv[4]); p1.y += y2.y * sigmH(gv[5]);
        p1.z += y3.x * sigmH(gv[6]); p1.w += y3.y * sigmH(gv[7]);
        *reinterpret_cast<float4*>(dst) = p0; *reinterpret_cast<float4*>(dst + 4) = p1;
      }
    }
    __syncwarp();
  }
  cpWait<0>();
}

// ============================================================================
// Grid Attention 8-bit Fused Pipeline:
//   1) lnNormHeads8_384K: LN(pair) -> norm8 [n*n, 384] e4m3 + bias [heads, n, stride] half (* LOG2E)
//   2) gridQkvg8_384K:    norm8 -> Q8 (pre-scaled), K8, Vt8 (permuted+transposed!), G8
//   3) flash8PreQK:       Q8, K8, Vt8, G8, bias -> g8 [rows, n, W] (or transposed!) e4m3
// ============================================================================

constexpr size_t LNNH8_SMEM = (size_t)64 * 384 * 2 + (size_t)384 * 16 * 2;  // 48 KB + 12 KB = 60 KB

template <class PT>
__global__ void __launch_bounds__(128, 1)
lnNormHeads8_384K(const float* __restrict__ x, const float* __restrict__ scale, const float* __restrict__ offset,
                  const half* __restrict__ Wp, F8* __restrict__ norm8, half* __restrict__ bias,
                  int n, int heads, int stride, bool trNorm, bool swapBias) {
  constexpr int C = 384, WARPS = 4, R = 64, N = 16, KS = C / 16, K = C / 32, VEC = 4, KK = K / VEC, B = 2;
  extern __shared__ __align__(16) unsigned char smem[];
  half* Xs = reinterpret_cast<half*>(smem);
  half* Ws = Xs + R * C;
  auto swX = [](int r, int c) { return r * C + (c ^ ((r & 7) << 3)); };
  auto swW = [](int k, int c0) { return k * 16 + (c0 ^ ((k & 4) << 1)); };
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const size_t rows = (size_t)n * n, row0 = (size_t)blockIdx.x * R;

  // Stage Wp [384][16] half = 12 KB
  {
    const int k0 = tid >> 1, c0 = (tid & 1) << 3;
#pragma unroll
    for (int it = 0; it < (C * (N / 8)) / (WARPS * 32); ++it) {
      int k = k0 + it * (WARPS * 16);
      cpAsync16(Ws + swW(k, c0), Wp + (size_t)k * N + c0, true);
    }
    cpCommit();
  }

  using InVT = std::conditional_t<std::is_same_v<PT, float>, float4, uint2>;
  float sc[K], of[K];
#pragma unroll
  for (int kk = 0; kk < KK; ++kk) {
    int ch = (lane + 32 * kk) * VEC;
    *reinterpret_cast<float4*>(sc + kk * VEC) = __ldg(reinterpret_cast<const float4*>(scale + ch));
    *reinterpret_cast<float4*>(of + kk * VEC) = __ldg(reinterpret_cast<const float4*>(offset + ch));
  }
  const bool full = row0 + R <= rows;
#pragma unroll 1
  for (int i0 = 0; i0 < 16; i0 += B) {
    InVT w[B][KK];
#pragma unroll
    for (int b = 0; b < B; ++b) {
      size_t row = row0 + warp * 16 + i0 + b;
      bool live = full || row < rows;
      const PT* xp = reinterpret_cast<const PT*>(x) + (live ? row * C : 0);
#pragma unroll
      for (int kk = 0; kk < KK; ++kk) w[b][kk] = live ? *reinterpret_cast<const InVT*>(xp + (lane + 32 * kk) * VEC) : InVT{};
    }
#pragma unroll
    for (int b = 0; b < B; ++b) {
      int r = warp * 16 + i0 + b;
      size_t row = row0 + r, wrow = row;
      bool live = full || row < rows;
      if (trNorm && live) {
        unsigned ru = (unsigned)row, nu = (unsigned)n, qi = ru / nu;
        wrow = (size_t)(ru - qi * nu) * nu + qi;
      }
      float v[K], s = 0.f, ss = 0.f;
#pragma unroll
      for (int kk = 0; kk < KK; ++kk) {
        if constexpr (std::is_same_v<PT, float>) {
          v[kk * 4 + 0] = w[b][kk].x; v[kk * 4 + 1] = w[b][kk].y; v[kk * 4 + 2] = w[b][kk].z; v[kk * 4 + 3] = w[b][kk].w;
          s += w[b][kk].x + w[b][kk].y + w[b][kk].z + w[b][kk].w;
          ss += w[b][kk].x * w[b][kk].x + w[b][kk].y * w[b][kk].y + w[b][kk].z * w[b][kk].z + w[b][kk].w * w[b][kk].w;
        } else {
          const PT* h = reinterpret_cast<const PT*>(&w[b][kk]);
          float2 fa = ld2f(h), fb = ld2f(h + 2);
          v[kk * 4 + 0] = fa.x; v[kk * 4 + 1] = fa.y; v[kk * 4 + 2] = fb.x; v[kk * 4 + 3] = fb.y;
          s += fa.x + fa.y + fb.x + fb.y;
          ss += fa.x * fa.x + fa.y * fa.y + fb.x * fb.x + fb.y * fb.y;
        }
      }
      for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
      float mean = s / C, inv = rsqrtf(ss / C - mean * mean + 1e-5f);
#pragma unroll
      for (int kk = 0; kk < KK; ++kk) {
        int ch = (lane + 32 * kk) * VEC;
        float y0 = live ? ((v[kk * 4 + 0] - mean) * inv * sc[kk * 4 + 0] + of[kk * 4 + 0]) : 0.f;
        float y1 = live ? ((v[kk * 4 + 1] - mean) * inv * sc[kk * 4 + 1] + of[kk * 4 + 1]) : 0.f;
        float y2 = live ? ((v[kk * 4 + 2] - mean) * inv * sc[kk * 4 + 2] + of[kk * 4 + 2]) : 0.f;
        float y3 = live ? ((v[kk * 4 + 3] - mean) * inv * sc[kk * 4 + 3] + of[kk * 4 + 3]) : 0.f;
        uint2 o4;
        o4.x = packH2(y0, y1); o4.y = packH2(y2, y3);
        *reinterpret_cast<uint2*>(Xs + swX(r, ch)) = o4;
        if (live && norm8) *reinterpret_cast<uint32_t*>(norm8 + wrow * C + ch) = f4ToE4m3(y0 * XN_SCALE, y1 * XN_SCALE, y2 * XN_SCALE, y3 * XN_SCALE);
      }
    }
  }
  cpWait<0>();
  __syncthreads();
  float acc[2][4] = {};
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
  uint32_t xa[2][4], f[2][4];
  ldsm4(xa[0], Xs + swX(warp * 16 + (lane & 15), cl));
  ldsm4t(f[0], Ws + swW(kl, cl));
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    int cur = ks & 1;
    if (ks + 1 < KS) {
      ldsm4(xa[cur ^ 1], Xs + swX(warp * 16 + (lane & 15), (ks + 1) * 16 + cl));
      ldsm4t(f[cur ^ 1], Ws + swW((ks + 1) * 16 + kl, cl));
    }
    mma16816f(acc[0], xa[cur], f[cur][0], f[cur][1]);
    mma16816f(acc[1], xa[cur], f[cur][2], f[cur][3]);
  }
  __syncthreads();
  constexpr int LDO = R + 4;
  float* Os = reinterpret_cast<float*>(Xs);
  int r0 = warp * 16 + g, r1 = r0 + 8;
#pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
    int h = nt * 8 + tig * 2;
    Os[h * LDO + r0] = acc[nt][0]; Os[h * LDO + r1] = acc[nt][2];
    Os[(h + 1) * LDO + r0] = acc[nt][1]; Os[(h + 1) * LDO + r1] = acc[nt][3];
  }
  __syncthreads();
  for (int h = warp; h < heads; h += WARPS) {
#pragma unroll
    for (int r = lane; r < R; r += 32) {
      size_t row = row0 + r;
      if (row < rows) {
        unsigned u = (unsigned)row, i = u / (unsigned)n, j = u - i * (unsigned)n;
        unsigned bi = swapBias ? j : i, bj = swapBias ? i : j;
        bias[((size_t)h * n + bi) * stride + bj] = __float2half(Os[h * LDO + r] * LOG2E);
      }
    }
  }
}

// Grid QKVGate 8-bit GEMM (625 TFLOPS, 2 stages, occ=3):
// grid = (12, (n+63)/64, (rows+1)/2)
// Each block processes 2 grid rows (rBase, rBase+1) x 64 positions (k0..k0+63) x 128 output cols.
// Tiles 0..2 -> Q8 (* qScaleLog2e), 3..5 -> K8, 6..8 -> Vt8 (permuted+transposed!), 9..11 -> G8.
__global__ void __launch_bounds__(128, 3)
gridQkvg8_384K(const F8* __restrict__ norm8, const F8* __restrict__ Wqkvg8,
               F8* __restrict__ Q8, F8* __restrict__ K8, F8* __restrict__ Vt8, F8* __restrict__ G8,
               int n, int NK, size_t rows, float alpha, float qScaleLog2e) {
#if SM89_DEV
  constexpr int C = 384, W = 384;
  extern __shared__ __align__(16) unsigned char smem[];
  const int t = (int)blockIdx.x;        // 0..11
  const int k0 = (int)blockIdx.y * 64;
  const size_t rBase = (size_t)blockIdx.z * 2;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp & 1, wn = warp >> 1;
  const int r_t = tid >> 2, c_t = (tid & 3) << 4;

  const unsigned char* sA[4]; bool okA[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    size_t gr = rBase + (i >> 1);
    int pos = k0 + r_t + ((i & 1) << 5);
    okA[i] = (gr < rows) && (pos < n);
    sA[i] = reinterpret_cast<const unsigned char*>(norm8) + (okA[i] ? ((gr * n + pos) * C) : (size_t)0) + c_t;
  }

  uint32_t acc[4][8][2] = {};
  gemm8MainPtrs<C>(sA, okA, Wqkvg8 + (size_t)t * C * 128, smem, acc);
  __syncthreads();

  const size_t gr = rBase + wm;
  if (gr >= rows) return;
  const int kind = t / 3;  // 0=Q, 1=K, 2=V, 3=G
  const int cBase = (t - kind * 3) * 128 + wn * 64;
  const float sc = (kind == 0) ? (alpha * qScaleLog2e) : alpha;
  unsigned char* Os = smem + warp * 64 * 64;  // 4 KB/warp = 16 KB << 32 KB

  if (kind == 2) {
    // V: transpose & permute into vtPerm64 order inside Os[ch][p], zero out-of-bounds keys (k0 + r >= n)
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      int r0 = mi * 16 + g, r1 = r0 + 8;
      int p0 = vtPerm64(r0), p1 = vtPerm64(r1);
      bool ok0 = (k0 + r0 < n), ok1 = (k0 + r1 < n);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int col = j * 8 + tig * 2;
        if (ok0) {
          float2 f0 = __half22float2(asH2(acc[mi][j][0]));
          unsigned short e0 = f2ToE4m3(f0.x * sc, f0.y * sc);
          Os[col * 64 + p0]       = (unsigned char)(e0 & 0xFF);
          Os[(col + 1) * 64 + p0] = (unsigned char)(e0 >> 8);
        } else {
          Os[col * 64 + p0] = 0; Os[(col + 1) * 64 + p0] = 0;
        }
        if (ok1) {
          float2 f1 = __half22float2(asH2(acc[mi][j][1]));
          unsigned short e1 = f2ToE4m3(f1.x * sc, f1.y * sc);
          Os[col * 64 + p1]       = (unsigned char)(e1 & 0xFF);
          Os[(col + 1) * 64 + p1] = (unsigned char)(e1 >> 8);
        } else {
          Os[col * 64 + p1] = 0; Os[(col + 1) * 64 + p1] = 0;
        }
      }
    }
    __syncwarp();
    // 64 channels x 4 uint4 = 256 stores / 32 lanes = 8 iters
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      int idx = it * 32 + lane;
      int ch = idx >> 2, p16 = (idx & 3) << 4;
      *reinterpret_cast<uint4*>(Vt8 + (gr * W + cBase + ch) * (size_t)NK + k0 + p16) =
        *reinterpret_cast<const uint4*>(Os + ch * 64 + p16);
    }
  } else {
    F8* dst = (kind == 0) ? Q8 : (kind == 1) ? K8 : G8;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      int r0 = mi * 16 + g, r1 = r0 + 8;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int col = j * 8 + tig * 2;
        float2 f0 = __half22float2(asH2(acc[mi][j][0])), f1 = __half22float2(asH2(acc[mi][j][1]));
        *reinterpret_cast<unsigned short*>(Os + r0 * 64 + col) = f2ToE4m3(f0.x * sc, f0.y * sc);
        *reinterpret_cast<unsigned short*>(Os + r1 * 64 + col) = f2ToE4m3(f1.x * sc, f1.y * sc);
      }
    }
    __syncwarp();
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      int idx = it * 32 + lane;
      int r = idx >> 2, c16 = (idx & 3) << 4;
      if (k0 + r < n) {
        *reinterpret_cast<uint4*>(dst + (gr * n + k0 + r) * (size_t)W + cBase + c16) =
          *reinterpret_cast<const uint4*>(Os + r * 64 + c16);
      }
    }
  }
#endif
}

// ============================================================================
// Host Launchers
// ============================================================================

void absMaxHalf(const half* w, size_t n, unsigned* devMax, cudaStream_t stream) {
  absMaxHalfK<<<256, 256, 0, stream>>>(w, n, devMax);
}
void packWeight8_128x64(const half* W, F8* out, int K, int N, float wScale, cudaStream_t stream) {
  size_t total = (size_t)K * N;
  packWeight8_128x64K<<<(unsigned)((total + 255) / 256), 256, 0, stream>>>(W, out, K, N, wScale);
}
void packTransUp8(const half* W1, F8* out, int C, int I, float wScale, cudaStream_t stream) {
  size_t total = (size_t)C * 2 * I;
  packTransUp8K<<<(unsigned)((total + 255) / 256), 256, 0, stream>>>(W1, out, C, I, wScale);
}
void packTransUpH16(const half* W1, half* out, int C, int I, cudaStream_t stream) {
  size_t total = (size_t)C * 2 * I;
  packTransUpH16K<<<(unsigned)((total + 255) / 256), 256, 0, stream>>>(W1, out, C, I);
}
void packWeightH16_128x32(const half* W, half* out, int K, int N, cudaStream_t stream) {
  size_t total = (size_t)K * N;
  packWeightH16_128x32K<<<(unsigned)((total + 255) / 256), 256, 0, stream>>>(W, out, K, N);
}
void packTriIn8(const half* Wp, const half* Wg, const half* Wl, F8* out, int C, float wScale, cudaStream_t stream) {
  size_t total = (size_t)5 * C * C;
  packTriIn8K<<<(unsigned)((total + 255) / 256), 256, 0, stream>>>(Wp, Wg, Wl, out, C, wScale);
}
void packTriInH16(const half* Wp, const half* Wg, const half* Wl, half* out, int C, cudaStream_t stream) {
  size_t total = (size_t)5 * C * C;
  packTriInH16K<<<(unsigned)((total + 255) / 256), 256, 0, stream>>>(Wp, Wg, Wl, out, C);
}
void packTriOut8(const half* Wout, F8* out, int C, float wScale, cudaStream_t stream) {
  size_t total = (size_t)C * C;
  packTriOut8K<<<(unsigned)((total + 255) / 256), 256, 0, stream>>>(Wout, out, C, wScale);
}
void packTriOutH16(const half* Wout, half* out, int C, cudaStream_t stream) {
  size_t total = (size_t)C * C;
  packTriOutH16K<<<(unsigned)((total + 255) / 256), 256, 0, stream>>>(Wout, out, C);
}

void launchTransUpH16_384(const half* xn, const half* W1p, half* gated, size_t rows, int I, cudaStream_t stream) {
  static thread_local bool done = false;
  smemOnce(transUpH16K<384>, done, GEMM16_SMEM);
  dim3 grid = gridFor((rows + 127) / 128, I / 64);
  transUpH16K<384><<<grid, 128, GEMM16_SMEM, stream>>>(xn, W1p, gated, rows, I);
}

void launchGemmAddPair8(bool pairBf16, const F8* X8, const F8* Wp, float* pair,
                        size_t rows, int K, int C, float alpha, cudaStream_t stream) {
  dim3 grid = gridFor((rows + 127) / 128, C / 128);
  auto go = [&](auto kTag) {
    constexpr int KK = decltype(kTag)::value;
    if (pairBf16) {
      static thread_local bool done = false;
      smemOnce(gemmAddPair8K<KK, __nv_bfloat16>, done, GEMM8_SMEM);
      gemmAddPair8K<KK, __nv_bfloat16><<<grid, 128, GEMM8_SMEM, stream>>>(X8, Wp, pair, rows, C, alpha);
    } else {
      static thread_local bool done = false;
      smemOnce(gemmAddPair8K<KK, float>, done, GEMM8_SMEM);
      gemmAddPair8K<KK, float><<<grid, 128, GEMM8_SMEM, stream>>>(X8, Wp, pair, rows, C, alpha);
    }
  };
  if (K == 1536) go(std::integral_constant<int, 1536>{});
  else if (K == 768) go(std::integral_constant<int, 768>{});
  else if (K == 384) go(std::integral_constant<int, 384>{});
  else if (K == 256) go(std::integral_constant<int, 256>{});
  else if (K == 128) go(std::integral_constant<int, 128>{});
}

void launchGemmAddPairH16(bool pairBf16, const half* X, const half* Wp, float* pair,
                          size_t rows, int K, int C, cudaStream_t stream) {
  dim3 grid = gridFor((rows + 127) / 128, C / 128);
  auto go = [&](auto kTag) {
    constexpr int KK = decltype(kTag)::value;
    if (pairBf16) {
      static thread_local bool done = false;
      smemOnce(gemmAddPairH16K<KK, __nv_bfloat16>, done, GEMM16_SMEM);
      gemmAddPairH16K<KK, __nv_bfloat16><<<grid, 128, GEMM16_SMEM, stream>>>(X, Wp, pair, rows, C);
    } else {
      static thread_local bool done = false;
      smemOnce(gemmAddPairH16K<KK, float>, done, GEMM16_SMEM);
      gemmAddPairH16K<KK, float><<<grid, 128, GEMM16_SMEM, stream>>>(X, Wp, pair, rows, C);
    }
  };
  if (K == 1536) go(std::integral_constant<int, 1536>{});
  else if (K == 768) go(std::integral_constant<int, 768>{});
  else if (K == 384) go(std::integral_constant<int, 384>{});
  else if (K == 256) go(std::integral_constant<int, 256>{});
  else if (K == 128) go(std::integral_constant<int, 128>{});
}

void launchTriOut8_384(bool pairBf16, bool prodBf16, bool t2e4m3,
                       const void* prod, const float* cnScale, const float* cnOffset,
                       const F8* Wp, const void* t2, float* pair,
                       int n, int np, float alpha, cudaStream_t stream) {
  unsigned nb = (unsigned)(((size_t)np * np + 63) / 64);
  auto go = [&](auto tpTag, auto ptTag, auto t2Tag) {
    using TP = typename decltype(tpTag)::type;
    using PT = typename decltype(ptTag)::type;
    using T2 = typename decltype(t2Tag)::type;
    static thread_local bool done = false;
    smemOnce(triOut8_384K<TP, PT, T2>, done, TRIOUT_SMEM);
    triOut8_384K<TP, PT, T2><<<nb, 128, TRIOUT_SMEM, stream>>>(
      (const TP*)prod, cnScale, cnOffset, Wp, (const T2*)t2, pair, n, np, alpha);
  };
  struct BF { using type = __nv_bfloat16; }; struct HF { using type = half; };
  struct FL { using type = float; }; struct TF8 { using type = F8; };
  if (pairBf16) {
    if (prodBf16) { if (t2e4m3) go(BF{}, BF{}, TF8{}); else go(BF{}, BF{}, HF{}); }
    else          { if (t2e4m3) go(HF{}, BF{}, TF8{}); else go(HF{}, BF{}, HF{}); }
  } else {
    if (prodBf16) { if (t2e4m3) go(BF{}, FL{}, TF8{}); else go(BF{}, FL{}, HF{}); }
    else          { if (t2e4m3) go(HF{}, FL{}, TF8{}); else go(HF{}, FL{}, HF{}); }
  }
}

void launchTriOutH16_384(bool pairBf16, bool prodBf16,
                         const void* prod, const float* cnScale, const float* cnOffset,
                         const half* Wp, const half* t2, float* pair,
                         int n, int np, cudaStream_t stream, float eps) {
  unsigned nb = (unsigned)(((size_t)np * np + 63) / 64);
  auto go = [&](auto tpTag, auto ptTag) {
    using TP = typename decltype(tpTag)::type;
    using PT = typename decltype(ptTag)::type;
    static thread_local bool done = false;
    smemOnce(triOutH16_384K<TP, PT>, done, TRIOUT_SMEM);
    triOutH16_384K<TP, PT><<<nb, 128, TRIOUT_SMEM, stream>>>(
      (const TP*)prod, cnScale, cnOffset, Wp, t2, pair, n, np, eps);
  };
  struct BF { using type = __nv_bfloat16; }; struct HF { using type = half; }; struct FL { using type = float; };
  if (pairBf16) { if (prodBf16) go(BF{}, BF{}); else go(HF{}, BF{}); }
  else          { if (prodBf16) go(BF{}, FL{}); else go(HF{}, FL{}); }
}

void launchLnNormHeads8_384(bool pairBf16, const float* pair, const float* sc, const float* of,
                            const half* WbPad16, F8* norm8, half* bias,
                            int n, int heads, int stride, bool trNorm, bool swapBias, cudaStream_t stream) {
  unsigned nb = (unsigned)(((size_t)n * n + 63) / 64);
  if (pairBf16) {
    static thread_local bool done = false;
    smemOnce(lnNormHeads8_384K<__nv_bfloat16>, done, LNNH8_SMEM);
    lnNormHeads8_384K<__nv_bfloat16><<<nb, 128, LNNH8_SMEM, stream>>>(pair, sc, of, WbPad16, norm8, bias, n, heads, stride, trNorm, swapBias);
  } else {
    static thread_local bool done = false;
    smemOnce(lnNormHeads8_384K<float>, done, LNNH8_SMEM);
    lnNormHeads8_384K<float><<<nb, 128, LNNH8_SMEM, stream>>>(pair, sc, of, WbPad16, norm8, bias, n, heads, stride, trNorm, swapBias);
  }
}

void launchGridQkvg8_384(const F8* norm8, const F8* Wqkvg8, F8* Q8, F8* K8, F8* Vt8, F8* G8,
                         int n, int NK, size_t rows, float alpha, float qScaleLog2e, cudaStream_t stream) {
  static thread_local bool done = false;
  smemOnce(gridQkvg8_384K, done, GEMM8_SMEM);
  dim3 grid(12, (unsigned)((n + 63) / 64), (unsigned)((rows + 1) / 2));
  gridQkvg8_384K<<<grid, 128, GEMM8_SMEM, stream>>>(norm8, Wqkvg8, Q8, K8, Vt8, G8, n, NK, rows, alpha, qScaleLog2e);
}

}  // namespace sm89
