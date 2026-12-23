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
// LayerNorm -> e4m3 (XN_SCALE = 2.0)
// ============================================================================

template <int C, class PT>
__global__ void __launch_bounds__(256, 6)
lnRows8K(const float* __restrict__ pair, F8* __restrict__ out, size_t rows,
         const float* __restrict__ sc, const float* __restrict__ of) {
  constexpr int K = C / 32, VEC = 4, KK = K / VEC;
  size_t q = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5);
  int lane = threadIdx.x & 31;
  if (q >= rows) return;
  using InVT = std::conditional_t<std::is_same_v<PT, float>, float4, uint2>;
  float v[K], s = 0.f;
  const PT* xp = reinterpret_cast<const PT*>(pair) + q * C;
#pragma unroll
  for (int kk = 0; kk < KK; ++kk) {
    InVT w = *reinterpret_cast<const InVT*>(xp + (lane + 32 * kk) * VEC);
    if constexpr (std::is_same_v<PT, float>) {
      v[kk * 4 + 0] = w.x; v[kk * 4 + 1] = w.y; v[kk * 4 + 2] = w.z; v[kk * 4 + 3] = w.w;
      s += w.x + w.y + w.z + w.w;
    } else {
      const PT* h = reinterpret_cast<const PT*>(&w);
      float2 a = ld2f(h), b = ld2f(h + 2);
      v[kk * 4 + 0] = a.x; v[kk * 4 + 1] = a.y; v[kk * 4 + 2] = b.x; v[kk * 4 + 3] = b.y;
      s += a.x + a.y + b.x + b.y;
    }
  }
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  float mean = s / C, qd = 0.f;
#pragma unroll
  for (int k = 0; k < K; ++k) { float d = v[k] - mean; qd += d * d; }
  for (int o = 16; o; o >>= 1) qd += __shfl_xor_sync(~0u, qd, o);
  float inv = rsqrtf(qd / C + 1e-5f);
  F8* op = out + q * C;
#pragma unroll
  for (int kk = 0; kk < KK; ++kk) {
    int c = (lane + 32 * kk) * 4;
    float4 gs = __ldg(reinterpret_cast<const float4*>(sc + c));
    float4 go = __ldg(reinterpret_cast<const float4*>(of + c));
    *reinterpret_cast<uint32_t*>(op + c) = f4ToE4m3(
      ((v[kk * 4 + 0] - mean) * inv * gs.x + go.x) * XN_SCALE,
      ((v[kk * 4 + 1] - mean) * inv * gs.y + go.y) * XN_SCALE,
      ((v[kk * 4 + 2] - mean) * inv * gs.z + go.z) * XN_SCALE,
      ((v[kk * 4 + 3] - mean) * inv * gs.w + go.w) * XN_SCALE);
  }
}

template <int C, class PT, bool TR>
__global__ void __launch_bounds__(256, 6)
lnPlane8K(const float* __restrict__ pair, F8* __restrict__ out, int n, int np,
          const float* __restrict__ sc, const float* __restrict__ of) {
  constexpr int K = C / 32, VEC = 4, KK = K / VEC;
  size_t q = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5), pp = (size_t)np * np;
  int lane = threadIdx.x & 31;
  if (q >= pp) return;
  unsigned u = (unsigned)q, i = u / (unsigned)np, j = u - i * (unsigned)np;
  bool real = i < (unsigned)n && j < (unsigned)n;
  size_t pr = TR ? ((size_t)j * n + i) : ((size_t)i * n + j);
  using InVT = std::conditional_t<std::is_same_v<PT, float>, float4, uint2>;
  float v[K], s = 0.f;
  if (real) {
    const PT* xp = reinterpret_cast<const PT*>(pair) + pr * C;
#pragma unroll
    for (int kk = 0; kk < KK; ++kk) {
      InVT w = *reinterpret_cast<const InVT*>(xp + (lane + 32 * kk) * VEC);
      if constexpr (std::is_same_v<PT, float>) {
        v[kk * 4 + 0] = w.x; v[kk * 4 + 1] = w.y; v[kk * 4 + 2] = w.z; v[kk * 4 + 3] = w.w;
        s += w.x + w.y + w.z + w.w;
      } else {
        const PT* h = reinterpret_cast<const PT*>(&w);
        float2 a = ld2f(h), b = ld2f(h + 2);
        v[kk * 4 + 0] = a.x; v[kk * 4 + 1] = a.y; v[kk * 4 + 2] = b.x; v[kk * 4 + 3] = b.y;
        s += a.x + a.y + b.x + b.y;
      }
    }
  } else {
#pragma unroll
    for (int k = 0; k < K; ++k) v[k] = 0.f;
  }
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  float mean = s / C, qd = 0.f;
#pragma unroll
  for (int k = 0; k < K; ++k) { float d = v[k] - mean; qd += d * d; }
  for (int o = 16; o; o >>= 1) qd += __shfl_xor_sync(~0u, qd, o);
  float inv = rsqrtf(qd / C + 1e-5f);
  F8* op = out + q * C;
#pragma unroll
  for (int kk = 0; kk < KK; ++kk) {
    int c = (lane + 32 * kk) * 4;
    float4 gs = __ldg(reinterpret_cast<const float4*>(sc + c));
    float4 go = __ldg(reinterpret_cast<const float4*>(of + c));
    *reinterpret_cast<uint32_t*>(op + c) = f4ToE4m3(
      ((v[kk * 4 + 0] - mean) * inv * gs.x + go.x) * XN_SCALE,
      ((v[kk * 4 + 1] - mean) * inv * gs.y + go.y) * XN_SCALE,
      ((v[kk * 4 + 2] - mean) * inv * gs.z + go.z) * XN_SCALE,
      ((v[kk * 4 + 3] - mean) * inv * gs.w + go.w) * XN_SCALE);
  }
}

// ============================================================================
// Pair Transition Up (SwiGLU) & Generic GEMM += Pair (8-bit occ=3 & 16-bit occ=2)
// ============================================================================

template <int C>
__global__ void __launch_bounds__(128, 3)
transUp8K(const F8* __restrict__ xn8, const F8* __restrict__ W1p, F8* __restrict__ gated8,
          size_t rows, int I, float alpha, float gScale) {
#if SM89_DEV
  extern __shared__ __align__(16) unsigned char smem[];
  const int NT = I / 64;
  const int t = gridDim.y > 1 ? (int)blockIdx.x : (int)(blockIdx.x % NT);
  const size_t row0 = (gridDim.y > 1 ? (size_t)blockIdx.y : (size_t)(blockIdx.x / NT)) * 128;
  uint32_t acc[4][8][2] = {};
  gemm8Main<C>(xn8, W1p + (size_t)t * C * 128, row0, rows, smem, acc);
  __syncthreads();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp & 1, wn = warp >> 1;
  unsigned char* Os = smem + warp * 64 * 32;  // 2 KB/warp = 8 KB total << 32 KB
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    int r0 = mi * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 g0 = __half22float2(asH2(acc[mi][j][0])),     v0 = __half22float2(asH2(acc[mi][j + 4][0]));
      float2 g1 = __half22float2(asH2(acc[mi][j][1])),     v1 = __half22float2(asH2(acc[mi][j + 4][1]));
      float a0 = g0.x * alpha, b0 = g0.y * alpha, a1 = g1.x * alpha, b1 = g1.y * alpha;
      int col = j * 8 + tig * 2;
      *reinterpret_cast<unsigned short*>(Os + r0 * 32 + col) = f2ToE4m3(a0 * sigmH(a0) * (v0.x * alpha) * gScale,
                                                                        b0 * sigmH(b0) * (v0.y * alpha) * gScale);
      *reinterpret_cast<unsigned short*>(Os + r1 * 32 + col) = f2ToE4m3(a1 * sigmH(a1) * (v1.x * alpha) * gScale,
                                                                        b1 * sigmH(b1) * (v1.y * alpha) * gScale);
    }
  }
  __syncwarp();
  const int cBase = t * 64 + wn * 32;
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    int idx = it * 32 + lane;
    int r = idx >> 1, c16 = (idx & 1) << 4;
    size_t gr = row0 + wm * 64 + r;
    if (gr < rows) *reinterpret_cast<uint4*>(gated8 + gr * I + cBase + c16) = *reinterpret_cast<const uint4*>(Os + r * 32 + c16);
  }
#endif
}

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
// Triangle Input 8-bit (2 stages occ=3, 625 TF) & 16-bit (3 stages occ=2, 310 TF)
// ============================================================================

template <int C, bool TR, class T2>
__global__ void __launch_bounds__(128, 3)
triInGemm8K(const F8* __restrict__ X8, const float* __restrict__ mask, const F8* __restrict__ Wp,
            F8* __restrict__ a, F8* __restrict__ b, T2* __restrict__ t2,
            int n, int np, size_t cs, float alpha) {
#if SM89_DEV
  constexpr int NAB = C / 32, NT = NAB + C / 128, LDT = 80;
  extern __shared__ __align__(16) unsigned char smem[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp & 1, wn = warp >> 1;
  const int t = gridDim.y > 1 ? (int)blockIdx.x : (int)(blockIdx.x % NT);
  const size_t pp = (size_t)np * np, row0 = (gridDim.y > 1 ? (size_t)blockIdx.y : (size_t)(blockIdx.x / NT)) * 128;
  float msk[4][2];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      size_t q = row0 + wm * 64 + mi * 16 + g + h * 8;
      float v = 0.f;
      if (t < NAB && q < pp) {
        unsigned u = (unsigned)q, i = u / (unsigned)np, j = u - i * (unsigned)np;
        if (i < (unsigned)n && j < (unsigned)n) v = mask ? mask[TR ? ((size_t)j * n + i) : ((size_t)i * n + j)] : 1.f;
      }
      msk[mi][h] = v;
    }
  uint32_t acc[4][8][2] = {};
  gemm8Main<C>(X8, Wp + (size_t)t * C * 128, row0, pp, smem, acc);
  __syncthreads();
  if (t < NAB) {
    F8* Ta = reinterpret_cast<F8*>(smem) + warp * 2 * 16 * LDT;  // 2.5 KB/warp = 10 KB << 32 KB
    F8* Tb = Ta + 16 * LDT;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      int r0 = mi * 16 + g;
      const float m0 = msk[mi][0], m1 = msk[mi][1];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int chl = j * 4 + tig;
        float2 p0 = __half22float2(asH2(acc[mi][j][0])),     p1 = __half22float2(asH2(acc[mi][j][1]));
        float2 q0 = __half22float2(asH2(acc[mi][j + 4][0])), q1 = __half22float2(asH2(acc[mi][j + 4][1]));
        Ta[chl * LDT + r0]     = F8((p0.x * alpha) * sigmH(q0.x * alpha) * m0);
        Tb[chl * LDT + r0]     = F8((p0.y * alpha) * sigmH(q0.y * alpha) * m0);
        Ta[chl * LDT + r0 + 8] = F8((p1.x * alpha) * sigmH(q1.x * alpha) * m1);
        Tb[chl * LDT + r0 + 8] = F8((p1.y * alpha) * sigmH(q1.y * alpha) * m1);
      }
    }
    __syncwarp();
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      int idx = lane + 32 * i, chl = idx >> 2, r16 = (idx & 3) * 16;
      size_t q = row0 + wm * 64 + r16;
      if (q < cs) {
        size_t at = (size_t)(t * 32 + wn * 16 + chl) * cs + q;
        *reinterpret_cast<uint4*>(a + at) = *reinterpret_cast<const uint4*>(Ta + chl * LDT + r16);
        *reinterpret_cast<uint4*>(b + at) = *reinterpret_cast<const uint4*>(Tb + chl * LDT + r16);
      }
    }
  } else {
    const int cBase = (t - NAB) * 128 + wn * 64;
    // Stage 64x64 T2 in SMEM (4 KB/warp for e4m3 = 16 KB, 8 KB/warp for half = 32 KB) -> 16-byte coalesced stores!
    T2* Os = reinterpret_cast<T2*>(smem) + warp * 64 * 64;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      int r0 = mi * 16 + g, r1 = r0 + 8;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        float2 f0 = __half22float2(asH2(acc[mi][j][0])), f1 = __half22float2(asH2(acc[mi][j][1]));
        int col = j * 8 + 2 * tig;
        if constexpr (sizeof(T2) == 1) {
          *reinterpret_cast<unsigned short*>(Os + r0 * 64 + col) = f2ToE4m3(f0.x * alpha, f0.y * alpha);
          *reinterpret_cast<unsigned short*>(Os + r1 * 64 + col) = f2ToE4m3(f1.x * alpha, f1.y * alpha);
        } else {
          *reinterpret_cast<uint32_t*>(Os + r0 * 64 + col) = packH2(f0.x * alpha, f0.y * alpha);
          *reinterpret_cast<uint32_t*>(Os + r1 * 64 + col) = packH2(f1.x * alpha, f1.y * alpha);
        }
      }
    }
    __syncwarp();
    constexpr int VEC = 16 / sizeof(T2);        // 16 elems for e4m3, 8 for half
    constexpr int ITERS = (64 * 64 / VEC) / 32; // 8 for e4m3, 16 for half
#pragma unroll
    for (int it = 0; it < ITERS; ++it) {
      int idx = it * 32 + lane;
      int r = idx / (64 / VEC), c0 = (idx % (64 / VEC)) * VEC;
      size_t q = row0 + wm * 64 + r;
      if (q < pp) {
        size_t dstRow = q;
        if constexpr (TR) {
          unsigned u = (unsigned)q, iq = u / (unsigned)np;
          dstRow = (size_t)(u - iq * (unsigned)np) * (unsigned)np + iq;
        }
        *reinterpret_cast<uint4*>(t2 + dstRow * C + cBase + c0) = *reinterpret_cast<const uint4*>(Os + r * 64 + c0);
      }
    }
  }
#endif
}

template <int C, bool TR>
__global__ void __launch_bounds__(128, 2)
triInGemmH16_384K(const half* __restrict__ X, const float* __restrict__ mask, const half* __restrict__ Wp,
                  __nv_bfloat16* __restrict__ a, __nv_bfloat16* __restrict__ b, half* __restrict__ t2,
                  int n, int np, size_t cs) {
  constexpr int NAB = C / 32, NT = NAB + C / 128, LDT = 72;
  extern __shared__ __align__(16) unsigned char smem[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp & 1, wn = warp >> 1;
  const int t = gridDim.y > 1 ? (int)blockIdx.x : (int)(blockIdx.x % NT);
  const size_t pp = (size_t)np * np, row0 = (gridDim.y > 1 ? (size_t)blockIdx.y : (size_t)(blockIdx.x / NT)) * 128;
  float msk[4][2];
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      size_t q = row0 + wm * 64 + mi * 16 + g + h * 8;
      float v = 0.f;
      if (t < NAB && q < pp) {
        unsigned u = (unsigned)q, i = u / (unsigned)np, j = u - i * (unsigned)np;
        if (i < (unsigned)n && j < (unsigned)n) v = mask ? mask[TR ? ((size_t)j * n + i) : ((size_t)i * n + j)] : 1.f;
      }
      msk[mi][h] = v;
    }
  uint32_t acc[4][8][2] = {};
  gemmH16Main<C>(X, Wp + (size_t)t * C * 128, row0, pp, smem, acc);
  __syncthreads();
  if (t < NAB) {
    __nv_bfloat16* Ta = reinterpret_cast<__nv_bfloat16*>(smem) + warp * 2 * 16 * LDT;
    __nv_bfloat16* Tb = Ta + 16 * LDT;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      int r0 = mi * 16 + g;
      const float m0 = msk[mi][0], m1 = msk[mi][1];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int chl = j * 4 + tig;
        float2 p0 = __half22float2(asH2(acc[mi][j][0])),     p1 = __half22float2(asH2(acc[mi][j][1]));
        float2 q0 = __half22float2(asH2(acc[mi][j + 4][0])), q1 = __half22float2(asH2(acc[mi][j + 4][1]));
        Ta[chl * LDT + r0]     = __float2bfloat16(p0.x * sigmH(q0.x) * m0);
        Tb[chl * LDT + r0]     = __float2bfloat16(p0.y * sigmH(q0.y) * m0);
        Ta[chl * LDT + r0 + 8] = __float2bfloat16(p1.x * sigmH(q1.x) * m1);
        Tb[chl * LDT + r0 + 8] = __float2bfloat16(p1.y * sigmH(q1.y) * m1);
      }
    }
    __syncwarp();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int idx = lane + 32 * i, chl = idx >> 3, r8 = (idx & 7) * 8;
      size_t q = row0 + wm * 64 + r8;
      if (q < cs) {
        size_t at = (size_t)(t * 32 + wn * 16 + chl) * cs + q;
        *reinterpret_cast<uint4*>(a + at) = *reinterpret_cast<const uint4*>(Ta + chl * LDT + r8);
        *reinterpret_cast<uint4*>(b + at) = *reinterpret_cast<const uint4*>(Tb + chl * LDT + r8);
      }
    }
  } else {
    const int cBase = (t - NAB) * 128 + wn * 64;
    half* Os = reinterpret_cast<half*>(smem) + warp * 64 * 64;  // 8 KB/warp = 32 KB << 48 KB
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      int r0 = mi * 16 + g, r1 = r0 + 8;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int col = j * 8 + 2 * tig;
        *reinterpret_cast<uint32_t*>(Os + r0 * 64 + col) = acc[mi][j][0];
        *reinterpret_cast<uint32_t*>(Os + r1 * 64 + col) = acc[mi][j][1];
      }
    }
    __syncwarp();
#pragma unroll
    for (int it = 0; it < 16; ++it) {
      int idx = it * 32 + lane;
      int r = idx >> 3, c8 = (idx & 7) << 3;
      size_t q = row0 + wm * 64 + r;
      if (q < pp) {
        size_t dstRow = q;
        if constexpr (TR) {
          unsigned u = (unsigned)q, iq = u / (unsigned)np;
          dstRow = (size_t)(u - iq * (unsigned)np) * (unsigned)np + iq;
        }
        *reinterpret_cast<uint4*>(t2 + dstRow * C + cBase + c8) = *reinterpret_cast<const uint4*>(Os + r * 64 + c8);
      }
    }
  }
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
               int n, int np) {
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
        if (live) *reinterpret_cast<uint32_t*>(norm8 + wrow * C + ch) = f4ToE4m3(y0 * XN_SCALE, y1 * XN_SCALE, y2 * XN_SCALE, y3 * XN_SCALE);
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

// Flash8 reading pre-scaled Q8, K8, Vt8, G8 (zero Q quantization inside kernel -> <= 80 regs -> 2 blocks/SM!)
// Uses mma8h (726.6 TF) for QK^T and mma8f (722.6 TF, FP32 accum, zero NaN!) for PV.
template <int WARPS, int BK, int MT, int RR, bool SPEC>
__global__ void __launch_bounds__(WARPS * RR * 32, 2)
flash8PreQK(const F8* __restrict__ Q8, const F8* __restrict__ K8, const F8* __restrict__ Vt8,
            const F8* __restrict__ G8, const half* __restrict__ bias, int biasStride,
            F8* __restrict__ out8, int n, int NK, int heads, size_t rows,
            size_t outRowStride, size_t outPosStride) {
#if SM89_DEV
  constexpr int D = 32, BQ = 16 * MT * WARPS, NT = WARPS * RR * 32, NTR = WARPS * 32, LDB = BK + 8;
  constexpr int KROW = D, VROW = BK;
  constexpr int KSTR = BK * KROW, VSTR = D * VROW, KV = KSTR + VSTR, BSTR = BQ * LDB * 2, STAGE = RR * KV + BSTR;
  extern __shared__ __align__(16) unsigned char smem[];
  const int W = heads * D;
  const int q0 = (int)blockIdx.x * BQ;
  const size_t perHead = (rows + RR - 1) / RR;
  const int bh = (int)blockIdx.y, h = (int)(bh / perHead);
  const size_t rBase = (size_t)(bh % perHead) * RR;
  const int tid = (int)threadIdx.x, rw = tid / NTR, tloc = tid - rw * NTR;
  const int warp = tloc >> 5, lane = tloc & 31, g = lane >> 2, tig = lane & 3;
  const size_t rl = rBase + rw;
  const bool live = rl < rows;

  auto Kst = [&](int s) { return smem + s * STAGE + rw * KV; };
  auto Vst = [&](int s) { return Kst(s) + KSTR; };
  auto Bst = [&](int s) { return reinterpret_cast<half*>(smem + s * STAGE + RR * KV); };
  auto kOff = [](int key, int c16) { return key * KROW + ((c16 ^ ((key >> 2) & 1)) << 4); };
  auto vOff = [](int dim, int k16) { return dim * VROW + ((k16 ^ ((dim >> 1) & 3)) << 4); };

  const uint8_t* kRow = reinterpret_cast<const uint8_t*>(K8) + (live ? rl : (size_t)0) * n * W + h * D;
  const uint8_t* vtRow = reinterpret_cast<const uint8_t*>(Vt8) + ((live ? rl : (size_t)0) * W + h * D) * (size_t)NK;
  const half* biasHead = bias + (size_t)h * n * biasStride;

  auto issue = [&](int j0, int st) {
    uint8_t* Ks = Kst(st); uint8_t* Vs = Vst(st); half* Bs = Bst(st);
#pragma unroll
    for (int u = tloc; u < BK * (D / 16); u += NTR) {
      int lk = u >> 1, c16 = u & 1, pos = j0 + lk;
      bool ok = live && pos < n;
      cpAsync16(Ks + kOff(lk, c16), ok ? kRow + (size_t)pos * W + (c16 << 4) : kRow, ok);
    }
#pragma unroll
    for (int u = tloc; u < D * (BK / 16); u += NTR) {
      int dim = u / (BK / 16), k16 = u % (BK / 16);
      cpAsync16(Vs + vOff(dim, k16), live ? vtRow + (size_t)dim * NK + j0 + (k16 << 4) : vtRow, live);
    }
#pragma unroll
    for (int u = tid; u < BQ * (BK / 8); u += NT) {
      int qi = u / (BK / 8), c = (u % (BK / 8)) * 8, i = q0 + qi;
      bool ok = i < n && j0 + c < n;
      cpAsync16(Bs + qi * LDB + c, ok ? biasHead + (size_t)i * biasStride + j0 + c : bias, ok);
    }
    cpCommit();
  };

  // Pre-scaled Q8 direct 32-bit loads (zero FP conversion -> saves 17 regs!)
  const uint8_t* qBase = reinterpret_cast<const uint8_t*>(Q8) + (live ? rl : (size_t)0) * n * W + h * D;
  auto q4 = [&](int i, int e) -> uint32_t {
    if (!live || i >= n) return 0u;
    return *reinterpret_cast<const uint32_t*>(qBase + (size_t)i * W + e);
  };
  uint32_t qa[MT][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    int i0 = q0 + warp * 16 * MT + mt * 16 + g, i1 = i0 + 8;
    qa[mt][0] = q4(i0, 4 * tig);      qa[mt][1] = q4(i1, 4 * tig);
    qa[mt][2] = q4(i0, 16 + 4 * tig); qa[mt][3] = q4(i1, 16 + 4 * tig);
  }

  float o[MT][D / 8][4] = {}, lsum[MT][4] = {};
  float mx[MT][2];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) mx[mt][0] = mx[mt][1] = -INFINITY;
  const int tiles = (n + BK - 1) / BK;
  issue(0, 0);
  for (int tile = 0; tile < tiles; ++tile) {
    int st = tile & 1;
    if (tile + 1 < tiles) { issue((tile + 1) * BK, st ^ 1); cpWait<1>(); } else cpWait<0>();
    __syncthreads();
    const uint8_t* Ks = Kst(st); const uint8_t* Vs = Vst(st); const half* Bs = Bst(st);
    uint32_t sh[MT][BK / 8][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const half* rowp = Bs + (warp * 16 * MT + mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * LDB + (lane >> 4) * 8;
#pragma unroll
      for (int nt = 0; nt < BK / 8; nt += 2) {
        uint32_t r4[4]; ldsm4(r4, rowp + nt * 8);
        sh[mt][nt][0] = r4[0]; sh[mt][nt][1] = r4[1]; sh[mt][nt + 1][0] = r4[2]; sh[mt][nt + 1][1] = r4[3];
      }
      if (tile == tiles - 1)
#pragma unroll
        for (int nt = 0; nt < BK / 8; ++nt) {
          int jg = tile * BK + nt * 8 + tig * 2;
          if (jg >= n)     { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFF0000u) | 0xFC00u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFF0000u) | 0xFC00u; }
          if (jg + 1 >= n) { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFFu) | 0xFC000000u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFFu) | 0xFC000000u; }
        }
    }
#pragma unroll
    for (int nt = 0; nt < BK / 8; nt += 2) {
      uint32_t kb[4];
      int qm = lane >> 3, key = nt * 8 + (qm >> 1) * 8 + (lane & 7);
      ldsm4(kb, Ks + kOff(key, qm & 1));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) { mma8h(sh[mt][nt], qa[mt], kb[0], kb[1]); mma8h(sh[mt][nt + 1], qa[mt], kb[2], kb[3]); }
    }
    __half2 hn[MT][2];
    bool full = true;
    if constexpr (SPEC) {
      bool over = false;
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        __half2 x0 = asH2(sh[mt][0][0]), x1 = asH2(sh[mt][0][1]);
#pragma unroll
        for (int nt = 1; nt < BK / 8; ++nt) { x0 = __hmax2(x0, asH2(sh[mt][nt][0])); x1 = __hmax2(x1, asH2(sh[mt][nt][1])); }
        over |= fmaxf(__low2float(x0), __high2float(x0)) > mx[mt][0] + 0.5f || fmaxf(__low2float(x1), __high2float(x1)) > mx[mt][1] + 0.5f;
      }
      full = __any_sync(~0u, over);
      if (!full) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) { hn[mt][0] = __float2half2_rn(mx[mt][0] - 8.f); hn[mt][1] = __float2half2_rn(mx[mt][1] - 8.f); }
      }
    }
    if (full) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        __half2 x0 = asH2(sh[mt][0][0]), x1 = asH2(sh[mt][0][1]);
#pragma unroll
        for (int nt = 1; nt < BK / 8; ++nt) { x0 = __hmax2(x0, asH2(sh[mt][nt][0])); x1 = __hmax2(x1, asH2(sh[mt][nt][1])); }
        float t0 = fmaxf(__low2float(x0), __high2float(x0)), t1 = fmaxf(__low2float(x1), __high2float(x1));
        t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 1)); t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 2));
        t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 1)); t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 2));
        float n0 = __half2float(__float2half(fmaxf(mx[mt][0], t0))), n1 = __half2float(__float2half(fmaxf(mx[mt][1], t1)));
        float c0 = exp2f(mx[mt][0] - n0), c1 = exp2f(mx[mt][1] - n1);
        mx[mt][0] = n0; mx[mt][1] = n1;
#pragma unroll
        for (int et = 0; et < D / 8; ++et) { o[mt][et][0] *= c0; o[mt][et][1] *= c0; o[mt][et][2] *= c1; o[mt][et][3] *= c1; }
        lsum[mt][0] *= c0; lsum[mt][1] *= c0; lsum[mt][2] *= c1; lsum[mt][3] *= c1;
        hn[mt][0] = __float2half2_rn(n0 - 8.f); hn[mt][1] = __float2half2_rn(n1 - 8.f);
      }
    }
#pragma unroll
    for (int t = 0; t < BK / 32; ++t) {
      uint32_t pa[MT][4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        auto e = [&](int nt, int hr) {
          __half2 d = __hsub2(asH2(sh[mt][nt][hr]), hn[mt][hr]);
          return e4m3x2h(ex2h2(*reinterpret_cast<uint32_t*>(&d)));
        };
        pa[mt][0] = e(4 * t, 0) | (e(4 * t + 1, 0) << 16);
        pa[mt][1] = e(4 * t, 1) | (e(4 * t + 1, 1) << 16);
        pa[mt][2] = e(4 * t + 2, 0) | (e(4 * t + 3, 0) << 16);
        pa[mt][3] = e(4 * t + 2, 1) | (e(4 * t + 3, 1) << 16);
        mma8f(lsum[mt], pa[mt], 0x38383838u, 0x38383838u);
      }
#pragma unroll
      for (int et = 0; et < D / 8; et += 2) {
        uint32_t vb[4];
        int qm = lane >> 3, dim = et * 8 + (qm >> 1) * 8 + (lane & 7);
        ldsm4(vb, Vs + vOff(dim, t * 2 + (qm & 1)));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) { mma8f(o[mt][et], pa[mt], vb[0], vb[1]); mma8f(o[mt][et + 1], pa[mt], vb[2], vb[3]); }
      }
    }
    __syncthreads();
  }
  const uint8_t* gBase = reinterpret_cast<const uint8_t*>(G8) + (live ? rl : (size_t)0) * n * W + h * D;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    int i0 = q0 + warp * 16 * MT + mt * 16 + g, i1 = i0 + 8;
    float inv0 = 1.f / lsum[mt][0], inv1 = 1.f / lsum[mt][2];
#pragma unroll
    for (int et = 0; et < D / 8; ++et) {
      int e = et * 8 + tig * 2;
      if (live && i0 < n) {
        __nv_fp8x2_e4m3 ge; ge.__x = *reinterpret_cast<const __nv_fp8x2_storage_t*>(gBase + (size_t)i0 * W + e);
        float2 a = float2(ge);
        *reinterpret_cast<unsigned short*>(out8 + rl * outRowStride + (size_t)i0 * outPosStride + h * D + e) =
          f2ToE4m3(o[mt][et][0] * inv0 * sigmH(a.x), o[mt][et][1] * inv0 * sigmH(a.y));
      }
      if (live && i1 < n) {
        __nv_fp8x2_e4m3 ge; ge.__x = *reinterpret_cast<const __nv_fp8x2_storage_t*>(gBase + (size_t)i1 * W + e);
        float2 a = float2(ge);
        *reinterpret_cast<unsigned short*>(out8 + rl * outRowStride + (size_t)i1 * outPosStride + h * D + e) =
          f2ToE4m3(o[mt][et][2] * inv1 * sigmH(a.x), o[mt][et][3] * inv1 * sigmH(a.y));
      }
    }
  }
#endif
}

// 16-bit Grid QKVGate GEMM (C = 384 -> 1536, 3 stages occ=2, 310.2 TFLOPS)
__global__ void __launch_bounds__(128, 2)
gridQkvgH16_384K(const half* __restrict__ act, const half* __restrict__ Wp, half* __restrict__ out, size_t rows) {
  constexpr int C = 384, N = 1536, NT = N / 128;
  extern __shared__ __align__(16) unsigned char smem[];
  const int t = gridDim.y > 1 ? (int)blockIdx.x : (int)(blockIdx.x % NT);
  const size_t row0 = (gridDim.y > 1 ? (size_t)blockIdx.y : (size_t)(blockIdx.x / NT)) * 128;
  uint32_t acc[4][8][2] = {};
  gemmH16Main<C>(act, Wp + (size_t)t * C * 128, row0, rows, smem, acc);
  __syncthreads();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp & 1, wn = warp >> 1;
  half* Os = reinterpret_cast<half*>(smem) + warp * 64 * 64;  // 8 KB/warp = 32 KB << 48 KB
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
  const int cBase = t * 128 + wn * 64;
#pragma unroll
  for (int it = 0; it < 16; ++it) {
    int idx = it * 32 + lane;
    int r = idx >> 3, c8 = (idx & 7) << 3;
    size_t gr = row0 + wm * 64 + r;
    if (gr < rows) *reinterpret_cast<uint4*>(out + gr * N + cBase + c8) = *reinterpret_cast<const uint4*>(Os + r * 64 + c8);
  }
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

void launchLnRows8_384(bool pairBf16, const float* pair, F8* xn8, size_t rows,
                       const float* sc, const float* of, cudaStream_t stream) {
  unsigned nb = (unsigned)((rows + 7) / 8);
  if (pairBf16) lnRows8K<384, __nv_bfloat16><<<nb, 256, 0, stream>>>(pair, xn8, rows, sc, of);
  else          lnRows8K<384, float><<<nb, 256, 0, stream>>>(pair, xn8, rows, sc, of);
}

void launchTransUp8_384(const F8* xn8, const F8* W1p, F8* gated8, size_t rows, int I,
                        float alpha, float gScale, cudaStream_t stream) {
  static thread_local bool done = false;
  smemOnce(transUp8K<384>, done, GEMM8_SMEM);
  dim3 grid = gridFor((rows + 127) / 128, I / 64);
  transUp8K<384><<<grid, 128, GEMM8_SMEM, stream>>>(xn8, W1p, gated8, rows, I, alpha, gScale);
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

void launchLnPlane8_384(bool pairBf16, bool tr, const float* pair, F8* X8, int n, int np,
                        const float* sc, const float* of, cudaStream_t stream) {
  unsigned nb = (unsigned)(((size_t)np * np + 7) / 8);
  if (tr) {
    if (pairBf16) lnPlane8K<384, __nv_bfloat16, true><<<nb, 256, 0, stream>>>(pair, X8, n, np, sc, of);
    else          lnPlane8K<384, float, true><<<nb, 256, 0, stream>>>(pair, X8, n, np, sc, of);
  } else {
    if (pairBf16) lnPlane8K<384, __nv_bfloat16, false><<<nb, 256, 0, stream>>>(pair, X8, n, np, sc, of);
    else          lnPlane8K<384, float, false><<<nb, 256, 0, stream>>>(pair, X8, n, np, sc, of);
  }
}

void launchTriInGemm8_384(bool tr, bool t2e4m3, const F8* X8, const float* mask, const F8* Wp,
                          F8* a8, F8* b8, void* t2, int n, int np, size_t cs,
                          float alpha, cudaStream_t stream) {
  constexpr int NT = 384 / 32 + 384 / 128;
  dim3 grid = gridFor(((size_t)np * np + 127) / 128, NT);
  auto go = [&](auto trTag, auto t2Tag) {
    constexpr bool TR = decltype(trTag)::value;
    using T2 = typename decltype(t2Tag)::type;
    static thread_local bool done = false;
    smemOnce(triInGemm8K<384, TR, T2>, done, GEMM8_SMEM);
    triInGemm8K<384, TR, T2><<<grid, 128, GEMM8_SMEM, stream>>>(X8, mask, Wp, a8, b8, (T2*)t2, n, np, cs, alpha);
  };
  struct TF8 { using type = F8; }; struct TH { using type = half; };
  if (tr) { if (t2e4m3) go(std::true_type{}, TF8{}); else go(std::true_type{}, TH{}); }
  else    { if (t2e4m3) go(std::false_type{}, TF8{}); else go(std::false_type{}, TH{}); }
}

void launchTriInGemmH16_384(bool tr, const half* X, const float* mask, const half* Wp,
                            __nv_bfloat16* a, __nv_bfloat16* b, half* t2, int n, int np, size_t cs,
                            cudaStream_t stream) {
  constexpr int NT = 384 / 32 + 384 / 128;
  dim3 grid = gridFor(((size_t)np * np + 127) / 128, NT);
  if (tr) {
    static thread_local bool done = false;
    smemOnce(triInGemmH16_384K<384, true>, done, GEMM16_SMEM);
    triInGemmH16_384K<384, true><<<grid, 128, GEMM16_SMEM, stream>>>(X, mask, Wp, a, b, t2, n, np, cs);
  } else {
    static thread_local bool done = false;
    smemOnce(triInGemmH16_384K<384, false>, done, GEMM16_SMEM);
    triInGemmH16_384K<384, false><<<grid, 128, GEMM16_SMEM, stream>>>(X, mask, Wp, a, b, t2, n, np, cs);
  }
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
                         int n, int np, cudaStream_t stream) {
  unsigned nb = (unsigned)(((size_t)np * np + 63) / 64);
  auto go = [&](auto tpTag, auto ptTag) {
    using TP = typename decltype(tpTag)::type;
    using PT = typename decltype(ptTag)::type;
    static thread_local bool done = false;
    smemOnce(triOutH16_384K<TP, PT>, done, TRIOUT_SMEM);
    triOutH16_384K<TP, PT><<<nb, 128, TRIOUT_SMEM, stream>>>(
      (const TP*)prod, cnScale, cnOffset, Wp, t2, pair, n, np);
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

void launchFlash8PreQ(const F8* Q8, const F8* K8, const F8* Vt8, const F8* G8, const half* bias, int biasStride,
                      F8* out8, int n, int NK, int heads, size_t rows, bool trOut, int rrMode, cudaStream_t stream) {
  const int W = heads * 32;
  const size_t oRS = trOut ? (size_t)W : (size_t)n * W;
  const size_t oPS = trOut ? (size_t)n * W : (size_t)W;
  auto go = [&](auto rrTag, auto specTag) {
    constexpr int WARPS = 4, BK = 64, MT = 1, RR = decltype(rrTag)::value, BQ = 16 * MT * WARPS;
    constexpr bool SPEC = decltype(specTag)::value;
    const int bytes = 2 * (RR * (BK * 32 + 32 * BK) + BQ * (BK + 8) * 2);
    dim3 grid((n + BQ - 1) / BQ, (unsigned)((rows + RR - 1) / RR * heads));
    static thread_local bool done = false;
    smemOnce(flash8PreQK<WARPS, BK, MT, RR, SPEC>, done, bytes);
    flash8PreQK<WARPS, BK, MT, RR, SPEC><<<grid, 32 * WARPS * RR, bytes, stream>>>(
      Q8, K8, Vt8, G8, bias, biasStride, out8, n, NK, heads, rows, oRS, oPS);
  };
  if (rrMode == 2) {
    if (n >= 1024) go(std::integral_constant<int, 2>{}, std::true_type{});
    else           go(std::integral_constant<int, 2>{}, std::false_type{});
  } else {
    if (n >= 1024) go(std::integral_constant<int, 3>{}, std::true_type{});
    else           go(std::integral_constant<int, 3>{}, std::false_type{});
  }
}

void launchGridQkvgH16_384(const half* act, const half* WqkvgH16, half* qkvgOut, size_t rows, cudaStream_t stream) {
  static thread_local bool done = false;
  smemOnce(gridQkvgH16_384K, done, GEMM16_SMEM);
  dim3 grid = gridFor((rows + 127) / 128, 12);
  gridQkvgH16_384K<<<grid, 128, GEMM16_SMEM, stream>>>(act, WqkvgH16, qkvgOut, rows);
}

}  // namespace sm89
