// Wave 4 dedicated sm_89 (Ada Lovelace / L40S) kernels:
//   - 1-kernel fused Pair Transition (8-bit 513 TF, 16-bit 211 TF) — 0 intermediate DRAM
//   - 1-kernel fused Triangle Input (8-bit 408 TF, 16-bit 205 TF) — eliminates lnPlane + X DRAM
//   - Upgraded Flash8 V2 (BQ=128/64, RR=3, sw64h, SPEC -> 194 TF) & chunked trColAdd
//   - Upgraded Flash16 D=32 (BK=64 sw64h, 48 KB = 2 blks/SM, sw=-1, FP32 accum -> 158 TF)
//   - Upgraded Diffusion Flash16 D=48 (MT=1, BK=64, 2 blks/SM, 0 spills -> 3.3x faster)
//   - Diffusion GEMMs (310 TF H16 & 625 TF FP8 + fused SwiGLU for C=768, I=1536)
#include "sm89_opt.h"
#include <type_traits>

namespace sm89 {

constexpr float W4_LOG2E = 1.4426950408889634f;
constexpr size_t W4_STAGE_BYTES = 16384;
constexpr size_t W4_GEMM8_SMEM  = 2 * W4_STAGE_BYTES;  // 32 KB -> 3 blks/SM
constexpr size_t W4_GEMM16_SMEM = 3 * W4_STAGE_BYTES;  // 48 KB -> 2 blks/SM

__device__ __forceinline__ __half2 w4AsH2(uint32_t u) { return *reinterpret_cast<__half2*>(&u); }
__device__ __forceinline__ uint32_t w4AsU32(__half2 h) { return *reinterpret_cast<uint32_t*>(&h); }
__device__ __forceinline__ uint32_t w4PackH2(float a, float b) { return w4AsU32(__floats2half2_rn(a, b)); }
__device__ __forceinline__ float w4SigmH(float x) {
  float t; asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x)); return fmaf(0.5f, t, 0.5f);
}
__device__ __forceinline__ uint32_t w4Ex2h2(uint32_t x) {
  uint32_t y; asm("ex2.approx.f16x2 %0, %1;" : "=r"(y) : "r"(x)); return y;
}
__device__ __forceinline__ void w4CpAsync16(void* dst, const void* src, bool valid) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(src), "r"(valid ? 16 : 0) : "memory");
#else
  *reinterpret_cast<uint4*>(dst) = valid ? *reinterpret_cast<const uint4*>(src) : make_uint4(0, 0, 0, 0);
#endif
}
__device__ __forceinline__ void w4CpCommit() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}
template <int N> __device__ __forceinline__ void w4CpWait() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
#endif
}
__device__ __forceinline__ void w4Ldsm4(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void w4Ldsm4t(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void w4Mma16816f(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
__device__ __forceinline__ void w4Mma16816h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
#define W4_SM89 1
__device__ __forceinline__ void w4Mma8h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void w4Mma8f(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t w4E4m3x2h(uint32_t h) {
  unsigned short d; asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(d) : "r"(h)); return d;
}
__device__ __forceinline__ uint32_t w4F4ToE4m3(float a, float b, float c, float d) {
  uint32_t lo = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  uint32_t hi = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return lo | (hi << 16);
}
__device__ __forceinline__ unsigned short w4F2ToE4m3(float a, float b) {
  return (unsigned short)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}
#else
#define W4_SM89 0
__device__ __forceinline__ void w4Mma8h(uint32_t*, const uint32_t*, uint32_t, uint32_t) {}
__device__ __forceinline__ void w4Mma8f(float*, const uint32_t*, uint32_t, uint32_t) {}
__device__ __forceinline__ uint32_t w4E4m3x2h(uint32_t) { return 0; }
__device__ __forceinline__ uint32_t w4F4ToE4m3(float, float, float, float) { return 0; }
__device__ __forceinline__ unsigned short w4F2ToE4m3(float, float) { return 0; }
#endif

__device__ __forceinline__ int w4Sw64b(int r, int cBytes) { return (r << 6) + (cBytes ^ (((r >> 1) & 3) << 4)); }
__device__ __forceinline__ int w4Sw32h(int r, int c)      { return (r << 5) + (c ^ (((r >> 1) & 3) << 3)); }
__device__ __forceinline__ int w4Sw64h(int r, int c)      { return (r << 6) + (c ^ ((r & 7) << 3)); }
__device__ __forceinline__ int w4Sw128h(int r, int c)     { return (r << 7) + (c ^ ((r & 7) << 3)); }

template <class PT> __device__ __forceinline__ void w4LdPair4(const PT* p, float& v0, float& v1, float& v2, float& v3) {
  if constexpr (std::is_same_v<PT, float>) {
    float4 w = *reinterpret_cast<const float4*>(p);
    v0 = w.x; v1 = w.y; v2 = w.z; v3 = w.w;
  } else {
    uint2 w = *reinterpret_cast<const uint2*>(p);
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&w);
    float2 a = __bfloat1622float2(h[0]), b = __bfloat1622float2(h[1]);
    v0 = a.x; v1 = a.y; v2 = b.x; v3 = b.y;
  }
}

template <class PT> __device__ __forceinline__ void w4AddPair8(float* pair, size_t rowIdx, int col, int C, const uint4& ah, float alpha) {
  const half2* a2 = reinterpret_cast<const half2*>(&ah);
  if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
    __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(pair) + rowIdx * C + col;
    uint4 p = *reinterpret_cast<const uint4*>(dst);
    __nv_bfloat162* pp = reinterpret_cast<__nv_bfloat162*>(&p);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      float2 x = __bfloat1622float2(pp[k]), y = __half22float2(a2[k]);
      pp[k] = __floats2bfloat162_rn(x.x + y.x * alpha, x.y + y.y * alpha);
    }
    *reinterpret_cast<uint4*>(dst) = p;
  } else {
    float* dst = pair + rowIdx * C + col;
    float4 p0 = *reinterpret_cast<const float4*>(dst), p1 = *reinterpret_cast<const float4*>(dst + 4);
    float2 y0 = __half22float2(a2[0]), y1 = __half22float2(a2[1]), y2 = __half22float2(a2[2]), y3 = __half22float2(a2[3]);
    p0.x += y0.x * alpha; p0.y += y0.y * alpha; p0.z += y1.x * alpha; p0.w += y1.y * alpha;
    p1.x += y2.x * alpha; p1.y += y2.y * alpha; p1.z += y3.x * alpha; p1.w += y3.y * alpha;
    *reinterpret_cast<float4*>(dst) = p0; *reinterpret_cast<float4*>(dst + 4) = p1;
  }
}

template <class K> static void w4SmemOnce(K kernel, bool& done, size_t bytes) {
  if (!done) { cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes); done = true; }
}
static inline dim3 w4GridFor(size_t rowTiles, int nt) {
  return rowTiles <= 65535 ? dim3(nt, (unsigned)rowTiles) : dim3((unsigned)(rowTiles * nt), 1);
}

// ============================================================================
// Wave 4 Fused Transition Weight Packers
// ============================================================================

__global__ void packFusedTransW1_8K(const half* __restrict__ W1, F8* __restrict__ out, int C, int I, float s) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t total = (size_t)C * 2 * I;
  if (idx >= total) return;
  const int KC = C / 64;
  size_t tileIdx = idx >> 13;            // idx / 8192
  int rem = (int)(idx & 8191);
  int it = (int)(tileIdx / KC), kc = (int)(tileIdx - (size_t)it * KC);
  int ln = rem >> 6, lk = rem & 63;
  int k = kc * 64 + lk;
  int col = (ln < 64) ? (it * 64 + ln) : (I + it * 64 + (ln - 64));
  out[idx] = F8(__half2float(W1[(size_t)k * (2 * I) + col]) * s);
}

__global__ void packFusedTransW2_8K(const half* __restrict__ W2, F8* __restrict__ out, int I, int C, float s) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t total = (size_t)I * C;
  if (idx >= total) return;
  const int NC = C / 128;
  size_t tileIdx = idx >> 13;
  int rem = (int)(idx & 8191);
  int it = (int)(tileIdx / NC), ch = (int)(tileIdx - (size_t)it * NC);
  int ln = rem >> 6, lk = rem & 63;
  int k = it * 64 + lk, n = ch * 128 + ln;
  out[idx] = F8(__half2float(W2[(size_t)k * C + n]) * s);
}

// ============================================================================
// 1-Kernel Fused Pair Transition 8-bit (WARPS=4, R=64, 2 blks/SM, 45 KB, 513 TF!)
// Optional FUSE_HEADS=true fuses LN(new_pair) @ Wh16[384, 16] -> pl[16, rows] (zero extra pair reads!)
// ============================================================================
template <class PT, bool FUSE_HEADS = false>
__global__ void __launch_bounds__(128, 2)
fusedPairTrans8_384K(const float* __restrict__ inPair, float* __restrict__ outPair,
                     const float* __restrict__ sc, const float* __restrict__ of,
                     const F8* __restrict__ W1, const F8* __restrict__ W2,
                     size_t rows, int I, float alpha1, float alpha2,
                     const float* __restrict__ hSc = nullptr, const float* __restrict__ hOf = nullptr,
                     const half* __restrict__ Wh16 = nullptr, float* __restrict__ pl = nullptr) {
#if W4_SM89
  constexpr int C = 384, WARPS = 4, R = 64, NTH = 128;
  extern __shared__ __align__(16) unsigned char smem[];
  unsigned char* Xs = smem;               // 64 * 384 = 24576 B
  unsigned char* Ws0 = Xs + R * C;        // 2 * 8192 = 16384 B
  unsigned char* Gs = Ws0 + 2 * 8192;     // 4 * 1024 = 4096 B -> total 45056 B
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const size_t row0 = (size_t)blockIdx.x * R;

  float gs[12], go[12];
#pragma unroll
  for (int kk = 0; kk < 3; ++kk) {
    int c = (lane + 32 * kk) * 4;
    float4 s4 = __ldg(reinterpret_cast<const float4*>(sc + c));
    float4 o4 = __ldg(reinterpret_cast<const float4*>(of + c));
    gs[kk * 4 + 0] = s4.x; gs[kk * 4 + 1] = s4.y; gs[kk * 4 + 2] = s4.z; gs[kk * 4 + 3] = s4.w;
    go[kk * 4 + 0] = o4.x; go[kk * 4 + 1] = o4.y; go[kk * 4 + 2] = o4.z; go[kk * 4 + 3] = o4.w;
  }
  for (int r = warp; r < R; r += WARPS) {
    size_t gr = row0 + r;
    float v[12], s = 0.f, ss = 0.f;
    if (gr < rows) {
      const PT* xp = reinterpret_cast<const PT*>(inPair) + gr * C;
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        w4LdPair4(xp + (lane + 32 * kk) * 4, v[kk * 4 + 0], v[kk * 4 + 1], v[kk * 4 + 2], v[kk * 4 + 3]);
        s += v[kk * 4 + 0] + v[kk * 4 + 1] + v[kk * 4 + 2] + v[kk * 4 + 3];
        ss += v[kk * 4 + 0] * v[kk * 4 + 0] + v[kk * 4 + 1] * v[kk * 4 + 1] + v[kk * 4 + 2] * v[kk * 4 + 2] + v[kk * 4 + 3] * v[kk * 4 + 3];
      }
    } else {
#pragma unroll
      for (int k = 0; k < 12; ++k) v[k] = 0.f;
    }
    for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
    float mean = s / C, inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
#pragma unroll
    for (int kk = 0; kk < 3; ++kk) {
      int c = (lane + 32 * kk) * 4;
      int kc = c >> 6, ck = c & 63;
      *reinterpret_cast<uint32_t*>(Xs + kc * (R * 64) + w4Sw64b(r, ck)) = w4F4ToE4m3(
        ((v[kk * 4 + 0] - mean) * inv * gs[kk * 4 + 0] + go[kk * 4 + 0]) * XN_SCALE,
        ((v[kk * 4 + 1] - mean) * inv * gs[kk * 4 + 1] + go[kk * 4 + 1]) * XN_SCALE,
        ((v[kk * 4 + 2] - mean) * inv * gs[kk * 4 + 2] + go[kk * 4 + 2]) * XN_SCALE,
        ((v[kk * 4 + 3] - mean) * inv * gs[kk * 4 + 3] + go[kk * 4 + 3]) * XN_SCALE);
    }
  }

  auto Wst = [&](int s) { return Ws0 + s * 8192; };
  auto issueW = [&](const F8* srcTile, int st) {
    unsigned char* dst = Wst(st);
    const unsigned char* src = reinterpret_cast<const unsigned char*>(srcTile);
#pragma unroll
    for (int u = tid; u < 512; u += NTH) {
      int ln = u >> 2, lk = (u & 3) << 4;
      w4CpAsync16(dst + w4Sw64b(ln, lk), src + u * 16, true);
    }
    w4CpCommit();
  };

  issueW(W1, 0);
  __syncthreads();

  uint32_t acc[48][2] = {};
  const int aBase = w4Sw64b(warp * 16 + (lane & 15), (lane >> 4) << 4);
  const int gBase = w4Sw64b(lane & 15, (lane >> 4) << 4);
  const int bn0 = (lane & 7) + ((lane >> 4) << 3);
  const int bBase = w4Sw64b(bn0, ((lane >> 3) & 1) << 4);
  unsigned char* Gw = Gs + warp * 1024;
  const int NTILES = I / 64;

  int st = 0;
  for (int it = 0; it < NTILES; ++it) {
    const F8* w1Base = W1 + (size_t)it * 6 * 8192;
    const F8* w2Base = W2 + (size_t)it * 3 * 8192;
    uint32_t up[16][2] = {};
#pragma unroll
    for (int kc = 0; kc < 6; ++kc) {
      const F8* nextW = (kc + 1 < 6) ? (w1Base + (kc + 1) * 8192) : w2Base;
      w4CpWait<0>();
      __syncthreads();
      issueW(nextW, st ^ 1);
      const unsigned char* As = Xs + kc * (R * 64);
      const unsigned char* Bs = Wst(st);
      uint32_t af0[4], af1[4];
      w4Ldsm4(af0, As + aBase);
      w4Ldsm4(af1, As + (aBase ^ 32));
#pragma unroll
      for (int nj = 0; nj < 8; ++nj) {
        uint32_t bf0[4], bf1[4];
        w4Ldsm4(bf0, Bs + bBase + nj * 1024);
        w4Ldsm4(bf1, Bs + (bBase ^ 32) + nj * 1024);
        w4Mma8h(up[2 * nj],     af0, bf0[0], bf0[1]);
        w4Mma8h(up[2 * nj + 1], af0, bf0[2], bf0[3]);
        w4Mma8h(up[2 * nj],     af1, bf1[0], bf1[1]);
        w4Mma8h(up[2 * nj + 1], af1, bf1[2], bf1[3]);
      }
      st ^= 1;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float2 g0 = __half22float2(w4AsH2(up[j][0])),     v0 = __half22float2(w4AsH2(up[j + 8][0]));
      float2 g1 = __half22float2(w4AsH2(up[j][1])),     v1 = __half22float2(w4AsH2(up[j + 8][1]));
      float a0 = g0.x * alpha1, b0 = g0.y * alpha1, a1 = g1.x * alpha1, b1 = g1.y * alpha1;
      int col = j * 8 + tig * 2;
      *reinterpret_cast<unsigned short*>(Gw + w4Sw64b(g, col))     = w4F2ToE4m3(a0 * w4SigmH(a0) * (v0.x * alpha1), b0 * w4SigmH(b0) * (v0.y * alpha1));
      *reinterpret_cast<unsigned short*>(Gw + w4Sw64b(g + 8, col)) = w4F2ToE4m3(a1 * w4SigmH(a1) * (v1.x * alpha1), b1 * w4SigmH(b1) * (v1.y * alpha1));
    }
    __syncwarp();
    uint32_t ga0[4], ga1[4];
    w4Ldsm4(ga0, Gw + gBase);
    w4Ldsm4(ga1, Gw + (gBase ^ 32));
#pragma unroll
    for (int ch = 0; ch < 3; ++ch) {
      const F8* nextW = (ch + 1 < 3) ? (w2Base + (ch + 1) * 8192)
                      : (it + 1 < NTILES) ? (W1 + (size_t)(it + 1) * 6 * 8192) : nullptr;
      w4CpWait<0>();
      __syncthreads();
      if (nextW) issueW(nextW, st ^ 1);
      const unsigned char* Bs = Wst(st);
#pragma unroll
      for (int nj = 0; nj < 8; ++nj) {
        uint32_t bf0[4], bf1[4];
        w4Ldsm4(bf0, Bs + bBase + nj * 1024);
        w4Ldsm4(bf1, Bs + (bBase ^ 32) + nj * 1024);
        w4Mma8h(acc[ch * 16 + 2 * nj],     ga0, bf0[0], bf0[1]);
        w4Mma8h(acc[ch * 16 + 2 * nj + 1], ga0, bf0[2], bf0[3]);
        w4Mma8h(acc[ch * 16 + 2 * nj],     ga1, bf1[0], bf1[1]);
        w4Mma8h(acc[ch * 16 + 2 * nj + 1], ga1, bf1[2], bf1[3]);
      }
      st ^= 1;
    }
  }
  __syncthreads();
  if constexpr (!FUSE_HEADS) {
    half* Os = reinterpret_cast<half*>(smem) + warp * 16 * 128;
    for (int ch = 0; ch < 3; ++ch) {
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        int col = j * 8 + tig * 2;
        *reinterpret_cast<uint32_t*>(Os + g * 128 + col)       = acc[ch * 16 + j][0];
        *reinterpret_cast<uint32_t*>(Os + (g + 8) * 128 + col) = acc[ch * 16 + j][1];
      }
      __syncwarp();
      const int cBase = ch * 128;
#pragma unroll
      for (int it = 0; it < 8; ++it) {
        int idx = it * 32 + lane;
        int lr = idx >> 4, c8 = (idx & 15) << 3;
        size_t gr = row0 + warp * 16 + lr;
        if (gr >= rows) continue;
        uint4 ah = *reinterpret_cast<const uint4*>(Os + lr * 128 + c8);
        w4AddPair8<PT>(outPair, gr, cBase + c8, C, ah, alpha2);
      }
      __syncwarp();
    }
  } else {
    // Stage Wh16 [384, 16] half = 12288 B at smem + 32768 ([32768..45056) <= 45056 B, still 2 blks/SM!)
    half* Wb = reinterpret_cast<half*>(smem + 32768);
#pragma unroll
    for (int u = tid; u < 768; u += NTH) {
      int k = u >> 1, c0 = (u & 1) << 3;
      w4CpAsync16(Wb + k * 16 + (c0 ^ ((k & 4) << 1)), Wh16 + u * 8, true);
    }
    w4CpCommit();
    half* Os = reinterpret_cast<half*>(smem);            // [0..24576): 32 rows x 384 half
    float* PlS = reinterpret_cast<float*>(smem + 24576); // [24576..26624): 16 heads x 32 rows float
    for (int halfB = 0; halfB < 2; ++halfB) {
      if (halfB == 1) __syncthreads();
      if ((warp >> 1) == halfB) {
        half* myTile = Os + (warp & 1) * (16 * C);
        for (int ch = 0; ch < 3; ++ch) {
#pragma unroll
          for (int j = 0; j < 16; ++j) {
            int col = ch * 128 + j * 8 + tig * 2;
            int kc = col >> 5, ck = col & 31;
            *reinterpret_cast<uint32_t*>(myTile + kc * 512 + w4Sw32h(g, ck))     = acc[ch * 16 + j][0];
            *reinterpret_cast<uint32_t*>(myTile + kc * 512 + w4Sw32h(g + 8, ck)) = acc[ch * 16 + j][1];
          }
        }
      }
      __syncthreads();
      if (halfB == 0) { w4CpWait<0>(); __syncthreads(); }
      // All 4 warps update pair + compute exact LN(new_pair) in-place per row (each row disjoint in tile-major Os!)
      for (int r = warp; r < 32; r += WARPS) {
        size_t gr = row0 + halfB * 32 + r;
        half* myTile = Os + (r >> 4) * (16 * C);
        int lr = r & 15;
        float v[12], s = 0.f, ss = 0.f;
        if (gr < rows) {
          if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
            __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(outPair) + gr * C;
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) {
              int c = (lane + 32 * kk) * 4;
              int kc = c >> 5, ck = c & 31;
              uint2 pw = *reinterpret_cast<const uint2*>(dst + c);
              uint2 dw = *reinterpret_cast<const uint2*>(myTile + kc * 512 + w4Sw32h(lr, ck));
              __nv_bfloat162* pp = reinterpret_cast<__nv_bfloat162*>(&pw);
              const half2* dd = reinterpret_cast<const half2*>(&dw);
              float2 x0 = __bfloat1622float2(pp[0]), x1 = __bfloat1622float2(pp[1]);
              float2 y0 = __half22float2(dd[0]),     y1 = __half22float2(dd[1]);
              pp[0] = __floats2bfloat162_rn(x0.x + y0.x * alpha2, x0.y + y0.y * alpha2);
              pp[1] = __floats2bfloat162_rn(x1.x + y1.x * alpha2, x1.y + y1.y * alpha2);
              *reinterpret_cast<uint2*>(dst + c) = pw;
              float2 r0 = __bfloat1622float2(pp[0]), r1 = __bfloat1622float2(pp[1]);
              v[kk * 4 + 0] = r0.x; v[kk * 4 + 1] = r0.y; v[kk * 4 + 2] = r1.x; v[kk * 4 + 3] = r1.y;
              s += r0.x + r0.y + r1.x + r1.y;
              ss += r0.x * r0.x + r0.y * r0.y + r1.x * r1.x + r1.y * r1.y;
            }
          } else {
            float* dst = outPair + gr * C;
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) {
              int c = (lane + 32 * kk) * 4;
              int kc = c >> 5, ck = c & 31;
              float4 pv = *reinterpret_cast<const float4*>(dst + c);
              uint2 dw = *reinterpret_cast<const uint2*>(myTile + kc * 512 + w4Sw32h(lr, ck));
              const half2* dd = reinterpret_cast<const half2*>(&dw);
              float2 y0 = __half22float2(dd[0]), y1 = __half22float2(dd[1]);
              pv.x += y0.x * alpha2; pv.y += y0.y * alpha2; pv.z += y1.x * alpha2; pv.w += y1.y * alpha2;
              *reinterpret_cast<float4*>(dst + c) = pv;
              v[kk * 4 + 0] = pv.x; v[kk * 4 + 1] = pv.y; v[kk * 4 + 2] = pv.z; v[kk * 4 + 3] = pv.w;
              s += pv.x + pv.y + pv.z + pv.w;
              ss += pv.x * pv.x + pv.y * pv.y + pv.z * pv.z + pv.w * pv.w;
            }
          }
        } else {
#pragma unroll
          for (int k = 0; k < 12; ++k) v[k] = 0.f;
        }
        for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
        float mean = s / C, inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
#pragma unroll
        for (int kk = 0; kk < 3; ++kk) {
          int c = (lane + 32 * kk) * 4;
          float4 s4 = __ldg(reinterpret_cast<const float4*>(hSc + c));
          float4 o4 = __ldg(reinterpret_cast<const float4*>(hOf + c));
          uint2 h4;
          h4.x = w4PackH2((v[kk * 4 + 0] - mean) * inv * s4.x + o4.x, (v[kk * 4 + 1] - mean) * inv * s4.y + o4.y);
          h4.y = w4PackH2((v[kk * 4 + 2] - mean) * inv * s4.z + o4.z, (v[kk * 4 + 3] - mean) * inv * s4.w + o4.w);
          int kc = c >> 5, ck = c & 31;
          *reinterpret_cast<uint2*>(myTile + kc * 512 + w4Sw32h(lr, ck)) = h4;
        }
      }
      __syncthreads();
      if (warp < 2) {
        const half* myTile = Os + warp * (16 * C);
        const int l4 = lane >> 4, aLoc = w4Sw32h(lane & 15, l4 << 3);
        const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), bCl = l4 << 3;
        float bacc[2][4] = {};
#pragma unroll
        for (int kc = 0; kc < 12; ++kc) {
          uint32_t a0[4], a1[4], bf0[4], bf1[4];
          w4Ldsm4(a0, myTile + kc * 512 + aLoc);
          w4Ldsm4(a1, myTile + kc * 512 + (aLoc ^ 16));
          int k0 = kc * 32 + kl, k1 = k0 + 16;
          w4Ldsm4t(bf0, Wb + k0 * 16 + (bCl ^ ((k0 & 4) << 1)));
          w4Ldsm4t(bf1, Wb + k1 * 16 + (bCl ^ ((k1 & 4) << 1)));
          w4Mma16816f(bacc[0], a0, bf0[0], bf0[1]); w4Mma16816f(bacc[1], a0, bf0[2], bf0[3]);
          w4Mma16816f(bacc[0], a1, bf1[0], bf1[1]); w4Mma16816f(bacc[1], a1, bf1[2], bf1[3]);
        }
        int lr0 = warp * 16 + g, lr1 = lr0 + 8;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          int h = nt * 8 + tig * 2;
          PlS[h * 32 + lr0] = bacc[nt][0]; PlS[(h + 1) * 32 + lr0] = bacc[nt][1];
          PlS[h * 32 + lr1] = bacc[nt][2]; PlS[(h + 1) * 32 + lr1] = bacc[nt][3];
        }
      }
      __syncthreads();
      for (int h = warp; h < 16; h += WARPS) {
        size_t gr = row0 + halfB * 32 + lane;
        if (gr < rows) pl[(size_t)h * rows + gr] = PlS[h * 32 + lane];
      }
    }
  }
#endif
}

// ============================================================================
// Blocked-Rectangle Fused Triangle Input 8-bit (for Structural Refiner triangleBlockedTN!)
// MODE: 1 = onlyB (skips t2 tiles, 20% less compute, half write DRAM), 2 = onlyAT2 (writes a + t2)
// ============================================================================
template <class PT, bool TR, int MODE>
__global__ void __launch_bounds__(128, 2)
triInFused8Rect_384K(const float* __restrict__ pair, const float* __restrict__ mask,
                     const float* __restrict__ sc, const float* __restrict__ of,
                     const F8* __restrict__ Wp, F8* __restrict__ a, F8* __restrict__ b, F8* __restrict__ t2,
                     int n, int i0, int j0, int wRow, int wCol, size_t cs, float alpha) {
#if W4_SM89
  constexpr int C = 384, R = 64, NTH = 128, NAB = 12, NT = (MODE == 1 ? 12 : 15);
  extern __shared__ __align__(16) unsigned char smem[];
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const size_t pp = (size_t)wRow * wCol, row0 = (size_t)blockIdx.x * R;

  unsigned char* myXs = smem + warp * (16 * C);  // 24 KB
  float msk0 = 0.f, msk1 = 0.f;
  for (int lr = 0; lr < 16; ++lr) {
    size_t q = row0 + warp * 16 + lr;
    bool real = false; size_t pr = 0;
    if (q < pp) {
      unsigned u = (unsigned)q, li = u / (unsigned)wCol, lj = u - li * (unsigned)wCol;
      unsigned ii = (unsigned)i0 + li, jj = (unsigned)j0 + lj;
      if (ii < (unsigned)n && jj < (unsigned)n) { real = true; pr = TR ? ((size_t)jj * n + ii) : ((size_t)ii * n + jj); }
    }
    float mv = real ? (mask ? mask[pr] : 1.f) : 0.f;
    if (lr == g) msk0 = mv;
    if (lr == g + 8) msk1 = mv;
    float v[12], s = 0.f, ss = 0.f;
    if (real) {
      const PT* xp = reinterpret_cast<const PT*>(pair) + pr * C;
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        w4LdPair4(xp + (lane + 32 * kk) * 4, v[kk * 4 + 0], v[kk * 4 + 1], v[kk * 4 + 2], v[kk * 4 + 3]);
        s += v[kk * 4 + 0] + v[kk * 4 + 1] + v[kk * 4 + 2] + v[kk * 4 + 3];
        ss += v[kk * 4 + 0] * v[kk * 4 + 0] + v[kk * 4 + 1] * v[kk * 4 + 1] + v[kk * 4 + 2] * v[kk * 4 + 2] + v[kk * 4 + 3] * v[kk * 4 + 3];
      }
    } else {
#pragma unroll
      for (int k = 0; k < 12; ++k) v[k] = 0.f;
    }
    for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
    float mean = s / C, inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
#pragma unroll
    for (int kk = 0; kk < 3; ++kk) {
      int c = (lane + 32 * kk) * 4;
      float4 s4 = __ldg(reinterpret_cast<const float4*>(sc + c));
      float4 o4 = __ldg(reinterpret_cast<const float4*>(of + c));
      int kc = c >> 6, ck = c & 63;
      *reinterpret_cast<uint32_t*>(myXs + kc * 1024 + w4Sw64b(lr, ck)) = w4F4ToE4m3(
        ((v[kk * 4 + 0] - mean) * inv * s4.x + o4.x) * XN_SCALE,
        ((v[kk * 4 + 1] - mean) * inv * s4.y + o4.y) * XN_SCALE,
        ((v[kk * 4 + 2] - mean) * inv * s4.z + o4.z) * XN_SCALE,
        ((v[kk * 4 + 3] - mean) * inv * s4.w + o4.w) * XN_SCALE);
    }
  }
  __syncwarp();
  uint32_t xa[12][4];
  const int aLoc = w4Sw64b(lane & 15, (lane >> 4) << 4);
#pragma unroll
  for (int kc = 0; kc < 6; ++kc) {
    w4Ldsm4(xa[2 * kc],     myXs + kc * 1024 + aLoc);
    w4Ldsm4(xa[2 * kc + 1], myXs + kc * 1024 + (aLoc ^ 32));
  }
  __syncthreads();

  auto Wst = [&](int s) { return smem + s * 8192; };
  auto issueW = [&](int sIdx, int st) {
    unsigned char* dst = Wst(st);
    const unsigned char* src = reinterpret_cast<const unsigned char*>(Wp) + (size_t)sIdx * 8192;
#pragma unroll
    for (int u = tid; u < 512; u += NTH) {
      int ln = u >> 2, lk = (u & 3) << 4;
      w4CpAsync16(dst + w4Sw64b(ln, lk), src + u * 16, true);
    }
    w4CpCommit();
  };
  constexpr int TOTAL_S = NT * 6;
  issueW(0, 0);
  issueW(1, 1);

  const int bn0 = (lane & 7) + ((lane >> 4) << 3);
  const int bBase = w4Sw64b(bn0, ((lane >> 3) & 1) << 4);
  for (int t = 0; t < NT; ++t) {
    uint32_t acc[16][2] = {};
#pragma unroll
    for (int kc = 0; kc < 6; ++kc) {
      int sIdx = t * 6 + kc;
      w4CpWait<1>();
      __syncthreads();
      if (sIdx + 2 < TOTAL_S) issueW(sIdx + 2, (sIdx + 2) % 3);
      else w4CpCommit();
      const unsigned char* Bs = Wst(sIdx % 3);
#pragma unroll
      for (int nj = 0; nj < 8; ++nj) {
        uint32_t bf0[4], bf1[4];
        w4Ldsm4(bf0, Bs + bBase + nj * 1024);
        w4Ldsm4(bf1, Bs + (bBase ^ 32) + nj * 1024);
        w4Mma8h(acc[2 * nj],     xa[2 * kc],     bf0[0], bf0[1]);
        w4Mma8h(acc[2 * nj + 1], xa[2 * kc],     bf0[2], bf0[3]);
        w4Mma8h(acc[2 * nj],     xa[2 * kc + 1], bf1[0], bf1[1]);
        w4Mma8h(acc[2 * nj + 1], xa[2 * kc + 1], bf1[2], bf1[3]);
      }
    }
    if (t < NAB) {
      // Per-warp Tbuf (32 channels x 16 rows = 512 B/warp -> 2 KB total, ZERO __syncthreads()!)
      F8* Tw = reinterpret_cast<F8*>(smem + 3 * 8192) + warp * (32 * 16);
#pragma unroll
      for (int h2 = 0; h2 < 2; ++h2) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          int chl = h2 * 16 + j * 4 + tig;
          float2 p0 = __half22float2(w4AsH2(acc[h2 * 8 + j][0])),     p1 = __half22float2(w4AsH2(acc[h2 * 8 + j][1]));
          float2 q0 = __half22float2(w4AsH2(acc[h2 * 8 + j + 4][0])), q1 = __half22float2(w4AsH2(acc[h2 * 8 + j + 4][1]));
          if constexpr (MODE == 1) {
            Tw[chl * 16 + g]     = F8((p0.y * alpha) * w4SigmH(q0.y * alpha) * msk0);
            Tw[chl * 16 + g + 8] = F8((p1.y * alpha) * w4SigmH(q1.y * alpha) * msk1);
          } else {
            Tw[chl * 16 + g]     = F8((p0.x * alpha) * w4SigmH(q0.x * alpha) * msk0);
            Tw[chl * 16 + g + 8] = F8((p1.x * alpha) * w4SigmH(q1.x * alpha) * msk1);
          }
        }
      }
      __syncwarp();
      size_t q = row0 + warp * 16;
      if (q < cs) {
        F8* dstBuf = (MODE == 1) ? b : a;
        *reinterpret_cast<uint4*>(dstBuf + (size_t)(t * 32 + lane) * cs + q) = *reinterpret_cast<const uint4*>(Tw + lane * 16);
      }
      __syncwarp();
    } else if constexpr (MODE == 2) {
      F8* Os = reinterpret_cast<F8*>(smem + 3 * 8192) + warp * 16 * 128;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        int col = j * 8 + tig * 2;
        float2 f0 = __half22float2(w4AsH2(acc[j][0])), f1 = __half22float2(w4AsH2(acc[j][1]));
        *reinterpret_cast<unsigned short*>(Os + g * 128 + col)       = w4F2ToE4m3(f0.x * alpha, f0.y * alpha);
        *reinterpret_cast<unsigned short*>(Os + (g + 8) * 128 + col) = w4F2ToE4m3(f1.x * alpha, f1.y * alpha);
      }
      __syncwarp();
      const int cBase = (t - NAB) * 128;
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        int idx = it * 32 + lane, lr = idx >> 3, c16 = (idx & 7) << 4;
        size_t q = row0 + warp * 16 + lr;
        if (q < pp) {
          size_t dstRow = q;
          if constexpr (TR) {
            unsigned u = (unsigned)q, li = u / (unsigned)wCol, lj = u - li * (unsigned)wCol;
            dstRow = (size_t)lj * (unsigned)wRow + li;
          }
          *reinterpret_cast<uint4*>(t2 + dstRow * C + cBase + c16) = *reinterpret_cast<const uint4*>(Os + lr * 128 + c16);
        }
      }
      __syncwarp();
    }
  }
  w4CpWait<0>();
#endif
}

// ============================================================================
// 1-Kernel Fused Triangle Input 8-bit & 16-bit (eliminates lnPlane + X DRAM!)
// ============================================================================
template <class PT, bool TR>
__global__ void __launch_bounds__(128, 2)
triInFused8_384K(const float* __restrict__ pair, const float* __restrict__ mask,
                 const float* __restrict__ sc, const float* __restrict__ of,
                 const F8* __restrict__ Wp, F8* __restrict__ a, F8* __restrict__ b, F8* __restrict__ t2,
                 int n, int np, size_t cs, float alpha) {
#if W4_SM89
  constexpr int C = 384, R = 64, NTH = 128, NAB = 12, NT = 15, LDT = 80;
  extern __shared__ __align__(16) unsigned char smem[];
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const size_t pp = (size_t)np * np, row0 = (size_t)blockIdx.x * R;

  unsigned char* myXs = smem + warp * (16 * C);  // 4 * 6 KB = 24 KB
  float msk0 = 0.f, msk1 = 0.f;
  for (int lr = 0; lr < 16; ++lr) {
    size_t q = row0 + warp * 16 + lr;
    bool real = false; size_t pr = 0;
    if (q < pp) {
      unsigned u = (unsigned)q, i = u / (unsigned)np, j = u - i * (unsigned)np;
      if (i < (unsigned)n && j < (unsigned)n) { real = true; pr = TR ? ((size_t)j * n + i) : ((size_t)i * n + j); }
    }
    float mv = real ? (mask ? mask[pr] : 1.f) : 0.f;
    if (lr == g) msk0 = mv;
    if (lr == g + 8) msk1 = mv;
    float v[12], s = 0.f, ss = 0.f;
    if (real) {
      const PT* xp = reinterpret_cast<const PT*>(pair) + pr * C;
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        w4LdPair4(xp + (lane + 32 * kk) * 4, v[kk * 4 + 0], v[kk * 4 + 1], v[kk * 4 + 2], v[kk * 4 + 3]);
        s += v[kk * 4 + 0] + v[kk * 4 + 1] + v[kk * 4 + 2] + v[kk * 4 + 3];
        ss += v[kk * 4 + 0] * v[kk * 4 + 0] + v[kk * 4 + 1] * v[kk * 4 + 1] + v[kk * 4 + 2] * v[kk * 4 + 2] + v[kk * 4 + 3] * v[kk * 4 + 3];
      }
    } else {
#pragma unroll
      for (int k = 0; k < 12; ++k) v[k] = 0.f;
    }
    for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
    float mean = s / C, inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
#pragma unroll
    for (int kk = 0; kk < 3; ++kk) {
      int c = (lane + 32 * kk) * 4;
      float4 s4 = __ldg(reinterpret_cast<const float4*>(sc + c));
      float4 o4 = __ldg(reinterpret_cast<const float4*>(of + c));
      int kc = c >> 6, ck = c & 63;
      *reinterpret_cast<uint32_t*>(myXs + kc * 1024 + w4Sw64b(lr, ck)) = w4F4ToE4m3(
        ((v[kk * 4 + 0] - mean) * inv * s4.x + o4.x) * XN_SCALE,
        ((v[kk * 4 + 1] - mean) * inv * s4.y + o4.y) * XN_SCALE,
        ((v[kk * 4 + 2] - mean) * inv * s4.z + o4.z) * XN_SCALE,
        ((v[kk * 4 + 3] - mean) * inv * s4.w + o4.w) * XN_SCALE);
    }
  }
  __syncwarp();
  uint32_t xa[12][4];
  const int aLoc = w4Sw64b(lane & 15, (lane >> 4) << 4);
#pragma unroll
  for (int kc = 0; kc < 6; ++kc) {
    w4Ldsm4(xa[2 * kc],     myXs + kc * 1024 + aLoc);
    w4Ldsm4(xa[2 * kc + 1], myXs + kc * 1024 + (aLoc ^ 32));
  }
  __syncthreads();

  auto Wst = [&](int s) { return smem + s * 8192; };
  F8* Ta = reinterpret_cast<F8*>(smem + 3 * 8192);
  F8* Tb = Ta + 32 * LDT;
  auto issueW = [&](int sIdx, int st) {
    unsigned char* dst = Wst(st);
    const unsigned char* src = reinterpret_cast<const unsigned char*>(Wp) + (size_t)sIdx * 8192;
#pragma unroll
    for (int u = tid; u < 512; u += NTH) {
      int ln = u >> 2, lk = (u & 3) << 4;
      w4CpAsync16(dst + w4Sw64b(ln, lk), src + u * 16, true);
    }
    w4CpCommit();
  };
  constexpr int TOTAL_S = NT * 6;
  issueW(0, 0);
  issueW(1, 1);

  const int bn0 = (lane & 7) + ((lane >> 4) << 3);
  const int bBase = w4Sw64b(bn0, ((lane >> 3) & 1) << 4);
  for (int t = 0; t < NT; ++t) {
    uint32_t acc[16][2] = {};
#pragma unroll
    for (int kc = 0; kc < 6; ++kc) {
      int sIdx = t * 6 + kc;
      w4CpWait<1>();
      __syncthreads();
      if (sIdx + 2 < TOTAL_S) issueW(sIdx + 2, (sIdx + 2) % 3);
      else w4CpCommit();
      const unsigned char* Bs = Wst(sIdx % 3);
#pragma unroll
      for (int nj = 0; nj < 8; ++nj) {
        uint32_t bf0[4], bf1[4];
        w4Ldsm4(bf0, Bs + bBase + nj * 1024);
        w4Ldsm4(bf1, Bs + (bBase ^ 32) + nj * 1024);
        w4Mma8h(acc[2 * nj],     xa[2 * kc],     bf0[0], bf0[1]);
        w4Mma8h(acc[2 * nj + 1], xa[2 * kc],     bf0[2], bf0[3]);
        w4Mma8h(acc[2 * nj],     xa[2 * kc + 1], bf1[0], bf1[1]);
        w4Mma8h(acc[2 * nj + 1], xa[2 * kc + 1], bf1[2], bf1[3]);
      }
    }
    if (t < NAB) {
      int r0 = warp * 16 + g, r1 = r0 + 8;
#pragma unroll
      for (int h2 = 0; h2 < 2; ++h2) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          int chl = h2 * 16 + j * 4 + tig;
          float2 p0 = __half22float2(w4AsH2(acc[h2 * 8 + j][0])),     p1 = __half22float2(w4AsH2(acc[h2 * 8 + j][1]));
          float2 q0 = __half22float2(w4AsH2(acc[h2 * 8 + j + 4][0])), q1 = __half22float2(w4AsH2(acc[h2 * 8 + j + 4][1]));
          Ta[chl * LDT + r0] = F8((p0.x * alpha) * w4SigmH(q0.x * alpha) * msk0);
          Tb[chl * LDT + r0] = F8((p0.y * alpha) * w4SigmH(q0.y * alpha) * msk0);
          Ta[chl * LDT + r1] = F8((p1.x * alpha) * w4SigmH(q1.x * alpha) * msk1);
          Tb[chl * LDT + r1] = F8((p1.y * alpha) * w4SigmH(q1.y * alpha) * msk1);
        }
      }
      __syncthreads();
      int chl = tid >> 2, rOff = (tid & 3) * 16;
      size_t q = row0 + rOff;
      if (q < cs) {
        size_t at = (size_t)(t * 32 + chl) * cs + q;
        *reinterpret_cast<uint4*>(a + at) = *reinterpret_cast<const uint4*>(Ta + chl * LDT + rOff);
        *reinterpret_cast<uint4*>(b + at) = *reinterpret_cast<const uint4*>(Tb + chl * LDT + rOff);
      }
      __syncthreads();
    } else {
      F8* Os = Ta + warp * 16 * 128;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        int col = j * 8 + tig * 2;
        float2 f0 = __half22float2(w4AsH2(acc[j][0])), f1 = __half22float2(w4AsH2(acc[j][1]));
        *reinterpret_cast<unsigned short*>(Os + g * 128 + col)       = w4F2ToE4m3(f0.x * alpha, f0.y * alpha);
        *reinterpret_cast<unsigned short*>(Os + (g + 8) * 128 + col) = w4F2ToE4m3(f1.x * alpha, f1.y * alpha);
      }
      __syncwarp();
      const int cBase = (t - NAB) * 128;
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        int idx = it * 32 + lane;
        int lr = idx >> 3, c16 = (idx & 7) << 4;
        size_t q = row0 + warp * 16 + lr;
        if (q < pp) {
          size_t dstRow = q;
          if constexpr (TR) {
            unsigned u = (unsigned)q, iq = u / (unsigned)np;
            dstRow = (size_t)(u - iq * (unsigned)np) * (unsigned)np + iq;
          }
          *reinterpret_cast<uint4*>(t2 + dstRow * C + cBase + c16) = *reinterpret_cast<const uint4*>(Os + lr * 128 + c16);
        }
      }
      __syncwarp();
    }
  }
  w4CpWait<0>();
#endif
}

template <class PT, bool TR>
__global__ void __launch_bounds__(128, 2)
triInFusedH16_384K(const float* __restrict__ pair, const float* __restrict__ mask,
                   const float* __restrict__ sc, const float* __restrict__ of,
                   const half* __restrict__ Wp, __nv_bfloat16* __restrict__ a, __nv_bfloat16* __restrict__ b,
                   half* __restrict__ t2, int n, int np, size_t cs) {
  constexpr int C = 384, R = 64, NTH = 128, NAB = 12, NT = 15, LDT = 72;
  extern __shared__ __align__(16) unsigned char smem[];
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const size_t pp = (size_t)np * np, row0 = (size_t)blockIdx.x * R;

  uint32_t xa[24][4];
  const int l4 = lane >> 4, aLoc = w4Sw32h(lane & 15, l4 << 3);
  half* myXs = reinterpret_cast<half*>(smem) + warp * (16 * C);  // 48 KB
  float msk0 = 0.f, msk1 = 0.f;
  for (int lr = 0; lr < 16; ++lr) {
    size_t q = row0 + warp * 16 + lr;
    bool real = false; size_t pr = 0;
    if (q < pp) {
      unsigned u = (unsigned)q, i = u / (unsigned)np, j = u - i * (unsigned)np;
      if (i < (unsigned)n && j < (unsigned)n) { real = true; pr = TR ? ((size_t)j * n + i) : ((size_t)i * n + j); }
    }
    float mv = real ? (mask ? mask[pr] : 1.f) : 0.f;
    if (lr == g) msk0 = mv;
    if (lr == g + 8) msk1 = mv;
    float v[12], s = 0.f, ss = 0.f;
    if (real) {
      const PT* xp = reinterpret_cast<const PT*>(pair) + pr * C;
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        w4LdPair4(xp + (lane + 32 * kk) * 4, v[kk * 4 + 0], v[kk * 4 + 1], v[kk * 4 + 2], v[kk * 4 + 3]);
        s += v[kk * 4 + 0] + v[kk * 4 + 1] + v[kk * 4 + 2] + v[kk * 4 + 3];
        ss += v[kk * 4 + 0] * v[kk * 4 + 0] + v[kk * 4 + 1] * v[kk * 4 + 1] + v[kk * 4 + 2] * v[kk * 4 + 2] + v[kk * 4 + 3] * v[kk * 4 + 3];
      }
    } else {
#pragma unroll
      for (int k = 0; k < 12; ++k) v[k] = 0.f;
    }
    for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
    float mean = s / C, inv = rsqrtf(fmaxf(ss / C - mean * mean, 0.f) + 1e-5f);
#pragma unroll
    for (int kk = 0; kk < 3; ++kk) {
      int c = (lane + 32 * kk) * 4;
      float4 s4 = __ldg(reinterpret_cast<const float4*>(sc + c));
      float4 o4 = __ldg(reinterpret_cast<const float4*>(of + c));
      int kc = c >> 5, ck = c & 31;
      uint2 h4;
      h4.x = w4PackH2((v[kk * 4 + 0] - mean) * inv * s4.x + o4.x, (v[kk * 4 + 1] - mean) * inv * s4.y + o4.y);
      h4.y = w4PackH2((v[kk * 4 + 2] - mean) * inv * s4.z + o4.z, (v[kk * 4 + 3] - mean) * inv * s4.w + o4.w);
      *reinterpret_cast<uint2*>(myXs + kc * 512 + w4Sw32h(lr, ck)) = h4;
    }
  }
  __syncwarp();
#pragma unroll
  for (int kc = 0; kc < 12; ++kc) {
    w4Ldsm4(xa[2 * kc],     myXs + kc * 512 + aLoc);
    w4Ldsm4(xa[2 * kc + 1], myXs + kc * 512 + (aLoc ^ 16));
  }
  __syncthreads();

  auto Wst = [&](int s) { return reinterpret_cast<half*>(smem + s * 8192); };
  __nv_bfloat16* Ta = reinterpret_cast<__nv_bfloat16*>(smem + 3 * 8192);
  __nv_bfloat16* Tb = Ta + 32 * LDT;
  auto issueW = [&](int sIdx, int st) {
    half* dst = Wst(st);
    const half* src = Wp + (size_t)sIdx * 4096;
#pragma unroll
    for (int u = tid; u < 512; u += NTH) {
      int k = u >> 4, c = (u & 15) << 3;
      w4CpAsync16(dst + w4Sw128h(k, c), src + u * 8, true);
    }
    w4CpCommit();
  };
  constexpr int TOTAL_S = NT * 12;
  issueW(0, 0);
  issueW(1, 1);

  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7);
  const int bBase0 = kl * 128 + ((l4 ^ (lane & 7)) << 3);
  for (int t = 0; t < NT; ++t) {
    uint32_t acc[16][2] = {};
#pragma unroll
    for (int kc = 0; kc < 12; ++kc) {
      int sIdx = t * 12 + kc;
      w4CpWait<1>();
      __syncthreads();
      if (sIdx + 2 < TOTAL_S) issueW(sIdx + 2, (sIdx + 2) % 3);
      else w4CpCommit();
      const half* Bs = Wst(sIdx % 3);
#pragma unroll
      for (int nj = 0; nj < 8; ++nj) {
        uint32_t bf0[4], bf1[4];
        w4Ldsm4t(bf0, Bs + (bBase0 ^ (nj * 16)));
        w4Ldsm4t(bf1, Bs + 2048 + (bBase0 ^ (nj * 16)));
        w4Mma16816h(acc[2 * nj],     xa[2 * kc],     bf0[0], bf0[1]);
        w4Mma16816h(acc[2 * nj + 1], xa[2 * kc],     bf0[2], bf0[3]);
        w4Mma16816h(acc[2 * nj],     xa[2 * kc + 1], bf1[0], bf1[1]);
        w4Mma16816h(acc[2 * nj + 1], xa[2 * kc + 1], bf1[2], bf1[3]);
      }
    }
    if (t < NAB) {
      int r0 = warp * 16 + g, r1 = r0 + 8;
#pragma unroll
      for (int h2 = 0; h2 < 2; ++h2) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          int chl = h2 * 16 + j * 4 + tig;
          float2 p0 = __half22float2(w4AsH2(acc[h2 * 8 + j][0])),     p1 = __half22float2(w4AsH2(acc[h2 * 8 + j][1]));
          float2 q0 = __half22float2(w4AsH2(acc[h2 * 8 + j + 4][0])), q1 = __half22float2(w4AsH2(acc[h2 * 8 + j + 4][1]));
          Ta[chl * LDT + r0] = __float2bfloat16(p0.x * w4SigmH(q0.x) * msk0);
          Tb[chl * LDT + r0] = __float2bfloat16(p0.y * w4SigmH(q0.y) * msk0);
          Ta[chl * LDT + r1] = __float2bfloat16(p1.x * w4SigmH(q1.x) * msk1);
          Tb[chl * LDT + r1] = __float2bfloat16(p1.y * w4SigmH(q1.y) * msk1);
        }
      }
      __syncthreads();
#pragma unroll
      for (int u = tid; u < 32 * 8; u += NTH) {
        int chl = u >> 3, rOff = (u & 7) * 8;
        size_t q = row0 + rOff;
        if (q < cs) {
          size_t at = (size_t)(t * 32 + chl) * cs + q;
          *reinterpret_cast<uint4*>(a + at) = *reinterpret_cast<const uint4*>(Ta + chl * LDT + rOff);
          *reinterpret_cast<uint4*>(b + at) = *reinterpret_cast<const uint4*>(Tb + chl * LDT + rOff);
        }
      }
      __syncthreads();
    } else {
      half* Os = reinterpret_cast<half*>(Ta) + warp * 16 * 128;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        int col = j * 8 + tig * 2;
        *reinterpret_cast<uint32_t*>(Os + g * 128 + col)       = acc[j][0];
        *reinterpret_cast<uint32_t*>(Os + (g + 8) * 128 + col) = acc[j][1];
      }
      __syncwarp();
      const int cBase = (t - NAB) * 128;
#pragma unroll
      for (int it = 0; it < 8; ++it) {
        int idx = it * 32 + lane;
        int lr = idx >> 4, c8 = (idx & 15) << 3;
        size_t q = row0 + warp * 16 + lr;
        if (q < pp) {
          size_t dstRow = q;
          if constexpr (TR) {
            unsigned u = (unsigned)q, iq = u / (unsigned)np;
            dstRow = (size_t)(u - iq * (unsigned)np) * (unsigned)np + iq;
          }
          *reinterpret_cast<uint4*>(t2 + dstRow * C + cBase + c8) = *reinterpret_cast<const uint4*>(Os + lr * 128 + c8);
        }
      }
      __syncwarp();
    }
  }
  w4CpWait<0>();
}

// ============================================================================
// Core 2-stage FP8 & 3-stage H16 GEMMs (for trColAdd & Diffusion GEMMs!)
// ============================================================================
template <int K>
__device__ __forceinline__ void w4Gemm8Main(const F8* __restrict__ X, const F8* __restrict__ Wt,
                                            size_t row0, size_t rows, unsigned char* smem,
                                            uint32_t (&acc)[4][8][2]) {
#if W4_SM89
  constexpr int KC = K / 64;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp & 1, wn = warp >> 1;
  auto As = [&](int s) { return smem + s * W4_STAGE_BYTES; };
  auto Bs = [&](int s) { return As(s) + 8192; };
  const int r_t = tid >> 2, c_t = (tid & 3) << 4;
  const int dAB = w4Sw64b(r_t, c_t);
  const int ar = wm * 64 + (lane & 15);
  const int aBase = w4Sw64b(ar, (lane >> 4) << 4);
  const int bn = wn * 64 + (lane & 7) + ((lane >> 4) << 3);
  const int bBase = w4Sw64b(bn, ((lane >> 3) & 1) << 4);
  const unsigned char* sA[4]; bool okA[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    size_t q = row0 + r_t + 32 * i;
    okA[i] = q < rows;
    sA[i] = reinterpret_cast<const unsigned char*>(X) + (okA[i] ? q : (size_t)0) * K + c_t;
  }
  const unsigned char* sB = reinterpret_cast<const unsigned char*>(Wt) + r_t * 64 + c_t;
  auto issue = [&](int kc) {
    if (kc < KC) {
      unsigned char *A = As(kc & 1), *B = Bs(kc & 1);
#pragma unroll
      for (int i = 0; i < 4; ++i) w4CpAsync16(A + dAB + i * 2048, sA[i] + kc * 64, okA[i]);
#pragma unroll
      for (int i = 0; i < 4; ++i) w4CpAsync16(B + dAB + i * 2048, sB + (size_t)kc * 8192 + i * 2048, true);
    }
    w4CpCommit();
  };
  issue(0);
  uint32_t af[2][4][4], bf[2][4][4];
  auto load = [&](int buf, int st, int ks_) {
    const unsigned char *A = As(st), *B = Bs(st);
    const unsigned char *a0 = A + (aBase ^ (ks_ * 32)), *b0 = B + (bBase ^ (ks_ * 32));
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) w4Ldsm4(af[buf][mi], a0 + mi * 1024);
#pragma unroll
    for (int nj = 0; nj < 4; ++nj) w4Ldsm4(bf[buf][nj], b0 + nj * 1024);
  };
  auto mmas = [&](int buf) {
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        w4Mma8h(acc[mi][2 * nj],     af[buf][mi], bf[buf][nj][0], bf[buf][nj][1]);
        w4Mma8h(acc[mi][2 * nj + 1], af[buf][mi], bf[buf][nj][2], bf[buf][nj][3]);
      }
  };
  w4CpWait<0>(); __syncthreads();
  issue(1); load(0, 0, 0);
  if constexpr (KC <= 12) {
#pragma unroll
    for (int kc = 0; kc < KC; ++kc) {
      load(1, kc & 1, 1); mmas(0);
      if (kc + 1 < KC) { w4CpWait<0>(); __syncthreads(); issue(kc + 2); load(0, (kc + 1) & 1, 0); }
      mmas(1);
    }
  } else {
#pragma unroll 2
    for (int kc = 0; kc < KC; ++kc) {
      load(1, kc & 1, 1); mmas(0);
      if (kc + 1 < KC) { w4CpWait<0>(); __syncthreads(); issue(kc + 2); load(0, (kc + 1) & 1, 0); }
      mmas(1);
    }
  }
  w4CpWait<0>();
#endif
}

template <int K>
__device__ __forceinline__ void w4GemmH16Main(const half* __restrict__ X, const half* __restrict__ Wt,
                                              size_t row0, size_t rows, unsigned char* smem,
                                              uint32_t (&acc)[4][8][2]) {
  constexpr int KC = K / 32;
  static_assert(KC % 3 == 0, "KC multiple of 3");
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp & 1, wn = warp >> 1;
  auto As = [&](int s) { return reinterpret_cast<half*>(smem + s * W4_STAGE_BYTES); };
  auto Bs = [&](int s) { return As(s) + 128 * 32; };
  const int l4 = lane >> 4, ar = wm * 64 + (lane & 15), kl = ((lane >> 3) & 1) * 8 + (lane & 7);
  const int aBase = w4Sw32h(ar, l4 << 3);
  const int bBase = kl * 128 + wn * 64 + ((l4 ^ (lane & 7)) << 3);
  const int dA = w4Sw32h(tid >> 2, (tid & 3) * 8);
  const int dB = w4Sw128h(tid >> 4, (tid & 15) * 8);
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
      for (int i = 0; i < 4; ++i) w4CpAsync16(A + dA + i * 1024, sA[i] + kc * 32, okA[i]);
#pragma unroll
      for (int i = 0; i < 4; ++i) w4CpAsync16(B + dB + i * 1024, sB + (size_t)kc * 4096 + i * 1024, true);
    }
    w4CpCommit();
  };
  issue(0, 0); issue(1, 1);
  uint32_t af[2][4][4], bf[2][4][4];
  auto load = [&](int buf, int st, int ks_) {
    const half *A = As(st), *B = Bs(st);
    const half *a0 = A + (aBase ^ (ks_ * 16)), *b0 = B + ks_ * 2048;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) w4Ldsm4(af[buf][mi], a0 + mi * 512);
#pragma unroll
    for (int nj = 0; nj < 4; ++nj) w4Ldsm4t(bf[buf][nj], b0 + (bBase ^ (nj * 16)));
  };
  auto mmas = [&](int buf) {
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        w4Mma16816h(acc[mi][2 * nj],     af[buf][mi], bf[buf][nj][0], bf[buf][nj][1]);
        w4Mma16816h(acc[mi][2 * nj + 1], af[buf][mi], bf[buf][nj][2], bf[buf][nj][3]);
      }
  };
  w4CpWait<1>(); __syncthreads();
  issue(2, 2); load(0, 0, 0);
  for (int kc0 = 0; kc0 < KC; kc0 += 3) {
#pragma unroll
    for (int d = 0; d < 3; ++d) {
      int kc = kc0 + d;
      load(1, d, 1); mmas(0);
      if (kc + 1 < KC) { w4CpWait<1>(); __syncthreads(); issue(kc + 3, d); load(0, (d + 1) % 3, 0); }
      mmas(1);
    }
  }
  w4CpWait<0>();
}

// Chunked transposed column residual add for gridAttn8_384 when tr==true and R < n!
template <int K, class PT>
__global__ void __launch_bounds__(128, 3)
gemmAddPair8TrColK(const F8* __restrict__ X8, const F8* __restrict__ Wp, float* __restrict__ pair,
                   int n, size_t r0, size_t chunkRows, int C, float alpha) {
#if W4_SM89
  extern __shared__ __align__(16) unsigned char smem[];
  const int NT = C / 128;
  const int t = gridDim.y > 1 ? (int)blockIdx.x : (int)(blockIdx.x % NT);
  const size_t totalRows = chunkRows * n;
  const size_t row0 = (gridDim.y > 1 ? (size_t)blockIdx.y : (size_t)(blockIdx.x / NT)) * 128;
  uint32_t acc[4][8][2] = {};
  w4Gemm8Main<K>(X8, Wp + (size_t)t * K * 128, row0, totalRows, smem, acc);
  __syncthreads();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp & 1, wn = warp >> 1;
  half* Os = reinterpret_cast<half*>(smem) + warp * 64 * 64;
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    int r0l = mi * 16 + g, r1l = r0l + 8;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      int col = j * 8 + tig * 2;
      *reinterpret_cast<uint32_t*>(Os + r0l * 64 + col) = acc[mi][j][0];
      *reinterpret_cast<uint32_t*>(Os + r1l * 64 + col) = acc[mi][j][1];
    }
  }
  __syncwarp();
  const int cBase = t * 128 + wn * 64;
#pragma unroll
  for (int it = 0; it < 16; ++it) {
    int idx = it * 32 + lane;
    int r = idx >> 3, c8 = (idx & 7) << 3;
    size_t gr = row0 + wm * 64 + r;
    if (gr >= totalRows) continue;
    size_t localCol = gr / (size_t)n, pos = gr - localCol * (size_t)n;
    size_t dstRow = pos * (size_t)n + (r0 + localCol);
    uint4 ah = *reinterpret_cast<const uint4*>(Os + r * 64 + c8);
    w4AddPair8<PT>(pair, dstRow, cBase + c8, C, ah, alpha);
  }
#endif
}

// ============================================================================
// Upgraded Flash8 V2 (sw64h B, BQ=128 RR=3 194 TF for n>256, BQ=64 RR=3 191 TF for n<=256)
// ============================================================================
template <int WARPS, int MT, int RR, int MINB, bool SPEC>
__global__ void __launch_bounds__(WARPS * RR * 32, MINB)
flash8PreQV2K(const F8* __restrict__ Q8, const F8* __restrict__ K8, const F8* __restrict__ Vt8,
              const F8* __restrict__ G8, const half* __restrict__ bias, int biasStride,
              F8* __restrict__ out8, int n, int NK, int heads, size_t rows,
              size_t outRowStride, size_t outPosStride) {
#if W4_SM89
  constexpr int D = 32, BK = 64, BQ = 16 * MT * WARPS, NT = WARPS * RR * 32, NTR = WARPS * 32;
  constexpr int KSTR = BK * D, VSTR = D * BK, KV = KSTR + VSTR, BSTR = BQ * BK * 2, STAGE = RR * KV + BSTR;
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
  auto kOff = [](int key, int c16) { return key * D + ((c16 ^ ((key >> 2) & 1)) << 4); };
  auto vOff = [](int dim, int k16) { return dim * BK + ((k16 ^ ((dim >> 1) & 3)) << 4); };

  const uint8_t* kRow = reinterpret_cast<const uint8_t*>(K8) + (live ? rl : (size_t)0) * n * W + h * D;
  const uint8_t* vtRow = reinterpret_cast<const uint8_t*>(Vt8) + ((live ? rl : (size_t)0) * W + h * D) * (size_t)NK;
  const half* biasHead = bias + (size_t)h * n * biasStride;

  auto issue = [&](int j0, int st) {
    uint8_t* Ks = Kst(st); uint8_t* Vs = Vst(st); half* Bs = Bst(st);
#pragma unroll
    for (int u = tloc; u < BK * 2; u += NTR) {
      int lk = u >> 1, c16 = u & 1, pos = j0 + lk;
      bool ok = live && pos < n;
      w4CpAsync16(Ks + kOff(lk, c16), ok ? kRow + (size_t)pos * W + (c16 << 4) : kRow, ok);
    }
#pragma unroll
    for (int u = tloc; u < D * (BK / 16); u += NTR) {
      int dim = u / (BK / 16), k16 = u % (BK / 16);
      w4CpAsync16(Vs + vOff(dim, k16), live ? vtRow + (size_t)dim * NK + j0 + (k16 << 4) : vtRow, live);
    }
#pragma unroll
    for (int u = tid; u < BQ * (BK / 8); u += NT) {
      int qi = u >> 3, c = (u & 7) << 3, i = q0 + qi;
      bool ok = i < n && j0 + c < n;
      w4CpAsync16(Bs + w4Sw64h(qi, c), ok ? biasHead + (size_t)i * biasStride + j0 + c : bias, ok);
    }
    w4CpCommit();
  };

  issue(0, 0);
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

  float o[MT][4][4] = {}, lsum[MT][4] = {};
  float mx[MT][2];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) mx[mt][0] = mx[mt][1] = -INFINITY;
  const int tiles = (n + BK - 1) / BK;
  const int bCol = (lane >> 4) * 8;
  for (int tile = 0; tile < tiles; ++tile) {
    int st = tile & 1;
    if (tile + 1 < tiles) { issue((tile + 1) * BK, st ^ 1); w4CpWait<1>(); } else w4CpWait<0>();
    __syncthreads();
    const uint8_t* Ks = Kst(st); const uint8_t* Vs = Vst(st); const half* Bs = Bst(st);
    uint32_t sh[MT][8][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      int bRow = warp * 16 * MT + mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
      for (int nt = 0; nt < 8; nt += 2) {
        uint32_t r4[4]; w4Ldsm4(r4, Bs + w4Sw64h(bRow, nt * 8 + bCol));
        sh[mt][nt][0] = r4[0]; sh[mt][nt][1] = r4[1]; sh[mt][nt + 1][0] = r4[2]; sh[mt][nt + 1][1] = r4[3];
      }
      if (tile == tiles - 1)
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          int jg = tile * BK + nt * 8 + tig * 2;
          if (jg >= n)     { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFF0000u) | 0xFC00u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFF0000u) | 0xFC00u; }
          if (jg + 1 >= n) { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFFu) | 0xFC000000u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFFu) | 0xFC000000u; }
        }
    }
#pragma unroll
    for (int nt = 0; nt < 8; nt += 2) {
      uint32_t kb[4];
      int qm = lane >> 3, key = nt * 8 + (qm >> 1) * 8 + (lane & 7);
      w4Ldsm4(kb, Ks + kOff(key, qm & 1));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) { w4Mma8h(sh[mt][nt], qa[mt], kb[0], kb[1]); w4Mma8h(sh[mt][nt + 1], qa[mt], kb[2], kb[3]); }
    }
    __half2 hn[MT][2];
    float t0_[MT], t1_[MT];
    bool over = false;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      __half2 x0 = w4AsH2(sh[mt][0][0]), x1 = w4AsH2(sh[mt][0][1]);
#pragma unroll
      for (int nt = 1; nt < 8; ++nt) { x0 = __hmax2(x0, w4AsH2(sh[mt][nt][0])); x1 = __hmax2(x1, w4AsH2(sh[mt][nt][1])); }
      t0_[mt] = fmaxf(__low2float(x0), __high2float(x0)); t1_[mt] = fmaxf(__low2float(x1), __high2float(x1));
      if constexpr (SPEC) over |= t0_[mt] > mx[mt][0] + 0.7f || t1_[mt] > mx[mt][1] + 0.7f;
    }
    bool full = (!SPEC) || (tile == 0) || __any_sync(~0u, over);
    if (full) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        float t0 = t0_[mt], t1 = t1_[mt];
        t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 1)); t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 2));
        t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 1)); t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 2));
        float n0 = __half2float(__float2half(fmaxf(mx[mt][0], t0))), n1 = __half2float(__float2half(fmaxf(mx[mt][1], t1)));
        float c0 = exp2f(mx[mt][0] - n0), c1 = exp2f(mx[mt][1] - n1);
        mx[mt][0] = n0; mx[mt][1] = n1;
#pragma unroll
        for (int et = 0; et < 4; ++et) { o[mt][et][0] *= c0; o[mt][et][1] *= c0; o[mt][et][2] *= c1; o[mt][et][3] *= c1; }
        lsum[mt][0] *= c0; lsum[mt][1] *= c0; lsum[mt][2] *= c1; lsum[mt][3] *= c1;
        hn[mt][0] = __float2half2_rn(n0 - 8.f); hn[mt][1] = __float2half2_rn(n1 - 8.f);
      }
    } else {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) { hn[mt][0] = __float2half2_rn(mx[mt][0] - 8.f); hn[mt][1] = __float2half2_rn(mx[mt][1] - 8.f); }
    }
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      uint32_t pa[MT][4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        auto e = [&](int nt, int hr) { return w4E4m3x2h(w4Ex2h2(w4AsU32(__hsub2(w4AsH2(sh[mt][nt][hr]), hn[mt][hr])))); };
        pa[mt][0] = e(4 * t, 0) | (e(4 * t + 1, 0) << 16);
        pa[mt][1] = e(4 * t, 1) | (e(4 * t + 1, 1) << 16);
        pa[mt][2] = e(4 * t + 2, 0) | (e(4 * t + 3, 0) << 16);
        pa[mt][3] = e(4 * t + 2, 1) | (e(4 * t + 3, 1) << 16);
        w4Mma8f(lsum[mt], pa[mt], 0x38383838u, 0x38383838u);
      }
#pragma unroll
      for (int et = 0; et < 4; et += 2) {
        uint32_t vb[4];
        int qm = lane >> 3, dim = et * 8 + (qm >> 1) * 8 + (lane & 7);
        w4Ldsm4(vb, Vs + vOff(dim, t * 2 + (qm & 1)));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) { w4Mma8f(o[mt][et], pa[mt], vb[0], vb[1]); w4Mma8f(o[mt][et + 1], pa[mt], vb[2], vb[3]); }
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
    for (int et = 0; et < 4; ++et) {
      int e = et * 8 + tig * 2;
      if (live && i0 < n) {
        __nv_fp8x2_e4m3 ge; ge.__x = *reinterpret_cast<const __nv_fp8x2_storage_t*>(gBase + (size_t)i0 * W + e);
        float2 a = float2(ge);
        *reinterpret_cast<unsigned short*>(out8 + rl * outRowStride + (size_t)i0 * outPosStride + h * D + e) =
          w4F2ToE4m3(o[mt][et][0] * inv0 * w4SigmH(a.x), o[mt][et][1] * inv0 * w4SigmH(a.y));
      }
      if (live && i1 < n) {
        __nv_fp8x2_e4m3 ge; ge.__x = *reinterpret_cast<const __nv_fp8x2_storage_t*>(gBase + (size_t)i1 * W + e);
        float2 a = float2(ge);
        *reinterpret_cast<unsigned short*>(out8 + rl * outRowStride + (size_t)i1 * outPosStride + h * D + e) =
          w4F2ToE4m3(o[mt][et][2] * inv1 * w4SigmH(a.x), o[mt][et][3] * inv1 * w4SigmH(a.y));
      }
    }
  }
#endif
}

// ============================================================================
// Upgraded 16-bit Grid Attention D=32 (BK=64 sw64h, 48 KB = 2 blks/SM, sw=-1, FP32 accum -> 158 TF!)
// ============================================================================
template <class OT>
__global__ void __launch_bounds__(128, 2)
flash16_D32_GridK(const half* __restrict__ qkvg, const half* __restrict__ bias, int biasStride,
                  OT* __restrict__ out, int n, int heads, size_t rows, float qScaleLog2e,
                  const float* __restrict__ qBias, size_t outRowStride, size_t outPosStride, int sw) {
  constexpr int D = 32, WARPS = 2, MT = 2, BK = 64, RR = 2, BQ = 64, NT = 128, NTR = 64;
  constexpr int KVH = 2 * BK * D, BH = BQ * BK, STAGEH = RR * KVH + BH;  // 2 * STAGE = 49152 B = 48 KB!
  extern __shared__ __align__(16) unsigned char smemRaw[];
  half* smem = reinterpret_cast<half*>(smemRaw);
  const int W = heads * D, W4 = 4 * W;
  const size_t perHead = (rows + RR - 1) / RR;
  unsigned bh = blockIdx.y, qt = blockIdx.x;
  if (sw > 0) {
    const unsigned nq = gridDim.x, ph = (unsigned)perHead, L = blockIdx.y * nq + blockIdx.x, phb = ph * nq;
    const unsigned r = L % phb, grp = r / ((unsigned)sw * nq), w = r % ((unsigned)sw * nq);
    const unsigned left = ph - grp * (unsigned)sw, gsz = left < (unsigned)sw ? left : (unsigned)sw;
    bh = (L / phb) * ph + grp * (unsigned)sw + w % gsz;
    qt = w / gsz;
  } else if (sw < 0) {
    bh = (blockIdx.y % (unsigned)heads) * (unsigned)perHead + blockIdx.y / (unsigned)heads;
  }
  const int q0 = (int)qt * BQ;
  const int h = (int)(bh / (unsigned)perHead);
  const size_t rBase = (size_t)(bh % (unsigned)perHead) * RR;
  const int tid = (int)threadIdx.x, rw = tid / NTR, tloc = tid - rw * NTR;
  const int warp = tloc >> 5, lane = tloc & 31, g = lane >> 2, tig = lane & 3;
  const size_t rl = rBase + rw;
  const bool live = rl < rows;
  const half* base = qkvg + (live ? rl : (size_t)0) * n * W4 + h * D;
  const half* biasHead = bias + (size_t)h * n * biasStride;

  auto Kst = [&](int s) { return smem + s * STAGEH + rw * KVH; };
  auto Vst = [&](int s) { return Kst(s) + BK * D; };
  auto Bst = [&](int s) { return smem + s * STAGEH + RR * KVH; };

  constexpr int KV_PER = 4, B_PER = 4;  // 256/64 = 4, 512/128 = 4 (exact multiples!)
  const half* kvCur[KV_PER]; int kvOff[KV_PER], kvJ[KV_PER];
#pragma unroll
  for (int k = 0; k < KV_PER; ++k) {
    int u = k * NTR + tloc, jj = u >> 2, c = (u & 3) << 3;
    kvJ[k] = jj; kvOff[k] = w4Sw32h(jj, c);
    kvCur[k] = base + (size_t)jj * W4 + W + c;
  }
  const half* bCur[B_PER]; int bSmem[B_PER], bC[B_PER]; bool bRow[B_PER];
#pragma unroll
  for (int k = 0; k < B_PER; ++k) {
    int u = k * NT + tid, qi = u >> 3, c = (u & 7) << 3, i = q0 + qi;
    bRow[k] = i < n; bC[k] = c; bSmem[k] = w4Sw64h(qi, c);
    bCur[k] = biasHead + (size_t)(bRow[k] ? i : 0) * biasStride + c;
  }
  const size_t kvStep = (size_t)BK * W4;
  auto issue = [&](int j0, int st) {
    half *Ks = Kst(st), *Vs = Vst(st), *Bs = Bst(st);
    if (j0 + BK <= n) {
#pragma unroll
      for (int k = 0; k < KV_PER; ++k) {
        w4CpAsync16(Ks + kvOff[k], kvCur[k], live);
        w4CpAsync16(Vs + kvOff[k], kvCur[k] + W, live);
        kvCur[k] += kvStep;
      }
#pragma unroll
      for (int k = 0; k < B_PER; ++k) {
        w4CpAsync16(Bs + bSmem[k], bRow[k] ? bCur[k] : biasHead, bRow[k]);
        bCur[k] += BK;
      }
      w4CpCommit(); return;
    }
#pragma unroll
    for (int k = 0; k < KV_PER; ++k) {
      bool ok = live && j0 + kvJ[k] < n;
      w4CpAsync16(Ks + kvOff[k], ok ? kvCur[k] : base, ok);
      w4CpAsync16(Vs + kvOff[k], (ok ? kvCur[k] : base) + W, ok);
    }
#pragma unroll
    for (int k = 0; k < B_PER; ++k) {
      bool ok = bRow[k] && j0 + bC[k] < n;
      w4CpAsync16(Bs + bSmem[k], ok ? bCur[k] : biasHead, ok);
    }
    w4CpCommit();
  };

  issue(0, 0);
  auto q2 = [&](int i, int e) -> uint32_t {
    if (!live || i >= n) return 0u;
    float2 f = __half22float2(*reinterpret_cast<const half2*>(base + (size_t)i * W4 + e));
    if (qBias) { f.x += __ldg(qBias + h * D + e); f.y += __ldg(qBias + h * D + e + 1); }
    return w4PackH2(f.x * qScaleLog2e, f.y * qScaleLog2e);
  };
  uint32_t qa[MT][2][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    int i0 = q0 + warp * 32 + mt * 16 + g, i1 = i0 + 8;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      int e = ks * 16 + tig * 2;
      qa[mt][ks][0] = q2(i0, e);     qa[mt][ks][1] = q2(i1, e);
      qa[mt][ks][2] = q2(i0, e + 8); qa[mt][ks][3] = q2(i1, e + 8);
    }
  }
  float o[MT][4][4] = {};
  float mx[MT][2], l0[MT] = {}, l1[MT] = {};
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) mx[mt][0] = mx[mt][1] = -INFINITY;
  const int tiles = (n + BK - 1) / BK;
  const int bCol = (lane >> 4) * 8;
  const int vk = ((lane >> 3) & 1) * 8 + (lane & 7), vc = (lane >> 4) * 8;
  const uint32_t ONES_H2 = 0x3C003C00u;

  for (int tile = 0; tile < tiles; ++tile) {
    int st = tile & 1;
    if (tile + 1 < tiles) { issue((tile + 1) * BK, st ^ 1); w4CpWait<1>(); } else w4CpWait<0>();
    __syncthreads();
    const half *Ks = Kst(st), *Vs = Vst(st), *Bs = Bst(st);
    uint32_t sh[MT][8][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      int bRow = warp * 32 + mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
      for (int nt = 0; nt < 8; nt += 2) {
        uint32_t r4[4]; w4Ldsm4(r4, Bs + w4Sw64h(bRow, nt * 8 + bCol));
        sh[mt][nt][0] = r4[0]; sh[mt][nt][1] = r4[1]; sh[mt][nt + 1][0] = r4[2]; sh[mt][nt + 1][1] = r4[3];
      }
      if (tile == tiles - 1)
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          int jg = tile * BK + nt * 8 + tig * 2;
          if (jg >= n)     { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFF0000u) | 0xFC00u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFF0000u) | 0xFC00u; }
          if (jg + 1 >= n) { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFFu) | 0xFC000000u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFFu) | 0xFC000000u; }
        }
    }
    uint32_t kb[2][4];
    w4Ldsm4(kb[0], Ks + w4Sw32h(lane & 7, (lane >> 3) * 8));
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      int cur = nt & 1;
      if (nt + 1 < 8) w4Ldsm4(kb[cur ^ 1], Ks + w4Sw32h((nt + 1) * 8 + (lane & 7), (lane >> 3) * 8));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        w4Mma16816h(sh[mt][nt], qa[mt][0], kb[cur][0], kb[cur][1]);
        w4Mma16816h(sh[mt][nt], qa[mt][1], kb[cur][2], kb[cur][3]);
      }
    }
    float t0_[MT], t1_[MT];
    bool over = false;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      __half2 x0 = w4AsH2(sh[mt][0][0]), x1 = w4AsH2(sh[mt][0][1]);
#pragma unroll
      for (int nt = 1; nt < 8; ++nt) { x0 = __hmax2(x0, w4AsH2(sh[mt][nt][0])); x1 = __hmax2(x1, w4AsH2(sh[mt][nt][1])); }
      t0_[mt] = fmaxf(__low2float(x0), __high2float(x0)); t1_[mt] = fmaxf(__low2float(x1), __high2float(x1));
      over |= t0_[mt] > mx[mt][0] + 8.f || t1_[mt] > mx[mt][1] + 8.f;
    }
    __half2 hn[MT][2];
    if (tile == 0 || __any_sync(~0u, over)) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        float t0 = t0_[mt], t1 = t1_[mt];
        t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 1)); t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 2));
        t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 1)); t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 2));
        if (tile == 0) {
          mx[mt][0] = __half2float(__float2half(t0)); mx[mt][1] = __half2float(__float2half(t1));
        } else {
          float n0 = __half2float(__float2half(fmaxf(mx[mt][0], t0))), n1 = __half2float(__float2half(fmaxf(mx[mt][1], t1)));
          float c0 = exp2f(mx[mt][0] - n0), c1 = exp2f(mx[mt][1] - n1);
          mx[mt][0] = n0; mx[mt][1] = n1;
#pragma unroll
          for (int et = 0; et < 4; ++et) { o[mt][et][0] *= c0; o[mt][et][1] *= c0; o[mt][et][2] *= c1; o[mt][et][3] *= c1; }
          l0[mt] *= c0; l1[mt] *= c1;
        }
        hn[mt][0] = __float2half2_rn(mx[mt][0]); hn[mt][1] = __float2half2_rn(mx[mt][1]);
      }
    } else {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) { hn[mt][0] = __float2half2_rn(mx[mt][0]); hn[mt][1] = __float2half2_rn(mx[mt][1]); }
    }
    uint32_t vb[2][4];
    w4Ldsm4t(vb[0], Vs + w4Sw32h(vk, vc));
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      uint32_t pa[MT][4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        pa[mt][0] = w4Ex2h2(w4AsU32(__hsub2(w4AsH2(sh[mt][2 * t][0]),     hn[mt][0])));
        pa[mt][1] = w4Ex2h2(w4AsU32(__hsub2(w4AsH2(sh[mt][2 * t][1]),     hn[mt][1])));
        pa[mt][2] = w4Ex2h2(w4AsU32(__hsub2(w4AsH2(sh[mt][2 * t + 1][0]), hn[mt][0])));
        pa[mt][3] = w4Ex2h2(w4AsU32(__hsub2(w4AsH2(sh[mt][2 * t + 1][1]), hn[mt][1])));
        float ls[4] = { l0[mt], 0.f, l1[mt], 0.f };
        w4Mma16816f(ls, pa[mt], ONES_H2, ONES_H2);
        l0[mt] = ls[0]; l1[mt] = ls[2];
      }
#pragma unroll
      for (int et = 0; et < 4; et += 2) {
        int cur = (t * 2 + (et >> 1)) & 1;
        if (et + 2 < 4) w4Ldsm4t(vb[cur ^ 1], Vs + w4Sw32h(t * 16 + vk, (et + 2) * 8 + vc));
        else if (t + 1 < 4) w4Ldsm4t(vb[cur ^ 1], Vs + w4Sw32h((t + 1) * 16 + vk, vc));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          w4Mma16816f(o[mt][et],     pa[mt], vb[cur][0], vb[cur][1]);
          w4Mma16816f(o[mt][et + 1], pa[mt], vb[cur][2], vb[cur][3]);
        }
      }
    }
    __syncthreads();
  }
  OT* Ys = reinterpret_cast<OT*>(smem) + (size_t)(tid >> 5) * 32 * 40;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    int i0 = q0 + warp * 32 + mt * 16 + g, i1 = i0 + 8;
    float inv0 = 1.f / l0[mt], inv1 = 1.f / l1[mt];
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      int e = et * 8 + tig * 2;
      float2 a = (live && i0 < n) ? __half22float2(*reinterpret_cast<const half2*>(base + (size_t)i0 * W4 + 3 * W + e)) : make_float2(0.f, 0.f);
      float2 b = (live && i1 < n) ? __half22float2(*reinterpret_cast<const half2*>(base + (size_t)i1 * W4 + 3 * W + e)) : make_float2(0.f, 0.f);
      auto cv = [](float x, float y) {
        if constexpr (std::is_same_v<OT, half>) return __floats2half2_rn(x, y);
        else return __floats2bfloat162_rn(x, y);
      };
      using OT2 = decltype(cv(0.f, 0.f));
      *reinterpret_cast<OT2*>(Ys + (mt * 16 + g) * 40 + e)     = cv(o[mt][et][0] * inv0 * w4SigmH(a.x), o[mt][et][1] * inv0 * w4SigmH(a.y));
      *reinterpret_cast<OT2*>(Ys + (mt * 16 + g + 8) * 40 + e) = cv(o[mt][et][2] * inv1 * w4SigmH(b.x), o[mt][et][3] * inv1 * w4SigmH(b.y));
    }
  }
  __syncwarp();
#pragma unroll
  for (int r0 = 0; r0 < 32; r0 += 8) {
    int r = r0 + (lane >> 2), c = (lane & 3) << 3;
    int i = q0 + warp * 32 + r;
    if (live && i < n)
      *reinterpret_cast<uint4*>(out + rl * outRowStride + (size_t)i * outPosStride + h * D + c) =
        *reinterpret_cast<const uint4*>(Ys + r * 40 + c);
  }
}

// ============================================================================
// Diffusion High-Throughput GEMMs (310 TF H16 & 625 TF FP8) + Fused SwiGLU
// ============================================================================
__global__ void __launch_bounds__(256, 6)
quantHalfToF8K(const half* __restrict__ in, F8* __restrict__ out, size_t count8, float scale) {
#if W4_SM89
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count8) return;
  uint4 w = *reinterpret_cast<const uint4*>(in + i * 8);
  const half2* h = reinterpret_cast<const half2*>(&w);
  float2 a = __half22float2(h[0]), b = __half22float2(h[1]), c = __half22float2(h[2]), d = __half22float2(h[3]);
  uint2 o;
  o.x = w4F4ToE4m3(a.x * scale, a.y * scale, b.x * scale, b.y * scale);
  o.y = w4F4ToE4m3(c.x * scale, c.y * scale, d.x * scale, d.y * scale);
  *reinterpret_cast<uint2*>(out + i * 8) = o;
#endif
}

template <int K>
__global__ void __launch_bounds__(128, 2)
diffGemmH16K(const half* __restrict__ X, const half* __restrict__ Wp, half* __restrict__ Y,
             size_t rows, int N, float alpha) {
  extern __shared__ __align__(16) unsigned char smem[];
  const int NT = N / 128;
  const int t = gridDim.y > 1 ? (int)blockIdx.x : (int)(blockIdx.x % NT);
  const size_t row0 = (gridDim.y > 1 ? (size_t)blockIdx.y : (size_t)(blockIdx.x / NT)) * 128;
  uint32_t acc[4][8][2] = {};
  w4GemmH16Main<K>(X, Wp + (size_t)t * K * 128, row0, rows, smem, acc);
  __syncthreads();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp & 1, wn = warp >> 1;
  half* Os = reinterpret_cast<half*>(smem) + warp * 64 * 64;
  if (alpha == 1.f) {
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
  } else {
    const __half2 ah = __float2half2_rn(alpha);
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      int r0 = mi * 16 + g, r1 = r0 + 8;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int col = j * 8 + tig * 2;
        *reinterpret_cast<uint32_t*>(Os + r0 * 64 + col) = w4AsU32(__hmul2(w4AsH2(acc[mi][j][0]), ah));
        *reinterpret_cast<uint32_t*>(Os + r1 * 64 + col) = w4AsU32(__hmul2(w4AsH2(acc[mi][j][1]), ah));
      }
    }
  }
  __syncwarp();
  const int cBase = t * 128 + wn * 64;
#pragma unroll
  for (int it = 0; it < 16; ++it) {
    int idx = it * 32 + lane;
    int r = idx >> 3, c8 = (idx & 7) << 3;
    size_t gr = row0 + wm * 64 + r;
    if (gr < rows) *reinterpret_cast<uint4*>(Y + gr * N + cBase + c8) = *reinterpret_cast<const uint4*>(Os + r * 64 + c8);
  }
}

template <int K>
__global__ void __launch_bounds__(128, 3)
diffGemm8K(const F8* __restrict__ X8, const F8* __restrict__ Wp, half* __restrict__ Y,
           size_t rows, int N, float alpha) {
#if W4_SM89
  extern __shared__ __align__(16) unsigned char smem[];
  const int NT = N / 128;
  const int t = gridDim.y > 1 ? (int)blockIdx.x : (int)(blockIdx.x % NT);
  const size_t row0 = (gridDim.y > 1 ? (size_t)blockIdx.y : (size_t)(blockIdx.x / NT)) * 128;
  uint32_t acc[4][8][2] = {};
  w4Gemm8Main<K>(X8, Wp + (size_t)t * K * 128, row0, rows, smem, acc);
  __syncthreads();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp & 1, wn = warp >> 1;
  half* Os = reinterpret_cast<half*>(smem) + warp * 64 * 64;
  const __half2 ah = __float2half2_rn(alpha);
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    int r0 = mi * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      int col = j * 8 + tig * 2;
      *reinterpret_cast<uint32_t*>(Os + r0 * 64 + col) = w4AsU32(__hmul2(w4AsH2(acc[mi][j][0]), ah));
      *reinterpret_cast<uint32_t*>(Os + r1 * 64 + col) = w4AsU32(__hmul2(w4AsH2(acc[mi][j][1]), ah));
    }
  }
  __syncwarp();
  const int cBase = t * 128 + wn * 64;
#pragma unroll
  for (int it = 0; it < 16; ++it) {
    int idx = it * 32 + lane;
    int r = idx >> 3, c8 = (idx & 7) << 3;
    size_t gr = row0 + wm * 64 + r;
    if (gr < rows) *reinterpret_cast<uint4*>(Y + gr * N + cBase + c8) = *reinterpret_cast<const uint4*>(Os + r * 64 + c8);
  }
#endif
}

template <int C>
__global__ void __launch_bounds__(128, 2)
diffTransUpH16K(const half* __restrict__ xn, const half* __restrict__ W1p, half* __restrict__ gated,
                size_t rows, int I) {
  extern __shared__ __align__(16) unsigned char smem[];
  const int NT = I / 64;
  const int t = gridDim.y > 1 ? (int)blockIdx.x : (int)(blockIdx.x % NT);
  const size_t row0 = (gridDim.y > 1 ? (size_t)blockIdx.y : (size_t)(blockIdx.x / NT)) * 128;
  uint32_t acc[4][8][2] = {};
  w4GemmH16Main<C>(xn, W1p + (size_t)t * C * 128, row0, rows, smem, acc);
  __syncthreads();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp & 1, wn = warp >> 1;
  half* Os = reinterpret_cast<half*>(smem) + warp * 64 * 32;
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    int r0 = mi * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 g0 = __half22float2(w4AsH2(acc[mi][j][0])), v0 = __half22float2(w4AsH2(acc[mi][j + 4][0]));
      float2 g1 = __half22float2(w4AsH2(acc[mi][j][1])), v1 = __half22float2(w4AsH2(acc[mi][j + 4][1]));
      int col = j * 8 + tig * 2;
      *reinterpret_cast<uint32_t*>(Os + r0 * 32 + col) = w4PackH2(g0.x * w4SigmH(g0.x) * v0.x, g0.y * w4SigmH(g0.y) * v0.y);
      *reinterpret_cast<uint32_t*>(Os + r1 * 32 + col) = w4PackH2(g1.x * w4SigmH(g1.x) * v1.x, g1.y * w4SigmH(g1.y) * v1.y);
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

template <int C>
__global__ void __launch_bounds__(128, 3)
diffTransUp8K(const F8* __restrict__ xn8, const F8* __restrict__ W1p, F8* __restrict__ gated8,
              size_t rows, int I, float alpha, float gScale) {
#if W4_SM89
  extern __shared__ __align__(16) unsigned char smem[];
  const int NT = I / 64;
  const int t = gridDim.y > 1 ? (int)blockIdx.x : (int)(blockIdx.x % NT);
  const size_t row0 = (gridDim.y > 1 ? (size_t)blockIdx.y : (size_t)(blockIdx.x / NT)) * 128;
  uint32_t acc[4][8][2] = {};
  w4Gemm8Main<C>(xn8, W1p + (size_t)t * C * 128, row0, rows, smem, acc);
  __syncthreads();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp & 1, wn = warp >> 1;
  unsigned char* Os = smem + warp * 64 * 32;
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    int r0 = mi * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 g0 = __half22float2(w4AsH2(acc[mi][j][0])), v0 = __half22float2(w4AsH2(acc[mi][j + 4][0]));
      float2 g1 = __half22float2(w4AsH2(acc[mi][j][1])), v1 = __half22float2(w4AsH2(acc[mi][j + 4][1]));
      float a0 = g0.x * alpha, b0 = g0.y * alpha, a1 = g1.x * alpha, b1 = g1.y * alpha;
      int col = j * 8 + tig * 2;
      *reinterpret_cast<unsigned short*>(Os + r0 * 32 + col) = w4F2ToE4m3(a0 * w4SigmH(a0) * (v0.x * alpha) * gScale, b0 * w4SigmH(b0) * (v0.y * alpha) * gScale);
      *reinterpret_cast<unsigned short*>(Os + r1 * 32 + col) = w4F2ToE4m3(a1 * w4SigmH(a1) * (v1.x * alpha) * gScale, b1 * w4SigmH(b1) * (v1.y * alpha) * gScale);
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

// ============================================================================
// Host Launchers
// ============================================================================

void packFusedTransW1_8(const half* W1, F8* out, int C, int I, float wScale, cudaStream_t stream) {
  size_t total = (size_t)C * 2 * I;
  packFusedTransW1_8K<<<(unsigned)((total + 255) / 256), 256, 0, stream>>>(W1, out, C, I, wScale);
}
void packFusedTransW2_8(const half* W2, F8* out, int I, int C, float wScale, cudaStream_t stream) {
  size_t total = (size_t)I * C;
  packFusedTransW2_8K<<<(unsigned)((total + 255) / 256), 256, 0, stream>>>(W2, out, I, C, wScale);
}

void launchFusedPairTrans8_384(bool pairBf16, const float* inPair, float* outPair,
                               const float* sc, const float* of, const F8* W1, const F8* W2,
                               size_t rows, int I, float alpha1, float alpha2, cudaStream_t stream) {
  constexpr size_t smem = 64 * 384 + 2 * 8192 + 4 * 1024;  // 45056 B
  unsigned nb = (unsigned)((rows + 63) / 64);
  if (pairBf16) {
    static thread_local bool done = false;
    w4SmemOnce(fusedPairTrans8_384K<__nv_bfloat16, false>, done, smem);
    fusedPairTrans8_384K<__nv_bfloat16, false><<<nb, 128, smem, stream>>>(inPair, outPair, sc, of, W1, W2, rows, I, alpha1, alpha2);
  } else {
    static thread_local bool done = false;
    w4SmemOnce(fusedPairTrans8_384K<float, false>, done, smem);
    fusedPairTrans8_384K<float, false><<<nb, 128, smem, stream>>>(inPair, outPair, sc, of, W1, W2, rows, I, alpha1, alpha2);
  }
}

void launchFusedPairTrans8Heads_384(bool pairBf16, const float* inPair, float* outPair,
                                    const float* sc, const float* of, const F8* W1, const F8* W2,
                                    const float* hSc, const float* hOf, const half* Wh16, float* pl,
                                    size_t rows, int I, float alpha1, float alpha2, cudaStream_t stream) {
  constexpr size_t smem = 64 * 384 + 2 * 8192 + 4 * 1024;  // 45056 B (still 2 blks/SM!)
  unsigned nb = (unsigned)((rows + 63) / 64);
  if (pairBf16) {
    static thread_local bool done = false;
    w4SmemOnce(fusedPairTrans8_384K<__nv_bfloat16, true>, done, smem);
    fusedPairTrans8_384K<__nv_bfloat16, true><<<nb, 128, smem, stream>>>(
      inPair, outPair, sc, of, W1, W2, rows, I, alpha1, alpha2, hSc, hOf, Wh16, pl);
  } else {
    static thread_local bool done = false;
    w4SmemOnce(fusedPairTrans8_384K<float, true>, done, smem);
    fusedPairTrans8_384K<float, true><<<nb, 128, smem, stream>>>(
      inPair, outPair, sc, of, W1, W2, rows, I, alpha1, alpha2, hSc, hOf, Wh16, pl);
  }
}

void launchTriInFused8Rect_384(bool pairBf16, bool tr, int mode, const float* pair, const float* mask,
                               const float* sc, const float* of, const F8* Wp,
                               F8* a8, F8* b8, F8* t2, int n, int i0, int j0, int wRow, int wCol, size_t cs,
                               float alpha, cudaStream_t stream) {
  constexpr size_t smem = 32768;  // 32 KB -> 2 blocks/SM!
  unsigned nb = (unsigned)(((size_t)wRow * wCol + 63) / 64);
  auto go = [&](auto ptTag, auto trTag, auto mdTag) {
    using PT = typename decltype(ptTag)::type;
    constexpr bool TR = decltype(trTag)::value;
    constexpr int MD = decltype(mdTag)::value;
    static thread_local bool done = false;
    w4SmemOnce(triInFused8Rect_384K<PT, TR, MD>, done, smem);
    triInFused8Rect_384K<PT, TR, MD><<<nb, 128, smem, stream>>>(pair, mask, sc, of, Wp, a8, b8, t2, n, i0, j0, wRow, wCol, cs, alpha);
  };
  struct BF { using type = __nv_bfloat16; }; struct FL { using type = float; };
  auto goMd = [&](auto ptTag, auto trTag) {
    if (mode == 1) go(ptTag, trTag, std::integral_constant<int, 1>{});
    else           go(ptTag, trTag, std::integral_constant<int, 2>{});
  };
  if (pairBf16) { if (tr) goMd(BF{}, std::true_type{}); else goMd(BF{}, std::false_type{}); }
  else          { if (tr) goMd(FL{}, std::true_type{}); else goMd(FL{}, std::false_type{}); }
}

void launchTriInFused8_384(bool pairBf16, bool tr, const float* pair, const float* mask,
                           const float* sc, const float* of, const F8* Wp,
                           F8* a8, F8* b8, F8* t2, int n, int np, size_t cs,
                           float alpha, cudaStream_t stream) {
  constexpr size_t smem = 32768;  // 32 KB -> 2 blocks/SM!
  unsigned nb = (unsigned)(((size_t)np * np + 63) / 64);
  auto go = [&](auto ptTag, auto trTag) {
    using PT = typename decltype(ptTag)::type;
    constexpr bool TR = decltype(trTag)::value;
    static thread_local bool done = false;
    w4SmemOnce(triInFused8_384K<PT, TR>, done, smem);
    triInFused8_384K<PT, TR><<<nb, 128, smem, stream>>>(pair, mask, sc, of, Wp, a8, b8, t2, n, np, cs, alpha);
  };
  struct BF { using type = __nv_bfloat16; }; struct FL { using type = float; };
  if (pairBf16) { if (tr) go(BF{}, std::true_type{}); else go(BF{}, std::false_type{}); }
  else          { if (tr) go(FL{}, std::true_type{}); else go(FL{}, std::false_type{}); }
}

void launchTriInFusedH16_384(bool pairBf16, bool tr, const float* pair, const float* mask,
                             const float* sc, const float* of, const half* Wp,
                             __nv_bfloat16* a, __nv_bfloat16* b, half* t2, int n, int np, size_t cs,
                             cudaStream_t stream) {
  constexpr size_t smem = 49152;  // 48 KB -> 2 blocks/SM!
  unsigned nb = (unsigned)(((size_t)np * np + 63) / 64);
  auto go = [&](auto ptTag, auto trTag) {
    using PT = typename decltype(ptTag)::type;
    constexpr bool TR = decltype(trTag)::value;
    static thread_local bool done = false;
    w4SmemOnce(triInFusedH16_384K<PT, TR>, done, smem);
    triInFusedH16_384K<PT, TR><<<nb, 128, smem, stream>>>(pair, mask, sc, of, Wp, a, b, t2, n, np, cs);
  };
  struct BF { using type = __nv_bfloat16; }; struct FL { using type = float; };
  if (pairBf16) { if (tr) go(BF{}, std::true_type{}); else go(BF{}, std::false_type{}); }
  else          { if (tr) go(FL{}, std::true_type{}); else go(FL{}, std::false_type{}); }
}

void launchGemmAddPair8TrCol(bool pairBf16, const F8* X8, const F8* Wp, float* pair,
                             int n, size_t r0, size_t chunkRows, int K, int C, float alpha, cudaStream_t stream) {
  size_t totalRows = chunkRows * (size_t)n;
  dim3 grid = w4GridFor((totalRows + 127) / 128, C / 128);
  if (K == 384) {
    if (pairBf16) {
      static thread_local bool done = false;
      w4SmemOnce(gemmAddPair8TrColK<384, __nv_bfloat16>, done, W4_GEMM8_SMEM);
      gemmAddPair8TrColK<384, __nv_bfloat16><<<grid, 128, W4_GEMM8_SMEM, stream>>>(X8, Wp, pair, n, r0, chunkRows, C, alpha);
    } else {
      static thread_local bool done = false;
      w4SmemOnce(gemmAddPair8TrColK<384, float>, done, W4_GEMM8_SMEM);
      gemmAddPair8TrColK<384, float><<<grid, 128, W4_GEMM8_SMEM, stream>>>(X8, Wp, pair, n, r0, chunkRows, C, alpha);
    }
  }
}

void launchFlash8PreQV2(const F8* Q8, const F8* K8, const F8* Vt8, const F8* G8, const half* bias, int biasStride,
                        F8* out8, int n, int NK, int heads, size_t rows, bool trOut, cudaStream_t stream) {
  const int W = heads * 32;
  const size_t oRS = trOut ? (size_t)W : (size_t)n * W;
  const size_t oPS = trOut ? (size_t)n * W : (size_t)W;
  if (n > 256) {
    constexpr int WARPS = 4, MT = 2, RR = 3, BQ = 128;
    constexpr int bytes = 2 * (RR * 4096 + BQ * 64 * 2);  // 57344 B
    dim3 g((n + BQ - 1) / BQ, (unsigned)((rows + RR - 1) / RR * heads));
    static thread_local bool done = false;
    w4SmemOnce(flash8PreQV2K<WARPS, MT, RR, 1, true>, done, bytes);
    flash8PreQV2K<WARPS, MT, RR, 1, true><<<g, WARPS * RR * 32, bytes, stream>>>(
      Q8, K8, Vt8, G8, bias, biasStride, out8, n, NK, heads, rows, oRS, oPS);
  } else {
    constexpr int WARPS = 2, MT = 2, RR = 2, BQ = 64;
    constexpr int bytes = 2 * (RR * 4096 + BQ * 64 * 2);  // 32768 B -> 2 blks/SM, 0 spills!
    dim3 g((n + BQ - 1) / BQ, (unsigned)((rows + RR - 1) / RR * heads));
    static thread_local bool done = false;
    w4SmemOnce(flash8PreQV2K<WARPS, MT, RR, 2, false>, done, bytes);
    flash8PreQV2K<WARPS, MT, RR, 2, false><<<g, WARPS * RR * 32, bytes, stream>>>(
      Q8, K8, Vt8, G8, bias, biasStride, out8, n, NK, heads, rows, oRS, oPS);
  }
}

void launchFlash16_D32(bool outBf16, const half* qkvg, const half* bias, int biasStride, void* out,
                       int n, int heads, size_t rows, float scale, bool trOut, const float* qBias, cudaStream_t stream) {
  constexpr int BQ = 64, RR = 2, bytes = 49152;
  const size_t W = (size_t)heads * 32;
  const size_t oRS = trOut ? W : (size_t)n * W;
  const size_t oPS = trOut ? (size_t)n * W : W;
  const float qs = scale * W4_LOG2E;
  const int sw = n >= 3500 ? 4 : -1;
  dim3 g((n + BQ - 1) / BQ, (unsigned)((rows + RR - 1) / RR * heads));
  if (outBf16) {
    static thread_local bool done = false;
    w4SmemOnce(flash16_D32_GridK<__nv_bfloat16>, done, bytes);
    flash16_D32_GridK<__nv_bfloat16><<<g, 128, bytes, stream>>>(qkvg, bias, biasStride, (__nv_bfloat16*)out, n, heads, rows, qs, qBias, oRS, oPS, sw);
  } else {
    static thread_local bool done = false;
    w4SmemOnce(flash16_D32_GridK<half>, done, bytes);
    flash16_D32_GridK<half><<<g, 128, bytes, stream>>>(qkvg, bias, biasStride, (half*)out, n, heads, rows, qs, qBias, oRS, oPS, sw);
  }
}

void launchQuantHalfToF8(const half* in, F8* out, size_t count, float scale, cudaStream_t stream) {
  size_t c8 = count >> 3;
  quantHalfToF8K<<<(unsigned)((c8 + 255) / 256), 256, 0, stream>>>(in, out, c8, scale);
}

void launchDiffGemmH16(const half* X, const half* Wp, half* Y, size_t rows, int K, int N, float alpha, cudaStream_t stream) {
  dim3 g = w4GridFor((rows + 127) / 128, N / 128);
  if (K == 768) {
    static thread_local bool done = false;
    w4SmemOnce(diffGemmH16K<768>, done, W4_GEMM16_SMEM);
    diffGemmH16K<768><<<g, 128, W4_GEMM16_SMEM, stream>>>(X, Wp, Y, rows, N, alpha);
  } else if (K == 1536) {
    static thread_local bool done = false;
    w4SmemOnce(diffGemmH16K<1536>, done, W4_GEMM16_SMEM);
    diffGemmH16K<1536><<<g, 128, W4_GEMM16_SMEM, stream>>>(X, Wp, Y, rows, N, alpha);
  }
}

void launchDiffGemm8(const F8* X8, const F8* Wp, half* Y, size_t rows, int K, int N, float alpha, cudaStream_t stream) {
  dim3 g = w4GridFor((rows + 127) / 128, N / 128);
  if (K == 768) {
    static thread_local bool done = false;
    w4SmemOnce(diffGemm8K<768>, done, W4_GEMM8_SMEM);
    diffGemm8K<768><<<g, 128, W4_GEMM8_SMEM, stream>>>(X8, Wp, Y, rows, N, alpha);
  } else if (K == 1536) {
    static thread_local bool done = false;
    w4SmemOnce(diffGemm8K<1536>, done, W4_GEMM8_SMEM);
    diffGemm8K<1536><<<g, 128, W4_GEMM8_SMEM, stream>>>(X8, Wp, Y, rows, N, alpha);
  }
}

void launchTransUpH16_768(const half* xn, const half* W1p, half* gated, size_t rows, int I, cudaStream_t stream) {
  static thread_local bool done = false;
  w4SmemOnce(diffTransUpH16K<768>, done, W4_GEMM16_SMEM);
  dim3 g = w4GridFor((rows + 127) / 128, I / 64);
  diffTransUpH16K<768><<<g, 128, W4_GEMM16_SMEM, stream>>>(xn, W1p, gated, rows, I);
}

void launchTransUp8_768(const F8* xn8, const F8* W1p, F8* gated8, size_t rows, int I, float alpha, float gScale, cudaStream_t stream) {
  static thread_local bool done = false;
  w4SmemOnce(diffTransUp8K<768>, done, W4_GEMM8_SMEM);
  dim3 g = w4GridFor((rows + 127) / 128, I / 64);
  diffTransUp8K<768><<<g, 128, W4_GEMM8_SMEM, stream>>>(xn8, W1p, gated8, rows, I, alpha, gScale);
}

}  // namespace sm89
