// Wave 6 (Round 2) dedicated sm_89 (Ada Lovelace / L40S) kernels:
//   16-bit:
//     - 1-kernel fused Pair Transition H16 (WM=6 WN=4, R=96, 24w, 96 KB, 79 regs, 0 spills, with FUSE_HEADS)
//     - 3-stage per-warp scaled-FP16 Triangle Input H16 (small-n fallback for LtF16 NT)
//   8-bit:
//     - ALL-HEAD-MAJOR [rows, 12, n, 32] Grid Attention pipeline:
//         lnQkvgBias8HM_384K (small-n fallback) -> flash8AllHmK -> gridOutAll384_8HmK
#include "sm89_opt.h"
#include <type_traits>

namespace sm89 {

constexpr float W6_LOG2E = 1.4426950408889634f;

__device__ __forceinline__ __half2 w6AsH2(uint32_t u) { return *reinterpret_cast<__half2*>(&u); }
__device__ __forceinline__ uint32_t w6AsU32(__half2 h) { return *reinterpret_cast<uint32_t*>(&h); }
__device__ __forceinline__ uint32_t w6PackH2(float a, float b) { return w6AsU32(__floats2half2_rn(a, b)); }
__device__ __forceinline__ float w6SigmH(float x) {
  float t; asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x)); return fmaf(0.5f, t, 0.5f);
}
__device__ __forceinline__ uint32_t w6Ex2h2(uint32_t x) {
  uint32_t y; asm("ex2.approx.f16x2 %0, %1;" : "=r"(y) : "r"(x)); return y;
}
__device__ __forceinline__ void w6CpAsync16(void* dst, const void* src, bool valid) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(src), "r"(valid ? 16 : 0) : "memory");
#else
  *reinterpret_cast<uint4*>(dst) = valid ? *reinterpret_cast<const uint4*>(src) : make_uint4(0, 0, 0, 0);
#endif
}
__device__ __forceinline__ void w6CpCommit() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}
template <int N> __device__ __forceinline__ void w6CpWait() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
#endif
}
__device__ __forceinline__ void w6Ldsm4(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void w6Ldsm4t(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void w6Mma16816h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
__device__ __forceinline__ void w6Mma16816f(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
#define W6_SM89 1
__device__ __forceinline__ void w6Mma8h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void w6Mma8f(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t w6E4m3x2h(uint32_t h) {
  unsigned short d; asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(d) : "r"(h)); return d;
}
__device__ __forceinline__ uint32_t w6F4ToE4m3(float a, float b, float c, float d) {
  uint32_t lo = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  uint32_t hi = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return lo | (hi << 16);
}
__device__ __forceinline__ unsigned short w6F2ToE4m3(float a, float b) {
  return (unsigned short)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}
#else
#define W6_SM89 0
__device__ __forceinline__ void w6Mma8h(uint32_t*, const uint32_t*, uint32_t, uint32_t) {}
__device__ __forceinline__ void w6Mma8f(float*, const uint32_t*, uint32_t, uint32_t) {}
__device__ __forceinline__ uint32_t w6E4m3x2h(uint32_t) { return 0; }
__device__ __forceinline__ uint32_t w6F4ToE4m3(float, float, float, float) { return 0; }
__device__ __forceinline__ unsigned short w6F2ToE4m3(float, float) { return 0; }
#endif

__device__ __forceinline__ int w6Sw64b(int r, int cBytes)  { return (r << 6) + (cBytes ^ (((r >> 1) & 3) << 4)); }
__device__ __forceinline__ int w6Sw128b(int r, int cBytes) { return (r << 7) + (cBytes ^ ((r & 7) << 4)); }
__device__ __forceinline__ int w6Sw32h(int r, int c)       { return (r << 5) + (c ^ (((r >> 1) & 3) << 3)); }
__device__ __forceinline__ int w6Sw64h(int r, int c)       { return (r << 6) + (c ^ ((r & 7) << 3)); }
__device__ __forceinline__ int w6Sw128h(int r, int c)      { return (r << 7) + (c ^ ((r & 7) << 3)); }
__device__ __forceinline__ int w6PSw64_8(int c, int r)     { return (c << 6) + (r ^ ((c & 3) << 4)); }
__device__ __forceinline__ int w6VtPerm64(int lk) {
  int g = lk & 31;
  return (lk & 32) + (g & 16) + ((g & 15) < 8 ? ((g & 7) >> 1) * 4 + (g & 1) : ((g & 7) >> 1) * 4 + 2 + (g & 1));
}

template <class PT> __device__ __forceinline__ void w6LdPair4(const PT* p, float& v0, float& v1, float& v2, float& v3) {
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

template <class PT> __device__ __forceinline__ void w6AddPair8(float* pair, size_t rowIdx, int col, int C, const uint4& ah, float alpha) {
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

template <class K> static void w6SmemOnce(K kernel, bool& done, size_t bytes) {
  if (!done) { cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes); done = true; }
}

// ============================================================================
// 1) 16-bit 1-Kernel Fused Pair Transition (WM=6, WN=4 -> R=96, 24w, 96 KB, 79 regs, 0 spills!)
// ============================================================================
__global__ void packFusedTransW1_H16K(const half* __restrict__ W1, half* __restrict__ out, int C, int I) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t total = (size_t)C * 2 * I;
  if (idx >= total) return;
  const int KC = C / 32;  // 12
  size_t tileIdx = idx >> 12;  // idx / 4096
  int rem = (int)(idx & 4095);
  int it = (int)(tileIdx / KC), kc = (int)(tileIdx - (size_t)it * KC);
  int lk = rem >> 7, ln = rem & 127;
  int k = kc * 32 + lk;
  int col = (ln < 64) ? (it * 64 + ln) : (I + it * 64 + (ln - 64));
  out[idx] = W1[(size_t)k * (2 * I) + col];
}

__global__ void packFusedTransW2_H16K(const half* __restrict__ W2, half* __restrict__ out, int I, int C) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t total = (size_t)I * C;
  if (idx >= total) return;
  const int NC = C / 128;  // 3
  size_t tileIdx = idx >> 12;  // idx / 4096
  int rem = (int)(idx & 4095);
  int it = (int)(tileIdx / (2 * NC));
  int remT = (int)(tileIdx - (size_t)it * (2 * NC));
  int k2 = remT / NC, ch = remT - k2 * NC;
  int lk = rem >> 7, ln = rem & 127;
  int k = it * 64 + k2 * 32 + lk;
  int n = ch * 128 + ln;
  out[idx] = W2[(size_t)k * C + n];
}

template <class PT, bool FUSE_HEADS = false>
__global__ void __launch_bounds__(6 * 4 * 32, 1)
fusedPairTransH16_384K(const float* __restrict__ inPair, float* __restrict__ outPair,
                       const float* __restrict__ sc, const float* __restrict__ of,
                       const half* __restrict__ W1, const half* __restrict__ W2,
                       size_t rows, int I,
                       const float* __restrict__ hSc = nullptr, const float* __restrict__ hOf = nullptr,
                       const half* __restrict__ Wh16 = nullptr, float* __restrict__ pl = nullptr) {
  constexpr int C = 384, WM = 6, WN = 4, R = 16 * WM;
  extern __shared__ __align__(16) unsigned char smem[];
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp / WN, wn = warp % WN;
  const size_t row0 = (size_t)blockIdx.x * R;

  half* Xs = reinterpret_cast<half*>(smem);
  half* myXs = Xs + wm * (16 * C);
  for (int lr = wn; lr < 16; lr += WN) {
    size_t gr = row0 + wm * 16 + lr;
    float v[12], s = 0.f, ss = 0.f;
    if (gr < rows) {
      const PT* xp = reinterpret_cast<const PT*>(inPair) + gr * C;
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        w6LdPair4(xp + (lane + 32 * kk) * 4, v[kk * 4 + 0], v[kk * 4 + 1], v[kk * 4 + 2], v[kk * 4 + 3]);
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
      h4.x = w6PackH2((v[kk * 4 + 0] - mean) * inv * s4.x + o4.x, (v[kk * 4 + 1] - mean) * inv * s4.y + o4.y);
      h4.y = w6PackH2((v[kk * 4 + 2] - mean) * inv * s4.z + o4.z, (v[kk * 4 + 3] - mean) * inv * s4.w + o4.w);
      *reinterpret_cast<uint2*>(myXs + kc * 512 + w6Sw32h(lr, ck)) = h4;
    }
  }
  __syncthreads();

  unsigned char* WsBase = smem + R * C * 2;
  auto Wst = [&](int s) { return reinterpret_cast<half*>(WsBase + s * 8192); };
  half* Gw = reinterpret_cast<half*>(WsBase + 16384) + wm * 512;  // 1 KB/wm, reused for k2=0 & k2=1! Total 96256 B <= 99 KB!
  auto issueW = [&](const half* srcTile, int st) {
    half* dst = Wst(st);
    if (tid < 512) {
      int k = tid >> 4, c = (tid & 15) << 3;
      w6CpAsync16(dst + w6Sw128h(k, c), srcTile + tid * 8, true);
    }
    w6CpCommit();
  };

  const int NTILES = I / 64, TOTAL_T = NTILES * 18;
  auto tilePtr = [&](int idx) -> const half* {
    int it = idx / 18, rem = idx - it * 18;
    return rem < 12 ? (W1 + (size_t)(it * 12 + rem) * 4096) : (W2 + (size_t)(it * 6 + rem - 12) * 4096);
  };
  issueW(tilePtr(0), 0);

  uint32_t acc[12][2] = {};  // 48 / 4 = 12
  const int l4 = lane >> 4, aLoc = w6Sw32h(lane & 15, l4 << 3);
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7);
  const int bBase0 = kl * 128 + ((l4 ^ (lane & 7)) << 3);

  int tIdx = 0;
  for (int it = 0; it < NTILES; ++it) {
    uint32_t upG[2][2] = {}, upV[2][2] = {};
#pragma unroll
    for (int kc = 0; kc < 12; ++kc) {
      int st = tIdx & 1;
      w6CpWait<0>();
      __syncthreads();
      if (tIdx + 1 < TOTAL_T) issueW(tilePtr(tIdx + 1), st ^ 1);
      const half* Bs = Wst(st);
      uint32_t a0[4], a1[4];
      w6Ldsm4(a0, myXs + kc * 512 + aLoc);
      w6Ldsm4(a1, myXs + kc * 512 + (aLoc ^ 16));
      int gnj = wn, vnj = 4 + wn;
      uint32_t bf0[4], bf1[4];
      w6Ldsm4t(bf0, Bs + (bBase0 ^ (gnj * 16)));
      w6Ldsm4t(bf1, Bs + 2048 + (bBase0 ^ (gnj * 16)));
      w6Mma16816h(upG[0], a0, bf0[0], bf0[1]); w6Mma16816h(upG[1], a0, bf0[2], bf0[3]);
      w6Mma16816h(upG[0], a1, bf1[0], bf1[1]); w6Mma16816h(upG[1], a1, bf1[2], bf1[3]);
      w6Ldsm4t(bf0, Bs + (bBase0 ^ (vnj * 16)));
      w6Ldsm4t(bf1, Bs + 2048 + (bBase0 ^ (vnj * 16)));
      w6Mma16816h(upV[0], a0, bf0[0], bf0[1]); w6Mma16816h(upV[1], a0, bf0[2], bf0[3]);
      w6Mma16816h(upV[0], a1, bf1[0], bf1[1]); w6Mma16816h(upV[1], a1, bf1[2], bf1[3]);
      ++tIdx;
    }
#pragma unroll
    for (int k2 = 0; k2 < 2; ++k2) {
      if (k2 == 1) __syncthreads();
      if ((wn >> 1) == k2) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          int gj = (wn & 1) * 2 + j;
          float2 g0 = __half22float2(w6AsH2(upG[j][0])), v0 = __half22float2(w6AsH2(upV[j][0]));
          float2 g1 = __half22float2(w6AsH2(upG[j][1])), v1 = __half22float2(w6AsH2(upV[j][1]));
          int col = gj * 8 + tig * 2;
          *reinterpret_cast<uint32_t*>(Gw + w6Sw32h(g, col))     = w6PackH2(g0.x * w6SigmH(g0.x) * v0.x, g0.y * w6SigmH(g0.y) * v0.y);
          *reinterpret_cast<uint32_t*>(Gw + w6Sw32h(g + 8, col)) = w6PackH2(g1.x * w6SigmH(g1.x) * v1.x, g1.y * w6SigmH(g1.y) * v1.y);
        }
      }
      __syncthreads();
      uint32_t ga0[4], ga1[4];
      w6Ldsm4(ga0, Gw + aLoc);
      w6Ldsm4(ga1, Gw + (aLoc ^ 16));
#pragma unroll
      for (int ch = 0; ch < 3; ++ch) {
        int st = tIdx & 1;
        w6CpWait<0>();
        __syncthreads();
        if (tIdx + 1 < TOTAL_T) issueW(tilePtr(tIdx + 1), st ^ 1);
        const half* Bs = Wst(st);
#pragma unroll
        for (int nj = 0; nj < 2; ++nj) {
          int gnj = wn * 2 + nj;
          uint32_t bf0[4], bf1[4];
          w6Ldsm4t(bf0, Bs + (bBase0 ^ (gnj * 16)));
          w6Ldsm4t(bf1, Bs + 2048 + (bBase0 ^ (gnj * 16)));
          int baseIdx = ch * 4 + 2 * nj;
          w6Mma16816h(acc[baseIdx],     ga0, bf0[0], bf0[1]);
          w6Mma16816h(acc[baseIdx + 1], ga0, bf0[2], bf0[3]);
          w6Mma16816h(acc[baseIdx],     ga1, bf1[0], bf1[1]);
          w6Mma16816h(acc[baseIdx + 1], ga1, bf1[2], bf1[3]);
        }
        ++tIdx;
      }
    }
  }
  __syncthreads();
  constexpr int COLS_W = 32;  // 128 / 4
  if constexpr (!FUSE_HEADS) {
    half* Os = reinterpret_cast<half*>(smem) + warp * 16 * COLS_W;
#pragma unroll
    for (int ch = 0; ch < 3; ++ch) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int col = j * 8 + tig * 2;
        *reinterpret_cast<uint32_t*>(Os + g * COLS_W + col)       = acc[ch * 4 + j][0];
        *reinterpret_cast<uint32_t*>(Os + (g + 8) * COLS_W + col) = acc[ch * 4 + j][1];
      }
      __syncwarp();
      const int cBase = ch * 128 + wn * COLS_W;
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        int idx = it * 32 + lane;
        int lr = idx >> 2, c8 = (idx & 3) << 3;
        size_t gr = row0 + wm * 16 + lr;
        if (gr >= rows) continue;
        uint4 ah = *reinterpret_cast<const uint4*>(Os + lr * COLS_W + c8);
        w6AddPair8<PT>(outPair, gr, cBase + c8, C, ah, 1.f);
      }
      __syncwarp();
    }
  } else {
    // Stage Wh16 [384, 16] half = 12288 B at smem + 81920 ([81920..94208) <= 96256 B, ZERO extra SMEM!)
    half* Wb = reinterpret_cast<half*>(smem + 81920);
    if (tid < 768) {
      int k = tid >> 1, c0 = (tid & 1) << 3;
      w6CpAsync16(Wb + k * 16 + (c0 ^ ((k & 4) << 1)), Wh16 + tid * 8, true);
    }
    w6CpCommit();
    half* Os  = reinterpret_cast<half*>(smem);            // [0..36864): 48 rows x 384 half (row-major acc)
    half* LnS = reinterpret_cast<half*>(smem + 36864);    // [36864..73728): 48 rows x 384 half (tile-major LN, disjoint!)
    float* PlS = reinterpret_cast<float*>(smem + 73728);  // [73728..76800): 16 heads x 48 rows float
    for (int halfB = 0; halfB < 2; ++halfB) {
      if (halfB == 1) __syncthreads();
      if ((wm / 3) == halfB) {
        int lwm = wm - halfB * 3;
        half* myRow = Os + lwm * 16 * C;
#pragma unroll
        for (int ch = 0; ch < 3; ++ch) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            int col = ch * 128 + wn * COLS_W + j * 8 + tig * 2;
            *reinterpret_cast<uint32_t*>(myRow + g * C + col)       = acc[ch * 4 + j][0];
            *reinterpret_cast<uint32_t*>(myRow + (g + 8) * C + col) = acc[ch * 4 + j][1];
          }
        }
      }
      __syncthreads();
      if (halfB == 0) { w6CpWait<0>(); __syncthreads(); }
      // All 24 warps cooperate on the 48 rows (2 rows/warp!): update pair + compute exact LN(new_pair)
      for (int r = warp; r < 48; r += 24) {
        size_t gr = row0 + halfB * 48 + r;
        float v[12], s = 0.f, ss = 0.f;
        if (gr < rows) {
          half* dlt = Os + r * C;
          if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
            __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(outPair) + gr * C;
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) {
              int c = (lane + 32 * kk) * 4;
              uint2 pw = *reinterpret_cast<const uint2*>(dst + c);
              uint2 dw = *reinterpret_cast<const uint2*>(dlt + c);
              __nv_bfloat162* pp = reinterpret_cast<__nv_bfloat162*>(&pw);
              const half2* dd = reinterpret_cast<const half2*>(&dw);
              float2 x0 = __bfloat1622float2(pp[0]), x1 = __bfloat1622float2(pp[1]);
              float2 y0 = __half22float2(dd[0]),     y1 = __half22float2(dd[1]);
              pp[0] = __floats2bfloat162_rn(x0.x + y0.x, x0.y + y0.y);
              pp[1] = __floats2bfloat162_rn(x1.x + y1.x, x1.y + y1.y);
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
              float4 pv = *reinterpret_cast<const float4*>(dst + c);
              uint2 dw = *reinterpret_cast<const uint2*>(dlt + c);
              const half2* dd = reinterpret_cast<const half2*>(&dw);
              float2 y0 = __half22float2(dd[0]), y1 = __half22float2(dd[1]);
              pv.x += y0.x; pv.y += y0.y; pv.z += y1.x; pv.w += y1.y;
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
        half* myTile = LnS + (r >> 4) * (16 * C);
        int lr = r & 15;
#pragma unroll
        for (int kk = 0; kk < 3; ++kk) {
          int c = (lane + 32 * kk) * 4;
          float4 s4 = __ldg(reinterpret_cast<const float4*>(hSc + c));
          float4 o4 = __ldg(reinterpret_cast<const float4*>(hOf + c));
          uint2 h4;
          h4.x = w6PackH2((v[kk * 4 + 0] - mean) * inv * s4.x + o4.x, (v[kk * 4 + 1] - mean) * inv * s4.y + o4.y);
          h4.y = w6PackH2((v[kk * 4 + 2] - mean) * inv * s4.z + o4.z, (v[kk * 4 + 3] - mean) * inv * s4.w + o4.w);
          int kc = c >> 5, ck = c & 31;
          *reinterpret_cast<uint2*>(myTile + kc * 512 + w6Sw32h(lr, ck)) = h4;
        }
      }
      __syncthreads();
      if (warp < 3) {
        const half* myTile = LnS + warp * (16 * C);
        const int bCl = l4 << 3;
        float bacc[2][4] = {};
#pragma unroll
        for (int kc = 0; kc < 12; ++kc) {
          uint32_t a0[4], a1[4], bf0[4], bf1[4];
          w6Ldsm4(a0, myTile + kc * 512 + aLoc);
          w6Ldsm4(a1, myTile + kc * 512 + (aLoc ^ 16));
          int k0 = kc * 32 + kl, k1 = k0 + 16;
          w6Ldsm4t(bf0, Wb + k0 * 16 + (bCl ^ ((k0 & 4) << 1)));
          w6Ldsm4t(bf1, Wb + k1 * 16 + (bCl ^ ((k1 & 4) << 1)));
          w6Mma16816f(bacc[0], a0, bf0[0], bf0[1]); w6Mma16816f(bacc[1], a0, bf0[2], bf0[3]);
          w6Mma16816f(bacc[0], a1, bf1[0], bf1[1]); w6Mma16816f(bacc[1], a1, bf1[2], bf1[3]);
        }
        int lr0 = warp * 16 + g, lr1 = lr0 + 8;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          int h = nt * 8 + tig * 2;
          PlS[h * 48 + lr0] = bacc[nt][0]; PlS[(h + 1) * 48 + lr0] = bacc[nt][1];
          PlS[h * 48 + lr1] = bacc[nt][2]; PlS[(h + 1) * 48 + lr1] = bacc[nt][3];
        }
      }
      __syncthreads();
      if (warp < 16) {
        for (int r = lane; r < 48; r += 32) {
          size_t gr = row0 + halfB * 48 + r;
          if (gr < rows) pl[(size_t)warp * rows + gr] = PlS[warp * 48 + r];
        }
      }
    }
  }
}

// ============================================================================
// 2) 16-bit 2-Stage Per-Warp Scaled-FP16 Triangle Input (feeds LtF16 NT for BOTH directions!)
// ============================================================================
template <class PT, bool TR>
__global__ void __launch_bounds__(128, 2)
triInFusedH16V2_384K(const float* __restrict__ pair, const float* __restrict__ mask,
                     const float* __restrict__ sc, const float* __restrict__ of,
                     const half* __restrict__ Wp, half* __restrict__ a, half* __restrict__ b,
                     half* __restrict__ t2, int n, int np, size_t cs, float abScale) {
  constexpr int C = 384, R = 64, NTH = 128, NAB = 12, NT = 15;
  extern __shared__ __align__(16) unsigned char smem[];
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const size_t pp = (size_t)np * np, row0 = (size_t)blockIdx.x * R;

  uint32_t xa[24][4];
  const int l4 = lane >> 4, aLoc = w6Sw32h(lane & 15, l4 << 3);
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
    if (lr == g) msk0 = mv * abScale;
    if (lr == g + 8) msk1 = mv * abScale;
    float v[12], s = 0.f, ss = 0.f;
    if (real) {
      const PT* xp = reinterpret_cast<const PT*>(pair) + pr * C;
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        w6LdPair4(xp + (lane + 32 * kk) * 4, v[kk * 4 + 0], v[kk * 4 + 1], v[kk * 4 + 2], v[kk * 4 + 3]);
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
      h4.x = w6PackH2((v[kk * 4 + 0] - mean) * inv * s4.x + o4.x, (v[kk * 4 + 1] - mean) * inv * s4.y + o4.y);
      h4.y = w6PackH2((v[kk * 4 + 2] - mean) * inv * s4.z + o4.z, (v[kk * 4 + 3] - mean) * inv * s4.w + o4.w);
      *reinterpret_cast<uint2*>(myXs + kc * 512 + w6Sw32h(lr, ck)) = h4;
    }
  }
  __syncwarp();
#pragma unroll
  for (int kc = 0; kc < 12; ++kc) {
    w6Ldsm4(xa[2 * kc],     myXs + kc * 512 + aLoc);
    w6Ldsm4(xa[2 * kc + 1], myXs + kc * 512 + (aLoc ^ 16));
  }
  __syncthreads();

  auto Wst = [&](int s) { return reinterpret_cast<half*>(smem + s * 8192); };
  auto issueW = [&](int sIdx, int st) {
    half* dst = Wst(st);
    const half* src = Wp + (size_t)sIdx * 4096;
#pragma unroll
    for (int u = tid; u < 512; u += NTH) {
      int k = u >> 4, c = (u & 15) << 3;
      w6CpAsync16(dst + w6Sw128h(k, c), src + u * 8, true);
    }
    w6CpCommit();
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
      int sIdx = t * 12 + kc, st = sIdx % 3;
      w6CpWait<1>();
      __syncthreads();
      if (sIdx + 2 < TOTAL_S) issueW(sIdx + 2, (sIdx + 2) % 3);
      else w6CpCommit();
      const half* Bs = Wst(st);
#pragma unroll
      for (int nj = 0; nj < 8; ++nj) {
        uint32_t bf0[4], bf1[4];
        w6Ldsm4t(bf0, Bs + (bBase0 ^ (nj * 16)));
        w6Ldsm4t(bf1, Bs + 2048 + (bBase0 ^ (nj * 16)));
        w6Mma16816h(acc[2 * nj],     xa[2 * kc],     bf0[0], bf0[1]);
        w6Mma16816h(acc[2 * nj + 1], xa[2 * kc],     bf0[2], bf0[3]);
        w6Mma16816h(acc[2 * nj],     xa[2 * kc + 1], bf1[0], bf1[1]);
        w6Mma16816h(acc[2 * nj + 1], xa[2 * kc + 1], bf1[2], bf1[3]);
      }
    }
    if (t < NAB) {
      // Per-warp Ta/Tb (2 KB/warp = 8 KB total at smem + 24 KB <= 48 KB, ZERO __syncthreads()!)
      half* Ta = reinterpret_cast<half*>(smem + 3 * 8192) + warp * (2 * 32 * 16);
      half* Tb = Ta + 32 * 16;
#pragma unroll
      for (int h2 = 0; h2 < 2; ++h2) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          int chl = h2 * 16 + j * 4 + tig;
          float2 p0 = __half22float2(w6AsH2(acc[h2 * 8 + j][0])),     p1 = __half22float2(w6AsH2(acc[h2 * 8 + j][1]));
          float2 q0 = __half22float2(w6AsH2(acc[h2 * 8 + j + 4][0])), q1 = __half22float2(w6AsH2(acc[h2 * 8 + j + 4][1]));
          Ta[chl * 16 + g]     = __float2half(p0.x * w6SigmH(q0.x) * msk0);
          Tb[chl * 16 + g]     = __float2half(p0.y * w6SigmH(q0.y) * msk0);
          Ta[chl * 16 + g + 8] = __float2half(p1.x * w6SigmH(q1.x) * msk1);
          Tb[chl * 16 + g + 8] = __float2half(p1.y * w6SigmH(q1.y) * msk1);
        }
      }
      __syncwarp();
      size_t q = row0 + warp * 16;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        int idx = lane + 32 * i, chl = idx >> 1, r8 = (idx & 1) << 3;
        if (q + r8 < cs) {
          size_t at = (size_t)(t * 32 + chl) * cs + q + r8;
          *reinterpret_cast<uint4*>(a + at) = *reinterpret_cast<const uint4*>(Ta + chl * 16 + r8);
          *reinterpret_cast<uint4*>(b + at) = *reinterpret_cast<const uint4*>(Tb + chl * 16 + r8);
        }
      }
      __syncwarp();
    } else {
      half* Os = reinterpret_cast<half*>(smem + 3 * 8192) + warp * 16 * 128;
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
        int idx = it * 32 + lane, lr = idx >> 4, c8 = (idx & 15) << 3;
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
  w6CpWait<0>();
}

// ============================================================================
// 5) 8-bit ALL-HEAD-MAJOR [rows, 12, n, 32] Grid Attention Pipeline!
// ============================================================================

// 5a) 2-stage LnQkvgBias8 writing Head-Major Q8, K8, G8 [rows, 12, n, 32] + Vt8 [rows, 384, NK] + bias!
template <class PT, bool TR, bool SWAP_BIAS, bool DO_BIAS>
__global__ void __launch_bounds__(128, 3)
lnQkvgBias8HM_384K(const float* __restrict__ pair, const float* __restrict__ sc, const float* __restrict__ of,
                   const F8* __restrict__ Wqkvg, const F8* __restrict__ Wbias8, const float* __restrict__ biasInv,
                   F8* __restrict__ Q8, F8* __restrict__ K8, F8* __restrict__ Vt8, F8* __restrict__ G8,
                   half* __restrict__ bias, int n, int NK, int heads, int biasStride,
                   size_t r0, float alphaQkvg, float qScaleLog2e) {
#if W6_SM89
  constexpr int C = 384, W = 384, NTH = 128;
  extern __shared__ __align__(16) unsigned char smem[];
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int k0 = (int)blockIdx.x * 64;
  const size_t rl = (size_t)blockIdx.y;
  const size_t r = r0 + rl;

  unsigned char* myXs = smem + warp * (16 * C);  // 24 KB
  for (int lr = 0; lr < 16; ++lr) {
    int pos = k0 + warp * 16 + lr;
    float v[12], s = 0.f, ss = 0.f;
    if (pos < n) {
      size_t pr = TR ? ((size_t)pos * n + r) : (r * n + pos);
      const PT* xp = reinterpret_cast<const PT*>(pair) + pr * C;
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        w6LdPair4(xp + (lane + 32 * kk) * 4, v[kk * 4 + 0], v[kk * 4 + 1], v[kk * 4 + 2], v[kk * 4 + 3]);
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
      *reinterpret_cast<uint32_t*>(myXs + kc * 1024 + w6Sw64b(lr, ck)) = w6F4ToE4m3(
        ((v[kk * 4 + 0] - mean) * inv * s4.x + o4.x) * XN_SCALE,
        ((v[kk * 4 + 1] - mean) * inv * s4.y + o4.y) * XN_SCALE,
        ((v[kk * 4 + 2] - mean) * inv * s4.z + o4.z) * XN_SCALE,
        ((v[kk * 4 + 3] - mean) * inv * s4.w + o4.w) * XN_SCALE);
    }
  }
  __syncwarp();
  uint32_t xa[12][4];
  const int aLoc = w6Sw64b(lane & 15, (lane >> 4) << 4);
#pragma unroll
  for (int kc = 0; kc < 6; ++kc) {
    w6Ldsm4(xa[2 * kc],     myXs + kc * 1024 + aLoc);
    w6Ldsm4(xa[2 * kc + 1], myXs + kc * 1024 + (aLoc ^ 32));
  }
  __syncthreads();

  auto Wst = [&](int s) { return smem + s * 8192; };
  auto issueW = [&](const F8* srcTile, int st) {
    unsigned char* dst = Wst(st);
    const unsigned char* src = reinterpret_cast<const unsigned char*>(srcTile);
#pragma unroll
    for (int u = tid; u < 512; u += NTH) {
      int ln = u >> 2, lk = (u & 3) << 4;
      w6CpAsync16(dst + w6Sw64b(ln, lk), src + u * 16, true);
    }
    w6CpCommit();
  };
  issueW(Wqkvg, 0);

  const int bn0 = (lane & 7) + ((lane >> 4) << 3);
  const int bBase = w6Sw64b(bn0, ((lane >> 3) & 1) << 4);
  unsigned char* OsBase = smem + 2 * 8192;  // 16..24 KB (8 KB)

#pragma unroll 1
  for (int t = 0; t < 12; ++t) {
    uint32_t acc[16][2] = {};
#pragma unroll
    for (int kc = 0; kc < 6; ++kc) {
      int sIdx = t * 6 + kc, st = sIdx & 1;
      w6CpWait<0>();
      __syncthreads();
      if (sIdx + 1 < 72) {
        issueW(Wqkvg + (size_t)(sIdx + 1) * 8192, st ^ 1);
      } else if constexpr (DO_BIAS) {
        // sIdx == 71 (st == 1): load Wbias8 (6 KB) into Wst(0) (all warps finished Wst(0) at sIdx==70!)
        unsigned char* dst = Wst(0);
        const unsigned char* src = reinterpret_cast<const unsigned char*>(Wbias8);
#pragma unroll
        for (int u = tid; u < 384; u += NTH) {
          int blk = u >> 6, rem = u & 63;
          int ln = rem >> 2, lk = (rem & 3) << 4;
          w6CpAsync16(dst + blk * 1024 + w6Sw64b(ln, lk), src + u * 16, true);
        }
        w6CpCommit();
      }
      const unsigned char* Bs = Wst(st);
#pragma unroll
      for (int nj = 0; nj < 8; ++nj) {
        uint32_t bf0[4], bf1[4];
        w6Ldsm4(bf0, Bs + bBase + nj * 1024);
        w6Ldsm4(bf1, Bs + (bBase ^ 32) + nj * 1024);
        w6Mma8h(acc[2 * nj],     xa[2 * kc],     bf0[0], bf0[1]);
        w6Mma8h(acc[2 * nj + 1], xa[2 * kc],     bf0[2], bf0[3]);
        w6Mma8h(acc[2 * nj],     xa[2 * kc + 1], bf1[0], bf1[1]);
        w6Mma8h(acc[2 * nj + 1], xa[2 * kc + 1], bf1[2], bf1[3]);
      }
    }
    const int kind = t / 3;
    const int chunk = t - kind * 3;
    const float scOut = (kind == 0) ? (alphaQkvg * qScaleLog2e) : alphaQkvg;
    if (kind == 2) {
      unsigned char* VtS = OsBase;
      int lr0 = warp * 16 + g, lr1 = lr0 + 8;
      int p0 = w6VtPerm64(lr0), p1 = w6VtPerm64(lr1);
      bool ok0 = (k0 + lr0 < n), ok1 = (k0 + lr1 < n);
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        int col = j * 8 + tig * 2;
        if (ok0) {
          float2 f0 = __half22float2(w6AsH2(acc[j][0]));
          unsigned short e0 = w6F2ToE4m3(f0.x * scOut, f0.y * scOut);
          VtS[col * 64 + p0]       = (unsigned char)(e0 & 0xFF);
          VtS[(col + 1) * 64 + p0] = (unsigned char)(e0 >> 8);
        } else { VtS[col * 64 + p0] = 0; VtS[(col + 1) * 64 + p0] = 0; }
        if (ok1) {
          float2 f1 = __half22float2(w6AsH2(acc[j][1]));
          unsigned short e1 = w6F2ToE4m3(f1.x * scOut, f1.y * scOut);
          VtS[col * 64 + p1]       = (unsigned char)(e1 & 0xFF);
          VtS[(col + 1) * 64 + p1] = (unsigned char)(e1 >> 8);
        } else { VtS[col * 64 + p1] = 0; VtS[(col + 1) * 64 + p1] = 0; }
      }
      __syncthreads();
      const int cBase = chunk * 128;
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        int idx = it * 128 + tid;
        int ch = idx >> 2, p16 = (idx & 3) << 4;
        *reinterpret_cast<uint4*>(Vt8 + (rl * W + cBase + ch) * (size_t)NK + k0 + p16) =
          *reinterpret_cast<const uint4*>(VtS + ch * 64 + p16);
      }
      __syncthreads();
    } else {
      F8* dst = (kind == 0) ? Q8 : (kind == 1) ? K8 : G8;
      unsigned char* Os = OsBase + warp * 16 * 128;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        int col = j * 8 + tig * 2;
        float2 f0 = __half22float2(w6AsH2(acc[j][0])), f1 = __half22float2(w6AsH2(acc[j][1]));
        *reinterpret_cast<unsigned short*>(Os + g * 128 + col)       = w6F2ToE4m3(f0.x * scOut, f0.y * scOut);
        *reinterpret_cast<unsigned short*>(Os + (g + 8) * 128 + col) = w6F2ToE4m3(f1.x * scOut, f1.y * scOut);
      }
      __syncwarp();
      // Write Head-Major [rows, 12, n, 32]: 512B (4 full 128B cache lines!) per coalesced warp store!
      const int h0 = chunk * 4;
      const int lr = lane >> 1, d16 = (lane & 1) << 4;
      const int pos = k0 + warp * 16 + lr;
      if (pos < n) {
#pragma unroll
        for (int dh = 0; dh < 4; ++dh) {
          *reinterpret_cast<uint4*>(dst + ((rl * 12 + h0 + dh) * (size_t)n + pos) * 32 + d16) =
            *reinterpret_cast<const uint4*>(Os + lr * 128 + dh * 32 + d16);
        }
      }
      __syncwarp();
    }
  }
  if constexpr (DO_BIAS) {
    w6CpWait<0>();
    __syncthreads();
    const unsigned char* Bs = Wst(0);
    float bacc[2][4] = {};
#pragma unroll
    for (int kc = 0; kc < 6; ++kc) {
      uint32_t bf0[4], bf1[4];
      w6Ldsm4(bf0, Bs + kc * 1024 + bBase);
      w6Ldsm4(bf1, Bs + kc * 1024 + (bBase ^ 32));
      w6Mma8f(bacc[0], xa[2 * kc],     bf0[0], bf0[1]);
      w6Mma8f(bacc[1], xa[2 * kc],     bf0[2], bf0[3]);
      w6Mma8f(bacc[0], xa[2 * kc + 1], bf1[0], bf1[1]);
      w6Mma8f(bacc[1], xa[2 * kc + 1], bf1[2], bf1[3]);
    }
    const float kLog = W6_LOG2E / XN_SCALE;
    half* BsOut = reinterpret_cast<half*>(OsBase);
    int lr0 = warp * 16 + g, lr1 = lr0 + 8;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      int h = nt * 8 + tig * 2;
      float s0 = __ldg(biasInv + h) * kLog, s1 = __ldg(biasInv + h + 1) * kLog;
      BsOut[h * 64 + lr0]       = __float2half(bacc[nt][0] * s0);
      BsOut[(h + 1) * 64 + lr0] = __float2half(bacc[nt][1] * s1);
      BsOut[h * 64 + lr1]       = __float2half(bacc[nt][2] * s0);
      BsOut[(h + 1) * 64 + lr1] = __float2half(bacc[nt][3] * s1);
    }
    __syncthreads();
    for (int h = warp; h < heads; h += 4) {
      if constexpr (!TR || SWAP_BIAS) {
        int p0 = lane * 2;
        if (k0 + p0 + 1 < n) {
          *reinterpret_cast<uint32_t*>(bias + ((size_t)h * n + r) * biasStride + k0 + p0) =
            *reinterpret_cast<const uint32_t*>(BsOut + h * 64 + p0);
        } else if (k0 + p0 < n) {
          bias[((size_t)h * n + r) * biasStride + k0 + p0] = BsOut[h * 64 + p0];
        }
      } else {
        for (int p = lane; p < 64; p += 32) {
          int pos = k0 + p;
          if (pos < n) bias[((size_t)h * n + pos) * biasStride + r] = BsOut[h * 64 + p];
        }
      }
    }
  }
#endif
}

// 5b) ALL-HEAD-MAJOR Flash8 D=32 (160 regs, 0 spills, 3.3x faster Q/G/out8, NEVER transposes out8!)
template <int WARPS, int MT, int RR, int MINB, bool SPEC, int SW>
__global__ void __launch_bounds__(WARPS * RR * 32, MINB)
flash8AllHmK(const F8* __restrict__ Q8, const F8* __restrict__ K8, const F8* __restrict__ Vt8,
             const F8* __restrict__ G8, const half* __restrict__ bias, int biasStride,
             F8* __restrict__ out8, int n, int NK, int heads, size_t rows) {
#if W6_SM89
  constexpr int D = 32, BK = 64, BQ = 16 * MT * WARPS, NT = WARPS * RR * 32, NTR = WARPS * 32;
  constexpr int KSTR = BK * D, VSTR = D * BK, KV = KSTR + VSTR, BSTR = BQ * BK * 2, STAGE = RR * KV + BSTR;
  extern __shared__ __align__(16) unsigned char smem[];
  const int W = heads * D;
  const int q0 = (int)blockIdx.x * BQ;
  const size_t perHead = (rows + RR - 1) / RR;
  unsigned bh = blockIdx.y;
  if constexpr (SW == -1) bh = (blockIdx.y % (unsigned)heads) * (unsigned)perHead + blockIdx.y / (unsigned)heads;
  const int h = (int)(bh / (unsigned)perHead);
  const size_t rBase = (size_t)(bh % (unsigned)perHead) * RR;
  const int tid = (int)threadIdx.x, rw = tid / NTR, tloc = tid - rw * NTR;
  const int warp = tloc >> 5, lane = tloc & 31, g = lane >> 2, tig = lane & 3;
  const size_t rl = rBase + rw;
  const bool live = rl < rows;

  auto Kst = [&](int s) { return smem + s * STAGE + rw * KV; };
  auto Vst = [&](int s) { return Kst(s) + KSTR; };
  auto Bst = [&](int s) { return reinterpret_cast<half*>(smem + s * STAGE + RR * KV); };
  auto kOff = [](int key, int c16) { return key * D + ((c16 ^ ((key >> 2) & 1)) << 4); };
  auto vOff = [](int dim, int k16) { return dim * BK + ((k16 ^ ((dim >> 1) & 3)) << 4); };

  const size_t rlSafe = live ? rl : (size_t)0;
  const size_t hmOff = (rlSafe * heads + h) * (size_t)n * D;
  const uint8_t* qBase = reinterpret_cast<const uint8_t*>(Q8) + hmOff;
  const uint8_t* kRow  = reinterpret_cast<const uint8_t*>(K8) + hmOff;
  const uint8_t* gBase = reinterpret_cast<const uint8_t*>(G8) + hmOff;
  uint8_t* oBase = reinterpret_cast<uint8_t*>(out8) + hmOff;
  const uint8_t* vtRow = reinterpret_cast<const uint8_t*>(Vt8) + (rlSafe * W + h * D) * (size_t)NK;
  const half* biasHead = bias + (size_t)h * n * biasStride;

  auto issue = [&](int j0, int st) {
    uint8_t* Ks = Kst(st); uint8_t* Vs = Vst(st); half* Bs = Bst(st);
#pragma unroll
    for (int u = tloc; u < BK * 2; u += NTR) {
      int lk = u >> 1, c16 = u & 1, pos = j0 + lk;
      bool ok = live && pos < n;
      w6CpAsync16(Ks + kOff(lk, c16), ok ? kRow + (size_t)pos * D + (c16 << 4) : kRow, ok);
    }
#pragma unroll
    for (int u = tloc; u < D * 4; u += NTR) {
      int dim = u >> 2, k16 = u & 3;
      w6CpAsync16(Vs + vOff(dim, k16), live ? vtRow + (size_t)dim * NK + j0 + (k16 << 4) : vtRow, live);
    }
#pragma unroll
    for (int u = tid; u < BQ * 8; u += NT) {
      int qi = u >> 3, c = (u & 7) << 3, i = q0 + qi;
      bool ok = i < n && j0 + c < n;
      w6CpAsync16(Bs + w6Sw64h(qi, c), ok ? biasHead + (size_t)i * biasStride + j0 + c : biasHead, ok);
    }
    w6CpCommit();
  };

  issue(0, 0);
  // Coalesced uint4 load of Q8 into stage-1 SMEM (12 * 1024 = 12 KB <= STAGE!)
  uint8_t* Qs = smem + STAGE + (size_t)(tid >> 5) * (16 * MT) * 32;
#pragma unroll
  for (int it = 0; it < MT; ++it) {
    int idx = it * 32 + lane, r = idx >> 1, c16 = (idx & 1) << 4;
    int qi = q0 + warp * 16 * MT + r;
    if (live && qi < n) *reinterpret_cast<uint4*>(Qs + r * 32 + c16) = *reinterpret_cast<const uint4*>(qBase + (size_t)qi * D + c16);
    else                *reinterpret_cast<uint4*>(Qs + r * 32 + c16) = make_uint4(0, 0, 0, 0);
  }
  __syncwarp();
  uint32_t qa[MT][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    int r0 = mt * 16 + g, r1 = r0 + 8;
    qa[mt][0] = *reinterpret_cast<const uint32_t*>(Qs + r0 * 32 + 4 * tig);
    qa[mt][1] = *reinterpret_cast<const uint32_t*>(Qs + r1 * 32 + 4 * tig);
    qa[mt][2] = *reinterpret_cast<const uint32_t*>(Qs + r0 * 32 + 16 + 4 * tig);
    qa[mt][3] = *reinterpret_cast<const uint32_t*>(Qs + r1 * 32 + 16 + 4 * tig);
  }
  __syncthreads();

  float o[MT][4][4] = {}, lsum[MT][4] = {};
  float mx[MT][2];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) mx[mt][0] = mx[mt][1] = -INFINITY;
  const int tiles = (n + BK - 1) / BK;
  const int bCol = (lane >> 4) * 8;

  for (int tile = 0; tile < tiles; ++tile) {
    int st = tile & 1;
    if (tile + 1 < tiles) { issue((tile + 1) * BK, st ^ 1); w6CpWait<1>(); } else w6CpWait<0>();
    __syncthreads();
    const uint8_t* Ks = Kst(st); const uint8_t* Vs = Vst(st); const half* Bs = Bst(st);
    uint32_t sh[MT][8][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      int bRow = warp * 16 * MT + mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
      for (int nt = 0; nt < 8; nt += 2) {
        uint32_t r4[4]; w6Ldsm4(r4, Bs + w6Sw64h(bRow, nt * 8 + bCol));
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
      w6Ldsm4(kb, Ks + kOff(key, qm & 1));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) { w6Mma8h(sh[mt][nt], qa[mt], kb[0], kb[1]); w6Mma8h(sh[mt][nt + 1], qa[mt], kb[2], kb[3]); }
    }
    __half2 hn[MT][2];
    float t0_[MT], t1_[MT];
    bool over = false;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      __half2 x0 = w6AsH2(sh[mt][0][0]), x1 = w6AsH2(sh[mt][0][1]);
#pragma unroll
      for (int nt = 1; nt < 8; ++nt) { x0 = __hmax2(x0, w6AsH2(sh[mt][nt][0])); x1 = __hmax2(x1, w6AsH2(sh[mt][nt][1])); }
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
        auto e = [&](int nt, int hr) { return w6E4m3x2h(w6Ex2h2(w6AsU32(__hsub2(w6AsH2(sh[mt][nt][hr]), hn[mt][hr])))); };
        pa[mt][0] = e(4 * t, 0) | (e(4 * t + 1, 0) << 16);
        pa[mt][1] = e(4 * t, 1) | (e(4 * t + 1, 1) << 16);
        pa[mt][2] = e(4 * t + 2, 0) | (e(4 * t + 3, 0) << 16);
        pa[mt][3] = e(4 * t + 2, 1) | (e(4 * t + 3, 1) << 16);
        w6Mma8f(lsum[mt], pa[mt], 0x38383838u, 0x38383838u);
      }
#pragma unroll
      for (int et = 0; et < 4; et += 2) {
        uint32_t vb[4];
        int qm = lane >> 3, dim = et * 8 + (qm >> 1) * 8 + (lane & 7);
        w6Ldsm4(vb, Vs + vOff(dim, t * 2 + (qm & 1)));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) { w6Mma8f(o[mt][et], pa[mt], vb[0], vb[1]); w6Mma8f(o[mt][et + 1], pa[mt], vb[2], vb[3]); }
      }
    }
    __syncthreads();
  }
  // SMEM-staged coalesced uint4 G8 load & out8 store (stride 48 is 16B-aligned + bank-conflict-free!)
  uint8_t* Os = smem + (size_t)(tid >> 5) * (16 * MT) * 48;
#pragma unroll
  for (int it = 0; it < MT; ++it) {
    int idx = it * 32 + lane, r = idx >> 1, c16 = (idx & 1) << 4;
    int qi = q0 + warp * 16 * MT + r;
    if (live && qi < n) *reinterpret_cast<uint4*>(Os + r * 48 + c16) = *reinterpret_cast<const uint4*>(gBase + (size_t)qi * D + c16);
    else                *reinterpret_cast<uint4*>(Os + r * 48 + c16) = make_uint4(0, 0, 0, 0);
  }
  __syncwarp();
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    int r0 = mt * 16 + g, r1 = r0 + 8;
    float inv0 = 1.f / lsum[mt][0], inv1 = 1.f / lsum[mt][2];
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      int e = et * 8 + tig * 2;
      __nv_fp8x2_e4m3 g0, g1;
      g0.__x = *reinterpret_cast<const __nv_fp8x2_storage_t*>(Os + r0 * 48 + e);
      g1.__x = *reinterpret_cast<const __nv_fp8x2_storage_t*>(Os + r1 * 48 + e);
      float2 a = float2(g0), b = float2(g1);
      *reinterpret_cast<unsigned short*>(Os + r0 * 48 + e) = w6F2ToE4m3(o[mt][et][0] * inv0 * w6SigmH(a.x), o[mt][et][1] * inv0 * w6SigmH(a.y));
      *reinterpret_cast<unsigned short*>(Os + r1 * 48 + e) = w6F2ToE4m3(o[mt][et][2] * inv1 * w6SigmH(b.x), o[mt][et][3] * inv1 * w6SigmH(b.y));
    }
  }
  __syncwarp();
#pragma unroll
  for (int it = 0; it < MT; ++it) {
    int idx = it * 32 + lane, r = idx >> 1, c16 = (idx & 1) << 4;
    int qi = q0 + warp * 16 * MT + r;
    if (live && qi < n) *reinterpret_cast<uint4*>(oBase + (size_t)qi * D + c16) = *reinterpret_cast<const uint4*>(Os + r * 48 + c16);
  }
#endif
}

// 5c) Single-read all-384-cols GridOut 8-bit directly from Head-Major X8 [rows, 12, n, 32] -> pair!
// WM=4, WN=1, R=64, 2 blocks/SM (40960 B SMEM), handles both trOut=false and trOut=true with full 256B coalesced pair adds!
template <class PT, bool TR_OUT>
__global__ void __launch_bounds__(128, 2)
gridOutAll384_8HmK(const F8* __restrict__ X8, const F8* __restrict__ Wp, float* __restrict__ pair,
                   int n, size_t r0, float alpha) {
#if W6_SM89
  constexpr int C = 384, R = 64, NTH = 128;
  extern __shared__ __align__(16) unsigned char smem[];
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int k0 = (int)blockIdx.x * R;
  const size_t rl = (size_t)blockIdx.y;
  const size_t r = r0 + rl;

  // Load 12 heads x 64 pos x 32 B = 24576 B (each head = 2 KB contiguous -> 100% coalesced 128B lines!)
  unsigned char* Xs = smem;
  const int rLd = tid >> 1, d16 = (tid & 1) << 4;
  const bool okLd = (k0 + rLd) < n;
  const int rBlockOff = (rLd >> 4) * (16 * C);
  const int rIn16 = rLd & 15;
#pragma unroll
  for (int h = 0; h < 12; ++h) {
    int kc = h >> 1, ck = ((h & 1) << 5) | d16;
    const F8* src = X8 + ((rl * 12 + h) * (size_t)n + (okLd ? (k0 + rLd) : 0)) * 32 + d16;
    w6CpAsync16(Xs + rBlockOff + kc * 1024 + w6Sw64b(rIn16, ck), src, okLd);
  }
  w6CpCommit();

  unsigned char* WsBase = Xs + R * C;  // 24576..40960 B
  auto Wst = [&](int s) { return WsBase + s * 8192; };
  auto issueW = [&](int idx, int st) {
    unsigned char* dst = Wst(st);
    const unsigned char* src = reinterpret_cast<const unsigned char*>(Wp) + (size_t)idx * 8192;
#pragma unroll
    for (int u = tid; u < 512; u += NTH) {
      int ln = u >> 2, lk = (u & 3) << 4;
      w6CpAsync16(dst + w6Sw64b(ln, lk), src + u * 16, true);
    }
    w6CpCommit();
  };
  issueW(0, 0);
  w6CpWait<1>();
  __syncthreads();

  const int aLoc = w6Sw64b(lane & 15, (lane >> 4) << 4);
  const int bn0 = (lane & 7) + ((lane >> 4) << 3);
  const int bBase = w6Sw64b(bn0, ((lane >> 3) & 1) << 4);
  const unsigned char* myXs = Xs + warp * (16 * C);
  uint32_t acc[3][16][2] = {};

#pragma unroll
  for (int ch = 0; ch < 3; ++ch) {
#pragma unroll
    for (int kc = 0; kc < 6; ++kc) {
      int sIdx = ch * 6 + kc, st = sIdx & 1;
      w6CpWait<0>();
      __syncthreads();
      if (sIdx + 1 < 18) issueW(sIdx + 1, st ^ 1);
      const unsigned char* Bs = Wst(st);
      uint32_t a0[4], a1[4];
      w6Ldsm4(a0, myXs + kc * 1024 + aLoc);
      w6Ldsm4(a1, myXs + kc * 1024 + (aLoc ^ 32));
#pragma unroll
      for (int nj = 0; nj < 8; ++nj) {
        uint32_t bf0[4], bf1[4];
        w6Ldsm4(bf0, Bs + bBase + nj * 1024);
        w6Ldsm4(bf1, Bs + (bBase ^ 32) + nj * 1024);
        w6Mma8h(acc[ch][2 * nj],     a0, bf0[0], bf0[1]);
        w6Mma8h(acc[ch][2 * nj + 1], a0, bf0[2], bf0[3]);
        w6Mma8h(acc[ch][2 * nj],     a1, bf1[0], bf1[1]);
        w6Mma8h(acc[ch][2 * nj + 1], a1, bf1[2], bf1[3]);
      }
    }
  }
  __syncthreads();
  half* Os = reinterpret_cast<half*>(smem) + warp * 16 * 128;
#pragma unroll
  for (int ch = 0; ch < 3; ++ch) {
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      int col = j * 8 + tig * 2;
      *reinterpret_cast<uint32_t*>(Os + g * 128 + col)       = acc[ch][j][0];
      *reinterpret_cast<uint32_t*>(Os + (g + 8) * 128 + col) = acc[ch][j][1];
    }
    __syncwarp();
    const int cBase = ch * 128;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      int idx = it * 32 + lane;
      int lr = idx >> 4, c8 = (idx & 15) << 3;
      int pos = k0 + warp * 16 + lr;
      if (pos >= n) continue;
      size_t dstRow = TR_OUT ? ((size_t)pos * n + r) : (r * (size_t)n + pos);
      uint4 ah = *reinterpret_cast<const uint4*>(Os + lr * 128 + c8);
      w6AddPair8<PT>(pair, dstRow, cBase + c8, C, ah, alpha);
    }
    __syncwarp();
  }
#endif
}

// ============================================================================
// Host Launchers
// ============================================================================
void packFusedTransW1_H16(const half* W1, half* out, int C, int I, cudaStream_t stream) {
  size_t total = (size_t)C * 2 * I;
  packFusedTransW1_H16K<<<(unsigned)((total + 255) / 256), 256, 0, stream>>>(W1, out, C, I);
}
void packFusedTransW2_H16(const half* W2, half* out, int I, int C, cudaStream_t stream) {
  size_t total = (size_t)I * C;
  packFusedTransW2_H16K<<<(unsigned)((total + 255) / 256), 256, 0, stream>>>(W2, out, I, C);
}

void launchFusedPairTransH16_384(bool pairBf16, const float* inPair, float* outPair,
                                 const float* sc, const float* of, const half* W1, const half* W2,
                                 size_t rows, int I, cudaStream_t stream) {
  constexpr size_t smem = 96 * 384 * 2 + 2 * 8192 + 6 * 1024;  // 96256 B <= 99 KB!
  unsigned nb = (unsigned)((rows + 95) / 96);
  if (pairBf16) {
    static thread_local bool done = false;
    w6SmemOnce(fusedPairTransH16_384K<__nv_bfloat16, false>, done, smem);
    fusedPairTransH16_384K<__nv_bfloat16, false><<<nb, 768, smem, stream>>>(inPair, outPair, sc, of, W1, W2, rows, I);
  } else {
    static thread_local bool done = false;
    w6SmemOnce(fusedPairTransH16_384K<float, false>, done, smem);
    fusedPairTransH16_384K<float, false><<<nb, 768, smem, stream>>>(inPair, outPair, sc, of, W1, W2, rows, I);
  }
}

void launchFusedPairTransH16Heads_384(bool pairBf16, const float* inPair, float* outPair,
                                      const float* sc, const float* of, const half* W1, const half* W2,
                                      const float* hSc, const float* hOf, const half* Wh16, float* pl,
                                      size_t rows, int I, cudaStream_t stream) {
  constexpr size_t smem = 96 * 384 * 2 + 2 * 8192 + 6 * 1024;  // 96256 B <= 99 KB!
  unsigned nb = (unsigned)((rows + 95) / 96);
  if (pairBf16) {
    static thread_local bool done = false;
    w6SmemOnce(fusedPairTransH16_384K<__nv_bfloat16, true>, done, smem);
    fusedPairTransH16_384K<__nv_bfloat16, true><<<nb, 768, smem, stream>>>(
      inPair, outPair, sc, of, W1, W2, rows, I, hSc, hOf, Wh16, pl);
  } else {
    static thread_local bool done = false;
    w6SmemOnce(fusedPairTransH16_384K<float, true>, done, smem);
    fusedPairTransH16_384K<float, true><<<nb, 768, smem, stream>>>(
      inPair, outPair, sc, of, W1, W2, rows, I, hSc, hOf, Wh16, pl);
  }
}

void launchTriInFusedH16V2_384(bool pairBf16, bool tr, const float* pair, const float* mask,
                               const float* sc, const float* of, const half* Wp,
                               half* a, half* b, half* t2, int n, int np, size_t cs,
                               float abScale, cudaStream_t stream) {
  constexpr size_t smem = 49152;
  unsigned nb = (unsigned)(((size_t)np * np + 63) / 64);
  auto go = [&](auto ptTag, auto trTag) {
    using PT = typename decltype(ptTag)::type;
    constexpr bool TR = decltype(trTag)::value;
    static thread_local bool done = false;
    w6SmemOnce(triInFusedH16V2_384K<PT, TR>, done, smem);
    triInFusedH16V2_384K<PT, TR><<<nb, 128, smem, stream>>>(pair, mask, sc, of, Wp, a, b, t2, n, np, cs, abScale);
  };
  struct BF { using type = __nv_bfloat16; }; struct FL { using type = float; };
  if (pairBf16) { if (tr) go(BF{}, std::true_type{}); else go(BF{}, std::false_type{}); }
  else          { if (tr) go(FL{}, std::true_type{}); else go(FL{}, std::false_type{}); }
}

void launchLnQkvgBias8HM_384(bool pairBf16, bool tr, bool swapBias, bool doBias,
                             const float* pair, const float* sc, const float* of,
                             const F8* Wqkvg, const F8* Wbias8, const float* biasInv,
                             F8* Q8, F8* K8, F8* Vt8, F8* G8, half* bias,
                             int n, int NK, int heads, int biasStride, size_t r0, size_t rows,
                             float alphaQkvg, float qScaleLog2e, cudaStream_t stream) {
  constexpr size_t smem = 24576;  // 24 KB -> 3 blks/SM!
  dim3 g((n + 63) / 64, (unsigned)rows);
  auto go = [&](auto ptTag, auto trTag, auto swTag, auto dbTag) {
    using PT = typename decltype(ptTag)::type;
    constexpr bool TR = decltype(trTag)::value, SW = decltype(swTag)::value, DB = decltype(dbTag)::value;
    static thread_local bool done = false;
    w6SmemOnce(lnQkvgBias8HM_384K<PT, TR, SW, DB>, done, smem);
    lnQkvgBias8HM_384K<PT, TR, SW, DB><<<g, 128, smem, stream>>>(
      pair, sc, of, Wqkvg, Wbias8, biasInv, Q8, K8, Vt8, G8, bias, n, NK, heads, biasStride, r0, alphaQkvg, qScaleLog2e);
  };
  struct BF { using type = __nv_bfloat16; }; struct FL { using type = float; };
  auto dispatchDb = [&](auto ptTag, auto trTag, auto swTag) {
    if (doBias) go(ptTag, trTag, swTag, std::true_type{});
    else        go(ptTag, trTag, swTag, std::false_type{});
  };
  auto dispatchSw = [&](auto ptTag, auto trTag) {
    if (swapBias) dispatchDb(ptTag, trTag, std::true_type{});
    else          dispatchDb(ptTag, trTag, std::false_type{});
  };
  auto dispatchTr = [&](auto ptTag) {
    if (tr) dispatchSw(ptTag, std::true_type{});
    else    dispatchSw(ptTag, std::false_type{});
  };
  if (pairBf16) dispatchTr(BF{}); else dispatchTr(FL{});
}

void launchFlash8AllHm(const F8* Q8, const F8* K8, const F8* Vt8, const F8* G8, const half* bias, int biasStride,
                       F8* out8, int n, int NK, int heads, size_t rows, cudaStream_t stream) {
  if (n > 256) {
    constexpr int WARPS = 4, MT = 2, RR = 3, BQ = 128;
    constexpr int bytes = 2 * (RR * 4096 + BQ * 64 * 2);  // 57344 B
    dim3 g((n + BQ - 1) / BQ, (unsigned)((rows + RR - 1) / RR * heads));
    if (n <= 1024) {
      static thread_local bool done = false;
      w6SmemOnce(flash8AllHmK<WARPS, MT, RR, 1, true, -1>, done, bytes);
      flash8AllHmK<WARPS, MT, RR, 1, true, -1><<<g, WARPS * RR * 32, bytes, stream>>>(
        Q8, K8, Vt8, G8, bias, biasStride, out8, n, NK, heads, rows);
    } else {
      static thread_local bool done = false;
      w6SmemOnce(flash8AllHmK<WARPS, MT, RR, 1, true, 0>, done, bytes);
      flash8AllHmK<WARPS, MT, RR, 1, true, 0><<<g, WARPS * RR * 32, bytes, stream>>>(
        Q8, K8, Vt8, G8, bias, biasStride, out8, n, NK, heads, rows);
    }
  } else {
    constexpr int WARPS = 2, MT = 2, RR = 2, BQ = 64;
    constexpr int bytes = 2 * (RR * 4096 + BQ * 64 * 2);  // 32768 B -> 2 blks/SM
    dim3 g((n + BQ - 1) / BQ, (unsigned)((rows + RR - 1) / RR * heads));
    static thread_local bool done = false;
    w6SmemOnce(flash8AllHmK<WARPS, MT, RR, 2, false, -1>, done, bytes);
    flash8AllHmK<WARPS, MT, RR, 2, false, -1><<<g, WARPS * RR * 32, bytes, stream>>>(
      Q8, K8, Vt8, G8, bias, biasStride, out8, n, NK, heads, rows);
  }
}

void launchGridOutAll384_8Hm(bool pairBf16, bool trOut, const F8* X8, const F8* Wp, float* pair,
                             int n, size_t r0, size_t rows, float alpha, cudaStream_t stream) {
  constexpr size_t smem = 64 * 384 + 16384;  // 40960 B -> 2 blks/SM!
  dim3 g((n + 63) / 64, (unsigned)rows);
  auto go = [&](auto ptTag, auto trTag) {
    using PT = typename decltype(ptTag)::type;
    constexpr bool TR = decltype(trTag)::value;
    static thread_local bool done = false;
    w6SmemOnce(gridOutAll384_8HmK<PT, TR>, done, smem);
    gridOutAll384_8HmK<PT, TR><<<g, 128, smem, stream>>>(X8, Wp, pair, n, r0, alpha);
  };
  struct BF { using type = __nv_bfloat16; }; struct FL { using type = float; };
  if (pairBf16) { if (trOut) go(BF{}, std::true_type{}); else go(BF{}, std::false_type{}); }
  else          { if (trOut) go(FL{}, std::true_type{}); else go(FL{}, std::false_type{}); }
}

}  // namespace sm89
