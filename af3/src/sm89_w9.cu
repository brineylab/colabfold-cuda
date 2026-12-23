// Wave 9/10 dedicated sm_89 (Ada Lovelace / L40S) kernels:
//   1) 16-bit Persistent L2-Staged 128x128x32 (MT=4, NT=4, 48 KB = 2 blks/SM, st.global.cs, 0 spills):
//        - triInFusedH16L2_384K & lnQkvgBiasH16L2_384K
//   2) 8-bit Persistent L2-Staged 128x128x64 (MT=4, NT=4, 32 KB = 3 blks/SM, st.global.cs, 0 spills):
//        - triInFused8L2_384K & lnQkvgBias8L2_384K
//   3) Small-rows 64x64 Diffusion GEMMs (0 spills, 0.000000 diff, reuses W128 weights):
//        - diffGemmH16_64x64K & diffGemm8_64x64K
#include "sm89_opt.h"
#include <type_traits>

namespace sm89 {

constexpr float W9_LOG2E = 1.4426950408889634f;

__device__ __forceinline__ __half2 w9AsH2(uint32_t u) { return *reinterpret_cast<__half2*>(&u); }
__device__ __forceinline__ uint32_t w9AsU32(__half2 h) { return *reinterpret_cast<uint32_t*>(&h); }
__device__ __forceinline__ uint32_t w9PackH2(float a, float b) { return w9AsU32(__floats2half2_rn(a, b)); }
__device__ __forceinline__ float w9SigmH(float x) {
  float t; asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x)); return fmaf(0.5f, t, 0.5f);
}
__device__ __forceinline__ void w9Stcs16(void* dst, const uint4& v) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#else
  *reinterpret_cast<uint4*>(dst) = v;
#endif
}
__device__ __forceinline__ void w9CpAsync16(void* dst, const void* src, bool valid) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(src), "r"(valid ? 16 : 0) : "memory");
#else
  *reinterpret_cast<uint4*>(dst) = valid ? *reinterpret_cast<const uint4*>(src) : make_uint4(0, 0, 0, 0);
#endif
}
__device__ __forceinline__ void w9CpCommit() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}
template <int N> __device__ __forceinline__ void w9CpWait() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
#endif
}
__device__ __forceinline__ void w9Ldsm4(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void w9Ldsm4t(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void w9Mma16816h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
#define W9_SM89 1
__device__ __forceinline__ void w9Mma8h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void w9Mma8f(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t w9F4ToE4m3(float a, float b, float c, float d) {
  uint32_t lo = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  uint32_t hi = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return lo | (hi << 16);
}
__device__ __forceinline__ unsigned short w9F2ToE4m3(float a, float b) {
  return (unsigned short)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}
#else
#define W9_SM89 0
__device__ __forceinline__ void w9Mma8h(uint32_t*, const uint32_t*, uint32_t, uint32_t) {}
__device__ __forceinline__ void w9Mma8f(float*, const uint32_t*, uint32_t, uint32_t) {}
__device__ __forceinline__ uint32_t w9F4ToE4m3(float, float, float, float) { return 0; }
__device__ __forceinline__ unsigned short w9F2ToE4m3(float, float) { return 0; }
#endif

__device__ __forceinline__ int w9Sw64b(int r, int cB) { return (r << 6) + (cB ^ (((r >> 1) & 3) << 4)); }
__device__ __forceinline__ int w9Sw32h(int r, int c)  { return (r << 5) + (c ^ (((r >> 1) & 3) << 3)); }
__device__ __forceinline__ int w9Sw64h(int r, int c)  { return (r << 6) + (c ^ ((r & 7) << 3)); }
__device__ __forceinline__ int w9Sw128h(int r, int c) { return (r << 7) + (c ^ ((r & 7) << 3)); }
__device__ __forceinline__ int w9VtPerm64(int lk) {
  int g = lk & 31;
  return (lk & 32) + (g & 16) + ((g & 15) < 8 ? ((g & 7) >> 1) * 4 + (g & 1) : ((g & 7) >> 1) * 4 + 2 + (g & 1));
}

template <class PT> __device__ __forceinline__ void w9LdPair4(const PT* p, float& v0, float& v1, float& v2, float& v3) {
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

template <class K> static void w9SmemOnce(K kernel, bool& done, size_t bytes) {
  if (!done) { cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes); done = true; }
}

static int w9NumSMs() {
  static int n = []() {
    int dev = 0, sm = 142;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev);
    return sm > 0 ? sm : 142;
  }();
  return n;
}

size_t l2SlotElems16() { return (size_t)(2 * w9NumSMs()) * 128 * 384; }
size_t l2SlotElems8()  { return (size_t)(3 * w9NumSMs()) * 128 * 384; }

// ============================================================================
// 1) 16-bit Persistent L2-Staged 128x128x32 Triangle Input (MT=4, NT=4, 48 KB = 2 blks/SM, -15.65%!)
// ============================================================================
template <class PT, bool TR>
__global__ void __launch_bounds__(128, 2)
triInFusedH16L2_384K(const float* __restrict__ pair, const float* __restrict__ mask,
                     const float* __restrict__ sc, const float* __restrict__ of,
                     const half* __restrict__ Wp, half* __restrict__ a, half* __restrict__ b, half* __restrict__ t2,
                     half* __restrict__ slotBuf, int n, int np, size_t cs, float abScale) {
  constexpr int C = 384, R = 128, NT = 15;
  extern __shared__ __align__(16) unsigned char smem[];  // 49152 B = 2 blks/SM!
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp & 1, wn = warp >> 1;
  half* mySlot = slotBuf + (size_t)blockIdx.x * R * C;   // 96 KB L2-resident per block!

  float gs[12], go[12];
#pragma unroll
  for (int kk = 0; kk < 3; ++kk) {
    int c = (lane + 32 * kk) * 4;
    float4 s4 = __ldg(reinterpret_cast<const float4*>(sc + c));
    float4 o4 = __ldg(reinterpret_cast<const float4*>(of + c));
    gs[kk * 4 + 0] = s4.x; gs[kk * 4 + 1] = s4.y; gs[kk * 4 + 2] = s4.z; gs[kk * 4 + 3] = s4.w;
    go[kk * 4 + 0] = o4.x; go[kk * 4 + 1] = o4.y; go[kk * 4 + 2] = o4.z; go[kk * 4 + 3] = o4.w;
  }

  auto As = [&](int s) { return reinterpret_cast<half*>(smem + s * 16384); };
  auto Bs = [&](int s) { return reinterpret_cast<half*>(smem + s * 16384 + 8192); };
  const int xr_t = tid >> 2, xc_t = (tid & 3) << 3;
  const int wk_t = tid >> 4, wc_t = (tid & 15) << 3;
  const int l4 = lane >> 4, aBase = w9Sw32h(wm * 64 + (lane & 15), l4 << 3);
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), bBase0 = kl * 128 + ((l4 ^ (lane & 7)) << 3);
  const size_t pp = (size_t)np * np;
  const size_t totalTiles = (pp + R - 1) / R;

  for (size_t bTile = blockIdx.x; bTile < totalTiles; bTile += gridDim.x) {
    const size_t row0 = bTile * R;
    for (int r = warp; r < R; r += 4) {
      size_t q = row0 + r;
      bool real = false; size_t pr = 0;
      if (q < pp) {
        unsigned u = (unsigned)q, ii = u / (unsigned)np, jj = u - ii * (unsigned)np;
        if (ii < (unsigned)n && jj < (unsigned)n) { real = true; pr = TR ? ((size_t)jj * n + ii) : ((size_t)ii * n + jj); }
      }
      float v[12], s = 0.f, ss = 0.f;
      if (real) {
        const PT* xp = reinterpret_cast<const PT*>(pair) + pr * C;
#pragma unroll
        for (int kk = 0; kk < 3; ++kk) {
          w9LdPair4(xp + (lane + 32 * kk) * 4, v[kk * 4 + 0], v[kk * 4 + 1], v[kk * 4 + 2], v[kk * 4 + 3]);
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
        uint2 h4;
        h4.x = w9PackH2((v[kk * 4 + 0] - mean) * inv * gs[kk * 4 + 0] + go[kk * 4 + 0],
                        (v[kk * 4 + 1] - mean) * inv * gs[kk * 4 + 1] + go[kk * 4 + 1]);
        h4.y = w9PackH2((v[kk * 4 + 2] - mean) * inv * gs[kk * 4 + 2] + go[kk * 4 + 2],
                        (v[kk * 4 + 3] - mean) * inv * gs[kk * 4 + 3] + go[kk * 4 + 3]);
        *reinterpret_cast<uint2*>(mySlot + (c >> 5) * (R * 32) + r * 32 + (c & 31)) = h4;
      }
    }
    float msk0[4], msk1[4];
    auto maskVal = [&](size_t q) -> float {
      if (q >= pp) return 0.f;
      unsigned u = (unsigned)q, ii = u / (unsigned)np, jj = u - ii * (unsigned)np;
      if (ii >= (unsigned)n || jj >= (unsigned)n) return 0.f;
      if (!mask) return abScale;
      size_t pr = TR ? ((size_t)jj * n + ii) : ((size_t)ii * n + jj);
      return mask[pr] * abScale;
    };
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      size_t q0 = row0 + (wm * 4 + mi) * 16 + g;
      msk0[mi] = maskVal(q0);
      msk1[mi] = maskVal(q0 + 8);
    }
    __threadfence_block();
    __syncthreads();

    auto issue = [&](int t, int kc, int st) {
      half* Ad = As(st); half* Bd = Bs(st);
      const half* xTile = mySlot + kc * (R * 32);
#pragma unroll
      for (int i = 0; i < 4; ++i)
        w9CpAsync16(Ad + w9Sw32h(xr_t + i * 32, xc_t), xTile + (xr_t + i * 32) * 32 + xc_t, true);
      const half* wTile = Wp + (size_t)(t * 12 + kc) * 4096;
#pragma unroll
      for (int i = 0; i < 4; ++i)
        w9CpAsync16(Bd + w9Sw128h(wk_t + i * 8, wc_t), wTile + (wk_t + i * 8) * 128 + wc_t, true);
      w9CpCommit();
    };

    for (int t = 0; t < NT; ++t) {
      if (t > 0) __syncthreads();
      issue(t, 0, 0);
      issue(t, 1, 1);
      uint32_t acc[4][8][2] = {};
#pragma unroll
      for (int kc = 0; kc < 12; ++kc) {
        int st = kc % 3;
        w9CpWait<1>(); __syncthreads();
        if (kc + 2 < 12) issue(t, kc + 2, (kc + 2) % 3); else w9CpCommit();
        const half* A = As(st); const half* B = Bs(st);
        uint32_t af0[4][4], af1[4][4];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          w9Ldsm4(af0[mi], A + aBase + mi * 512);
          w9Ldsm4(af1[mi], A + (aBase ^ 16) + mi * 512);
        }
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          int gnj = wn * 4 + nj;
          uint32_t bf0[4], bf1[4];
          w9Ldsm4t(bf0, B + (bBase0 ^ (gnj * 16)));
          w9Ldsm4t(bf1, B + 2048 + (bBase0 ^ (gnj * 16)));
#pragma unroll
          for (int mi = 0; mi < 4; ++mi) {
            w9Mma16816h(acc[mi][2 * nj],     af0[mi], bf0[0], bf0[1]);
            w9Mma16816h(acc[mi][2 * nj + 1], af0[mi], bf0[2], bf0[3]);
            w9Mma16816h(acc[mi][2 * nj],     af1[mi], bf1[0], bf1[1]);
            w9Mma16816h(acc[mi][2 * nj + 1], af1[mi], bf1[2], bf1[3]);
          }
        }
      }
      w9CpWait<0>(); __syncthreads();
      if (t < 12) {
        half* Tw = reinterpret_cast<half*>(smem) + warp * 512;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            int chl = j * 4 + tig;
            float2 p0 = __half22float2(w9AsH2(acc[mi][j][0])),     p1 = __half22float2(w9AsH2(acc[mi][j][1]));
            float2 q0 = __half22float2(w9AsH2(acc[mi][j + 4][0])), q1 = __half22float2(w9AsH2(acc[mi][j + 4][1]));
            Tw[chl * 16 + g]        = __float2half(p0.x * w9SigmH(q0.x) * msk0[mi]);
            Tw[chl * 16 + g + 8]    = __float2half(p1.x * w9SigmH(q1.x) * msk1[mi]);
            Tw[(16 + chl) * 16 + g] = __float2half(p0.y * w9SigmH(q0.y) * msk0[mi]);
            Tw[(16 + chl) * 16 + g + 8] = __float2half(p1.y * w9SigmH(q1.y) * msk1[mi]);
          }
          __syncwarp();
          size_t q = row0 + (wm * 4 + mi) * 16;
          int chl = lane >> 1, r8 = (lane & 1) << 3;
          if (q + r8 < cs) {
            size_t at = (size_t)(t * 32 + wn * 16 + chl) * cs + q + r8;
            w9Stcs16(a + at, *reinterpret_cast<const uint4*>(Tw + chl * 16 + r8));
            w9Stcs16(b + at, *reinterpret_cast<const uint4*>(Tw + (16 + chl) * 16 + r8));
          }
          __syncwarp();
        }
      } else {
        half* Os = reinterpret_cast<half*>(smem) + warp * 1024;
        const int cBase = (t - 12) * 128 + wn * 64;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            int col = j * 8 + tig * 2;
            *reinterpret_cast<uint32_t*>(Os + g * 64 + col)       = acc[mi][j][0];
            *reinterpret_cast<uint32_t*>(Os + (g + 8) * 64 + col) = acc[mi][j][1];
          }
          __syncwarp();
#pragma unroll
          for (int it = 0; it < 4; ++it) {
            int idx = it * 32 + lane, lr = idx >> 3, c8 = (idx & 7) << 3;
            size_t q = row0 + (wm * 4 + mi) * 16 + lr;
            if (q < pp) {
              size_t dstRow = q;
              if constexpr (TR) {
                unsigned u = (unsigned)q, iq = u / (unsigned)np;
                dstRow = (size_t)(u - iq * (unsigned)np) * (unsigned)np + iq;
              }
              w9Stcs16(t2 + dstRow * C + cBase + c8, *reinterpret_cast<const uint4*>(Os + lr * 64 + c8));
            }
          }
          __syncwarp();
        }
      }
    }
    __syncthreads();
  }
}

// ============================================================================
// 2) 16-bit Persistent L2-Staged 128x128x32 Grid Input (Head-Major Q16/K16/V16/G16 + bias, 2 blks/SM!)
// ============================================================================
template <class PT, bool TR, bool SWAP_BIAS, bool DO_BIAS>
__global__ void __launch_bounds__(128, 2)
lnQkvgBiasH16L2_384K(const float* __restrict__ pair, const float* __restrict__ sc, const float* __restrict__ of,
                     const half* __restrict__ Wqkvg, const half* __restrict__ Wbias16,
                     half* __restrict__ Q16, half* __restrict__ K16, half* __restrict__ V16, half* __restrict__ G16,
                     half* __restrict__ bias, half* __restrict__ slotBuf,
                     int n, int heads, int biasStride, size_t r0, size_t rows, float qScaleLog2e) {
  constexpr int C = 384, R = 128;
  extern __shared__ __align__(16) unsigned char smem[];  // 49152 B = 2 blks/SM!
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp & 1, wn = warp >> 1;
  half* mySlot = slotBuf + (size_t)blockIdx.x * R * C;

  float gs[12], go[12];
#pragma unroll
  for (int kk = 0; kk < 3; ++kk) {
    int c = (lane + 32 * kk) * 4;
    float4 s4 = __ldg(reinterpret_cast<const float4*>(sc + c));
    float4 o4 = __ldg(reinterpret_cast<const float4*>(of + c));
    gs[kk * 4 + 0] = s4.x; gs[kk * 4 + 1] = s4.y; gs[kk * 4 + 2] = s4.z; gs[kk * 4 + 3] = s4.w;
    go[kk * 4 + 0] = o4.x; go[kk * 4 + 1] = o4.y; go[kk * 4 + 2] = o4.z; go[kk * 4 + 3] = o4.w;
  }

  auto As = [&](int s) { return reinterpret_cast<half*>(smem + s * 16384); };
  auto Bs = [&](int s) { return reinterpret_cast<half*>(smem + s * 16384 + 8192); };
  const int xr_t = tid >> 2, xc_t = (tid & 3) << 3;
  const int wk_t = tid >> 4, wc_t = (tid & 15) << 3;
  const int l4 = lane >> 4, aBase = w9Sw32h(wm * 64 + (lane & 15), l4 << 3);
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), bBase0 = kl * 128 + ((l4 ^ (lane & 7)) << 3);
  const __half2 hqScale = __float2half2_rn(qScaleLog2e);
  const size_t nKTiles = (size_t)((n + R - 1) / R);
  const size_t totalTiles = nKTiles * rows;

  for (size_t bTile = blockIdx.x; bTile < totalTiles; bTile += gridDim.x) {
    const size_t rl = bTile / nKTiles;
    const int k0 = (int)(bTile - rl * nKTiles) * R;
    const size_t r = r0 + rl;

    for (int lr = warp; lr < R; lr += 4) {
      int pos = k0 + lr;
      float v[12], s = 0.f, ss = 0.f;
      if (pos < n) {
        size_t pr = TR ? ((size_t)pos * n + r) : (r * (size_t)n + pos);
        const PT* xp = reinterpret_cast<const PT*>(pair) + pr * C;
#pragma unroll
        for (int kk = 0; kk < 3; ++kk) {
          w9LdPair4(xp + (lane + 32 * kk) * 4, v[kk * 4 + 0], v[kk * 4 + 1], v[kk * 4 + 2], v[kk * 4 + 3]);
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
        uint2 h4;
        h4.x = w9PackH2((v[kk * 4 + 0] - mean) * inv * gs[kk * 4 + 0] + go[kk * 4 + 0],
                        (v[kk * 4 + 1] - mean) * inv * gs[kk * 4 + 1] + go[kk * 4 + 1]);
        h4.y = w9PackH2((v[kk * 4 + 2] - mean) * inv * gs[kk * 4 + 2] + go[kk * 4 + 2],
                        (v[kk * 4 + 3] - mean) * inv * gs[kk * 4 + 3] + go[kk * 4 + 3]);
        *reinterpret_cast<uint2*>(mySlot + (c >> 5) * (R * 32) + lr * 32 + (c & 31)) = h4;
      }
    }
    __threadfence_block();
    __syncthreads();

    auto issue = [&](int t, int kc, int st) {
      half* Ad = As(st); half* Bd = Bs(st);
      const half* xTile = mySlot + kc * (R * 32);
#pragma unroll
      for (int i = 0; i < 4; ++i)
        w9CpAsync16(Ad + w9Sw32h(xr_t + i * 32, xc_t), xTile + (xr_t + i * 32) * 32 + xc_t, true);
      const half* wTile = Wqkvg + (size_t)(t * 12 + kc) * 4096;
#pragma unroll
      for (int i = 0; i < 4; ++i)
        w9CpAsync16(Bd + w9Sw128h(wk_t + i * 8, wc_t), wTile + (wk_t + i * 8) * 128 + wc_t, true);
      w9CpCommit();
    };

#pragma unroll 1
    for (int t = 0; t < 12; ++t) {
      if (t > 0) __syncthreads();
      issue(t, 0, 0);
      issue(t, 1, 1);
      uint32_t acc[4][8][2] = {};
#pragma unroll
      for (int kc = 0; kc < 12; ++kc) {
        int st = kc % 3;
        w9CpWait<1>(); __syncthreads();
        if (kc + 2 < 12) issue(t, kc + 2, (kc + 2) % 3); else w9CpCommit();
        const half* A = As(st); const half* B = Bs(st);
        uint32_t af0[4][4], af1[4][4];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          w9Ldsm4(af0[mi], A + aBase + mi * 512);
          w9Ldsm4(af1[mi], A + (aBase ^ 16) + mi * 512);
        }
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          int gnj = wn * 4 + nj;
          uint32_t bf0[4], bf1[4];
          w9Ldsm4t(bf0, B + (bBase0 ^ (gnj * 16)));
          w9Ldsm4t(bf1, B + 2048 + (bBase0 ^ (gnj * 16)));
#pragma unroll
          for (int mi = 0; mi < 4; ++mi) {
            w9Mma16816h(acc[mi][2 * nj],     af0[mi], bf0[0], bf0[1]);
            w9Mma16816h(acc[mi][2 * nj + 1], af0[mi], bf0[2], bf0[3]);
            w9Mma16816h(acc[mi][2 * nj],     af1[mi], bf1[0], bf1[1]);
            w9Mma16816h(acc[mi][2 * nj + 1], af1[mi], bf1[2], bf1[3]);
          }
        }
      }
      w9CpWait<0>(); __syncthreads();
      const int kind = t / 3, chunk = t - kind * 3;
      half* dst = (kind == 0) ? Q16 : (kind == 1) ? K16 : (kind == 2) ? V16 : G16;
      half* Os = reinterpret_cast<half*>(smem) + warp * 16 * 64;
      const int hBase = chunk * 4 + wn * 2;
      const int c8 = (lane & 3) << 3;
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        if (kind == 0) {
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            int col = j * 8 + tig * 2;
            *reinterpret_cast<uint32_t*>(Os + g * 64 + col)       = w9AsU32(__hmul2(w9AsH2(acc[mi][j][0]), hqScale));
            *reinterpret_cast<uint32_t*>(Os + (g + 8) * 64 + col) = w9AsU32(__hmul2(w9AsH2(acc[mi][j][1]), hqScale));
          }
        } else {
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            int col = j * 8 + tig * 2;
            *reinterpret_cast<uint32_t*>(Os + g * 64 + col)       = acc[mi][j][0];
            *reinterpret_cast<uint32_t*>(Os + (g + 8) * 64 + col) = acc[mi][j][1];
          }
        }
        __syncwarp();
#pragma unroll
        for (int rHalf = 0; rHalf < 2; ++rHalf) {
          int lr = rHalf * 8 + (lane >> 2);
          int pos = k0 + (wm * 4 + mi) * 16 + lr;
          if (pos < n) {
            w9Stcs16(dst + ((rl * 12 + hBase)     * (size_t)n + pos) * 32 + c8, *reinterpret_cast<const uint4*>(Os + lr * 64 + c8));
            w9Stcs16(dst + ((rl * 12 + hBase + 1) * (size_t)n + pos) * 32 + c8, *reinterpret_cast<const uint4*>(Os + lr * 64 + 32 + c8));
          }
        }
        __syncwarp();
      }
    }

    if constexpr (DO_BIAS) {
      __syncthreads();
      // Stage Wbias16 [384, 16] = 12288 B at smem[0..12288) (16384 B reserved), stream mySlot[kc] into smem[16384..40960) (3 stages!)
      half* Wb = reinterpret_cast<half*>(smem);
#pragma unroll
      for (int u = tid; u < 768; u += 128) {
        int k = u >> 1, c0 = (u & 1) << 3;
        w9CpAsync16(Wb + k * 16 + (c0 ^ ((k & 4) << 1)), Wbias16 + u * 8, true);
      }
      auto issueA = [&](int kc, int st) {
        half* Ad = reinterpret_cast<half*>(smem + 16384 + st * 8192);
        const half* xTile = mySlot + kc * (R * 32);
#pragma unroll
        for (int i = 0; i < 4; ++i)
          w9CpAsync16(Ad + w9Sw32h(xr_t + i * 32, xc_t), xTile + (xr_t + i * 32) * 32 + xc_t, true);
        w9CpCommit();
      };
      w9CpCommit();  // commit Wb
      issueA(0, 0);
      issueA(1, 1);
      uint32_t bacc[4][2] = {};
      const int bCl = l4 << 3;
#pragma unroll
      for (int kc = 0; kc < 12; ++kc) {
        int st = kc % 3;
        w9CpWait<1>(); __syncthreads();
        if (kc + 2 < 12) issueA(kc + 2, (kc + 2) % 3); else w9CpCommit();
        const half* A = reinterpret_cast<const half*>(smem + 16384 + st * 8192);
        int k0b = kc * 32 + kl, k1b = k0b + 16;
        uint32_t bf0[4], bf1[4];
        w9Ldsm4t(bf0, Wb + k0b * 16 + (bCl ^ ((k0b & 4) << 1)));
        w9Ldsm4t(bf1, Wb + k1b * 16 + (bCl ^ ((k1b & 4) << 1)));
        uint32_t b00 = wn ? bf0[2] : bf0[0], b01 = wn ? bf0[3] : bf0[1];
        uint32_t b10 = wn ? bf1[2] : bf1[0], b11 = wn ? bf1[3] : bf1[1];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          uint32_t a0[4], a1[4];
          w9Ldsm4(a0, A + aBase + mi * 512);
          w9Ldsm4(a1, A + (aBase ^ 16) + mi * 512);
          w9Mma16816h(bacc[mi], a0, b00, b01);
          w9Mma16816h(bacc[mi], a1, b10, b11);
        }
      }
      w9CpWait<0>(); __syncthreads();
      half* BsOut = reinterpret_cast<half*>(smem);  // [16 heads][128 pos] = 4096 B
      const int h = wn * 8 + tig * 2;
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        int lr0 = (wm * 4 + mi) * 16 + g, lr1 = lr0 + 8;
        float2 f0 = __half22float2(w9AsH2(bacc[mi][0])), f1 = __half22float2(w9AsH2(bacc[mi][1]));
        BsOut[h * 128 + lr0]       = __float2half(f0.x * W9_LOG2E);
        BsOut[(h + 1) * 128 + lr0] = __float2half(f0.y * W9_LOG2E);
        BsOut[h * 128 + lr1]       = __float2half(f1.x * W9_LOG2E);
        BsOut[(h + 1) * 128 + lr1] = __float2half(f1.y * W9_LOG2E);
      }
      __syncthreads();
      for (int hh = warp; hh < heads; hh += 4) {
        if constexpr (!TR || SWAP_BIAS) {
#pragma unroll
          for (int it = 0; it < 2; ++it) {
            int p0 = (it * 32 + lane) * 2;
            if (k0 + p0 + 1 < n) {
              *reinterpret_cast<uint32_t*>(bias + ((size_t)hh * n + r) * biasStride + k0 + p0) =
                *reinterpret_cast<const uint32_t*>(BsOut + hh * 128 + p0);
            } else if (k0 + p0 < n) {
              bias[((size_t)hh * n + r) * biasStride + k0 + p0] = BsOut[hh * 128 + p0];
            }
          }
        } else {
          for (int p = lane; p < 128; p += 32) {
            int pos = k0 + p;
            if (pos < n) bias[((size_t)hh * n + pos) * biasStride + r] = BsOut[hh * 128 + p];
          }
        }
      }
    }
    __syncthreads();
  }
}

// ============================================================================
// 3) Small-rows 64x64 Diffusion GEMMs (0 spills, 0.000000 diff, reads existing W128 weights!)
// ============================================================================
template <int K>
__global__ void __launch_bounds__(128, 3)
diffGemmH16_64x64K(const half* __restrict__ X, const half* __restrict__ Wp, half* __restrict__ Y,
                   size_t rows, int N, float alpha) {
  extern __shared__ __align__(16) unsigned char smem[];  // 3 * 8192 = 24576 B -> 3-4 blks/SM!
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp & 1, wn = warp >> 1;
  const int tn64 = (int)blockIdx.x, t128 = tn64 >> 1, nHalf = (tn64 & 1) * 64;
  const size_t row0 = (size_t)blockIdx.y * 64;
  auto As = [&](int s) { return reinterpret_cast<half*>(smem + s * 8192); };
  auto Bs = [&](int s) { return reinterpret_cast<half*>(smem + s * 8192 + 4096); };
  const int xr_t = tid >> 2, xc_t = (tid & 3) << 3, wk_t = tid >> 3, wc_t = (tid & 7) << 3;
  auto issue = [&](int ks, int st) {
    half *Ad = As(st), *Bd = Bs(st);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      size_t gr = row0 + xr_t + i * 32;
      w9CpAsync16(Ad + w9Sw32h(xr_t + i * 32, xc_t), gr < rows ? (X + gr * K + ks * 32 + xc_t) : X, gr < rows);
    }
    const half* wt = Wp + ((size_t)t128 * (K / 32) + ks) * 4096 + nHalf;
#pragma unroll
    for (int i = 0; i < 2; ++i)
      w9CpAsync16(Bd + w9Sw64h(wk_t + i * 16, wc_t), wt + (wk_t + i * 16) * 128 + wc_t, true);
    w9CpCommit();
  };
  issue(0, 0); issue(1, 1);
  uint32_t acc[2][4][2] = {};
  const int l4 = lane >> 4, aBase = w9Sw32h(wm * 32 + (lane & 15), l4 << 3);
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = l4 << 3;
#pragma unroll 1
  for (int ks = 0; ks < K / 32; ++ks) {
    int st = ks % 3; w9CpWait<1>(); __syncthreads();
    if (ks + 2 < K / 32) issue(ks + 2, (ks + 2) % 3); else w9CpCommit();
    const half *A = As(st), *B = Bs(st);
    uint32_t af0[2][4], af1[2][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) { w9Ldsm4(af0[mi], A + aBase + mi * 512); w9Ldsm4(af1[mi], A + (aBase ^ 16) + mi * 512); }
#pragma unroll
    for (int nj = 0; nj < 2; ++nj) {
      int gnj = wn * 2 + nj; uint32_t bf0[4], bf1[4];
      w9Ldsm4t(bf0, B + w9Sw64h(kl,      gnj * 16 + cl));
      w9Ldsm4t(bf1, B + w9Sw64h(16 + kl, gnj * 16 + cl));
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        w9Mma16816h(acc[mi][2 * nj],     af0[mi], bf0[0], bf0[1]);
        w9Mma16816h(acc[mi][2 * nj + 1], af0[mi], bf0[2], bf0[3]);
        w9Mma16816h(acc[mi][2 * nj],     af1[mi], bf1[0], bf1[1]);
        w9Mma16816h(acc[mi][2 * nj + 1], af1[mi], bf1[2], bf1[3]);
      }
    }
  }
  w9CpWait<0>(); __syncthreads();
  half* Os = reinterpret_cast<half*>(smem) + warp * 32 * 32;
  if (alpha == 1.f) {
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        *reinterpret_cast<uint32_t*>(Os + (mi * 16 + g) * 32 + j * 8 + tig * 2)     = acc[mi][j][0];
        *reinterpret_cast<uint32_t*>(Os + (mi * 16 + g + 8) * 32 + j * 8 + tig * 2) = acc[mi][j][1];
      }
  } else {
    const __half2 ah = __float2half2_rn(alpha);
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        *reinterpret_cast<uint32_t*>(Os + (mi * 16 + g) * 32 + j * 8 + tig * 2)     = w9AsU32(__hmul2(w9AsH2(acc[mi][j][0]), ah));
        *reinterpret_cast<uint32_t*>(Os + (mi * 16 + g + 8) * 32 + j * 8 + tig * 2) = w9AsU32(__hmul2(w9AsH2(acc[mi][j][1]), ah));
      }
  }
  __syncwarp();
  const int cBase = tn64 * 64 + wn * 32;
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    int idx = it * 32 + lane, r = idx >> 2, c8 = (idx & 3) << 3;
    size_t gr = row0 + wm * 32 + r;
    if (gr < rows) *reinterpret_cast<uint4*>(Y + gr * N + cBase + c8) = *reinterpret_cast<const uint4*>(Os + r * 32 + c8);
  }
}

template <int K>
__global__ void __launch_bounds__(128, 4)
diffGemm8_64x64K(const F8* __restrict__ X8, const F8* __restrict__ Wp, half* __restrict__ Y,
                 size_t rows, int N, float alpha) {
#if W9_SM89
  extern __shared__ __align__(16) unsigned char smem[];  // 3 * 8192 = 24576 B -> 4 blks/SM!
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp & 1, wn = warp >> 1;
  const int tn64 = (int)blockIdx.x, t128 = tn64 >> 1, nHalfOff = (tn64 & 1) * 4096;
  const size_t row0 = (size_t)blockIdx.y * 64;
  auto As = [&](int s) { return smem + s * 8192; };
  auto Bs = [&](int s) { return smem + s * 8192 + 4096; };
  const int r_t = tid >> 2, c_t = (tid & 3) << 4, dAB = w9Sw64b(r_t, c_t);
  auto issue = [&](int ks, int st) {
    unsigned char *Ad = As(st), *Bd = Bs(st);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      size_t gr = row0 + r_t + i * 32;
      w9CpAsync16(Ad + dAB + i * 2048, gr < rows ? (X8 + gr * K + ks * 64 + c_t) : X8, gr < rows);
    }
    const unsigned char* wt = reinterpret_cast<const unsigned char*>(Wp) + ((size_t)t128 * (K / 64) + ks) * 8192 + nHalfOff + r_t * 64 + c_t;
#pragma unroll
    for (int i = 0; i < 2; ++i) w9CpAsync16(Bd + dAB + i * 2048, wt + i * 2048, true);
    w9CpCommit();
  };
  issue(0, 0); issue(1, 1);
  uint32_t acc[2][4][2] = {};
  const int aBase = w9Sw64b(wm * 32 + (lane & 15), (lane >> 4) << 4);
  const int bBase = w9Sw64b(wn * 32 + (lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);
#pragma unroll 1
  for (int ks = 0; ks < K / 64; ++ks) {
    int st = ks % 3; w9CpWait<1>(); __syncthreads();
    if (ks + 2 < K / 64) issue(ks + 2, (ks + 2) % 3); else w9CpCommit();
    const unsigned char *A = As(st), *B = Bs(st);
    uint32_t af0[2][4], af1[2][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) { w9Ldsm4(af0[mi], A + aBase + mi * 1024); w9Ldsm4(af1[mi], A + (aBase ^ 32) + mi * 1024); }
#pragma unroll
    for (int nj = 0; nj < 2; ++nj) {
      uint32_t bf0[4], bf1[4];
      w9Ldsm4(bf0, B + bBase + nj * 1024); w9Ldsm4(bf1, B + (bBase ^ 32) + nj * 1024);
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        w9Mma8h(acc[mi][2 * nj],     af0[mi], bf0[0], bf0[1]);
        w9Mma8h(acc[mi][2 * nj + 1], af0[mi], bf0[2], bf0[3]);
        w9Mma8h(acc[mi][2 * nj],     af1[mi], bf1[0], bf1[1]);
        w9Mma8h(acc[mi][2 * nj + 1], af1[mi], bf1[2], bf1[3]);
      }
    }
  }
  w9CpWait<0>(); __syncthreads();
  half* Os = reinterpret_cast<half*>(smem) + warp * 32 * 32;
  const __half2 ah = __float2half2_rn(alpha);
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      *reinterpret_cast<uint32_t*>(Os + (mi * 16 + g) * 32 + j * 8 + tig * 2)     = w9AsU32(__hmul2(w9AsH2(acc[mi][j][0]), ah));
      *reinterpret_cast<uint32_t*>(Os + (mi * 16 + g + 8) * 32 + j * 8 + tig * 2) = w9AsU32(__hmul2(w9AsH2(acc[mi][j][1]), ah));
    }
  __syncwarp();
  const int cBase = tn64 * 64 + wn * 32;
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    int idx = it * 32 + lane, r = idx >> 2, c8 = (idx & 3) << 3;
    size_t gr = row0 + wm * 32 + r;
    if (gr < rows) *reinterpret_cast<uint4*>(Y + gr * N + cBase + c8) = *reinterpret_cast<const uint4*>(Os + r * 32 + c8);
  }
#endif
}

// ============================================================================
// 4) 8-bit Persistent L2-Staged 128x128x64 Triangle Input (3 blks/SM, 32 KB, MT=4, NT=4, -10.7%!)
// ============================================================================
template <class PT, bool TR>
__global__ void __launch_bounds__(128, 3)
triInFused8L2_384K(const float* __restrict__ pair, const float* __restrict__ mask,
                   const float* __restrict__ sc, const float* __restrict__ of,
                   const F8* __restrict__ Wp, F8* __restrict__ a, F8* __restrict__ b, F8* __restrict__ t2,
                   F8* __restrict__ slotBuf, int n, int np, size_t cs, float alpha) {
#if W9_SM89
  constexpr int C = 384, R = 128, NT = 15;
  extern __shared__ __align__(16) unsigned char smem[];  // 32768 B = 3 blks/SM!
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp & 1, wn = warp >> 1;
  F8* mySlot = slotBuf + (size_t)blockIdx.x * R * C;     // 48 KB L2-resident per block!

  float gs[12], go[12];
#pragma unroll
  for (int kk = 0; kk < 3; ++kk) {
    int c = (lane + 32 * kk) * 4;
    float4 s4 = __ldg(reinterpret_cast<const float4*>(sc + c));
    float4 o4 = __ldg(reinterpret_cast<const float4*>(of + c));
    gs[kk * 4 + 0] = s4.x; gs[kk * 4 + 1] = s4.y; gs[kk * 4 + 2] = s4.z; gs[kk * 4 + 3] = s4.w;
    go[kk * 4 + 0] = o4.x; go[kk * 4 + 1] = o4.y; go[kk * 4 + 2] = o4.z; go[kk * 4 + 3] = o4.w;
  }

  auto As = [&](int s) { return smem + s * 16384; };
  auto Bs = [&](int s) { return smem + s * 16384 + 8192; };
  const int r_t = tid >> 2, c_t = (tid & 3) << 4;
  const int dAB = w9Sw64b(r_t, c_t);
  const int aBase = w9Sw64b(wm * 64 + (lane & 15), (lane >> 4) << 4);
  const int bn0 = wn * 64 + (lane & 7) + ((lane >> 4) << 3);
  const int bBase = w9Sw64b(bn0, ((lane >> 3) & 1) << 4);
  const size_t pp = (size_t)np * np;
  const size_t totalTiles = (pp + R - 1) / R;

  for (size_t bTile = blockIdx.x; bTile < totalTiles; bTile += gridDim.x) {
    const size_t row0 = bTile * R;
    for (int r = warp; r < R; r += 4) {
      size_t q = row0 + r;
      bool real = false; size_t pr = 0;
      if (q < pp) {
        unsigned u = (unsigned)q, ii = u / (unsigned)np, jj = u - ii * (unsigned)np;
        if (ii < (unsigned)n && jj < (unsigned)n) { real = true; pr = TR ? ((size_t)jj * n + ii) : ((size_t)ii * n + jj); }
      }
      float v[12], s = 0.f, ss = 0.f;
      if (real) {
        const PT* xp = reinterpret_cast<const PT*>(pair) + pr * C;
#pragma unroll
        for (int kk = 0; kk < 3; ++kk) {
          w9LdPair4(xp + (lane + 32 * kk) * 4, v[kk * 4 + 0], v[kk * 4 + 1], v[kk * 4 + 2], v[kk * 4 + 3]);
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
        *reinterpret_cast<uint32_t*>(mySlot + (c >> 6) * (R * 64) + r * 64 + (c & 63)) = w9F4ToE4m3(
          ((v[kk * 4 + 0] - mean) * inv * gs[kk * 4 + 0] + go[kk * 4 + 0]) * XN_SCALE,
          ((v[kk * 4 + 1] - mean) * inv * gs[kk * 4 + 1] + go[kk * 4 + 1]) * XN_SCALE,
          ((v[kk * 4 + 2] - mean) * inv * gs[kk * 4 + 2] + go[kk * 4 + 2]) * XN_SCALE,
          ((v[kk * 4 + 3] - mean) * inv * gs[kk * 4 + 3] + go[kk * 4 + 3]) * XN_SCALE);
      }
    }
    float msk0[4], msk1[4];
    auto maskVal = [&](size_t q) -> float {
      if (q >= pp) return 0.f;
      unsigned u = (unsigned)q, ii = u / (unsigned)np, jj = u - ii * (unsigned)np;
      if (ii >= (unsigned)n || jj >= (unsigned)n) return 0.f;
      if (!mask) return 1.f;
      size_t pr = TR ? ((size_t)jj * n + ii) : ((size_t)ii * n + jj);
      return mask[pr];
    };
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      size_t q0 = row0 + (wm * 4 + mi) * 16 + g;
      msk0[mi] = maskVal(q0);
      msk1[mi] = maskVal(q0 + 8);
    }
    __threadfence_block();
    __syncthreads();

    auto issue = [&](int t, int kc, int st) {
      unsigned char* Ad = As(st); unsigned char* Bd = Bs(st);
      const unsigned char* sA = reinterpret_cast<const unsigned char*>(mySlot) + kc * (R * 64) + r_t * 64 + c_t;
      const unsigned char* sB = reinterpret_cast<const unsigned char*>(Wp) + (size_t)(t * 6 + kc) * 8192 + r_t * 64 + c_t;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        w9CpAsync16(Ad + dAB + i * 2048, sA + i * 2048, true);
        w9CpAsync16(Bd + dAB + i * 2048, sB + i * 2048, true);
      }
      w9CpCommit();
    };

    for (int t = 0; t < NT; ++t) {
      if (t > 0) __syncthreads();
      issue(t, 0, 0);
      uint32_t acc[4][8][2] = {};
#pragma unroll
      for (int kc = 0; kc < 6; ++kc) {
        int st = kc & 1;
        w9CpWait<0>(); __syncthreads();
        if (kc + 1 < 6) issue(t, kc + 1, st ^ 1);
        const unsigned char *A = As(st), *B = Bs(st);
        uint32_t af0[4][4], af1[4][4];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          w9Ldsm4(af0[mi], A + aBase + mi * 1024);
          w9Ldsm4(af1[mi], A + (aBase ^ 32) + mi * 1024);
        }
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          uint32_t bf0[4], bf1[4];
          w9Ldsm4(bf0, B + bBase + nj * 1024); w9Ldsm4(bf1, B + (bBase ^ 32) + nj * 1024);
#pragma unroll
          for (int mi = 0; mi < 4; ++mi) {
            w9Mma8h(acc[mi][2 * nj],     af0[mi], bf0[0], bf0[1]);
            w9Mma8h(acc[mi][2 * nj + 1], af0[mi], bf0[2], bf0[3]);
            w9Mma8h(acc[mi][2 * nj],     af1[mi], bf1[0], bf1[1]);
            w9Mma8h(acc[mi][2 * nj + 1], af1[mi], bf1[2], bf1[3]);
          }
        }
      }
      __syncthreads();
      if (t < 12) {
        F8* Tw = reinterpret_cast<F8*>(smem) + warp * 512;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            int chl = j * 4 + tig;
            float2 p0 = __half22float2(w9AsH2(acc[mi][j][0])),     p1 = __half22float2(w9AsH2(acc[mi][j][1]));
            float2 q0 = __half22float2(w9AsH2(acc[mi][j + 4][0])), q1 = __half22float2(w9AsH2(acc[mi][j + 4][1]));
            Tw[chl * 16 + g]        = F8((p0.x * alpha) * w9SigmH(q0.x * alpha) * msk0[mi]);
            Tw[chl * 16 + g + 8]    = F8((p1.x * alpha) * w9SigmH(q1.x * alpha) * msk1[mi]);
            Tw[(16 + chl) * 16 + g] = F8((p0.y * alpha) * w9SigmH(q0.y * alpha) * msk0[mi]);
            Tw[(16 + chl) * 16 + g + 8] = F8((p1.y * alpha) * w9SigmH(q1.y * alpha) * msk1[mi]);
          }
          __syncwarp();
          size_t q = row0 + (wm * 4 + mi) * 16;
          if (q < cs) {
            if (lane < 16) w9Stcs16(a + (size_t)(t * 32 + wn * 16 + lane) * cs + q,        *reinterpret_cast<const uint4*>(Tw + lane * 16));
            else           w9Stcs16(b + (size_t)(t * 32 + wn * 16 + (lane - 16)) * cs + q, *reinterpret_cast<const uint4*>(Tw + lane * 16));
          }
          __syncwarp();
        }
      } else {
        F8* Os = reinterpret_cast<F8*>(smem) + warp * 1024;
        const int cBase = (t - 12) * 128 + wn * 64;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            int col = j * 8 + tig * 2;
            float2 f0 = __half22float2(w9AsH2(acc[mi][j][0])), f1 = __half22float2(w9AsH2(acc[mi][j][1]));
            *reinterpret_cast<unsigned short*>(Os + g * 64 + col)       = w9F2ToE4m3(f0.x * alpha, f0.y * alpha);
            *reinterpret_cast<unsigned short*>(Os + (g + 8) * 64 + col) = w9F2ToE4m3(f1.x * alpha, f1.y * alpha);
          }
          __syncwarp();
#pragma unroll
          for (int it = 0; it < 2; ++it) {
            int idx = it * 32 + lane, lr = idx >> 2, c16 = (idx & 3) << 4;
            size_t q = row0 + (wm * 4 + mi) * 16 + lr;
            if (q < pp) {
              size_t dstRow = q;
              if constexpr (TR) {
                unsigned u = (unsigned)q, iq = u / (unsigned)np;
                dstRow = (size_t)(u - iq * (unsigned)np) * (unsigned)np + iq;
              }
              w9Stcs16(t2 + dstRow * C + cBase + c16, *reinterpret_cast<const uint4*>(Os + lr * 64 + c16));
            }
          }
          __syncwarp();
        }
      }
    }
    __syncthreads();
  }
#endif
}

// ============================================================================
// 5) 8-bit Persistent L2-Staged 128x128x64 Grid Input (Head-Major Q8/K8/Vt8/G8 + bias, 3 blks/SM!)
// ============================================================================
template <class PT, bool TR, bool SWAP_BIAS, bool DO_BIAS>
__global__ void __launch_bounds__(128, 3)
lnQkvgBias8L2_384K(const float* __restrict__ pair, const float* __restrict__ sc, const float* __restrict__ of,
                   const F8* __restrict__ Wqkvg, const F8* __restrict__ Wbias8, const float* __restrict__ biasInv,
                   F8* __restrict__ Q8, F8* __restrict__ K8, F8* __restrict__ Vt8, F8* __restrict__ G8,
                   half* __restrict__ bias, F8* __restrict__ slotBuf,
                   int n, int NK, int heads, int biasStride, size_t r0, size_t rows,
                   float alphaQkvg, float qScaleLog2e) {
#if W9_SM89
  constexpr int C = 384, W = 384, R = 128;
  extern __shared__ __align__(16) unsigned char smem[];  // 32768 B = 3 blks/SM!
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp & 1, wn = warp >> 1;
  F8* mySlot = slotBuf + (size_t)blockIdx.x * R * C;

  float gs[12], go[12];
#pragma unroll
  for (int kk = 0; kk < 3; ++kk) {
    int c = (lane + 32 * kk) * 4;
    float4 s4 = __ldg(reinterpret_cast<const float4*>(sc + c));
    float4 o4 = __ldg(reinterpret_cast<const float4*>(of + c));
    gs[kk * 4 + 0] = s4.x; gs[kk * 4 + 1] = s4.y; gs[kk * 4 + 2] = s4.z; gs[kk * 4 + 3] = s4.w;
    go[kk * 4 + 0] = o4.x; go[kk * 4 + 1] = o4.y; go[kk * 4 + 2] = o4.z; go[kk * 4 + 3] = o4.w;
  }

  auto As = [&](int s) { return smem + s * 16384; };
  auto Bs = [&](int s) { return smem + s * 16384 + 8192; };
  const int r_t = tid >> 2, c_t = (tid & 3) << 4;
  const int dAB = w9Sw64b(r_t, c_t);
  const int aBase = w9Sw64b(wm * 64 + (lane & 15), (lane >> 4) << 4);
  const int bn0 = wn * 64 + (lane & 7) + ((lane >> 4) << 3);
  const int bBase = w9Sw64b(bn0, ((lane >> 3) & 1) << 4);
  const int bBaseBias = w9Sw64b((lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);
  const size_t nKTiles = (size_t)((n + R - 1) / R);
  const size_t totalTiles = nKTiles * rows;

  for (size_t bTile = blockIdx.x; bTile < totalTiles; bTile += gridDim.x) {
    const size_t rl = bTile / nKTiles;
    const int k0 = (int)(bTile - rl * nKTiles) * R;
    const size_t r = r0 + rl;

    for (int lr = warp; lr < R; lr += 4) {
      int pos = k0 + lr;
      float v[12], s = 0.f, ss = 0.f;
      if (pos < n) {
        size_t pr = TR ? ((size_t)pos * n + r) : (r * (size_t)n + pos);
        const PT* xp = reinterpret_cast<const PT*>(pair) + pr * C;
#pragma unroll
        for (int kk = 0; kk < 3; ++kk) {
          w9LdPair4(xp + (lane + 32 * kk) * 4, v[kk * 4 + 0], v[kk * 4 + 1], v[kk * 4 + 2], v[kk * 4 + 3]);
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
        *reinterpret_cast<uint32_t*>(mySlot + (c >> 6) * (R * 64) + lr * 64 + (c & 63)) = w9F4ToE4m3(
          ((v[kk * 4 + 0] - mean) * inv * gs[kk * 4 + 0] + go[kk * 4 + 0]) * XN_SCALE,
          ((v[kk * 4 + 1] - mean) * inv * gs[kk * 4 + 1] + go[kk * 4 + 1]) * XN_SCALE,
          ((v[kk * 4 + 2] - mean) * inv * gs[kk * 4 + 2] + go[kk * 4 + 2]) * XN_SCALE,
          ((v[kk * 4 + 3] - mean) * inv * gs[kk * 4 + 3] + go[kk * 4 + 3]) * XN_SCALE);
      }
    }
    __threadfence_block();
    __syncthreads();

    auto issue = [&](int t, int kc, int st) {
      unsigned char* Ad = As(st); unsigned char* Bd = Bs(st);
      const unsigned char* sA = reinterpret_cast<const unsigned char*>(mySlot) + kc * (R * 64) + r_t * 64 + c_t;
      const unsigned char* sB = reinterpret_cast<const unsigned char*>(Wqkvg) + (size_t)(t * 6 + kc) * 8192 + r_t * 64 + c_t;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        w9CpAsync16(Ad + dAB + i * 2048, sA + i * 2048, true);
        w9CpAsync16(Bd + dAB + i * 2048, sB + i * 2048, true);
      }
      w9CpCommit();
    };

#pragma unroll 1
    for (int t = 0; t < 12; ++t) {
      if (t > 0) __syncthreads();
      issue(t, 0, 0);
      uint32_t acc[4][8][2] = {};
#pragma unroll
      for (int kc = 0; kc < 6; ++kc) {
        int st = kc & 1;
        w9CpWait<0>(); __syncthreads();
        if (kc + 1 < 6) issue(t, kc + 1, st ^ 1);
        const unsigned char *A = As(st), *B = Bs(st);
        uint32_t af0[4][4], af1[4][4];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          w9Ldsm4(af0[mi], A + aBase + mi * 1024);
          w9Ldsm4(af1[mi], A + (aBase ^ 32) + mi * 1024);
        }
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          uint32_t bf0[4], bf1[4];
          w9Ldsm4(bf0, B + bBase + nj * 1024); w9Ldsm4(bf1, B + (bBase ^ 32) + nj * 1024);
#pragma unroll
          for (int mi = 0; mi < 4; ++mi) {
            w9Mma8h(acc[mi][2 * nj],     af0[mi], bf0[0], bf0[1]);
            w9Mma8h(acc[mi][2 * nj + 1], af0[mi], bf0[2], bf0[3]);
            w9Mma8h(acc[mi][2 * nj],     af1[mi], bf1[0], bf1[1]);
            w9Mma8h(acc[mi][2 * nj + 1], af1[mi], bf1[2], bf1[3]);
          }
        }
      }
      __syncthreads();
      const int kind = t / 3, chunk = t - kind * 3;
      const float scOut = (kind == 0) ? (alphaQkvg * qScaleLog2e) : alphaQkvg;
      if (kind == 2) {
        // VtS [128 ch][128 pos] = 16384 B at smem[0..16384), permuted per 64-pos chunk!
        unsigned char* VtS = smem;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          int lr0 = (wm * 4 + mi) * 16 + g, lr1 = lr0 + 8;
          int p0 = (lr0 & 64) + w9VtPerm64(lr0 & 63);
          int p1 = (lr1 & 64) + w9VtPerm64(lr1 & 63);
          bool ok0 = (k0 + lr0 < n), ok1 = (k0 + lr1 < n);
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            int col = wn * 64 + j * 8 + tig * 2;
            if (ok0) {
              float2 f0 = __half22float2(w9AsH2(acc[mi][j][0]));
              unsigned short e0 = w9F2ToE4m3(f0.x * scOut, f0.y * scOut);
              VtS[col * 128 + p0]       = (unsigned char)(e0 & 0xFF);
              VtS[(col + 1) * 128 + p0] = (unsigned char)(e0 >> 8);
            } else { VtS[col * 128 + p0] = 0; VtS[(col + 1) * 128 + p0] = 0; }
            if (ok1) {
              float2 f1 = __half22float2(w9AsH2(acc[mi][j][1]));
              unsigned short e1 = w9F2ToE4m3(f1.x * scOut, f1.y * scOut);
              VtS[col * 128 + p1]       = (unsigned char)(e1 & 0xFF);
              VtS[(col + 1) * 128 + p1] = (unsigned char)(e1 >> 8);
            } else { VtS[col * 128 + p1] = 0; VtS[(col + 1) * 128 + p1] = 0; }
          }
        }
        __syncthreads();
        const int cBase = chunk * 128;
#pragma unroll
        for (int it = 0; it < 8; ++it) {
          int idx = it * 128 + tid;
          int ch = idx >> 3, p16 = (idx & 7) << 4;
          if (k0 + p16 < NK)
            w9Stcs16(Vt8 + (rl * W + cBase + ch) * (size_t)NK + k0 + p16,
                     *reinterpret_cast<const uint4*>(VtS + ch * 128 + p16));
        }
      } else {
        F8* dst = (kind == 0) ? Q8 : (kind == 1) ? K8 : G8;
        unsigned char* Os = smem + warp * 16 * 64;
        const int hBase = chunk * 4 + wn * 2;
        const int lr = lane >> 1, d16 = (lane & 1) << 4;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            int col = j * 8 + tig * 2;
            float2 f0 = __half22float2(w9AsH2(acc[mi][j][0])), f1 = __half22float2(w9AsH2(acc[mi][j][1]));
            *reinterpret_cast<unsigned short*>(Os + g * 64 + col)       = w9F2ToE4m3(f0.x * scOut, f0.y * scOut);
            *reinterpret_cast<unsigned short*>(Os + (g + 8) * 64 + col) = w9F2ToE4m3(f1.x * scOut, f1.y * scOut);
          }
          __syncwarp();
          int pos = k0 + (wm * 4 + mi) * 16 + lr;
          if (pos < n) {
            w9Stcs16(dst + ((rl * 12 + hBase)     * (size_t)n + pos) * 32 + d16, *reinterpret_cast<const uint4*>(Os + lr * 64 + d16));
            w9Stcs16(dst + ((rl * 12 + hBase + 1) * (size_t)n + pos) * 32 + d16, *reinterpret_cast<const uint4*>(Os + lr * 64 + 32 + d16));
          }
          __syncwarp();
        }
      }
    }

    if constexpr (DO_BIAS) {
      __syncthreads();
      // Stage Wbias8 (6 KB) at smem[24576..30720), stream mySlot[kc] into smem[0..16384) (2 stages of 8 KB!)
      unsigned char* Wb = smem + 24576;
      const unsigned char* srcB = reinterpret_cast<const unsigned char*>(Wbias8);
#pragma unroll
      for (int u = tid; u < 384; u += 128) {
        int blk = u >> 6, rem = u & 63, ln = rem >> 2, lk = (rem & 3) << 4;
        w9CpAsync16(Wb + blk * 1024 + w9Sw64b(ln, lk), srcB + u * 16, true);
      }
      w9CpCommit();
      auto issueA = [&](int kc, int st) {
        unsigned char* Ad = smem + st * 8192;
        const unsigned char* sA = reinterpret_cast<const unsigned char*>(mySlot) + kc * (R * 64) + r_t * 64 + c_t;
#pragma unroll
        for (int i = 0; i < 4; ++i) w9CpAsync16(Ad + dAB + i * 2048, sA + i * 2048, true);
        w9CpCommit();
      };
      issueA(0, 0);
      float bacc[4][4] = {};
#pragma unroll
      for (int kc = 0; kc < 6; ++kc) {
        int st = kc & 1;
        w9CpWait<0>(); __syncthreads();
        if (kc + 1 < 6) issueA(kc + 1, st ^ 1);
        const unsigned char* A = smem + st * 8192;
        uint32_t bf0[4], bf1[4];
        w9Ldsm4(bf0, Wb + kc * 1024 + bBaseBias);
        w9Ldsm4(bf1, Wb + kc * 1024 + (bBaseBias ^ 32));
        uint32_t b00 = wn ? bf0[2] : bf0[0], b01 = wn ? bf0[3] : bf0[1];
        uint32_t b10 = wn ? bf1[2] : bf1[0], b11 = wn ? bf1[3] : bf1[1];
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
          uint32_t a0[4], a1[4];
          w9Ldsm4(a0, A + aBase + mi * 1024);
          w9Ldsm4(a1, A + (aBase ^ 32) + mi * 1024);
          w9Mma8f(bacc[mi], a0, b00, b01);
          w9Mma8f(bacc[mi], a1, b10, b11);
        }
      }
      __syncthreads();
      const float kLog = W9_LOG2E / XN_SCALE;
      half* BsOut = reinterpret_cast<half*>(smem);  // [16 heads][128 pos] = 4096 B
      const int h = wn * 8 + tig * 2;
      float s0 = __ldg(biasInv + h) * kLog, s1 = __ldg(biasInv + h + 1) * kLog;
#pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        int lr0 = (wm * 4 + mi) * 16 + g, lr1 = lr0 + 8;
        BsOut[h * 128 + lr0]       = __float2half(bacc[mi][0] * s0);
        BsOut[(h + 1) * 128 + lr0] = __float2half(bacc[mi][1] * s1);
        BsOut[h * 128 + lr1]       = __float2half(bacc[mi][2] * s0);
        BsOut[(h + 1) * 128 + lr1] = __float2half(bacc[mi][3] * s1);
      }
      __syncthreads();
      for (int hh = warp; hh < heads; hh += 4) {
        if constexpr (!TR || SWAP_BIAS) {
#pragma unroll
          for (int it = 0; it < 2; ++it) {
            int p0 = (it * 32 + lane) * 2;
            if (k0 + p0 + 1 < n) {
              *reinterpret_cast<uint32_t*>(bias + ((size_t)hh * n + r) * biasStride + k0 + p0) =
                *reinterpret_cast<const uint32_t*>(BsOut + hh * 128 + p0);
            } else if (k0 + p0 < n) {
              bias[((size_t)hh * n + r) * biasStride + k0 + p0] = BsOut[hh * 128 + p0];
            }
          }
        } else {
          for (int p = lane; p < 128; p += 32) {
            int pos = k0 + p;
            if (pos < n) bias[((size_t)hh * n + pos) * biasStride + r] = BsOut[hh * 128 + p];
          }
        }
      }
    }
    __syncthreads();
  }
#endif
}

// ============================================================================
// Host Launchers
// ============================================================================
void launchTriInFusedH16L2_384(bool pairBf16, bool tr, const float* pair, const float* mask,
                               const float* sc, const float* of, const half* Wp,
                               half* a, half* b, half* t2, half* slotBuf,
                               int n, int np, size_t cs, float abScale, cudaStream_t stream) {
  constexpr size_t smem = 49152;
  size_t totalTiles = ((size_t)np * np + 127) / 128;
  unsigned nb = (unsigned)std::min<size_t>(totalTiles, (size_t)(2 * w9NumSMs()));
  auto go = [&](auto ptTag, auto trTag) {
    using PT = typename decltype(ptTag)::type;
    constexpr bool TR = decltype(trTag)::value;
    static thread_local bool done = false;
    w9SmemOnce(triInFusedH16L2_384K<PT, TR>, done, smem);
    triInFusedH16L2_384K<PT, TR><<<nb, 128, smem, stream>>>(pair, mask, sc, of, Wp, a, b, t2, slotBuf, n, np, cs, abScale);
  };
  struct BF { using type = __nv_bfloat16; }; struct FL { using type = float; };
  if (pairBf16) { if (tr) go(BF{}, std::true_type{}); else go(BF{}, std::false_type{}); }
  else          { if (tr) go(FL{}, std::true_type{}); else go(FL{}, std::false_type{}); }
}

void launchLnQkvgBiasH16L2_384(bool pairBf16, bool tr, bool swapBias, bool doBias,
                               const float* pair, const float* sc, const float* of,
                               const half* Wqkvg, const half* Wbias16,
                               half* Q16, half* K16, half* V16, half* G16, half* bias, half* slotBuf,
                               int n, int heads, int biasStride, size_t r0, size_t rows,
                               float qScaleLog2e, cudaStream_t stream) {
  constexpr size_t smem = 49152;
  size_t totalTiles = (size_t)((n + 127) / 128) * rows;
  unsigned nb = (unsigned)std::min<size_t>(totalTiles, (size_t)(2 * w9NumSMs()));
  auto go = [&](auto ptTag, auto trTag, auto swTag, auto dbTag) {
    using PT = typename decltype(ptTag)::type;
    constexpr bool TR = decltype(trTag)::value, SW = decltype(swTag)::value, DB = decltype(dbTag)::value;
    static thread_local bool done = false;
    w9SmemOnce(lnQkvgBiasH16L2_384K<PT, TR, SW, DB>, done, smem);
    lnQkvgBiasH16L2_384K<PT, TR, SW, DB><<<nb, 128, smem, stream>>>(
      pair, sc, of, Wqkvg, Wbias16, Q16, K16, V16, G16, bias, slotBuf, n, heads, biasStride, r0, rows, qScaleLog2e);
  };
  struct BF { using type = __nv_bfloat16; }; struct FL { using type = float; };
  auto dDb = [&](auto pt, auto tr_, auto sw) { if (doBias) go(pt, tr_, sw, std::true_type{}); else go(pt, tr_, sw, std::false_type{}); };
  auto dSw = [&](auto pt, auto tr_) { if (swapBias) dDb(pt, tr_, std::true_type{}); else dDb(pt, tr_, std::false_type{}); };
  auto dTr = [&](auto pt) { if (tr) dSw(pt, std::true_type{}); else dSw(pt, std::false_type{}); };
  if (pairBf16) dTr(BF{}); else dTr(FL{});
}

void launchDiffGemmH16_64x64(const half* X, const half* Wp, half* Y, size_t rows, int K, int N, float alpha, cudaStream_t stream) {
  constexpr size_t smem = 3 * 8192;  // 24576 B -> 3-4 blks/SM!
  dim3 g((unsigned)(N / 64), (unsigned)((rows + 63) / 64));
  if (K == 768) {
    static thread_local bool done = false;
    w9SmemOnce(diffGemmH16_64x64K<768>, done, smem);
    diffGemmH16_64x64K<768><<<g, 128, smem, stream>>>(X, Wp, Y, rows, N, alpha);
  } else if (K == 1536) {
    static thread_local bool done = false;
    w9SmemOnce(diffGemmH16_64x64K<1536>, done, smem);
    diffGemmH16_64x64K<1536><<<g, 128, smem, stream>>>(X, Wp, Y, rows, N, alpha);
  }
}

void launchDiffGemm8_64x64(const F8* X8, const F8* Wp, half* Y, size_t rows, int K, int N, float alpha, cudaStream_t stream) {
  constexpr size_t smem = 3 * 8192;  // 24576 B -> 4 blks/SM!
  dim3 g((unsigned)(N / 64), (unsigned)((rows + 63) / 64));
  if (K == 768) {
    static thread_local bool done = false;
    w9SmemOnce(diffGemm8_64x64K<768>, done, smem);
    diffGemm8_64x64K<768><<<g, 128, smem, stream>>>(X8, Wp, Y, rows, N, alpha);
  } else if (K == 1536) {
    static thread_local bool done = false;
    w9SmemOnce(diffGemm8_64x64K<1536>, done, smem);
    diffGemm8_64x64K<1536><<<g, 128, smem, stream>>>(X8, Wp, Y, rows, N, alpha);
  }
}

void launchTriInFused8L2_384(bool pairBf16, bool tr, const float* pair, const float* mask,
                             const float* sc, const float* of, const F8* Wp,
                             F8* a8, F8* b8, F8* t2, F8* slotBuf,
                             int n, int np, size_t cs, float alpha, cudaStream_t stream) {
  constexpr size_t smem = 32768;  // 32 KB -> 3 blks/SM!
  size_t totalTiles = ((size_t)np * np + 127) / 128;
  unsigned nb = (unsigned)std::min<size_t>(totalTiles, (size_t)(3 * w9NumSMs()));
  auto go = [&](auto ptTag, auto trTag) {
    using PT = typename decltype(ptTag)::type;
    constexpr bool TR = decltype(trTag)::value;
    static thread_local bool done = false;
    w9SmemOnce(triInFused8L2_384K<PT, TR>, done, smem);
    triInFused8L2_384K<PT, TR><<<nb, 128, smem, stream>>>(pair, mask, sc, of, Wp, a8, b8, t2, slotBuf, n, np, cs, alpha);
  };
  struct BF { using type = __nv_bfloat16; }; struct FL { using type = float; };
  if (pairBf16) { if (tr) go(BF{}, std::true_type{}); else go(BF{}, std::false_type{}); }
  else          { if (tr) go(FL{}, std::true_type{}); else go(FL{}, std::false_type{}); }
}

void launchLnQkvgBias8L2_384(bool pairBf16, bool tr, bool swapBias, bool doBias,
                             const float* pair, const float* sc, const float* of,
                             const F8* Wqkvg, const F8* Wbias8, const float* biasInv,
                             F8* Q8, F8* K8, F8* Vt8, F8* G8, half* bias, F8* slotBuf,
                             int n, int NK, int heads, int biasStride, size_t r0, size_t rows,
                             float alphaQkvg, float qScaleLog2e, cudaStream_t stream) {
  constexpr size_t smem = 32768;  // 32 KB -> 3 blks/SM!
  size_t totalTiles = (size_t)((n + 127) / 128) * rows;
  unsigned nb = (unsigned)std::min<size_t>(totalTiles, (size_t)(3 * w9NumSMs()));
  auto go = [&](auto ptTag, auto trTag, auto swTag, auto dbTag) {
    using PT = typename decltype(ptTag)::type;
    constexpr bool TR = decltype(trTag)::value, SW = decltype(swTag)::value, DB = decltype(dbTag)::value;
    static thread_local bool done = false;
    w9SmemOnce(lnQkvgBias8L2_384K<PT, TR, SW, DB>, done, smem);
    lnQkvgBias8L2_384K<PT, TR, SW, DB><<<nb, 128, smem, stream>>>(
      pair, sc, of, Wqkvg, Wbias8, biasInv, Q8, K8, Vt8, G8, bias, slotBuf, n, NK, heads, biasStride, r0, rows, alphaQkvg, qScaleLog2e);
  };
  struct BF { using type = __nv_bfloat16; }; struct FL { using type = float; };
  auto dDb = [&](auto pt, auto tr_, auto sw) { if (doBias) go(pt, tr_, sw, std::true_type{}); else go(pt, tr_, sw, std::false_type{}); };
  auto dSw = [&](auto pt, auto tr_) { if (swapBias) dDb(pt, tr_, std::true_type{}); else dDb(pt, tr_, std::false_type{}); };
  auto dTr = [&](auto pt) { if (tr) dSw(pt, std::true_type{}); else dSw(pt, std::false_type{}); };
  if (pairBf16) dTr(BF{}); else dTr(FL{});
}

}  // namespace sm89
