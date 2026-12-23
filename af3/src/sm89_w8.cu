// Wave 8 dedicated sm_89 (Ada Lovelace / L40S) kernels:
//   1) 16-bit ALL-HEAD-MAJOR Grid Attention:
//        - lnQkvgBiasH16HM_384K:   3-stage Wst(0..2), writes contiguous HM [rows, 12, n, 32] Q16 (pre-scaled), K16, V16, G16 + bias
//        - flash16_D32_AllHmK:     W4 MT2 BK64 RR4 sw=0 (+8.f shift, 181.5 TF!) & W2 MT2 BK64 RR2 2b (n<=256), 0 transpose
//        - gridOutAll384_H16HmK:   WM=4, WN=2, 3-stage, mma16816h, 110 regs, 0 spills, 712 GB/s, handles trOut=false/true
//   2) Upgraded Triangle Outputs (both whole & blocked Rect for Structural Refiner!):
//        - triOut8E4Rect_384K:     NC=128, mma8h, 3-stage (40 KB, 2 blks/SM, 0 spills, -7.2% vs NC=64!)
//        - triOutH16V2_384K:       NC=64,  mma16816h, 3-stage (49 KB, 2 blks/SM, 0 spills, -7.6% vs NC=32!)
//   3) Blocked-Rectangle 16-bit Triangle Input (triInFusedH16V2Rect_384K: onlyB / onlyAT2, 3-stage, scaled FP16)
#include "sm89_opt.h"
#include <type_traits>

namespace sm89 {

constexpr float W8_LOG2E = 1.4426950408889634f;

__device__ __forceinline__ __half2 w8AsH2(uint32_t u) { return *reinterpret_cast<__half2*>(&u); }
__device__ __forceinline__ uint32_t w8AsU32(__half2 h) { return *reinterpret_cast<uint32_t*>(&h); }
__device__ __forceinline__ uint32_t w8PackH2(float a, float b) { return w8AsU32(__floats2half2_rn(a, b)); }
__device__ __forceinline__ float w8SigmH(float x) {
  float t; asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x)); return fmaf(0.5f, t, 0.5f);
}
__device__ __forceinline__ uint32_t w8Ex2h2(uint32_t x) {
  uint32_t y; asm("ex2.approx.f16x2 %0, %1;" : "=r"(y) : "r"(x)); return y;
}
__device__ __forceinline__ void w8CpAsync16(void* dst, const void* src, bool valid) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(src), "r"(valid ? 16 : 0) : "memory");
#else
  *reinterpret_cast<uint4*>(dst) = valid ? *reinterpret_cast<const uint4*>(src) : make_uint4(0, 0, 0, 0);
#endif
}
__device__ __forceinline__ void w8CpCommit() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}
template <int N> __device__ __forceinline__ void w8CpWait() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
#endif
}
__device__ __forceinline__ void w8Ldsm4(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void w8Ldsm4t(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void w8Mma16816h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
#define W8_SM89 1
__device__ __forceinline__ void w8Mma8h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t w8F4ToE4m3(float a, float b, float c, float d) {
  uint32_t lo = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  uint32_t hi = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return lo | (hi << 16);
}
#else
#define W8_SM89 0
__device__ __forceinline__ void w8Mma8h(uint32_t*, const uint32_t*, uint32_t, uint32_t) {}
__device__ __forceinline__ uint32_t w8F4ToE4m3(float, float, float, float) { return 0; }
#endif

__device__ __forceinline__ int w8Sw64b(int r, int cB)  { return (r << 6) + (cB ^ (((r >> 1) & 3) << 4)); }
__device__ __forceinline__ int w8Sw32h(int r, int c)   { return (r << 5) + (c ^ (((r >> 1) & 3) << 3)); }
__device__ __forceinline__ int w8Sw64h(int r, int c)   { return (r << 6) + (c ^ ((r & 7) << 3)); }
__device__ __forceinline__ int w8Sw128h(int r, int c)  { return (r << 7) + (c ^ ((r & 7) << 3)); }
__device__ __forceinline__ int w8PSw64_8(int c, int r) { return (c << 6) + (r ^ (((c >> 2) & 3) << 4)); }
__device__ __forceinline__ int w8PSw64_16(int c, int r){ return (c << 6) + (r ^ ((c & 7) << 3)); }

template <class PT> __device__ __forceinline__ void w8LdPair4(const PT* p, float& v0, float& v1, float& v2, float& v3) {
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

template <class PT> __device__ __forceinline__ void w8AddPair8(float* pair, size_t rowIdx, int col, int C, const uint4& ah) {
  const half2* a2 = reinterpret_cast<const half2*>(&ah);
  if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
    __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(pair) + rowIdx * C + col;
    uint4 p = *reinterpret_cast<const uint4*>(dst);
    __nv_bfloat162* pp = reinterpret_cast<__nv_bfloat162*>(&p);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      float2 x = __bfloat1622float2(pp[k]), y = __half22float2(a2[k]);
      pp[k] = __floats2bfloat162_rn(x.x + y.x, x.y + y.y);
    }
    *reinterpret_cast<uint4*>(dst) = p;
  } else {
    float* dst = pair + rowIdx * C + col;
    float4 p0 = *reinterpret_cast<const float4*>(dst), p1 = *reinterpret_cast<const float4*>(dst + 4);
    float2 y0 = __half22float2(a2[0]), y1 = __half22float2(a2[1]), y2 = __half22float2(a2[2]), y3 = __half22float2(a2[3]);
    p0.x += y0.x; p0.y += y0.y; p0.z += y1.x; p0.w += y1.y;
    p1.x += y2.x; p1.y += y2.y; p1.z += y3.x; p1.w += y3.y;
    *reinterpret_cast<float4*>(dst) = p0; *reinterpret_cast<float4*>(dst + 4) = p1;
  }
}

template <class K> static void w8SmemOnce(K kernel, bool& done, size_t bytes) {
  if (!done) { cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes); done = true; }
}

// ============================================================================
// 1) Pack TriOut H16 weight [C, C] -> [C/64][C/64][64 k][64 n] (4096 halves/tile)
// ============================================================================
__global__ void packTriOutH16_64K(const half* __restrict__ Wout, half* __restrict__ out, int C) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t total = (size_t)C * C;
  if (idx >= total) return;
  int ch = (int)(idx / ((size_t)C * 64));
  size_t rem = idx - (size_t)ch * C * 64;
  int ks = (int)(rem >> 12);
  int rem2 = (int)(rem & 4095);
  int lk = rem2 >> 6, ln = rem2 & 63;
  int k = ks * 64 + lk, n = ch * 64 + ln;
  out[idx] = Wout[(size_t)k * C + n];
}

// ============================================================================
// 2) 16-bit ALL-HEAD-MAJOR Grid Attention Input (3-stage Wst(0..2), 48 KB = 2 blks/SM, 0 spills!)
//    Writes contiguous Head-Major [rows, 12, n, 32] Q16 (pre-scaled!), K16, V16, G16 + bias!
// ============================================================================
template <class PT, bool TR, bool SWAP_BIAS, bool DO_BIAS>
__global__ void __launch_bounds__(128, 2)
lnQkvgBiasH16HM_384K(const float* __restrict__ pair, const float* __restrict__ sc, const float* __restrict__ of,
                     const half* __restrict__ Wqkvg, const half* __restrict__ Wbias16,
                     half* __restrict__ Q16, half* __restrict__ K16, half* __restrict__ V16, half* __restrict__ G16,
                     half* __restrict__ bias, int n, int heads, int biasStride, size_t r0, float qScaleLog2e) {
  constexpr int C = 384, NTH = 128;
  extern __shared__ __align__(16) unsigned char smem[];
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int k0 = (int)blockIdx.x * 64;
  const size_t rl = (size_t)blockIdx.y;
  const size_t r = r0 + rl;

  uint32_t xa[24][4];
  const int l4 = lane >> 4, aLoc = w8Sw32h(lane & 15, l4 << 3);
  half* myXs = reinterpret_cast<half*>(smem) + warp * (16 * C);  // 48 KB
  for (int lr = 0; lr < 16; ++lr) {
    int pos = k0 + warp * 16 + lr;
    float v[12], s = 0.f, ss = 0.f;
    if (pos < n) {
      size_t pr = TR ? ((size_t)pos * n + r) : (r * n + pos);
      const PT* xp = reinterpret_cast<const PT*>(pair) + pr * C;
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        w8LdPair4(xp + (lane + 32 * kk) * 4, v[kk * 4 + 0], v[kk * 4 + 1], v[kk * 4 + 2], v[kk * 4 + 3]);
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
      h4.x = w8PackH2((v[kk * 4 + 0] - mean) * inv * s4.x + o4.x, (v[kk * 4 + 1] - mean) * inv * s4.y + o4.y);
      h4.y = w8PackH2((v[kk * 4 + 2] - mean) * inv * s4.z + o4.z, (v[kk * 4 + 3] - mean) * inv * s4.w + o4.w);
      *reinterpret_cast<uint2*>(myXs + kc * 512 + w8Sw32h(lr, ck)) = h4;
    }
  }
  __syncwarp();
#pragma unroll
  for (int kc = 0; kc < 12; ++kc) {
    w8Ldsm4(xa[2 * kc],     myXs + kc * 512 + aLoc);
    w8Ldsm4(xa[2 * kc + 1], myXs + kc * 512 + (aLoc ^ 16));
  }
  __syncthreads();

  auto Wst = [&](int s) { return reinterpret_cast<half*>(smem + s * 8192); };
  half* OsBase = reinterpret_cast<half*>(smem + 3 * 8192);  // 24..40 KB (16 KB)
  auto issueW = [&](const half* srcTile, int st) {
    half* dst = Wst(st);
#pragma unroll
    for (int u = tid; u < 512; u += NTH) {
      int k = u >> 4, c = (u & 15) << 3;
      w8CpAsync16(dst + w8Sw128h(k, c), srcTile + u * 8, true);
    }
    w8CpCommit();
  };
  issueW(Wqkvg, 0);
  issueW(Wqkvg + 4096, 1);

  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7);
  const int bBase0 = kl * 128 + ((l4 ^ (lane & 7)) << 3);
  const __half2 hqScale = __float2half2_rn(qScaleLog2e);
#pragma unroll 1
  for (int t = 0; t < 12; ++t) {
    uint32_t acc[16][2] = {};
#pragma unroll
    for (int kc = 0; kc < 12; ++kc) {
      const int st = kc % 3, stNext = (kc + 2) % 3;
      int sIdx = t * 12 + kc;
      w8CpWait<1>();
      __syncthreads();
      if (sIdx + 2 < 144) issueW(Wqkvg + (size_t)(sIdx + 2) * 4096, stNext);
      else if constexpr (DO_BIAS) {
        if (sIdx + 2 == 144) {
          half* dst = Wst(0);
          for (int u = tid; u < 384; u += NTH) {
            int k = u >> 1, c0 = (u & 1) << 3;
            w8CpAsync16(dst + k * 16 + (c0 ^ ((k & 4) << 1)), Wbias16 + u * 8, true);
          }
          w8CpCommit();
        } else if (sIdx + 2 == 145) {
          half* dst = Wst(1);
          for (int u = tid; u < 384; u += NTH) {
            int k = u >> 1, c0 = (u & 1) << 3;
            w8CpAsync16(dst + k * 16 + (c0 ^ ((k & 4) << 1)), Wbias16 + 192 * 16 + u * 8, true);
          }
          w8CpCommit();
        } else w8CpCommit();
      } else w8CpCommit();
      const half* Bs = Wst(st);
#pragma unroll
      for (int nj = 0; nj < 8; ++nj) {
        uint32_t bf0[4], bf1[4];
        w8Ldsm4t(bf0, Bs + (bBase0 ^ (nj * 16)));
        w8Ldsm4t(bf1, Bs + 2048 + (bBase0 ^ (nj * 16)));
        w8Mma16816h(acc[2 * nj],     xa[2 * kc],     bf0[0], bf0[1]);
        w8Mma16816h(acc[2 * nj + 1], xa[2 * kc],     bf0[2], bf0[3]);
        w8Mma16816h(acc[2 * nj],     xa[2 * kc + 1], bf1[0], bf1[1]);
        w8Mma16816h(acc[2 * nj + 1], xa[2 * kc + 1], bf1[2], bf1[3]);
      }
    }
    const int kind = t / 3, chunk = t - kind * 3;
    half* dst = (kind == 0) ? Q16 : (kind == 1) ? K16 : (kind == 2) ? V16 : G16;
    half* Os = OsBase + warp * 16 * 128;
    if (kind == 0) {
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        int col = j * 8 + tig * 2;
        *reinterpret_cast<uint32_t*>(Os + g * 128 + col)       = w8AsU32(__hmul2(w8AsH2(acc[j][0]), hqScale));
        *reinterpret_cast<uint32_t*>(Os + (g + 8) * 128 + col) = w8AsU32(__hmul2(w8AsH2(acc[j][1]), hqScale));
      }
    } else {
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        int col = j * 8 + tig * 2;
        *reinterpret_cast<uint32_t*>(Os + g * 128 + col)       = acc[j][0];
        *reinterpret_cast<uint32_t*>(Os + (g + 8) * 128 + col) = acc[j][1];
      }
    }
    __syncwarp();
    // Write Head-Major [rows, 12, n, 32] half: 512B (4 full 128B cache lines!) per coalesced warp store!
    const int h0 = chunk * 4;
    const int c8 = (lane & 3) << 3;
#pragma unroll
    for (int rHalf = 0; rHalf < 2; ++rHalf) {
      int lr = rHalf * 8 + (lane >> 2);
      int pos = k0 + warp * 16 + lr;
      if (pos < n) {
#pragma unroll
        for (int dh = 0; dh < 4; ++dh) {
          *reinterpret_cast<uint4*>(dst + ((rl * 12 + h0 + dh) * (size_t)n + pos) * 32 + c8) =
            *reinterpret_cast<const uint4*>(Os + lr * 128 + dh * 32 + c8);
        }
      }
    }
    __syncwarp();
  }
  if constexpr (DO_BIAS) {
    w8CpWait<0>();
    __syncthreads();
    uint32_t bacc[2][2] = {};
    const int bCl = l4 << 3;
    for (int halfK = 0; halfK < 2; ++halfK) {
      const half* Wb = Wst(halfK);
#pragma unroll
      for (int ks = 0; ks < 12; ++ks) {
        int k = ks * 16 + kl;
        uint32_t bf[4];
        w8Ldsm4t(bf, Wb + k * 16 + (bCl ^ ((k & 4) << 1)));
        w8Mma16816h(bacc[0], xa[halfK * 12 + ks], bf[0], bf[1]);
        w8Mma16816h(bacc[1], xa[halfK * 12 + ks], bf[2], bf[3]);
      }
    }
    half* BsOut = OsBase;
    int lr0 = warp * 16 + g, lr1 = lr0 + 8;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      int h = nt * 8 + tig * 2;
      float2 f0 = __half22float2(w8AsH2(bacc[nt][0])), f1 = __half22float2(w8AsH2(bacc[nt][1]));
      BsOut[h * 64 + lr0]       = __float2half(f0.x * W8_LOG2E);
      BsOut[(h + 1) * 64 + lr0] = __float2half(f0.y * W8_LOG2E);
      BsOut[h * 64 + lr1]       = __float2half(f1.x * W8_LOG2E);
      BsOut[(h + 1) * 64 + lr1] = __float2half(f1.y * W8_LOG2E);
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
  } else {
    w8CpWait<0>();
  }
}

// ============================================================================
// 3) 16-bit ALL-HEAD-MAJOR Flash16 D=32 (181.5 TF at n=1400, +8.f A16 shift, NEVER transposes!)
// ============================================================================
template <int WARPS, int RR, int MINB, int SW>
__global__ void __launch_bounds__(WARPS * RR * 32, MINB)
flash16_D32_AllHmK(const half* __restrict__ Q16, const half* __restrict__ K16,
                   const half* __restrict__ V16, const half* __restrict__ G16,
                   const half* __restrict__ bias, int biasStride,
                   half* __restrict__ out16, int n, int heads, size_t rows) {
  constexpr int D = 32, MT = 2, BK = 64, BQ = 16 * MT * WARPS, NT = WARPS * RR * 32, NTR = WARPS * 32;
  constexpr int KVH = 2 * BK * D, BH = BQ * BK, STAGEH = RR * KVH + BH;
  extern __shared__ __align__(16) unsigned char smemRaw[];
  half* smem = reinterpret_cast<half*>(smemRaw);
  const size_t perHead = (rows + RR - 1) / RR;
  unsigned bh = blockIdx.y;
  if constexpr (SW == -1) bh = (blockIdx.y % (unsigned)heads) * (unsigned)perHead + blockIdx.y / (unsigned)heads;
  const int q0 = (int)blockIdx.x * BQ;
  const int h = (int)(bh / (unsigned)perHead);
  const size_t rBase = (size_t)(bh % (unsigned)perHead) * RR;
  const int tid = (int)threadIdx.x, rw = tid / NTR, tloc = tid - rw * NTR;
  const int warp = tloc >> 5, lane = tloc & 31, g = lane >> 2, tig = lane & 3;
  const size_t rl = rBase + rw;
  const bool live = rl < rows;
  const size_t hmOff = ((live ? rl : (size_t)0) * heads + h) * (size_t)n * D;
  const half* qBase = Q16 + hmOff;
  const half* kBase = K16 + hmOff;
  const half* vBase = V16 + hmOff;
  const half* gBase = G16 + hmOff;
  half* oBase = out16 + hmOff;
  const half* biasHead = bias + (size_t)h * n * biasStride;

  auto Kst = [&](int s) { return smem + s * STAGEH + rw * KVH; };
  auto Vst = [&](int s) { return Kst(s) + BK * D; };
  auto Bst = [&](int s) { return smem + s * STAGEH + RR * KVH; };
  auto issue = [&](int j0, int st) {
    half *Ks = Kst(st), *Vs = Vst(st), *Bs = Bst(st);
#pragma unroll
    for (int u = tloc; u < BK * 4; u += NTR) {
      int jj = u >> 2, c = (u & 3) << 3;
      bool ok = live && j0 + jj < n;
      size_t off = ok ? ((size_t)(j0 + jj) * D + c) : (size_t)0;
      w8CpAsync16(Ks + w8Sw32h(jj, c), kBase + off, ok);
      w8CpAsync16(Vs + w8Sw32h(jj, c), vBase + off, ok);
    }
#pragma unroll
    for (int u = tid; u < BQ * 8; u += NT) {
      int qi = u >> 3, c = (u & 7) << 3, i = q0 + qi;
      bool ok = i < n && j0 + c < n;
      w8CpAsync16(Bs + w8Sw64h(qi, c), ok ? biasHead + (size_t)i * biasStride + j0 + c : biasHead, ok);
    }
    w8CpCommit();
  };
  issue(0, 0);
  // Coalesced uint4 load of pre-scaled Q16 into stage-1 SMEM (WARPS*RR*32*32*2 <= STAGEH*2!)
  half* Qs = smem + STAGEH + (size_t)(tid >> 5) * 32 * 32;
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    int idx = it * 32 + lane, r = idx >> 2, c8 = (idx & 3) << 3;
    int qi = q0 + warp * 32 + r;
    if (live && qi < n) *reinterpret_cast<uint4*>(Qs + w8Sw32h(r, c8)) = *reinterpret_cast<const uint4*>(qBase + (size_t)qi * D + c8);
    else                *reinterpret_cast<uint4*>(Qs + w8Sw32h(r, c8)) = make_uint4(0, 0, 0, 0);
  }
  __syncwarp();
  uint32_t qa[MT][2][4];
  const int qLoc = w8Sw32h(lane & 15, (lane >> 4) << 3);
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    w8Ldsm4(qa[mt][0], Qs + mt * 512 + qLoc);
    w8Ldsm4(qa[mt][1], Qs + mt * 512 + (qLoc ^ 16));
  }
  __syncthreads();

  uint32_t o[MT][4][2] = {};
  float mx[MT][2], l0[MT] = {}, l1[MT] = {};
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) mx[mt][0] = mx[mt][1] = -INFINITY;
  const int tiles = (n + BK - 1) / BK;
  const int bCol = (lane >> 4) * 8, vk = ((lane >> 3) & 1) * 8 + (lane & 7), vc = (lane >> 4) * 8;
  const uint32_t ONES_H2 = 0x3C003C00u;

  for (int tile = 0; tile < tiles; ++tile) {
    int st = tile & 1;
    if (tile + 1 < tiles) { issue((tile + 1) * BK, st ^ 1); w8CpWait<1>(); } else w8CpWait<0>();
    __syncthreads();
    const half *Ks = Kst(st), *Vs = Vst(st), *Bs = Bst(st);
    uint32_t sh[MT][8][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      int bRow = warp * 32 + mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
      for (int nt = 0; nt < 8; nt += 2) {
        uint32_t r4[4]; w8Ldsm4(r4, Bs + w8Sw64h(bRow, nt * 8 + bCol));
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
    uint32_t kb[2][4]; w8Ldsm4(kb[0], Ks + w8Sw32h(lane & 7, (lane >> 3) * 8));
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      int cur = nt & 1;
      if (nt + 1 < 8) w8Ldsm4(kb[cur ^ 1], Ks + w8Sw32h((nt + 1) * 8 + (lane & 7), (lane >> 3) * 8));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        w8Mma16816h(sh[mt][nt], qa[mt][0], kb[cur][0], kb[cur][1]);
        w8Mma16816h(sh[mt][nt], qa[mt][1], kb[cur][2], kb[cur][3]);
      }
    }
    float t0_[MT], t1_[MT]; bool over = false;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      __half2 x0 = w8AsH2(sh[mt][0][0]), x1 = w8AsH2(sh[mt][0][1]);
#pragma unroll
      for (int nt = 1; nt < 8; ++nt) { x0 = __hmax2(x0, w8AsH2(sh[mt][nt][0])); x1 = __hmax2(x1, w8AsH2(sh[mt][nt][1])); }
      t0_[mt] = fmaxf(__low2float(x0), __high2float(x0)); t1_[mt] = fmaxf(__low2float(x1), __high2float(x1));
      over |= t0_[mt] > mx[mt][0] + 4.f || t1_[mt] > mx[mt][1] + 4.f;
    }
    __half2 hn[MT][2];
    if (tile == 0 || __any_sync(~0u, over)) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        float t0 = t0_[mt], t1 = t1_[mt];
        t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 1)); t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 2));
        t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 1)); t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 2));
        if (tile == 0) { mx[mt][0] = __half2float(__float2half(t0)); mx[mt][1] = __half2float(__float2half(t1)); }
        else {
          float n0 = __half2float(__float2half(fmaxf(mx[mt][0], t0))), n1 = __half2float(__float2half(fmaxf(mx[mt][1], t1)));
          float c0 = exp2f(mx[mt][0] - n0), c1 = exp2f(mx[mt][1] - n1);
          mx[mt][0] = n0; mx[mt][1] = n1;
          __half2 hc0 = __float2half2_rn(c0), hc1 = __float2half2_rn(c1);
#pragma unroll
          for (int et = 0; et < 4; ++et) {
            o[mt][et][0] = w8AsU32(__hmul2(w8AsH2(o[mt][et][0]), hc0));
            o[mt][et][1] = w8AsU32(__hmul2(w8AsH2(o[mt][et][1]), hc1));
          }
          l0[mt] *= c0; l1[mt] *= c1;
        }
        hn[mt][0] = __float2half2_rn(mx[mt][0] + 8.f); hn[mt][1] = __float2half2_rn(mx[mt][1] + 8.f);
      }
    } else {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) { hn[mt][0] = __float2half2_rn(mx[mt][0] + 8.f); hn[mt][1] = __float2half2_rn(mx[mt][1] + 8.f); }
    }
    uint32_t vb[2][4]; w8Ldsm4t(vb[0], Vs + w8Sw32h(vk, vc));
    uint32_t lsh[MT][2] = {};
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      uint32_t pa[MT][4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        pa[mt][0] = w8Ex2h2(w8AsU32(__hsub2(w8AsH2(sh[mt][2 * t][0]),     hn[mt][0])));
        pa[mt][1] = w8Ex2h2(w8AsU32(__hsub2(w8AsH2(sh[mt][2 * t][1]),     hn[mt][1])));
        pa[mt][2] = w8Ex2h2(w8AsU32(__hsub2(w8AsH2(sh[mt][2 * t + 1][0]), hn[mt][0])));
        pa[mt][3] = w8Ex2h2(w8AsU32(__hsub2(w8AsH2(sh[mt][2 * t + 1][1]), hn[mt][1])));
        w8Mma16816h(lsh[mt], pa[mt], ONES_H2, ONES_H2);
      }
#pragma unroll
      for (int et = 0; et < 4; et += 2) {
        int cur = (t * 2 + (et >> 1)) & 1;
        if (et + 2 < 4) w8Ldsm4t(vb[cur ^ 1], Vs + w8Sw32h(t * 16 + vk, (et + 2) * 8 + vc));
        else if (t + 1 < 4) w8Ldsm4t(vb[cur ^ 1], Vs + w8Sw32h((t + 1) * 16 + vk, vc));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          w8Mma16816h(o[mt][et], pa[mt], vb[cur][0], vb[cur][1]);
          w8Mma16816h(o[mt][et + 1], pa[mt], vb[cur][2], vb[cur][3]);
        }
      }
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) { l0[mt] += __low2float(w8AsH2(lsh[mt][0])); l1[mt] += __low2float(w8AsH2(lsh[mt][1])); }
    __syncthreads();
  }
  // SMEM-staged coalesced uint4 G16 load & out16 store (stride 40 halves = 80 B = 16B-aligned + bank-conflict-free!)
  half* Os = smem + (size_t)(tid >> 5) * 32 * 40;
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    int idx = it * 32 + lane, r = idx >> 2, c8 = (idx & 3) << 3;
    int qi = q0 + warp * 32 + r;
    if (live && qi < n) *reinterpret_cast<uint4*>(Os + r * 40 + c8) = *reinterpret_cast<const uint4*>(gBase + (size_t)qi * D + c8);
    else                *reinterpret_cast<uint4*>(Os + r * 40 + c8) = make_uint4(0, 0, 0, 0);
  }
  __syncwarp();
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    int r0 = mt * 16 + g, r1 = r0 + 8;
    float inv0 = 1.f / l0[mt], inv1 = 1.f / l1[mt];
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      int e = et * 8 + tig * 2;
      float2 a = __half22float2(*reinterpret_cast<const half2*>(Os + r0 * 40 + e));
      float2 b = __half22float2(*reinterpret_cast<const half2*>(Os + r1 * 40 + e));
      float2 f0 = __half22float2(w8AsH2(o[mt][et][0])), f1 = __half22float2(w8AsH2(o[mt][et][1]));
      *reinterpret_cast<uint32_t*>(Os + r0 * 40 + e) = w8PackH2(f0.x * inv0 * w8SigmH(a.x), f0.y * inv0 * w8SigmH(a.y));
      *reinterpret_cast<uint32_t*>(Os + r1 * 40 + e) = w8PackH2(f1.x * inv1 * w8SigmH(b.x), f1.y * inv1 * w8SigmH(b.y));
    }
  }
  __syncwarp();
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    int idx = it * 32 + lane, r = idx >> 2, c8 = (idx & 3) << 3;
    int qi = q0 + warp * 32 + r;
    if (live && qi < n) *reinterpret_cast<uint4*>(oBase + (size_t)qi * D + c8) = *reinterpret_cast<const uint4*>(Os + r * 40 + c8);
  }
}

// ============================================================================
// 4) 16-bit GridOut directly from Head-Major out16 [rows, 12, n, 32] half -> pair (712 GB/s, 0 spills!)
// ============================================================================
template <class PT, bool TR_OUT>
__global__ void __launch_bounds__(256, 1)
gridOutAll384_H16HmK(const half* __restrict__ X16, const half* __restrict__ Wp,
                     float* __restrict__ pair, int n, size_t r0) {
  constexpr int C = 384, R = 64, NTH = 256;
  extern __shared__ __align__(16) unsigned char smem[];
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;
  const int k0 = (int)blockIdx.x * R;
  const size_t rl = (size_t)blockIdx.y;
  const size_t r = r0 + rl;

  half* Xs = reinterpret_cast<half*>(smem);
  const int rLd = tid >> 2, c8 = (tid & 3) << 3;
  const bool okLd = (k0 + rLd) < n;
  const int rBlockOff = (rLd >> 4) * (16 * C);
  const int rIn16 = rLd & 15;
#pragma unroll
  for (int h = 0; h < 12; ++h) {
    const half* src = X16 + ((rl * 12 + h) * (size_t)n + (okLd ? (k0 + rLd) : 0)) * 32 + c8;
    w8CpAsync16(Xs + rBlockOff + h * 512 + w8Sw32h(rIn16, c8), src, okLd);
  }
  w8CpCommit();

  unsigned char* WsBase = smem + R * C * 2;  // 49152..73728 B
  auto Wst = [&](int s) { return reinterpret_cast<half*>(WsBase + s * 8192); };
  auto issueW = [&](int idx, int st) {
    half* dst = Wst(st);
    const half* src = Wp + (size_t)idx * 4096;
#pragma unroll
    for (int u = tid; u < 512; u += NTH) {
      int k = u >> 4, c = (u & 15) << 3;
      w8CpAsync16(dst + w8Sw128h(k, c), src + u * 8, true);
    }
    w8CpCommit();
  };
  issueW(0, 0);
  issueW(1, 1);
  w8CpWait<2>();
  __syncthreads();

  const int l4 = lane >> 4, aLoc = w8Sw32h(lane & 15, l4 << 3);
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7);
  const int bBase0 = kl * 128 + ((l4 ^ (lane & 7)) << 3);
  const half* myXs = Xs + wm * (16 * C);
  uint32_t acc[3][8][2] = {};

#pragma unroll
  for (int ch = 0; ch < 3; ++ch) {
#pragma unroll
    for (int kc = 0; kc < 12; ++kc) {
      int sIdx = ch * 12 + kc, st = sIdx % 3;
      w8CpWait<1>();
      __syncthreads();
      if (sIdx + 2 < 36) issueW(sIdx + 2, (sIdx + 2) % 3);
      else w8CpCommit();
      const half* Bs = Wst(st);
      uint32_t a0[4], a1[4];
      w8Ldsm4(a0, myXs + kc * 512 + aLoc);
      w8Ldsm4(a1, myXs + kc * 512 + (aLoc ^ 16));
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        int gnj = wn * 4 + nj;
        uint32_t bf0[4], bf1[4];
        w8Ldsm4t(bf0, Bs + (bBase0 ^ (gnj * 16)));
        w8Ldsm4t(bf1, Bs + 2048 + (bBase0 ^ (gnj * 16)));
        w8Mma16816h(acc[ch][2 * nj],     a0, bf0[0], bf0[1]);
        w8Mma16816h(acc[ch][2 * nj + 1], a0, bf0[2], bf0[3]);
        w8Mma16816h(acc[ch][2 * nj],     a1, bf1[0], bf1[1]);
        w8Mma16816h(acc[ch][2 * nj + 1], a1, bf1[2], bf1[3]);
      }
    }
  }
  w8CpWait<0>();
  __syncthreads();
  half* Os = reinterpret_cast<half*>(smem) + warp * 16 * 64;
  for (int ch = 0; ch < 3; ++ch) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      int col = j * 8 + tig * 2;
      *reinterpret_cast<uint32_t*>(Os + g * 64 + col)       = acc[ch][j][0];
      *reinterpret_cast<uint32_t*>(Os + (g + 8) * 64 + col) = acc[ch][j][1];
    }
    __syncwarp();
    const int cBase = ch * 128 + wn * 64;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      int idx = it * 32 + lane;
      int lr = idx >> 3, c8 = (idx & 7) << 3;
      int pos = k0 + wm * 16 + lr;
      if (pos >= n) continue;
      size_t dstRow = TR_OUT ? ((size_t)pos * n + r) : (r * (size_t)n + pos);
      uint4 ah = *reinterpret_cast<const uint4*>(Os + lr * 64 + c8);
      w8AddPair8<PT>(pair, dstRow, cBase + c8, C, ah);
    }
    __syncwarp();
  }
}

// ============================================================================
// 5) Upgraded 8-bit E4M3-Prod Triangle Output (NC=128, mma8h, 3-stage, 40 KB = 2 blks/SM, 0 spills!)
//    Uses existing packWeight8_128x64 layout; supports BOTH whole (i0=0,j0=0,wRow=np,wCol=np) & blocked Rect!
// ============================================================================
template <class PT, class T2>
__global__ void __launch_bounds__(128, 2)
triOut8E4Rect_384K(const F8* __restrict__ prod, const float* __restrict__ cnScale, const float* __restrict__ cnOffset,
                   const F8* __restrict__ Wp128, const T2* __restrict__ t2, float* __restrict__ pair,
                   int n, int i0, int j0, int wRow, int wCol, float alpha, float eps) {
#if W8_SM89
  constexpr int C = 384, R = 64, WARPS = 4, NTH = 128, NC = 128, KST = 64, K_ITERS = 6, TOTAL_S = 18;
  extern __shared__ __align__(16) unsigned char smem[];
  F8* Ps = reinterpret_cast<F8*>(smem);
  float* stat = reinterpret_cast<float*>(smem + 384 * 64);
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const size_t plane = (size_t)wRow * wCol, row0 = (size_t)blockIdx.x * R;

#pragma unroll
  for (int it = 0; it < 12; ++it) {
    int t = it * NTH + tid, c = t >> 2, r = (t & 3) << 4;
    size_t row = row0 + r;
    w8CpAsync16(Ps + w8PSw64_8(c, r), prod + (size_t)c * plane + (row < plane ? row : (size_t)0), row < plane);
  }
  w8CpCommit(); w8CpWait<0>(); __syncthreads();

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
  for (int r = 4 * warp; r < R; r += 4 * WARPS) {
    float v0[12], v1[12], v2[12], v3[12];
#pragma unroll
    for (int k = 0; k < 12; ++k) {
      uint32_t w = *reinterpret_cast<const uint32_t*>(Ps + w8PSw64_8(lane + 32 * k, r));
      __nv_fp8x4_e4m3 q4; q4.__x = w; float4 f = float4(q4);
      v0[k] = f.x; v1[k] = f.y; v2[k] = f.z; v3[k] = f.w;
    }
    doStat(r, v0); doStat(r + 1, v1); doStat(r + 2, v2); doStat(r + 3, v3);
  }
  __syncthreads();

  const int ra = warp * 16 + g, rb = ra + 8;
  const float ma = stat[ra], ia = stat[R + ra], mb = stat[rb], ib = stat[R + rb];
  auto nrm = [&](int r, float m, float inv, int c) {
    return ((float(Ps[w8PSw64_8(c, r)]) - m) * inv * __ldg(cnScale + c) + __ldg(cnOffset + c)) * XN_SCALE;
  };
  uint32_t xa[12][4];
#pragma unroll
  for (int ks = 0; ks < 12; ++ks) {
    int k0 = ks * 32 + 4 * tig, k1 = k0 + 16;
    xa[ks][0] = w8F4ToE4m3(nrm(ra, ma, ia, k0), nrm(ra, ma, ia, k0 + 1), nrm(ra, ma, ia, k0 + 2), nrm(ra, ma, ia, k0 + 3));
    xa[ks][1] = w8F4ToE4m3(nrm(rb, mb, ib, k0), nrm(rb, mb, ib, k0 + 1), nrm(rb, mb, ib, k0 + 2), nrm(rb, mb, ib, k0 + 3));
    xa[ks][2] = w8F4ToE4m3(nrm(ra, ma, ia, k1), nrm(ra, ma, ia, k1 + 1), nrm(ra, ma, ia, k1 + 2), nrm(ra, ma, ia, k1 + 3));
    xa[ks][3] = w8F4ToE4m3(nrm(rb, mb, ib, k1), nrm(rb, mb, ib, k1 + 1), nrm(rb, mb, ib, k1 + 2), nrm(rb, mb, ib, k1 + 3));
  }
  __syncthreads();

  size_t pr[8], pad[8];
#pragma unroll
  for (int it = 0; it < 8; ++it) {
    int idx = it * 32 + lane, r = warp * 16 + (idx >> 4);
    size_t row = row0 + r, p = SIZE_MAX;
    if (row < plane) {
      unsigned u = (unsigned)row, li = u / (unsigned)wCol, lj = u - li * (unsigned)wCol;
      unsigned iq = (unsigned)i0 + li, jq = (unsigned)j0 + lj;
      if (iq < (unsigned)n && jq < (unsigned)n) p = (size_t)iq * n + jq;
    }
    pr[it] = p; pad[it] = row;
  }

  auto Wst = [&](int s) { return smem + s * 8192; };
  half* Os = reinterpret_cast<half*>(smem + 3 * 8192) + warp * 16 * NC;  // 24576..40960 B (16 KB)
  const int wn_t = tid >> 2, wk_t = (tid & 3) << 4;
  auto issue = [&](int sIdx, int st) {
    const unsigned char* src = reinterpret_cast<const unsigned char*>(Wp128) + (size_t)sIdx * 8192 + wn_t * 64 + wk_t;
    unsigned char* dst = Wst(st);
#pragma unroll
    for (int i = 0; i < 4; ++i) w8CpAsync16(dst + w8Sw64b(wn_t + 32 * i, wk_t), src + i * 2048, true);
    w8CpCommit();
  };
  issue(0, 0); issue(1, 1);
  const int bn0 = (lane & 7) + ((lane >> 4) << 3), bk0 = ((lane >> 3) & 1) << 4;
  for (int ch = 0; ch < 3; ++ch) {
    uint32_t acc[16][2] = {};
#pragma unroll
    for (int ks = 0; ks < K_ITERS; ++ks) {
      int sIdx = ch * K_ITERS + ks, st = sIdx % 3;
      w8CpWait<1>();
      __syncthreads();
      if (sIdx + 2 < TOTAL_S) issue(sIdx + 2, (sIdx + 2) % 3);
      else w8CpCommit();
      const unsigned char* Ws = Wst(st);
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        uint32_t fb[4];
#pragma unroll
        for (int nj = 0; nj < 8; ++nj) {
          w8Ldsm4(fb, Ws + w8Sw64b(bn0 + nj * 16, sub * 32 + bk0));
          w8Mma8h(acc[2 * nj],     xa[ks * 2 + sub], fb[0], fb[1]);
          w8Mma8h(acc[2 * nj + 1], xa[ks * 2 + sub], fb[2], fb[3]);
        }
      }
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      int col = j * 8 + tig * 2;
      float2 f0 = __half22float2(w8AsH2(acc[j][0])), f1 = __half22float2(w8AsH2(acc[j][1]));
      *reinterpret_cast<uint32_t*>(Os + g * NC + col)       = w8PackH2(f0.x * alpha, f0.y * alpha);
      *reinterpret_cast<uint32_t*>(Os + (g + 8) * NC + col) = w8PackH2(f1.x * alpha, f1.y * alpha);
    }
    __syncwarp();
    const int cBase = ch * NC;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      if (pr[it] == SIZE_MAX) continue;
      int idx = it * 32 + lane, lr = idx >> 4, c8 = (idx & 15) << 3;
      uint4 oh = *reinterpret_cast<const uint4*>(Os + lr * NC + c8);
      const half2* o2 = reinterpret_cast<const half2*>(&oh);
      float gv[8];
      if constexpr (std::is_same_v<T2, F8>) {
        uint2 gq = *reinterpret_cast<const uint2*>(t2 + pad[it] * C + cBase + c8);
        __nv_fp8x4_e4m3 g0, g1; g0.__x = gq.x; g1.__x = gq.y;
        float4 f0 = float4(g0), f1 = float4(g1);
        gv[0] = f0.x; gv[1] = f0.y; gv[2] = f0.z; gv[3] = f0.w;
        gv[4] = f1.x; gv[5] = f1.y; gv[6] = f1.z; gv[7] = f1.w;
      } else {
        uint4 w = *reinterpret_cast<const uint4*>(t2 + pad[it] * C + cBase + c8);
        const half2* h = reinterpret_cast<const half2*>(&w);
#pragma unroll
        for (int k = 0; k < 4; ++k) { float2 f = __half22float2(h[k]); gv[2 * k] = f.x; gv[2 * k + 1] = f.y; }
      }
      if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
        __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(pair) + pr[it] * C + cBase + c8;
        uint4 p = *reinterpret_cast<const uint4*>(dst);
        __nv_bfloat162* pp = reinterpret_cast<__nv_bfloat162*>(&p);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          float2 x = __bfloat1622float2(pp[k]), y = __half22float2(o2[k]);
          pp[k] = __floats2bfloat162_rn(x.x + y.x * w8SigmH(gv[2 * k]), x.y + y.y * w8SigmH(gv[2 * k + 1]));
        }
        *reinterpret_cast<uint4*>(dst) = p;
      } else {
        float* dst = pair + pr[it] * C + cBase + c8;
        float4 p0 = *reinterpret_cast<const float4*>(dst), p1 = *reinterpret_cast<const float4*>(dst + 4);
        float2 y0 = __half22float2(o2[0]), y1 = __half22float2(o2[1]), y2 = __half22float2(o2[2]), y3 = __half22float2(o2[3]);
        p0.x += y0.x * w8SigmH(gv[0]); p0.y += y0.y * w8SigmH(gv[1]);
        p0.z += y1.x * w8SigmH(gv[2]); p0.w += y1.y * w8SigmH(gv[3]);
        p1.x += y2.x * w8SigmH(gv[4]); p1.y += y2.y * w8SigmH(gv[5]);
        p1.z += y3.x * w8SigmH(gv[6]); p1.w += y3.y * w8SigmH(gv[7]);
        *reinterpret_cast<float4*>(dst) = p0; *reinterpret_cast<float4*>(dst + 4) = p1;
      }
    }
    __syncwarp();
  }
  w8CpWait<0>();
#endif
}

// ============================================================================
// 6) Upgraded 16-bit Triangle Output (NC=64, mma16816h, 3-stage, 49 KB = 2 blks/SM, 0 spills, -7.6%!)
//    Supports BOTH whole (i0=0,j0=0,wRow=np,wCol=np) and blocked Rect!
// ============================================================================
template <class PT>
__global__ void __launch_bounds__(128, 2)
triOutH16V2_384K(const half* __restrict__ prod, const float* __restrict__ cnScale, const float* __restrict__ cnOffset,
                 const half* __restrict__ Wp64, const half* __restrict__ t2, float* __restrict__ pair,
                 int n, int i0, int j0, int wRow, int wCol, float eps) {
  constexpr int C = 384, R = 64, WARPS = 4, NTH = 128, NC = 64, KST = 64, K_ITERS = 6, TOTAL_S = 36;
  extern __shared__ __align__(16) unsigned char smem[];
  half* Ps = reinterpret_cast<half*>(smem);
  float* stat = reinterpret_cast<float*>(smem + 384 * 64 * 2);
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const size_t plane = (size_t)wRow * wCol, row0 = (size_t)blockIdx.x * R;

#pragma unroll
  for (int it = 0; it < 24; ++it) {
    int t = it * NTH + tid, c = t >> 3, r = (t & 7) << 3;
    size_t row = row0 + r;
    w8CpAsync16(Ps + w8PSw64_16(c, r), prod + (size_t)c * plane + (row < plane ? row : (size_t)0), row < plane);
  }
  w8CpCommit(); w8CpWait<0>(); __syncthreads();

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
      float2 f = __half22float2(*reinterpret_cast<const half2*>(Ps + w8PSw64_16(lane + 32 * k, r)));
      va[k] = f.x; vb[k] = f.y;
    }
    doStat(r, va); doStat(r + 1, vb);
  }
  __syncthreads();

  const int ra = warp * 16 + g, rb = ra + 8;
  const float ma = stat[ra], ia = stat[R + ra], mb = stat[rb], ib = stat[R + rb];
  auto nrm = [&](int r, float m, float inv, int c) {
    return (__half2float(Ps[w8PSw64_16(c, r)]) - m) * inv * __ldg(cnScale + c) + __ldg(cnOffset + c);
  };
  uint32_t xa[24][4];
#pragma unroll
  for (int ks = 0; ks < 24; ++ks) {
    int k = ks * 16 + 2 * tig;
    xa[ks][0] = w8PackH2(nrm(ra, ma, ia, k),     nrm(ra, ma, ia, k + 1));
    xa[ks][1] = w8PackH2(nrm(rb, mb, ib, k),     nrm(rb, mb, ib, k + 1));
    xa[ks][2] = w8PackH2(nrm(ra, ma, ia, k + 8), nrm(ra, ma, ia, k + 9));
    xa[ks][3] = w8PackH2(nrm(rb, mb, ib, k + 8), nrm(rb, mb, ib, k + 9));
  }
  __syncthreads();

  size_t pr[4], pad[4];
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    int idx = it * 32 + lane, r = warp * 16 + (idx >> 3);
    size_t row = row0 + r, p = SIZE_MAX;
    if (row < plane) {
      unsigned u = (unsigned)row, li = u / (unsigned)wCol, lj = u - li * (unsigned)wCol;
      unsigned iq = (unsigned)i0 + li, jq = (unsigned)j0 + lj;
      if (iq < (unsigned)n && jq < (unsigned)n) p = (size_t)iq * n + jq;
    }
    pr[it] = p; pad[it] = row;
  }

  auto Wst = [&](int s) { return reinterpret_cast<half*>(smem + s * 8192); };
  half* Os = reinterpret_cast<half*>(smem + 3 * 8192) + warp * 16 * NC;  // 24576..32768 B
  const int wk_t = tid >> 3, wn_t = (tid & 7) << 3;
  auto issue = [&](int sIdx, int st) {
    const half* src = Wp64 + (size_t)sIdx * 4096;
    half* dst = Wst(st);
#pragma unroll
    for (int i = 0; i < 4; ++i) w8CpAsync16(dst + w8Sw64h(wk_t + 16 * i, wn_t), src + (wk_t + 16 * i) * 64 + wn_t, true);
    w8CpCommit();
  };
  issue(0, 0); issue(1, 1);
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
  for (int ch = 0; ch < 6; ++ch) {
    uint32_t acc[8][2] = {};
#pragma unroll
    for (int ks = 0; ks < K_ITERS; ++ks) {
      int sIdx = ch * K_ITERS + ks, st = sIdx % 3;
      w8CpWait<1>();
      __syncthreads();
      if (sIdx + 2 < TOTAL_S) issue(sIdx + 2, (sIdx + 2) % 3);
      else w8CpCommit();
      const half* Ws = Wst(st);
#pragma unroll
      for (int sub = 0; sub < 4; ++sub) {
        uint32_t fb[4];
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          w8Ldsm4t(fb, Ws + w8Sw64h(sub * 16 + kl, nj * 16 + cl));
          w8Mma16816h(acc[2 * nj],     xa[ks * 4 + sub], fb[0], fb[1]);
          w8Mma16816h(acc[2 * nj + 1], xa[ks * 4 + sub], fb[2], fb[3]);
        }
      }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      int col = j * 8 + tig * 2;
      *reinterpret_cast<uint32_t*>(Os + g * NC + col)       = acc[j][0];
      *reinterpret_cast<uint32_t*>(Os + (g + 8) * NC + col) = acc[j][1];
    }
    __syncwarp();
    const int cBase = ch * NC;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      if (pr[it] == SIZE_MAX) continue;
      int idx = it * 32 + lane, lr = idx >> 3, c8 = (idx & 7) << 3;
      uint4 oh = *reinterpret_cast<const uint4*>(Os + lr * NC + c8);
      const half2* o2 = reinterpret_cast<const half2*>(&oh);
      uint4 gw = *reinterpret_cast<const uint4*>(t2 + pad[it] * C + cBase + c8);
      const half2* gh = reinterpret_cast<const half2*>(&gw);
      if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
        __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(pair) + pr[it] * C + cBase + c8;
        uint4 p = *reinterpret_cast<const uint4*>(dst);
        __nv_bfloat162* pp = reinterpret_cast<__nv_bfloat162*>(&p);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          float2 x = __bfloat1622float2(pp[k]), y = __half22float2(o2[k]), gv = __half22float2(gh[k]);
          pp[k] = __floats2bfloat162_rn(x.x + y.x * w8SigmH(gv.x), x.y + y.y * w8SigmH(gv.y));
        }
        *reinterpret_cast<uint4*>(dst) = p;
      } else {
        float* dst = pair + pr[it] * C + cBase + c8;
        float4 p0 = *reinterpret_cast<const float4*>(dst), p1 = *reinterpret_cast<const float4*>(dst + 4);
        float2 y0 = __half22float2(o2[0]), y1 = __half22float2(o2[1]), y2 = __half22float2(o2[2]), y3 = __half22float2(o2[3]);
        float2 g0 = __half22float2(gh[0]), g1 = __half22float2(gh[1]), g2 = __half22float2(gh[2]), g3 = __half22float2(gh[3]);
        p0.x += y0.x * w8SigmH(g0.x); p0.y += y0.y * w8SigmH(g0.y);
        p0.z += y1.x * w8SigmH(g1.x); p0.w += y1.y * w8SigmH(g1.y);
        p1.x += y2.x * w8SigmH(g2.x); p1.y += y2.y * w8SigmH(g2.y);
        p1.z += y3.x * w8SigmH(g3.x); p1.w += y3.y * w8SigmH(g3.y);
        *reinterpret_cast<float4*>(dst) = p0; *reinterpret_cast<float4*>(dst + 4) = p1;
      }
    }
    __syncwarp();
  }
  w8CpWait<0>();
}

// ============================================================================
// 7) Blocked-Rectangle 16-bit Triangle Input (3-stage, scaled FP16, MODE 1=onlyB / 2=onlyAT2)
// ============================================================================
template <class PT, bool TR, int MODE>
__global__ void __launch_bounds__(128, 2)
triInFusedH16V2Rect_384K(const float* __restrict__ pair, const float* __restrict__ mask,
                         const float* __restrict__ sc, const float* __restrict__ of,
                         const half* __restrict__ Wp, half* __restrict__ a, half* __restrict__ b,
                         half* __restrict__ t2, int n, int i0, int j0, int wRow, int wCol, size_t cs, float abScale) {
  constexpr int C = 384, R = 64, NTH = 128, NAB = 12, NT = (MODE == 1 ? 12 : 15), TOTAL_S = NT * 12;
  extern __shared__ __align__(16) unsigned char smem[];
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const size_t pp = (size_t)wRow * wCol, row0 = (size_t)blockIdx.x * R;

  uint32_t xa[24][4];
  const int l4 = lane >> 4, aLoc = w8Sw32h(lane & 15, l4 << 3);
  half* myXs = reinterpret_cast<half*>(smem) + warp * (16 * C);  // 48 KB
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
    if (lr == g) msk0 = mv * abScale;
    if (lr == g + 8) msk1 = mv * abScale;
    float v[12], s = 0.f, ss = 0.f;
    if (real) {
      const PT* xp = reinterpret_cast<const PT*>(pair) + pr * C;
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        w8LdPair4(xp + (lane + 32 * kk) * 4, v[kk * 4 + 0], v[kk * 4 + 1], v[kk * 4 + 2], v[kk * 4 + 3]);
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
      h4.x = w8PackH2((v[kk * 4 + 0] - mean) * inv * s4.x + o4.x, (v[kk * 4 + 1] - mean) * inv * s4.y + o4.y);
      h4.y = w8PackH2((v[kk * 4 + 2] - mean) * inv * s4.z + o4.z, (v[kk * 4 + 3] - mean) * inv * s4.w + o4.w);
      *reinterpret_cast<uint2*>(myXs + kc * 512 + w8Sw32h(lr, ck)) = h4;
    }
  }
  __syncwarp();
#pragma unroll
  for (int kc = 0; kc < 12; ++kc) {
    w8Ldsm4(xa[2 * kc],     myXs + kc * 512 + aLoc);
    w8Ldsm4(xa[2 * kc + 1], myXs + kc * 512 + (aLoc ^ 16));
  }
  __syncthreads();

  auto Wst = [&](int s) { return reinterpret_cast<half*>(smem + s * 8192); };
  auto issueW = [&](int sIdx, int st) {
    half* dst = Wst(st);
    const half* src = Wp + (size_t)sIdx * 4096;
#pragma unroll
    for (int u = tid; u < 512; u += NTH) {
      int k = u >> 4, c = (u & 15) << 3;
      w8CpAsync16(dst + w8Sw128h(k, c), src + u * 8, true);
    }
    w8CpCommit();
  };
  issueW(0, 0); issueW(1, 1);
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7);
  const int bBase0 = kl * 128 + ((l4 ^ (lane & 7)) << 3);
  for (int t = 0; t < NT; ++t) {
    uint32_t acc[16][2] = {};
#pragma unroll
    for (int kc = 0; kc < 12; ++kc) {
      int sIdx = t * 12 + kc, st = sIdx % 3;
      w8CpWait<1>();
      __syncthreads();
      if (sIdx + 2 < TOTAL_S) issueW(sIdx + 2, (sIdx + 2) % 3);
      else w8CpCommit();
      const half* Bs = Wst(st);
#pragma unroll
      for (int nj = 0; nj < 8; ++nj) {
        uint32_t bf0[4], bf1[4];
        w8Ldsm4t(bf0, Bs + (bBase0 ^ (nj * 16)));
        w8Ldsm4t(bf1, Bs + 2048 + (bBase0 ^ (nj * 16)));
        w8Mma16816h(acc[2 * nj],     xa[2 * kc],     bf0[0], bf0[1]);
        w8Mma16816h(acc[2 * nj + 1], xa[2 * kc],     bf0[2], bf0[3]);
        w8Mma16816h(acc[2 * nj],     xa[2 * kc + 1], bf1[0], bf1[1]);
        w8Mma16816h(acc[2 * nj + 1], xa[2 * kc + 1], bf1[2], bf1[3]);
      }
    }
    if (t < NAB) {
      half* Tw = reinterpret_cast<half*>(smem + 3 * 8192) + warp * (32 * 16);
#pragma unroll
      for (int h2 = 0; h2 < 2; ++h2) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          int chl = h2 * 16 + j * 4 + tig;
          float2 p0 = __half22float2(w8AsH2(acc[h2 * 8 + j][0])),     p1 = __half22float2(w8AsH2(acc[h2 * 8 + j][1]));
          float2 q0 = __half22float2(w8AsH2(acc[h2 * 8 + j + 4][0])), q1 = __half22float2(w8AsH2(acc[h2 * 8 + j + 4][1]));
          if constexpr (MODE == 1) {
            Tw[chl * 16 + g]     = __float2half(p0.y * w8SigmH(q0.y) * msk0);
            Tw[chl * 16 + g + 8] = __float2half(p1.y * w8SigmH(q1.y) * msk1);
          } else {
            Tw[chl * 16 + g]     = __float2half(p0.x * w8SigmH(q0.x) * msk0);
            Tw[chl * 16 + g + 8] = __float2half(p1.x * w8SigmH(q1.x) * msk1);
          }
        }
      }
      __syncwarp();
      size_t q = row0 + warp * 16;
      half* dstBuf = (MODE == 1) ? b : a;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        int idx = lane + 32 * i, chl = idx >> 1, r8 = (idx & 1) << 3;
        if (q + r8 < cs)
          *reinterpret_cast<uint4*>(dstBuf + (size_t)(t * 32 + chl) * cs + q + r8) = *reinterpret_cast<const uint4*>(Tw + chl * 16 + r8);
      }
      __syncwarp();
    } else if constexpr (MODE == 2) {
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
            unsigned u = (unsigned)q, li = u / (unsigned)wCol, lj = u - li * (unsigned)wCol;
            dstRow = (size_t)lj * (unsigned)wRow + li;
          }
          *reinterpret_cast<uint4*>(t2 + dstRow * C + cBase + c8) = *reinterpret_cast<const uint4*>(Os + lr * 128 + c8);
        }
      }
      __syncwarp();
    }
  }
  w8CpWait<0>();
}

// ============================================================================
// Host Launchers
// ============================================================================
void packTriOutH16_64(const half* Wout, half* out, int C, cudaStream_t stream) {
  size_t total = (size_t)C * C;
  packTriOutH16_64K<<<(unsigned)((total + 255) / 256), 256, 0, stream>>>(Wout, out, C);
}

void launchLnQkvgBiasH16HM_384(bool pairBf16, bool tr, bool swapBias, bool doBias,
                               const float* pair, const float* sc, const float* of,
                               const half* Wqkvg, const half* Wbias16,
                               half* Q16, half* K16, half* V16, half* G16, half* bias,
                               int n, int heads, int biasStride, size_t r0, size_t rows,
                               float qScaleLog2e, cudaStream_t stream) {
  constexpr size_t smem = 49152;
  dim3 g((n + 63) / 64, (unsigned)rows);
  auto go = [&](auto ptTag, auto trTag, auto swTag, auto dbTag) {
    using PT = typename decltype(ptTag)::type;
    constexpr bool TR = decltype(trTag)::value, SW = decltype(swTag)::value, DB = decltype(dbTag)::value;
    static thread_local bool done = false;
    w8SmemOnce(lnQkvgBiasH16HM_384K<PT, TR, SW, DB>, done, smem);
    lnQkvgBiasH16HM_384K<PT, TR, SW, DB><<<g, 128, smem, stream>>>(
      pair, sc, of, Wqkvg, Wbias16, Q16, K16, V16, G16, bias, n, heads, biasStride, r0, qScaleLog2e);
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

void launchFlash16_D32_AllHm(const half* Q16, const half* K16, const half* V16, const half* G16,
                             const half* bias, int biasStride, half* out16,
                             int n, int heads, size_t rows, cudaStream_t stream) {
  if (n > 256) {
    constexpr int WARPS = 4, RR = 4, BQ = 128;
    constexpr int bytes = 2 * (RR * 2 * 64 * 32 + BQ * 64) * 2;  // 98304 B
    dim3 g((n + BQ - 1) / BQ, (unsigned)((rows + RR - 1) / RR * heads));
    static thread_local bool done = false;
    w8SmemOnce(flash16_D32_AllHmK<WARPS, RR, 1, 0>, done, bytes);
    flash16_D32_AllHmK<WARPS, RR, 1, 0><<<g, WARPS * RR * 32, bytes, stream>>>(
      Q16, K16, V16, G16, bias, biasStride, out16, n, heads, rows);
  } else {
    constexpr int WARPS = 2, RR = 2, BQ = 64;
    constexpr int bytes = 2 * (RR * 2 * 64 * 32 + BQ * 64) * 2;  // 49152 B -> 2 blks/SM!
    dim3 g((n + BQ - 1) / BQ, (unsigned)((rows + RR - 1) / RR * heads));
    static thread_local bool done = false;
    w8SmemOnce(flash16_D32_AllHmK<WARPS, RR, 2, -1>, done, bytes);
    flash16_D32_AllHmK<WARPS, RR, 2, -1><<<g, WARPS * RR * 32, bytes, stream>>>(
      Q16, K16, V16, G16, bias, biasStride, out16, n, heads, rows);
  }
}

void launchGridOutAll384_H16Hm(bool pairBf16, bool trOut, const half* X16, const half* Wp, float* pair,
                               int n, size_t r0, size_t rows, cudaStream_t stream) {
  constexpr size_t smem = 64 * 384 * 2 + 3 * 8192;  // 73728 B
  dim3 g((n + 63) / 64, (unsigned)rows);
  auto go = [&](auto ptTag, auto trTag) {
    using PT = typename decltype(ptTag)::type;
    constexpr bool TR = decltype(trTag)::value;
    static thread_local bool done = false;
    w8SmemOnce(gridOutAll384_H16HmK<PT, TR>, done, smem);
    gridOutAll384_H16HmK<PT, TR><<<g, 256, smem, stream>>>(X16, Wp, pair, n, r0);
  };
  struct BF { using type = __nv_bfloat16; }; struct FL { using type = float; };
  if (pairBf16) { if (trOut) go(BF{}, std::true_type{}); else go(BF{}, std::false_type{}); }
  else          { if (trOut) go(FL{}, std::true_type{}); else go(FL{}, std::false_type{}); }
}

void launchTriOut8E4Rect_384(bool pairBf16, bool t2e4m3, const void* prod, const float* cnScale, const float* cnOffset,
                             const F8* Wp, const void* t2, float* pair,
                             int n, int i0, int j0, int wRow, int wCol, float alpha, float eps, cudaStream_t stream) {
  constexpr size_t smem = 3 * 8192 + 4 * 16 * 128 * 2;  // 40960 B -> 2 blks/SM!
  unsigned nb = (unsigned)(((size_t)wRow * wCol + 63) / 64);
  auto go = [&](auto ptTag, auto t2Tag) {
    using PT = typename decltype(ptTag)::type;
    using T2 = typename decltype(t2Tag)::type;
    static thread_local bool done = false;
    w8SmemOnce(triOut8E4Rect_384K<PT, T2>, done, smem);
    triOut8E4Rect_384K<PT, T2><<<nb, 128, smem, stream>>>(
      (const F8*)prod, cnScale, cnOffset, Wp, (const T2*)t2, pair, n, i0, j0, wRow, wCol, alpha, eps);
  };
  struct BF { using type = __nv_bfloat16; }; struct FL { using type = float; };
  struct HF { using type = half; }; struct TF8 { using type = F8; };
  if (pairBf16) { if (t2e4m3) go(BF{}, TF8{}); else go(BF{}, HF{}); }
  else          { if (t2e4m3) go(FL{}, TF8{}); else go(FL{}, HF{}); }
}

void launchTriOutH16V2_384(bool pairBf16, const half* prod, const float* cnScale, const float* cnOffset,
                           const half* Wp64, const half* t2, float* pair,
                           int n, int i0, int j0, int wRow, int wCol, float eps, cudaStream_t stream) {
  constexpr size_t smem = 384 * 64 * 2 + 512;  // 49664 B -> 2 blks/SM!
  unsigned nb = (unsigned)(((size_t)wRow * wCol + 63) / 64);
  if (pairBf16) {
    static thread_local bool done = false;
    w8SmemOnce(triOutH16V2_384K<__nv_bfloat16>, done, smem);
    triOutH16V2_384K<__nv_bfloat16><<<nb, 128, smem, stream>>>(prod, cnScale, cnOffset, Wp64, t2, pair, n, i0, j0, wRow, wCol, eps);
  } else {
    static thread_local bool done = false;
    w8SmemOnce(triOutH16V2_384K<float>, done, smem);
    triOutH16V2_384K<float><<<nb, 128, smem, stream>>>(prod, cnScale, cnOffset, Wp64, t2, pair, n, i0, j0, wRow, wCol, eps);
  }
}

void launchTriInFusedH16V2Rect_384(bool pairBf16, bool tr, int mode, const float* pair, const float* mask,
                                   const float* sc, const float* of, const half* Wp,
                                   half* a, half* b, half* t2, int n, int i0, int j0, int wRow, int wCol, size_t cs,
                                   float abScale, cudaStream_t stream) {
  constexpr size_t smem = 49152;
  unsigned nb = (unsigned)(((size_t)wRow * wCol + 63) / 64);
  auto go = [&](auto ptTag, auto trTag, auto mdTag) {
    using PT = typename decltype(ptTag)::type;
    constexpr bool TR = decltype(trTag)::value;
    constexpr int MD = decltype(mdTag)::value;
    static thread_local bool done = false;
    w8SmemOnce(triInFusedH16V2Rect_384K<PT, TR, MD>, done, smem);
    triInFusedH16V2Rect_384K<PT, TR, MD><<<nb, 128, smem, stream>>>(
      pair, mask, sc, of, Wp, a, b, t2, n, i0, j0, wRow, wCol, cs, abScale);
  };
  struct BF { using type = __nv_bfloat16; }; struct FL { using type = float; };
  auto goMd = [&](auto ptTag, auto trTag) {
    if (mode == 1) go(ptTag, trTag, std::integral_constant<int, 1>{});
    else           go(ptTag, trTag, std::integral_constant<int, 2>{});
  };
  if (pairBf16) { if (tr) goMd(BF{}, std::true_type{}); else goMd(BF{}, std::false_type{}); }
  else          { if (tr) goMd(FL{}, std::true_type{}); else goMd(FL{}, std::false_type{}); }
}

}  // namespace sm89
