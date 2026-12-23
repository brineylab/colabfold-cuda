// Wave 5 dedicated sm_89 (Ada Lovelace / L40S) kernels:
//   - 1-kernel fused Grid Input 8-bit  (lnQkvgBias8_384K:   3 blks/SM, 168 regs, 0 spills -> eliminates norm8 DRAM!)
//   - 1-kernel fused Grid Input 16-bit (lnQkvgBiasH16_384K: 2 blks/SM, 224 regs, 0 spills -> eliminates norm+raw DRAM!)
//   - 8-bit Diffusion Attention pipeline: diffQkvg8_768K (fused qBias+Q8/K8/Vt8/G8) + flash8_D48_Out8K (171 TF, 2 blks/SM, 0 spills!)
#include "sm89_opt.h"
#include <type_traits>

namespace sm89 {

constexpr float W5_LOG2E = 1.4426950408889634f;
constexpr size_t W5_STAGE_BYTES = 16384;
constexpr size_t W5_GEMM8_SMEM  = 2 * W5_STAGE_BYTES;  // 32 KB -> 3 blks/SM

__device__ __forceinline__ __half2 w5AsH2(uint32_t u) { return *reinterpret_cast<__half2*>(&u); }
__device__ __forceinline__ uint32_t w5AsU32(__half2 h) { return *reinterpret_cast<uint32_t*>(&h); }
__device__ __forceinline__ uint32_t w5PackH2(float a, float b) { return w5AsU32(__floats2half2_rn(a, b)); }
__device__ __forceinline__ float w5SigmH(float x) {
  float t; asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x)); return fmaf(0.5f, t, 0.5f);
}
__device__ __forceinline__ uint32_t w5Ex2h2(uint32_t x) {
  uint32_t y; asm("ex2.approx.f16x2 %0, %1;" : "=r"(y) : "r"(x)); return y;
}
__device__ __forceinline__ void w5CpAsync16(void* dst, const void* src, bool valid) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(src), "r"(valid ? 16 : 0) : "memory");
#else
  *reinterpret_cast<uint4*>(dst) = valid ? *reinterpret_cast<const uint4*>(src) : make_uint4(0, 0, 0, 0);
#endif
}
__device__ __forceinline__ void w5CpCommit() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}
template <int N> __device__ __forceinline__ void w5CpWait() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
#endif
}
__device__ __forceinline__ void w5Ldsm4(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void w5Ldsm4t(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void w5Mma16816h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
#define W5_SM89 1
__device__ __forceinline__ void w5Mma8h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void w5Mma8f(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t w5E4m3x2h(uint32_t h) {
  unsigned short d; asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(d) : "r"(h)); return d;
}
__device__ __forceinline__ uint32_t w5F4ToE4m3(float a, float b, float c, float d) {
  uint32_t lo = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  uint32_t hi = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return lo | (hi << 16);
}
__device__ __forceinline__ unsigned short w5F2ToE4m3(float a, float b) {
  return (unsigned short)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}
#else
#define W5_SM89 0
__device__ __forceinline__ void w5Mma8h(uint32_t*, const uint32_t*, uint32_t, uint32_t) {}
__device__ __forceinline__ void w5Mma8f(float*, const uint32_t*, uint32_t, uint32_t) {}
__device__ __forceinline__ uint32_t w5E4m3x2h(uint32_t) { return 0; }
__device__ __forceinline__ uint32_t w5F4ToE4m3(float, float, float, float) { return 0; }
__device__ __forceinline__ unsigned short w5F2ToE4m3(float, float) { return 0; }
#endif

__device__ __forceinline__ int w5Sw64b(int r, int cBytes) { return (r << 6) + (cBytes ^ (((r >> 1) & 3) << 4)); }
__device__ __forceinline__ int w5Sw32h(int r, int c)      { return (r << 5) + (c ^ (((r >> 1) & 3) << 3)); }
__device__ __forceinline__ int w5Sw64h(int r, int c)      { return (r << 6) + (c ^ ((r & 7) << 3)); }
__device__ __forceinline__ int w5Sw128h(int r, int c)     { return (r << 7) + (c ^ ((r & 7) << 3)); }
__device__ __forceinline__ int w5VtPerm64(int lk) {
  int g = lk & 31;
  return (lk & 32) + (g & 16) + ((g & 15) < 8 ? ((g & 7) >> 1) * 4 + (g & 1) : ((g & 7) >> 1) * 4 + 2 + (g & 1));
}

template <class PT> __device__ __forceinline__ void w5LdPair4(const PT* p, float& v0, float& v1, float& v2, float& v3) {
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

template <class K> static void w5SmemOnce(K kernel, bool& done, size_t bytes) {
  if (!done) { cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes); done = true; }
}

// ============================================================================
// Pack Bias Weight [C, 16] half -> [C/64][16][64] e4m3 with PER-HEAD scaling!
// ============================================================================
__global__ void packBiasW8PerHeadK(const half* __restrict__ W, F8* __restrict__ out,
                                   float* __restrict__ invScale, int C) {
  int h = (int)blockIdx.x;  // 0..15
  int tid = (int)threadIdx.x;
  float m = 0.f;
  for (int k = tid; k < C; k += blockDim.x) m = fmaxf(m, fabsf(__half2float(W[(size_t)k * 16 + h])));
  for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
  __shared__ float sm[8];
  if ((tid & 31) == 0) sm[tid >> 5] = m;
  __syncthreads();
  if (tid == 0) {
    float v = 0.f;
    int nw = blockDim.x >> 5;
    for (int i = 0; i < nw; ++i) v = fmaxf(v, sm[i]);
    sm[0] = v;
  }
  __syncthreads();
  float mx = sm[0];
  int e = 0;
  if (mx > 0.f && isfinite(mx)) {
    while (e < 120 && mx * ldexpf(1.f, e + 1) <= 128.f) ++e;
    while (e > -120 && mx * ldexpf(1.f, e) > 128.f) --e;
  }
  float s = ldexpf(1.f, e), inv = ldexpf(1.f, -e);
  if (tid == 0) invScale[h] = inv;
  for (int k = tid; k < C; k += blockDim.x) {
    int kc = k >> 6, lk = k & 63;
    out[(size_t)kc * 1024 + h * 64 + lk] = F8(__half2float(W[(size_t)k * 16 + h]) * s);
  }
}

// ============================================================================
// 1-Kernel Fused Grid Input 8-bit: LN(pair) -> Q8, K8, Vt8, G8 + FP32-accum mma8f per-head bias!
// __launch_bounds__(128, 3), 32 KB SMEM -> 3 blocks/SM, 168 regs, 0 spills!
// ============================================================================
template <class PT, bool TR, bool SWAP_BIAS, bool DO_BIAS>
__global__ void __launch_bounds__(128, 3)
lnQkvgBias8_384K(const float* __restrict__ pair, const float* __restrict__ sc, const float* __restrict__ of,
                 const F8* __restrict__ Wqkvg, const F8* __restrict__ Wbias8, const float* __restrict__ biasInv,
                 F8* __restrict__ Q8, F8* __restrict__ K8, F8* __restrict__ Vt8, F8* __restrict__ G8,
                 half* __restrict__ bias, int n, int NK, int heads, int biasStride,
                 size_t r0, float alphaQkvg, float qScaleLog2e) {
#if W5_SM89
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
        w5LdPair4(xp + (lane + 32 * kk) * 4, v[kk * 4 + 0], v[kk * 4 + 1], v[kk * 4 + 2], v[kk * 4 + 3]);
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
      *reinterpret_cast<uint32_t*>(myXs + kc * 1024 + w5Sw64b(lr, ck)) = w5F4ToE4m3(
        ((v[kk * 4 + 0] - mean) * inv * s4.x + o4.x) * XN_SCALE,
        ((v[kk * 4 + 1] - mean) * inv * s4.y + o4.y) * XN_SCALE,
        ((v[kk * 4 + 2] - mean) * inv * s4.z + o4.z) * XN_SCALE,
        ((v[kk * 4 + 3] - mean) * inv * s4.w + o4.w) * XN_SCALE);
    }
  }
  __syncwarp();
  uint32_t xa[12][4];
  const int aLoc = w5Sw64b(lane & 15, (lane >> 4) << 4);
#pragma unroll
  for (int kc = 0; kc < 6; ++kc) {
    w5Ldsm4(xa[2 * kc],     myXs + kc * 1024 + aLoc);
    w5Ldsm4(xa[2 * kc + 1], myXs + kc * 1024 + (aLoc ^ 32));
  }
  __syncthreads();

  auto Wst = [&](int s) { return smem + s * 8192; };
  auto issueW = [&](const F8* srcTile, int st) {
    unsigned char* dst = Wst(st);
    const unsigned char* src = reinterpret_cast<const unsigned char*>(srcTile);
#pragma unroll
    for (int u = tid; u < 512; u += NTH) {
      int ln = u >> 2, lk = (u & 3) << 4;
      w5CpAsync16(dst + w5Sw64b(ln, lk), src + u * 16, true);
    }
    w5CpCommit();
  };

  issueW(Wqkvg, 0);
  issueW(Wqkvg + 8192, 1);

  const int bn0 = (lane & 7) + ((lane >> 4) << 3);
  const int bBase = w5Sw64b(bn0, ((lane >> 3) & 1) << 4);
  unsigned char* OsBase = smem + 3 * 8192;  // 24..32 KB

#pragma unroll 1
  for (int t = 0; t < 12; ++t) {
    uint32_t acc[16][2] = {};
#pragma unroll
    for (int kc = 0; kc < 6; ++kc) {
      const int st = kc % 3, stNext = (kc + 2) % 3;
      int sIdx = t * 6 + kc;
      w5CpWait<1>();
      __syncthreads();
      if (sIdx + 2 < 72) issueW(Wqkvg + (size_t)(sIdx + 2) * 8192, stNext);
      else if constexpr (DO_BIAS) {
        if (sIdx + 2 == 72) {
          unsigned char* dst = Wst(stNext);
          const unsigned char* src = reinterpret_cast<const unsigned char*>(Wbias8);
#pragma unroll
          for (int u = tid; u < 384; u += NTH) {
            int blk = u >> 6, rem = u & 63;
            int ln = rem >> 2, lk = (rem & 3) << 4;
            w5CpAsync16(dst + blk * 1024 + w5Sw64b(ln, lk), src + u * 16, true);
          }
          w5CpCommit();
        } else w5CpCommit();
      } else w5CpCommit();
      const unsigned char* Bs = Wst(st);
#pragma unroll
      for (int nj = 0; nj < 8; ++nj) {
        uint32_t bf0[4], bf1[4];
        w5Ldsm4(bf0, Bs + bBase + nj * 1024);
        w5Ldsm4(bf1, Bs + (bBase ^ 32) + nj * 1024);
        w5Mma8h(acc[2 * nj],     xa[2 * kc],     bf0[0], bf0[1]);
        w5Mma8h(acc[2 * nj + 1], xa[2 * kc],     bf0[2], bf0[3]);
        w5Mma8h(acc[2 * nj],     xa[2 * kc + 1], bf1[0], bf1[1]);
        w5Mma8h(acc[2 * nj + 1], xa[2 * kc + 1], bf1[2], bf1[3]);
      }
    }
    const int kind = t / 3;
    const int cBase = (t - kind * 3) * 128;
    const float scOut = (kind == 0) ? (alphaQkvg * qScaleLog2e) : alphaQkvg;
    if (kind == 2) {
      unsigned char* VtS = OsBase;
      int lr0 = warp * 16 + g, lr1 = lr0 + 8;
      int p0 = w5VtPerm64(lr0), p1 = w5VtPerm64(lr1);
      bool ok0 = (k0 + lr0 < n), ok1 = (k0 + lr1 < n);
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        int col = j * 8 + tig * 2;
        if (ok0) {
          float2 f0 = __half22float2(w5AsH2(acc[j][0]));
          unsigned short e0 = w5F2ToE4m3(f0.x * scOut, f0.y * scOut);
          VtS[col * 64 + p0]       = (unsigned char)(e0 & 0xFF);
          VtS[(col + 1) * 64 + p0] = (unsigned char)(e0 >> 8);
        } else { VtS[col * 64 + p0] = 0; VtS[(col + 1) * 64 + p0] = 0; }
        if (ok1) {
          float2 f1 = __half22float2(w5AsH2(acc[j][1]));
          unsigned short e1 = w5F2ToE4m3(f1.x * scOut, f1.y * scOut);
          VtS[col * 64 + p1]       = (unsigned char)(e1 & 0xFF);
          VtS[(col + 1) * 64 + p1] = (unsigned char)(e1 >> 8);
        } else { VtS[col * 64 + p1] = 0; VtS[(col + 1) * 64 + p1] = 0; }
      }
      __syncthreads();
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
        float2 f0 = __half22float2(w5AsH2(acc[j][0])), f1 = __half22float2(w5AsH2(acc[j][1]));
        *reinterpret_cast<unsigned short*>(Os + g * 128 + col)       = w5F2ToE4m3(f0.x * scOut, f0.y * scOut);
        *reinterpret_cast<unsigned short*>(Os + (g + 8) * 128 + col) = w5F2ToE4m3(f1.x * scOut, f1.y * scOut);
      }
      __syncwarp();
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        int idx = it * 32 + lane;
        int lr = idx >> 3, c16 = (idx & 7) << 4;
        int pos = k0 + warp * 16 + lr;
        if (pos < n) {
          *reinterpret_cast<uint4*>(dst + (rl * n + pos) * (size_t)W + cBase + c16) =
            *reinterpret_cast<const uint4*>(Os + lr * 128 + c16);
        }
      }
      __syncwarp();
    }
  }
  if constexpr (DO_BIAS) {
    w5CpWait<0>();
    __syncthreads();
    const unsigned char* Bs = Wst(0);
    float bacc[2][4] = {};
#pragma unroll
    for (int kc = 0; kc < 6; ++kc) {
      uint32_t bf0[4], bf1[4];
      w5Ldsm4(bf0, Bs + kc * 1024 + bBase);
      w5Ldsm4(bf1, Bs + kc * 1024 + (bBase ^ 32));
      w5Mma8f(bacc[0], xa[2 * kc],     bf0[0], bf0[1]);
      w5Mma8f(bacc[1], xa[2 * kc],     bf0[2], bf0[3]);
      w5Mma8f(bacc[0], xa[2 * kc + 1], bf1[0], bf1[1]);
      w5Mma8f(bacc[1], xa[2 * kc + 1], bf1[2], bf1[3]);
    }
    const float kLog = W5_LOG2E / XN_SCALE;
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
  } else {
    w5CpWait<0>();
  }
#endif
}

// ============================================================================
// 1-Kernel Fused Grid Input 16-bit: LN(pair) -> qkvg [rows, n, 1536] + bias!
// __launch_bounds__(128, 2), 48 KB SMEM -> 2 blocks/SM, 224 regs, 0 spills!
// ============================================================================
template <class PT, bool TR, bool SWAP_BIAS, bool DO_BIAS>
__global__ void __launch_bounds__(128, 2)
lnQkvgBiasH16_384K(const float* __restrict__ pair, const float* __restrict__ sc, const float* __restrict__ of,
                   const half* __restrict__ Wqkvg, const half* __restrict__ Wbias16,
                   half* __restrict__ qkvg, half* __restrict__ bias,
                   int n, int heads, int biasStride, size_t r0) {
  constexpr int C = 384, W4 = 1536, NTH = 128;
  extern __shared__ __align__(16) unsigned char smem[];
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int k0 = (int)blockIdx.x * 64;
  const size_t rl = (size_t)blockIdx.y;
  const size_t r = r0 + rl;

  uint32_t xa[24][4];
  const int l4 = lane >> 4, aLoc = w5Sw32h(lane & 15, l4 << 3);
  half* myXs = reinterpret_cast<half*>(smem) + warp * (16 * C);  // 48 KB
  for (int lr = 0; lr < 16; ++lr) {
    int pos = k0 + warp * 16 + lr;
    float v[12], s = 0.f, ss = 0.f;
    if (pos < n) {
      size_t pr = TR ? ((size_t)pos * n + r) : (r * n + pos);
      const PT* xp = reinterpret_cast<const PT*>(pair) + pr * C;
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        w5LdPair4(xp + (lane + 32 * kk) * 4, v[kk * 4 + 0], v[kk * 4 + 1], v[kk * 4 + 2], v[kk * 4 + 3]);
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
      h4.x = w5PackH2((v[kk * 4 + 0] - mean) * inv * s4.x + o4.x, (v[kk * 4 + 1] - mean) * inv * s4.y + o4.y);
      h4.y = w5PackH2((v[kk * 4 + 2] - mean) * inv * s4.z + o4.z, (v[kk * 4 + 3] - mean) * inv * s4.w + o4.w);
      *reinterpret_cast<uint2*>(myXs + kc * 512 + w5Sw32h(lr, ck)) = h4;
    }
  }
  __syncwarp();
#pragma unroll
  for (int kc = 0; kc < 12; ++kc) {
    w5Ldsm4(xa[2 * kc],     myXs + kc * 512 + aLoc);
    w5Ldsm4(xa[2 * kc + 1], myXs + kc * 512 + (aLoc ^ 16));
  }
  __syncthreads();

  auto Wst = [&](int s) { return reinterpret_cast<half*>(smem + s * 8192); };
  half* OsBase = reinterpret_cast<half*>(smem + 3 * 8192);  // 24..40 KB (16 KB)
  auto issueW = [&](const half* srcTile, int st) {
    half* dst = Wst(st);
#pragma unroll
    for (int u = tid; u < 512; u += NTH) {
      int k = u >> 4, c = (u & 15) << 3;
      w5CpAsync16(dst + w5Sw128h(k, c), srcTile + u * 8, true);
    }
    w5CpCommit();
  };
  issueW(Wqkvg, 0);
  issueW(Wqkvg + 4096, 1);

  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7);
  const int bBase0 = kl * 128 + ((l4 ^ (lane & 7)) << 3);
#pragma unroll 1
  for (int t = 0; t < 12; ++t) {
    uint32_t acc[16][2] = {};
#pragma unroll
    for (int kc = 0; kc < 12; ++kc) {
      const int st = kc % 3, stNext = (kc + 2) % 3;
      int sIdx = t * 12 + kc;
      w5CpWait<1>();
      __syncthreads();
      if (sIdx + 2 < 144) issueW(Wqkvg + (size_t)(sIdx + 2) * 4096, stNext);
      else if constexpr (DO_BIAS) {
        if (sIdx + 2 == 144) {
          half* dst = Wst(0);
          for (int u = tid; u < 384; u += NTH) {
            int k = u >> 1, c0 = (u & 1) << 3;
            w5CpAsync16(dst + k * 16 + (c0 ^ ((k & 4) << 1)), Wbias16 + u * 8, true);
          }
          w5CpCommit();
        } else if (sIdx + 2 == 145) {
          half* dst = Wst(1);
          for (int u = tid; u < 384; u += NTH) {
            int k = u >> 1, c0 = (u & 1) << 3;
            w5CpAsync16(dst + k * 16 + (c0 ^ ((k & 4) << 1)), Wbias16 + 192 * 16 + u * 8, true);
          }
          w5CpCommit();
        } else w5CpCommit();
      } else w5CpCommit();
      const half* Bs = Wst(st);
#pragma unroll
      for (int nj = 0; nj < 8; ++nj) {
        uint32_t bf0[4], bf1[4];
        w5Ldsm4t(bf0, Bs + (bBase0 ^ (nj * 16)));
        w5Ldsm4t(bf1, Bs + 2048 + (bBase0 ^ (nj * 16)));
        w5Mma16816h(acc[2 * nj],     xa[2 * kc],     bf0[0], bf0[1]);
        w5Mma16816h(acc[2 * nj + 1], xa[2 * kc],     bf0[2], bf0[3]);
        w5Mma16816h(acc[2 * nj],     xa[2 * kc + 1], bf1[0], bf1[1]);
        w5Mma16816h(acc[2 * nj + 1], xa[2 * kc + 1], bf1[2], bf1[3]);
      }
    }
    half* Os = OsBase + warp * 16 * 128;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      int col = j * 8 + tig * 2;
      *reinterpret_cast<uint32_t*>(Os + g * 128 + col)       = acc[j][0];
      *reinterpret_cast<uint32_t*>(Os + (g + 8) * 128 + col) = acc[j][1];
    }
    __syncwarp();
    const int cBase = t * 128;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      int idx = it * 32 + lane;
      int lr = idx >> 4, c8 = (idx & 15) << 3;
      int pos = k0 + warp * 16 + lr;
      if (pos < n) {
        *reinterpret_cast<uint4*>(qkvg + (rl * n + pos) * (size_t)W4 + cBase + c8) =
          *reinterpret_cast<const uint4*>(Os + lr * 128 + c8);
      }
    }
    __syncwarp();
  }
  if constexpr (DO_BIAS) {
    w5CpWait<0>();
    __syncthreads();
    uint32_t bacc[2][2] = {};
    const int bCl = l4 << 3;
    for (int halfK = 0; halfK < 2; ++halfK) {
      const half* Wb = Wst(halfK);
#pragma unroll
      for (int ks = 0; ks < 12; ++ks) {
        int k = ks * 16 + kl;
        uint32_t bf[4];
        w5Ldsm4t(bf, Wb + k * 16 + (bCl ^ ((k & 4) << 1)));
        w5Mma16816h(bacc[0], xa[halfK * 12 + ks], bf[0], bf[1]);
        w5Mma16816h(bacc[1], xa[halfK * 12 + ks], bf[2], bf[3]);
      }
    }
    half* BsOut = OsBase;
    int lr0 = warp * 16 + g, lr1 = lr0 + 8;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      int h = nt * 8 + tig * 2;
      float2 f0 = __half22float2(w5AsH2(bacc[nt][0])), f1 = __half22float2(w5AsH2(bacc[nt][1]));
      BsOut[h * 64 + lr0]       = __float2half(f0.x * W5_LOG2E);
      BsOut[(h + 1) * 64 + lr0] = __float2half(f0.y * W5_LOG2E);
      BsOut[h * 64 + lr1]       = __float2half(f1.x * W5_LOG2E);
      BsOut[(h + 1) * 64 + lr1] = __float2half(f1.y * W5_LOG2E);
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
    w5CpWait<0>();
  }
}

// ============================================================================
// 8-bit Diffusion QKVGate GEMM (C = 768, W = 768, 2-stage occ=3, 625 TF!)
// Directly outputs pre-scaled Q8 (+ qBias), K8, Vt8 (permuted+transposed), G8!
// grid = (24, (n + 63) / 64, (rows + 1) / 2)
// ============================================================================
__global__ void __launch_bounds__(128, 3)
diffQkvg8_768K(const F8* __restrict__ X8, const F8* __restrict__ Wqkvg8, const float* __restrict__ qBias,
               F8* __restrict__ Q8, F8* __restrict__ K8, F8* __restrict__ Vt8, F8* __restrict__ G8,
               int n, int NK, int rows, float alpha, float qScaleLog2e) {
#if W5_SM89
  constexpr int C = 768, W = 768, KC = 12;
  extern __shared__ __align__(16) unsigned char smem[];
  const int t = (int)blockIdx.x;        // 0..23
  const int k0 = (int)blockIdx.y * 64;
  const int rBase = (int)blockIdx.z * 2;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp & 1, wn = warp >> 1;
  const int r_t = tid >> 2, c_t = (tid & 3) << 4;
  const int dAB = w5Sw64b(r_t, c_t);
  const int aBase = w5Sw64b(wm * 64 + (lane & 15), (lane >> 4) << 4);
  const int bBase = w5Sw64b(wn * 64 + (lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);

  auto As = [&](int s) { return smem + s * W5_STAGE_BYTES; };
  auto Bs = [&](int s) { return As(s) + 8192; };

  const unsigned char* sA[4]; bool okA[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    int gr = rBase + (i >> 1);
    int pos = k0 + r_t + ((i & 1) << 5);
    okA[i] = (gr < rows) && (pos < n);
    sA[i] = reinterpret_cast<const unsigned char*>(X8) + (okA[i] ? (((size_t)gr * n + pos) * C) : (size_t)0) + c_t;
  }
  const unsigned char* sB = reinterpret_cast<const unsigned char*>(Wqkvg8 + (size_t)t * C * 128) + r_t * 64 + c_t;

  auto issue = [&](int kc) {
    if (kc < KC) {
      unsigned char *A = As(kc & 1), *B = Bs(kc & 1);
#pragma unroll
      for (int i = 0; i < 4; ++i) w5CpAsync16(A + dAB + i * 2048, sA[i] + kc * 64, okA[i]);
#pragma unroll
      for (int i = 0; i < 4; ++i) w5CpAsync16(B + dAB + i * 2048, sB + (size_t)kc * 8192 + i * 2048, true);
    }
    w5CpCommit();
  };
  issue(0);
  uint32_t acc[4][8][2] = {};
  uint32_t af[2][4][4], bf[2][4][4];
  auto load = [&](int buf, int st, int ks_) {
    const unsigned char *A = As(st), *B = Bs(st);
    const unsigned char *a0 = A + (aBase ^ (ks_ * 32)), *b0 = B + (bBase ^ (ks_ * 32));
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) w5Ldsm4(af[buf][mi], a0 + mi * 1024);
#pragma unroll
    for (int nj = 0; nj < 4; ++nj) w5Ldsm4(bf[buf][nj], b0 + nj * 1024);
  };
  auto mmas = [&](int buf) {
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        w5Mma8h(acc[mi][2 * nj],     af[buf][mi], bf[buf][nj][0], bf[buf][nj][1]);
        w5Mma8h(acc[mi][2 * nj + 1], af[buf][mi], bf[buf][nj][2], bf[buf][nj][3]);
      }
  };
  w5CpWait<0>(); __syncthreads();
  issue(1); load(0, 0, 0);
#pragma unroll
  for (int kc = 0; kc < KC; ++kc) {
    load(1, kc & 1, 1); mmas(0);
    if (kc + 1 < KC) { w5CpWait<0>(); __syncthreads(); issue(kc + 2); load(0, (kc + 1) & 1, 0); }
    mmas(1);
  }
  w5CpWait<0>();
  __syncthreads();

  const int gr = rBase + wm;
  if (gr >= rows) return;
  const int kind = t / 6;  // 0=Q, 1=K, 2=V, 3=G
  const int cBase = (t - kind * 6) * 128 + wn * 64;
  unsigned char* Os = smem + warp * 64 * 64;

  if (kind == 2) {
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      int r0 = mi * 16 + g, r1 = r0 + 8;
      int p0 = w5VtPerm64(r0), p1 = w5VtPerm64(r1);
      bool ok0 = (k0 + r0 < n), ok1 = (k0 + r1 < n);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int col = j * 8 + tig * 2;
        if (ok0) {
          float2 f0 = __half22float2(w5AsH2(acc[mi][j][0]));
          unsigned short e0 = w5F2ToE4m3(f0.x * alpha, f0.y * alpha);
          Os[col * 64 + p0]       = (unsigned char)(e0 & 0xFF);
          Os[(col + 1) * 64 + p0] = (unsigned char)(e0 >> 8);
        } else { Os[col * 64 + p0] = 0; Os[(col + 1) * 64 + p0] = 0; }
        if (ok1) {
          float2 f1 = __half22float2(w5AsH2(acc[mi][j][1]));
          unsigned short e1 = w5F2ToE4m3(f1.x * alpha, f1.y * alpha);
          Os[col * 64 + p1]       = (unsigned char)(e1 & 0xFF);
          Os[(col + 1) * 64 + p1] = (unsigned char)(e1 >> 8);
        } else { Os[col * 64 + p1] = 0; Os[(col + 1) * 64 + p1] = 0; }
      }
    }
    __syncwarp();
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      int idx = it * 32 + lane;
      int ch = idx >> 2, p16 = (idx & 3) << 4;
      *reinterpret_cast<uint4*>(Vt8 + ((size_t)gr * W + cBase + ch) * (size_t)NK + k0 + p16) =
        *reinterpret_cast<const uint4*>(Os + ch * 64 + p16);
    }
  } else if (kind == 0) {
    float qb[8][2];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      int col = cBase + j * 8 + tig * 2;
      qb[j][0] = qBias ? __ldg(qBias + col) : 0.f;
      qb[j][1] = qBias ? __ldg(qBias + col + 1) : 0.f;
    }
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      int r0 = mi * 16 + g, r1 = r0 + 8;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int col = j * 8 + tig * 2;
        float2 f0 = __half22float2(w5AsH2(acc[mi][j][0])), f1 = __half22float2(w5AsH2(acc[mi][j][1]));
        *reinterpret_cast<unsigned short*>(Os + r0 * 64 + col) = w5F2ToE4m3((f0.x * alpha + qb[j][0]) * qScaleLog2e, (f0.y * alpha + qb[j][1]) * qScaleLog2e);
        *reinterpret_cast<unsigned short*>(Os + r1 * 64 + col) = w5F2ToE4m3((f1.x * alpha + qb[j][0]) * qScaleLog2e, (f1.y * alpha + qb[j][1]) * qScaleLog2e);
      }
    }
    __syncwarp();
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      int idx = it * 32 + lane;
      int r = idx >> 2, c16 = (idx & 3) << 4;
      if (k0 + r < n) {
        *reinterpret_cast<uint4*>(Q8 + ((size_t)gr * n + k0 + r) * (size_t)W + cBase + c16) =
          *reinterpret_cast<const uint4*>(Os + r * 64 + c16);
      }
    }
  } else {
    F8* dst = (kind == 1) ? K8 : G8;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      int r0 = mi * 16 + g, r1 = r0 + 8;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int col = j * 8 + tig * 2;
        float2 f0 = __half22float2(w5AsH2(acc[mi][j][0])), f1 = __half22float2(w5AsH2(acc[mi][j][1]));
        *reinterpret_cast<unsigned short*>(Os + r0 * 64 + col) = w5F2ToE4m3(f0.x * alpha, f0.y * alpha);
        *reinterpret_cast<unsigned short*>(Os + r1 * 64 + col) = w5F2ToE4m3(f1.x * alpha, f1.y * alpha);
      }
    }
    __syncwarp();
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      int idx = it * 32 + lane;
      int r = idx >> 2, c16 = (idx & 3) << 4;
      if (k0 + r < n) {
        *reinterpret_cast<uint4*>(dst + ((size_t)gr * n + k0 + r) * (size_t)W + cBase + c16) =
          *reinterpret_cast<const uint4*>(Os + r * 64 + c16);
      }
    }
  }
#endif
}

// ============================================================================
// 8-bit Diffusion Attention D=48 (W4 MT2 BK64 RR1 -> BQ=128, 46 KB = 2 blks/SM, 0 spills, 171 TF!)
// Reads contiguous Q8, K8 (48 B/token, zero-fills 48..63 in SMEM), Vt8, G8, bias -> writes o8 directly!
// ============================================================================
__global__ void __launch_bounds__(128, 1)
flash8_D48_Out8K(const F8* __restrict__ Q8, const F8* __restrict__ K8, const F8* __restrict__ Vt8,
                 const F8* __restrict__ G8, const half* __restrict__ bias, int biasStride,
                 F8* __restrict__ out8, int n, int NK, int heads, int rows) {
#if W5_SM89
  constexpr int D = 48, DP = 64, BK = 64, BQ = 128, MT = 2, NT = 128;
  constexpr int KSTR = BK * DP, VSTR = D * BK, KV = KSTR + VSTR, BSTR = BQ * BK * 2, STAGE = KV + BSTR;  // 2 * STAGE = 47104 B!
  extern __shared__ __align__(16) unsigned char smem[];
  const int W = heads * D;
  const int q0 = (int)blockIdx.x * BQ;
  const int bh = (int)blockIdx.y, h = bh / rows;
  const int rl = bh % rows;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;

  auto Kst = [&](int s) { return smem + s * STAGE; };
  auto Vst = [&](int s) { return Kst(s) + KSTR; };
  auto Bst = [&](int s) { return reinterpret_cast<half*>(smem + s * STAGE + KV); };

  const uint8_t* kRow = reinterpret_cast<const uint8_t*>(K8) + (size_t)rl * n * W + h * D;
  const uint8_t* vtRow = reinterpret_cast<const uint8_t*>(Vt8) + ((size_t)rl * W + h * D) * (size_t)NK;
  const half* biasHead = bias + (size_t)h * n * biasStride;

  auto issue = [&](int j0, int st) {
    uint8_t* Ks = Kst(st); uint8_t* Vs = Vst(st); half* Bs = Bst(st);
#pragma unroll
    for (int u = tid; u < BK * 4; u += NT) {
      int lk = u >> 2, c16 = u & 3, pos = j0 + lk;
      bool ok = (c16 < 3) && (pos < n);
      w5CpAsync16(Ks + w5Sw64b(lk, c16 << 4), ok ? kRow + (size_t)pos * W + (c16 << 4) : kRow, ok);
    }
#pragma unroll
    for (int u = tid; u < D * 4; u += NT) {
      int dim = u >> 2, k16 = u & 3;
      w5CpAsync16(Vs + w5Sw64b(dim, k16 << 4), vtRow + (size_t)dim * NK + j0 + (k16 << 4), true);
    }
#pragma unroll
    for (int u = tid; u < BQ * 8; u += NT) {
      int qi = u >> 3, c = (u & 7) << 3, i = q0 + qi;
      bool ok = i < n && j0 + c < n;
      w5CpAsync16(Bs + w5Sw64h(qi, c), ok ? biasHead + (size_t)i * biasStride + j0 + c : biasHead, ok);
    }
    w5CpCommit();
  };

  issue(0, 0);
  const uint8_t* qBase = reinterpret_cast<const uint8_t*>(Q8) + (size_t)rl * n * W + h * D;
  auto q4 = [&](int i, int e) -> uint32_t {
    if (i >= n) return 0u;
    return *reinterpret_cast<const uint32_t*>(qBase + (size_t)i * W + e);
  };
  uint32_t qa[MT][2][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    int i0 = q0 + warp * 32 + mt * 16 + g, i1 = i0 + 8;
    qa[mt][0][0] = q4(i0, 4 * tig);      qa[mt][0][1] = q4(i1, 4 * tig);
    qa[mt][0][2] = q4(i0, 16 + 4 * tig); qa[mt][0][3] = q4(i1, 16 + 4 * tig);
    qa[mt][1][0] = q4(i0, 32 + 4 * tig); qa[mt][1][1] = q4(i1, 32 + 4 * tig);
    qa[mt][1][2] = 0u;                   qa[mt][1][3] = 0u;
  }

  float o[MT][6][4] = {}, lsum[MT][4] = {};
  float mx[MT][2];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) mx[mt][0] = mx[mt][1] = -INFINITY;
  const int tiles = (n + BK - 1) / BK;
  const int bCol = (lane >> 4) * 8;
  const int kBase = w5Sw64b((lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);

  for (int tile = 0; tile < tiles; ++tile) {
    int st = tile & 1;
    if (tile + 1 < tiles) { issue((tile + 1) * BK, st ^ 1); w5CpWait<1>(); } else w5CpWait<0>();
    __syncthreads();
    const uint8_t* Ks = Kst(st); const uint8_t* Vs = Vst(st); const half* Bs = Bst(st);
    uint32_t sh[MT][8][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      int bRow = warp * 32 + mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
      for (int nt = 0; nt < 8; nt += 2) {
        uint32_t r4[4]; w5Ldsm4(r4, Bs + w5Sw64h(bRow, nt * 8 + bCol));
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
      uint32_t kb0[4], kb1[4];
      w5Ldsm4(kb0, Ks + kBase + (nt >> 1) * 1024);
      w5Ldsm4(kb1, Ks + (kBase ^ 32) + (nt >> 1) * 1024);
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        w5Mma8h(sh[mt][nt],     qa[mt][0], kb0[0], kb0[1]);
        w5Mma8h(sh[mt][nt + 1], qa[mt][0], kb0[2], kb0[3]);
        w5Mma8h(sh[mt][nt],     qa[mt][1], kb1[0], kb1[1]);
        w5Mma8h(sh[mt][nt + 1], qa[mt][1], kb1[2], kb1[3]);
      }
    }
    __half2 hn[MT][2];
    float t0_[MT], t1_[MT];
    bool over = false;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      __half2 x0 = w5AsH2(sh[mt][0][0]), x1 = w5AsH2(sh[mt][0][1]);
#pragma unroll
      for (int nt = 1; nt < 8; ++nt) { x0 = __hmax2(x0, w5AsH2(sh[mt][nt][0])); x1 = __hmax2(x1, w5AsH2(sh[mt][nt][1])); }
      t0_[mt] = fmaxf(__low2float(x0), __high2float(x0)); t1_[mt] = fmaxf(__low2float(x1), __high2float(x1));
      over |= t0_[mt] > mx[mt][0] + 0.7f || t1_[mt] > mx[mt][1] + 0.7f;
    }
    if (tile == 0 || __any_sync(~0u, over)) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        float t0 = t0_[mt], t1 = t1_[mt];
        t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 1)); t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 2));
        t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 1)); t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 2));
        float n0 = __half2float(__float2half(fmaxf(mx[mt][0], t0))), n1 = __half2float(__float2half(fmaxf(mx[mt][1], t1)));
        float c0 = exp2f(mx[mt][0] - n0), c1 = exp2f(mx[mt][1] - n1);
        mx[mt][0] = n0; mx[mt][1] = n1;
#pragma unroll
        for (int et = 0; et < 6; ++et) { o[mt][et][0] *= c0; o[mt][et][1] *= c0; o[mt][et][2] *= c1; o[mt][et][3] *= c1; }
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
        auto e = [&](int nt, int hr) { return w5E4m3x2h(w5Ex2h2(w5AsU32(__hsub2(w5AsH2(sh[mt][nt][hr]), hn[mt][hr])))); };
        pa[mt][0] = e(4 * t, 0) | (e(4 * t + 1, 0) << 16);
        pa[mt][1] = e(4 * t, 1) | (e(4 * t + 1, 1) << 16);
        pa[mt][2] = e(4 * t + 2, 0) | (e(4 * t + 3, 0) << 16);
        pa[mt][3] = e(4 * t + 2, 1) | (e(4 * t + 3, 1) << 16);
        w5Mma8f(lsum[mt], pa[mt], 0x38383838u, 0x38383838u);
      }
#pragma unroll
      for (int et = 0; et < 6; et += 2) {
        uint32_t vb[4];
        int qm = lane >> 3, dim = et * 8 + (qm >> 1) * 8 + (lane & 7);
        w5Ldsm4(vb, Vs + w5Sw64b(dim, (t * 2 + (qm & 1)) << 4));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) { w5Mma8f(o[mt][et], pa[mt], vb[0], vb[1]); w5Mma8f(o[mt][et + 1], pa[mt], vb[2], vb[3]); }
      }
    }
    __syncthreads();
  }
  const uint8_t* gBase = reinterpret_cast<const uint8_t*>(G8) + (size_t)rl * n * W + h * D;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    int i0 = q0 + warp * 32 + mt * 16 + g, i1 = i0 + 8;
    float inv0 = 1.f / lsum[mt][0], inv1 = 1.f / lsum[mt][2];
#pragma unroll
    for (int et = 0; et < 6; ++et) {
      int e = et * 8 + tig * 2;
      if (i0 < n) {
        __nv_fp8x2_e4m3 ge; ge.__x = *reinterpret_cast<const __nv_fp8x2_storage_t*>(gBase + (size_t)i0 * W + e);
        float2 a = float2(ge);
        *reinterpret_cast<unsigned short*>(out8 + ((size_t)rl * n + i0) * W + h * D + e) =
          w5F2ToE4m3(o[mt][et][0] * inv0 * w5SigmH(a.x), o[mt][et][1] * inv0 * w5SigmH(a.y));
      }
      if (i1 < n) {
        __nv_fp8x2_e4m3 ge; ge.__x = *reinterpret_cast<const __nv_fp8x2_storage_t*>(gBase + (size_t)i1 * W + e);
        float2 a = float2(ge);
        *reinterpret_cast<unsigned short*>(out8 + ((size_t)rl * n + i1) * W + h * D + e) =
          w5F2ToE4m3(o[mt][et][2] * inv1 * w5SigmH(a.x), o[mt][et][3] * inv1 * w5SigmH(a.y));
      }
    }
  }
#endif
}

// ============================================================================
// Host Launchers
// ============================================================================
void packBiasW8PerHead(const half* WbPad16, F8* out, float* invScale, int C, cudaStream_t stream) {
  packBiasW8PerHeadK<<<16, 128, 0, stream>>>(WbPad16, out, invScale, C);
}

void launchLnQkvgBias8_384(bool pairBf16, bool tr, bool swapBias, bool doBias,
                           const float* pair, const float* sc, const float* of,
                           const F8* Wqkvg, const F8* Wbias8, const float* biasInv,
                           F8* Q8, F8* K8, F8* Vt8, F8* G8, half* bias,
                           int n, int NK, int heads, int biasStride, size_t r0, size_t rows,
                           float alphaQkvg, float qScaleLog2e, cudaStream_t stream) {
  constexpr size_t smem = 32768;  // 32 KB -> 3 blks/SM!
  dim3 g((n + 63) / 64, (unsigned)rows);
  auto go = [&](auto ptTag, auto trTag, auto swTag, auto dbTag) {
    using PT = typename decltype(ptTag)::type;
    constexpr bool TR = decltype(trTag)::value, SW = decltype(swTag)::value, DB = decltype(dbTag)::value;
    static thread_local bool done = false;
    w5SmemOnce(lnQkvgBias8_384K<PT, TR, SW, DB>, done, smem);
    lnQkvgBias8_384K<PT, TR, SW, DB><<<g, 128, smem, stream>>>(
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

void launchLnQkvgBiasH16_384(bool pairBf16, bool tr, bool swapBias, bool doBias,
                             const float* pair, const float* sc, const float* of,
                             const half* Wqkvg, const half* Wbias16,
                             half* qkvg, half* bias,
                             int n, int heads, int biasStride, size_t r0, size_t rows, cudaStream_t stream) {
  constexpr size_t smem = 49152;  // 48 KB -> 2 blks/SM!
  dim3 g((n + 63) / 64, (unsigned)rows);
  auto go = [&](auto ptTag, auto trTag, auto swTag, auto dbTag) {
    using PT = typename decltype(ptTag)::type;
    constexpr bool TR = decltype(trTag)::value, SW = decltype(swTag)::value, DB = decltype(dbTag)::value;
    static thread_local bool done = false;
    w5SmemOnce(lnQkvgBiasH16_384K<PT, TR, SW, DB>, done, smem);
    lnQkvgBiasH16_384K<PT, TR, SW, DB><<<g, 128, smem, stream>>>(
      pair, sc, of, Wqkvg, Wbias16, qkvg, bias, n, heads, biasStride, r0);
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

void launchDiffQkvg8_768(const F8* X8, const F8* Wqkvg8, const float* qBias,
                         F8* Q8, F8* K8, F8* Vt8, F8* G8,
                         int n, int NK, int rows, float alpha, float qScaleLog2e, cudaStream_t stream) {
  static thread_local bool done = false;
  w5SmemOnce(diffQkvg8_768K, done, W5_GEMM8_SMEM);
  dim3 g(24, (n + 63) / 64, (rows + 1) / 2);
  diffQkvg8_768K<<<g, 128, W5_GEMM8_SMEM, stream>>>(X8, Wqkvg8, qBias, Q8, K8, Vt8, G8, n, NK, rows, alpha, qScaleLog2e);
}

void launchFlash8_D48_Out8(const F8* Q8, const F8* K8, const F8* Vt8, const F8* G8,
                           const half* bias, int biasStride, F8* out8,
                           int n, int NK, int heads, int rows, cudaStream_t stream) {
  constexpr int BQ = 128, bytes = 2 * (64 * 64 + 48 * 64 + 128 * 64 * 2);  // 47104 B -> 2 blks/SM!
  static thread_local bool done = false;
  w5SmemOnce(flash8_D48_Out8K, done, bytes);
  dim3 g((n + BQ - 1) / BQ, (unsigned)(rows * heads));
  flash8_D48_Out8K<<<g, 128, bytes, stream>>>(Q8, K8, Vt8, G8, bias, biasStride, out8, n, NK, heads, rows);
}

}  // namespace sm89
