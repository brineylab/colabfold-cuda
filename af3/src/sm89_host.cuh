// Host-side weight caching and dispatch wrappers for sm89_opt.cu.
#pragma once
#include "sm89_opt.h"

namespace sm89 {

struct W8 { const F8* wt = nullptr; float inv = 1.f; };

inline float scaleToMax(const half* w, size_t n, float targetMax, float& inv) {
  unsigned* dm = scratch<unsigned>("sm89.absmax", 1);
  CK(cudaMemsetAsync(dm, 0, 4, STREAM));
  absMaxHalf(w, n, dm, STREAM);
  unsigned hm = 0;
  CK(cudaMemcpyAsync(&hm, dm, 4, cudaMemcpyDeviceToHost, STREAM));
  CK(cudaStreamSynchronize(STREAM));
  float mx; memcpy(&mx, &hm, 4);
  int k = 0;
  if (mx > 0.f) {
    while (mx * ldexpf(1.f, k + 1) <= targetMax) ++k;
    while (mx * ldexpf(1.f, k) > targetMax) --k;
  }
  inv = ldexpf(1.f, -k);
  return ldexpf(1.f, k);
}

inline std::map<std::string, W8>& cache8() {
  static LF_TLS std::map<std::string, W8> c;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { c.clear(); }); hooked = true; }
  return c;
}
inline std::map<std::string, const half*>& cacheH16() {
  static LF_TLS std::map<std::string, const half*> c;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { c.clear(); }); hooked = true; }
  return c;
}

inline bool enabled() { return ccOf() == 89 && approxAllowed(2); }

inline const W8& getWeight8_128x64(const std::string& key, const half* w, int K, int N, float targetMax) {
  auto& c = cache8();
  auto it = c.find(key);
  if (it != c.end()) return it->second;
  W8 r; float s = scaleToMax(w, (size_t)K * N, targetMax, r.inv);
  F8* o = poolAllocT<F8>((size_t)K * N);
  packWeight8_128x64(w, o, K, N, s, STREAM);
  r.wt = o;
  return c[key] = r;
}

inline const W8& getTransUp8(const std::string& pre, int C, int I) {
  std::string key = pre + ".sm89.w1_8";
  auto& c = cache8();
  auto it = c.find(key);
  if (it != c.end()) return it->second;
  const half* w = Wh(pre + ".transition1");
  W8 r; float s = scaleToMax(w, (size_t)C * 2 * I, 32.f, r.inv);
  F8* o = poolAllocT<F8>((size_t)C * 2 * I);
  packTransUp8(w, o, C, I, s, STREAM);
  r.wt = o;
  return c[key] = r;
}

inline const half* getTransUpH16(const std::string& pre, int C, int I) {
  std::string key = pre + ".sm89.w1_h16";
  auto& c = cacheH16();
  auto it = c.find(key);
  if (it != c.end()) return it->second;
  half* o = poolAllocT<half>((size_t)C * 2 * I);
  packTransUpH16(Wh(pre + ".transition1"), o, C, I, STREAM);
  return c[key] = o;
}

inline const half* getWeightH16_128x32(const std::string& key, const half* w, int K, int N) {
  auto& c = cacheH16();
  auto it = c.find(key);
  if (it != c.end()) return it->second;
  half* o = poolAllocT<half>((size_t)K * N);
  packWeightH16_128x32(w, o, K, N, STREAM);
  return c[key] = o;
}

inline const W8& getTriIn8(const std::string& pre, int C) {
  std::string key = pre + ".sm89.triin8";
  auto& c = cache8();
  auto it = c.find(key);
  if (it != c.end()) return it->second;
  const half* Wp = Wh(pre + ".projection");
  const half* Wg = Wh(pre + ".gate");
  const half* Wl = Wh(pre + ".gatingLinear");
  unsigned* dm = scratch<unsigned>("sm89.absmax", 1);
  CK(cudaMemsetAsync(dm, 0, 4, STREAM));
  absMaxHalf(Wp, (size_t)C * 2 * C, dm, STREAM);
  absMaxHalf(Wg, (size_t)C * 2 * C, dm, STREAM);
  absMaxHalf(Wl, (size_t)C * C, dm, STREAM);
  unsigned hm = 0;
  CK(cudaMemcpyAsync(&hm, dm, 4, cudaMemcpyDeviceToHost, STREAM));
  CK(cudaStreamSynchronize(STREAM));
  float mx; memcpy(&mx, &hm, 4);
  int k = 0;
  if (mx > 0.f) {
    while (mx * ldexpf(1.f, k + 1) <= 32.f) ++k;
    while (mx * ldexpf(1.f, k) > 32.f) --k;
  }
  W8 r; r.inv = ldexpf(1.f, -k); float s = ldexpf(1.f, k);
  F8* o = poolAllocT<F8>((size_t)5 * C * C);
  packTriIn8(Wp, Wg, Wl, o, C, s, STREAM);
  r.wt = o;
  return c[key] = r;
}

inline const half* getTriInH16(const std::string& pre, int C) {
  std::string key = pre + ".sm89.triin_h16";
  auto& c = cacheH16();
  auto it = c.find(key);
  if (it != c.end()) return it->second;
  half* o = poolAllocT<half>((size_t)5 * C * C);
  packTriInH16(Wh(pre + ".projection"), Wh(pre + ".gate"), Wh(pre + ".gatingLinear"), o, C, STREAM);
  return c[key] = o;
}

inline const W8& getTriOut8(const std::string& pre, const half* Wout, int C) {
  std::string key = pre + ".sm89.triout8";
  auto& c = cache8();
  auto it = c.find(key);
  if (it != c.end()) return it->second;
  W8 r; float s = scaleToMax(Wout, (size_t)C * C, 32.f, r.inv);
  F8* o = poolAllocT<F8>((size_t)C * C);
  packTriOut8(Wout, o, C, s, STREAM);
  r.wt = o;
  return c[key] = r;
}

inline const half* getTriOutH16(const std::string& pre, const half* Wout, int C) {
  std::string key = pre + ".sm89.triout_h16";
  auto& c = cacheH16();
  auto it = c.find(key);
  if (it != c.end()) return it->second;
  half* o = poolAllocT<half>((size_t)C * C);
  packTriOutH16(Wout, o, C, STREAM);
  return c[key] = o;
}

// Pair transition C=384 (both 8-bit mma8h occ=3 and 16-bit mma16816h occ=2)
inline bool pairTransition384(float* x, size_t rows, int C, int I, const std::string& pre) {
  if (!enabled() || C != 384 || (I % 64) != 0 || rows < 4096) return false;
  if (I != 1536 && I != 768 && I != 384 && I != 256 && I != 128) return false;
  const bool use8 = fp8Tensor();
  const size_t maxBytes = (size_t)512 << 20;
  const size_t elemSz = use8 ? 1 : 2;
  const size_t perRow = (size_t)(C + I) * elemSz;
  size_t rowsPer = std::max<size_t>(128, std::min<size_t>(rows, (maxBytes / perRow) / 128 * 128));
  if (use8) {
    const W8& w1 = getTransUp8(pre, C, I);
    const W8& w2 = getWeight8_128x64(pre + ".sm89.w2_8", Wh(pre + ".transition2"), I, C, 16.f);
    F8* xn8 = scratch<F8>("sm89.tr.xn8", rowsPer * C);
    F8* g8  = scratch<F8>("sm89.tr.g8",  rowsPer * I);
    const float gScale = 1.f;
    for (size_t r0 = 0; r0 < rows; r0 += rowsPer) {
      size_t r = std::min(rowsPer, rows - r0);
      launchLnRows8_384(PAIR16, pairRow(x, r0, C), xn8, r,
                        W(pre + ".inputLayerNormScale"), W(pre + ".inputLayerNormOffset"), STREAM);
      launchTransUp8_384(xn8, w1.wt, g8, r, I, w1.inv / XN_SCALE, gScale, STREAM);
      launchGemmAddPair8(PAIR16, g8, w2.wt, pairRow(into(x), r0, C), r, I, C, w2.inv / gScale, STREAM);
    }
  } else {
    const half* w1 = getTransUpH16(pre, C, I);
    const half* w2 = getWeightH16_128x32(pre + ".sm89.w2_h16", Wh(pre + ".transition2"), I, C);
    half* xn = scratch<half>("sm89.tr.xnh", rowsPer * C);
    half* gh = scratch<half>("sm89.tr.gh",  rowsPer * I);
    for (size_t r0 = 0; r0 < rows; r0 += rowsPer) {
      size_t r = std::min(rowsPer, rows - r0);
      lnPairRows<half>(x, r0, xn, r, C, pre + ".inputLayerNormScale", pre + ".inputLayerNormOffset");
      launchTransUpH16_384(xn, w1, gh, r, I, STREAM);
      launchGemmAddPairH16(PAIR16, gh, w2, pairRow(into(x), r0, C), r, I, C, STREAM);
    }
  }
  return true;
}

inline void gridOutAdd8(const F8* X8, float* pairDst, size_t rows, int Wd, int C, const std::string& wname) {
  const W8& w = getWeight8_128x64(wname + ".sm89.go8", Wh(wname), Wd, C, 32.f);
  launchGemmAddPair8(PAIR16, X8, w.wt, pairDst, rows, Wd, C, w.inv, STREAM);
}
inline void gridOutAddH16(const half* Xh, float* pairDst, size_t rows, int Wd, int C, const std::string& wname) {
  const half* w = getWeightH16_128x32(wname + ".sm89.goh16", Wh(wname), Wd, C);
  launchGemmAddPairH16(PAIR16, Xh, w, pairDst, rows, Wd, C, STREAM);
}
inline void gridQkvgH16(const half* act, half* qkvgOut, size_t rows, const std::string& wname) {
  const half* w = getWeightH16_128x32(wname + ".sm89.qkvgh16", Wh(wname), 384, 1536);
  launchGridQkvgH16_384(act, w, qkvgOut, rows, STREAM);
}

// Triangle input 8-bit (C=384, 2 stages occ=3, 625 TF)
inline bool triIn384_8(const float* pair, const float* mask, const std::string& pre,
                       F8* a8, F8* b8, void* t2, bool t2e4m3, int n, int np, size_t cs, bool tr) {
  if (!enabled() || !fp8Tensor()) return false;
  const W8& w = getTriIn8(pre, 384);
  F8* X8 = scratch<F8>("sm89.tri.x8", (size_t)np * np * 384);
  launchLnPlane8_384(PAIR16, tr, pair, X8, n, np, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"), STREAM);
  launchTriInGemm8_384(tr, t2e4m3, X8, mask, w.wt, a8, b8, t2, n, np, cs, w.inv / XN_SCALE, STREAM);
  return true;
}

// Triangle input 16-bit (C=384, 3 stages occ=2, 310 TF)
inline bool triIn384_H16(const float* pair, const float* mask, const std::string& pre,
                         __nv_bfloat16* ab, __nv_bfloat16* bb, half* t2, int n, int np, size_t cs, bool tr) {
  if (!enabled() || fp8Tensor()) return false;
  const half* w = getTriInH16(pre, 384);
  const size_t pp = (size_t)np * np;
  half* X = scratch<half>("tri.lnplane", pp * 384);
  if (tr) { WITH_PAIR_T(lnPlaneK<384, PT, true><<<(unsigned)((pp + 7) / 8), 256, 0, STREAM>>>(pair, X, n, np, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"))); }
  else    { WITH_PAIR_T(lnPlaneK<384, PT, false><<<(unsigned)((pp + 7) / 8), 256, 0, STREAM>>>(pair, X, n, np, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"))); }
  launchTriInGemmH16_384(tr, X, mask, w, ab, bb, t2, n, np, cs, STREAM);
  return true;
}

// Triangle output 8-bit and 16-bit (C=384, WARPS=4, 2 blocks/SM, 0 spills, FP32 accum)
inline bool triOut384(bool prodBf16, bool t2e4m3, const void* prod, const std::string& pre,
                      const void* t2, float* pair, int n, int np) {
  if (!enabled()) return false;
  const float* sc = W(pre + ".centerNormScale");
  const float* of = W(pre + ".centerNormOffset");
  const half* Wout = Wh(pre + ".outputProjection");
  if (fp8Tensor()) {
    const W8& w = getTriOut8(pre, Wout, 384);
    launchTriOut8_384(PAIR16, prodBf16, t2e4m3, prod, sc, of, w.wt, t2, pair, n, np, w.inv / XN_SCALE, STREAM);
  } else {
    if (t2e4m3) return false;
    const half* w = getTriOutH16(pre, Wout, 384);
    launchTriOutH16_384(PAIR16, prodBf16, prod, sc, of, w, (const half*)t2, pair, n, np, STREAM);
  }
  return true;
}

// Complete fused 8-bit Grid Attention pipeline for C=384, heads=12, D=32 (Wd=384)
inline bool gridAttn8_384(float* pair, const float* mask, int n, int C, int heads, int D,
                          const std::string& pre, bool tr, bool swapBias,
                          const std::string& qkvgWName, const std::string& biasPad16WName,
                          int rrMode) {
  if (!enabled() || !fp8Tensor() || !PAIR16 || C != 384 || heads != 12 || D != 32) return false;
  if (!MASK_ALL_ONES && mask) return false;
  if (hasW(pre + ".gatingQueryBias") || hasW(pre + ".outputProjectionBias")) return false;
  const size_t pairs = (size_t)n * n;
  if (shortPair(pairs, C)) return false;
  int glo, ghi; mg::myShare(pair, n, 1, glo, ghi);
  if (glo != 0 || ghi != n) return false;
  const int Wd = 384, NK = (n + 63) / 64 * 64, stride = (n + 7) / 8 * 8;
  // Determine chunk size R: 5 bytes/pair/ch (Q8, K8, Vt8, G8, g8). At n=1000 all 1000 rows = 1.92 GB!
  const size_t perRow = (size_t)NK * Wd * 5;
  size_t maxR = (size_t)n;
  size_t R = std::max<size_t>(1, std::min<size_t>(n, leverRows("sm89.grid8.rows", perRow, maxR, spareKept(cardBytes(), 16))));
  // For tr=true without RESIDUAL_UNTRANSPOSED, we need all n rows in 1 chunk so trOut writes directly to pair!
  const bool needWhole = tr && !RESIDUAL_UNTRANSPOSED;
  if (needWhole && R < (size_t)n) return false;

  F8* norm8 = scratch<F8>("sm89.g.norm8", pairs * C);
  half* bias = scratch<half>("sm89.g.bias", (size_t)heads * n * stride);
  launchLnNormHeads8_384(PAIR16, pair, W(pre + ".actNormScale"), W(pre + ".actNormOffset"),
                         Wh(biasPad16WName), norm8, bias, n, heads, stride, tr, tr && swapBias, STREAM);

  const W8& wq = getWeight8_128x64(qkvgWName + ".sm89.qkvg8", Wh(qkvgWName), C, 4 * Wd, 32.f);
  const float scale = 1.f / sqrtf((float)D);
  const float qScaleLog2e = scale * 1.4426950408889634f;
  const size_t allocRows = std::min(R, (size_t)n);
  F8* Q8  = scratch<F8>("sm89.g.q8",  allocRows * n * Wd);
  F8* K8  = scratch<F8>("sm89.g.k8",  allocRows * n * Wd);
  F8* Vt8 = scratch<F8>("sm89.g.vt8", allocRows * Wd * NK);
  F8* G8  = scratch<F8>("sm89.g.g8",  allocRows * n * Wd);
  F8* g8  = scratch<F8>("sm89.g.out8", allocRows * n * Wd);

  for (size_t r0 = 0; r0 < (size_t)n; r0 += R) {
    size_t rows = std::min(R, (size_t)n - r0), prs = rows * n;
    const bool trOut = tr && !RESIDUAL_UNTRANSPOSED && r0 == 0 && rows == (size_t)n;
    launchGridQkvg8_384(norm8 + r0 * n * C, wq.wt, Q8, K8, Vt8, G8, n, NK, rows, wq.inv / XN_SCALE, qScaleLog2e, STREAM);
    launchFlash8PreQ(Q8, K8, Vt8, G8, bias, stride, g8, n, NK, heads, rows, trOut, rrMode, STREAM);
    gridOutAdd8(g8, pairRow(into(pair), r0 * n, C), prs, Wd, C, pre + ".outputProjection");
  }
  return true;
}

}  // namespace sm89
