// Host-side weight caching and dispatch wrappers for sm89_opt.cu and sm89_w4.cu.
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

inline const W8& getTransUp8(const std::string& pre, const std::string& wname, int C, int I) {
  std::string key = pre + ".sm89.w1_8";
  auto& c = cache8();
  auto it = c.find(key);
  if (it != c.end()) return it->second;
  const half* w = Wh(wname);
  W8 r; float s = scaleToMax(w, (size_t)C * 2 * I, 32.f, r.inv);
  F8* o = poolAllocT<F8>((size_t)C * 2 * I);
  packTransUp8(w, o, C, I, s, STREAM);
  r.wt = o;
  return c[key] = r;
}

inline const half* getTransUpH16(const std::string& pre, const std::string& wname, int C, int I) {
  std::string key = pre + ".sm89.w1_h16";
  auto& c = cacheH16();
  auto it = c.find(key);
  if (it != c.end()) return it->second;
  half* o = poolAllocT<half>((size_t)C * 2 * I);
  packTransUpH16(Wh(wname), o, C, I, STREAM);
  return c[key] = o;
}

inline const W8& getFusedTransW1_8(const std::string& pre, int C, int I) {
  std::string key = pre + ".sm89.ftw1_8";
  auto& c = cache8();
  auto it = c.find(key);
  if (it != c.end()) return it->second;
  const half* w = Wh(pre + ".transition1");
  W8 r; float s = scaleToMax(w, (size_t)C * 2 * I, 32.f, r.inv);
  F8* o = poolAllocT<F8>((size_t)C * 2 * I);
  packFusedTransW1_8(w, o, C, I, s, STREAM);
  r.wt = o;
  return c[key] = r;
}

inline const W8& getFusedTransW2_8(const std::string& pre, int I, int C) {
  std::string key = pre + ".sm89.ftw2_8";
  auto& c = cache8();
  auto it = c.find(key);
  if (it != c.end()) return it->second;
  const half* w = Wh(pre + ".transition2");
  W8 r; float s = scaleToMax(w, (size_t)I * C, 16.f, r.inv);
  F8* o = poolAllocT<F8>((size_t)I * C);
  packFusedTransW2_8(w, o, I, C, s, STREAM);
  r.wt = o;
  return c[key] = r;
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

// Pair transition C=384: 1-kernel fused in 8-bit (zero intermediate DRAM), 310TF chunked in 16-bit
inline bool pairTransition384(float* x, size_t rows, int C, int I, const std::string& pre) {
  if (!enabled() || C != 384 || (I % 64) != 0 || rows < 4096) return false;
  if (I != 1536 && I != 768 && I != 384 && I != 256 && I != 128) return false;
  if (fp8Tensor()) {
    const W8& w1 = getFusedTransW1_8(pre, C, I);
    const W8& w2 = getFusedTransW2_8(pre, I, C);
    launchFusedPairTrans8_384(PAIR16, x, into(x),
                              W(pre + ".inputLayerNormScale"), W(pre + ".inputLayerNormOffset"),
                              w1.wt, w2.wt, rows, I, w1.inv / XN_SCALE, w2.inv, STREAM);
    return true;
  }
  const size_t maxBytes = (size_t)512 << 20;
  const size_t perRow = (size_t)(C + I) * 2;
  size_t rowsPer = std::max<size_t>(128, std::min<size_t>(rows, (maxBytes / perRow) / 128 * 128));
  const half* w1 = getTransUpH16(pre, pre + ".transition1", C, I);
  const half* w2 = getWeightH16_128x32(pre + ".sm89.w2_h16", Wh(pre + ".transition2"), I, C);
  half* xn = scratch<half>("sm89.tr.xnh", rowsPer * C);
  half* gh = scratch<half>("sm89.tr.gh",  rowsPer * I);
  for (size_t r0 = 0; r0 < rows; r0 += rowsPer) {
    size_t r = std::min(rowsPer, rows - r0);
    lnPairRows<half>(x, r0, xn, r, C, pre + ".inputLayerNormScale", pre + ".inputLayerNormOffset");
    launchTransUpH16_384(xn, w1, gh, r, I, STREAM);
    launchGemmAddPairH16(PAIR16, gh, w2, pairRow(into(x), r0, C), r, I, C, STREAM);
  }
  return true;
}

inline void gridOutAdd8(const F8* X8, float* pairDst, size_t rows, int Wd, int C, const std::string& wname) {
  const W8& w = getWeight8_128x64(wname + ".sm89.go8", Wh(wname), Wd, C, 32.f);
  launchGemmAddPair8(PAIR16, X8, w.wt, pairDst, rows, Wd, C, w.inv, STREAM);
}
inline void gridOutAdd8TrCol(const F8* X8, float* pairDst, int n, size_t r0, size_t chunkRows, int Wd, int C, const std::string& wname) {
  const W8& w = getWeight8_128x64(wname + ".sm89.go8", Wh(wname), Wd, C, 32.f);
  launchGemmAddPair8TrCol(PAIR16, X8, w.wt, pairDst, n, r0, chunkRows, Wd, C, w.inv, STREAM);
}

// Triangle input 8-bit (1-kernel fused LN + GEMM + gate + pad)
inline bool triIn384_8(const float* pair, const float* mask, const std::string& pre,
                       F8* a8, F8* b8, void* t2, bool t2e4m3, int n, int np, size_t cs, bool tr) {
  if (!enabled() || !fp8Tensor() || !t2e4m3) return false;
  const W8& w = getTriIn8(pre, 384);
  launchTriInFused8_384(PAIR16, tr, pair, mask,
                        W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                        w.wt, a8, b8, (F8*)t2, n, np, cs, w.inv / XN_SCALE, STREAM);
  return true;
}

// Triangle input 16-bit (1-kernel fused LN + GEMM + gate + pad)
inline bool triIn384_H16(const float* pair, const float* mask, const std::string& pre,
                         __nv_bfloat16* ab, __nv_bfloat16* bb, half* t2, int n, int np, size_t cs, bool tr) {
  if (!enabled() || fp8Tensor()) return false;
  const half* w = getTriInH16(pre, 384);
  launchTriInFusedH16_384(PAIR16, tr, pair, mask,
                          W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
                          w, ab, bb, t2, n, np, cs, STREAM);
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

struct WB8 { const F8* wt = nullptr; const float* inv = nullptr; };
inline std::map<std::string, WB8>& cacheBias8() {
  static LF_TLS std::map<std::string, WB8> c;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { c.clear(); }); hooked = true; }
  return c;
}
inline const WB8& getBiasW8PerHead(const std::string& wname, int C) {
  std::string key = wname + ".sm89.bias8ph";
  auto& c = cacheBias8();
  auto it = c.find(key);
  if (it != c.end()) return it->second;
  F8* o = poolAllocT<F8>((size_t)C * 16);
  float* inv = poolAllocT<float>(16);
  packBiasW8PerHead(Wh(wname), o, inv, C, STREAM);
  return c[key] = WB8{ o, inv };
}

// Complete fused 8-bit Grid Attention pipeline for C=384, heads=12, D=32 (Wd=384)
// When R == n, fuses LN + bias + Q8/K8/Vt8/G8 into 1 kernel (3 blks/SM, zero norm8 DRAM).
inline bool gridAttn8_384(float* pair, const float* mask, int n, int C, int heads, int D,
                          const std::string& pre, bool tr, bool swapBias,
                          const std::string& qkvgWName, const std::string& biasPad16WName) {
  if (!enabled() || !fp8Tensor() || C != 384 || heads != 12 || D != 32) return false;
  if (!MASK_ALL_ONES && mask) return false;
  if (hasW(pre + ".gatingQueryBias") || hasW(pre + ".outputProjectionBias")) return false;
  const size_t pairs = (size_t)n * n;
  int glo, ghi; mg::myShare(pair, n, 1, glo, ghi);
  if (glo != 0 || ghi != n) return false;
  const bool lean = shortPair(pairs, C);
  const int Wd = 384, NK = (n + 63) / 64 * 64, stride = (n + 7) / 8 * 8;
  const size_t perRow = (size_t)NK * Wd * 5;
  size_t maxR = lean ? std::min<size_t>(n, 1536) : (size_t)n;
  size_t R = std::max<size_t>(1, std::min<size_t>(n, leverRows("sm89.grid8.rows", perRow, maxR, spareKept(cardBytes(), 16))));

  const W8& wq = getWeight8_128x64(qkvgWName + ".sm89.qkvg8", Wh(qkvgWName), C, 4 * Wd, 32.f);
  const float scale = 1.f / sqrtf((float)D);
  const float qScaleLog2e = scale * 1.4426950408889634f;
  half* bias = scratch<half>("sm89.g.bias", (size_t)heads * n * stride);
  const size_t allocRows = std::min(R, (size_t)n);
  F8* Q8  = scratch<F8>("sm89.g.q8",  allocRows * n * Wd);
  F8* K8  = scratch<F8>("sm89.g.k8",  allocRows * n * Wd);
  F8* Vt8 = scratch<F8>("sm89.g.vt8", allocRows * Wd * NK);
  F8* G8  = scratch<F8>("sm89.g.g8",  allocRows * n * Wd);
  F8* g8  = scratch<F8>("sm89.g.out8", allocRows * n * Wd);

  if (R == (size_t)n) {
    const WB8& wb = getBiasW8PerHead(biasPad16WName, C);
    launchLnQkvgBias8_384(PAIR16, tr, tr && swapBias, true, pair,
                          W(pre + ".actNormScale"), W(pre + ".actNormOffset"),
                          wq.wt, wb.wt, wb.inv, Q8, K8, Vt8, G8, bias,
                          n, NK, heads, stride, 0, (size_t)n,
                          wq.inv / XN_SCALE, qScaleLog2e, STREAM);
    const bool trOut = tr && !RESIDUAL_UNTRANSPOSED;
    launchFlash8PreQV2(Q8, K8, Vt8, G8, bias, stride, g8, n, NK, heads, (size_t)n, trOut, STREAM);
    gridOutAdd8(g8, into(pair), pairs, Wd, C, pre + ".outputProjection");
    if (lean) releaseScratch({ "sm89.g.q8", "sm89.g.k8", "sm89.g.vt8", "sm89.g.g8", "sm89.g.out8", "sm89.g.bias" });
    return true;
  }

  F8* norm8 = scratch<F8>("sm89.g.norm8", pairs * C);
  launchLnNormHeads8_384(PAIR16, pair, W(pre + ".actNormScale"), W(pre + ".actNormOffset"),
                         Wh(biasPad16WName), norm8, bias, n, heads, stride, tr, tr && swapBias, STREAM);

  for (size_t r0 = 0; r0 < (size_t)n; r0 += R) {
    size_t rows = std::min(R, (size_t)n - r0), prs = rows * n;
    const bool trOut = tr && !RESIDUAL_UNTRANSPOSED && r0 == 0 && rows == (size_t)n;
    const bool trChunk = tr && !RESIDUAL_UNTRANSPOSED && !trOut;
    launchGridQkvg8_384(norm8 + r0 * n * C, wq.wt, Q8, K8, Vt8, G8, n, NK, rows, wq.inv / XN_SCALE, qScaleLog2e, STREAM);
    launchFlash8PreQV2(Q8, K8, Vt8, G8, bias, stride, g8, n, NK, heads, rows, trOut, STREAM);
    if (trChunk) gridOutAdd8TrCol(g8, into(pair), n, r0, rows, Wd, C, pre + ".outputProjection");
    else gridOutAdd8(g8, pairRow(into(pair), r0 * n, C), prs, Wd, C, pre + ".outputProjection");
  }
  if (lean) releaseScratch({ "sm89.g.norm8", "sm89.g.q8", "sm89.g.k8", "sm89.g.vt8", "sm89.g.g8", "sm89.g.out8", "sm89.g.bias" });
  return true;
}

// Complete fused 16-bit Grid Attention pipeline for C=384, heads=12, D=32 (eliminates norm+raw DRAM!)
inline bool gridAttnH16_384(float* pair, const float* mask, int n, int C, int heads, int D,
                            const std::string& pre, bool tr, bool swapBias,
                            const std::string& qkvgWName, const std::string& biasPad16WName) {
  if (!enabled() || fp8Tensor() || !PAIR16 || C != 384 || heads != 12 || D != 32) return false;
  if (!MASK_ALL_ONES && mask) return false;
  if (hasW(pre + ".gatingQueryBias") || hasW(pre + ".outputProjectionBias")) return false;
  const size_t pairs = (size_t)n * n;
  const bool lean = shortPair(pairs, C);
  if (n > 1536) return false;
  int glo, ghi; mg::myShare(pair, n, 1, glo, ghi);
  if (glo != 0 || ghi != n) return false;
  const int Wd = 384, stride = (n + 7) / 8 * 8;
  const size_t perRow = (size_t)n * 5 * Wd * 2;
  if (leverRows("sm89.grid16.rows", perRow, (size_t)n, spareKept(cardBytes(), 16)) < (size_t)n) return false;
  const half* wq = getWeightH16_128x32(qkvgWName + ".sm89.qkvgh16", Wh(qkvgWName), C, 4 * Wd);
  half* qkvg = scratch<half>("grid.qkvg", (pairs + 128) * 4 * Wd);
  half* bias = scratch<half>("grid.bias", (size_t)heads * n * stride);
  __nv_bfloat16* g16 = scratch<__nv_bfloat16>("grid.gathered", pairs * Wd);
  launchLnQkvgBiasH16_384(true, tr, tr && swapBias, true, pair,
                          W(pre + ".actNormScale"), W(pre + ".actNormOffset"),
                          wq, Wh(biasPad16WName), qkvg, bias, n, heads, stride, 0, (size_t)n, STREAM);
  const float scale = 1.f / sqrtf((float)D);
  const bool trOut = tr && !RESIDUAL_UNTRANSPOSED;
  launchFlash16_D32(true, qkvg, bias, stride, g16, n, heads, (size_t)n, scale, trOut, nullptr, STREAM);
  linear<__nv_bfloat16, __nv_bfloat16>(g16, reinterpret_cast<__nv_bfloat16*>(into(pair)), pairs, Wd, C, pre + ".outputProjection", false, 1.f);
  if (lean) releaseScratch({ "grid.qkvg", "grid.bias", "grid.gathered" });
  return true;
}

// Complete 8-bit Diffusion Attention block: quant(x) -> diffQkvg8 -> flash8_D48_Out8 -> Transition2
inline bool diffAttn8_D48(const half* x, half* att, const half* bias, int stride, const float* qBias,
                          int n, int NS, const std::string& B, const std::string& wqName, float outAlpha) {
  if (!enabled() || !fp8Tensor() || n <= 0 || NS <= 0) return false;
  const int C = 768, W = 768, NK = (n + 63) / 64 * 64;
  const size_t rows = (size_t)NS * n;
  const W8& wq = getWeight8_128x64(wqName + ".sm89.d8", Wh(wqName), C, 4 * W, 32.f);
  const W8& w2 = getWeight8_128x64(B + ".Transition2.sm89.d8", Wh(B + ".Transition2"), W, C, 32.f);
  F8* x8  = scratch<F8>("sm89.diff.x8",  rows * C);
  F8* Q8  = scratch<F8>("sm89.diff.q8",  rows * W);
  F8* K8  = scratch<F8>("sm89.diff.k8",  rows * W);
  F8* Vt8 = scratch<F8>("sm89.diff.vt8", (size_t)NS * W * NK);
  F8* G8  = scratch<F8>("sm89.diff.g8a", rows * W);
  F8* o8  = scratch<F8>("sm89.diff.o8",  rows * W);
  launchQuantHalfToF8(x, x8, rows * C, 1.f, STREAM);
  const float qScaleLog2e = (1.f / sqrtf(48.f)) * 1.4426950408889634f;
  launchDiffQkvg8_768(x8, wq.wt, qBias, Q8, K8, Vt8, G8, n, NK, NS, wq.inv, qScaleLog2e, STREAM);
  launchFlash8_D48_Out8(Q8, K8, Vt8, G8, bias, stride, o8, n, NK, 16, NS, STREAM);
  launchDiffGemm8(o8, w2.wt, att, rows, W, C, w2.inv * outAlpha, STREAM);
  return true;
}

// Diffusion high-throughput GEMM wrappers (C=768, I=1536)
inline bool diffLinearH16(const half* X, half* Y, size_t rows, int K, int N, const std::string& wname, float alpha = 1.f) {
  if (!enabled() || (K != 768 && K != 1536) || (N % 128) != 0 || rows == 0) return false;
  const half* w = getWeightH16_128x32(wname + ".sm89.dh16", Wh(wname), K, N);
  launchDiffGemmH16(X, w, Y, rows, K, N, alpha, STREAM);
  return true;
}
inline bool diffTransUpH16(const half* xn, half* gated, size_t rows, int C, int I, const std::string& pre, const std::string& w1name) {
  if (!enabled() || C != 768 || (I % 64) != 0 || rows == 0) return false;
  const half* w = getTransUpH16(pre + ".diff", w1name, C, I);
  launchTransUpH16_768(xn, w, gated, rows, I, STREAM);
  return true;
}
inline bool diffLinear8(const half* X, half* Y, size_t rows, int K, int N, const std::string& wname, float alpha = 1.f) {
  if (!enabled() || !fp8Tensor() || (K != 768 && K != 1536) || (N % 128) != 0 || rows == 0) return false;
  const W8& w = getWeight8_128x64(wname + ".sm89.d8", Wh(wname), K, N, 32.f);
  F8* X8 = scratch<F8>("sm89.diff.x8", rows * K);
  launchQuantHalfToF8(X, X8, rows * K, 1.f, STREAM);
  launchDiffGemm8(X8, w.wt, Y, rows, K, N, w.inv * alpha, STREAM);
  return true;
}
inline bool diffFfn8(const half* tn, half* proj, size_t rows, int C, int I, const std::string& B, const std::string& w1name) {
  if (!enabled() || !fp8Tensor() || C != 768 || I != 1536 || rows == 0) return false;
  const W8& w1 = getTransUp8(B + ".diff", w1name, C, I);
  const W8& w2 = getWeight8_128x64(B + ".ffwTransition2.sm89.d8", Wh(B + ".ffwTransition2"), I, C, 16.f);
  F8* X8 = scratch<F8>("sm89.diff.x8", rows * C);
  F8* G8 = scratch<F8>("sm89.diff.g8", rows * I);
  launchQuantHalfToF8(tn, X8, rows * C, 1.f, STREAM);
  launchTransUp8_768(X8, w1.wt, G8, rows, I, w1.inv, 1.f, STREAM);
  launchDiffGemm8(G8, w2.wt, proj, rows, I, C, w2.inv, STREAM);
  return true;
}

}  // namespace sm89
