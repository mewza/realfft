/*-----------------------------------------------------------------------------*\
**   fftreal_neon.h -- the FFTReal<float> real FFT on arm64 NEON (2026-11-30)  **
**   FFTReal v2.8 -- Real/Complex Forward and Inverse Fast Fourier Transform   **
**   © 2021-2026 Dmitry Boldyrev. All rights reserved.                         **
**                                                                             **
**   User: "can you optimize FFTReal to be better than vdsp?" -> "Yes,         **
**   integrate it". N real samples = N/2 complex (z[n] = x[2n] + i x[2n+1]),   **
**   radix-4 then radix-8 Stockham passes (no bit reversal), split re/im,      **
**   4-wide NEON; the input deinterleave is fused into the first pass and      **
**   the output interleave into the last inverse pass. Output = FFTReal's      **
**   packed layout, unscaled both ways (do_fft = DFT, do_ifft = N x):          **
**   f[0..N/2] = Re X_k, f[N/2 + k] = -Im X_k (k = 1..N/2-1).                  **
**                                                                             **
**   Measured (M-series, fwd + inv): 2.0-2.3x the old FFTReal NEON path, vDSP  **
**   x1.04 at N 2048, x0.93 at 4096, x0.77 at 8192; error vs a double DFT      **
**   -137..-139 dB (old FFTReal -136.6..-138.6, vDSP -134.4..-138.8).          **
**   Fused radix-16 passes spill the 32 NEON registers (slower: not used).     **
\*-----------------------------------------------------------------------------*/
#pragma once
#include <arm_neon.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifndef FFTREAL_NEON_PAD
#define FFTREAL_NEON_PAD 48      // floats between the work arrays: breaks the 2^k cache-set aliasing
#endif

namespace fftreal_neon {

class RealFFT
{
public:
    static constexpr int kMinN = 64;                      // N >= 64 (the first pass runs 4 butterflies at a time)
    static bool supports(int n) { return n >= kMinN && (n & (n - 1)) == 0; }

    explicit RealFFT(int n) { init(n); }
    ~RealFFT() { std::free(m_mem); }
    RealFFT(const RealFFT &) = delete; RealFFT &operator=(const RealFFT &) = delete;
    int size() const { return N; }

    // x (N real) -> f (packed); x == f allowed
    void forward(const float *x, float *f)
    {
        float *ar = m_ar, *ai = m_ai, *br = m_br, *bi = m_bi;
        pass1(x, ar, ai, M);
        for (size_t i = 1; i < m_st.size(); i++) {
            const Stage &g = m_st[i];
            if (g.r == 8) passR8<false, false>(ar, ai, br, bi, nullptr, g.n, g.s, (int)i);
            else if (g.r == 4) passS<false>(ar, ai, br, bi, g.n, g.s, (int)i);
            else pass2(ar, ai, br, bi, g.s);
            std::swap(ar, br); std::swap(ai, bi);
        }
        post(ar, ai, f);
    }
    // f (packed) -> x (N real, = N x the original); f is not modified; x == f allowed
    void inverse(const float *f, float *x)
    {
        float *ar = m_ar, *ai = m_ai, *br = m_br, *bi = m_bi;
        pre(f, ar, ai);
        const size_t last = m_st.size() - 1;
        for (size_t i = 0; i < m_st.size(); i++) {
            const Stage &g = m_st[i];
            if (i == last) {                                      // the last pass writes the interleaved real output
                if (g.r == 8) passR8<true, true>(ar, ai, nullptr, nullptr, x, g.n, g.s, (int)i);
                else if (g.r == 4) passLastOut(ar, ai, x, g.s);
                else pass2Out(ar, ai, x, g.s);
                return;
            }
            if (g.r == 8) passR8<true, false>(ar, ai, br, bi, nullptr, g.n, g.s, (int)i);
            else if (g.r == 4) passS<true>(ar, ai, br, bi, g.n, g.s, (int)i);
            else pass2(ar, ai, br, bi, g.s);
            std::swap(ar, br); std::swap(ai, bi);
        }
    }

private:
    struct Stage { int r, n, s; };
    int N = 0, M = 0;
    float *m_mem = nullptr, *m_ar = nullptr, *m_ai = nullptr, *m_br = nullptr, *m_bi = nullptr, *m_pc = nullptr, *m_ps = nullptr;
    std::vector<Stage> m_st;                              // radix 4 (s = 1), then radix 8 while it fits, then 4 / 2
    std::vector<int> m_twOff;                             // per stage: its tables (w_k re, w_k im for k = 1..r-1, m each)
    std::vector<float> m_tw, m_hc, m_hs;                  // m_hc / m_hs = cos / sin (2 pi k / N) / 2 (post)

    static inline void st2(float *p, float32x4_t a, float32x4_t b) { float32x4x2_t t; t.val[0] = a; t.val[1] = b; vst2q_f32(p, t); }
    static inline float32x4_t rev(float32x4_t v) { const float32x4_t r = vrev64q_f32(v); return vextq_f32(r, r, 2); }

    void init(int n)
    {
        N = n; M = n / 2;
        void *mem = nullptr;
        if (posix_memalign(&mem, 64, sizeof(float) * (size_t)(6 * M + 8 * FFTREAL_NEON_PAD + 64)) != 0) mem = nullptr;
        m_mem = (float *)mem;
        const int P = FFTREAL_NEON_PAD;
        m_ar = m_mem; m_ai = m_ar + M + P; m_br = m_ai + M + 2 * P; m_bi = m_br + M + 3 * P; m_pc = m_bi + M + P; m_ps = m_pc + M + P;
        m_hc.resize(M); m_hs.resize(M);
        for (int k = 0; k < M; k++) {
            const double a = 2.0 * M_PI * k / N, c = std::cos(a), s = std::sin(a);
            m_pc[k] = (float)c; m_ps[k] = (float)s; m_hc[k] = (float)(0.5 * c); m_hs[k] = (float)(0.5 * s);
        }
        int nn = M, ss = 1;
        m_st.push_back({ 4, nn, ss }); nn >>= 2; ss <<= 2;
        while (nn > 1) { const int r = nn >= 8 ? 8 : nn; m_st.push_back({ r, nn, ss }); nn /= r; ss *= r; }
        for (auto &g : m_st) {
            const int m = g.n / g.r; m_twOff.push_back((int)m_tw.size());
            const size_t o = m_tw.size(); m_tw.resize(o + 2 * (size_t)(g.r - 1) * m);
            for (int p = 0; p < m; p++) for (int j = 1; j < g.r; j++) {
                const double a = -2.0 * M_PI * j * p / g.n;
                m_tw[o + (2 * (j - 1)) * m + p] = (float)std::cos(a); m_tw[o + (2 * (j - 1) + 1) * m + p] = (float)std::sin(a);
            }
        }
    }

    // radix-4 butterfly; INV = +i rotation (the conjugate transform)
    template <bool INV>
    static inline void bfly(float32x4_t ar, float32x4_t ai, float32x4_t br, float32x4_t bi, float32x4_t cr, float32x4_t ci,
                            float32x4_t dr, float32x4_t di, float32x4_t &o0r, float32x4_t &o0i, float32x4_t &o1r, float32x4_t &o1i,
                            float32x4_t &o2r, float32x4_t &o2i, float32x4_t &o3r, float32x4_t &o3i)
    {
        const float32x4_t pr = vaddq_f32(ar, cr), pi = vaddq_f32(ai, ci), mr = vsubq_f32(ar, cr), mi = vsubq_f32(ai, ci);
        const float32x4_t qr = vaddq_f32(br, dr), qi = vaddq_f32(bi, di), nr = vsubq_f32(br, dr), ni = vsubq_f32(bi, di);
        o0r = vaddq_f32(pr, qr); o0i = vaddq_f32(pi, qi);
        o2r = vsubq_f32(pr, qr); o2i = vsubq_f32(pi, qi);
        if (!INV) { o1r = vaddq_f32(mr, ni); o1i = vsubq_f32(mi, nr); o3r = vsubq_f32(mr, ni); o3i = vaddq_f32(mi, nr); }
        else      { o1r = vsubq_f32(mr, ni); o1i = vaddq_f32(mi, nr); o3r = vaddq_f32(mr, ni); o3i = vsubq_f32(mi, nr); }
    }
    template <bool INV>
    static inline void cmul(float32x4_t &r, float32x4_t &i, float32x4_t wr, float32x4_t wi)
    {
        const float32x4_t t = r;
        if (!INV) { r = vfmsq_f32(vmulq_f32(r, wr), i, wi); i = vfmaq_f32(vmulq_f32(i, wr), t, wi); }
        else      { r = vfmaq_f32(vmulq_f32(r, wr), i, wi); i = vfmsq_f32(vmulq_f32(i, wr), t, wi); }
    }

    // forward stage 0 (s = 1): reads the interleaved real input, vector over p, outputs y[4p + k] via vst4
    void pass1(const float *x, float *yr, float *yi, int n)
    {
        const int m = n / 4; const float *T = &m_tw[m_twOff[0]];
        for (int p = 0; p < m; p += 4) {
            const float32x4x2_t A = vld2q_f32(x + 2 * p), B = vld2q_f32(x + 2 * (p + m)), C = vld2q_f32(x + 2 * (p + 2 * m)), D = vld2q_f32(x + 2 * (p + 3 * m));
            float32x4x4_t R, I;
            bfly<false>(A.val[0], A.val[1], B.val[0], B.val[1], C.val[0], C.val[1], D.val[0], D.val[1],
                        R.val[0], I.val[0], R.val[1], I.val[1], R.val[2], I.val[2], R.val[3], I.val[3]);
            cmul<false>(R.val[1], I.val[1], vld1q_f32(T + p), vld1q_f32(T + m + p));
            cmul<false>(R.val[2], I.val[2], vld1q_f32(T + 2 * m + p), vld1q_f32(T + 3 * m + p));
            cmul<false>(R.val[3], I.val[3], vld1q_f32(T + 4 * m + p), vld1q_f32(T + 5 * m + p));
            vst4q_f32(yr + 4 * p, R); vst4q_f32(yi + 4 * p, I);
        }
    }
    // radix-4 pass: s == 1 (vector over p, vst4) or s >= 4 (twiddles per p broadcast, vector over q)
    template <bool INV>
    void passS(const float *xr, const float *xi, float *yr, float *yi, int n, int s, int pi)
    {
        const int m = n / 4; const float *T = &m_tw[m_twOff[pi]];
        if (s == 1) {
            for (int p = 0; p < m; p += 4) {
                float32x4x4_t R, I;
                bfly<INV>(vld1q_f32(xr + p), vld1q_f32(xi + p), vld1q_f32(xr + p + m), vld1q_f32(xi + p + m),
                          vld1q_f32(xr + p + 2 * m), vld1q_f32(xi + p + 2 * m), vld1q_f32(xr + p + 3 * m), vld1q_f32(xi + p + 3 * m),
                          R.val[0], I.val[0], R.val[1], I.val[1], R.val[2], I.val[2], R.val[3], I.val[3]);
                cmul<INV>(R.val[1], I.val[1], vld1q_f32(T + p), vld1q_f32(T + m + p));
                cmul<INV>(R.val[2], I.val[2], vld1q_f32(T + 2 * m + p), vld1q_f32(T + 3 * m + p));
                cmul<INV>(R.val[3], I.val[3], vld1q_f32(T + 4 * m + p), vld1q_f32(T + 5 * m + p));
                vst4q_f32(yr + 4 * p, R); vst4q_f32(yi + 4 * p, I);
            }
            return;
        }
        const int sm = s * m;
        for (int p = 0; p < m; p++) {
            const float32x4_t w1r = vdupq_n_f32(T[p]), w1i = vdupq_n_f32(T[m + p]), w2r = vdupq_n_f32(T[2 * m + p]), w2i = vdupq_n_f32(T[3 * m + p]);
            const float32x4_t w3r = vdupq_n_f32(T[4 * m + p]), w3i = vdupq_n_f32(T[5 * m + p]);
            const float *a_r = xr + s * p, *a_i = xi + s * p;
            float *y0r = yr + 4 * s * p, *y0i = yi + 4 * s * p;
            for (int q = 0; q < s; q += 4) {
                float32x4_t o0r, o0i, o1r, o1i, o2r, o2i, o3r, o3i;
                bfly<INV>(vld1q_f32(a_r + q), vld1q_f32(a_i + q), vld1q_f32(a_r + sm + q), vld1q_f32(a_i + sm + q),
                          vld1q_f32(a_r + 2 * sm + q), vld1q_f32(a_i + 2 * sm + q), vld1q_f32(a_r + 3 * sm + q), vld1q_f32(a_i + 3 * sm + q),
                          o0r, o0i, o1r, o1i, o2r, o2i, o3r, o3i);
                if (p) { cmul<INV>(o1r, o1i, w1r, w1i); cmul<INV>(o2r, o2i, w2r, w2i); cmul<INV>(o3r, o3i, w3r, w3i); }
                vst1q_f32(y0r + q, o0r); vst1q_f32(y0i + q, o0i);
                vst1q_f32(y0r + s + q, o1r); vst1q_f32(y0i + s + q, o1i);
                vst1q_f32(y0r + 2 * s + q, o2r); vst1q_f32(y0i + 2 * s + q, o2i);
                vst1q_f32(y0r + 3 * s + q, o3r); vst1q_f32(y0i + 3 * s + q, o3i);
            }
        }
    }
    // radix-8 pass, s >= 4, vector over q: 8-point DFT = DFT4(even) / DFT4(odd) + W8 rotations
    template <bool INV, bool OUT>
    void passR8(const float *xr, const float *xi, float *yr, float *yi, float *xo, int n, int s, int pi)
    {
        const int m = n / 8, sm = s * m; const float *T = &m_tw[m_twOff[pi]];
        const float32x4_t r2 = vdupq_n_f32(0.70710678118654752f);
        for (int p = 0; p < m; p++) {
            const float *b_r = xr + s * p, *b_i = xi + s * p;
            const int ob = 8 * s * p;
            for (int q = 0; q < s; q += 4) {
                float32x4_t Er[4], Ei[4], Or[4], Oi[4];
                const float *pr = b_r + q, *pim = b_i + q;
                bfly<INV>(vld1q_f32(pr), vld1q_f32(pim), vld1q_f32(pr + 2 * sm), vld1q_f32(pim + 2 * sm),
                          vld1q_f32(pr + 4 * sm), vld1q_f32(pim + 4 * sm), vld1q_f32(pr + 6 * sm), vld1q_f32(pim + 6 * sm),
                          Er[0], Ei[0], Er[1], Ei[1], Er[2], Ei[2], Er[3], Ei[3]);
                bfly<INV>(vld1q_f32(pr + sm), vld1q_f32(pim + sm), vld1q_f32(pr + 3 * sm), vld1q_f32(pim + 3 * sm),
                          vld1q_f32(pr + 5 * sm), vld1q_f32(pim + 5 * sm), vld1q_f32(pr + 7 * sm), vld1q_f32(pim + 7 * sm),
                          Or[0], Oi[0], Or[1], Oi[1], Or[2], Oi[2], Or[3], Oi[3]);
                {   // O_k *= W8^k (forward W8 = e^-i pi/4; inverse its conjugate)
                    const float32x4_t a = Or[1], b = Oi[1], c = Or[2], d = Oi[2], e = Or[3], g = Oi[3];
                    if (!INV) {
                        Or[1] = vmulq_f32(r2, vaddq_f32(a, b)); Oi[1] = vmulq_f32(r2, vsubq_f32(b, a));
                        Or[2] = d; Oi[2] = vnegq_f32(c);
                        Or[3] = vmulq_f32(r2, vsubq_f32(g, e)); Oi[3] = vnegq_f32(vmulq_f32(r2, vaddq_f32(e, g)));
                    } else {
                        Or[1] = vmulq_f32(r2, vsubq_f32(a, b)); Oi[1] = vmulq_f32(r2, vaddq_f32(a, b));
                        Or[2] = vnegq_f32(d); Oi[2] = c;
                        Or[3] = vnegq_f32(vmulq_f32(r2, vaddq_f32(e, g))); Oi[3] = vmulq_f32(r2, vsubq_f32(e, g));
                    }
                }
                float32x4_t Xr[8], Xi[8];
                for (int k = 0; k < 4; k++) {
                    Xr[k] = vaddq_f32(Er[k], Or[k]); Xi[k] = vaddq_f32(Ei[k], Oi[k]);
                    Xr[k + 4] = vsubq_f32(Er[k], Or[k]); Xi[k + 4] = vsubq_f32(Ei[k], Oi[k]);
                }
                if (p) for (int k = 1; k < 8; k++) cmul<INV>(Xr[k], Xi[k], vld1q_dup_f32(T + (2 * (k - 1)) * m + p), vld1q_dup_f32(T + (2 * (k - 1) + 1) * m + p));
                for (int k = 0; k < 8; k++) {
                    const int o = ob + q + s * k;
                    if (OUT) st2(xo + 2 * o, Xr[k], Xi[k]);
                    else { vst1q_f32(yr + o, Xr[k]); vst1q_f32(yi + o, Xi[k]); }
                }
            }
        }
    }
    // the last inverse radix-4 pass (n = 4, unit twiddles), writing the interleaved real output
    static void passLastOut(const float *xr, const float *xi, float *x, int s)
    {
        for (int q = 0; q < s; q += 4) {
            float32x4_t o0r, o0i, o1r, o1i, o2r, o2i, o3r, o3i;
            bfly<true>(vld1q_f32(xr + q), vld1q_f32(xi + q), vld1q_f32(xr + s + q), vld1q_f32(xi + s + q),
                       vld1q_f32(xr + 2 * s + q), vld1q_f32(xi + 2 * s + q), vld1q_f32(xr + 3 * s + q), vld1q_f32(xi + 3 * s + q),
                       o0r, o0i, o1r, o1i, o2r, o2i, o3r, o3i);
            st2(x + 2 * q, o0r, o0i); st2(x + 2 * (s + q), o1r, o1i);
            st2(x + 2 * (2 * s + q), o2r, o2i); st2(x + 2 * (3 * s + q), o3r, o3i);
        }
    }
    // radix-2 pass (n = 2, unit twiddle)
    static void pass2(const float *xr, const float *xi, float *yr, float *yi, int s)
    {
        for (int q = 0; q < s; q += 4) {
            const float32x4_t ar = vld1q_f32(xr + q), ai = vld1q_f32(xi + q), br = vld1q_f32(xr + s + q), bi = vld1q_f32(xi + s + q);
            vst1q_f32(yr + q, vaddq_f32(ar, br)); vst1q_f32(yi + q, vaddq_f32(ai, bi));
            vst1q_f32(yr + s + q, vsubq_f32(ar, br)); vst1q_f32(yi + s + q, vsubq_f32(ai, bi));
        }
    }
    static void pass2Out(const float *xr, const float *xi, float *x, int s)
    {
        for (int q = 0; q < s; q += 4) {
            const float32x4_t ar = vld1q_f32(xr + q), ai = vld1q_f32(xi + q), br = vld1q_f32(xr + s + q), bi = vld1q_f32(xi + s + q);
            st2(x + 2 * q, vaddq_f32(ar, br), vaddq_f32(ai, bi));
            st2(x + 2 * (s + q), vsubq_f32(ar, br), vsubq_f32(ai, bi));
        }
    }

    // Z (complex FFT of the even / odd split) -> X_k in the packed layout
    void post(const float *zr, const float *zi, float *f)
    {
        f[0] = zr[0] + zi[0]; f[M] = zr[0] - zi[0];
        const float32x4_t h = vdupq_n_f32(0.5f);
        int k = 1;
        for (; k + 4 <= M / 2 + 1; k += 4) {                          // k..k+3 and their mirrors j = M-k .. M-k-3
            const int j = M - k - 3;
            const float32x4_t zkr = vld1q_f32(zr + k), zki = vld1q_f32(zi + k);
            const float32x4_t zjr = rev(vld1q_f32(zr + j)), zji = rev(vld1q_f32(zi + j));
            const float32x4_t A = vaddq_f32(zkr, zjr), B = vsubq_f32(zki, zji), C = vaddq_f32(zki, zji), D = vsubq_f32(zjr, zkr);
            const float32x4_t hc = vld1q_f32(&m_hc[k]), hs = vld1q_f32(&m_hs[k]);
            const float32x4_t hA = vmulq_f32(h, A), hB = vmulq_f32(h, B);
            const float32x4_t xkr  = vfmaq_f32(vfmaq_f32(hA, hc, C), hs, D);              //  Re X_k
            const float32x4_t nxki = vfmsq_f32(vfmsq_f32(vmulq_f32(hs, C), hc, D), h, B); // -Im X_k
            const float32x4_t xjr  = vfmsq_f32(vfmsq_f32(hA, hc, C), hs, D);              //  Re X_j
            const float32x4_t nxji = vfmaq_f32(vfmsq_f32(hB, hc, D), hs, C);              // -Im X_j
            vst1q_f32(f + k, xkr); vst1q_f32(f + M + k, nxki);
            vst1q_f32(f + j, rev(xjr)); vst1q_f32(f + M + j, rev(nxji));
        }
        for (; k <= M / 2; k++) {
            const int j = M - k;
            const float er = 0.5f * (zr[k] + zr[j]), ei = 0.5f * (zi[k] - zi[j]), orr = 0.5f * (zi[k] + zi[j]), oi = 0.5f * (zr[j] - zr[k]);
            const float c = m_pc[k], s = m_ps[k];
            f[k] = er + c * orr + s * oi; f[M + k] = -(ei + c * oi - s * orr);
            if (j != k) { f[j] = er - (c * orr + s * oi); f[M + j] = -((c * oi - s * orr) - ei); }
        }
    }
    // packed layout -> Z for the inverse complex FFT: Z_k = (X_k + conj X_j) + i W'_k (X_k - conj X_j), W'_k = e^{+2 pi i k / N}
    void pre(const float *f, float *zr, float *zi)
    {
        zr[0] = f[0] + f[M]; zi[0] = f[0] - f[M];
        int k = 1;
        for (; k + 4 <= M / 2 + 1; k += 4) {
            const int j = M - k - 3;
            const float32x4_t xkr = vld1q_f32(f + k), nk = vld1q_f32(f + M + k);
            const float32x4_t xjr = rev(vld1q_f32(f + j)), nj = rev(vld1q_f32(f + M + j));
            const float32x4_t pr = vaddq_f32(xkr, xjr), pi = vsubq_f32(nj, nk), qr = vsubq_f32(xkr, xjr), nqi = vaddq_f32(nk, nj);
            const float32x4_t c = vld1q_f32(m_pc + k), s = vld1q_f32(m_ps + k);
            vst1q_f32(zr + k, vfmsq_f32(vfmaq_f32(pr, c, nqi), s, qr));
            vst1q_f32(zi + k, vfmaq_f32(vfmaq_f32(pi, c, qr), s, nqi));
            vst1q_f32(zr + j, rev(vfmaq_f32(vfmsq_f32(pr, c, nqi), s, qr)));
            vst1q_f32(zi + j, rev(vsubq_f32(vfmaq_f32(vmulq_f32(c, qr), s, nqi), pi)));
        }
        for (; k <= M / 2; k++) {
            const int j = M - k;
            const float xkr = f[k], xki = -f[M + k], xjr = f[j], xji = -f[M + j];
            const float pr = xkr + xjr, pi = xki - xji, qr = xkr - xjr, qi = xki + xji, c = m_pc[k], s = m_ps[k];
            zr[k] = pr - (c * qi + s * qr); zi[k] = pi + (c * qr - s * qi);
            if (j != k) { zr[j] = pr + c * qi + s * qr; zi[j] = -pi + (c * qr - s * qi); }
        }
    }
};

} // namespace fftreal_neon
