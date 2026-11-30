/*-----------------------------------------------------------------------------*\
**   fftreal_lanes.h -- FFTReal<simd_float4 / simd_float8>: the real FFT on    **
**   lane vectors (each lane an independent transform, no shuffles).           **
**                                                                             **
**   2026-11-30 (user: "how is it that pffft is winning in float8?" / "you     **
**   better get me faster speed than pffft"). FFTPACK's real radix-4 passes    **
**   (radf4 / radb4, the algorithm pffft is built on) with:                    **
**     - one radix-8 stage at ido = 1 for an odd log2 N, so there is never a   **
**       radix-2 pass (5 memory passes at N = 2048, 6 at 8192);                **
**     - twiddles applied as lifting rotations: 3 fused multiply-adds          **
**       (t = tan(th/2), s = sin th) instead of 2 mul + 2 fma; the third       **
**       twiddle is taken as th - pi/2 plus a free quarter turn, so |t| <= 1;  **
**     - no bit reversal; FFTReal's packed layout is written by the last       **
**       forward stage and read by the first inverse stage; the inverse's      **
**       1 / N goes into its last stage.                                       **
**   Layout as everywhere in FFTReal: f[0..N/2] = Re X_k, f[N/2 + k] = -Im X_k **
**   (k = 1..N/2-1); forward = DFT, inverse = N x (or x with do_scale).        **
**                                                                             **
**   Measured, M1 Pro, 8 lanes, forward + inverse, against 8 pffft transforms  **
**   on planar data: x1.4-2.0 at N <= 512, x1.2 at 1024, x1.0 at 2048, x0.83   **
**   at 4096 / 8192 (8 interleaved lanes no longer fit L1 there; cache         **
**   blocking, depth-first evaluation and DC ZVA were all measured slower      **
**   than these plain sequential passes). Against pffft used as a drop-in for  **
**   simd_float8 data (de-interleave + pack): x1.2-2.4 at every size.          **
**   Error vs an exact FFT: -136..-141 dB (the previous lanes path: -136..-140)**
**                                                                             **
**   FFTPACK: Copyright (c) 2004 the University Corporation for Atmospheric    **
**   Research ("UCAR"). All rights reserved. Developed by NCAR's Computational **
**   and Information Systems Laboratory, UCAR, www.cisl.ucar.edu.              **
**   Redistribution and use of the Software in source and binary forms, with   **
**   or without modification, is permitted provided that the following         **
**   conditions are met: neither the names of NCAR's Computational and         **
**   Information Systems Laboratory, the University Corporation for            **
**   Atmospheric Research, nor the names of its sponsors or contributors may   **
**   be used to endorse or promote products derived from this Software         **
**   without specific prior written permission; redistributions of source      **
**   code must retain the above copyright notices, this list of conditions,    **
**   and the disclaimer below; redistributions in binary form must reproduce   **
**   the above copyright notice, this list of conditions, and the disclaimer   **
**   below in the documentation and/or other materials provided with the       **
**   distribution. THIS SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY  **
**   KIND, EXPRESS OR IMPLIED, INCLUDING, BUT NOT LIMITED TO THE WARRANTIES OF **
**   MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN **
**   NO EVENT SHALL THE CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY    **
**   CLAIM, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL         **
**   DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR     **
**   OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE **
**   USE OR OTHER DEALINGS WITH THE SOFTWARE.                                  **
\*-----------------------------------------------------------------------------*/
#pragma once
#include <cmath>
#include <vector>

#ifndef FFTREAL_LANES_LIFT
#define FFTREAL_LANES_LIFT 1      // 0 = plain (cos, sin) twiddles: 2 mul + 2 fma per rotation
#endif

namespace fftreal_lanes {

// Per-size tables: read-only after construction (one per size, shared by every FFTReal of that size).
template <class S>
struct Plan
{
    int N = 0, H = 0, nf = 0;
    int ip[16], ido[16], l1[16], tw[16];                       // per stage, in forward order (stage 0: ido = 1)
    std::vector<S> wa;                                         // per radix-4 twiddle: (tan(th/2), sin th), or (cos, sin) without LIFT

    static bool supports(int n) { return n >= 16 && (n & (n - 1)) == 0; }

    explicit Plan(int n) : N(n), H(n / 2), wa((size_t)n)
    {
        int lg = 0; while ((1 << lg) < N) lg++;
        int fac[16];                                           // FFTPACK factor order; odd log2: one 8 last = the ido = 1 stage (no twiddles)
        if (lg & 1) { for (int i = 0; i < (lg - 3) / 2; i++) fac[nf++] = 4; fac[nf++] = 8; }
        else for (int i = 0; i < lg / 2; i++) fac[nf++] = 4;
        int twoff[16];
        const double argh = 2.0 * 3.14159265358979323846 / N;  // FFTPACK rffti1
        int is = 0, L1 = 1;
        for (int k1 = 0; k1 < nf - 1; ++k1) {
            const int IP = fac[k1], L2 = L1 * IP, IDO = N / L2;
            twoff[k1] = is;
            int ld = 0;
            for (int j = 1; j < IP; ++j) {
                ld += L1; int i = is; const double argld = ld * argh; double fi = 0;
                for (int ii = 3; ii <= IDO; ii += 2) {
                    i += 2; fi += 1;
#if FFTREAL_LANES_LIFT
                    const double th = fi * argld - (j == 3 ? 3.14159265358979323846 / 2 : 0.0);
                    wa[i - 2] = (S)std::tan(th / 2); wa[i - 1] = (S)std::sin(th);
#else
                    wa[i - 2] = (S)std::cos(fi * argld); wa[i - 1] = (S)std::sin(fi * argld);
#endif
                }
                is += IDO;
            }
            L1 = L2;
        }
        twoff[nf - 1] = 0;
        int l2 = N;
        for (int s = 0; s < nf; ++s) { ip[s] = fac[nf - 1 - s]; l1[s] = l2 / ip[s]; ido[s] = N / l2; l2 = l1[s]; tw[s] = twoff[nf - 1 - s]; }
    }
};

// ---- stage 0 (ido = 1, no twiddles): reads the input at stride l1, writes contiguous halfcomplex blocks
// radix 8 (three stages): [X0, Re X1, Im X1, Re X2, Im X2, Re X3, Im X3, X4], X_j = sum a_m e^{-2 pi i j m / 8}
template <class V, class S>
static inline void first8(const V *__restrict cc, V *__restrict ch, int l1)
{
    const S q = (S)0.7071067811865475;
    for (int k = 0; k < l1; ++k) {
        const V a0 = cc[k], a1 = cc[l1 + k], a2 = cc[2 * l1 + k], a3 = cc[3 * l1 + k];
        const V a4 = cc[4 * l1 + k], a5 = cc[5 * l1 + k], a6 = cc[6 * l1 + k], a7 = cc[7 * l1 + k];
        const V s0 = a0 + a4, d0 = a0 - a4, s1 = a1 + a5, d1 = a1 - a5, s2 = a2 + a6, d2 = a2 - a6, s3 = a3 + a7, d3 = a3 - a7;
        const V e = s0 + s2, o = s1 + s3, t1 = q * (d1 - d3), t2 = q * (d1 + d3);
        V *h = ch + 8 * k;
        h[0] = e + o; h[7] = e - o;
        h[3] = s0 - s2; h[4] = s3 - s1;
        h[1] = d0 + t1; h[2] = -t2 - d2;
        h[5] = d0 - t1; h[6] = d2 - t2;
    }
}
template <class V, class S>
static inline void first4(const V *__restrict cc, V *__restrict ch, int l1)
{
    for (int k = 0; k < l1; ++k) {
        const V c1 = cc[k], c2 = cc[l1 + k], c3 = cc[2 * l1 + k], c4 = cc[3 * l1 + k];
        const V tr1 = c2 + c4, tr2 = c1 + c3;
        V *h = ch + 4 * k;
        h[0] = tr1 + tr2; h[3] = tr2 - tr1; h[1] = c1 - c3; h[2] = c4 - c2;
    }
}
// ---- the inverse's last stage (ido = 1): contiguous halfcomplex blocks -> the output at stride l1; SC: times mul (the 1 / N)
// a_m = X0 + (-1)^m X4 + 2 sum_j (Re_j cos(2 pi j m / 8) - Im_j sin(2 pi j m / 8))
template <class V, class S, bool SC>
static inline void last8(const V *__restrict cc, V *__restrict ch, int l1, S mul)
{
    const S q2 = SC ? (S)1.414213562373095 * mul : (S)1.414213562373095, two = SC ? (S)2 * mul : (S)2;
    for (int k = 0; k < l1; ++k) {
        const V *c = cc + 8 * k;
        V e = c[0] + c[7], o = c[0] - c[7];
        if constexpr (SC) { e = mul * e; o = mul * o; }
        const V R2 = two * c[3], I2 = two * c[4];
        const V Ssum = two * (c[1] + c[5]), Dd = two * (c[2] - c[6]);
        const V u = c[1] - c[5], v = c[2] + c[6], P = q2 * (u - v), Q = q2 * (u + v);
        const V ep = e + R2, em = e - R2, om = o - I2, op = o + I2;
        ch[k] = ep + Ssum; ch[4 * l1 + k] = ep - Ssum;
        ch[2 * l1 + k] = em - Dd; ch[6 * l1 + k] = em + Dd;
        ch[l1 + k] = om + P; ch[5 * l1 + k] = om - P;
        ch[3 * l1 + k] = op - Q; ch[7 * l1 + k] = op + Q;
    }
}
template <class V, class S, bool SC>
static inline void last4(const V *__restrict cc, V *__restrict ch, int l1, S mul)
{
    const S two = SC ? (S)2 * mul : (S)2;
    for (int k = 0; k < l1; ++k) {
        const V *c = cc + 4 * k;
        V tr1 = c[0] - c[3], tr2 = c[0] + c[3];
        if constexpr (SC) { tr1 = mul * tr1; tr2 = mul * tr2; }
        const V tr3 = two * c[1], tr4 = two * c[2];
        ch[k] = tr2 + tr3; ch[l1 + k] = tr1 - tr4; ch[2 * l1 + k] = tr2 - tr3; ch[3 * l1 + k] = tr1 + tr4;
    }
}

// FFTPACK position p (0-based: r0, Re1, Im1, ..., Re N/2) <-> packed: odd p = Re -> f[(p + 1) / 2]; even p > 0 = Im -> -f[H + p / 2]
// ---- forward radix 4 (ido >= 4). PK = the last stage (l1 = 1): writes the packed layout
template <class V, class S, bool PK>
static inline void radf4(int Hh, int ido, int l1, const V *__restrict cc, V *__restrict ch, const S *__restrict w1, const S *__restrict w2, const S *__restrict w3)
{
    const S hs = (S)0.7071067811865475;
    for (int k = 0; k < l1; ++k) {
        const V *c1 = cc + k * ido, *c2 = c1 + l1 * ido, *c3 = c2 + l1 * ido, *c4 = c3 + l1 * ido;
        V *h1 = ch + 4 * k * ido, *h2 = h1 + ido, *h3 = h2 + ido, *h4 = h3 + ido;
        auto re = [&](int j, int i, V v) { if constexpr (PK) ch[(j * ido + i + 1) >> 1] = v; else (j == 0 ? h1 : j == 1 ? h2 : j == 2 ? h3 : h4)[i] = v; };
        auto im = [&](int j, int i, V v) { if constexpr (PK) ch[Hh + ((j * ido + i) >> 1)] = -v; else (j == 0 ? h1 : j == 1 ? h2 : j == 2 ? h3 : h4)[i] = v; };
        {
            const V tr1 = c2[0] + c4[0], tr2 = c1[0] + c3[0];
            h1[0] = tr1 + tr2;                                 // (PK: h1 = ch, position 0 = DC)
            re(3, ido - 1, tr2 - tr1); re(1, ido - 1, c1[0] - c3[0]); im(2, 0, c4[0] - c2[0]);
        }
        for (int a = 1; a < ido - 1; a += 2) {
            const int rc = ido - 2 - a;
            const S wr1 = w1[a - 1], wi1 = w1[a], wr2 = w2[a - 1], wi2 = w2[a], wr3 = w3[a - 1], wi3 = w3[a];
#if FFTREAL_LANES_LIFT
            // (cr, ci) = (x, y) turned by -th: x1 = x + t y; ci = y - s x1; cr = x1 + t ci   (wr = t, wi = s)
            V cr2 = c2[a]; cr2 += wr1 * c2[a + 1]; V ci2 = c2[a + 1]; ci2 -= wi1 * cr2; cr2 += wr1 * ci2;
            V cr3 = c3[a]; cr3 += wr2 * c3[a + 1]; V ci3 = c3[a + 1]; ci3 -= wi2 * cr3; cr3 += wr2 * ci3;
            // third twiddle = th' + pi/2: (x, y) -> (y, -x) first; ny4 = -ci4
            V cr4 = c4[a + 1]; cr4 -= wr3 * c4[a]; V ny4 = c4[a]; ny4 += wi3 * cr4; cr4 -= wr3 * ny4;
            const V tr1 = cr2 + cr4, tr4 = cr4 - cr2, ti1 = ci2 - ny4, ti4 = ci2 + ny4;
#else
            V cr2 = wr1 * c2[a]; cr2 += wi1 * c2[a + 1]; V ci2 = wr1 * c2[a + 1]; ci2 -= wi1 * c2[a];      // (separate statements: fmul + fmla / fmls,
            V cr3 = wr2 * c3[a]; cr3 += wi2 * c3[a + 1]; V ci3 = wr2 * c3[a + 1]; ci3 -= wi2 * c3[a];      //  no dup + fneg of the twiddle)
            V cr4 = wr3 * c4[a]; cr4 += wi3 * c4[a + 1]; V ci4 = wr3 * c4[a + 1]; ci4 -= wi3 * c4[a];
            const V tr1 = cr2 + cr4, tr4 = cr4 - cr2, ti1 = ci2 + ci4, ti4 = ci2 - ci4;
#endif
            const V ti2 = c1[a + 1] + ci3, ti3 = c1[a + 1] - ci3, tr2 = c1[a] + cr3, tr3 = c1[a] - cr3;
            re(0, a, tr1 + tr2); re(3, rc, tr2 - tr1);
            im(0, a + 1, ti1 + ti2); im(3, rc + 1, ti1 - ti2);
            re(2, a, ti4 + tr3); re(1, rc, tr3 - ti4);
            im(2, a + 1, tr4 + ti3); im(1, rc + 1, tr4 - ti3);
        }
        {
            const V ti1 = -hs * (c2[ido - 1] + c4[ido - 1]), tr1 = hs * (c2[ido - 1] - c4[ido - 1]);
            re(0, ido - 1, tr1 + c1[ido - 1]); re(2, ido - 1, c1[ido - 1] - tr1);
            im(1, 0, ti1 - c3[ido - 1]); im(3, 0, ti1 + c3[ido - 1]);
        }
    }
}

// ---- inverse radix 4 (ido >= 4). PK = the first stage (l1 = 1): reads the packed layout
template <class V, class S, bool PK>
static inline void radb4(int Hh, int ido, int l1, const V *__restrict cc, V *__restrict ch, const S *__restrict w1, const S *__restrict w2, const S *__restrict w3)
{
    const S sqrt2 = (S)1.414213562373095, two = (S)2;
    for (int k = 0; k < l1; ++k) {
        const V *c1 = cc + 4 * k * ido, *c2 = c1 + ido, *c3 = c2 + ido, *c4 = c3 + ido;
        V *h1 = ch + k * ido, *h2 = h1 + l1 * ido, *h3 = h2 + l1 * ido, *h4 = h3 + l1 * ido;
        auto re = [&](int j, int i) -> V { if constexpr (PK) return cc[(j * ido + i + 1) >> 1]; else return (j == 0 ? c1 : j == 1 ? c2 : j == 2 ? c3 : c4)[i]; };
        auto im = [&](int j, int i) -> V { if constexpr (PK) return -cc[Hh + ((j * ido + i) >> 1)]; else return (j == 0 ? c1 : j == 1 ? c2 : j == 2 ? c3 : c4)[i]; };
        {
            const V c10 = c1[0];                               // (PK: c1 = cc, position 0 = DC)
            const V e4 = re(3, ido - 1), tr1 = c10 - e4, tr2 = c10 + e4, tr3 = two * re(1, ido - 1), tr4 = two * im(2, 0);
            h1[0] = tr2 + tr3; h2[0] = tr1 - tr4; h3[0] = tr2 - tr3; h4[0] = tr1 + tr4;
        }
        for (int a = 1; a < ido - 1; a += 2) {
            const int rc = ido - 2 - a;
            const V x1r = re(0, a), x1i = im(0, a + 1), x4r = re(3, rc), x4i = im(3, rc + 1);
            const V x3r = re(2, a), x3i = im(2, a + 1), x2r = re(1, rc), x2i = im(1, rc + 1);
            const V ti1 = x1i + x4i, ti2 = x1i - x4i, ti3 = x3i - x2i, tr4 = x3i + x2i;
            const V tr1 = x1r - x4r, tr2 = x1r + x4r, ti4 = x3r - x2r, tr3 = x3r + x2r;
            h1[a] = tr2 + tr3; h1[a + 1] = ti2 + ti3;
            const S wr1 = w1[a - 1], wi1 = w1[a], wr2 = w2[a - 1], wi2 = w2[a], wr3 = w3[a - 1], wi3 = w3[a];
#if FFTREAL_LANES_LIFT
            // (x, y) turned by +th: x1 = x - t y; y1 = y + s x1; x2 = x1 - t y1
            V p2 = tr1 - tr4, q2 = ti1 + ti4; p2 -= wr1 * q2; q2 += wi1 * p2; p2 -= wr1 * q2; h2[a] = p2; h2[a + 1] = q2;
            V p3 = tr2 - tr3, q3 = ti2 - ti3; p3 -= wr2 * q3; q3 += wi2 * p3; p3 -= wr2 * q3; h3[a] = p3; h3[a + 1] = q3;
            // third twiddle = th' + pi/2: start from (-ci4, cr4)
            V p4 = ti4 - ti1, q4 = tr1 + tr4; p4 -= wr3 * q4; q4 += wi3 * p4; p4 -= wr3 * q4; h4[a] = p4; h4[a + 1] = q4;
#else
            const V cr3 = tr2 - tr3, ci3 = ti2 - ti3, cr2 = tr1 - tr4, cr4 = tr1 + tr4, ci2 = ti1 + ti4, ci4 = ti1 - ti4;
            V o2r = wr1 * cr2; o2r -= wi1 * ci2; V o2i = wr1 * ci2; o2i += wi1 * cr2; h2[a] = o2r; h2[a + 1] = o2i;
            V o3r = wr2 * cr3; o3r -= wi2 * ci3; V o3i = wr2 * ci3; o3i += wi2 * cr3; h3[a] = o3r; h3[a + 1] = o3i;
            V o4r = wr3 * cr4; o4r -= wi3 * ci4; V o4i = wr3 * ci4; o4i += wi3 * cr4; h4[a] = o4r; h4[a + 1] = o4i;
#endif
        }
        {
            const V y2 = im(1, 0), y4 = im(3, 0), y1 = re(0, ido - 1), y3 = re(2, ido - 1);
            const V ti1 = y2 + y4, ti2 = y4 - y2, tr1 = y1 - y3, tr2 = y1 + y3;
            h1[ido - 1] = tr2 + tr2; h2[ido - 1] = sqrt2 * (tr1 - ti1); h3[ido - 1] = ti2 + ti2; h4[ido - 1] = -sqrt2 * (tr1 + ti1);
        }
    }
}

// x (N lane vectors) -> f (packed). a, b: scratch, N elements each; none of them may overlap x or f, x == f is allowed.
template <class V, class S>
static inline void forward(const Plan<S> &P, const V *x, V *f, V *a, V *b)
{
    if (P.ip[0] == 8) first8<V, S>(x, a, P.l1[0]); else first4<V, S>(x, a, P.l1[0]);
    const V *src = a;
    for (int s = 1; s < P.nf; ++s) {
        const int d = P.ido[s]; const S *w = &P.wa[P.tw[s]];
        if (s == P.nf - 1) { radf4<V, S, true>(P.H, d, 1, src, f, w, w + d, w + 2 * d); return; }
        V *dst = (src == a) ? b : a;
        radf4<V, S, false>(P.H, d, P.l1[s], src, dst, w, w + d, w + 2 * d);
        src = dst;
    }
}

// f (packed, not modified) -> x times mul (scale: mul applied; else N times the signal). f == x is allowed.
template <class V, class S>
static inline void inverse_mul(const Plan<S> &P, const V *f, V *x, V *a, V *b, bool scale, S mul)
{
    const V *src = f;
    for (int s = P.nf - 1; s >= 1; --s) {
        const int d = P.ido[s]; const S *w = &P.wa[P.tw[s]];
        V *dst = (src == a) ? b : a;
        if (s == P.nf - 1) radb4<V, S, true>(P.H, d, 1, src, dst, w, w + d, w + 2 * d);
        else radb4<V, S, false>(P.H, d, P.l1[s], src, dst, w, w + d, w + 2 * d);
        src = dst;
    }
    if (P.ip[0] == 8) { if (scale) last8<V, S, true>(src, x, P.l1[0], mul); else last8<V, S, false>(src, x, P.l1[0], mul); }
    else              { if (scale) last4<V, S, true>(src, x, P.l1[0], mul); else last4<V, S, false>(src, x, P.l1[0], mul); }
}
// f (packed, not modified) -> x; scale: x = the original signal (times 1 / N), else N times it. f == x is allowed.
template <class V, class S>
static inline void inverse(const Plan<S> &P, const V *f, V *x, V *a, V *b, bool scale)
{
    inverse_mul<V, S>(P, f, x, a, b, scale, (S)1 / (S)P.N);
}

// ------------------------------------------------------------------------------------------------------------------------------------
// FFTReal<float>, one transform on plain float arrays (2026-11-30): the input's four decimated sub-sequences x[4m + j] already ARE a
// 4-lane array of M = N / 4 elements, so the lanes kernel above runs on the caller's buffer as it is (no copy, no shuffles), and one
// radix-4 pass combines the four M-point spectra into the N-point one, written straight in FFTReal's packed layout:
//   X[k + m M] = sum_j (-i)^(j m) W^(j k) X_j[k],  W = e^(-2 pi i / N);  bins k, M + k, and (as conjugates) 2M - k, M - k per k < M/2.
// The same structure as pffft (FFTPACK on 4 sub-sequence lanes + a finalize pass), with the radix-8 first stage, the lifting
// rotations and no separate reordering pass.
class Planar4
{
public:
    typedef float V4 __attribute__((__ext_vector_type__(4), __aligned__(4)));     // 4 lanes at float alignment (the caller's arrays)
    static bool supports(int n) { return n >= 64 && (n & (n - 1)) == 0; }

    // Tables only (read-only after construction: one per size, shared); the caller passes two scratch arrays of N floats each.
    explicit Planar4(int n) : N(n), M(n / 4), Mh(n / 8), P(n / 4), tw((size_t)6 * (n / 8))
    {
        for (int k = 0; k < Mh; ++k) {                         // one stream: per 4 k, [t1 s1 t2 s2 t3 s3] x 4 floats
            const double th = 2.0 * 3.14159265358979323846 * k / N, th3 = 3.0 * th - 3.14159265358979323846 / 2;
            float *w = &tw[(size_t)24 * (k >> 2) + (k & 3)];
            w[0] = (float)std::tan(th / 2); w[4] = (float)std::sin(th);
            w[8] = (float)std::tan(th); w[12] = (float)std::sin(2 * th);
            w[16] = (float)std::tan(th3 / 2); w[20] = (float)std::sin(th3);
        }
    }
    int size() const { return N; }

    // x (N floats) -> f (packed); x == f allowed. sa, sg: scratch, N floats each (not overlapping x, f or each other)
    void forward(const float *x, float *f, float *sa, float *sg) const
    {
        V4 *a = (V4 *)sa, *g = (V4 *)sg;
        // the lanes passes ping-pong between a and g only; the last stage (writing g) must read the one that is not g
        if (P.nf & 1) fftreal_lanes::forward<V4, float>(P, (const V4 *)x, g, g, a);
        else          fftreal_lanes::forward<V4, float>(P, (const V4 *)x, g, a, g);
        combine(g, f);
    }
    // f (packed, not modified) -> x: N times the signal, or the signal itself with scale; f == x allowed
    void inverse(const float *f, float *x, bool scale, float *sa, float *sg) const
    {
        V4 *a = (V4 *)sa, *g = (V4 *)sg;
        split(f, g);
        fftreal_lanes::inverse_mul<V4, float>(P, g, (V4 *)x, g, a, scale, 1.0f / (float)N);   // g -> a -> g -> ... -> x
    }

private:
    int N, M, Mh;
    Plan<float> P;
    std::vector<float> tw;                                     // lifting twiddles of W^k, W^2k, W^3k (3rd: - pi/2), interleaved per 4 k

    typedef float F4 __attribute__((__ext_vector_type__(4), __aligned__(4)));
    static inline F4 ld(const float *p) { return *(const F4 *)p; }
    static inline void st(float *p, F4 v) { *(F4 *)p = v; }
    static inline F4 rev(F4 v) { return __builtin_shufflevector(v, v, 3, 2, 1, 0); }
    static inline void tr4(F4 r0, F4 r1, F4 r2, F4 r3, F4 &c0, F4 &c1, F4 &c2, F4 &c3)
    {
        const F4 t0 = __builtin_shufflevector(r0, r1, 0, 4, 1, 5), t1 = __builtin_shufflevector(r0, r1, 2, 6, 3, 7);
        const F4 t2 = __builtin_shufflevector(r2, r3, 0, 4, 1, 5), t3 = __builtin_shufflevector(r2, r3, 2, 6, 3, 7);
        c0 = __builtin_shufflevector(t0, t2, 0, 1, 4, 5); c1 = __builtin_shufflevector(t0, t2, 2, 3, 6, 7);
        c2 = __builtin_shufflevector(t1, t3, 0, 1, 4, 5); c3 = __builtin_shufflevector(t1, t3, 2, 3, 6, 7);
    }

    // one k (T = float) or four consecutive k (T = F4): the conjugates Z_j = (p_j, q_j) of the four sub-spectra -> the 8 packed values
    template <class T>
    static inline void fwd_core(T p0, T q0, T p1, T q1, T p2, T q2, T p3, T q3, T t1, T s1, T t2, T s2, T t3, T s3,
                                T &rk, T &nk, T &rMk, T &nMk, T &r2Mk, T &n2Mk, T &rMmk, T &nMmk)
    {
        // Z_j turned by +j th (lifting: x1 = x - t y; y1 = y + s x1; x2 = x1 - t y1)
        T a1r = p1; a1r -= t1 * q1; T a1i = q1; a1i += s1 * a1r; a1r -= t1 * a1i;
        T a2r = p2; a2r -= t2 * q2; T a2i = q2; a2i += s2 * a2r; a2r -= t2 * a2i;
        // the third: i (p3 + i q3) = (-q3, p3) turned by th3 - pi/2; n3r = -Re
        T n3r = q3; n3r += t3 * p3; T a3i = p3; a3i -= s3 * n3r; n3r += t3 * a3i;
        const T Ar = p0 + a2r, Ai = q0 + a2i, Br = p0 - a2r, Bi = q0 - a2i;
        const T Cr = a1r - n3r, Ci = a1i + a3i, Dr = a1r + n3r, Di = a1i - a3i;
        rk = Ar + Cr; nk = Ai + Ci;                            // bin k
        rMk = Br - Di; nMk = Bi + Dr;                          // bin M + k
        r2Mk = Ar - Cr; n2Mk = Ci - Ai;                        // bin 2M - k
        rMmk = Br + Di; nMmk = Dr - Bi;                        // bin M - k
    }
    void combine(const V4 *__restrict G, float *__restrict f) const
    {
        const int M = this->M, Mh = this->Mh, M2 = 2 * M, M3 = 3 * M;
        const float q = 0.7071067811865475f;
        const float *W = tw.data();
        {   // k = 0 (all real) and k = M/2 (the sub-spectra's Nyquist bins)
            const V4 p = G[0], r = G[Mh];
            const float f0 = p[0] + p[1] + p[2] + p[3], fM = p[0] - p[2], nM = p[1] - p[3], f2M = p[0] - p[1] + p[2] - p[3];
            const float u = q * (r[1] - r[3]), v = q * (r[1] + r[3]);
            const float fh = r[0] + u, nh = v + r[2], fMh = r[0] - u, nMh = v - r[2];
            // (written after the loops below: f may be the lanes kernel's input when x == f, but G is separate, so order is free)
            for (int k = 1; k < 4 && k < Mh; ++k) {
                const V4 P_ = G[k], Q_ = G[Mh + k];
                float o[8];
                fwd_core<float>(P_[0], Q_[0], P_[1], Q_[1], P_[2], Q_[2], P_[3], Q_[3], W[k], W[4 + k], W[8 + k], W[12 + k], W[16 + k], W[20 + k], o[0], o[1], o[2], o[3], o[4], o[5], o[6], o[7]);
                f[k] = o[0]; f[M2 + k] = o[1]; f[M + k] = o[2]; f[M3 + k] = o[3];
                f[M2 - k] = o[4]; f[2 * M2 - k] = o[5]; f[M - k] = o[6]; f[M3 - k] = o[7];
            }
            for (int k = 4; k < Mh; k += 4) {
                F4 p0, p1, p2, p3, q0, q1, q2, q3;
                tr4(G[k], G[k + 1], G[k + 2], G[k + 3], p0, p1, p2, p3);
                tr4(G[Mh + k], G[Mh + k + 1], G[Mh + k + 2], G[Mh + k + 3], q0, q1, q2, q3);
                F4 o0, o1, o2, o3, o4, o5, o6, o7;
                const float *w = W + 6 * k;                       // 24 floats per 4 k
                fwd_core<F4>(p0, q0, p1, q1, p2, q2, p3, q3, ld(w), ld(w + 4), ld(w + 8), ld(w + 12), ld(w + 16), ld(w + 20), o0, o1, o2, o3, o4, o5, o6, o7);
                st(f + k, o0); st(f + M2 + k, o1); st(f + M + k, o2); st(f + M3 + k, o3);
                st(f + M2 - k - 3, rev(o4)); st(f + 2 * M2 - k - 3, rev(o5)); st(f + M - k - 3, rev(o6)); st(f + M3 - k - 3, rev(o7));
            }
            f[0] = f0; f[M] = fM; f[M3] = nM; f[M2] = f2M;
            f[Mh] = fh; f[M2 + Mh] = nh; f[M + Mh] = fMh; f[M3 + Mh] = nMh;
        }
    }

    // the inverse of fwd_core: the 8 packed values of bins k, M + k, 2M - k, M - k -> 4 x the conjugate sub-spectra (p_j, q_j)
    template <class T>
    static inline void inv_core(T rk, T nk, T rMk, T nMk, T r2Mk, T n2Mk, T rMmk, T nMmk, T t1, T s1, T t2, T s2, T t3, T s3,
                                T &p0, T &q0, T &p1, T &q1, T &p2, T &q2, T &p3, T &q3)
    {
        const T Er = rk + r2Mk, Ei = nk - n2Mk, Fr = rk - r2Mk, Fi = nk + n2Mk;
        const T Gr = rMk + rMmk, Gi = nMk - nMmk, Hr = rMk - rMmk, Hi = nMk + nMmk;
        p0 = Er + Gr; q0 = Ei + Gi;
        // turned back by -j th (lifting: x1 = x + t y; y1 = y - s x1; x2 = x1 + t y1)
        T x2 = Er - Gr, y2 = Ei - Gi; x2 += t2 * y2; y2 -= s2 * x2; x2 += t2 * y2; p2 = x2; q2 = y2;
        T x1 = Fr + Hi, y1 = Fi - Hr; x1 += t1 * y1; y1 -= s1 * x1; x1 += t1 * y1; p1 = x1; q1 = y1;
        // the third: (x, y) = (Fr - Hi, Fi + Hr); times -i -> (y, -x), then by -(th3 - pi/2)
        T x3 = Fi + Hr, y3 = Hi - Fr; x3 += t3 * y3; y3 -= s3 * x3; x3 += t3 * y3; p3 = x3; q3 = y3;
    }
    void split(const float *__restrict f, V4 *__restrict G) const
    {
        const int M = this->M, Mh = this->Mh, M2 = 2 * M, M3 = 3 * M;
        const float r2 = 1.414213562373095f;
        const float *W = tw.data();
        {
            const float A0 = f[0], AM = f[M], NM = f[M3], A2 = f[M2];
            V4 g0; g0[0] = A0 + 2 * AM + A2; g0[1] = A0 - A2 + 2 * NM; g0[2] = A0 - 2 * AM + A2; g0[3] = A0 - A2 - 2 * NM;
            const float a_ = f[Mh], n1 = f[M2 + Mh], b_ = f[M + Mh], n2 = f[M3 + Mh];
            V4 gh; gh[0] = 2 * (a_ + b_); gh[2] = 2 * (n1 - n2); gh[1] = r2 * ((a_ - b_) + (n1 + n2)); gh[3] = r2 * ((n1 + n2) - (a_ - b_));
            for (int k = 1; k < 4 && k < Mh; ++k) {
                float o[8];
                inv_core<float>(f[k], f[M2 + k], f[M + k], f[M3 + k], f[M2 - k], f[2 * M2 - k], f[M - k], f[M3 - k], W[k], W[4 + k], W[8 + k], W[12 + k], W[16 + k], W[20 + k],
                                o[0], o[1], o[2], o[3], o[4], o[5], o[6], o[7]);
                V4 P_, Q_; P_[0] = o[0]; Q_[0] = o[1]; P_[1] = o[2]; Q_[1] = o[3]; P_[2] = o[4]; Q_[2] = o[5]; P_[3] = o[6]; Q_[3] = o[7];
                G[k] = P_; G[Mh + k] = Q_;
            }
            for (int k = 4; k < Mh; k += 4) {
                F4 p0, q0, p1, q1, p2, q2, p3, q3;
                inv_core<F4>(ld(f + k), ld(f + M2 + k), ld(f + M + k), ld(f + M3 + k), rev(ld(f + M2 - k - 3)), rev(ld(f + 2 * M2 - k - 3)), rev(ld(f + M - k - 3)), rev(ld(f + M3 - k - 3)),
                             ld(W + 6 * k), ld(W + 6 * k + 4), ld(W + 6 * k + 8), ld(W + 6 * k + 12), ld(W + 6 * k + 16), ld(W + 6 * k + 20), p0, q0, p1, q1, p2, q2, p3, q3);
                F4 c0, c1, c2, c3;
                tr4(p0, p1, p2, p3, c0, c1, c2, c3); G[k] = c0; G[k + 1] = c1; G[k + 2] = c2; G[k + 3] = c3;
                tr4(q0, q1, q2, q3, c0, c1, c2, c3); G[Mh + k] = c0; G[Mh + k + 1] = c1; G[Mh + k + 2] = c2; G[Mh + k + 3] = c3;
            }
            G[0] = g0; G[Mh] = gh;
        }
    }
};

} // namespace fftreal_lanes
