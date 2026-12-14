/*-----------------------------------------------------------------------------*\
**   FFTReal v3.0 -- Real/Complex Forward and Inverse Fast Fourier Transform   **
**   © 2021-2026 Dmitry Boldyrev. All rights reserved.                         **
**                                                                             **
**   fftreal.h - Main include header                                           **
**                                                                             **
**   Features include:                                                         **
**        - Advanced intrinsics neon optimizations                             **
**        - Arbitrary size and unique_ptr style allocation                     **
**        - Complex and Real forward / inverse transforms                      **
**        - Packed and interleaved functions (do_fft, do_fft_complex)          **
**        - simd vector and scalar support (float, double, simd_float8, etc)   **
**        - 1/N scaling in real_ifft(..., true);                               **
**        - float/double scalars and F2/D2, F4/D4 accelerations with SIMD      **
**          vectorization (similar to pffffd's): F2/F4 run as F8, D2/D4 as D8  **
**        - double transforms (D1/D2/D4/D8) use a full-precision sqrt(1/2)     **
**          (SQ2_2D): round trip ~1e-15 instead of ~3e-8                       **
**        - Very small signal round-trip error                                 **
**        - Sharing internal tables as way to save memory                      **
**                                                                             **
**    @contact  e-mail: subband@gmail.com or subband@protonmail.com            **
**    @home https://github.com/mewza/realfft/                                  **
**    @reference fftreal.pas © 1999 Laurent de Soras ldesoras@club-internet.fr **
**    @location https://www.musicdsp.org/en/latest/Analysis/82-fft-classes-    **
**              in-c-and-object-pascal.html                                    **
\*-----------------------------------------------------------------------------*/

#pragma once

#ifdef __APPLE__
#include <TargetConditionals.h>
#endif 
#include <mss/const1.h>
#include <memory>
#include <mutex>
#include <vector>
#include <type_traits>
#include <utility>

#ifndef FFTREAL_SHARED_TABLES
#define FFTREAL_SHARED_TABLES 1
#endif

#ifndef FFTREAL_F1_SIMD
#  if defined(__APPLE__) || defined(__ANDROID__) || defined(SR_WEB_FULL)
#    define FFTREAL_F1_SIMD 1
#  else
#    define FFTREAL_F1_SIMD 0
#  endif
#endif


#ifndef FFTREAL_LANES_SIMD
#  define FFTREAL_LANES_SIMD FFTREAL_F1_SIMD
#endif


#ifndef FFTREAL_SQ2_EXACT
#  define FFTREAL_SQ2_EXACT 1
#endif

// Real arm64+NEON: Apple (TARGET_CPU_ARM64) OR Android (__aarch64__). Additive Android branch — iOS
// and WASM are unaffected (neither defines __ANDROID__ with __aarch64__). Lights up the SIMD FFT on
// Android, which otherwise fell through to the (much slower) scalar path. <simd/simd.h> is shimmed
// (wasm/shim/simd/simd.h) and <arm_neon.h> is native on the NDK.

// Mac Catalyst included (user 2026-11-30: "go ahead enable neon for FFT in catalyst"); TARGET_CPU_ARM64 keeps an x86_64 slice scalar.
#if ((TARGET_CPU_ARM64 && defined(__ARM_NEON)) \
 || (defined(__ANDROID__) && defined(__aarch64__) && defined(__ARM_NEON))) \
 && !defined(FFT_FORCE_SCALAR)   /* FFT_FORCE_SCALAR: harness-only A/B knob (never defined in builds) */
#include <simd/simd.h>
#include <arm_neon.h>

#define FFT_USE_NEON 1
#define NEW_NEON_OPT 1

#pragma message("FFTReal: compiling with NEON optimizations")
#endif // arm64 + NEON (Apple or Android)

// ⭐ FFTReal<float> real FFT on NEON = fftreal_neon.h (2026-11-30, user: "can you optimize FFTReal to be better than vdsp?" ->
// "Yes, integrate it"): N/2-point complex radix-4/8 Stockham + real post, 2.0-2.3x the f1 path below, same packed layout and scaling.
// N >= 64 powers of two; other sizes / types / builds keep the original code. FFTREAL_NO_NEON_R8 = off (A/B).
#if defined(FFT_USE_NEON) && !defined(FFTREAL_NO_NEON_R8)
#define FFTREAL_R8 1
#include "fftreal_neon.h"
#else
#define FFTREAL_R8 0
#endif

// ⭐ FFTReal<simd_float4 / simd_float8> = fftreal_lanes.h (2026-11-30, user: "you better get me faster speed than pffft"): FFTPACK's real
// radix-4 passes on lane vectors + a radix-8 first stage (no radix-2 pass) + lifting rotations, no bit reversal. Against the fused
// radix-2 lanes kernel below (kept for float2 / double lanes): 8 lanes x1.1-1.25 at N <= 2048, x1.2 at 8192; error -136..-141 dB.
// FFTREAL_LANES_PACK 0 = the previous kernel for every lane type (A/B).
#ifndef FFTREAL_LANES_PACK
#define FFTREAL_LANES_PACK 1
#endif
#include "fftreal_lanes.h"
// ⭐ FFTReal<float> = fftreal_lanes::Planar4 (same day): the input's four decimated sub-sequences run as a 4-lane transform of N / 4 on the
// caller's own buffer + one radix-4 combine pass (pffft's structure, with the radix-8 first stage and lifting). Measured fwd + inv, us:
// N 2048: 1.94 (the Stockham kernel above 2.36, vDSP 2.53, pffft 1.93); 8192: 9.56 (12.09 / 9.93 / 9.32); error -138..-143 dB.
// Uses FFTReal's own scratch (buffer_ptr): no memory per instance. FFTREAL_NO_P4 = the fftreal_neon.h kernel (A/B).
#if defined(FFT_USE_NEON) && !defined(FFTREAL_NO_P4)
#define FFTREAL_P4 1
#else
#define FFTREAL_P4 0
#endif

namespace fft_simd_helpers {

inline void do_fft_simd_f1_impl(const float* _Nonnull x, float* _Nonnull f, int N, int nbr_bits,
                       const int* _Nonnull bit_rev_lut, float* _Nonnull buffer_ptr,
                       void* _Nonnull twiddle_cache_ptr);

inline void do_fft_simd_d1_impl(const double* _Nonnull x, double* _Nonnull f, int N, int nbr_bits,
                       const int* _Nonnull bit_rev_lut, double* _Nonnull buffer_ptr,
                       void* _Nonnull twiddle_cache_ptr);

inline void do_ifft_simd_d1_impl(double* _Nonnull f, double* _Nonnull x, int N,
                        int nbr_bits, const int* _Nonnull bit_rev_lut,
                        double* _Nonnull buffer_ptr,
                        void* _Nonnull twiddle_cache_ptr,
                        bool do_scale);

inline void do_ifft_simd_f1_impl(float* _Nonnull f, float* _Nonnull x, int N,
                        int nbr_bits, const int* _Nonnull bit_rev_lut,
                        float* _Nonnull buffer_ptr,
                        void* _Nonnull twiddle_cache_ptr,
                        bool do_scale);

template <class S>
inline constexpr S fr_sq2_2 = (S)((std::is_same_v<S, double> && FFTREAL_SQ2_EXACT) ? SQ2_2D : (double)SQ2_2);

template <class T, class T1>
inline constexpr bool fr_lanes_type = !std::is_same_v<T, T1> && (std::is_same_v<T1, float> || std::is_same_v<T1, double>) && (sizeof(T) == 2 * sizeof(T1) || sizeof(T) == 4 * sizeof(T1)
    || (std::is_same_v<T1, float> && sizeof(T) == 8 * sizeof(T1))) && SimdSize<T> * sizeof(T1) == sizeof(T);   // F8 (2026-11-30): simd_float8 took the generic path

template <class T, class T1>
inline constexpr bool fr_lanes_pack = FFTREAL_LANES_PACK && fr_lanes_type<T, T1> && std::is_same_v<T1, float> && (sizeof(T) == 4 * sizeof(T1) || sizeof(T) == 8 * sizeof(T1));

template <class T, class T1>
inline constexpr int fr_lanes_min_bits = (std::is_same_v<T1, double> && sizeof(T) == 2 * sizeof(T1)) ? 6 : 5;


template <class TW> inline void do_fft_simd_f2_impl(const float* _Nonnull x, float* _Nonnull f, int N, int nbr_bits,
                       const int* _Nonnull bit_rev_lut, float* _Nonnull buffer_ptr,
                       const TW* _Nonnull twiddle_cache);
template <class TW> inline void do_fft_simd_f4_impl(const float* _Nonnull x, float* _Nonnull f, int N, int nbr_bits,
                       const int* _Nonnull bit_rev_lut, float* _Nonnull buffer_ptr,
                       const TW* _Nonnull twiddle_cache);
template <class TW> inline void do_fft_simd_f8_impl(const float* _Nonnull x, float* _Nonnull f, int N, int nbr_bits,
                       const int* _Nonnull bit_rev_lut, float* _Nonnull buffer_ptr,
                       const TW* _Nonnull twiddle_cache);
template <class TW> inline void do_fft_simd_d2_impl(const double* _Nonnull x, double* _Nonnull f, int N, int nbr_bits,
                       const int* _Nonnull bit_rev_lut, double* _Nonnull buffer_ptr,
                       const TW* _Nonnull twiddle_cache);
template <class TW> inline void do_fft_simd_d4_impl(const double* _Nonnull x, double* _Nonnull f, int N, int nbr_bits,
                       const int* _Nonnull bit_rev_lut, double* _Nonnull buffer_ptr,
                       const TW* _Nonnull twiddle_cache);
template <class TW> inline void do_ifft_simd_f2_impl(float* _Nonnull f, float* _Nonnull x, int N,
                        int nbr_bits, const int* _Nonnull bit_rev_lut,
                        float* _Nonnull buffer_ptr,
                        const TW* _Nonnull twiddle_cache,
                        bool do_scale);
template <class TW> inline void do_ifft_simd_f4_impl(float* _Nonnull f, float* _Nonnull x, int N,
                        int nbr_bits, const int* _Nonnull bit_rev_lut,
                        float* _Nonnull buffer_ptr,
                        const TW* _Nonnull twiddle_cache,
                        bool do_scale);
template <class TW> inline void do_ifft_simd_f8_impl(float* _Nonnull f, float* _Nonnull x, int N,
                        int nbr_bits, const int* _Nonnull bit_rev_lut,
                        float* _Nonnull buffer_ptr,
                        const TW* _Nonnull twiddle_cache,
                        bool do_scale);
template <class TW> inline void do_ifft_simd_d2_impl(double* _Nonnull f, double* _Nonnull x, int N,
                        int nbr_bits, const int* _Nonnull bit_rev_lut,
                        double* _Nonnull buffer_ptr,
                        const TW* _Nonnull twiddle_cache,
                        bool do_scale);
template <class TW> inline void do_ifft_simd_d4_impl(double* _Nonnull f, double* _Nonnull x, int N,
                        int nbr_bits, const int* _Nonnull bit_rev_lut,
                        double* _Nonnull buffer_ptr,
                        const TW* _Nonnull twiddle_cache,
                        bool do_scale);
}

template <typename T>
class FFTReal {
    using T1 = SimdBase<T>;
    using cmplxTT = cmplxT<T>;
    
    inline static constexpr unsigned floorlog2(unsigned x) {
        return (x == 1) ? 0 : 1 + floorlog2(x >> 1);
    }
    
protected:
    // Change fixed arrays to pointers
    T*_Nullable buffer_ptr = nullptr;
    T*_Nullable yy = nullptr;
    T*_Nullable xx = nullptr;
    
    int _nbr_bits = 0;
    int _N2 = 0;
    int _N = 0;
#if FFTREAL_R8
    std::unique_ptr<fftreal_neon::RealFFT> _r8;       // FFTReal<float>, N >= 64: the NEON radix-4/8 kernel (fftreal_neon.h)
#endif
    std::shared_ptr<fftreal_lanes::Plan<T1>> _lane_plan;   // FFTReal<simd_float4 / simd_float8>, N >= 32: fftreal_lanes.h's tables (shared per size)
    std::shared_ptr<fftreal_lanes::Planar4> _p4;           // FFTReal<float>, N >= 64: fftreal_lanes::Planar4's tables (shared per size)
    
public:
    FFTReal(int n) : _N(n), _N2(n/2), _nbr_bits(floorlog2(n))
    {
        buffer_ptr = alignedAlloc<T>((n + 1) * 2);
        yy = alignedAlloc<T>((n + 1) * 2);
        xx = alignedAlloc<T>(n);
#if FFTREAL_P4
        if constexpr (std::is_same_v<T, float>) {
            if (fftreal_lanes::Planar4::supports(n)) {
#if FFTREAL_SHARED_TABLES
                _p4 = sharedTable<fftreal_lanes::Planar4>(_N, _N);
#else
                _p4 = std::make_shared<fftreal_lanes::Planar4>(_N);
#endif
            }
        }
#endif
#if FFTREAL_R8
        if constexpr (std::is_same_v<T, float>) { if (!_p4 && fftreal_neon::RealFFT::supports(n)) _r8.reset(new fftreal_neon::RealFFT(n)); }
#endif
#if FFTREAL_LANES_SIMD
        if constexpr (fft_simd_helpers::fr_lanes_pack<T, T1>) {
            if (_nbr_bits >= fft_simd_helpers::fr_lanes_min_bits<T, T1> && (1 << _nbr_bits) == n) {
#if FFTREAL_SHARED_TABLES
                _lane_plan = sharedTable<fftreal_lanes::Plan<T1>>(_N, _N);
#else
                _lane_plan = std::make_shared<fftreal_lanes::Plan<T1>>(_N);
#endif
            }
        }
#endif
        
#if FFTREAL_SHARED_TABLES
        _trigo_lut = sharedTable<TrigoLookup>(_nbr_bits, _nbr_bits);     // one table set per size for the app's lifetime (see sharedTable)
        _bit_rev_lut = sharedTable<BitRevLUT>(_N, _nbr_bits, _N);          // keyed by the length itself (a size-N table)
        _twiddle_cache = sharedTable<TwiddleCache>(_N, _nbr_bits, _N2);
#else
        _trigo_lut = std::make_shared<TrigoLookup>(_nbr_bits);
        _bit_rev_lut = std::make_shared<BitRevLUT>(_nbr_bits, _N);
        _twiddle_cache = std::make_shared<TwiddleCache>(_nbr_bits, _N2);
#endif
    }
    
    ~FFTReal() {
        alignedFree(buffer_ptr);
        alignedFree(yy);
        alignedFree(xx);
    }
    
    void reset() {
        if (buffer_ptr) {
            memset(buffer_ptr, 0, sizeof(T) * (_N + 1) * 2);
        }
        if (yy) {
            memset(yy, 0, sizeof(T) * (_N + 1) * 2);
        }
        if (xx) {
            memset(xx, 0, sizeof(T) * _N);
        }
    }
    
    // ========================================================================== //
    //      Description: Compute the real FFT of the array.                       //
    //                                                                            //
    //      Input parameters:                                                     //
    //        - f: pointer on the source array (time)                             //
    //                                                                            //
    //      Output parameters:                                                    //
    //        - x: pointer on the destination array (frequencies)                 //
    //             in [0...N(x)] = interleaved format R0,I0,R1,I1,R2,I2,          //
    // ======================x1==================================================== //
    
    void real_fft(const T*_Nonnull x, cmplxTT*_Nonnull y, bool do_scale = false)
    {
        T mul = 1.0;
        cmplxTT c;
        if (do_scale) {
            for (int i = 0; i < _N; i++) {
                xx[i] = x[i] * 0.5;
            }
        } else {
            memcpy(xx, x, _N * sizeof(T));
        }
      
        do_fft(xx, yy);
        if (do_scale) mul *= 1./(T1)_N;
        
        y[0] = cmplxTT(yy[0], 0.0) * mul;           // DC
        for (int i = 1; i < _N2; i++) {
            y[i] = cmplxTT(yy[i], yy[i + _N2]) * mul;  // Regular bins
        }
        y[_N2] = cmplxTT(yy[_N2], 0.0) * mul;       // ✓ Nyquist (same scaling as DC)
    }
    
    // ========================================================================== //
    //      Description: Compute the inverse real FFT of the array. Notice that   //
    //                   IFFT (FFT (x)) = x * N (x). Data must be                 //
    //                   post-scaled.                                             //
    //                                                                            //
    //      Input parameters:                                                     //
    //        - f: pointer on the source array (frequencies).                     //
    //             in [0...N(x)] = interleaved format R0,I0,R1,I1,R2,I2,          //
    //                                                                            //
    //      Output parameters:                                                    //
    //        - x: pointer on the destination array (time).                       //
    // ========================================================================== //
    
    void real_ifft(const cmplxTT*_Nonnull x, T*_Nonnull y, bool do_scale = false)
    {
        for (int i=1; i < _N2; i++) {
            yy[ i       ] = x[i].re;
            yy[ i + _N2 ] = x[i].im;
        }
        yy[   0 ] = x[0].re;      // DC
        yy[ _N2 ] = x[_N2].re;    // ✓ Nyquist from input, not forced to 0!
        
        do_ifft(yy, y, do_scale);
    }
    
    // Complex FFT of N points using two N-point real FFTs
    // Input/output: data[2*N] interleaved as [re0,im0,re1,im1,...]
    
    void do_fft_complex(cmplxTT* _Nonnull __restrict__ data, T* _Nonnull __restrict__ temp_buffer) {
        const int N = _N;
        const int N2 = N / 2;
        
        // Conjugate input to fix sign convention
        for (int n = 0; n < N; n++) {
            data[n] = data[n].conj();
        }
        
        T* x_re = temp_buffer;
        T* x_im = temp_buffer + N;
        T* X_re = temp_buffer + 2*N;
        T* X_im = temp_buffer + 3*N;
        
        // Deinterleave
        for (int n = 0; n < N; n++) {
            x_re[n] = data[n].re;
            x_im[n] = data[n].im;
        }
        
        // Two N-point real FFTs
        do_fft(x_re, X_re);
        do_fft(x_im, X_im);
        
        // Combine
        for (int k = 0; k < N; k++) {
            T Xr_re, Xr_im, Xi_re, Xi_im;
            
            if (k == 0) {
                Xr_re = X_re[0]; Xr_im = 0;
                Xi_re = X_im[0]; Xi_im = 0;
            } else if (k == N2) {
                Xr_re = X_re[N2]; Xr_im = 0;
                Xi_re = X_im[N2]; Xi_im = 0;
            } else if (k < N2) {
                Xr_re = X_re[k];  Xr_im = X_re[N2 + k];
                Xi_re = X_im[k];  Xi_im = X_im[N2 + k];
            } else {
                int kk = N - k;
                Xr_re = X_re[kk];  Xr_im = -X_re[N2 + kk];
                Xi_re = X_im[kk];  Xi_im = -X_im[N2 + kk];
            }
            
            data[k].re = Xr_re - Xi_im;
            data[k].im = Xr_im + Xi_re;
        }
        
        // Conjugate output to fix sign convention
        for (int k = 0; k < N; k++) {
            data[k] = data[k].conj();
        }
    }
    
    // Convenience overloads for interleaved T*
    void do_fft_complex(T* _Nonnull __restrict__ data, T* _Nonnull __restrict__ temp_buffer) {
        do_fft_complex(reinterpret_cast<cmplxTT*>(data), temp_buffer);
    }

    // Forward real FFT
    void do_fft(const T *_Nonnull x, T *_Nonnull f) {
#if FFTREAL_P4
        if constexpr (std::is_same_v<T, float>) { if (_p4) { _p4->forward(x, f, buffer_ptr, buffer_ptr + _N); return; } }
#endif
#if FFTREAL_R8
        if constexpr (std::is_same_v<T, float>) { if (_r8) { _r8->forward(x, f); return; } }
#endif
#if FFTREAL_F1_SIMD
        if constexpr (std::is_same_v<T, float>) {
            if (_nbr_bits > 2) {
                fft_simd_helpers::do_fft_simd_f1_impl(x, f, _N, _nbr_bits, _bit_rev_lut->get_ptr(), buffer_ptr, _twiddle_cache.get());
                return;
            }
        } else if constexpr (std::is_same_v<T, double>) {
            if (_nbr_bits > 2) {
                fft_simd_helpers::do_fft_simd_d1_impl(x, f, _N, _nbr_bits, _bit_rev_lut->get_ptr(), buffer_ptr, _twiddle_cache.get());
                return;
            }
        }
#endif
#if FFTREAL_LANES_SIMD
        if constexpr (fft_simd_helpers::fr_lanes_type<T, T1>) {
            if (_nbr_bits >= fft_simd_helpers::fr_lanes_min_bits<T, T1>) {
                if constexpr (fft_simd_helpers::fr_lanes_pack<T, T1>) {
                    if (_lane_plan) { fftreal_lanes::forward<T, T1>(*_lane_plan, x, f, buffer_ptr, buffer_ptr + _N); return; }
                }
                constexpr int L = (int)(sizeof(T) / sizeof(T1));
                const T1 *xs = (const T1 *)x;
                T1 *fs = (T1 *)f, *bs = (T1 *)buffer_ptr;
                const int *lut = _bit_rev_lut->get_ptr();
                const auto *tw = _twiddle_cache.get();
                if constexpr (std::is_same_v<T1, float>) {
                    if constexpr (L == 2)
                        fft_simd_helpers::do_fft_simd_f2_impl(xs, fs, _N, _nbr_bits, lut, bs, tw);
                    else if constexpr (L == 4)
                        fft_simd_helpers::do_fft_simd_f4_impl(xs, fs, _N, _nbr_bits, lut, bs, tw);
                    else
                        fft_simd_helpers::do_fft_simd_f8_impl(xs, fs, _N, _nbr_bits, lut, bs, tw);
                } else {
                    if constexpr (L == 2)
                        fft_simd_helpers::do_fft_simd_d2_impl(xs, fs, _N, _nbr_bits, lut, bs, tw);
                    else
                        fft_simd_helpers::do_fft_simd_d4_impl(xs, fs, _N, _nbr_bits, lut, bs, tw);
                }
                return;
            }
        }
#endif
        T1 c, s;
        if (_nbr_bits > 2) {
            T *sf, *df;
            if (_nbr_bits & 1) {
                df = buffer_ptr;
                sf = f;
            } else {
                df = f;
                sf = buffer_ptr;
            }
            
            //  First and second pass at once
            
            auto lut = _bit_rev_lut->get_ptr();
            for (auto i = 0; i < _N; i += 4)
            {
                auto df2 = &df [i];
                auto x0 = x[ lut[i] ];
                auto x1 = x[ lut[i+1] ];
                auto x2 = x[ lut[i+2] ];
                auto x3 = x[ lut[i+3] ];
                
                df2[0] = x0 + x1 + x2 + x3;
                df2[1] = x0 - x1;
                df2[2] = x0 + x1 - x2 - x3;
                df2[3] = x2 - x3;
            }
            
            //  Third pass
            
            for (auto i = 0; i < _N; i += 8)
            {
                auto sf2 = &sf [i];
                auto df2 = &df [i];
                
                sf2 [0] = df2 [0] + df2 [4];
                sf2 [4] = df2 [0] - df2 [4];
                sf2 [2] = df2 [2];
                sf2 [6] = df2 [6];
                
                T v = (df2 [5] - df2 [7]) * fft_simd_helpers::fr_sq2_2<T1>;
                sf2 [1] = df2 [1] + v;
                sf2 [3] = df2 [1] - v;
                
                v = (df2 [5] + df2 [7]) * fft_simd_helpers::fr_sq2_2<T1>;
                sf2 [5] = v + df2 [3];
                sf2 [7] = v - df2 [3];
            }
            
            //  Next pass
            
            for (auto pass = 3; pass < _nbr_bits; ++pass)
            {
                auto nbr_coef = 1 << pass;
                auto h_nbr_coef = nbr_coef >> 1;
                auto d_nbr_coef = nbr_coef << 1;
                const T1 *cosp = _twiddle_cache->get_cos_ptr(pass), *sinp = _twiddle_cache->get_sin_ptr(pass);

                // No longer using _trigo_lut directly
                // auto cos_ptr = _trigo_lut.get_ptr(pass);

                for (auto i = 0; i < _N; i += d_nbr_coef)
                {
                    auto sf1r = sf + i;
                    auto sf2r = sf1r + nbr_coef;
                    auto dfr = df + i;
                    auto dfi = dfr + nbr_coef;
                    
                    //  Extreme coefficients are always real
                    
                    dfr [0] = sf1r [0] + sf2r [0];
                    dfi [0] = sf1r [0] - sf2r [0];                  // dfr [nbr_coef] =
                    dfr [h_nbr_coef] = sf1r [h_nbr_coef];
                    dfi [h_nbr_coef] = sf2r [h_nbr_coef];
                    
                    //  Others are conjugate complex numbers
                    
                    auto sf1i = &sf1r [h_nbr_coef];
                    auto sf2i = &sf1i [nbr_coef];
                    
                    for (int j = 1; j < h_nbr_coef; ++j)
                    {
                        // Using twiddle_cache instead of direct access
                        // const T1 c = cos_ptr [j];                // cos (i*M_PI/nbr_coef);
                        // const T1 s = cos_ptr [h_nbr_coef - j];   // sin (i*M_PI/nbr_coef);

                        c = cosp[j]; s = sinp[j];                   // = _twiddle_cache->get_twiddle(pass, j, c, s)

                        T v = sf2r [j] * c - sf2i [j] * s;
                        dfr [ j] = sf1r [j] + v;
                        dfi [-j] = sf1r [j] - v;                // dfr [nbr_coef - i] =
                        
                        v = sf2r [j] * s + sf2i [j] * c;
                        dfi [j] = v + sf1i [j];
                        dfi [nbr_coef - j] = v - sf1i [j];
                    }
                }
                
                //  Prepare to the next pass
                auto tmp = df;
                df = sf;
                sf = tmp;
            }
        }
        
        //  -- Special cases --
        
        //  4-point FFT
        else if (_nbr_bits == 2) {
            f[1] = x[0] - x[2];
            f[3] = x[1] - x[3];
            
            const T b_0 = x[0] + x[2];
            const T b_2 = x[1] + x[3];
            
            f[0] = b_0 + b_2;
            f[2] = b_0 - b_2;
        }
        //  2-point FFT
        else if (_nbr_bits == 1) {
            f[0] = x[0] + x[1];
            f[1] = x[0] - x[1];
        }
        //  1-point FFT
        else {
            f[0] = x[0];
        }
        // for (int i = _N2 + 1; i < _N; i++) { f[i] = -f[i]; }
    }
    
    // Inverse complex FFT
    
    void do_ifft_complex(cmplxTT* _Nonnull __restrict__ data, T* _Nonnull __restrict__ temp_buffer) {
        const int N = _N;
        const T1 scale = T1(1.0) / T1(N);
        
        // IFFT(X) = conj(FFT(conj(X))) / N
        
        // Step 1: Conjugate input
        for (int n = 0; n < N; n++) {
            data[n] = data[n].conj();
        }
        
        // Step 2: Forward FFT
        do_fft_complex(data, temp_buffer);
        
        // Step 3: Conjugate output and scale
        for (int n = 0; n < N; n++) {
            data[n] = data[n].conj() * scale;
        }
    }
    void do_ifft_complex(T* _Nonnull __restrict__ data, T* _Nonnull __restrict__ temp_buffer) {
        do_ifft_complex(reinterpret_cast<cmplxTT*>(data), temp_buffer);
    }
    
    // Inverse Real FFT
    void do_ifft(T *_Nonnull f, T *_Nonnull x, bool do_scale = false) {
#if FFTREAL_P4
        if constexpr (std::is_same_v<T, float>) { if (_p4) { _p4->inverse(f, x, do_scale, buffer_ptr, buffer_ptr + _N); return; } }
#endif
#if FFTREAL_R8
        if constexpr (std::is_same_v<T, float>) {
            if (_r8) {
                _r8->inverse(f, x);
                if (do_scale) { const float mul = 1.0f / (float)_N; for (int i = 0; i < _N; i++) x[i] *= mul; }
                return;
            }
        }
#endif
        T1 c, s;
        const T1 c2 = 2.0;
        
        T1 mul = 1.;
        if (do_scale) mul *= 1./(T1)_N;
#if FFTREAL_F1_SIMD
        if constexpr (std::is_same_v<T, float>) {
            if (_nbr_bits > 2) {
                fft_simd_helpers::do_ifft_simd_f1_impl(f, x, _N, _nbr_bits, _bit_rev_lut->get_ptr(), buffer_ptr, _twiddle_cache.get(), do_scale);
                return;
            }
        } else if constexpr (std::is_same_v<T, double>) {
            if (_nbr_bits > 2) {
                fft_simd_helpers::do_ifft_simd_d1_impl(f, x, _N, _nbr_bits, _bit_rev_lut->get_ptr(), buffer_ptr, _twiddle_cache.get(), do_scale);
                return;
            }
        }
#endif
#if FFTREAL_LANES_SIMD
        if constexpr (fft_simd_helpers::fr_lanes_type<T, T1>) {
            if (_nbr_bits >= fft_simd_helpers::fr_lanes_min_bits<T, T1>) {
                if constexpr (fft_simd_helpers::fr_lanes_pack<T, T1>) {
                    if (_lane_plan) { fftreal_lanes::inverse<T, T1>(*_lane_plan, f, x, buffer_ptr, buffer_ptr + _N, do_scale); return; }
                }
                constexpr int L = (int)(sizeof(T) / sizeof(T1));
                T1 *fs = (T1 *)f, *xs = (T1 *)x, *bs = (T1 *)buffer_ptr;
                const int *lut = _bit_rev_lut->get_ptr();
                const auto *tw = _twiddle_cache.get();
                if constexpr (std::is_same_v<T1, float>) {
                    if constexpr (L == 2)
                        fft_simd_helpers::do_ifft_simd_f2_impl(fs, xs, _N, _nbr_bits, lut, bs, tw, do_scale);
                    else if constexpr (L == 4)
                        fft_simd_helpers::do_ifft_simd_f4_impl(fs, xs, _N, _nbr_bits, lut, bs, tw, do_scale);
                    else
                        fft_simd_helpers::do_ifft_simd_f8_impl(fs, xs, _N, _nbr_bits, lut, bs, tw, do_scale);
                } else {
                    if constexpr (L == 2)
                        fft_simd_helpers::do_ifft_simd_d2_impl(fs, xs, _N, _nbr_bits, lut, bs, tw, do_scale);
                    else
                        fft_simd_helpers::do_ifft_simd_d4_impl(fs, xs, _N, _nbr_bits, lut, bs, tw, do_scale);
                }
                return;
            }
        }
#endif
        
        //  General case
        
        // for (int i = _N2 + 1; i < _N; i++) { f[i] = -f[i]; }
        
        if (_nbr_bits > 2)
        {
            T * sf = (T*) f;
            T * df;
            T * df_temp;
            
            if (_nbr_bits & 1) {
                df = buffer_ptr;
                df_temp = x;
            } else {
                df = x;
                df_temp = buffer_ptr;
            }
            
            // Do the transformation in several pass
            
            // First pass
            
            for (auto pass = _nbr_bits - 1; pass >= 3; --pass)
            {
                auto nbr_coef = 1 << pass;
                auto h_nbr_coef = nbr_coef >> 1;
                auto d_nbr_coef = nbr_coef << 1;
                const T1 *cosp = _twiddle_cache->get_cos_ptr(pass), *sinp = _twiddle_cache->get_sin_ptr(pass);

                // No longer using _trigo_lut directly
                // auto cos_ptr = _trigo_lut.get_ptr (pass);
                
                for (auto i = 0; i < _N; i += d_nbr_coef)
                {
                    auto sfr = &sf [i];
                    auto sfi = &sfr [nbr_coef];
                    auto df1r = &df [i];
                    auto df2r = &df1r [nbr_coef];
                    
                    // Extreme coefficients are always real
                    
                    df1r [0] = sfr [0] + sfr [nbr_coef];
                    df2r [0] = sfr [0] - sfr [nbr_coef];
                    df1r [h_nbr_coef] = sfr [h_nbr_coef] * c2;
                    df2r [h_nbr_coef] = sfi [h_nbr_coef] * c2;
                    
                    // Others are conjugate complex numbers
                    
                    auto df1i = &df1r [h_nbr_coef];
                    auto df2i = &df1i [nbr_coef ];
                    
                    for (auto j = 1; j < h_nbr_coef; ++j)
                    {
                        df1r [j] = sfr [j] + sfi [-j];  // + sfr [nbr_coef - j]
                        df1i [j] = sfi [j] - sfi [nbr_coef - j];
                        
                        // Using twiddle_cache instead of direct access
                        // auto c = cos_ptr [j];
                        // auto s = cos_ptr [h_nbr_coef - j];

                        c = cosp[j]; s = sinp[j];               // = _twiddle_cache->get_twiddle(pass, j, c, s)

                        auto vr = sfr [j] - sfi [-j];           // - sfr [nbr_coef - j];
                        auto vi = sfi [j] + sfi [nbr_coef - j];
                        
                        df2r [j] = vr * c + vi * s;
                        df2i [j] = vi * c - vr * s;
                    }
                }
                
                // Prepare to the next pass
                if (pass < _nbr_bits - 1) {
                    auto tmp = df;
                    df = sf;
                    sf = tmp;
                } else {
                    sf = df;
                    df = df_temp;
                }
            }
            
            // Antepenultimate pass
            const T sq2_2 = fft_simd_helpers::fr_sq2_2<T1>;
            for (auto i = 0; i < _N; i += 8)
            {
                auto df2 = &df [i];
                auto sf2 = &sf [i];
                
                auto vr = sf2 [1] - sf2 [3];
                auto vi = sf2 [5] + sf2 [7];
                
                df2 [0] = sf2 [0] + sf2 [4];
                df2 [1] = sf2 [1] + sf2 [3];
                df2 [2] = sf2 [2] * c2;
                df2 [3] = sf2 [5] - sf2 [7];
                df2 [4] = sf2 [0] - sf2 [4];
                df2 [5] = (vr + vi) * sq2_2;
                df2 [6] = sf2 [6] * c2;
                df2 [7] = (vi - vr) * sq2_2;
            }
            
            // Penultimate and last pass at once
            auto lut_ptr = _bit_rev_lut->get_ptr();
            for (auto i = 0; i < _N; i += 8)
            {
                auto lut = lut_ptr + i;
                auto sf2 = &df[i];
                
                {   auto b_0 = sf2[0] + sf2[2];
                    auto b_2 = sf2[0] - sf2[2];
                    auto b_1 = sf2[1] * c2;
                    auto b_3 = sf2[3] * c2;
                    
                    x[lut[0]] = (b_0 + b_1) * mul;
                    x[lut[1]] = (b_0 - b_1) * mul;
                    x[lut[2]] = (b_2 + b_3) * mul;
                    x[lut[3]] = (b_2 - b_3) * mul;
                }
                {   auto b_0 = sf2[4] + sf2[6];
                    auto b_2 = sf2[4] - sf2[6];
                    auto b_1 = sf2[5] * c2;
                    auto b_3 = sf2[7] * c2;
                    
                    x[lut[4]] = (b_0 + b_1) * mul;
                    x[lut[5]] = (b_0 - b_1) * mul;
                    x[lut[6]] = (b_2 + b_3) * mul;
                    x[lut[7]] = (b_2 - b_3) * mul;
                }
            }
        }
        
        //   Special cases
        
        // 4-point IFFT
        else if (_nbr_bits == 2) {
            const T b_0 = f[0] + f[2];
            const T b_2 = f[0] - f[2];
            x[0] = (b_0 + f[1] * c2) * mul;
            x[2] = (b_0 - f[1] * c2) * mul;
            x[1] = (b_2 + f[3] * c2) * mul;
            x[3] = (b_2 - f[3] * c2) * mul;
        }
        // 2-point IFFT
        else if (_nbr_bits == 1) {
            x[0] = (f[0] + f[1]) * mul;
            x[1] = (f[0] - f[1]) * mul;
        }
        // 1-point IFFT
        else {
            x[0] = f[0] * mul;
        }
        // for (int i = _N2 + 1; i < _N; i++) { f[i] = -f[i]; }
    }
    
    FFTReal(FFTReal&& other) noexcept :
    _nbr_bits(other._nbr_bits),
    _N2(other._N2),
    _N(other._N),
    buffer_ptr(other.buffer_ptr),
    yy(other.yy),
    xx(other.xx),
    _trigo_lut(std::move(other._trigo_lut)),
    _bit_rev_lut(std::move(other._bit_rev_lut)),
    _twiddle_cache(std::move(other._twiddle_cache))
#if FFTREAL_R8
    , _r8(std::move(other._r8))
#endif
    , _lane_plan(std::move(other._lane_plan))
    , _p4(std::move(other._p4))
    {
        other.buffer_ptr = nullptr;
        other.yy = nullptr;
        other.xx = nullptr;
    }
    
    // Implement move assignment
    FFTReal& operator=(FFTReal&& other) noexcept {
        if (this != &other) {
            alignedFree(buffer_ptr);
            alignedFree(yy);
            alignedFree(xx);
            
            _nbr_bits = other._nbr_bits;
            _N2 = other._N2;
            _N = other._N;
            buffer_ptr = other.buffer_ptr;
            yy = other.yy;
            xx = other.xx;
            _trigo_lut = std::move(other._trigo_lut);
            _bit_rev_lut = std::move(other._bit_rev_lut);
            _twiddle_cache = std::move(other._twiddle_cache);
#if FFTREAL_R8
            _r8 = std::move(other._r8);
#endif
            _lane_plan = std::move(other._lane_plan);
            _p4 = std::move(other._p4);
            
            other.buffer_ptr = nullptr;
            other.yy = nullptr;
            other.xx = nullptr;
        }
        return *this;
    }
    
    // Delete copy constructor and assignment to avoid double-free issues
    FFTReal(const FFTReal&) = delete;
    FFTReal& operator=(const FFTReal&) = delete;
    
    inline void do_rescale(T *_Nonnull x) const {
        const T1 mul = 1./(T1)_N;
        for (auto i = 0; i < _N; ++i)
            x[i] *= mul;
    }
    
    inline int size() const {
        return _N;
    }
    
    inline void do_rescale(cmplxTT *_Nonnull x) const {
        const T mul = 1./(T1)_N;
        x[0] = cmplxTT(x[0].re, 0.0) * mul;
        for (auto i = 1; i < _N2; ++i)
            x[i] *= mul;
    }
    
    template <typename U>
    static U*_Nullable alignedAlloc(size_t size) {
        void* ptr = nullptr;
#ifdef _WIN32
        ptr = _aligned_malloc(size * sizeof(U), 64);
#else
        posix_memalign(&ptr, 64, size * sizeof(U));
#endif
        return static_cast<U*>(ptr);
    }
    
    // Helper function for aligned deallocation
    static void alignedFree(void*_Nonnull ptr) {
        if (ptr) {
#ifdef _WIN32
            _aligned_free(ptr);
#else
            free(ptr);
#endif
        }
    }
    
    class TwiddleCache {
    public:
        static constexpr int VecWidth = 1;
        
    private:
        T1*_Nullable cos_data{nullptr};      // Contiguous cos values for all passes
        T1*_Nullable sin_data{nullptr};      // Contiguous sin values for all passes
        int*_Nullable pass_offsets{nullptr}; // Offset into arrays for each pass
        int nbr_bits{0};
        int total_size{0};
        int N2{0};
        
    public:
        TwiddleCache(int bits, int n2) : nbr_bits(bits), N2(n2) {
            // Calculate total storage needed
            pass_offsets = callocT<int>(nbr_bits + 1);
            
            total_size = 0;
            for (int pass = 0; pass < nbr_bits; pass++) {
                pass_offsets[pass] = total_size;
                int h_nbr_coef = (1 << pass) >> 1;
                // Round up to vector width for aligned SIMD loads
                int aligned_size = ((h_nbr_coef + VecWidth - 1) / VecWidth) * VecWidth;
                total_size += aligned_size;
            }
            pass_offsets[nbr_bits] = total_size;
            
            // Allocate with 64-byte alignment for cache line optimization
            cos_data = callocT<T1>(total_size);
            sin_data = callocT<T1>(total_size);
            
            // Initialize zeros (padding)
            memset(cos_data, 0, total_size * sizeof(T1));
            memset(sin_data, 0, total_size * sizeof(T1));
            
            // Compute twiddle factors
            for (int pass = 0; pass < nbr_bits; pass++) {
                int nbr_coef = 1 << pass;
                int h_nbr_coef = nbr_coef >> 1;
                int offset = pass_offsets[pass];
                
                for (int j = 0; j < h_nbr_coef; j++) {
                    const T1 angle = T1(j * M_PI) / T1(nbr_coef);
                    cos_data[offset + j] = F_COS(angle);
                    sin_data[offset + j] = F_SIN(angle);
                }
            }
        }
        
        ~TwiddleCache() {
            callocT_free(cos_data);
            callocT_free(sin_data);
            callocT_free(pass_offsets);
        }
        
        // Get raw pointers for a pass (for SIMD vector loads)
        inline const T1* _Nonnull get_cos_ptr(int pass) const {
            return cos_data + pass_offsets[pass];
        }
        
        inline const T1* _Nonnull get_sin_ptr(int pass) const {
            return sin_data + pass_offsets[pass];
        }
        
        // Scalar access (for remainder loops)
        inline void get_twiddle(int pass, int j, T1& c, T1& s) const {
            int offset = pass_offsets[pass] + j;
            c = cos_data[offset];
            s = sin_data[offset];
        }
        
        // Prefetch next cache line
        inline void prefetch_next(int pass, int j) const {
            int offset = pass_offsets[pass] + j;
            __builtin_prefetch(cos_data + offset + 16, 0, 3);
            __builtin_prefetch(sin_data + offset + 16, 0, 3);
        }
        
        // Delete copy operations
        TwiddleCache(const TwiddleCache&) = delete;
        TwiddleCache& operator=(const TwiddleCache&) = delete;
        
        // Move operations
        TwiddleCache(TwiddleCache&& other) noexcept
            : cos_data(other.cos_data), sin_data(other.sin_data),
              pass_offsets(other.pass_offsets), nbr_bits(other.nbr_bits),
              total_size(other.total_size) {
            other.cos_data = nullptr;
            other.sin_data = nullptr;
            other.pass_offsets = nullptr;
        }
        // Implement move assignment
        TwiddleCache& operator=(TwiddleCache&& other) noexcept {
            if (this != &other) {
                alignedFree(cos_data);
                alignedFree(sin_data);
                
                nbr_bits = other.nbr_bits;
                N2 = other.N2;
                cos_data = std::move(other.cos_data);
                sin_data = std::move(other.sin_data);
                
                nbr_bits = 0;
                N2 = 0;
                other.cos_data = nullptr;
                other.sin_data = nullptr;
            }
            return *this;
        }
        
    };
    
protected:
    
    // SIMD-Accelerated Helper Functions for FFTReal<float>
    // These operate on 8 consecutive samples using simd_float8 internally
    
    static inline void butterfly_8way(float* _Nonnull a, float* _Nonnull b, int stride) {
        // Load 8 consecutive samples from each array
        simd_float8 va, vb;
        for (int i = 0; i < 8; i++) {
            va[i] = a[i * stride];
            vb[i] = b[i * stride];
        }
        
        // Compute butterfly: (a+b, a-b)
        simd_float8 sum = va + vb;
        simd_float8 diff = va - vb;
        
        // Store back
        for (int i = 0; i < 8; i++) {
            a[i * stride] = sum[i];
            b[i * stride] = diff[i];
        }
    }
    
    static inline void complex_mul_8way(
        float* _Nonnull re_out, float* _Nonnull im_out,
        const float* _Nonnull re_a, const float* _Nonnull im_a,
        const float* _Nonnull re_b, const float* _Nonnull im_b,
        int stride)
    {
        simd_float8 vra, via, vrb, vib;
        
        // Load 8 values
        for (int i = 0; i < 8; i++) {
            vra[i] = re_a[i * stride];
            via[i] = im_a[i * stride];
            vrb[i] = re_b[i * stride];
            vib[i] = im_b[i * stride];
        }
        
        // Complex multiply: (a.re + i*a.im) * (b.re + i*b.im)
        // = (a.re*b.re - a.im*b.im) + i*(a.re*b.im + a.im*b.re)
        simd_float8 re_result = vra * vrb - via * vib;
        simd_float8 im_result = vra * vib + via * vrb;
        
        // Store back
        for (int i = 0; i < 8; i++) {
            re_out[i * stride] = re_result[i];
            im_out[i * stride] = im_result[i];
        }
    }
    
    static inline void apply_twiddle_8way(
        float* _Nonnull re, float* _Nonnull im,
        const T1* _Nonnull cos_ptr, const T1* _Nonnull sin_ptr,
        int offset, int stride)
    {
        simd_float8 vre, vim, vcos, vsin;
        
        // Load 8 consecutive complex values and twiddle factors
        for (int i = 0; i < 8; i++) {
            vre[i] = re[(offset + i) * stride];
            vim[i] = im[(offset + i) * stride];
            vcos[i] = cos_ptr[offset + i];
            vsin[i] = sin_ptr[offset + i];
        }
        
        // Complex multiply by twiddle: (re + i*im) * (cos - i*sin)
        simd_float8 re_result = vre * vcos + vim * vsin;
        simd_float8 im_result = vim * vcos - vre * vsin;
        
        // Store back
        for (int i = 0; i < 8; i++) {
            re[(offset + i) * stride] = re_result[i];
            im[(offset + i) * stride] = im_result[i];
        }
    }
    
    void do_fft_simd_f1_accel(const float *_Nonnull __restrict x, float *_Nonnull __restrict f) {
        T1 c, s;
        
        if (_nbr_bits > 2) {
            float *sf, *df;
            if (_nbr_bits & 1) {
                df = buffer_ptr;
                sf = f;
            } else {
                df = f;
                sf = buffer_ptr;
            }
            
            // First and second pass - Vectorized bit-reversal + radix-4
            
            auto lut = _bit_rev_lut->get_ptr();
            
            // Process in blocks of 8 radix-4 butterflies (32 samples at once)
            int i;
            for (i = 0; i + 32 <= _N; i += 32) {
                // Use simd_float8 to process 8 radix-4 butterflies at once
                float x0_arr[8], x1_arr[8], x2_arr[8], x3_arr[8];
                for (int j = 0; j < 8; j++) {
                    int idx = i + j * 4;
                    x0_arr[j] = x[lut[idx]];
                    x1_arr[j] = x[lut[idx + 1]];
                    x2_arr[j] = x[lut[idx + 2]];
                    x3_arr[j] = x[lut[idx + 3]];
                }
                simd_float8 x0 = *((simd_float8*)x0_arr);
                simd_float8 x1 = *((simd_float8*)x1_arr);
                simd_float8 x2 = *((simd_float8*)x2_arr);
                simd_float8 x3 = *((simd_float8*)x3_arr);
                
                // Radix-4 butterfly (vectorized for 8 butterflies)
                simd_float8 t0 = x0 + x2;
                simd_float8 t1 = x1 + x3;
                simd_float8 t2 = x0 - x2;
                simd_float8 t3 = x1 - x3;
                
                simd_float8 out0 = t0 + t1;
                simd_float8 out2 = t0 - t1;
                simd_float8 out1 = t2;
                simd_float8 out3 = t3;
                
                // Store results
                for (int j = 0; j < 8; j++) {
                    int idx = i + j * 4;
                    df[idx]     = out0[j];
                    df[idx + 1] = out1[j];
                    df[idx + 2] = out2[j];
                    df[idx + 3] = out3[j];
                }
            }
            
            // Handle remaining elements with scalar code
            for (; i < _N; i += 4) {
                auto df2 = &df[i];
                auto x0 = x[lut[i]];
                auto x1 = x[lut[i + 1]];
                auto x2 = x[lut[i + 2]];
                auto x3 = x[lut[i + 3]];
                
                df2[0] = x0 + x1 + x2 + x3;
                df2[1] = x0 - x1;
                df2[2] = x0 + x1 - x2 - x3;
                df2[3] = x2 - x3;
            }
            
            // Third pass - Vectorized radix-8
            
            const float SQ2_2_f = SQ2_2;
            
            for (i = 0; i + 64 <= _N; i += 64) {
                // Process 8 radix-8 butterflies at once (64 samples)
                for (int block = 0; block < 8; block++) {
                    int base = i + block * 8;
                    auto sf2 = &sf[base];
                    auto df2 = &df[base];
                    
                    simd_float8 v0, v1, v2, v3, v4, v5, v6, v7;
                    for (int lane = 0; lane < 8; lane++) {
                        const int lane8 = lane * 8;
                        v0[lane] = df2[lane8 + 0];
                        v1[lane] = df2[lane8 + 1];
                        v2[lane] = df2[lane8 + 2];
                        v3[lane] = df2[lane8 + 3];
                        v4[lane] = df2[lane8 + 4];
                        v5[lane] = df2[lane8 + 5];
                        v6[lane] = df2[lane8 + 6];
                        v7[lane] = df2[lane8 + 7];
                    }
                    
                    simd_float8 t0 = v0 + v4;
                    simd_float8 t1 = v0 - v4;
                    simd_float8 t2 = (v5 - v7) * SQ2_2_f;
                    simd_float8 t3 = (v5 + v7) * SQ2_2_f;
                    
                    simd_float8 out0 = t0;
                    simd_float8 out4 = t1;
                    simd_float8 out2 = v2;
                    simd_float8 out6 = v6;
                    simd_float8 out1 = v1 + t2;
                    simd_float8 out3 = v1 - t2;
                    simd_float8 out5 = t3 + v3;
                    simd_float8 out7 = t3 - v3;
                    
                    for (int lane = 0; lane < 8; lane++) {
                        const int lane8 = lane * 8;
                        sf2[lane8 + 0] = out0[lane];
                        sf2[lane8 + 1] = out1[lane];
                        sf2[lane8 + 2] = out2[lane];
                        sf2[lane8 + 3] = out3[lane];
                        sf2[lane8 + 4] = out4[lane];
                        sf2[lane8 + 5] = out5[lane];
                        sf2[lane8 + 6] = out6[lane];
                        sf2[lane8 + 7] = out7[lane];
                    }
                }
            }
            
            // Scalar fallback for remainder
            for (; i < _N; i += 8) {
                auto sf2 = &sf[i];
                auto df2 = &df[i];
                
                sf2[0] = df2[0] + df2[4];
                sf2[4] = df2[0] - df2[4];
                sf2[2] = df2[2];
                sf2[6] = df2[6];
                
                float v = (df2[5] - df2[7]) * SQ2_2_f;
                sf2[1] = df2[1] + v;
                sf2[3] = df2[1] - v;
                
                v = (df2[5] + df2[7]) * SQ2_2_f;
                sf2[5] = v + df2[3];
                sf2[7] = v - df2[3];
            }
            
            // Remaining passes with twiddle factors
            
            for (auto pass = 3; pass < _nbr_bits; ++pass) {
                auto nbr_coef = 1 << pass;
                auto h_nbr_coef = nbr_coef >> 1;
                auto d_nbr_coef = nbr_coef << 1;
                
                for (auto i = 0; i < _N; i += d_nbr_coef) {
                    auto sf1r = sf + i;
                    auto sf2r = sf1r + nbr_coef;
                    auto dfr = df + i;
                    auto dfi = dfr + nbr_coef;
                    
                    // Extreme coefficients (always real)
                    dfr[0] = sf1r[0] + sf2r[0];
                    dfi[0] = sf1r[0] - sf2r[0];
                    dfr[h_nbr_coef] = sf1r[h_nbr_coef];
                    dfi[h_nbr_coef] = sf2r[h_nbr_coef];
                    
                    // Conjugate complex numbers - vectorized inner loop
                    auto sf1i = &sf1r[h_nbr_coef];
                    auto sf2i = &sf1i[nbr_coef];
                    
                    int j;
                    for (j = 1; j + 8 <= h_nbr_coef; j += 8) {
                        simd_float8 vcos, vsin;
                        simd_float8 sf1r_v, sf1i_v, sf2r_v, sf2i_v;
                        
                        // Load 8 values
                        for (int k = 0; k < 8; k++) {
                            _twiddle_cache->get_twiddle(pass, j + k, c, s);
                            vcos[k] = c;
                            vsin[k] = s;
                            sf1r_v[k] = sf1r[j + k];
                            sf1i_v[k] = sf1i[j + k];
                            sf2r_v[k] = sf2r[j + k];
                            sf2i_v[k] = sf2i[j + k];
                        }
                        
                        // Complex multiply: sf2 * twiddle
                        simd_float8 vr = sf2r_v * vcos - sf2i_v * vsin;
                        simd_float8 vi = sf2r_v * vsin + sf2i_v * vcos;
                        
                        // Butterfly
                        simd_float8 dfr_pos = sf1r_v + vr;
                        simd_float8 dfr_neg = sf1r_v - vr;
                        simd_float8 dfi_pos = vi + sf1i_v;
                        simd_float8 dfi_neg = vi - sf1i_v;
                        
                        // Store 8 results
                        for (int k = 0; k < 8; k++) {
                            dfr[j + k] = dfr_pos[k];
                            dfi[-(j + k)] = dfr_neg[k];
                            dfi[j + k] = dfi_pos[k];
                            dfi[nbr_coef - (j + k)] = dfi_neg[k];
                        }
                    }
                    
                    // Handle remainder with scalar code
                    for (; j < h_nbr_coef; ++j) {
                        _twiddle_cache->get_twiddle(pass, j, c, s);
                        
                        float v = sf2r[j] * c - sf2i[j] * s;
                        dfr[j] = sf1r[j] + v;
                        dfi[-j] = sf1r[j] - v;
                        
                        v = sf2r[j] * s + sf2i[j] * c;
                        dfi[j] = v + sf1i[j];
                        dfi[nbr_coef - j] = v - sf1i[j];
                    }
                }
                
                // Swap buffers
                auto tmp = df;
                df = sf;
                sf = tmp;
            }
        }
        else if (_nbr_bits == 2) {
            // 4-point FFT (scalar)
            f[1] = x[0] - x[2];
            f[3] = x[1] - x[3];
            const float b_0 = x[0] + x[2];
            const float b_2 = x[1] + x[3];
            f[0] = b_0 + b_2;
            f[2] = b_0 - b_2;
        }
        else if (_nbr_bits == 1) {
            // 2-point FFT
            f[0] = x[0] + x[1];
            f[1] = x[0] - x[1];
        }
        else {
            // 1-point FFT
            f[0] = x[0];
        }
        // for (int i = _N2 + 1; i < _N; i++) { f[i] = -f[i]; }
    }
    
    void do_ifft_simd_f1_accel(float* _Nonnull f, float* _Nonnull x, bool do_scale) {
        T1 c, s;
        const float c2 = 2.0f;
        float mul = 1.0f;
        if (do_scale) mul = 1.0f / static_cast<float>(_N);
        
       //  for (int i = _N2 + 1; i < _N; i++) { f[i] = -f[i]; }
        
        if (_nbr_bits > 2) {
            float* sf = const_cast<float*>(f);
            float* df;
            float* df_temp;
            
            if (_nbr_bits & 1) {
                df = buffer_ptr;
                df_temp = x;
            } else {
                df = x;
                df_temp = buffer_ptr;
            }
            
            // ================================================================
            // Inverse passes with vectorization
            // ================================================================
            for (auto pass = _nbr_bits - 1; pass >= 3; --pass) {
                auto nbr_coef = 1 << pass;
                auto h_nbr_coef = nbr_coef >> 1;
                auto d_nbr_coef = nbr_coef << 1;
                
                for (auto i = 0; i < _N; i += d_nbr_coef) {
                    auto sfr = &sf[i];
                    auto sfi = &sfr[nbr_coef];
                    auto df1r = &df[i];
                    auto df2r = &df1r[nbr_coef];
                    
                    df1r[0] = sfr[0] + sfr[nbr_coef];
                    df2r[0] = sfr[0] - sfr[nbr_coef];
                    df1r[h_nbr_coef] = sfr[h_nbr_coef] * c2;
                    df2r[h_nbr_coef] = sfi[h_nbr_coef] * c2;
                    
                    auto df1i = &df1r[h_nbr_coef];
                    auto df2i = &df1i[nbr_coef];
                    
                    // Vectorized loop
                    int j;
                    for (j = 1; j + 8 <= h_nbr_coef; j += 8) {
                        simd_float8 vcos, vsin;
                        simd_float8 sfr_v, sfi_v, sfi_neg_v, sfi_conj_v;
                        
                        for (int k = 0; k < 8; k++) {
                            _twiddle_cache->get_twiddle(pass, j + k, c, s);
                            vcos[k] = c;
                            vsin[k] = s;
                            sfr_v[k] = sfr[j + k];
                            sfi_v[k] = sfi[j + k];
                            sfi_neg_v[k] = sfi[-(j + k)];
                            sfi_conj_v[k] = sfi[nbr_coef - (j + k)];
                        }
                        
                        simd_float8 df1r_v = sfr_v + sfi_neg_v;
                        simd_float8 df1i_v = sfi_v - sfi_conj_v;
                        
                        simd_float8 vr = sfr_v - sfi_neg_v;
                        simd_float8 vi = sfi_v + sfi_conj_v;
                        
                        simd_float8 df2r_v = vr * vcos + vi * vsin;
                        simd_float8 df2i_v = vi * vcos - vr * vsin;
                        
                        for (int k = 0; k < 8; k++) {
                            df1r[j + k] = df1r_v[k];
                            df1i[j + k] = df1i_v[k];
                            df2r[j + k] = df2r_v[k];
                            df2i[j + k] = df2i_v[k];
                        }
                    }
                    
                    // Scalar remainder
                    for (; j < h_nbr_coef; ++j) {
                        df1r[j] = sfr[j] + sfi[-j];
                        df1i[j] = sfi[j] - sfi[nbr_coef - j];
                        
                        _twiddle_cache->get_twiddle(pass, j, c, s);
                        
                        auto vr = sfr[j] - sfi[-j];
                        auto vi = sfi[j] + sfi[nbr_coef - j];
                        
                        df2r[j] = vr * c + vi * s;
                        df2i[j] = vi * c - vr * s;
                    }
                }
                
                if (pass < _nbr_bits - 1) {
                    auto tmp = df;
                    df = sf;
                    sf = tmp;
                } else {
                    sf = df;
                    df = df_temp;
                }
            }
            
            // Final passes with scaling - vectorized
            const float sq2_2 = SQ2_2;
            
            for (auto i = 0; i + 64 <= _N; i += 64) {
                // Process 8 blocks of 8 samples (64 total) with SIMD
                simd_float8 vmul;
                for (int k = 0; k < 8; k++) vmul[k] = mul;
                
                for (int block = 0; block < 8; block++) {
                    int base = i + block * 8;
                    auto df2 = &df[base];
                    auto sf2 = &sf[base];
                    
                    simd_float8 v0, v1, v2, v3, v4, v5, v6, v7;
                    for (int lane = 0; lane < 8; lane++) {
                        const int lane8 = lane * 8;
                        v0[lane] = sf2[lane8 + 0];
                        v1[lane] = sf2[lane8 + 1];
                        v2[lane] = sf2[lane8 + 2];
                        v3[lane] = sf2[lane8 + 3];
                        v4[lane] = sf2[lane8 + 4];
                        v5[lane] = sf2[lane8 + 5];
                        v6[lane] = sf2[lane8 + 6];
                        v7[lane] = sf2[lane8 + 7];
                    }
                    
                    simd_float8 vr = v1 - v3;
                    simd_float8 vi = v5 + v7;
                    
                    simd_float8 out0 = v0 + v4;
                    simd_float8 out1 = v1 + v3;
                    simd_float8 out2 = v2 * c2;
                    simd_float8 out3 = v5 - v7;
                    simd_float8 out4 = v0 - v4;
                    simd_float8 out5 = (vr + vi) * sq2_2;
                    simd_float8 out6 = v6 * c2;
                    simd_float8 out7 = (vi - vr) * sq2_2;
                    
                    for (int lane = 0; lane < 8; lane++) {
                        const int lane8 = lane * 8;
                        df2[lane8 + 0] = out0[lane];
                        df2[lane8 + 1] = out1[lane];
                        df2[lane8 + 2] = out2[lane];
                        df2[lane8 + 3] = out3[lane];
                        df2[lane8 + 4] = out4[lane];
                        df2[lane8 + 5] = out5[lane];
                        df2[lane8 + 6] = out6[lane];
                        df2[lane8 + 7] = out7[lane];
                    }
                }
            }
            
            // Scalar remainder for last pass
            for (auto i = 0; i < _N; i += 8) {
                auto df2 = &df[i];
                auto sf2 = &sf[i];
                
                auto vr = sf2[1] - sf2[3];
                auto vi = sf2[5] + sf2[7];
                
                df2[0] = sf2[0] + sf2[4];
                df2[1] = sf2[1] + sf2[3];
                df2[2] = sf2[2] * c2;
                df2[3] = sf2[5] - sf2[7];
                df2[4] = sf2[0] - sf2[4];
                df2[5] = (vr + vi) * sq2_2;
                df2[6] = sf2[6] * c2;
                df2[7] = (vi - vr) * sq2_2;
            }
            
            // Final bit-reversal with vectorized scaling
            auto lut_ptr = _bit_rev_lut->get_ptr();
            simd_float8 vmul;
            for (int k = 0; k < 8; k++) vmul[k] = mul;
            
            for (auto i = 0; i + 64 <= _N; i += 64) {
                // Process 8 radix-4 butterflies at once
                for (int group = 0; group < 8; group++) {
                    int base = i + group * 8;
                    auto lut = lut_ptr + base;
                    auto sf2 = &df[base];
                    
                    simd_float8 b0_0, b0_2, b1, b3;
                    for (int lane = 0; lane < 8; lane++) {
                        const int lane8 = lane * 8;
                        b0_0[lane] = sf2[lane8 + 0] + sf2[lane8 + 2];
                        b0_2[lane] = sf2[lane8 + 0] - sf2[lane8 + 2];
                        b1[lane] = sf2[lane8 + 1] * c2;
                        b3[lane] = sf2[lane8 + 3] * c2;
                    }
                    
                    simd_float8 out0 = (b0_0 + b1) * vmul;
                    simd_float8 out1 = (b0_0 - b1) * vmul;
                    simd_float8 out2 = (b0_2 + b3) * vmul;
                    simd_float8 out3 = (b0_2 - b3) * vmul;
                    
                    for (int lane = 0; lane < 8; lane++) {
                        const int lane8 = lane * 8;
                        x[lut[lane8 + 0]] = out0[lane];
                        x[lut[lane8 + 1]] = out1[lane];
                        x[lut[lane8 + 2]] = out2[lane];
                        x[lut[lane8 + 3]] = out3[lane];
                    }
                }
            }
            
            // Scalar remainder
            for (auto i = 0; i < _N; i += 8) {
                auto lut = lut_ptr + i;
                auto sf2 = &df[i];
                
                auto b_0 = sf2[0] + sf2[2];
                auto b_2 = sf2[0] - sf2[2];
                auto b_1 = sf2[1] * c2;
                auto b_3 = sf2[3] * c2;
                
                x[lut[0]] = (b_0 + b_1) * mul;
                x[lut[1]] = (b_0 - b_1) * mul;
                x[lut[2]] = (b_2 + b_3) * mul;
                x[lut[3]] = (b_2 - b_3) * mul;
                
                b_0 = sf2[4] + sf2[6];
                b_2 = sf2[4] - sf2[6];
                b_1 = sf2[5] * c2;
                b_3 = sf2[7] * c2;
                
                x[lut[4]] = (b_0 + b_1) * mul;
                x[lut[5]] = (b_0 - b_1) * mul;
                x[lut[6]] = (b_2 + b_3) * mul;
                x[lut[7]] = (b_2 - b_3) * mul;
            }
        }
        else if (_nbr_bits == 2) {
            const float b_0 = f[0] + f[2];
            const float b_2 = f[0] - f[2];
            x[0] = (b_0 + f[1] * c2) * mul;
            x[2] = (b_0 - f[1] * c2) * mul;
            x[1] = (b_2 + f[3] * c2) * mul;
            x[3] = (b_2 - f[3] * c2) * mul;
        }
        else if (_nbr_bits == 1) {
            x[0] = (f[0] + f[1]) * mul;
            x[1] = (f[0] - f[1]) * mul;
        }
        else {
            x[0] = f[0] * mul;
        }
       // for (int i = _N2 + 1; i < _N; i++) { f[i] = -f[i]; }
    }
    
    // Helper: Process 4-way vectorized butterfly (for double)
    
    static inline void butterfly_4way_d(double* _Nonnull a, double* _Nonnull b, int stride) {
        // Load 4 consecutive samples from each array
        simd_double4 va, vb;
        for (int i = 0; i < 4; i++) {
            va[i] = a[i * stride];
            vb[i] = b[i * stride];
        }
        
        // Compute butterfly: (a+b, a-b)
        simd_double4 sum = va + vb;
        simd_double4 diff = va - vb;
        
        // Store back
        for (int i = 0; i < 4; i++) {
            a[i * stride] = sum[i];
            b[i * stride] = diff[i];
        }
    }
    
    
    // Helper: Vectorized complex multiply (4 complex pairs at once)
    
    static inline void complex_mul_4way_d(
        double* _Nonnull re_out, double* _Nonnull im_out,
        const double* _Nonnull re_a, const double* _Nonnull im_a,
        const double* _Nonnull re_b, const double* _Nonnull im_b,
        int stride)
    {
        simd_double4 vra, via, vrb, vib;
        
        // Load 4 values
        for (int i = 0; i < 4; i++) {
            vra[i] = re_a[i * stride];
            via[i] = im_a[i * stride];
            vrb[i] = re_b[i * stride];
            vib[i] = im_b[i * stride];
        }
        
        // Complex multiply: (a.re + i*a.im) * (b.re + i*b.im)
        // = (a.re*b.re - a.im*b.im) + i*(a.re*b.im + a.im*b.re)
        simd_double4 re_result = vra * vrb - via * vib;
        simd_double4 im_result = vra * vib + via * vrb;
        
        // Store back
        for (int i = 0; i < 4; i++) {
            re_out[i * stride] = re_result[i];
            im_out[i * stride] = im_result[i];
        }
    }
    
    // Helper: Vectorized twiddle factor application
    
    static inline void apply_twiddle_4way_d(
        double* _Nonnull re, double* _Nonnull im,
        const T1* _Nonnull cos_ptr, const T1* _Nonnull sin_ptr,
        int offset, int stride)
    {
        simd_double4 vre, vim, vcos, vsin;
        
        // Load 4 consecutive complex values and twiddle factors
        for (int i = 0; i < 4; i++) {
            vre[i] = re[(offset + i) * stride];
            vim[i] = im[(offset + i) * stride];
            vcos[i] = cos_ptr[offset + i];
            vsin[i] = sin_ptr[offset + i];
        }
        
        // Complex multiply by twiddle: (re + i*im) * (cos - i*sin)
        simd_double4 re_result = vre * vcos + vim * vsin;
        simd_double4 im_result = vim * vcos - vre * vsin;
        
        // Store back
        for (int i = 0; i < 4; i++) {
            re[(offset + i) * stride] = re_result[i];
            im[(offset + i) * stride] = im_result[i];
        }
    }
    
    
    // SIMD-Accelerated Forward FFT for double
    
    void do_fft_simd_d1_accel(const double* _Nonnull x, double* _Nonnull f) {
        T1 c, s;
        
        if (_nbr_bits > 2) {
            double *sf, *df;
            if (_nbr_bits & 1) {
                df = buffer_ptr;
                sf = f;
            } else {
                df = f;
                sf = buffer_ptr;
            }
            
            // First and second pass - Vectorized bit-reversal + radix-4
            
            auto lut = _bit_rev_lut->get_ptr();
            
            // Process in blocks of 4 radix-4 butterflies (16 samples at once)
            int i;
            for (i = 0; i + 16 <= _N; i += 16) {
                // Use simd_double4 to process 4 radix-4 butterflies at once
                simd_double4 x0, x1, x2, x3;
                
                for (int j = 0; j < 4; j++) {
                    int idx = i + j * 4;
                    x0[j] = x[lut[idx]];
                    x1[j] = x[lut[idx + 1]];
                    x2[j] = x[lut[idx + 2]];
                    x3[j] = x[lut[idx + 3]];
                }
                
                // Radix-4 butterfly (vectorized for 4 butterflies)
                simd_double4 t0 = x0 + x2;
                simd_double4 t1 = x1 + x3;
                simd_double4 t2 = x0 - x2;
                simd_double4 t3 = x1 - x3;
                
                simd_double4 out0 = t0 + t1;
                simd_double4 out2 = t0 - t1;
                simd_double4 out1 = t2;
                simd_double4 out3 = t3;
                
                // Store results
                for (int j = 0; j < 4; j++) {
                    int idx = i + j * 4;
                    df[idx]     = out0[j];
                    df[idx + 1] = out1[j];
                    df[idx + 2] = out2[j];
                    df[idx + 3] = out3[j];
                }
            }
            
            // Handle remaining elements with scalar code
            for (; i < _N; i += 4) {
                auto df2 = &df[i];
                auto x0 = x[lut[i]];
                auto x1 = x[lut[i + 1]];
                auto x2 = x[lut[i + 2]];
                auto x3 = x[lut[i + 3]];
                
                df2[0] = x0 + x1 + x2 + x3;
                df2[1] = x0 - x1;
                df2[2] = x0 + x1 - x2 - x3;
                df2[3] = x2 - x3;
            }
            
            // Third pass - Vectorized radix-8
            
            const double SQ2_2_d = SQ2_2;
            
            for (i = 0; i + 32 <= _N; i += 32) {
                // Process 4 radix-8 butterflies at once (32 samples)
                for (int block = 0; block < 4; block++) {
                    int base = i + block * 8;
                    auto sf2 = &sf[base];
                    auto df2 = &df[base];
                    
                    simd_double4 v0, v1, v2, v3, v4, v5, v6, v7;
                    for (int lane = 0; lane < 4; lane++) {
                        const int lane8 = lane * 8;
                        v0[lane] = df2[lane8 + 0];
                        v1[lane] = df2[lane8 + 1];
                        v2[lane] = df2[lane8 + 2];
                        v3[lane] = df2[lane8 + 3];
                        v4[lane] = df2[lane8 + 4];
                        v5[lane] = df2[lane8 + 5];
                        v6[lane] = df2[lane8 + 6];
                        v7[lane] = df2[lane8 + 7];
                    }
                    
                    simd_double4 t0 = v0 + v4;
                    simd_double4 t1 = v0 - v4;
                    simd_double4 t2 = (v5 - v7) * SQ2_2_d;
                    simd_double4 t3 = (v5 + v7) * SQ2_2_d;
                    
                    simd_double4 out0 = t0;
                    simd_double4 out4 = t1;
                    simd_double4 out2 = v2;
                    simd_double4 out6 = v6;
                    simd_double4 out1 = v1 + t2;
                    simd_double4 out3 = v1 - t2;
                    simd_double4 out5 = t3 + v3;
                    simd_double4 out7 = t3 - v3;
                    
                    for (int lane = 0; lane < 4; lane++) {
                        const int lane8 = lane * 8;
                        sf2[lane8 + 0] = out0[lane];
                        sf2[lane8 + 1] = out1[lane];
                        sf2[lane8 + 2] = out2[lane];
                        sf2[lane8 + 3] = out3[lane];
                        sf2[lane8 + 4] = out4[lane];
                        sf2[lane8 + 5] = out5[lane];
                        sf2[lane8 + 6] = out6[lane];
                        sf2[lane8 + 7] = out7[lane];
                    }
                }
            }
            
            // Scalar fallback for remainder
            for (; i < _N; i += 8) {
                auto sf2 = &sf[i];
                auto df2 = &df[i];
                
                sf2[0] = df2[0] + df2[4];
                sf2[4] = df2[0] - df2[4];
                sf2[2] = df2[2];
                sf2[6] = df2[6];
                
                double v = (df2[5] - df2[7]) * SQ2_2_d;
                sf2[1] = df2[1] + v;
                sf2[3] = df2[1] - v;
                
                v = (df2[5] + df2[7]) * SQ2_2_d;
                sf2[5] = v + df2[3];
                sf2[7] = v - df2[3];
            }
            
            // Remaining passes with twiddle factors
            
            for (auto pass = 3; pass < _nbr_bits; ++pass) {
                auto nbr_coef = 1 << pass;
                auto h_nbr_coef = nbr_coef >> 1;
                auto d_nbr_coef = nbr_coef << 1;
                
                for (auto i = 0; i < _N; i += d_nbr_coef) {
                    auto sf1r = sf + i;
                    auto sf2r = sf1r + nbr_coef;
                    auto dfr = df + i;
                    auto dfi = dfr + nbr_coef;
                    
                    // Extreme coefficients (always real)
                    dfr[0] = sf1r[0] + sf2r[0];
                    dfi[0] = sf1r[0] - sf2r[0];
                    dfr[h_nbr_coef] = sf1r[h_nbr_coef];
                    dfi[h_nbr_coef] = sf2r[h_nbr_coef];
                    
                    // Conjugate complex numbers - vectorized inner loop
                    auto sf1i = &sf1r[h_nbr_coef];
                    auto sf2i = &sf1i[nbr_coef];
                    
                    int j;
                    for (j = 1; j + 4 <= h_nbr_coef; j += 4) {
                        simd_double4 vcos, vsin;
                        simd_double4 sf1r_v, sf1i_v, sf2r_v, sf2i_v;
                        
                        // Load 4 values
                        for (int k = 0; k < 4; k++) {
                            _twiddle_cache->get_twiddle(pass, j + k, c, s);
                            vcos[k] = c;
                            vsin[k] = s;
                            sf1r_v[k] = sf1r[j + k];
                            sf1i_v[k] = sf1i[j + k];
                            sf2r_v[k] = sf2r[j + k];
                            sf2i_v[k] = sf2i[j + k];
                        }
                        
                        // Complex multiply: sf2 * twiddle
                        simd_double4 vr = sf2r_v * vcos - sf2i_v * vsin;
                        simd_double4 vi = sf2r_v * vsin + sf2i_v * vcos;
                        
                        // Butterfly
                        simd_double4 dfr_pos = sf1r_v + vr;
                        simd_double4 dfr_neg = sf1r_v - vr;
                        simd_double4 dfi_pos = vi + sf1i_v;
                        simd_double4 dfi_neg = vi - sf1i_v;
                        
                        // Store 4 results
                        for (int k = 0; k < 4; k++) {
                            dfr[j + k] = dfr_pos[k];
                            dfi[-(j + k)] = dfr_neg[k];
                            dfi[j + k] = dfi_pos[k];
                            dfi[nbr_coef - (j + k)] = dfi_neg[k];
                        }
                    }
                    
                    // Handle remainder with scalar code
                    for (; j < h_nbr_coef; ++j) {
                        _twiddle_cache->get_twiddle(pass, j, c, s);
                        
                        double v = sf2r[j] * c - sf2i[j] * s;
                        dfr[j] = sf1r[j] + v;
                        dfi[-j] = sf1r[j] - v;
                        
                        v = sf2r[j] * s + sf2i[j] * c;
                        dfi[j] = v + sf1i[j];
                        dfi[nbr_coef - j] = v - sf1i[j];
                    }
                }
                
                // Swap buffers
                auto tmp = df;
                df = sf;
                sf = tmp;
            }
        }
        else if (_nbr_bits == 2) {
            // 4-point FFT (scalar)
            f[1] = x[0] - x[2];
            f[3] = x[1] - x[3];
            const double b_0 = x[0] + x[2];
            const double b_2 = x[1] + x[3];
            f[0] = b_0 + b_2;
            f[2] = b_0 - b_2;
        }
        else if (_nbr_bits == 1) {
            // 2-point FFT
            f[0] = x[0] + x[1];
            f[1] = x[0] - x[1];
        }
        else {
            // 1-point FFT
            f[0] = x[0];
        }
        // for (int i = _N2 + 1; i < _N; i++) { f[i] = -f[i]; }
    }
    // SIMD-Accelerated Inverse FFT for double
    
    void do_ifft_simd_d1_accel(double* _Nonnull f, double* _Nonnull x, bool do_scale) {
        T1 c, s;
        const double c2 = 2.0;
        double mul = 1.0;
        if (do_scale) mul = 1.0 / static_cast<double>(_N);
        
        if (_nbr_bits > 2) {
            double* sf = f;
            double* df;
            double* df_temp;
            
            if (_nbr_bits & 1) {
                df = buffer_ptr;
                df_temp = x;
            } else {
                df = x;
                df_temp = buffer_ptr;
            }
            
            
            // Inverse passes with vectorization
            
            for (auto pass = _nbr_bits - 1; pass >= 3; --pass) {
                auto nbr_coef = 1 << pass;
                auto h_nbr_coef = nbr_coef >> 1;
                auto d_nbr_coef = nbr_coef << 1;
                
                for (auto i = 0; i < _N; i += d_nbr_coef) {
                    auto sfr = &sf[i];
                    auto sfi = &sfr[nbr_coef];
                    auto df1r = &df[i];
                    auto df2r = &df1r[nbr_coef];
                    
                    df1r[0] = sfr[0] + sfr[nbr_coef];
                    df2r[0] = sfr[0] - sfr[nbr_coef];
                    df1r[h_nbr_coef] = sfr[h_nbr_coef] * c2;
                    df2r[h_nbr_coef] = sfi[h_nbr_coef] * c2;
                    
                    auto df1i = &df1r[h_nbr_coef];
                    auto df2i = &df1i[nbr_coef];
                    
                    // Vectorized loop
                    int j;
                    for (j = 1; j + 4 <= h_nbr_coef; j += 4) {
                        simd_double4 vcos, vsin;
                        simd_double4 sfr_v, sfi_v, sfi_neg_v, sfi_conj_v;
                        
                        for (int k = 0; k < 4; k++) {
                            _twiddle_cache->get_twiddle(pass, j + k, c, s);
                            vcos[k] = c;
                            vsin[k] = s;
                            sfr_v[k] = sfr[j + k];
                            sfi_v[k] = sfi[j + k];
                            sfi_neg_v[k] = sfi[-(j + k)];
                            sfi_conj_v[k] = sfi[nbr_coef - (j + k)];
                        }
                        
                        simd_double4 df1r_v = sfr_v + sfi_neg_v;
                        simd_double4 df1i_v = sfi_v - sfi_conj_v;
                        
                        simd_double4 vr = sfr_v - sfi_neg_v;
                        simd_double4 vi = sfi_v + sfi_conj_v;
                        
                        simd_double4 df2r_v = vr * vcos + vi * vsin;
                        simd_double4 df2i_v = vi * vcos - vr * vsin;
                        
                        for (int k = 0; k < 4; k++) {
                            df1r[j + k] = df1r_v[k];
                            df1i[j + k] = df1i_v[k];
                            df2r[j + k] = df2r_v[k];
                            df2i[j + k] = df2i_v[k];
                        }
                    }
                    
                    // Scalar remainder
                    for (; j < h_nbr_coef; ++j) {
                        df1r[j] = sfr[j] + sfi[-j];
                        df1i[j] = sfi[j] - sfi[nbr_coef - j];
                        
                        _twiddle_cache->get_twiddle(pass, j, c, s);
                        
                        auto vr = sfr[j] - sfi[-j];
                        auto vi = sfi[j] + sfi[nbr_coef - j];
                        
                        df2r[j] = vr * c + vi * s;
                        df2i[j] = vi * c - vr * s;
                    }
                }
                
                if (pass < _nbr_bits - 1) {
                    auto tmp = df;
                    df = sf;
                    sf = tmp;
                } else {
                    sf = df;
                    df = df_temp;
                }
                // for (int i = _N2 + 1; i < _N; i++) { f[i] = -f[i]; }
            }
            
            
            // Final passes with scaling - vectorized
            
            const double sq2_2 = SQ2_2;
            
            for (auto i = 0; i + 32 <= _N; i += 32) {
                // Process 4 blocks of 8 samples (32 total) with SIMD
                simd_double4 vmul;
                for (int k = 0; k < 4; k++) vmul[k] = mul;
                
                for (int block = 0; block < 4; block++) {
                    int base = i + block * 8;
                    auto df2 = &df[base];
                    auto sf2 = &sf[base];
                    
                    simd_double4 v0, v1, v2, v3, v4, v5, v6, v7;
                    for (int lane = 0; lane < 4; lane++) {
                        const int lane8 = lane * 8;
                        v0[lane] = sf2[lane8 + 0];
                        v1[lane] = sf2[lane8 + 1];
                        v2[lane] = sf2[lane8 + 2];
                        v3[lane] = sf2[lane8 + 3];
                        v4[lane] = sf2[lane8 + 4];
                        v5[lane] = sf2[lane8 + 5];
                        v6[lane] = sf2[lane8 + 6];
                        v7[lane] = sf2[lane8 + 7];
                    }
                    
                    simd_double4 vr = v1 - v3;
                    simd_double4 vi = v5 + v7;
                    
                    simd_double4 out0 = v0 + v4;
                    simd_double4 out1 = v1 + v3;
                    simd_double4 out2 = v2 * c2;
                    simd_double4 out3 = v5 - v7;
                    simd_double4 out4 = v0 - v4;
                    simd_double4 out5 = (vr + vi) * sq2_2;
                    simd_double4 out6 = v6 * c2;
                    simd_double4 out7 = (vi - vr) * sq2_2;
                    
                    for (int lane = 0; lane < 4; lane++) {
                        const int lane8 = lane * 8;
                        df2[lane8 + 0] = out0[lane];
                        df2[lane8 + 1] = out1[lane];
                        df2[lane8 + 2] = out2[lane];
                        df2[lane8 + 3] = out3[lane];
                        df2[lane8 + 4] = out4[lane];
                        df2[lane8 + 5] = out5[lane];
                        df2[lane8 + 6] = out6[lane];
                        df2[lane8 + 7] = out7[lane];
                    }
                }
            }
            
            // Scalar remainder for last pass
            for (auto i = 0; i < _N; i += 8) {
                auto df2 = &df[i];
                auto sf2 = &sf[i];
                
                auto vr = sf2[1] - sf2[3];
                auto vi = sf2[5] + sf2[7];
                
                df2[0] = sf2[0] + sf2[4];
                df2[1] = sf2[1] + sf2[3];
                df2[2] = sf2[2] * c2;
                df2[3] = sf2[5] - sf2[7];
                df2[4] = sf2[0] - sf2[4];
                df2[5] = (vr + vi) * sq2_2;
                df2[6] = sf2[6] * c2;
                df2[7] = (vi - vr) * sq2_2;
            }
            
            // Final bit-reversal with vectorized scaling
            auto lut_ptr = _bit_rev_lut->get_ptr();
            simd_double4 vmul;
            for (int k = 0; k < 4; k++) vmul[k] = mul;
            
            for (auto i = 0; i + 32 <= _N; i += 32) {
                // Process 4 radix-4 butterflies at once
                for (int group = 0; group < 4; group++) {
                    int base = i + group * 8;
                    auto lut = lut_ptr + base;
                    auto sf2 = &df[base];
                    
                    simd_double4 b0_0, b0_2, b1, b3;
                    for (int lane = 0; lane < 4; lane++) {
                        const int lane8 = lane * 8;
                        b0_0[lane] = sf2[lane8 + 0] + sf2[lane8 + 2];
                        b0_2[lane] = sf2[lane8 + 0] - sf2[lane8 + 2];
                        b1[lane] = sf2[lane8 + 1] * c2;
                        b3[lane] = sf2[lane8 + 3] * c2;
                    }
                    
                    simd_double4 out0 = (b0_0 + b1) * vmul;
                    simd_double4 out1 = (b0_0 - b1) * vmul;
                    simd_double4 out2 = (b0_2 + b3) * vmul;
                    simd_double4 out3 = (b0_2 - b3) * vmul;
                    
                    for (int lane = 0; lane < 4; lane++) {
                        const int lane8 = lane * 8;
                        x[lut[lane8 + 0]] = out0[lane];
                        x[lut[lane8 + 1]] = out1[lane];
                        x[lut[lane8 + 2]] = out2[lane];
                        x[lut[lane8 + 3]] = out3[lane];
                    }
                }
            }
            
            // Scalar remainder
            for (auto i = 0; i < _N; i += 8) {
                auto lut = lut_ptr + i;
                auto sf2 = &df[i];
                
                auto b_0 = sf2[0] + sf2[2];
                auto b_2 = sf2[0] - sf2[2];
                auto b_1 = sf2[1] * c2;
                auto b_3 = sf2[3] * c2;
                
                x[lut[0]] = (b_0 + b_1) * mul;
                x[lut[1]] = (b_0 - b_1) * mul;
                x[lut[2]] = (b_2 + b_3) * mul;
                x[lut[3]] = (b_2 - b_3) * mul;
                
                b_0 = sf2[4] + sf2[6];
                b_2 = sf2[4] - sf2[6];
                b_1 = sf2[5] * c2;
                b_3 = sf2[7] * c2;
                
                x[lut[4]] = (b_0 + b_1) * mul;
                x[lut[5]] = (b_0 - b_1) * mul;
                x[lut[6]] = (b_2 + b_3) * mul;
                x[lut[7]] = (b_2 - b_3) * mul;
            }
        }
        else if (_nbr_bits == 2) {
            const double b_0 = f[0] + f[2];
            const double b_2 = f[0] - f[2];
            x[0] = (b_0 + f[1] * c2) * mul;
            x[2] = (b_0 - f[1] * c2) * mul;
            x[1] = (b_2 + f[3] * c2) * mul;
            x[3] = (b_2 - f[3] * c2) * mul;
        }
        else if (_nbr_bits == 1) {
            x[0] = (f[0] + f[1]) * mul;
            x[1] = (f[0] - f[1]) * mul;
        }
        else {
            x[0] = f[0] * mul;
        }
        // for (int i = _N2 + 1; i < _N; i++) { f[i] = -f[i]; }
    }
    
    class TrigoLookup {
    protected:
        int*_Nullable offsets = nullptr;
        T1*_Nullable cos_data = nullptr;
        int nbr_bits = 0;
    public:
        
        
        TrigoLookup(int bits) : nbr_bits(bits) {
            int total_coef = 0;
            
            // Allocate with alignment
            offsets = FFTReal::alignedAlloc<int>(nbr_bits + 1);
            
            // Calculate total size needed
            for (int pass = 0; pass < nbr_bits; pass++) {
                offsets[pass] = total_coef;
                int nbr_coef = 1 << pass;
                total_coef += nbr_coef;
            }
            offsets[nbr_bits] = total_coef;
            
            cos_data = FFTReal::alignedAlloc<T1>(total_coef);
            
            // Calculate and store trig values in flat array
            for (int pass = 0; pass < nbr_bits; pass++) {
                int nbr_coef = 1 << pass;
                int offset = offsets[pass];
                
                // Calculate and store the cosine values
                for (int i = 0; i < nbr_coef; i++) {
                    cos_data[offset + i] = F_COS((i * M_PI) / nbr_coef);
                }
            }
        }
        
        ~TrigoLookup() {
            FFTReal::alignedFree(offsets);
            FFTReal::alignedFree(cos_data);
        }
        
        // Get pointer to the cosine values for a specific pass
        inline const T1*_Nullable get_ptr(int pass) const {
            return &cos_data[ offsets[pass] ];
        }
        
        TrigoLookup(TrigoLookup&& other) noexcept :
        nbr_bits(other.nbr_bits),
        offsets(other.offsets),
        cos_data(other.cos_data)
        {
            other.nbr_bits = 0;
            other.offsets = nullptr;
            other.cos_data = nullptr;
        }
        
        // Implement move assignment
        TrigoLookup& operator=(TrigoLookup&& other) noexcept {
            if (this != &other) {
                alignedFree(offsets);
                alignedFree(cos_data);
                
                nbr_bits = other.nbr_bits;
                offsets = std::move(other.offsets);
                cos_data = std::move(other.cos_data);
                
                nbr_bits = 0;
                other.offsets = nullptr;
                other.cos_data = nullptr;
            }
            return *this;
        }
        
        // Delete copy constructor and assignment to avoid double-free issues
        TrigoLookup(const TrigoLookup&) = delete;
        TrigoLookup& operator=(const TrigoLookup&) = delete;
    };
    
    class BitRevLUT {
    protected:
        int *_Nullable indices{nullptr};
        int N{0}, nbr_bits{0};
    public:
        BitRevLUT(int bits, int n) : nbr_bits(bits), N(n) {
            indices = FFTReal::alignedAlloc<int>(N);
            for (int i = 0; i < N; i++) {
                int rev = 0;
                for (int j = 0; j < nbr_bits; j++) {
                    if (i & (1 << j)) rev |= (1 << (nbr_bits - 1 - j));
                }
                indices[i] = rev;
            }
        }
        inline const int*_Nullable get_ptr() const {
            return indices;
        }
        
        BitRevLUT(BitRevLUT&& other) noexcept :
            nbr_bits(other.nbr_bits),
            N(other.N),
            indices(std::move(other.indices))
        {
            other.nbr_bits = 0;
            other.N = 0;
            other.indices = nullptr;
        }
        
        // Implement move assignment
        BitRevLUT& operator=(BitRevLUT&& other) noexcept {
            if (this != &other) {
                alignedFree(indices);
                
                nbr_bits = other.nbr_bits;
                N = other.N;
                indices = std::move(other.indices);
                
                nbr_bits = 0;
                N = 0;
                other.indices = nullptr;
            }
            return *this;
        }
        
        // Delete copy constructor and assignment to avoid double-free issues
        BitRevLUT(const BitRevLUT&) = delete;
        BitRevLUT& operator=(const BitRevLUT&) = delete;
        
        ~BitRevLUT() {
            FFTReal::alignedFree(indices);
        }
    };

    // Bit-reversal lookup table for FFT without std::vector
    
#ifndef FFTREAL_SHARED_TABLES
#define FFTREAL_SHARED_TABLES 1
#endif
    template <class L, class... A> static std::shared_ptr<L> sharedTable(int key, A... a) {
        static std::mutex mx; static std::vector<std::pair<int, std::shared_ptr<L>>> tabs;
        std::lock_guard<std::mutex> g(mx);
        for (auto &e : tabs) if (e.first == key) return e.second;
        tabs.emplace_back(key, std::make_shared<L>(a...));
        return tabs.back().second;
    }
    std::shared_ptr<TrigoLookup>   _trigo_lut;
    std::shared_ptr<BitRevLUT>      _bit_rev_lut;
    std::shared_ptr<TwiddleCache>  _twiddle_cache;
    
#if FFT_USE_NEON
    
#if NEW_NEON_OPT
    typedef union {
        float32x4_t v[2];   // Two NEON registers (4 floats each)
        float       f[8];         // Array of 8 floats for easy access
    } simd_float8;
    
    typedef union {
        float64x2_t v[4];   // Four NEON registers (2 doubles each)
        double      f[8];        // Array of 8 doubles for easy access
    } simd_double8;
    
    // Helper function for prefetching - critical for cache optimization
    inline void prefetch_read(const void *_Nonnull ptr) {
        __builtin_prefetch(ptr, 0, 3);  // 0=read, 3=high temporal locality
    }
    
    inline void prefetch_write(void *_Nonnull ptr) {
        __builtin_prefetch(ptr, 1, 3);  // 1=write, 3=high temporal locality
    }
    
    // Define likely/unlikely macros for better readability
#define likely(x)   __builtin_expect(!!(x), 1)
#define unlikely(x) __builtin_expect(!!(x), 0)
    
    // ============================================================================
    // CRITICAL OPTIMIZATION: FMLA/FMLS Butterfly Macros
    // ============================================================================
    // From Apple guide Section 3.5.4:
    // "FMLA executes in 4 cycles (same as FMUL alone), vs 7 cycles for
    //  separate FMUL+FADD"
    // "Latency through multiply inputs: 4 cycles"
    // "Latency through add/accumulate input: 4 cycles (vs 3 for standalone FADD)"
    // ============================================================================

    // Complex multiply: (a + ib) * (cos - i*sin) = (a*cos + b*sin) + i(b*cos - a*sin)
    // For FFT twiddle: result_r = a*cos + b*sin, result_i = b*cos - a*sin

    // Float version using FMLA/FMLS
    static inline void butterfly_twiddle_f32x4(
        float32x4_t sf1r, float32x4_t sf1i,
        float32x4_t sf2r, float32x4_t sf2i,
        float32x4_t vcos, float32x4_t vsin,
        float32x4_t& dfr_pos, float32x4_t& dfr_neg,
        float32x4_t& dfi_pos, float32x4_t& dfi_neg)
    {
        // vr = sf2r * cos - sf2i * sin  (complex multiply real part)
        // Using FMLS: vr = (sf2r * cos) - sf2i * sin
        float32x4_t vr = vmulq_f32(sf2r, vcos);
        vr = vfmsq_f32(vr, sf2i, vsin);  // FMLS: vr = vr - sf2i*sin
        
        // vi = sf2r * sin + sf2i * cos  (complex multiply imag part)
        // Using FMLA: vi = (sf2r * sin) + sf2i * cos
        float32x4_t vi = vmulq_f32(sf2r, vsin);
        vi = vfmaq_f32(vi, sf2i, vcos);  // FMLA: vi = vi + sf2i*cos
        
        // Butterfly: add/subtract
        dfr_pos = vaddq_f32(sf1r, vr);
        dfr_neg = vsubq_f32(sf1r, vr);
        dfi_pos = vaddq_f32(vi, sf1i);
        dfi_neg = vsubq_f32(vi, sf1i);
    }

    
    inline void do_fft_neon_f1(
        const float* __restrict x,
        float* __restrict f)
    {
        if (_nbr_bits > 2)
        {
            float *sf, *df;
            
            if (_nbr_bits & 1) {
                df = buffer_ptr;
                sf = f;
            } else {
                df = f;
                sf = buffer_ptr;
            }
            
            const int* lut = _bit_rev_lut->get_ptr();
            
            // ================================================================
            // Pass 1+2: Radix-4 with bit reversal
            // Vectorized: process 4 radix-4 butterflies (16 samples) at once
            // ================================================================
            int i = 0;
            
            // Prefetch first data
            __builtin_prefetch(x + lut[0], 0, 3);
            __builtin_prefetch(x + lut[16], 0, 3);
            
            for (; i + 16 <= _N; i += 16) {
                // Prefetch next iteration's data
                if (i + 32 <= _N) {
                    __builtin_prefetch(x + lut[i + 16], 0, 3);
                    __builtin_prefetch(x + lut[i + 24], 0, 3);
                }
                
                // Load 4 radix-4 butterflies worth of data
                float32x4_t x0, x1, x2, x3;
                
                // Manual gather (unavoidable due to bit-reversal)
                float x0_arr[4], x1_arr[4], x2_arr[4], x3_arr[4];
                for (int j = 0; j < 4; j++) {
                    int idx = i + j * 4;
                    x0_arr[j] = x[lut[idx]];
                    x1_arr[j] = x[lut[idx + 1]];
                    x2_arr[j] = x[lut[idx + 2]];
                    x3_arr[j] = x[lut[idx + 3]];
                }
                
                x0 = vld1q_f32(x0_arr);
                x1 = vld1q_f32(x1_arr);
                x2 = vld1q_f32(x2_arr);
                x3 = vld1q_f32(x3_arr);
                
                // Radix-4 butterfly
                float32x4_t t0 = vaddq_f32(x0, x2);
                float32x4_t t1 = vaddq_f32(x1, x3);
                float32x4_t t2 = vsubq_f32(x0, x2);
                float32x4_t t3 = vsubq_f32(x1, x3);
                
                float32x4_t out0 = vaddq_f32(t0, t1);
                float32x4_t out2 = vsubq_f32(t0, t1);
                float32x4_t out1 = t2;
                float32x4_t out3 = t3;
                
                // Store (scattered due to output layout)
                float out0_arr[4], out1_arr[4], out2_arr[4], out3_arr[4];
                vst1q_f32(out0_arr, out0);
                vst1q_f32(out1_arr, out1);
                vst1q_f32(out2_arr, out2);
                vst1q_f32(out3_arr, out3);
                
                for (int j = 0; j < 4; j++) {
                    int idx = i + j * 4;
                    df[idx]     = out0_arr[j];
                    df[idx + 1] = out1_arr[j];
                    df[idx + 2] = out2_arr[j];
                    df[idx + 3] = out3_arr[j];
                }
            }
            
            // Scalar remainder
            for (; i < _N; i += 4) {
                float* df2 = &df[i];
                float x0_s = x[lut[i]];
                float x1_s = x[lut[i + 1]];
                float x2_s = x[lut[i + 2]];
                float x3_s = x[lut[i + 3]];
                
                df2[0] = x0_s + x1_s + x2_s + x3_s;
                df2[1] = x0_s - x1_s;
                df2[2] = x0_s + x1_s - x2_s - x3_s;
                df2[3] = x2_s - x3_s;
            }
            
            // ================================================================
            // Pass 3: Radix-8 with sqrt(2)/2 multiplications
            // Using FMLA for (v5 ± v7) * SQ2_2 patterns
            // ================================================================
            const float32x4_t vSQ2_2 = vdupq_n_f32(static_cast<float>(SQ2_2));
            
            for (i = 0; i < _N; i += 8) {
                float* sf2 = &sf[i];
                float* df2 = &df[i];
                
                // Prefetch next block
                if (i + 8 < _N) {
                    __builtin_prefetch(df2 + 8, 0, 3);
                }
                
                // Load 8 values
                float32x4_t v0123 = vld1q_f32(df2);
                float32x4_t v4567 = vld1q_f32(df2 + 4);
                
                // Extract individual elements for radix-8 pattern
                float v0 = vgetq_lane_f32(v0123, 0);
                float v1 = vgetq_lane_f32(v0123, 1);
                float v2 = vgetq_lane_f32(v0123, 2);
                float v3 = vgetq_lane_f32(v0123, 3);
                float v4 = vgetq_lane_f32(v4567, 0);
                float v5 = vgetq_lane_f32(v4567, 1);
                float v6 = vgetq_lane_f32(v4567, 2);
                float v7 = vgetq_lane_f32(v4567, 3);
                
                // Radix-8 butterfly
                sf2[0] = v0 + v4;
                sf2[4] = v0 - v4;
                sf2[2] = v2;
                sf2[6] = v6;
                
                float t_diff = (v5 - v7) * static_cast<float>(SQ2_2);
                sf2[1] = v1 + t_diff;
                sf2[3] = v1 - t_diff;
                
                float t_sum = (v5 + v7) * static_cast<float>(SQ2_2);
                sf2[5] = t_sum + v3;
                sf2[7] = t_sum - v3;
            }
            
            // ================================================================
            // Passes 4+: Twiddle factor stages with FMLA/FMLS
            // ================================================================
            for (int pass = 3; pass < _nbr_bits; ++pass) {
                int nbr_coef = 1 << pass;
                int h_nbr_coef = nbr_coef >> 1;
                int d_nbr_coef = nbr_coef << 1;
                
                const float* cos_ptr = _twiddle_cache->get_cos_ptr(pass);
                const float* sin_ptr = _twiddle_cache->get_sin_ptr(pass);
                
                for (int idx = 0; idx < _N; idx += d_nbr_coef) {
                    float* sf1r = sf + idx;
                    float* sf2r = sf1r + nbr_coef;
                    float* dfr = df + idx;
                    float* dfi = dfr + nbr_coef;
                    
                    // Extreme coefficients (always real)
                    dfr[0] = sf1r[0] + sf2r[0];
                    dfi[0] = sf1r[0] - sf2r[0];
                    dfr[h_nbr_coef] = sf1r[h_nbr_coef];
                    dfi[h_nbr_coef] = sf2r[h_nbr_coef];
                    
                    float* sf1i = &sf1r[h_nbr_coef];
                    float* sf2i = &sf1i[nbr_coef];
                    
                    // Prefetch twiddle factors for this block
                    __builtin_prefetch(cos_ptr, 0, 3);
                    __builtin_prefetch(sin_ptr, 0, 3);
                    
                    // ============================================================
                    // VECTORIZED INNER LOOP with FMLA/FMLS
                    // Process 4 complex values at once
                    // ============================================================
                    int j = 1;
                    for (; j + 4 <= h_nbr_coef; j += 4) {
                        // Prefetch next twiddle factors
                        if (j + 8 <= h_nbr_coef) {
                            __builtin_prefetch(cos_ptr + j + 4, 0, 3);
                            __builtin_prefetch(sin_ptr + j + 4, 0, 3);
                        }
                        
                        // Load twiddle factors (contiguous - optimal!)
                        float32x4_t vcos = vld1q_f32(cos_ptr + j);
                        float32x4_t vsin = vld1q_f32(sin_ptr + j);
                        
                        // Load source data
                        float32x4_t sf1r_v = vld1q_f32(sf1r + j);
                        float32x4_t sf1i_v = vld1q_f32(sf1i + j);
                        float32x4_t sf2r_v = vld1q_f32(sf2r + j);
                        float32x4_t sf2i_v = vld1q_f32(sf2i + j);
                        
                        // FMLA/FMLS butterfly
                        float32x4_t dfr_pos, dfr_neg, dfi_pos, dfi_neg;
                        butterfly_twiddle_f32x4(sf1r_v, sf1i_v, sf2r_v, sf2i_v,
                                               vcos, vsin,
                                               dfr_pos, dfr_neg, dfi_pos, dfi_neg);
                        
                        // Store results
                        vst1q_f32(dfr + j, dfr_pos);
                        vst1q_f32(dfi + j, dfi_pos);
                        
                        // Scattered stores for negative indices
                        float dfr_neg_arr[4], dfi_neg_arr[4];
                        vst1q_f32(dfr_neg_arr, dfr_neg);
                        vst1q_f32(dfi_neg_arr, dfi_neg);
                        
                        for (int k = 0; k < 4; k++) {
                            dfi[-(j + k)] = dfr_neg_arr[k];
                            dfi[nbr_coef - (j + k)] = dfi_neg_arr[k];
                        }
                    }
                    
                    // Scalar remainder
                    for (; j < h_nbr_coef; ++j) {
                        float c = cos_ptr[j];
                        float s = sin_ptr[j];
                        
                        float v = sf2r[j] * c - sf2i[j] * s;
                        dfr[j] = sf1r[j] + v;
                        dfi[-j] = sf1r[j] - v;
                        
                        v = sf2r[j] * s + sf2i[j] * c;
                        dfi[j] = v + sf1i[j];
                        dfi[nbr_coef - j] = v - sf1i[j];
                    }
                }
                
                // Swap buffers
                float* tmp = df;
                df = sf;
                sf = tmp;
            }
        }
        // Special cases (small FFTs)
        else if (_nbr_bits == 2) {
            f[1] = x[0] - x[2];
            f[3] = x[1] - x[3];
            float b_0 = x[0] + x[2];
            float b_2 = x[1] + x[3];
            f[0] = b_0 + b_2;
            f[2] = b_0 - b_2;
        }
        else if (_nbr_bits == 1) {
            f[0] = x[0] + x[1];
            f[1] = x[0] - x[1];
        }
        else {
            f[0] = x[0];
        }
    }
    
    void do_fft_neon_f1_O(const float *_Nonnull x, float *_Nonnull f)
    {
        float c, s;
        
        if (likely(_nbr_bits > 2)) {
            float *sf, *df;
            
            // Initial prefetch for memory
            __builtin_prefetch(x, 0, 3);
            __builtin_prefetch(_bit_rev_lut->get_ptr(), 0, 3);
            
            if (_nbr_bits & 1) {
                df = buffer_ptr;
                sf = f;
            } else {
                df = f;
                sf = buffer_ptr;
            }
            
            // First/second pass with bit-reversal
            constexpr int PREFETCH_DISTANCE = 8;
            auto lut = _bit_rev_lut->get_ptr();
            
            // Process data in blocks of 4 for NEON optimization
#pragma unroll 2
            for (auto i = 0; i < _N; i += 4) {
                if (likely(i + PREFETCH_DISTANCE < _N)) {
                    __builtin_prefetch(&lut[i + PREFETCH_DISTANCE], 0, 3);
                    __builtin_prefetch(&x[lut[i + PREFETCH_DISTANCE]], 0, 3);
                }
                
                // Load 4 inputs with bit-reversed indices using NEON
                float32x4_t x0123 = { x[lut[i]], x[lut[i+1]], x[lut[i+2]], x[lut[i+3]] };
                
                // Process 4 elements at a time for first pass butterfly
                float v0 = vgetq_lane_f32(x0123, 0);
                float v1 = vgetq_lane_f32(x0123, 1);
                float v2 = vgetq_lane_f32(x0123, 2);
                float v3 = vgetq_lane_f32(x0123, 3);
                
                // Compute butterfly operations
                df[i]   = v0 + v1 + v2 + v3;
                df[i+1] = v0 - v1;
                df[i+2] = v0 + v1 - v2 - v3;
                df[i+3] = v2 - v3;
            }
            
            // Third pass
            const float SQ2_2_val = SQ2_2;
            
            for (auto i = 0; i < _N; i += 8) {
                // Prefetch next block
                if (likely(i + 8 < _N)) {
                    __builtin_prefetch(&df[i + 8], 0, 3);
                }
                
                // Load 8 elements in blocks of 4 for NEON processing
                float32x4_t df0_3 = vld1q_f32(&df[i]);
                float32x4_t df4_7 = vld1q_f32(&df[i+4]);
                
                // Extract individual elements
                float df0 = vgetq_lane_f32(df0_3, 0);
                float df1 = vgetq_lane_f32(df0_3, 1);
                float df2 = vgetq_lane_f32(df0_3, 2);
                float df3 = vgetq_lane_f32(df0_3, 3);
                float df4 = vgetq_lane_f32(df4_7, 0);
                float df5 = vgetq_lane_f32(df4_7, 1);
                float df6 = vgetq_lane_f32(df4_7, 2);
                float df7 = vgetq_lane_f32(df4_7, 3);
                
                // Compute butterfly operations
                sf[i]   = df0 + df4;
                sf[i+4] = df0 - df4;
                sf[i+2] = df2;
                sf[i+6] = df6;
                
                // Optimized SQ2_2 calculations
                float v = (df5 - df7) * SQ2_2_val;
                sf[i+1] = df1 + v;
                sf[i+3] = df1 - v;
                
                v = (df5 + df7) * SQ2_2_val;
                sf[i+5] = v + df3;
                sf[i+7] = v - df3;
            }
            
            // Later passes with twiddle factors
            for (auto pass = 3; pass < _nbr_bits; ++pass) {
                auto nbr_coef = 1 << pass;
                auto h_nbr_coef = nbr_coef >> 1;
                auto d_nbr_coef = nbr_coef << 1;
                
                for (auto i = 0; i < _N; i += d_nbr_coef) {
                    auto sf1r = sf + i;
                    auto sf2r = sf1r + nbr_coef;
                    auto dfr = df + i;
                    auto dfi = dfr + nbr_coef;
                    
                    // Prefetch for next block
                    if (likely(i + d_nbr_coef < _N)) {
                        __builtin_prefetch(&sf[i + d_nbr_coef], 0, 3);
                    }
                    
                    // Process extreme coefficients
                    float sf1r_0 = sf1r[0];
                    float sf2r_0 = sf2r[0];
                    
                    dfr[0] = sf1r_0 + sf2r_0;
                    dfi[0] = sf1r_0 - sf2r_0;
                    
                    dfr[h_nbr_coef] = sf1r[h_nbr_coef];
                    dfi[h_nbr_coef] = sf2r[h_nbr_coef];
                    
                    // Process other conjugate complex numbers
                    auto sf1i = &sf1r[h_nbr_coef];
                    auto sf2i = &sf1i[nbr_coef];
                    
                    // Preload first twiddle factors
                    float c_next, s_next;
                    if (h_nbr_coef > 1) {
                        _twiddle_cache->get_twiddle(pass, 1, c_next, s_next);
                    }
                    
                    // Process conjugate numbers in blocks for NEON when possible
                    for (int j = 1; j < h_nbr_coef; ++j) {
                        // Use preloaded twiddle factors
                        c = c_next;
                        s = s_next;
                        
                        // Prefetch next data and twiddle factors
                        if (likely(j + 1 < h_nbr_coef)) {
                            __builtin_prefetch(&sf1r[j + 1], 0, 3);
                            __builtin_prefetch(&sf2r[j + 1], 0, 3);
                            _twiddle_cache->get_twiddle(pass, j + 1, c_next, s_next);
                        }
                        
                        // Load individual scalar values
                        float sf1r_j = sf1r[j];
                        float sf2r_j = sf2r[j];
                        float sf2i_j = sf2i[j];
                        float sf1i_j = sf1i[j];
                        
                        // Calculate v = sf2r[j] * c - sf2i[j] * s
                        float v = sf2r_j * c - sf2i_j * s;
                        
                        dfr[j] = sf1r_j + v;
                        dfi[-j] = sf1r_j - v;
                        
                        // Calculate v = sf2r[j] * s + sf2i[j] * c
                        v = sf2r_j * s + sf2i_j * c;
                        
                        dfi[j] = v + sf1i_j;
                        dfi[nbr_coef - j] = v - sf1i_j;
                    }
                }
                
                // Prepare for next pass
                auto tmp = df;
                df = sf;
                sf = tmp;
            }
        }
        // Special cases for small FFTs - direct scalar operations
        else if (_nbr_bits == 2) {
            f[1] = x[0] - x[2];
            f[3] = x[1] - x[3];
            
            const float b_0 = x[0] + x[2];
            const float b_2 = x[1] + x[3];
            
            f[0] = b_0 + b_2;
            f[2] = b_0 - b_2;
        }
        else if (_nbr_bits == 1) {
            f[0] = x[0] + x[1];
            f[1] = x[0] - x[1];
        }
        else {
            f[0] = x[0];
        }
    }
    
    // Double version using FMLA/FMLS
    static inline void butterfly_twiddle_f64x2(
        float64x2_t sf1r, float64x2_t sf1i,
        float64x2_t sf2r, float64x2_t sf2i,
        float64x2_t vcos, float64x2_t vsin,
        float64x2_t& dfr_pos, float64x2_t& dfr_neg,
        float64x2_t& dfi_pos, float64x2_t& dfi_neg)
    {
        float64x2_t vr = vmulq_f64(sf2r, vcos);
        vr = vfmsq_f64(vr, sf2i, vsin);
        
        float64x2_t vi = vmulq_f64(sf2r, vsin);
        vi = vfmaq_f64(vi, sf2i, vcos);
        
        dfr_pos = vaddq_f64(sf1r, vr);
        dfr_neg = vsubq_f64(sf1r, vr);
        dfi_pos = vaddq_f64(vi, sf1i);
        dfi_neg = vsubq_f64(vi, sf1i);
    }
    
    inline void do_fft_neon_d1(
        const double* __restrict x,
        double* __restrict f)
    {
        if (_nbr_bits > 2) {
            double *sf, *df;
            
            if (_nbr_bits & 1) {
                df = buffer_ptr;
                sf = f;
            } else {
                df = f;
                sf = buffer_ptr;
            }
            
            const int* lut = _bit_rev_lut->get_ptr();
            
            // ================================================================
            // Pass 1+2: Radix-4 with bit reversal (2-wide SIMD for double)
            // ================================================================
            int i = 0;
            
            for (; i + 8 <= _N; i += 8) {
                // Prefetch
                if (i + 16 <= _N) {
                    __builtin_prefetch(x + lut[i + 8], 0, 3);
                }
                
                // Process 2 radix-4 butterflies
                float64x2_t x0, x1, x2, x3;
                
                double x0_arr[2], x1_arr[2], x2_arr[2], x3_arr[2];
                for (int j = 0; j < 2; j++) {
                    int idx = i + j * 4;
                    x0_arr[j] = x[lut[idx]];
                    x1_arr[j] = x[lut[idx + 1]];
                    x2_arr[j] = x[lut[idx + 2]];
                    x3_arr[j] = x[lut[idx + 3]];
                }
                
                x0 = vld1q_f64(x0_arr);
                x1 = vld1q_f64(x1_arr);
                x2 = vld1q_f64(x2_arr);
                x3 = vld1q_f64(x3_arr);
                
                float64x2_t t0 = vaddq_f64(x0, x2);
                float64x2_t t1 = vaddq_f64(x1, x3);
                float64x2_t t2 = vsubq_f64(x0, x2);
                float64x2_t t3 = vsubq_f64(x1, x3);
                
                float64x2_t out0 = vaddq_f64(t0, t1);
                float64x2_t out2 = vsubq_f64(t0, t1);
                
                double out0_arr[2], out1_arr[2], out2_arr[2], out3_arr[2];
                vst1q_f64(out0_arr, out0);
                vst1q_f64(out1_arr, t2);
                vst1q_f64(out2_arr, out2);
                vst1q_f64(out3_arr, t3);
                
                for (int j = 0; j < 2; j++) {
                    int idx = i + j * 4;
                    df[idx]     = out0_arr[j];
                    df[idx + 1] = out1_arr[j];
                    df[idx + 2] = out2_arr[j];
                    df[idx + 3] = out3_arr[j];
                }
            }
            
            // Scalar remainder
            for (; i < _N; i += 4) {
                double* df2 = &df[i];
                double x0_s = x[lut[i]];
                double x1_s = x[lut[i + 1]];
                double x2_s = x[lut[i + 2]];
                double x3_s = x[lut[i + 3]];
                
                df2[0] = x0_s + x1_s + x2_s + x3_s;
                df2[1] = x0_s - x1_s;
                df2[2] = x0_s + x1_s - x2_s - x3_s;
                df2[3] = x2_s - x3_s;
            }
            
            // ================================================================
            // Pass 3: Radix-8
            // ================================================================
            const double SQ2_2_d = SQ2_2;
            
            for (i = 0; i < _N; i += 8) {
                double* sf2 = &sf[i];
                double* df2 = &df[i];
                
                sf2[0] = df2[0] + df2[4];
                sf2[4] = df2[0] - df2[4];
                sf2[2] = df2[2];
                sf2[6] = df2[6];
                
                double v = (df2[5] - df2[7]) * SQ2_2_d;
                sf2[1] = df2[1] + v;
                sf2[3] = df2[1] - v;
                
                v = (df2[5] + df2[7]) * SQ2_2_d;
                sf2[5] = v + df2[3];
                sf2[7] = v - df2[3];
            }
            
            // ================================================================
            // Passes 4+: Twiddle factor stages with FMLA/FMLS
            // ================================================================
            for (int pass = 3; pass < _nbr_bits; ++pass) {
                int nbr_coef = 1 << pass;
                int h_nbr_coef = nbr_coef >> 1;
                int d_nbr_coef = nbr_coef << 1;
                
                const double* cos_ptr = _twiddle_cache->get_cos_ptr(pass);
                const double* sin_ptr = _twiddle_cache->get_sin_ptr(pass);
                
                for (int idx = 0; idx < _N; idx += d_nbr_coef) {
                    double* sf1r = sf + idx;
                    double* sf2r = sf1r + nbr_coef;
                    double* dfr = df + idx;
                    double* dfi = dfr + nbr_coef;
                    
                    dfr[0] = sf1r[0] + sf2r[0];
                    dfi[0] = sf1r[0] - sf2r[0];
                    dfr[h_nbr_coef] = sf1r[h_nbr_coef];
                    dfi[h_nbr_coef] = sf2r[h_nbr_coef];
                    
                    double* sf1i = &sf1r[h_nbr_coef];
                    double* sf2i = &sf1i[nbr_coef];
                    
                    __builtin_prefetch(cos_ptr, 0, 3);
                    __builtin_prefetch(sin_ptr, 0, 3);
                    
                    // Vectorized loop (2-wide for double)
                    int j = 1;
                    for (; j + 2 <= h_nbr_coef; j += 2) {
                        if (j + 4 <= h_nbr_coef) {
                            __builtin_prefetch(cos_ptr + j + 2, 0, 3);
                            __builtin_prefetch(sin_ptr + j + 2, 0, 3);
                        }
                        
                        float64x2_t vcos = vld1q_f64(cos_ptr + j);
                        float64x2_t vsin = vld1q_f64(sin_ptr + j);
                        
                        float64x2_t sf1r_v = vld1q_f64(sf1r + j);
                        float64x2_t sf1i_v = vld1q_f64(sf1i + j);
                        float64x2_t sf2r_v = vld1q_f64(sf2r + j);
                        float64x2_t sf2i_v = vld1q_f64(sf2i + j);
                        
                        float64x2_t dfr_pos, dfr_neg, dfi_pos, dfi_neg;
                        butterfly_twiddle_f64x2(sf1r_v, sf1i_v, sf2r_v, sf2i_v,
                                               vcos, vsin,
                                               dfr_pos, dfr_neg, dfi_pos, dfi_neg);
                        
                        vst1q_f64(dfr + j, dfr_pos);
                        vst1q_f64(dfi + j, dfi_pos);
                        
                        double dfr_neg_arr[2], dfi_neg_arr[2];
                        vst1q_f64(dfr_neg_arr, dfr_neg);
                        vst1q_f64(dfi_neg_arr, dfi_neg);
                        
                        for (int k = 0; k < 2; k++) {
                            dfi[-(j + k)] = dfr_neg_arr[k];
                            dfi[nbr_coef - (j + k)] = dfi_neg_arr[k];
                        }
                    }
                    
                    // Scalar remainder
                    for (; j < h_nbr_coef; ++j) {
                        double c = cos_ptr[j];
                        double s = sin_ptr[j];
                        
                        double v = sf2r[j] * c - sf2i[j] * s;
                        dfr[j] = sf1r[j] + v;
                        dfi[-j] = sf1r[j] - v;
                        
                        v = sf2r[j] * s + sf2i[j] * c;
                        dfi[j] = v + sf1i[j];
                        dfi[nbr_coef - j] = v - sf1i[j];
                    }
                }
                
                double* tmp = df;
                df = sf;
                sf = tmp;
            }
        }
        else if (_nbr_bits == 2) {
            f[1] = x[0] - x[2];
            f[3] = x[1] - x[3];
            double b_0 = x[0] + x[2];
            double b_2 = x[1] + x[3];
            f[0] = b_0 + b_2;
            f[2] = b_0 - b_2;
        }
        else if (_nbr_bits == 1) {
            f[0] = x[0] + x[1];
            f[1] = x[0] - x[1];
        }
        else {
            f[0] = x[0];
        }
    }
    
    void do_fft_neon_d1_O(const double *_Nonnull x, double *_Nonnull f)
    {
        double c, s;
        
        if (likely(_nbr_bits > 2)) {
            double *sf, *df;
            
            // Initial prefetch
            __builtin_prefetch(x, 0, 3);
            __builtin_prefetch(_bit_rev_lut->get_ptr(), 0, 3);
            
            if (_nbr_bits & 1) {
                df = buffer_ptr;
                sf = f;
            } else {
                df = f;
                sf = buffer_ptr;
            }
            
            // First and second pass with bit-reversal
            constexpr int PREFETCH_DISTANCE = 8;
            auto lut = _bit_rev_lut->get_ptr();
            
            // Process elements in pairs for NEON optimization with doubles
#pragma unroll 2
            for (auto i = 0; i < _N; i += 4) {
                if (likely(i + PREFETCH_DISTANCE < _N)) {
                    __builtin_prefetch(&lut[i + PREFETCH_DISTANCE], 0, 3);
                    __builtin_prefetch(&x[lut[i + PREFETCH_DISTANCE]], 0, 3);
                }
                
                // Load individual bit-reversed elements
                double x0 = x[lut[i]];
                double x1 = x[lut[i+1]];
                double x2 = x[lut[i+2]];
                double x3 = x[lut[i+3]];
                
                // Compute butterfly operations directly
                df[i]   = x0 + x1 + x2 + x3;
                df[i+1] = x0 - x1;
                df[i+2] = x0 + x1 - x2 - x3;
                df[i+3] = x2 - x3;
            }
            
            // Third pass with SQ2_2 optimizations
            const double SQ2_2_val = SQ2_2;
            
            for (auto i = 0; i < _N; i += 8) {
                // Prefetch next block
                if (likely(i + 8 < _N)) {
                    __builtin_prefetch(&df[i + 8], 0, 3);
                }
                
                // Load elements in batches of 2 for NEON processing
                double df0 = df[i];
                double df1 = df[i+1];
                double df2 = df[i+2];
                double df3 = df[i+3];
                double df4 = df[i+4];
                double df5 = df[i+5];
                double df6 = df[i+6];
                double df7 = df[i+7];
                
                // Compute butterfly values
                sf[i]   = df0 + df4;
                sf[i+4] = df0 - df4;
                sf[i+2] = df2;
                sf[i+6] = df6;
                
                // SQ2_2 calculations
                double v = (df5 - df7) * SQ2_2_val;
                sf[i+1] = df1 + v;
                sf[i+3] = df1 - v;
                
                v = (df5 + df7) * SQ2_2_val;
                sf[i+5] = v + df3;
                sf[i+7] = v - df3;
            }
            
            // Next passes with twiddle factors
            for (auto pass = 3; pass < _nbr_bits; ++pass) {
                auto nbr_coef = 1 << pass;
                auto h_nbr_coef = nbr_coef >> 1;
                auto d_nbr_coef = nbr_coef << 1;
                
                for (auto i = 0; i < _N; i += d_nbr_coef) {
                    auto sf1r = sf + i;
                    auto sf2r = sf1r + nbr_coef;
                    auto dfr = df + i;
                    auto dfi = dfr + nbr_coef;
                    
                    // Prefetch for next block
                    if (likely(i + d_nbr_coef < _N)) {
                        __builtin_prefetch(&sf[i + d_nbr_coef], 0, 3);
                    }
                    
                    // Process extreme coefficients
                    double sf1r_0 = sf1r[0];
                    double sf2r_0 = sf2r[0];
                    
                    dfr[0] = sf1r_0 + sf2r_0;
                    dfi[0] = sf1r_0 - sf2r_0;
                    
                    dfr[h_nbr_coef] = sf1r[h_nbr_coef];
                    dfi[h_nbr_coef] = sf2r[h_nbr_coef];
                    
                    // Process conjugate complex numbers
                    auto sf1i = &sf1r[h_nbr_coef];
                    auto sf2i = &sf1i[nbr_coef];
                    
                    // Preload first twiddle factors
                    double c_next, s_next;
                    if (h_nbr_coef > 1) {
                        _twiddle_cache->get_twiddle(pass, 1, c_next, s_next);
                    }
                    
                    for (int j = 1; j < h_nbr_coef; ++j) {
                        // Use preloaded twiddle factors
                        c = c_next;
                        s = s_next;
                        
                        // Prefetch next iteration data
                        if (likely(j + 1 < h_nbr_coef)) {
                            __builtin_prefetch(&sf1r[j + 1], 0, 3);
                            __builtin_prefetch(&sf2r[j + 1], 0, 3);
                            _twiddle_cache->get_twiddle(pass, j + 1, c_next, s_next);
                        }
                        
                        // Load scalar values
                        double sf1r_j = sf1r[j];
                        double sf2r_j = sf2r[j];
                        double sf2i_j = sf2i[j];
                        
                        // Calculate v = sf2r[j] * c - sf2i[j] * s
                        double v = sf2r_j * c - sf2i_j * s;
                        
                        dfr[j] = sf1r_j + v;
                        dfi[-j] = sf1r_j - v;
                        
                        // Calculate v = sf2r[j] * s + sf2i[j] * c
                        double sf1i_j = sf1i[j];
                        v = sf2r_j * s + sf2i_j * c;
                        
                        dfi[j] = v + sf1i_j;
                        dfi[nbr_coef - j] = v - sf1i_j;
                    }
                }
                
                // Prepare for next pass
                auto tmp = df;
                df = sf;
                sf = tmp;
            }
        }
        // Special cases for small FFTs - direct scalar operations
        else if (_nbr_bits == 2) {
            f[1] = x[0] - x[2];
            f[3] = x[1] - x[3];
            
            const double b_0 = x[0] + x[2];
            const double b_2 = x[1] + x[3];
            
            f[0] = b_0 + b_2;
            f[2] = b_0 - b_2;
        }
        else if (_nbr_bits == 1) {
            f[0] = x[0] + x[1];
            f[1] = x[0] - x[1];
        }
        else {
            f[0] = x[0];
        }
    }
    
    
    static inline void inverse_butterfly_twiddle_f32x4(
        float32x4_t vr, float32x4_t vi,
        float32x4_t vcos, float32x4_t vsin,
        float32x4_t& df2r, float32x4_t& df2i)
    {
        // df2r = vr*cos + vi*sin
        df2r = vmulq_f32(vr, vcos);
        df2r = vfmaq_f32(df2r, vi, vsin);
        
        // df2i = vi*cos - vr*sin
        df2i = vmulq_f32(vi, vcos);
        df2i = vfmsq_f32(df2i, vr, vsin);
    }
    
    void do_ifft_neon_f1(const float *__restrict f, float *__restrict x, bool do_scale = false)
    {
        const float c2 = 2.0f;
        float mul = do_scale ? (1.0f / static_cast<float>(_N)) : 1.0f;
   
        if (_nbr_bits > 2) {
            float* sf = const_cast<float*>(f);
            float* df;
            float* df_temp;
            
            if (_nbr_bits & 1) {
                df = buffer_ptr;
                df_temp = x;
            } else {
                df = x;
                df_temp = buffer_ptr;
            }
            
            // ================================================================
            // Inverse passes with FMLA/FMLS
            // ================================================================
            for (int pass = _nbr_bits - 1; pass >= 3; --pass) {
                int nbr_coef = 1 << pass;
                int h_nbr_coef = nbr_coef >> 1;
                int d_nbr_coef = nbr_coef << 1;
               
                const float* cos_ptr = _twiddle_cache->get_cos_ptr(pass);
                const float* sin_ptr = _twiddle_cache->get_sin_ptr(pass);
                
                for (int i = 0; i < _N; i += d_nbr_coef) {
                    float* sfr = &sf[i];
                    float* sfi = &sfr[nbr_coef];
                    float* df1r = &df[i];
                    float* df2r = &df1r[nbr_coef];
                    
                    df1r[0] = sfr[0] + sfr[nbr_coef];
                    df2r[0] = sfr[0] - sfr[nbr_coef];
                    df1r[h_nbr_coef] = sfr[h_nbr_coef] * c2;
                    df2r[h_nbr_coef] = sfi[h_nbr_coef] * c2;
                    
                    float* df1i = &df1r[h_nbr_coef];
                    float* df2i = &df1i[nbr_coef];
                    
                    __builtin_prefetch(cos_ptr, 0, 3);
                    __builtin_prefetch(sin_ptr, 0, 3);
                    
                    // Vectorized loop
                    int j = 1;
                    for (; j + 4 <= h_nbr_coef; j += 4) {
                        if (j + 8 <= h_nbr_coef) {
                            __builtin_prefetch(cos_ptr + j + 4, 0, 3);
                            __builtin_prefetch(sin_ptr + j + 4, 0, 3);
                        }
                        
                        float32x4_t vcos = vld1q_f32(cos_ptr + j);
                        float32x4_t vsin = vld1q_f32(sin_ptr + j);
                        
                        // Load source data with negative index handling
                        float32x4_t sfr_v = vld1q_f32(sfr + j);
                        float32x4_t sfi_v = vld1q_f32(sfi + j);
                        
                        // Gather for negative indices
                        float sfi_neg_arr[4], sfi_conj_arr[4];
                        for (int k = 0; k < 4; k++) {
                            sfi_neg_arr[k] = sfi[-(j + k)];
                            sfi_conj_arr[k] = sfi[nbr_coef - (j + k)];
                        }
                        float32x4_t sfi_neg_v = vld1q_f32(sfi_neg_arr);
                        float32x4_t sfi_conj_v = vld1q_f32(sfi_conj_arr);
                        
                        // Compute intermediates
                        float32x4_t df1r_v = vaddq_f32(sfr_v, sfi_neg_v);
                        float32x4_t df1i_v = vsubq_f32(sfi_v, sfi_conj_v);
                        
                        float32x4_t vr = vsubq_f32(sfr_v, sfi_neg_v);
                        float32x4_t vi = vaddq_f32(sfi_v, sfi_conj_v);
                        
                        // FMLA/FMLS butterfly
                        float32x4_t df2r_v, df2i_v;
                        inverse_butterfly_twiddle_f32x4(vr, vi, vcos, vsin, df2r_v, df2i_v);
                        
                        // Store
                        vst1q_f32(df1r + j, df1r_v);
                        vst1q_f32(df1i + j, df1i_v);
                        vst1q_f32(df2r + j, df2r_v);
                        vst1q_f32(df2i + j, df2i_v);
                    }
                    
                    // Scalar remainder
                    for (; j < h_nbr_coef; ++j) {
                        df1r[j] = sfr[j] + sfi[-j];
                        df1i[j] = sfi[j] - sfi[nbr_coef - j];
                        
                        float c = cos_ptr[j];
                        float s = sin_ptr[j];
                        
                        float vr = sfr[j] - sfi[-j];
                        float vi = sfi[j] + sfi[nbr_coef - j];
                        
                        df2r[j] = vr * c + vi * s;
                        df2i[j] = vi * c - vr * s;
                    }
                }
                
                if (pass < _nbr_bits - 1) {
                    float* tmp = df;
                    df = sf;
                    sf = tmp;
                } else {
                    sf = df;
                    df = df_temp;
                }
            }
            
            // ================================================================
            // Antepenultimate pass (radix-8 inverse)
            // ================================================================
            const float sq2_2 = SQ2_2;
            
            for (int i = 0; i < _N; i += 8) {
                float* df2 = &df[i];
                float* sf2 = &sf[i];
                
                float vr = sf2[1] - sf2[3];
                float vi = sf2[5] + sf2[7];
                
                df2[0] = sf2[0] + sf2[4];
                df2[1] = sf2[1] + sf2[3];
                df2[2] = sf2[2] * c2;
                df2[3] = sf2[5] - sf2[7];
                df2[4] = sf2[0] - sf2[4];
                df2[5] = (vr + vi) * sq2_2;
                df2[6] = sf2[6] * c2;
                df2[7] = (vi - vr) * sq2_2;
            }
            
            // ================================================================
            // Final passes with bit reversal and scaling
            // ================================================================
            const int* lut_ptr = _bit_rev_lut->get_ptr();
            
            float32x4_t vmul = vdupq_n_f32(mul);
            float32x4_t vc2 = vdupq_n_f32(c2);
            
            for (int i = 0; i < _N; i += 8) {
                const int* lut = lut_ptr + i;
                float* sf2 = &df[i];
                
                // First 4
                float32x4_t v0 = vld1q_f32(sf2);
                float b_0 = vgetq_lane_f32(v0, 0) + vgetq_lane_f32(v0, 2);
                float b_2 = vgetq_lane_f32(v0, 0) - vgetq_lane_f32(v0, 2);
                float b_1 = vgetq_lane_f32(v0, 1) * c2;
                float b_3 = vgetq_lane_f32(v0, 3) * c2;
                
                x[lut[0]] = (b_0 + b_1) * mul;
                x[lut[1]] = (b_0 - b_1) * mul;
                x[lut[2]] = (b_2 + b_3) * mul;
                x[lut[3]] = (b_2 - b_3) * mul;
                
                // Second 4
                float32x4_t v1 = vld1q_f32(sf2 + 4);
                b_0 = vgetq_lane_f32(v1, 0) + vgetq_lane_f32(v1, 2);
                b_2 = vgetq_lane_f32(v1, 0) - vgetq_lane_f32(v1, 2);
                b_1 = vgetq_lane_f32(v1, 1) * c2;
                b_3 = vgetq_lane_f32(v1, 3) * c2;
                
                x[lut[4]] = (b_0 + b_1) * mul;
                x[lut[5]] = (b_0 - b_1) * mul;
                x[lut[6]] = (b_2 + b_3) * mul;
                x[lut[7]] = (b_2 - b_3) * mul;
            }
        }
        else if (_nbr_bits == 2) {
            float b_0 = f[0] + f[2];
            float b_2 = f[0] - f[2];
            x[0] = (b_0 + f[1] * c2) * mul;
            x[2] = (b_0 - f[1] * c2) * mul;
            x[1] = (b_2 + f[3] * c2) * mul;
            x[3] = (b_2 - f[3] * c2) * mul;
        }
        else if (_nbr_bits == 1) {
            x[0] = (f[0] + f[1]) * mul;
            x[1] = (f[0] - f[1]) * mul;
        }
        else {
            x[0] = f[0] * mul;
        }
    }
    
    void do_ifft_neon_f1_O(const float *_Nonnull f, float *_Nonnull x, bool do_scale = false)
    {
        const float c2 = 2.0f;
        
        // Initialize scaling factor
        float mul = 1.0f;
        if (unlikely(do_scale)) {
            mul = 1.0f / (float)_N;
        }
        
        if (likely(_nbr_bits > 2)) {
            float *sf = (float*)f;
            float *df;
            float *df_temp;
            
            if (_nbr_bits & 1) {
                df = buffer_ptr;
                df_temp = x;
            } else {
                df = x;
                df_temp = buffer_ptr;
            }
            
            // First pass with NEON optimizations where possible
            for (auto pass = _nbr_bits - 1; pass >= 3; --pass) {
                auto nbr_coef = 1 << pass;
                auto h_nbr_coef = nbr_coef >> 1;
                auto d_nbr_coef = nbr_coef << 1;
                
                for (auto i = 0; i < _N; i += d_nbr_coef) {
                    auto sfr = &sf[i];
                    auto sfi = &sfr[nbr_coef];
                    auto df1r = &df[i];
                    auto df2r = &df1r[nbr_coef];
                    
                    // Prefetch next block
                    if (likely(i + d_nbr_coef < _N)) {
                        __builtin_prefetch(&sf[i + d_nbr_coef], 0, 3);
                    }
                    
                    // Process extreme coefficients
                    float sfr_0 = sfr[0];
                    float sfr_nbr_coef = sfr[nbr_coef];
                    
                    df1r[0] = sfr_0 + sfr_nbr_coef;
                    df2r[0] = sfr_0 - sfr_nbr_coef;
                    
                    // Process h_nbr_coef coefficients with c2 multiply
                    df1r[h_nbr_coef] = sfr[h_nbr_coef] * c2;
                    df2r[h_nbr_coef] = sfi[h_nbr_coef] * c2;
                    
                    // Process conjugate complex numbers
                    auto df1i = &df1r[h_nbr_coef];
                    auto df2i = &df1i[nbr_coef];
                    
                    // Preload first twiddle factors
                    float c_next, s_next;
                    if (h_nbr_coef > 1) {
                        _twiddle_cache->get_twiddle(pass, 1, c_next, s_next);
                    }
                    
                    for (int j = 1; j < h_nbr_coef; ++j) {
                        // Use preloaded twiddle factors
                        float c = c_next;
                        float s = s_next;
                        
                        // Prefetch next iteration data
                        if (likely(j + 1 < h_nbr_coef)) {
                            __builtin_prefetch(&sfr[j + 1], 0, 3);
                            __builtin_prefetch(&sfi[-(j + 1)], 0, 3);
                            _twiddle_cache->get_twiddle(pass, j + 1, c_next, s_next);
                        }
                        
                        // Load scalar values
                        float sfr_j = sfr[j];
                        float sfi_neg_j = sfi[-j];
                        float sfi_j = sfi[j];
                        float sfi_nbr_j = sfi[nbr_coef - j];
                        
                        // Calculate df1r and df1i
                        df1r[j] = sfr_j + sfi_neg_j;
                        df1i[j] = sfi_j - sfi_nbr_j;
                        
                        // Calculate vr and vi
                        float vr = sfr_j - sfi_neg_j;
                        float vi = sfi_j + sfi_nbr_j;
                        
                        // Calculate df2r and df2i
                        df2r[j] = vr * c + vi * s;
                        df2i[j] = vi * c - vr * s;
                    }
                }
                
                // Prepare for next pass
                if (pass < _nbr_bits - 1) {
                    auto tmp = df;
                    df = sf;
                    sf = tmp;
                } else {
                    sf = df;
                    df = df_temp;
                }
            }
            
            // Antepenultimate pass with SQ2_2 optimizations
            const float SQ2_2_val = SQ2_2;
            
            for (auto i = 0; i < _N; i += 8) {
                // Prefetch next block
                if (likely(i + 8 < _N)) {
                    __builtin_prefetch(&sf[i + 8], 0, 3);
                }
                
                // Load scalar values
                float f0 = sf[i];
                float f4 = sf[i+4];
                
                float sum04 = f0 + f4;
                float diff04 = f0 - f4;
                
                // Store sum and difference
                df[i]   = sum04;
                df[i+4] = diff04;
                
                // Process c2 multiplications
                float f2 = sf[i+2];
                float f6 = sf[i+6];
                
                df[i+2] = f2 * c2;
                df[i+6] = f6 * c2;
                
                // Load additional data
                float f1 = sf[i+1];
                float f3 = sf[i+3];
                float f5 = sf[i+5];
                float f7 = sf[i+7];
                
                // Simple additions and subtractions
                df[i+1] = f1 + f3;
                df[i+3] = f5 - f7;
                
                // SQ2_2 calculations
                float vr = f1 - f3;
                float vi = f5 + f7;
                
                df[i+5] = (vr + vi) * SQ2_2_val;
                df[i+7] = (vi - vr) * SQ2_2_val;
            }
            
            // Penultimate and last pass with bit-reversal
            auto lut_ptr = _bit_rev_lut->get_ptr();
            
            for (auto i = 0; i < _N; i += 8) {
                auto lut = lut_ptr + i;
                auto sf2 = &df[i];
                
                // Prefetch output locations
                if (likely(i + 8 < _N)) {
                    __builtin_prefetch(&x[lut[8]], 1, 0);
                }
                
                // Process first 4 outputs
                {
                    float sf0 = sf2[0];
                    float sf1 = sf2[1];
                    float sf2val = sf2[2];
                    float sf3 = sf2[3];
                    
                    // Butterfly calculation
                    float b_0 = sf0 + sf2val;
                    float b_2 = sf0 - sf2val;
                    float b_1 = sf1 * c2;
                    float b_3 = sf3 * c2;
                    
                    // Apply scaling and store with bit-reversal
                    x[lut[0]] = (b_0 + b_1) * mul;
                    x[lut[1]] = (b_0 - b_1) * mul;
                    x[lut[2]] = (b_2 + b_3) * mul;
                    x[lut[3]] = (b_2 - b_3) * mul;
                }
                
                // Process second 4 outputs
                {
                    float sf4 = sf2[4];
                    float sf5 = sf2[5];
                    float sf6 = sf2[6];
                    float sf7 = sf2[7];
                    
                    // Butterfly calculation
                    float b_0 = sf4 + sf6;
                    float b_2 = sf4 - sf6;
                    float b_1 = sf5 * c2;
                    float b_3 = sf7 * c2;
                    
                    // Apply scaling and store with bit-reversal
                    x[lut[4]] = (b_0 + b_1) * mul;
                    x[lut[5]] = (b_0 - b_1) * mul;
                    x[lut[6]] = (b_2 + b_3) * mul;
                    x[lut[7]] = (b_2 - b_3) * mul;
                }
            }
        }
        // Special cases for small IFFTs with direct scalar operations
        else if (unlikely(_nbr_bits == 2)) {
            // 4-point IFFT
            const float b_0 = f[0] + f[2];
            const float b_2 = f[0] - f[2];
            const float f1_c2 = f[1] * c2;
            const float f3_c2 = f[3] * c2;
            
            x[0] = (b_0 + f1_c2) * mul;
            x[2] = (b_0 - f1_c2) * mul;
            x[1] = (b_2 + f3_c2) * mul;
            x[3] = (b_2 - f3_c2) * mul;
        }
        else if (unlikely(_nbr_bits == 1)) {
            // 2-point IFFT
            x[0] = (f[0] + f[1]) * mul;
            x[1] = (f[0] - f[1]) * mul;
        }
        else {
            // 1-point IFFT
            x[0] = f[0] * mul;
        }
    }
    
    
    static inline void inverse_butterfly_twiddle_f64x2(
        float64x2_t vr, float64x2_t vi,
        float64x2_t vcos, float64x2_t vsin,
        float64x2_t& df2r, float64x2_t& df2i)
    {
        df2r = vmulq_f64(vr, vcos);
        df2r = vfmaq_f64(df2r, vi, vsin);
        
        df2i = vmulq_f64(vi, vcos);
        df2i = vfmsq_f64(df2i, vr, vsin);
    }
    
    inline void do_ifft_neon_d1(
        const double* __restrict f,
        double* __restrict x,
        bool do_scale)
    {
        const double c2 = 2.0;
        double mul = do_scale ? (1.0 / double(_N)) : 1.0;
        
        if (_nbr_bits > 2) {
            double* sf = (double*)f;
            double* df;
            double* df_temp;
            
            if (_nbr_bits & 1) {
                df = buffer_ptr;
                df_temp = x;
            } else {
                df = x;
                df_temp = buffer_ptr;
            }
            
            // Inverse passes with FMLA/FMLS
            for (int pass = _nbr_bits - 1; pass >= 3; --pass) {
                int nbr_coef = 1 << pass;
                int h_nbr_coef = nbr_coef >> 1;
                int d_nbr_coef = nbr_coef << 1;
                
                const double* cos_ptr = _twiddle_cache->get_cos_ptr(pass);
                const double* sin_ptr = _twiddle_cache->get_sin_ptr(pass);
                
                for (int i = 0; i < _N; i += d_nbr_coef) {
                    double* sfr = &sf[i];
                    double* sfi = &sfr[nbr_coef];
                    double* df1r = &df[i];
                    double* df2r = &df1r[nbr_coef];
                    
                    df1r[0] = sfr[0] + sfr[nbr_coef];
                    df2r[0] = sfr[0] - sfr[nbr_coef];
                    df1r[h_nbr_coef] = sfr[h_nbr_coef] * c2;
                    df2r[h_nbr_coef] = sfi[h_nbr_coef] * c2;
                    
                    double* df1i = &df1r[h_nbr_coef];
                    double* df2i = &df1i[nbr_coef];
                    
                    __builtin_prefetch(cos_ptr, 0, 3);
                    __builtin_prefetch(sin_ptr, 0, 3);
                    
                    // Vectorized loop (2-wide)
                    int j = 1;
                    for (; j + 2 <= h_nbr_coef; j += 2) {
                        if (j + 4 <= h_nbr_coef) {
                            __builtin_prefetch(cos_ptr + j + 2, 0, 3);
                            __builtin_prefetch(sin_ptr + j + 2, 0, 3);
                        }
                        
                        float64x2_t vcos = vld1q_f64(cos_ptr + j);
                        float64x2_t vsin = vld1q_f64(sin_ptr + j);
                        
                        float64x2_t sfr_v = vld1q_f64(sfr + j);
                        float64x2_t sfi_v = vld1q_f64(sfi + j);
                        
                        double sfi_neg_arr[2], sfi_conj_arr[2];
                        for (int k = 0; k < 2; k++) {
                            sfi_neg_arr[k] = sfi[-(j + k)];
                            sfi_conj_arr[k] = sfi[nbr_coef - (j + k)];
                        }
                        float64x2_t sfi_neg_v = vld1q_f64(sfi_neg_arr);
                        float64x2_t sfi_conj_v = vld1q_f64(sfi_conj_arr);
                        
                        float64x2_t df1r_v = vaddq_f64(sfr_v, sfi_neg_v);
                        float64x2_t df1i_v = vsubq_f64(sfi_v, sfi_conj_v);
                        
                        float64x2_t vr = vsubq_f64(sfr_v, sfi_neg_v);
                        float64x2_t vi = vaddq_f64(sfi_v, sfi_conj_v);
                        
                        float64x2_t df2r_v, df2i_v;
                        inverse_butterfly_twiddle_f64x2(vr, vi, vcos, vsin, df2r_v, df2i_v);
                        
                        vst1q_f64(df1r + j, df1r_v);
                        vst1q_f64(df1i + j, df1i_v);
                        vst1q_f64(df2r + j, df2r_v);
                        vst1q_f64(df2i + j, df2i_v);
                    }
                    
                    // Scalar remainder
                    for (; j < h_nbr_coef; ++j) {
                        df1r[j] = sfr[j] + sfi[-j];
                        df1i[j] = sfi[j] - sfi[nbr_coef - j];
                        
                        double c = cos_ptr[j];
                        double s = sin_ptr[j];
                        
                        double vr = sfr[j] - sfi[-j];
                        double vi = sfi[j] + sfi[nbr_coef - j];
                        
                        df2r[j] = vr * c + vi * s;
                        df2i[j] = vi * c - vr * s;
                    }
                }
                
                if (pass < _nbr_bits - 1) {
                    double* tmp = df;
                    df = sf;
                    sf = tmp;
                } else {
                    sf = df;
                    df = df_temp;
                }
            }
            
            // Antepenultimate pass
            const double sq2_2 = SQ2_2;
            
            for (int i = 0; i < _N; i += 8) {
                double* df2 = &df[i];
                double* sf2 = &sf[i];
                
                double vr = sf2[1] - sf2[3];
                double vi = sf2[5] + sf2[7];
                
                df2[0] = sf2[0] + sf2[4];
                df2[1] = sf2[1] + sf2[3];
                df2[2] = sf2[2] * c2;
                df2[3] = sf2[5] - sf2[7];
                df2[4] = sf2[0] - sf2[4];
                df2[5] = (vr + vi) * sq2_2;
                df2[6] = sf2[6] * c2;
                df2[7] = (vi - vr) * sq2_2;
            }
            
            // Final passes with bit reversal and scaling
            const int* lut_ptr = _bit_rev_lut->get_ptr();
            
            for (int i = 0; i < _N; i += 8) {
                const int* lut = lut_ptr + i;
                double* sf2 = &df[i];
                
                double b_0 = sf2[0] + sf2[2];
                double b_2 = sf2[0] - sf2[2];
                double b_1 = sf2[1] * c2;
                double b_3 = sf2[3] * c2;
                
                x[lut[0]] = (b_0 + b_1) * mul;
                x[lut[1]] = (b_0 - b_1) * mul;
                x[lut[2]] = (b_2 + b_3) * mul;
                x[lut[3]] = (b_2 - b_3) * mul;
                
                b_0 = sf2[4] + sf2[6];
                b_2 = sf2[4] - sf2[6];
                b_1 = sf2[5] * c2;
                b_3 = sf2[7] * c2;
                
                x[lut[4]] = (b_0 + b_1) * mul;
                x[lut[5]] = (b_0 - b_1) * mul;
                x[lut[6]] = (b_2 + b_3) * mul;
                x[lut[7]] = (b_2 - b_3) * mul;
            }
        }
        else if (_nbr_bits == 2) {
            double b_0 = f[0] + f[2];
            double b_2 = f[0] - f[2];
            x[0] = (b_0 + f[1] * c2) * mul;
            x[2] = (b_0 - f[1] * c2) * mul;
            x[1] = (b_2 + f[3] * c2) * mul;
            x[3] = (b_2 - f[3] * c2) * mul;
        }
        else if (_nbr_bits == 1) {
            x[0] = (f[0] + f[1]) * mul;
            x[1] = (f[0] - f[1]) * mul;
        }
        else {
            x[0] = f[0] * mul;
        }
    }

    
    void do_ifft_neon_d1_O(const double *_Nonnull f, double *_Nonnull x, bool do_scale = false)
    {
        // Initialize constants
        const double c2 = 2.0;
        
        // Initialize scaling factor
        double mul = 1.0;
        if (unlikely(do_scale)) {
            mul = 1.0 / (double)_N;
        }
        
        if (likely(_nbr_bits > 2)) {
            double *sf = (double*)f;
            double *df;
            double *df_temp;
            
            if (_nbr_bits & 1) {
                df = buffer_ptr;
                df_temp = x;
            } else {
                df = x;
                df_temp = buffer_ptr;
            }
            
            // First pass with NEON optimizations where possible
            for (auto pass = _nbr_bits - 1; pass >= 3; --pass) {
                auto nbr_coef = 1 << pass;
                auto h_nbr_coef = nbr_coef >> 1;
                auto d_nbr_coef = nbr_coef << 1;
                
                for (auto i = 0; i < _N; i += d_nbr_coef) {
                    auto sfr = &sf[i];
                    auto sfi = &sfr[nbr_coef];
                    auto df1r = &df[i];
                    auto df2r = &df1r[nbr_coef];
                    
                    // Prefetch next block
                    if (likely(i + d_nbr_coef < _N)) {
                        __builtin_prefetch(&sf[i + d_nbr_coef], 0, 3);
                    }
                    
                    // Process extreme coefficients with scalar operations
                    double sfr_0 = sfr[0];
                    double sfr_nbr_coef = sfr[nbr_coef];
                    
                    df1r[0] = sfr_0 + sfr_nbr_coef;
                    df2r[0] = sfr_0 - sfr_nbr_coef;
                    
                    // Process h_nbr_coef with c2 multiply
                    df1r[h_nbr_coef] = sfr[h_nbr_coef] * c2;
                    df2r[h_nbr_coef] = sfi[h_nbr_coef] * c2;
                    
                    // Process conjugate complex numbers
                    auto df1i = &df1r[h_nbr_coef];
                    auto df2i = &df1i[nbr_coef];
                    
                    // Preload first twiddle factors
                    double c_next, s_next;
                    if (h_nbr_coef > 1) {
                        _twiddle_cache->get_twiddle(pass, 1, c_next, s_next);
                    }
                    
                    for (int j = 1; j < h_nbr_coef; ++j) {
                        // Use preloaded twiddle factors
                        double c = c_next;
                        double s = s_next;
                        
                        // Prefetch next iteration data
                        if (likely(j + 1 < h_nbr_coef)) {
                            __builtin_prefetch(&sfr[j + 1], 0, 3);
                            __builtin_prefetch(&sfi[-(j + 1)], 0, 3);
                            _twiddle_cache->get_twiddle(pass, j + 1, c_next, s_next);
                        }
                        
                        // Load scalar values
                        double sfr_j = sfr[j];
                        double sfi_neg_j = sfi[-j];
                        double sfi_j = sfi[j];
                        double sfi_nbr_j = sfi[nbr_coef - j];
                        
                        // Calculate df1r and df1i values
                        df1r[j] = sfr_j + sfi_neg_j;
                        df1i[j] = sfi_j - sfi_nbr_j;
                        
                        // Calculate vr and vi
                        double vr = sfr_j - sfi_neg_j;
                        double vi = sfi_j + sfi_nbr_j;
                        
                        // Calculate with scalar operations
                        df2r[j] = vr * c + vi * s;
                        df2i[j] = vi * c - vr * s;
                    }
                }
                
                // Prepare for next pass
                if (pass < _nbr_bits - 1) {
                    auto tmp = df;
                    df = sf;
                    sf = tmp;
                } else {
                    sf = df;
                    df = df_temp;
                }
            }
            
            // Antepenultimate pass with SQ2_2 optimizations
            const double SQ2_2_val = SQ2_2;
            
            for (auto i = 0; i < _N; i += 8) {
                // Prefetch next block
                if (likely(i + 8 < _N)) {
                    __builtin_prefetch(&sf[i + 8], 0, 3);
                }
                
                // Load scalar values
                double f0 = sf[i];
                double f4 = sf[i+4];
                
                double sum04 = f0 + f4;
                double diff04 = f0 - f4;
                
                // Store sum and difference
                df[i]   = sum04;
                df[i+4] = diff04;
                
                // Process c2 multiplications
                double f2 = sf[i+2];
                double f6 = sf[i+6];
                
                df[i+2] = f2 * c2;
                df[i+6] = f6 * c2;
                
                // Load additional data
                double f1 = sf[i+1];
                double f3 = sf[i+3];
                double f5 = sf[i+5];
                double f7 = sf[i+7];
                
                // Simple additions and subtractions
                df[i+1] = f1 + f3;
                df[i+3] = f5 - f7;
                
                // SQ2_2 calculations
                double vr = f1 - f3;
                double vi = f5 + f7;
                
                df[i+5] = (vr + vi) * SQ2_2_val;
                df[i+7] = (vi - vr) * SQ2_2_val;
            }
            
            // Penultimate and last pass with bit-reversal
            auto lut_ptr = _bit_rev_lut->get_ptr();
            
            for (auto i = 0; i < _N; i += 8) {
                auto lut = lut_ptr + i;
                auto sf2 = &df[i];
                
                // Prefetch output locations
                if (likely(i + 8 < _N)) {
                    __builtin_prefetch(&x[lut[8]], 1, 0);
                }
                
                // Process first 4 outputs
                {
                    double sf0 = sf2[0];
                    double sf1 = sf2[1];
                    double sf2val = sf2[2];
                    double sf3 = sf2[3];
                    
                    // Calculate butterfly values
                    double b_0 = sf0 + sf2val;
                    double b_2 = sf0 - sf2val;
                    double b_1 = sf1 * c2;
                    double b_3 = sf3 * c2;
                    
                    // Apply scaling and store with bit-reversal
                    x[lut[0]] = (b_0 + b_1) * mul;
                    x[lut[1]] = (b_0 - b_1) * mul;
                    x[lut[2]] = (b_2 + b_3) * mul;
                    x[lut[3]] = (b_2 - b_3) * mul;
                }
                
                // Process second 4 outputs
                {
                    double sf4 = sf2[4];
                    double sf5 = sf2[5];
                    double sf6 = sf2[6];
                    double sf7 = sf2[7];
                    
                    // Calculate butterfly values
                    double b_0 = sf4 + sf6;
                    double b_2 = sf4 - sf6;
                    double b_1 = sf5 * c2;
                    double b_3 = sf7 * c2;
                    
                    // Apply scaling and store with bit-reversal
                    x[lut[4]] = (b_0 + b_1) * mul;
                    x[lut[5]] = (b_0 - b_1) * mul;
                    x[lut[6]] = (b_2 + b_3) * mul;
                    x[lut[7]] = (b_2 - b_3) * mul;
                }
            }
        }
        // Special cases for small IFFTs
        else if (unlikely(_nbr_bits == 2)) {
            // 4-point IFFT
            const double b_0 = f[0] + f[2];
            const double b_2 = f[0] - f[2];
            const double f1_c2 = f[1] * c2;
            const double f3_c2 = f[3] * c2;
            
            x[0] = (b_0 + f1_c2) * mul;
            x[2] = (b_0 - f1_c2) * mul;
            x[1] = (b_2 + f3_c2) * mul;
            x[3] = (b_2 - f3_c2) * mul;
        }
        else if (unlikely(_nbr_bits == 1)) {
            // 2-point IFFT
            x[0] = (f[0] + f[1]) * mul;
            x[1] = (f[0] - f[1]) * mul;
        }
        else {
            // 1-point IFFT
            x[0] = f[0] * mul;
        }
    }
    
    void do_fft_neon_f2(const simd_float2 *_Nonnull x, simd_float2 *_Nonnull f)
    {
        float c, s;
        
        if (likely(_nbr_bits > 2)) {
            simd_float2 *sf, *df;
            
            // First/second pass with bit-reversal
            constexpr int PREFETCH_DISTANCE = 8;
            auto lut = _bit_rev_lut->get_ptr();
            
            // Initial prefetch
            __builtin_prefetch(x, 0, 3);
            __builtin_prefetch(lut, 0, 3);
            
            if (_nbr_bits & 1) {
                df = buffer_ptr;
                sf = f;
            } else {
                df = f;
                sf = buffer_ptr;
            }
            
#pragma unroll 2
            for (auto i = 0; i < _N; i += 4) {
                if (likely(i + PREFETCH_DISTANCE < _N)) {
                    __builtin_prefetch(&lut[i + PREFETCH_DISTANCE], 0, 3);
                    __builtin_prefetch(&x[lut[i + PREFETCH_DISTANCE]], 0, 3);
                }
                
                // For simd_float2, load 2 floats at a time with proper casting
                float32x2_t x0 = vld1_f32((float*)&x[lut[i]]);
                float32x2_t x1 = vld1_f32((float*)&x[lut[i+1]]);
                float32x2_t x2 = vld1_f32((float*)&x[lut[i+2]]);
                float32x2_t x3 = vld1_f32((float*)&x[lut[i+3]]);
                
                // Compute butterfly pattern with 2-element vectors
                float32x2_t sum01 = vadd_f32(x0, x1);
                float32x2_t diff01 = vsub_f32(x0, x1);
                float32x2_t sum23 = vadd_f32(x2, x3);
                float32x2_t diff23 = vsub_f32(x2, x3);
                
                // Store with proper casting
                float* df_ptr = (float*)&df[i];
                vst1_f32(df_ptr, vadd_f32(sum01, sum23));
                vst1_f32(df_ptr + 2, diff01);
                vst1_f32(df_ptr + 4, vsub_f32(sum01, sum23));
                vst1_f32(df_ptr + 6, diff23);
            }
            
            // Third pass with SQ2_2 optimizations
            const float32x2_t sq2_constants = {-SQ2_2, SQ2_2};
            
            for (auto i = 0; i < _N; i += 8) {
                // Prefetch next block
                if (likely(i + 8 < _N)) {
                    __builtin_prefetch(&df[i + 8], 0, 3);
                }
                
                // Load with proper casting
                float32x2_t df0 = vld1_f32((float*)&df[i]);
                float32x2_t df4 = vld1_f32((float*)&df[i+4]);
                
                float32x2_t sum04 = vadd_f32(df0, df4);
                float32x2_t diff04 = vsub_f32(df0, df4);
                
                float32x2_t df2val = vld1_f32((float*)&df[i+2]);
                float32x2_t df6val = vld1_f32((float*)&df[i+6]);
                
                // Store early results with proper casting
                vst1_f32((float*)&sf[i], sum04);
                vst1_f32((float*)&sf[i+4], diff04);
                vst1_f32((float*)&sf[i+2], df2val);
                vst1_f32((float*)&sf[i+6], df6val);
                
                // Load more data with proper casting
                float32x2_t df1 = vld1_f32((float*)&df[i+1]);
                float32x2_t df3 = vld1_f32((float*)&df[i+3]);
                float32x2_t df5 = vld1_f32((float*)&df[i+5]);
                float32x2_t df7 = vld1_f32((float*)&df[i+7]);
                
                // Calculate butterfly with optimized operations
                // For 2-element vectors, use appropriate intrinsics
                float32x2_t v1 = vmul_n_f32(df5, vget_lane_f32(sq2_constants, 0));
                v1 = vmla_n_f32(v1, df7, vget_lane_f32(sq2_constants, 0));
                
                float32x2_t v2 = vmul_n_f32(df5, vget_lane_f32(sq2_constants, 1));
                v2 = vmla_n_f32(v2, df7, vget_lane_f32(sq2_constants, 1));
                
                // Store final results with proper casting
                vst1_f32((float*)&sf[i+1], vadd_f32(df1, v1));
                vst1_f32((float*)&sf[i+3], vsub_f32(df1, v1));
                vst1_f32((float*)&sf[i+5], vadd_f32(v2, df3));
                vst1_f32((float*)&sf[i+7], vsub_f32(v2, df3));
            }
            
            // Later passes with twiddle factors
            for (auto pass = 3; pass < _nbr_bits; ++pass) {
                auto nbr_coef = 1 << pass;
                auto h_nbr_coef = nbr_coef >> 1;
                auto d_nbr_coef = nbr_coef << 1;
                
                for (auto i = 0; i < _N; i += d_nbr_coef) {
                    auto sf1r = sf + i;
                    auto sf2r = sf1r + nbr_coef;
                    auto dfr = df + i;
                    auto dfi = dfr + nbr_coef;
                    
                    // Prefetch for next block
                    if (likely(i + d_nbr_coef < _N)) {
                        __builtin_prefetch(&sf[i + d_nbr_coef], 0, 3);
                    }
                    
                    // Process extreme coefficients with proper casting
                    float32x2_t sf1r_0 = vld1_f32((float*)&sf1r[0]);
                    float32x2_t sf2r_0 = vld1_f32((float*)&sf2r[0]);
                    
                    vst1_f32((float*)&dfr[0], vadd_f32(sf1r_0, sf2r_0));
                    vst1_f32((float*)&dfi[0], vsub_f32(sf1r_0, sf2r_0));
                    
                    vst1_f32((float*)&dfr[h_nbr_coef], vld1_f32((float*)&sf1r[h_nbr_coef]));
                    vst1_f32((float*)&dfi[h_nbr_coef], vld1_f32((float*)&sf2r[h_nbr_coef]));
                    
                    // Process other conjugate complex numbers
                    auto sf1i = &sf1r[h_nbr_coef];
                    auto sf2i = &sf1i[nbr_coef];
                    
                    // Preload first twiddle factors
                    float c_next, s_next;
                    if (h_nbr_coef > 1) {
                        _twiddle_cache->get_twiddle(pass, 1, c_next, s_next);
                    }
                    
                    for (int j = 1; j < h_nbr_coef; ++j) {
                        // Use preloaded twiddle factors
                        c = c_next;
                        s = s_next;
                        
                        // Prefetch next data and twiddle factors
                        if (likely(j + 1 < h_nbr_coef)) {
                            __builtin_prefetch(&sf1r[j + 1], 0, 3);
                            __builtin_prefetch(&sf2r[j + 1], 0, 3);
                            _twiddle_cache->get_twiddle(pass, j + 1, c_next, s_next);
                        }
                        
                        // Load data with proper casting
                        float32x2_t sf1r_j = vld1_f32((float*)&sf1r[j]);
                        float32x2_t sf2r_j = vld1_f32((float*)&sf2r[j]);
                        float32x2_t sf2i_j = vld1_f32((float*)&sf2i[j]);
                        
                        // Calculate sf2r*c - sf2i*s for 2-element vectors
                        float32x2_t sf2r_c = vmul_n_f32(sf2r_j, c);
                        float32x2_t sf2i_s = vmul_n_f32(sf2i_j, s);
                        float32x2_t v = vsub_f32(sf2r_c, sf2i_s);
                        
                        // Store results with proper casting
                        vst1_f32((float*)&dfr[j], vadd_f32(sf1r_j, v));
                        vst1_f32((float*)&dfi[-j], vsub_f32(sf1r_j, v));
                        
                        // Load additional data with proper casting
                        float32x2_t sf1i_j = vld1_f32((float*)&sf1i[j]);
                        
                        // Calculate sf2r*s + sf2i*c for 2-element vectors
                        float32x2_t sf2r_s = vmul_n_f32(sf2r_j, s);
                        float32x2_t sf2i_c = vmul_n_f32(sf2i_j, c);
                        v = vadd_f32(sf2r_s, sf2i_c);
                        
                        vst1_f32((float*)&dfi[j], vadd_f32(v, sf1i_j));
                        vst1_f32((float*)&dfi[nbr_coef - j], vsub_f32(v, sf1i_j));
                    }
                }
                
                // Prepare for next pass
                auto tmp = df;
                df = sf;
                sf = tmp;
            }
        }
        // Special cases for small FFTs - these use direct element assignments
        else if (_nbr_bits == 2) {
            f[1] = x[0] - x[2];
            f[3] = x[1] - x[3];
            
            const simd_float2 b_0 = x[0] + x[2];
            const simd_float2 b_2 = x[1] + x[3];
            
            f[0] = b_0 + b_2;
            f[2] = b_0 - b_2;
        }
        else if (_nbr_bits == 1) {
            f[0] = x[0] + x[1];
            f[1] = x[0] - x[1];
        }
        else {
            f[0] = x[0];
        }
        // for (int i = _N2 + 1; i < _N; i++) { f[i] = -f[i]; }
    }
    
    void do_fft_neon_d2(const simd_double2 *_Nonnull x, simd_double2 *_Nonnull f)
    {
        double c, s;
        
        if (likely(_nbr_bits > 2)) {
            simd_double2 *sf, *df;
            
            // Initial prefetch
            __builtin_prefetch(x, 0, 3);
            __builtin_prefetch(_bit_rev_lut->get_ptr(), 0, 3);
            
            if (_nbr_bits & 1) {
                df = buffer_ptr;
                sf = f;
            } else {
                df = f;
                sf = buffer_ptr;
            }
            
            // First and second pass with bit-reversal
            constexpr int PREFETCH_DISTANCE = 8;
            auto lut_ptr = _bit_rev_lut->get_ptr();
            
#pragma unroll 2
            for (auto i = 0; i < _N; i += 4) {
                if (likely(i + PREFETCH_DISTANCE < _N)) {
                    __builtin_prefetch(&lut_ptr[i + PREFETCH_DISTANCE], 0, 3);
                    __builtin_prefetch(&x[lut_ptr[i + PREFETCH_DISTANCE]], 0, 3);
                }
                
                auto df2 = &df[i];
                auto lut = &lut_ptr[i];
                
                // For simd_double2, load 2 doubles at a time
                float64x2_t x0 = vld1q_f64((double*)&x[lut[0]]);
                float64x2_t x1 = vld1q_f64((double*)&x[lut[1]]);
                float64x2_t x2 = vld1q_f64((double*)&x[lut[2]]);
                float64x2_t x3 = vld1q_f64((double*)&x[lut[3]]);
                
                // Compute butterflies with double precision
                float64x2_t sum01 = vaddq_f64(x0, x1);
                float64x2_t diff01 = vsubq_f64(x0, x1);
                float64x2_t sum23 = vaddq_f64(x2, x3);
                float64x2_t diff23 = vsubq_f64(x2, x3);
                
                // Store results with proper casting
                double* df_ptr = (double*)df2;
                vst1q_f64(df_ptr,     vaddq_f64(sum01, sum23));
                vst1q_f64(df_ptr + 2, diff01);
                vst1q_f64(df_ptr + 4, vsubq_f64(sum01, sum23));
                vst1q_f64(df_ptr + 6, diff23);
            }
            
            // Third pass with SQ2_2 optimization
            const float64x1_t neg_sq2_2 = vdup_n_f64(-SQ2_2);
            const float64x1_t pos_sq2_2 = vdup_n_f64(SQ2_2);
            
            for (auto i = 0; i < _N; i += 8) {
                // Prefetch next block
                if (likely(i + 8 < _N)) {
                    __builtin_prefetch(&df[i + 8], 0, 3);
                }
                
                // Load data with proper casting
                double* df_ptr = (double*)&df[i];
                float64x2_t df0 = vld1q_f64(df_ptr);
                float64x2_t df4 = vld1q_f64(df_ptr + 8);
                
                // Compute sums and differences
                float64x2_t sum04 = vaddq_f64(df0, df4);
                float64x2_t diff04 = vsubq_f64(df0, df4);
                
                // Load more data
                float64x2_t df2val = vld1q_f64(df_ptr + 4);
                float64x2_t df6val = vld1q_f64(df_ptr + 12);
                
                // Store interim results
                double* sf_ptr = (double*)&sf[i];
                vst1q_f64(sf_ptr,      sum04);
                vst1q_f64(sf_ptr + 8,  diff04);
                vst1q_f64(sf_ptr + 4,  df2val);
                vst1q_f64(sf_ptr + 12, df6val);
                
                // Load additional data
                float64x2_t df1 = vld1q_f64(df_ptr + 2);
                float64x2_t df3 = vld1q_f64(df_ptr + 6);
                float64x2_t df5 = vld1q_f64(df_ptr + 10);
                float64x2_t df7 = vld1q_f64(df_ptr + 14);
                
                // Calculate v1 with scalar multiplication
                float64x2_t neg_sq2_2_vec = vdupq_n_f64(vget_lane_f64(neg_sq2_2, 0));
                float64x2_t v1 = vmulq_f64(df5, neg_sq2_2_vec);
                float64x2_t df7_scaled = vmulq_f64(df7, neg_sq2_2_vec);
                v1 = vaddq_f64(v1, df7_scaled);
                
                // Calculate v2 with scalar multiplication
                float64x2_t pos_sq2_2_vec = vdupq_n_f64(vget_lane_f64(pos_sq2_2, 0));
                float64x2_t v2 = vmulq_f64(df5, pos_sq2_2_vec);
                float64x2_t df7_scaled2 = vmulq_f64(df7, pos_sq2_2_vec);
                v2 = vaddq_f64(v2, df7_scaled2);
                
                // Store final results
                vst1q_f64(sf_ptr + 2,  vaddq_f64(df1, v1));
                vst1q_f64(sf_ptr + 6,  vsubq_f64(df1, v1));
                vst1q_f64(sf_ptr + 10, vaddq_f64(v2, df3));
                vst1q_f64(sf_ptr + 14, vsubq_f64(v2, df3));
            }
            
            // Later passes with twiddle factors
            for (auto pass = 3; pass < _nbr_bits; ++pass) {
                auto nbr_coef = 1 << pass;
                auto h_nbr_coef = nbr_coef >> 1;
                auto d_nbr_coef = nbr_coef << 1;
                
                for (auto i = 0; i < _N; i += d_nbr_coef) {
                    auto sf1r = sf + i;
                    auto sf2r = sf1r + nbr_coef;
                    auto dfr = df + i;
                    auto dfi = dfr + nbr_coef;
                    
                    // Prefetch for next block
                    if (likely(i + d_nbr_coef < _N)) {
                        __builtin_prefetch(&sf[i + d_nbr_coef], 0, 3);
                    }
                    
                    // Process extreme coefficients with proper casting
                    double* sf1r_ptr = (double*)sf1r;
                    double* sf2r_ptr = (double*)sf2r;
                    double* dfr_ptr = (double*)dfr;
                    double* dfi_ptr = (double*)dfi;
                    
                    float64x2_t sf1r_0 = vld1q_f64(sf1r_ptr);
                    float64x2_t sf2r_0 = vld1q_f64(sf2r_ptr);
                    
                    vst1q_f64(dfr_ptr, vaddq_f64(sf1r_0, sf2r_0));
                    vst1q_f64(dfi_ptr, vsubq_f64(sf1r_0, sf2r_0));
                    
                    // Handle h_nbr_coef coefficients
                    double* sf1r_h_ptr = (double*)&sf1r[h_nbr_coef];
                    double* sf2r_h_ptr = (double*)&sf2r[h_nbr_coef];
                    double* dfr_h_ptr = (double*)&dfr[h_nbr_coef];
                    double* dfi_h_ptr = (double*)&dfi[h_nbr_coef];
                    
                    vst1q_f64(dfr_h_ptr, vld1q_f64(sf1r_h_ptr));
                    vst1q_f64(dfi_h_ptr, vld1q_f64(sf2r_h_ptr));
                    
                    // Process conjugate complex numbers
                    auto sf1i = &sf1r[h_nbr_coef];
                    auto sf2i = &sf1i[nbr_coef];
                    
                    // Preload first twiddle factors
                    double c_next, s_next;
                    if (h_nbr_coef > 1) {
                        _twiddle_cache->get_twiddle(pass, 1, c_next, s_next);
                    }
                    
                    for (int j = 1; j < h_nbr_coef; ++j) {
                        // Use preloaded twiddle factors
                        c = c_next;
                        s = s_next;
                        
                        // Prefetch next iteration data
                        if (likely(j + 1 < h_nbr_coef)) {
                            __builtin_prefetch(&sf1r[j + 1], 0, 3);
                            __builtin_prefetch(&sf2r[j + 1], 0, 3);
                            _twiddle_cache->get_twiddle(pass, j + 1, c_next, s_next);
                        }
                        
                        // Load data with proper casting
                        double* sf1r_j_ptr = (double*)&sf1r[j];
                        double* sf2r_j_ptr = (double*)&sf2r[j];
                        double* sf2i_j_ptr = (double*)&sf2i[j];
                        double* sf1i_j_ptr = (double*)&sf1i[j];
                        double* dfr_j_ptr = (double*)&dfr[j];
                        double* dfi_neg_j_ptr = (double*)&dfi[-j];
                        double* dfi_j_ptr = (double*)&dfi[j];
                        double* dfi_nbr_j_ptr = (double*)&dfi[nbr_coef - j];
                        
                        float64x2_t sf1r_j = vld1q_f64(sf1r_j_ptr);
                        float64x2_t sf2r_j = vld1q_f64(sf2r_j_ptr);
                        float64x2_t sf2i_j = vld1q_f64(sf2i_j_ptr);
                        
                        // Calculate sf2r*c - sf2i*s with scalar multiplication
                        float64x2_t c_vec = vdupq_n_f64(c);
                        float64x2_t s_vec = vdupq_n_f64(s);
                        
                        float64x2_t sf2r_c = vmulq_f64(sf2r_j, c_vec);
                        float64x2_t sf2i_s = vmulq_f64(sf2i_j, s_vec);
                        float64x2_t v = vsubq_f64(sf2r_c, sf2i_s);
                        
                        // Store results
                        vst1q_f64(dfr_j_ptr, vaddq_f64(sf1r_j, v));
                        vst1q_f64(dfi_neg_j_ptr, vsubq_f64(sf1r_j, v));
                        
                        // Calculate sf2r*s + sf2i*c
                        float64x2_t sf1i_j = vld1q_f64(sf1i_j_ptr);
                        
                        float64x2_t sf2r_s = vmulq_f64(sf2r_j, s_vec);
                        float64x2_t sf2i_c = vmulq_f64(sf2i_j, c_vec);
                        v = vaddq_f64(sf2r_s, sf2i_c);
                        
                        vst1q_f64(dfi_j_ptr, vaddq_f64(v, sf1i_j));
                        vst1q_f64(dfi_nbr_j_ptr, vsubq_f64(v, sf1i_j));
                    }
                }
                
                // Prepare for next pass
                auto tmp = df;
                df = sf;
                sf = tmp;
            }
        }
        // Special cases for small FFTs - direct element assignment
        else if (_nbr_bits == 2) {
            f[1] = x[0] - x[2];
            f[3] = x[1] - x[3];
            
            const simd_double2 b_0 = x[0] + x[2];
            const simd_double2 b_2 = x[1] + x[3];
            
            f[0] = b_0 + b_2;
            f[2] = b_0 - b_2;
        }
        else if (_nbr_bits == 1) {
            f[0] = x[0] + x[1];
            f[1] = x[0] - x[1];
        }
        else {
            f[0] = x[0];
        }
        // for (int i = _N2 + 1; i < _N; i++) { f[i] = -f[i]; }
    }
    
    void do_fft_neon_f4(const simd_float4 *_Nonnull x, simd_float4 *_Nonnull f)
    {
        float c, s;
        
        if (likely(_nbr_bits > 2)) {
            simd_float4 *sf, *df;
            
            // Initial prefetch
            __builtin_prefetch(x, 0, 3);
            __builtin_prefetch(_bit_rev_lut->get_ptr(), 0, 3);
            
            if (_nbr_bits & 1) {
                df = buffer_ptr;
                sf = f;
            } else {
                df = f;
                sf = buffer_ptr;
            }
            
            // First/second pass with bit-reversal
            constexpr int PREFETCH_DISTANCE = 8;
            auto lut_ptr = _bit_rev_lut->get_ptr();
            
#pragma unroll 2
            for (auto i = 0; i < _N; i += 4) {
                if (likely(i + PREFETCH_DISTANCE < _N)) {
                    __builtin_prefetch(&lut_ptr[i + PREFETCH_DISTANCE], 0, 3);
                    __builtin_prefetch(&x[lut_ptr[i + PREFETCH_DISTANCE]], 0, 3);
                }
                
                // Load input data in bit-reversed order with correct casting
                float32x4_t x0 = vld1q_f32((float*)&x[lut_ptr[i]]);
                float32x4_t x1 = vld1q_f32((float*)&x[lut_ptr[i+1]]);
                float32x4_t x2 = vld1q_f32((float*)&x[lut_ptr[i+2]]);
                float32x4_t x3 = vld1q_f32((float*)&x[lut_ptr[i+3]]);
                
                // Compute butterfly pattern
                float32x4_t sum01 = vaddq_f32(x0, x1);
                float32x4_t diff01 = vsubq_f32(x0, x1);
                float32x4_t sum23 = vaddq_f32(x2, x3);
                float32x4_t diff23 = vsubq_f32(x2, x3);
                
                // Store with proper casting
                float* df_ptr = (float*)&df[i];
                vst1q_f32(df_ptr, vaddq_f32(sum01, sum23));
                vst1q_f32(df_ptr + 4, diff01);
                vst1q_f32(df_ptr + 8, vsubq_f32(sum01, sum23));
                vst1q_f32(df_ptr + 12, diff23);
            }
            
            // Third pass with SQ2_2 optimizations
            static const float32x2_t sq2_constants = {-SQ2_2, SQ2_2};
            
            for (auto i = 0; i < _N; i += 8) {
                // Prefetch next block
                if (likely(i + 8 < _N)) {
                    __builtin_prefetch(&df[i + 8], 0, 3);
                }
                
                // Load with proper casting
                float32x4_t df0 = vld1q_f32((float*)&df[i]);
                float32x4_t df4 = vld1q_f32((float*)&df[i+4]);
                
                float32x4_t sum04 = vaddq_f32(df0, df4);
                float32x4_t diff04 = vsubq_f32(df0, df4);
                
                float32x4_t df2val = vld1q_f32((float*)&df[i+2]);
                float32x4_t df6val = vld1q_f32((float*)&df[i+6]);
                
                // Store early results with proper casting
                vst1q_f32((float*)&sf[i], sum04);
                vst1q_f32((float*)&sf[i+4], diff04);
                vst1q_f32((float*)&sf[i+2], df2val);
                vst1q_f32((float*)&sf[i+6], df6val);
                
                // Load more data with proper casting
                float32x4_t df1 = vld1q_f32((float*)&df[i+1]);
                float32x4_t df3 = vld1q_f32((float*)&df[i+3]);
                float32x4_t df5 = vld1q_f32((float*)&df[i+5]);
                float32x4_t df7 = vld1q_f32((float*)&df[i+7]);
                
                // Calculate butterfly with FMA operations
                float32x4_t v1 = vfmaq_lane_f32(
                                                vfmaq_lane_f32(vdupq_n_f32(0.0f), df5, sq2_constants, 0),
                                                df7, sq2_constants, 0
                                                );
                
                float32x4_t v2 = vfmaq_lane_f32(
                                                vfmaq_lane_f32(vdupq_n_f32(0.0f), df5, sq2_constants, 1),
                                                df7, sq2_constants, 1
                                                );
                
                // Store final results with proper casting
                vst1q_f32((float*)&sf[i+1], vaddq_f32(df1, v1));
                vst1q_f32((float*)&sf[i+3], vsubq_f32(df1, v1));
                vst1q_f32((float*)&sf[i+5], vaddq_f32(v2, df3));
                vst1q_f32((float*)&sf[i+7], vsubq_f32(v2, df3));
            }
            
            // Later passes with twiddle factors
            for (auto pass = 3; pass < _nbr_bits; ++pass) {
                auto nbr_coef = 1 << pass;
                auto h_nbr_coef = nbr_coef >> 1;
                auto d_nbr_coef = nbr_coef << 1;
                
                for (auto i = 0; i < _N; i += d_nbr_coef) {
                    auto sf1r = sf + i;
                    auto sf2r = sf1r + nbr_coef;
                    auto dfr = df + i;
                    auto dfi = dfr + nbr_coef;
                    
                    // Prefetch for next block
                    if (likely(i + d_nbr_coef < _N)) {
                        __builtin_prefetch(&sf[i + d_nbr_coef], 0, 3);
                    }
                    
                    // Process extreme coefficients with proper casting
                    float32x4_t sf1r_0 = vld1q_f32((float*)&sf1r[0]);
                    float32x4_t sf2r_0 = vld1q_f32((float*)&sf2r[0]);
                    
                    vst1q_f32((float*)&dfr[0], vaddq_f32(sf1r_0, sf2r_0));
                    vst1q_f32((float*)&dfi[0], vsubq_f32(sf1r_0, sf2r_0));
                    
                    vst1q_f32((float*)&dfr[h_nbr_coef], vld1q_f32((float*)&sf1r[h_nbr_coef]));
                    vst1q_f32((float*)&dfi[h_nbr_coef], vld1q_f32((float*)&sf2r[h_nbr_coef]));
                    
                    // Process other conjugate complex numbers
                    auto sf1i = &sf1r[h_nbr_coef];
                    auto sf2i = &sf1i[nbr_coef];
                    
                    // Preload first twiddle factors
                    float c_next, s_next;
                    if (h_nbr_coef > 1) {
                        _twiddle_cache->get_twiddle(pass, 1, c_next, s_next);
                    }
                    
                    for (int j = 1; j < h_nbr_coef; ++j) {
                        // Use preloaded twiddle factors
                        c = c_next;
                        s = s_next;
                        
                        // Prefetch next data and twiddle factors
                        if (likely(j + 1 < h_nbr_coef)) {
                            __builtin_prefetch(&sf1r[j + 1], 0, 3);
                            __builtin_prefetch(&sf2r[j + 1], 0, 3);
                            _twiddle_cache->get_twiddle(pass, j + 1, c_next, s_next);
                        }
                        
                        // Create vectorized twiddle factors
                        float32x4_t c_vec = vdupq_n_f32(c);
                        float32x4_t s_vec = vdupq_n_f32(s);
                        
                        // Load data with proper casting
                        float32x4_t sf1r_j = vld1q_f32((float*)&sf1r[j]);
                        float32x4_t sf2r_j = vld1q_f32((float*)&sf2r[j]);
                        float32x4_t sf2i_j = vld1q_f32((float*)&sf2i[j]);
                        
                        // Calculate sf2r*c - sf2i*s
                        float32x4_t sf2r_c = vmulq_f32(sf2r_j, c_vec);
                        float32x4_t sf2i_s = vmulq_f32(sf2i_j, s_vec);
                        float32x4_t v = vsubq_f32(sf2r_c, sf2i_s);
                        
                        // Store results with proper casting
                        vst1q_f32((float*)&dfr[j], vaddq_f32(sf1r_j, v));
                        vst1q_f32((float*)&dfi[-j], vsubq_f32(sf1r_j, v));
                        
                        // Load additional data with proper casting
                        float32x4_t sf1i_j = vld1q_f32((float*)&sf1i[j]);
                        
                        // Calculate sf2r*s + sf2i*c
                        v = vfmaq_f32(vmulq_f32(sf2r_j, s_vec), sf2i_j, c_vec);
                        
                        vst1q_f32((float*)&dfi[j], vaddq_f32(v, sf1i_j));
                        vst1q_f32((float*)&dfi[nbr_coef - j], vsubq_f32(v, sf1i_j));
                    }
                }
                
                // Prepare for next pass
                auto tmp = df;
                df = sf;
                sf = tmp;
            }
        }
        // Special cases for small FFTs - these use direct element assignments
        else if (_nbr_bits == 2) {
            f[1] = x[0] - x[2];
            f[3] = x[1] - x[3];
            
            const simd_float4 b_0 = x[0] + x[2];
            const simd_float4 b_2 = x[1] + x[3];
            
            f[0] = b_0 + b_2;
            f[2] = b_0 - b_2;
        }
        else if (_nbr_bits == 1) {
            f[0] = x[0] + x[1];
            f[1] = x[0] - x[1];
        }
        else {
            f[0] = x[0];
        }
        // for (int i = _N2 + 1; i < _N; i++) { f[i] = -f[i]; }
    }
    
    void do_fft_neon_d4(const simd_double4 *_Nonnull x, simd_double4 *_Nonnull f)
    {
        double c, s;
        
        if (likely(_nbr_bits > 2)) {
            simd_double4 *sf, *df;
            
            // Initial prefetch
            __builtin_prefetch(x, 0, 3);
            __builtin_prefetch(_bit_rev_lut->get_ptr(), 0, 3);
            
            if (_nbr_bits & 1) {
                df = buffer_ptr;
                sf = f;
            } else {
                df = f;
                sf = buffer_ptr;
            }
            
            // First and second pass with bit-reversal
            constexpr int PREFETCH_DISTANCE = 8;
            auto lut_ptr = _bit_rev_lut->get_ptr();
            
#pragma unroll 2
            for (auto i = 0; i < _N; i += 4) {
                if (likely(i + PREFETCH_DISTANCE < _N)) {
                    __builtin_prefetch(&lut_ptr[i + PREFETCH_DISTANCE], 0, 3);
                    __builtin_prefetch(&x[lut_ptr[i + PREFETCH_DISTANCE]], 0, 3);
                }
                
                auto df2 = &df[i];
                auto lut = &lut_ptr[i];
                
                // Proper casting for simd_double4 vector
                double* x0_ptr = (double*)&x[lut[0]];
                double* x1_ptr = (double*)&x[lut[1]];
                double* x2_ptr = (double*)&x[lut[2]];
                double* x3_ptr = (double*)&x[lut[3]];
                
                // For simd_double4, load two doubles at a time
                float64x2_t x0_low = vld1q_f64(x0_ptr);
                float64x2_t x0_high = vld1q_f64(x0_ptr + 2);
                float64x2_t x1_low = vld1q_f64(x1_ptr);
                float64x2_t x1_high = vld1q_f64(x1_ptr + 2);
                float64x2_t x2_low = vld1q_f64(x2_ptr);
                float64x2_t x2_high = vld1q_f64(x2_ptr + 2);
                float64x2_t x3_low = vld1q_f64(x3_ptr);
                float64x2_t x3_high = vld1q_f64(x3_ptr + 2);
                
                // Compute butterflies
                float64x2_t sum01_low = vaddq_f64(x0_low, x1_low);
                float64x2_t sum01_high = vaddq_f64(x0_high, x1_high);
                float64x2_t diff01_low = vsubq_f64(x0_low, x1_low);
                float64x2_t diff01_high = vsubq_f64(x0_high, x1_high);
                float64x2_t sum23_low = vaddq_f64(x2_low, x3_low);
                float64x2_t sum23_high = vaddq_f64(x2_high, x3_high);
                float64x2_t diff23_low = vsubq_f64(x2_low, x3_low);
                float64x2_t diff23_high = vsubq_f64(x2_high, x3_high);
                
                // Store results with proper casting
                double* df_ptr = (double*)df2;
                vst1q_f64(df_ptr,      vaddq_f64(sum01_low, sum23_low));
                vst1q_f64(df_ptr + 2,  vaddq_f64(sum01_high, sum23_high));
                vst1q_f64(df_ptr + 4,  diff01_low);
                vst1q_f64(df_ptr + 6,  diff01_high);
                vst1q_f64(df_ptr + 8,  vsubq_f64(sum01_low, sum23_low));
                vst1q_f64(df_ptr + 10, vsubq_f64(sum01_high, sum23_high));
                vst1q_f64(df_ptr + 12, diff23_low);
                vst1q_f64(df_ptr + 14, diff23_high);
            }
            
            // Third pass with optimized SQ2_2 calculations
            const float64x1_t neg_sq2_2 = vdup_n_f64(-SQ2_2);
            const float64x1_t pos_sq2_2 = vdup_n_f64(SQ2_2);
            
            for (auto i = 0; i < _N; i += 8) {
                auto sf2 = &sf[i];
                auto df2 = &df[i];
                
                // Prefetch
                if (likely(i + 8 < _N)) {
                    __builtin_prefetch(&df[i + 8], 0, 3);
                }
                
                // Load with proper casting
                double* df_ptr = (double*)df2;
                float64x2_t df0_low = vld1q_f64(df_ptr);
                float64x2_t df0_high = vld1q_f64(df_ptr + 2);
                float64x2_t df4_low = vld1q_f64(df_ptr + 16);
                float64x2_t df4_high = vld1q_f64(df_ptr + 18);
                
                // Compute sums and differences
                float64x2_t sum04_low = vaddq_f64(df0_low, df4_low);
                float64x2_t sum04_high = vaddq_f64(df0_high, df4_high);
                float64x2_t diff04_low = vsubq_f64(df0_low, df4_low);
                float64x2_t diff04_high = vsubq_f64(df0_high, df4_high);
                
                // Load more data
                float64x2_t df2val_low = vld1q_f64(df_ptr + 8);
                float64x2_t df2val_high = vld1q_f64(df_ptr + 10);
                float64x2_t df6val_low = vld1q_f64(df_ptr + 24);
                float64x2_t df6val_high = vld1q_f64(df_ptr + 26);
                
                // Store with proper casting
                double* sf_ptr = (double*)sf2;
                vst1q_f64(sf_ptr,      sum04_low);
                vst1q_f64(sf_ptr + 2,  sum04_high);
                vst1q_f64(sf_ptr + 16, diff04_low);
                vst1q_f64(sf_ptr + 18, diff04_high);
                vst1q_f64(sf_ptr + 8,  df2val_low);
                vst1q_f64(sf_ptr + 10, df2val_high);
                vst1q_f64(sf_ptr + 24, df6val_low);
                vst1q_f64(sf_ptr + 26, df6val_high);
                
                // Load additional data
                float64x2_t df1_low = vld1q_f64(df_ptr + 4);
                float64x2_t df1_high = vld1q_f64(df_ptr + 6);
                float64x2_t df3_low = vld1q_f64(df_ptr + 12);
                float64x2_t df3_high = vld1q_f64(df_ptr + 14);
                float64x2_t df5_low = vld1q_f64(df_ptr + 20);
                float64x2_t df5_high = vld1q_f64(df_ptr + 22);
                float64x2_t df7_low = vld1q_f64(df_ptr + 28);
                float64x2_t df7_high = vld1q_f64(df_ptr + 30);
                
                // Calculate v1 with proper operations for doubles
                float64x2_t v1_low = vmulq_lane_f64(df5_low, neg_sq2_2, 0);
                float64x2_t v1_high = vmulq_lane_f64(df5_high, neg_sq2_2, 0);
                
                // Create a vector with the scalar value in both lanes
                float64x2_t neg_sq2_2_vec = vdupq_n_f64(vget_lane_f64(neg_sq2_2, 0));
                
                // Multiply and add separately
                float64x2_t df7_low_scaled = vmulq_f64(df7_low, neg_sq2_2_vec);
                float64x2_t df7_high_scaled = vmulq_f64(df7_high, neg_sq2_2_vec);
                v1_low = vaddq_f64(v1_low, df7_low_scaled);
                v1_high = vaddq_f64(v1_high, df7_high_scaled);
                
                // Calculate v2 - similar pattern as v1
                float64x2_t v2_low = vmulq_lane_f64(df5_low, pos_sq2_2, 0);
                float64x2_t v2_high = vmulq_lane_f64(df5_high, pos_sq2_2, 0);
                float64x2_t pos_sq2_2_vec = vdupq_n_f64(vget_lane_f64(pos_sq2_2, 0));
                float64x2_t df7_low_scaled2 = vmulq_f64(df7_low, pos_sq2_2_vec);
                float64x2_t df7_high_scaled2 = vmulq_f64(df7_high, pos_sq2_2_vec);
                v2_low = vaddq_f64(v2_low, df7_low_scaled2);
                v2_high = vaddq_f64(v2_high, df7_high_scaled2);
                
                // Store final results
                vst1q_f64(sf_ptr + 4,  vaddq_f64(df1_low, v1_low));
                vst1q_f64(sf_ptr + 6,  vaddq_f64(df1_high, v1_high));
                vst1q_f64(sf_ptr + 12, vsubq_f64(df1_low, v1_low));
                vst1q_f64(sf_ptr + 14, vsubq_f64(df1_high, v1_high));
                
                vst1q_f64(sf_ptr + 20, vaddq_f64(v2_low, df3_low));
                vst1q_f64(sf_ptr + 22, vaddq_f64(v2_high, df3_high));
                vst1q_f64(sf_ptr + 28, vsubq_f64(v2_low, df3_low));
                vst1q_f64(sf_ptr + 30, vsubq_f64(v2_high, df3_high));
            }
            
            // Next passes
            for (auto pass = 3; pass < _nbr_bits; ++pass) {
                auto nbr_coef = 1 << pass;
                auto h_nbr_coef = nbr_coef >> 1;
                auto d_nbr_coef = nbr_coef << 1;
                
                for (auto i = 0; i < _N; i += d_nbr_coef) {
                    auto sf1r = sf + i;
                    auto sf2r = sf1r + nbr_coef;
                    auto dfr = df + i;
                    auto dfi = dfr + nbr_coef;
                    
                    // Prefetch
                    if (likely(i + d_nbr_coef < _N)) {
                        __builtin_prefetch(&sf[i + d_nbr_coef], 0, 3);
                    }
                    
                    // Process extreme coefficients
                    double* sf1r_ptr = (double*)sf1r;
                    double* sf2r_ptr = (double*)sf2r;
                    double* dfr_ptr = (double*)dfr;
                    double* dfi_ptr = (double*)dfi;
                    
                    float64x2_t sf1r_0_low = vld1q_f64(sf1r_ptr);
                    float64x2_t sf1r_0_high = vld1q_f64(sf1r_ptr + 2);
                    float64x2_t sf2r_0_low = vld1q_f64(sf2r_ptr);
                    float64x2_t sf2r_0_high = vld1q_f64(sf2r_ptr + 2);
                    
                    vst1q_f64(dfr_ptr, vaddq_f64(sf1r_0_low, sf2r_0_low));
                    vst1q_f64(dfr_ptr + 2, vaddq_f64(sf1r_0_high, sf2r_0_high));
                    vst1q_f64(dfi_ptr, vsubq_f64(sf1r_0_low, sf2r_0_low));
                    vst1q_f64(dfi_ptr + 2, vsubq_f64(sf1r_0_high, sf2r_0_high));
                    
                    // Calculate pointer to h_nbr_coef
                    double* sf1r_h_ptr = (double*)&sf1r[h_nbr_coef];
                    double* sf2r_h_ptr = (double*)&sf2r[h_nbr_coef];
                    double* dfr_h_ptr = (double*)&dfr[h_nbr_coef];
                    double* dfi_h_ptr = (double*)&dfi[h_nbr_coef];
                    
                    vst1q_f64(dfr_h_ptr, vld1q_f64(sf1r_h_ptr));
                    vst1q_f64(dfr_h_ptr + 2, vld1q_f64(sf1r_h_ptr + 2));
                    vst1q_f64(dfi_h_ptr, vld1q_f64(sf2r_h_ptr));
                    vst1q_f64(dfi_h_ptr + 2, vld1q_f64(sf2r_h_ptr + 2));
                    
                    // Process conjugate complex numbers
                    auto sf1i = &sf1r[h_nbr_coef];
                    auto sf2i = &sf1i[nbr_coef];
                    
                    // Preload first twiddle factors
                    double c_next, s_next;
                    if (h_nbr_coef > 1) {
                        _twiddle_cache->get_twiddle(pass, 1, c_next, s_next);
                    }
                    
                    for (int j = 1; j < h_nbr_coef; ++j) {
                        // Use preloaded twiddle factors
                        c = c_next;
                        s = s_next;
                        
                        // Prefetch next iteration data
                        if (likely(j + 1 < h_nbr_coef)) {
                            __builtin_prefetch(&sf1r[j + 1], 0, 3);
                            __builtin_prefetch(&sf2r[j + 1], 0, 3);
                            _twiddle_cache->get_twiddle(pass, j + 1, c_next, s_next);
                        }
                        
                        // Create scalar factors
                        float64x1_t cos_val = vdup_n_f64(c);
                        float64x1_t sin_val = vdup_n_f64(s);
                        
                        // Load data with proper casting
                        double* sf1r_j_ptr = (double*)&sf1r[j];
                        double* sf2r_j_ptr = (double*)&sf2r[j];
                        double* sf2i_j_ptr = (double*)&sf2i[j];
                        double* sf1i_j_ptr = (double*)&sf1i[j];
                        double* dfr_j_ptr = (double*)&dfr[j];
                        double* dfi_neg_j_ptr = (double*)&dfi[-j];
                        double* dfi_j_ptr = (double*)&dfi[j];
                        double* dfi_nbr_j_ptr = (double*)&dfi[nbr_coef - j];
                        
                        float64x2_t sf1r_j_low = vld1q_f64(sf1r_j_ptr);
                        float64x2_t sf1r_j_high = vld1q_f64(sf1r_j_ptr + 2);
                        float64x2_t sf2r_j_low = vld1q_f64(sf2r_j_ptr);
                        float64x2_t sf2r_j_high = vld1q_f64(sf2r_j_ptr + 2);
                        float64x2_t sf2i_j_low = vld1q_f64(sf2i_j_ptr);
                        float64x2_t sf2i_j_high = vld1q_f64(sf2i_j_ptr + 2);
                        
                        // Calculate sf2r*c - sf2i*s (in separate operations for doubles)
                        float64x2_t sf2r_c_low = vmulq_lane_f64(sf2r_j_low, cos_val, 0);
                        float64x2_t sf2r_c_high = vmulq_lane_f64(sf2r_j_high, cos_val, 0);
                        float64x2_t sf2i_s_low = vmulq_lane_f64(sf2i_j_low, sin_val, 0);
                        float64x2_t sf2i_s_high = vmulq_lane_f64(sf2i_j_high, sin_val, 0);
                        
                        float64x2_t v_low = vsubq_f64(sf2r_c_low, sf2i_s_low);
                        float64x2_t v_high = vsubq_f64(sf2r_c_high, sf2i_s_high);
                        
                        // Store results
                        vst1q_f64(dfr_j_ptr, vaddq_f64(sf1r_j_low, v_low));
                        vst1q_f64(dfr_j_ptr + 2, vaddq_f64(sf1r_j_high, v_high));
                        vst1q_f64(dfi_neg_j_ptr, vsubq_f64(sf1r_j_low, v_low));
                        vst1q_f64(dfi_neg_j_ptr + 2, vsubq_f64(sf1r_j_high, v_high));
                        
                        // Calculate sf2r*s + sf2i*c
                        float64x2_t sf1i_j_low = vld1q_f64(sf1i_j_ptr);
                        float64x2_t sf1i_j_high = vld1q_f64(sf1i_j_ptr + 2);
                        
                        float64x2_t sf2r_s_low = vmulq_lane_f64(sf2r_j_low, sin_val, 0);
                        float64x2_t sf2r_s_high = vmulq_lane_f64(sf2r_j_high, sin_val, 0);
                        float64x2_t sf2i_c_low = vmulq_lane_f64(sf2i_j_low, cos_val, 0);
                        float64x2_t sf2i_c_high = vmulq_lane_f64(sf2i_j_high, cos_val, 0);
                        
                        v_low = vaddq_f64(sf2r_s_low, sf2i_c_low);
                        v_high = vaddq_f64(sf2r_s_high, sf2i_c_high);
                        
                        vst1q_f64(dfi_j_ptr, vaddq_f64(v_low, sf1i_j_low));
                        vst1q_f64(dfi_j_ptr + 2, vaddq_f64(v_high, sf1i_j_high));
                        vst1q_f64(dfi_nbr_j_ptr, vsubq_f64(v_low, sf1i_j_low));
                        vst1q_f64(dfi_nbr_j_ptr + 2, vsubq_f64(v_high, sf1i_j_high));
                    }
                }
                
                // Prepare for next pass
                auto tmp = df;
                df = sf;
                sf = tmp;
            }
        }
        // Special case handling same as original
        else if (_nbr_bits == 2) {
            f[1] = x[0] - x[2];
            f[3] = x[1] - x[3];
            
            const simd_double4 b_0 = x[0] + x[2];
            const simd_double4 b_2 = x[1] + x[3];
            
            f[0] = b_0 + b_2;
            f[2] = b_0 - b_2;
        }
        else if (_nbr_bits == 1) {
            f[0] = x[0] + x[1];
            f[1] = x[0] - x[1];
        }
        else {
            f[0] = x[0];
        }
        // for (int i = _N2 + 1; i < _N; i++) { f[i] = -f[i]; }
    }
    
    void do_fft_neon_f8(const simd_float8 *_Nonnull x, simd_float8 *_Nonnull f)
    {
        float c, s;
        if (likely(_nbr_bits > 2)) {
            simd_float8 *sf, *df;
            
            // OPTIMIZATION: Prefetch critical memory blocks at start
            __builtin_prefetch(&x[0], 0, 3);
            __builtin_prefetch(&_bit_rev_lut->get_ptr()[0], 0, 3);
            
            if (_nbr_bits & 1) {
                df = buffer_ptr;
                sf = f;
            } else {
                df = f;
                sf = buffer_ptr;
            }
            
            // First and second pass - BIT REVERSAL OPTIMIZATION
            constexpr int PREFETCH_DISTANCE = 8;
            auto lut = _bit_rev_lut->get_ptr();
            
#pragma unroll 2
            for (auto i = 0; i < _N; i += 4) {
                if (likely(i + PREFETCH_DISTANCE < _N)) {
                    __builtin_prefetch(&lut[i + PREFETCH_DISTANCE], 0, 3);
                    __builtin_prefetch(&x[lut[i + PREFETCH_DISTANCE]], 0, 3);
                }
                
                auto df2 = &df[i];
                auto lut0 = lut[i];
                auto lut1 = lut[i+1];
                auto lut2 = lut[i+2];
                auto lut3 = lut[i+3];
                
                float32x4_t x0_low = vld1q_f32((float*)&x[lut0]);
                float32x4_t x0_high = vld1q_f32((float*)&x[lut0] + 4);
                float32x4_t x1_low = vld1q_f32((float*)&x[lut1]);
                float32x4_t x1_high = vld1q_f32((float*)&x[lut1] + 4);
                float32x4_t x2_low = vld1q_f32((float*)&x[lut2]);
                float32x4_t x2_high = vld1q_f32((float*)&x[lut2] + 4);
                float32x4_t x3_low = vld1q_f32((float*)&x[lut3]);
                float32x4_t x3_high = vld1q_f32((float*)&x[lut3] + 4);
                
                // Compute all sums and differences in parallel
                float32x4_t sum01_low = vaddq_f32(x0_low, x1_low);
                float32x4_t diff01_low = vsubq_f32(x0_low, x1_low);
                float32x4_t sum23_low = vaddq_f32(x2_low, x3_low);
                float32x4_t diff23_low = vsubq_f32(x2_low, x3_low);
                
                float32x4_t sum01_high = vaddq_f32(x0_high, x1_high);
                float32x4_t diff01_high = vsubq_f32(x0_high, x1_high);
                float32x4_t sum23_high = vaddq_f32(x2_high, x3_high);
                float32x4_t diff23_high = vsubq_f32(x2_high, x3_high);
                
                float32x4_t sum0123_low = vaddq_f32(sum01_low, sum23_low);
                float32x4_t sum0123_high = vaddq_f32(sum01_high, sum23_high);
                float32x4_t diff0123_low = vsubq_f32(sum01_low, sum23_low);
                float32x4_t diff0123_high = vsubq_f32(sum01_high, sum23_high);
                
                // Store results with cache line optimization
                vst1q_f32((float*)&df2[0], sum0123_low);
                vst1q_f32((float*)&df2[0] + 4, sum0123_high);
                vst1q_f32((float*)&df2[1], diff01_low);
                vst1q_f32((float*)&df2[1] + 4, diff01_high);
                vst1q_f32((float*)&df2[2], diff0123_low);
                vst1q_f32((float*)&df2[2] + 4, diff0123_high);
                vst1q_f32((float*)&df2[3], diff23_low);
                vst1q_f32((float*)&df2[3] + 4, diff23_high);
            }
            
            // Third pass with software pipelining
            static const float32x2_t sq2_constants = {-SQ2_2, SQ2_2};
            
            // Preload first block
            auto df_first = &df[0];
            float32x4_t df0_low_next = vld1q_f32((float*)&df_first[0]);
            float32x4_t df0_high_next = vld1q_f32((float*)&df_first[0] + 4);
            float32x4_t df4_low_next = vld1q_f32((float*)&df_first[4]);
            float32x4_t df4_high_next = vld1q_f32((float*)&df_first[4] + 4);
            
            for (auto i = 0; i < _N; i += 8) {
                auto sf2 = &sf[i];
                auto df2 = &df[i];
                
                // Software pipelining - use preloaded data
                float32x4_t df0_low = df0_low_next;
                float32x4_t df0_high = df0_high_next;
                float32x4_t df4_low = df4_low_next;
                float32x4_t df4_high = df4_high_next;
                
                // Prefetch next block
                if (likely(i + 8 < _N)) {
                    __builtin_prefetch(&df[i+8], 0, 3);
                    __builtin_prefetch(&df[i+12], 0, 3);
                    
                    if (likely(i + 16 < _N)) {
                        df0_low_next = vld1q_f32((float*)&df[i+8]);
                        df0_high_next = vld1q_f32((float*)&df[i+8] + 4);
                        df4_low_next = vld1q_f32((float*)&df[i+12]);
                        df4_high_next = vld1q_f32((float*)&df[i+12] + 4);
                    }
                }
                
                // Compute sums and store immediately to keep registers free
                float32x4_t sum04_low = vaddq_f32(df0_low, df4_low);
                float32x4_t sum04_high = vaddq_f32(df0_high, df4_high);
                float32x4_t diff04_low = vsubq_f32(df0_low, df4_low);
                float32x4_t diff04_high = vsubq_f32(df0_high, df4_high);
                
                // Store first part while loading more data
                vst1q_f32((float*)&sf2[0], sum04_low);
                float32x4_t df2val_low = vld1q_f32((float*)&df2[2]);
                vst1q_f32((float*)&sf2[0] + 4, sum04_high);
                float32x4_t df2val_high = vld1q_f32((float*)&df2[2] + 4);
                
                vst1q_f32((float*)&sf2[4], diff04_low);
                float32x4_t df6val_low = vld1q_f32((float*)&df2[6]);
                vst1q_f32((float*)&sf2[4] + 4, diff04_high);
                float32x4_t df6val_high = vld1q_f32((float*)&df2[6] + 4);
                
                // Store simple copies while loading more data
                vst1q_f32((float*)&sf2[2], df2val_low);
                float32x4_t df1_low = vld1q_f32((float*)&df2[1]);
                vst1q_f32((float*)&sf2[2] + 4, df2val_high);
                float32x4_t df1_high = vld1q_f32((float*)&df2[1] + 4);
                
                vst1q_f32((float*)&sf2[6], df6val_low);
                float32x4_t df3_low = vld1q_f32((float*)&df2[3]);
                vst1q_f32((float*)&sf2[6] + 4, df6val_high);
                float32x4_t df3_high = vld1q_f32((float*)&df2[3] + 4);
                
                // Load remaining data
                float32x4_t df5_low = vld1q_f32((float*)&df2[5]);
                float32x4_t df5_high = vld1q_f32((float*)&df2[5] + 4);
                float32x4_t df7_low = vld1q_f32((float*)&df2[7]);
                float32x4_t df7_high = vld1q_f32((float*)&df2[7] + 4);
                
                // Optimized butterfly with lane-specific FMA
                float32x4_t v1_low = vfmaq_lane_f32(vfmaq_lane_f32(vdupq_n_f32(0), df5_low, sq2_constants, 0),
                                                    df7_low, sq2_constants, 0);
                float32x4_t v1_high = vfmaq_lane_f32(vfmaq_lane_f32(vdupq_n_f32(0), df5_high, sq2_constants, 0),
                                                     df7_high, sq2_constants, 0);
                
                float32x4_t v2_low = vfmaq_lane_f32(vfmaq_lane_f32(vdupq_n_f32(0), df5_low, sq2_constants, 1),
                                                    df7_low, sq2_constants, 1);
                float32x4_t v2_high = vfmaq_lane_f32(vfmaq_lane_f32(vdupq_n_f32(0), df5_high, sq2_constants, 1),
                                                     df7_high, sq2_constants, 1);
                
                // Final stores
                vst1q_f32((float*)&sf2[1], vaddq_f32(df1_low, v1_low));
                vst1q_f32((float*)&sf2[1] + 4, vaddq_f32(df1_high, v1_high));
                vst1q_f32((float*)&sf2[3], vsubq_f32(df1_low, v1_low));
                vst1q_f32((float*)&sf2[3] + 4, vsubq_f32(df1_high, v1_high));
                
                vst1q_f32((float*)&sf2[5], vaddq_f32(v2_low, df3_low));
                vst1q_f32((float*)&sf2[5] + 4, vaddq_f32(v2_high, df3_high));
                vst1q_f32((float*)&sf2[7], vsubq_f32(v2_low, df3_low));
                vst1q_f32((float*)&sf2[7] + 4, vsubq_f32(v2_high, df3_high));
            }
            
            // Next passes optimization with improved twiddle factor handling
            for (auto pass = 3; pass < _nbr_bits; ++pass) {
                auto nbr_coef = 1 << pass;
                auto h_nbr_coef = nbr_coef >> 1;
                auto d_nbr_coef = nbr_coef << 1;
                
#pragma loop_count min(1), max(10), avg(6)
                for (auto i = 0; i < _N; i += d_nbr_coef) {
                    auto sf1r = sf + i;
                    auto sf2r = sf1r + nbr_coef;
                    auto dfr = df + i;
                    auto dfi = dfr + nbr_coef;
                    
                    // Prefetch outer loop data
                    if (likely(i + d_nbr_coef < _N)) {
                        __builtin_prefetch(&sf[i + d_nbr_coef], 0, 3);
                        __builtin_prefetch(&sf[i + d_nbr_coef + nbr_coef], 0, 3);
                    }
                    
                    // Process extreme coefficients first (always real)
                    float32x4_t sf1r_0_low = vld1q_f32((float*)&sf1r[0]);
                    float32x4_t sf1r_0_high = vld1q_f32((float*)&sf1r[0] + 4);
                    float32x4_t sf2r_0_low = vld1q_f32((float*)&sf2r[0]);
                    float32x4_t sf2r_0_high = vld1q_f32((float*)&sf2r[0] + 4);
                    
                    vst1q_f32((float*)&dfr[0], vaddq_f32(sf1r_0_low, sf2r_0_low));
                    vst1q_f32((float*)&dfr[0] + 4, vaddq_f32(sf1r_0_high, sf2r_0_high));
                    vst1q_f32((float*)&dfi[0], vsubq_f32(sf1r_0_low, sf2r_0_low));
                    vst1q_f32((float*)&dfi[0] + 4, vsubq_f32(sf1r_0_high, sf2r_0_high));
                    
                    float32x4_t sf1r_h_low = vld1q_f32((float*)&sf1r[h_nbr_coef]);
                    float32x4_t sf1r_h_high = vld1q_f32((float*)&sf1r[h_nbr_coef] + 4);
                    float32x4_t sf2r_h_low = vld1q_f32((float*)&sf2r[h_nbr_coef]);
                    float32x4_t sf2r_h_high = vld1q_f32((float*)&sf2r[h_nbr_coef] + 4);
                    
                    vst1q_f32((float*)&dfr[h_nbr_coef], sf1r_h_low);
                    vst1q_f32((float*)&dfr[h_nbr_coef] + 4, sf1r_h_high);
                    vst1q_f32((float*)&dfi[h_nbr_coef], sf2r_h_low);
                    vst1q_f32((float*)&dfi[h_nbr_coef] + 4, sf2r_h_high);
                    
                    // Process conjugate complex numbers with twiddle factors
                    auto sf1i = &sf1r[h_nbr_coef];
                    auto sf2i = &sf1i[nbr_coef];
                    
                    // Preload twiddle values for inner loop
                    float c_next, s_next;
                    if (h_nbr_coef > 1) {
                        _twiddle_cache->get_twiddle(pass, 1, c_next, s_next);
                    }
                    
                    for (int j = 1; j < h_nbr_coef; ++j) {
                        // Get current twiddle factors from preload
                        c = c_next;
                        s = s_next;
                        
                        // Prefetch next twiddle factors
                        if (likely(j + 1 < h_nbr_coef)) {
                            __builtin_prefetch(&sf1r[j + 1], 0, 3);
                            __builtin_prefetch(&sf2r[j + 1], 0, 3);
                            _twiddle_cache->get_twiddle(pass, j + 1, c_next, s_next);
                        }
                        
                        // Precompute twiddle factor vectors
                        float32x4_t c_vec = vdupq_n_f32(c);
                        float32x4_t s_vec = vdupq_n_f32(s);
                        
                        // Load data
                        float32x4_t sf2r_j_low = vld1q_f32((float*)&sf2r[j]);
                        float32x4_t sf2r_j_high = vld1q_f32((float*)&sf2r[j] + 4);
                        float32x4_t sf2i_j_low = vld1q_f32((float*)&sf2i[j]);
                        float32x4_t sf2i_j_high = vld1q_f32((float*)&sf2i[j] + 4);
                        float32x4_t sf1r_j_low = vld1q_f32((float*)&sf1r[j]);
                        float32x4_t sf1r_j_high = vld1q_f32((float*)&sf1r[j] + 4);
                        
                        // Compute first part: v = sf2r[j] * c - sf2i[j] * s
                        float32x4_t v_low = vfmsq_f32(vmulq_f32(sf2r_j_low, c_vec), sf2i_j_low, s_vec);
                        float32x4_t v_high = vfmsq_f32(vmulq_f32(sf2r_j_high, c_vec), sf2i_j_high, s_vec);
                        
                        // Store computed values
                        vst1q_f32((float*)&dfr[j], vaddq_f32(sf1r_j_low, v_low));
                        vst1q_f32((float*)&dfr[j] + 4, vaddq_f32(sf1r_j_high, v_high));
                        vst1q_f32((float*)&dfi[-j], vsubq_f32(sf1r_j_low, v_low));
                        vst1q_f32((float*)&dfi[-j] + 4, vsubq_f32(sf1r_j_high, v_high));
                        
                        // Compute second part: v = sf2r[j] * s + sf2i[j] * c
                        float32x4_t sf1i_j_low = vld1q_f32((float*)&sf1i[j]);
                        float32x4_t sf1i_j_high = vld1q_f32((float*)&sf1i[j] + 4);
                        
                        v_low = vfmaq_f32(vmulq_f32(sf2r_j_low, s_vec), sf2i_j_low, c_vec);
                        v_high = vfmaq_f32(vmulq_f32(sf2r_j_high, s_vec), sf2i_j_high, c_vec);
                        
                        vst1q_f32((float*)&dfi[j], vaddq_f32(v_low, sf1i_j_low));
                        vst1q_f32((float*)&dfi[j] + 4, vaddq_f32(v_high, sf1i_j_high));
                        vst1q_f32((float*)&dfi[nbr_coef - j], vsubq_f32(v_low, sf1i_j_low));
                        vst1q_f32((float*)&dfi[nbr_coef - j] + 4, vsubq_f32(v_high, sf1i_j_high));
                    }
                }
                // Prepare for next pass
                auto tmp = df;
                df = sf;
                sf = tmp;
            }
        }
        // Special cases for small FFTs remain unchanged
        else if (_nbr_bits == 2) {
            f[1] = x[0] - x[2];
            f[3] = x[1] - x[3];
            
            const simd_float8 b_0 = x[0] + x[2];
            const simd_float8 b_2 = x[1] + x[3];
            
            f[0] = b_0 + b_2;
            f[2] = b_0 - b_2;
        }
        else if (_nbr_bits == 1) {
            f[0] = x[0] + x[1];
            f[1] = x[0] - x[1];
        }
        else {
            f[0] = x[0];
        }
        // for (int i = _N2 + 1; i < _N; i++) { f[i] = -f[i]; }
    }
    
    void do_fft_neon_d8(const simd_double8 *_Nonnull x, simd_double8 *_Nonnull f)
    {
        if (likely(_nbr_bits > 2)) {
            simd_double8 *sf, *df;
            
            // Initial prefetch for better memory performance
            __builtin_prefetch(&x[0], 0, 3);
            __builtin_prefetch(&_bit_rev_lut->get_ptr()[0], 0, 3);
            
            if (_nbr_bits & 1) {
                df = buffer_ptr;
                sf = f;
            } else {
                df = f;
                sf = buffer_ptr;
            }
            
            // First/second pass with bit-reversal and butterfly
            constexpr int PREFETCH_DISTANCE = 8;
            auto lut = _bit_rev_lut->get_ptr();
            
#pragma unroll 2
            for (auto i = 0; i < _N; i+=4) {
                if (likely(i + PREFETCH_DISTANCE < _N)) {
                    __builtin_prefetch(&lut[i + PREFETCH_DISTANCE], 0, 3);
                    __builtin_prefetch(&x[lut[i + PREFETCH_DISTANCE]], 0, 3);
                }
                
                auto df2 = &df[i];
                auto lut0 = &lut[i];
                auto lut1 = &lut[i+1];
                auto lut2 = &lut[i+2];
                auto lut3 = &lut[i+3];
                
                // Load with prefetch assistance
                float64x2_t x0_low  = vld1q_f64(&x[lut0]);
                float64x2_t x0_high = vld1q_f64(&x[lut0].f[2]);
                float64x2_t x1_low  = vld1q_f64(&x[lut1]);
                float64x2_t x1_high = vld1q_f64(&x[lut1].f[2]);
                float64x2_t x2_low  = vld1q_f64(&x[lut2]);
                float64x2_t x2_high = vld1q_f64(&x[lut2].f[2]);
                float64x2_t x3_low  = vld1q_f64(&x[lut3]);
                float64x2_t x3_high = vld1q_f64(&x[lut3].f[2]);
                
                // Compute sums and differences
                float64x2_t sum01_low = vaddq_f64(x0_low, x1_low);
                float64x2_t diff01_low = vsubq_f64(x0_low, x1_low);
                float64x2_t sum23_low = vaddq_f64(x2_low, x3_low);
                float64x2_t diff23_low = vsubq_f64(x2_low, x3_low);
                
                float64x2_t sum01_high = vaddq_f64(x0_high, x1_high);
                float64x2_t diff01_high = vsubq_f64(x0_high, x1_high);
                float64x2_t sum23_high = vaddq_f64(x2_high, x3_high);
                float64x2_t diff23_high = vsubq_f64(x2_high, x3_high);
                
                // Compute final results for butterfly
                float64x2_t sum0123_low = vaddq_f64(sum01_low, sum23_low);
                float64x2_t sum0123_high = vaddq_f64(sum01_high, sum23_high);
                float64x2_t diff0123_low = vsubq_f64(sum01_low, sum23_low);
                float64x2_t diff0123_high = vsubq_f64(sum01_high, sum23_high);
                
                // Store with optimized pattern for cache line utilization
                vst1q_f64(&df2[0], sum0123_low);
                vst1q_f64(&df2[0].f[2], sum0123_high);
                vst1q_f64(&df2[1], diff01_low);
                vst1q_f64(&df2[1].f[2], diff01_high);
                vst1q_f64(&df2[2], diff0123_low);
                vst1q_f64(&df2[2].f[2], diff0123_high);
                vst1q_f64(&df2[3], diff23_low);
                vst1q_f64(&df2[3].f[2], diff23_high);
            }
            
            // Third pass with software pipelining
            // Precomputed constants
            const float64x1_t neg_sq2_2 = vdup_n_f64(-SQ2_2);
            const float64x1_t pos_sq2_2 = vdup_n_f64(SQ2_2);
            
            // Preload first data block
            auto df_first = &df[0];
            float64x2_t df0_low_next = vld1q_f64(&df_first[0]);
            float64x2_t df0_high_next = vld1q_f64(&df_first[0].f[2]);
            float64x2_t df4_low_next = vld1q_f64(&df_first[4]);
            float64x2_t df4_high_next = vld1q_f64(&df_first[4].f[2]);
            
            for (auto i = 0; i < _N; i += 8) {
                auto sf2 = &sf[i];
                auto df2 = &df[i];
                
                // Software pipelining - use preloaded data
                float64x2_t df0_low = df0_low_next;
                float64x2_t df0_high = df0_high_next;
                float64x2_t df4_low = df4_low_next;
                float64x2_t df4_high = df4_high_next;
                
                // Prefetch next block
                if (likely(i + 8 < _N)) {
                    __builtin_prefetch(&df[i+8], 0, 3);
                    __builtin_prefetch(&df[i+12], 0, 3);
                    
                    if (likely(i + 16 < _N)) {
                        df0_low_next = vld1q_f64(&df[i+8]);
                        df0_high_next = vld1q_f64(&df[i+8].f[2]);
                        df4_low_next = vld1q_f64(&df[i+12]);
                        df4_high_next = vld1q_f64(&df[i+12].f[2]);
                    }
                }
                
                // Compute and store in interleaved pattern for performance
                float64x2_t sum04_low = vaddq_f64(df0_low, df4_low);
                float64x2_t diff04_low = vsubq_f64(df0_low, df4_low);
                float64x2_t sum04_high = vaddq_f64(df0_high, df4_high);
                float64x2_t diff04_high = vsubq_f64(df0_high, df4_high);
                
                // Load more data in interleaved pattern
                float64x2_t df2val_low = vld1q_f64(&df2[2]);
                float64x2_t df2val_high = vld1q_f64(&df2[2].f[2]);
                float64x2_t df6val_low = vld1q_f64(&df2[6]);
                float64x2_t df6val_high = vld1q_f64(&df2[6].f[2]);
                
                float64x2_t df1_low = vld1q_f64(&df2[1]);
                float64x2_t df1_high = vld1q_f64(&df2[1].f[2]);
                float64x2_t df3_low = vld1q_f64(&df2[3]);
                float64x2_t df3_high = vld1q_f64(&df2[3].f[2]);
                float64x2_t df5_low = vld1q_f64(&df2[5]);
                float64x2_t df5_high = vld1q_f64(&df2[5].f[2]);
                float64x2_t df7_low = vld1q_f64(&df2[7]);
                float64x2_t df7_high = vld1q_f64(&df2[7].f[2]);
                
                // Store early results while continuing computation
                vst1q_f64(&sf2[0], sum04_low);
                vst1q_f64(&sf2[0].f[2], sum04_high);
                vst1q_f64(&sf2[4], diff04_low);
                vst1q_f64(&sf2[4].f[2], diff04_high);
                vst1q_f64(&sf2[2], df2val_low);
                vst1q_f64(&sf2[2].f[2], df2val_high);
                vst1q_f64(&sf2[6], df6val_low);
                vst1q_f64(&sf2[6].f[2], df6val_high);
                
                // Optimized FMA operations for double precision
                float64x2_t v1_low = vfmaq_lane_f64(vfmaq_lane_f64(vdupq_n_f64(0), df5_low, neg_sq2_2, 0), df7_low, neg_sq2_2, 0);
                float64x2_t v1_high = vfmaq_lane_f64(vfmaq_lane_f64(vdupq_n_f64(0), df5_high, neg_sq2_2, 0), df7_high, neg_sq2_2, 0);
                
                float64x2_t v2_low = vfmaq_lane_f64(vfmaq_lane_f64(vdupq_n_f64(0), df5_low, pos_sq2_2, 0), df7_low, pos_sq2_2, 0);
                float64x2_t v2_high = vfmaq_lane_f64(vfmaq_lane_f64(vdupq_n_f64(0), df5_high, pos_sq2_2, 0), df7_high, pos_sq2_2, 0);
                
                // Final stores
                vst1q_f64(&sf2[1], vaddq_f64(df1_low, v1_low));
                vst1q_f64(&sf2[1].f[2], vaddq_f64(df1_high, v1_high));
                vst1q_f64(&sf2[3], vsubq_f64(df1_low, v1_low));
                vst1q_f64(&sf2[3].f[2], vsubq_f64(df1_high, v1_high));
                
                vst1q_f64(&sf2[5], vaddq_f64(v2_low, df3_low));
                vst1q_f64(&sf2[5].f[2], vaddq_f64(v2_high, df3_high));
                vst1q_f64(&sf2[7], vsubq_f64(v2_low, df3_low));
                vst1q_f64(&sf2[7].f[2], vsubq_f64(v2_high, df3_high));
            }
            
            // Later passes optimized
            for (auto pass = 3; pass < _nbr_bits; ++pass) {
                auto nbr_coef = 1 << pass;
                auto h_nbr_coef = nbr_coef >> 1;
                auto d_nbr_coef = nbr_coef << 1;
                
                for (auto i = 0; i < _N; i += d_nbr_coef) {
                    auto sf1r = sf + i;
                    auto sf2r = sf1r + nbr_coef;
                    auto dfr = df + i;
                    auto dfi = dfr + nbr_coef;
                    
                    // Prefetch for reduced memory latency
                    if (likely(i + d_nbr_coef < _N)) {
                        __builtin_prefetch(&sf[i + d_nbr_coef], 0, 3);
                        __builtin_prefetch(&sf[i + d_nbr_coef + nbr_coef], 0, 3);
                    }
                    
                    // Process extreme coefficients
                    float64x2_t sf1r_0_low = vld1q_f64(&sf1r[0]);
                    float64x2_t sf1r_0_high = vld1q_f64(&sf1r[0].f[2]);
                    float64x2_t sf2r_0_low = vld1q_f64(&sf2r[0]);
                    float64x2_t sf2r_0_high = vld1q_f64(&sf2r[0].f[2]);
                    
                    vst1q_f64(&dfr[0], vaddq_f64(sf1r_0_low, sf2r_0_low));
                    vst1q_f64(&dfr[0].f[2], vaddq_f64(sf1r_0_high, sf2r_0_high));
                    vst1q_f64(&dfi[0], vsubq_f64(sf1r_0_low, sf2r_0_low));
                    vst1q_f64(&dfi[0].f[2], vsubq_f64(sf1r_0_high, sf2r_0_high));
                    
                    vst1q_f64(&dfr[h_nbr_coef], vld1q_f64(&sf1r[h_nbr_coef]));
                    vst1q_f64(&dfr[h_nbr_coef].f[2], vld1q_f64(&sf1r[h_nbr_coef].f[2]));
                    vst1q_f64(&dfi[h_nbr_coef], vld1q_f64(&sf2r[h_nbr_coef]));
                    vst1q_f64(&dfi[h_nbr_coef].f[2], vld1q_f64(&sf2r[h_nbr_coef].f[2]));
                    
                    // Process other conjugate complex numbers
                    auto sf1i = &sf1r[h_nbr_coef];
                    auto sf2i = &sf1i[nbr_coef];
                    
                    // Preload first twiddle factors
                    double c_next, s_next;
                    if (h_nbr_coef > 1) {
                        _twiddle_cache->get_twiddle(pass, 1, c_next, s_next);
                    }
                    
                    for (int j = 1; j < h_nbr_coef; ++j) {
                        // Use preloaded twiddle factors
                        double c = c_next;
                        double s = s_next;
                        
                        // Prefetch next twiddle factors and data
                        if (likely(j + 1 < h_nbr_coef)) {
                            __builtin_prefetch(&sf1r[j + 1], 0, 3);
                            __builtin_prefetch(&sf2r[j + 1], 0, 3);
                            __builtin_prefetch(&sf1i[j + 1], 0, 3);
                            __builtin_prefetch(&sf2i[j + 1], 0, 3);
                            _twiddle_cache->get_twiddle(pass, j + 1, c_next, s_next);
                        }
                        
                        // Create vectorized twiddle factors
                        float64x1_t cos_val = vdup_n_f64(c);
                        float64x1_t sin_val = vdup_n_f64(s);
                        
                        // Load data
                        float64x2_t sf1r_j_low = vld1q_f64(&sf1r[j]);
                        float64x2_t sf1r_j_high = vld1q_f64(&sf1r[j].f[2]);
                        float64x2_t sf2r_j_low = vld1q_f64(&sf2r[j]);
                        float64x2_t sf2r_j_high = vld1q_f64(&sf2r[j].f[2]);
                        float64x2_t sf2i_j_low = vld1q_f64(&sf2i[j]);
                        float64x2_t sf2i_j_high = vld1q_f64(&sf2i[j].f[2]);
                        
                        // Compute v = sf2r[j] * c - sf2i[j] * s
                        
                        // First calculate the products separately
                        float64x2_t sf2r_c_low = vmulq_lane_f64(sf2r_j_low, cos_val, 0);
                        float64x2_t sf2r_c_high = vmulq_lane_f64(sf2r_j_high, cos_val, 0);
                        float64x2_t sf2i_s_low = vmulq_lane_f64(sf2i_j_low, sin_val, 0);
                        float64x2_t sf2i_s_high = vmulq_lane_f64(sf2i_j_high, sin_val, 0);
                        
                        // Then do the subtraction: sf2r * c - sf2i * s
                        float64x2_t v_low = vsubq_f64(sf2r_c_low, sf2i_s_low);
                        float64x2_t v_high = vsubq_f64(sf2r_c_high, sf2i_s_high);
                        
                        // Store results
                        vst1q_f64(&dfr[j], vaddq_f64(sf1r_j_low, v_low));
                        vst1q_f64(&dfr[j].f[2], vaddq_f64(sf1r_j_high, v_high));
                        vst1q_f64(&dfi[-j], vsubq_f64(sf1r_j_low, v_low));
                        vst1q_f64(&dfi[-j].f[2], vsubq_f64(sf1r_j_high, v_high));
                        
                        // Compute v = sf2r[j] * s + sf2i[j] * c
                        float64x2_t sf1i_j_low = vld1q_f64(&sf1i[j]);
                        float64x2_t sf1i_j_high = vld1q_f64(&sf1i[j].f[2]);
                        
                        v_low = vfmaq_lane_f64(vmulq_lane_f64(sf2r_j_low, sin_val, 0), sf2i_j_low, cos_val, 0);
                        v_high = vfmaq_lane_f64(vmulq_lane_f64(sf2r_j_high, sin_val, 0), sf2i_j_high, cos_val, 0);
                        
                        vst1q_f64(&dfi[j], vaddq_f64(v_low, sf1i_j_low));
                        vst1q_f64(&dfi[j].f[2], vaddq_f64(v_high, sf1i_j_high));
                        vst1q_f64(&dfi[nbr_coef - j], vsubq_f64(v_low, sf1i_j_low));
                        vst1q_f64(&dfi[nbr_coef - j].f[2], vsubq_f64(v_high, sf1i_j_high));
                    }
                }
                // Prepare for next pass
                auto tmp = df;
                df = sf;
                sf = tmp;
            }
        }
        // Special cases remain unchanged
        else if (_nbr_bits == 2) {
            f[1] = x[0] - x[2];
            f[3] = x[1] - x[3];
            
            const simd_double8 b_0 = x[0] + x[2];
            const simd_double8 b_2 = x[1] + x[3];
            
            f[0] = b_0 + b_2;
            f[2] = b_0 - b_2;
        }
        else if (_nbr_bits == 1) {
            f[0] = x[0] + x[1];
            f[1] = x[0] - x[1];
        }
        else {
            f[0] = x[0];
        }
        // for (int i = _N2 + 1; i < _N; i++) { f[i] = -f[i]; }
    }
    
    void do_ifft_neon_f2(simd_float2 *_Nonnull f, simd_float2 *_Nonnull x, bool do_scale = false)
    {
        const float32x2_t c2 = vdup_n_f32(2.0f);
        float32x2_t mul = vdup_n_f32(1.0f);
        
        // for (int i = _N2 + 1; i < _N; i++) { f[i] = -f[i]; }
        
        // Initialize scaling factor
        if (unlikely(do_scale)) {
            mul = vdiv_f32(mul, vdup_n_f32((float)_N));
        }
        
        if (likely(_nbr_bits > 2)) {
            simd_float2 *sf = (simd_float2*)f;
            simd_float2 *df;
            simd_float2 *df_temp;
            
            if (_nbr_bits & 1) {
                df = buffer_ptr;
                df_temp = x;
            } else {
                df = x;
                df_temp = buffer_ptr;
            }
            
            // First pass optimization
            for (auto pass = _nbr_bits - 1; pass >= 3; --pass) {
                auto nbr_coef = 1 << pass;
                auto h_nbr_coef = nbr_coef >> 1;
                auto d_nbr_coef = nbr_coef << 1;
                
                for (auto i = 0; i < _N; i += d_nbr_coef) {
                    auto sfr = &sf[i];
                    auto sfi = &sfr[nbr_coef];
                    auto df1r = &df[i];
                    auto df2r = &df1r[nbr_coef];
                    
                    // Prefetch next block
                    if (likely(i + d_nbr_coef < _N)) {
                        __builtin_prefetch(&sf[i + d_nbr_coef], 0, 3);
                    }
                    
                    // Process extreme coefficients with proper casting
                    float32x2_t sfr_0 = vld1_f32((float*)&sfr[0]);
                    float32x2_t sfr_nbr_coef = vld1_f32((float*)&sfr[nbr_coef]);
                    
                    vst1_f32((float*)&df1r[0], vadd_f32(sfr_0, sfr_nbr_coef));
                    vst1_f32((float*)&df2r[0], vsub_f32(sfr_0, sfr_nbr_coef));
                    
                    // Process h_nbr_coef with c2 multiplication
                    float32x2_t sfr_h_nbr_coef = vld1_f32((float*)&sfr[h_nbr_coef]);
                    float32x2_t sfi_h_nbr_coef = vld1_f32((float*)&sfi[h_nbr_coef]);
                    
                    vst1_f32((float*)&df1r[h_nbr_coef], vmul_f32(sfr_h_nbr_coef, c2));
                    vst1_f32((float*)&df2r[h_nbr_coef], vmul_f32(sfi_h_nbr_coef, c2));
                    
                    // Process conjugate complex numbers
                    auto df1i = &df1r[h_nbr_coef];
                    auto df2i = &df1i[nbr_coef];
                    
                    // Preload first twiddle factors
                    float c_next, s_next;
                    if (h_nbr_coef > 1) {
                        _twiddle_cache->get_twiddle(pass, 1, c_next, s_next);
                    }
                    
                    for (int j = 1; j < h_nbr_coef; ++j) {
                        // Use preloaded twiddle factors
                        float c = c_next;
                        float s = s_next;
                        
                        // Prefetch next iteration data
                        if (likely(j + 1 < h_nbr_coef)) {
                            __builtin_prefetch(&sfr[j + 1], 0, 3);
                            __builtin_prefetch(&sfi[-(j + 1)], 0, 3);
                            _twiddle_cache->get_twiddle(pass, j + 1, c_next, s_next);
                        }
                        
                        // Load data with proper casting for float2
                        float32x2_t sfr_j = vld1_f32((float*)&sfr[j]);
                        float32x2_t sfi_neg_j = vld1_f32((float*)&sfi[-j]);
                        float32x2_t sfi_j = vld1_f32((float*)&sfi[j]);
                        float32x2_t sfi_nbr_j = vld1_f32((float*)&sfi[nbr_coef - j]);
                        
                        // Calculate df1r and df1i with float2 operations
                        vst1_f32((float*)&df1r[j], vadd_f32(sfr_j, sfi_neg_j));
                        vst1_f32((float*)&df1i[j], vsub_f32(sfi_j, sfi_nbr_j));
                        
                        // Calculate vr and vi
                        float32x2_t vr = vsub_f32(sfr_j, sfi_neg_j);
                        float32x2_t vi = vadd_f32(sfi_j, sfi_nbr_j);
                        
                        // Calculate df2r and df2i with optimized operations
                        float32x2_t df2r_j = vmla_n_f32(vmul_n_f32(vr, c), vi, s);
                        float32x2_t df2i_j = vmls_n_f32(vmul_n_f32(vi, c), vr, s);
                        
                        // Store results
                        vst1_f32((float*)&df2r[j], df2r_j);
                        vst1_f32((float*)&df2i[j], df2i_j);
                    }
                }
                
                // Prepare for next pass
                if (pass < _nbr_bits - 1) {
                    auto tmp = df;
                    df = sf;
                    sf = tmp;
                } else {
                    sf = df;
                    df = df_temp;
                }
            }
            
            // Antepenultimate pass with SQ2_2 optimization
            const float32x2_t sq2_2 = vdup_n_f32(SQ2_2);
            
            for (auto i = 0; i < _N; i += 8) {
                // Prefetch next block
                if (likely(i + 8 < _N)) {
                    __builtin_prefetch(&sf[i + 8], 0, 3);
                }
                
                // Load data with proper casting
                float32x2_t f0 = vld1_f32((float*)&sf[i]);
                float32x2_t f4 = vld1_f32((float*)&sf[i+4]);
                
                float32x2_t sum04 = vadd_f32(f0, f4);
                float32x2_t diff04 = vsub_f32(f0, f4);
                
                vst1_f32((float*)&df[i], sum04);
                vst1_f32((float*)&df[i+4], diff04);
                
                // Load and process c2 multiplications
                float32x2_t f2 = vld1_f32((float*)&sf[i+2]);
                float32x2_t f6 = vld1_f32((float*)&sf[i+6]);
                
                vst1_f32((float*)&df[i+2], vmul_f32(f2, c2));
                vst1_f32((float*)&df[i+6], vmul_f32(f6, c2));
                
                // Load additional data
                float32x2_t f1 = vld1_f32((float*)&sf[i+1]);
                float32x2_t f3 = vld1_f32((float*)&sf[i+3]);
                float32x2_t f5 = vld1_f32((float*)&sf[i+5]);
                float32x2_t f7 = vld1_f32((float*)&sf[i+7]);
                
                // Process simple additions
                vst1_f32((float*)&df[i+1], vadd_f32(f1, f3));
                vst1_f32((float*)&df[i+3], vsub_f32(f5, f7));
                
                // Calculate vr and vi for SQ2_2 operations
                float32x2_t vr = vsub_f32(f1, f3);
                float32x2_t vi = vadd_f32(f5, f7);
                
                // Optimized SQ2_2 calculation
                vst1_f32((float*)&df[i+5], vmul_f32(vadd_f32(vr, vi), sq2_2));
                vst1_f32((float*)&df[i+7], vmul_f32(vsub_f32(vi, vr), sq2_2));
            }
            
            // Penultimate and last pass with bit-reversal
            auto lut_ptr = _bit_rev_lut->get_ptr();
            
            for (auto i = 0; i < _N; i += 8) {
                auto lut = lut_ptr + i;
                auto sf2 = &df[i];
                
                // Prefetch output locations
                if (likely(i + 8 < _N)) {
                    __builtin_prefetch(&x[lut[8]], 1, 0);
                }
                
                // Process first 4 outputs with proper casting
                {
                    float32x2_t sf0 = vld1_f32((float*)&sf2[0]);
                    float32x2_t sf1 = vld1_f32((float*)&sf2[1]);
                    float32x2_t sf2val = vld1_f32((float*)&sf2[2]);
                    float32x2_t sf3 = vld1_f32((float*)&sf2[3]);
                    
                    // Butterfly calculation
                    float32x2_t b_0 = vadd_f32(sf0, sf2val);
                    float32x2_t b_2 = vsub_f32(sf0, sf2val);
                    float32x2_t b_1 = vmul_f32(sf1, c2);
                    float32x2_t b_3 = vmul_f32(sf3, c2);
                    
                    // Apply scaling and store with bit-reversal
                    vst1_f32((float*)&x[lut[0]], vmul_f32(vadd_f32(b_0, b_1), mul));
                    vst1_f32((float*)&x[lut[1]], vmul_f32(vsub_f32(b_0, b_1), mul));
                    vst1_f32((float*)&x[lut[2]], vmul_f32(vadd_f32(b_2, b_3), mul));
                    vst1_f32((float*)&x[lut[3]], vmul_f32(vsub_f32(b_2, b_3), mul));
                }
                
                // Process second 4 outputs with proper casting
                {
                    float32x2_t sf4 = vld1_f32((float*)&sf2[4]);
                    float32x2_t sf5 = vld1_f32((float*)&sf2[5]);
                    float32x2_t sf6 = vld1_f32((float*)&sf2[6]);
                    float32x2_t sf7 = vld1_f32((float*)&sf2[7]);
                    
                    // Butterfly calculation
                    float32x2_t b_0 = vadd_f32(sf4, sf6);
                    float32x2_t b_2 = vsub_f32(sf4, sf6);
                    float32x2_t b_1 = vmul_f32(sf5, c2);
                    float32x2_t b_3 = vmul_f32(sf7, c2);
                    
                    // Apply scaling and store with bit-reversal
                    vst1_f32((float*)&x[lut[4]], vmul_f32(vadd_f32(b_0, b_1), mul));
                    vst1_f32((float*)&x[lut[5]], vmul_f32(vsub_f32(b_0, b_1), mul));
                    vst1_f32((float*)&x[lut[6]], vmul_f32(vadd_f32(b_2, b_3), mul));
                    vst1_f32((float*)&x[lut[7]], vmul_f32(vsub_f32(b_2, b_3), mul));
                }
            }
        }
        // Special cases for small IFFTs
        else if (unlikely(_nbr_bits == 2)) {
            // 4-point IFFT optimized with vectorized operations
            const float32x2_t b_0 = vadd_f32(vld1_f32((float*)&f[0]), vld1_f32((float*)&f[2]));
            const float32x2_t b_2 = vsub_f32(vld1_f32((float*)&f[0]), vld1_f32((float*)&f[2]));
            const float32x2_t f1_c2 = vmul_f32(vld1_f32((float*)&f[1]), c2);
            const float32x2_t f3_c2 = vmul_f32(vld1_f32((float*)&f[3]), c2);
            
            vst1_f32((float*)&x[0], vmul_f32(vadd_f32(b_0, f1_c2), mul));
            vst1_f32((float*)&x[2], vmul_f32(vsub_f32(b_0, f1_c2), mul));
            vst1_f32((float*)&x[1], vmul_f32(vadd_f32(b_2, f3_c2), mul));
            vst1_f32((float*)&x[3], vmul_f32(vsub_f32(b_2, f3_c2), mul));
        }
        else if (unlikely(_nbr_bits == 1)) {
            // 2-point IFFT
            vst1_f32((float*)&x[0], vmul_f32(vadd_f32(vld1_f32((float*)&f[0]), vld1_f32((float*)&f[1])), mul));
            vst1_f32((float*)&x[1], vmul_f32(vsub_f32(vld1_f32((float*)&f[0]), vld1_f32((float*)&f[1])), mul));
        }
        else {
            // 1-point IFFT
            vst1_f32((float*)&x[0], vmul_f32(vld1_f32((float*)&f[0]), mul));
        }
        // for (int i = _N2 + 1; i < _N; i++) { f[i] = -f[i]; }
    }
    
    void do_ifft_neon_f4(simd_float4 *_Nonnull f, simd_float4 *_Nonnull x, bool do_scale = false)
    {
        const float32x4_t c2 = vdupq_n_f32(2.0f);
        
        // for (int i = _N2 + 1; i < _N; i++) { f[i] = -f[i]; }
        
        // Initialize scaling factor
        float32x4_t mul = vdupq_n_f32(1.0f);
        if (unlikely(do_scale)) {
            mul = vdivq_f32(mul, vdupq_n_f32((float)_N));
        }
        
        if (likely(_nbr_bits > 2)) {
            simd_float4 *sf = (simd_float4*)f;
            simd_float4 *df;
            simd_float4 *df_temp;
            
            if (_nbr_bits & 1) {
                df = buffer_ptr;
                df_temp = x;
            } else {
                df = x;
                df_temp = buffer_ptr;
            }
            
            // First pass with prefetching and optimization
            for (auto pass = _nbr_bits - 1; pass >= 3; --pass) {
                auto nbr_coef = 1 << pass;
                auto h_nbr_coef = nbr_coef >> 1;
                auto d_nbr_coef = nbr_coef << 1;
                
                for (auto i = 0; i < _N; i += d_nbr_coef) {
                    auto sfr = &sf[i];
                    auto sfi = &sfr[nbr_coef];
                    auto df1r = &df[i];
                    auto df2r = &df1r[nbr_coef];
                    
                    // Prefetch next block
                    if (likely(i + d_nbr_coef < _N)) {
                        __builtin_prefetch(&sf[i + d_nbr_coef], 0, 3);
                    }
                    
                    // Process extreme coefficients
                    float32x4_t sfr_0 = vld1q_f32((float*)&sfr[0]);
                    float32x4_t sfr_nbr_coef = vld1q_f32((float*)&sfr[nbr_coef]);
                    
                    vst1q_f32((float*)&df1r[0], vaddq_f32(sfr_0, sfr_nbr_coef));
                    vst1q_f32((float*)&df2r, vsubq_f32(sfr_0, sfr_nbr_coef));
                    
                    // Process h_nbr_coef coefficients with c2 multiply
                    float32x4_t sfr_h_nbr_coef = vld1q_f32((float*)&sfr[h_nbr_coef]);
                    float32x4_t sfi_h_nbr_coef = vld1q_f32((float*)&sfi[h_nbr_coef]);
                    
                    vst1q_f32((float*)&df1r[h_nbr_coef], vmulq_f32(sfr_h_nbr_coef, c2));
                    vst1q_f32((float*)&df2r[h_nbr_coef], vmulq_f32(sfi_h_nbr_coef, c2));
                    
                    // Process conjugate complex numbers
                    auto df1i = &df1r[h_nbr_coef];
                    auto df2i = &df1i[nbr_coef];
                    
                    // Preload first twiddle factors
                    float c_next, s_next;
                    if (h_nbr_coef > 1) {
                        _twiddle_cache->get_twiddle(pass, 1, c_next, s_next);
                    }
                    
                    for (int j = 1; j < h_nbr_coef; ++j) {
                        // Use preloaded twiddle factors
                        float c = c_next;
                        float s = s_next;
                        
                        // Prefetch next iteration data and twiddle factors
                        if (likely(j + 1 < h_nbr_coef)) {
                            __builtin_prefetch(&sfr[j + 1], 0, 3);
                            __builtin_prefetch(&sfi[-(j + 1)], 0, 3);
                            _twiddle_cache->get_twiddle(pass, j + 1, c_next, s_next);
                        }
                        
                        // Load vectorized twiddle factors
                        float32x4_t c_vec = vdupq_n_f32(c);
                        float32x4_t s_vec = vdupq_n_f32(s);
                        
                        // Load data with optimized memory access patterns
                        float32x4_t sfr_j = vld1q_f32((float*)&sfr[j]);
                        float32x4_t sfi_neg_j = vld1q_f32((float*)&sfi[-j]);
                        float32x4_t sfi_j = vld1q_f32((float*)&sfi[j]);
                        float32x4_t sfi_nbr_j = vld1q_f32((float*)&sfi[nbr_coef - j]);
                        
                        // Calculate df1r and df1i
                        vst1q_f32((float*)&df1r[j], vaddq_f32(sfr_j, sfi_neg_j));
                        vst1q_f32((float*)&df1i[j], vsubq_f32(sfi_j, sfi_nbr_j));
                        
                        // Calculate vr and vi
                        float32x4_t vr = vsubq_f32(sfr_j, sfi_neg_j);
                        float32x4_t vi = vaddq_f32(sfi_j, sfi_nbr_j);
                        
                        // Calculate with optimized FMA
                        float32x4_t df2r_j = vfmaq_f32(vmulq_f32(vr, c_vec), vi, s_vec);
                        float32x4_t df2i_j = vfmsq_f32(vmulq_f32(vi, c_vec), vr, s_vec);
                        
                        // Store final results
                        vst1q_f32((float*)&df2r[j], df2r_j);
                        vst1q_f32((float*)&df2i[j], df2i_j);
                    }
                }
                
                // Prepare for next pass
                if (pass < _nbr_bits - 1) {
                    auto tmp = df;
                    df = sf;
                    sf = tmp;
                } else {
                    sf = df;
                    df = df_temp;
                }
            }
            
            // Antepenultimate pass with SQ2_2 optimization
            const float32x4_t sq2_2 = vdupq_n_f32(SQ2_2);
            
            for (auto i = 0; i < _N; i += 8) {
                auto df2 = &df[i];
                auto sf2 = &sf[i];
                
                // Prefetch next block
                if (likely(i + 8 < _N)) {
                    __builtin_prefetch(&sf[i + 8], 0, 3);
                }
                
                // Load and process data in interleaved fashion
                float32x4_t f0 = vld1q_f32((float*)&sf2[0]);
                float32x4_t f4 = vld1q_f32((float*)&sf2[4]);
                
                float32x4_t sum04 = vaddq_f32(f0, f4);
                float32x4_t diff04 = vsubq_f32(f0, f4);
                
                vst1q_f32((float*)&df2[0], sum04);
                vst1q_f32((float*)&df2[4], diff04);
                
                // Load and process c2 multiplications
                float32x4_t f2 = vld1q_f32((float*)&sf2[2]);
                float32x4_t f6 = vld1q_f32((float*)&sf2[6]);
                
                vst1q_f32((float*)&df2[2], vmulq_f32(f2, c2));
                vst1q_f32((float*)&df2[6], vmulq_f32(f6, c2));
                
                // Load additional data
                float32x4_t f1 = vld1q_f32((float*)&sf2[1]);
                float32x4_t f3 = vld1q_f32((float*)&sf2[3]);
                float32x4_t f5 = vld1q_f32((float*)&sf2[5]);
                float32x4_t f7 = vld1q_f32((float*)&sf2[7]);
                
                // Store simple additions and subtractions
                vst1q_f32((float*)&df2[1], vaddq_f32(f1, f3));
                vst1q_f32((float*)&df2[3], vsubq_f32(f5, f7));
                
                // Calculate vr and vi for SQ2_2 operations
                float32x4_t vr = vsubq_f32(f1, f3);
                float32x4_t vi = vaddq_f32(f5, f7);
                
                // Optimized SQ2_2 calculation using FMA
                vst1q_f32((float*)&df2[5], vmulq_f32(vaddq_f32(vr, vi), sq2_2));
                vst1q_f32((float*)&df2[7], vmulq_f32(vsubq_f32(vi, vr), sq2_2));
            }
            
            // Penultimate and last pass with bit-reversal
            auto lut_ptr = _bit_rev_lut->get_ptr();
            
            for (auto i = 0; i < _N; i += 8) {
                auto lut = lut_ptr + i;
                auto sf2 = &df[i];
                
                // Prefetch output locations
                if (likely(i + 8 < _N)) {
                    __builtin_prefetch(&x[lut[8]], 1, 0);
                }
                
                // Process first 4 outputs
                {
                    float32x4_t sf0 = vld1q_f32((float*)&sf2[0]);
                    float32x4_t sf1 = vld1q_f32((float*)&sf2[1]);
                    float32x4_t sf2val = vld1q_f32((float*)&sf2[2]);
                    float32x4_t sf3 = vld1q_f32((float*)&sf2[3]);
                    
                    // Butterfly calculation
                    float32x4_t b_0 = vaddq_f32(sf0, sf2val);
                    float32x4_t b_2 = vsubq_f32(sf0, sf2val);
                    float32x4_t b_1 = vmulq_f32(sf1, c2);
                    float32x4_t b_3 = vmulq_f32(sf3, c2);
                    
                    // Apply scaling and store using bit-reversal
                    vst1q_f32((float*)&x[lut[0]], vmulq_f32(vaddq_f32(b_0, b_1), mul));
                    vst1q_f32((float*)&x[lut[1]], vmulq_f32(vsubq_f32(b_0, b_1), mul));
                    vst1q_f32((float*)&x[lut[2]], vmulq_f32(vaddq_f32(b_2, b_3), mul));
                    vst1q_f32((float*)&x[lut[3]], vmulq_f32(vsubq_f32(b_2, b_3), mul));
                }
                
                // Process second 4 outputs
                {
                    float32x4_t sf4 = vld1q_f32((float*)&sf2[4]);
                    float32x4_t sf5 = vld1q_f32((float*)&sf2[5]);
                    float32x4_t sf6 = vld1q_f32((float*)&sf2[6]);
                    float32x4_t sf7 = vld1q_f32((float*)&sf2[7]);
                    
                    // Butterfly calculation
                    float32x4_t b_0 = vaddq_f32(sf4, sf6);
                    float32x4_t b_2 = vsubq_f32(sf4, sf6);
                    float32x4_t b_1 = vmulq_f32(sf5, c2);
                    float32x4_t b_3 = vmulq_f32(sf7, c2);
                    
                    // Apply scaling and store using bit-reversal
                    vst1q_f32((float*)&x[lut[4]], vmulq_f32(vaddq_f32(b_0, b_1), mul));
                    vst1q_f32((float*)&x[lut[5]], vmulq_f32(vsubq_f32(b_0, b_1), mul));
                    vst1q_f32((float*)&x[lut[6]], vmulq_f32(vaddq_f32(b_2, b_3), mul));
                    vst1q_f32((float*)&x[lut[7]], vmulq_f32(vsubq_f32(b_2, b_3), mul));
                }
            }
        }
        // Special cases for small IFFTs
        else if (unlikely(_nbr_bits == 2)) {
            // 4-point IFFT optimized with vectorized operations
            const float32x4_t b_0 = vaddq_f32(vld1q_f32((float*)&f[0]), vld1q_f32((float*)&f[2]));
            const float32x4_t b_2 = vsubq_f32(vld1q_f32((float*)&f[0]), vld1q_f32((float*)&f[2]));
            const float32x4_t f1_c2 = vmulq_f32(vld1q_f32((float*)&f[1]), c2);
            const float32x4_t f3_c2 = vmulq_f32(vld1q_f32((float*)&f[3]), c2);
            
            vst1q_f32((float*)&x[0], vmulq_f32(vaddq_f32(b_0, f1_c2), mul));
            vst1q_f32((float*)&x[2], vmulq_f32(vsubq_f32(b_0, f1_c2), mul));
            vst1q_f32((float*)&x[1], vmulq_f32(vaddq_f32(b_2, f3_c2), mul));
            vst1q_f32((float*)&x[3], vmulq_f32(vsubq_f32(b_2, f3_c2), mul));
        }
        else if (unlikely(_nbr_bits == 1)) {
            // 2-point IFFT with vectorized operations
            vst1q_f32((float*)&x[0], vmulq_f32(vaddq_f32(vld1q_f32((float*)&f[0]), vld1q_f32((float*)&f[1])), mul));
            vst1q_f32((float*)&x[1], vmulq_f32(vsubq_f32(vld1q_f32((float*)&f[0]), vld1q_f32((float*)&f[1])), mul));
        }
        else {
            // 1-point IFFT
            vst1q_f32((float*)&x[0], vmulq_f32(vld1q_f32((float*)&f[0]), mul));
        }
        // for (int i = _N2 + 1; i < _N; i++) { f[i] = -f[i]; }
    }
    
    void do_ifft_neon_d2(simd_double2 *_Nonnull f, simd_double2 *_Nonnull x, bool do_scale = false)
    {
        // Initialize constants
        const float64x2_t c2 = vdupq_n_f64(2.0);
        
       //  for (int i = _N2 + 1; i < _N; i++) { f[i] = -f[i]; }
        // Initialize scaling factor
        float64x2_t mul = vdupq_n_f64(1.0);
        if (unlikely(do_scale)) {
            mul = vdivq_f64(mul, vdupq_n_f64((double)_N));
        }
        
        if (likely(_nbr_bits > 2)) {
            simd_double2 *sf = (simd_double2*)f;
            simd_double2 *df;
            simd_double2 *df_temp;
            
            if (_nbr_bits & 1) {
                df = buffer_ptr;
                df_temp = x;
            } else {
                df = x;
                df_temp = buffer_ptr;
            }
            
            // First pass optimization
            for (auto pass = _nbr_bits - 1; pass >= 3; --pass) {
                auto nbr_coef = 1 << pass;
                auto h_nbr_coef = nbr_coef >> 1;
                auto d_nbr_coef = nbr_coef << 1;
                
                for (auto i = 0; i < _N; i += d_nbr_coef) {
                    auto sfr = &sf[i];
                    auto sfi = &sfr[nbr_coef];
                    auto df1r = &df[i];
                    auto df2r = &df1r[nbr_coef];
                    
                    // Prefetch next block
                    if (likely(i + d_nbr_coef < _N)) {
                        __builtin_prefetch(&sf[i + d_nbr_coef], 0, 3);
                    }
                    
                    // Process extreme coefficients with proper casting
                    float64x2_t sfr_0 = vld1q_f64((double*)&sfr[0]);
                    float64x2_t sfr_nbr_coef = vld1q_f64((double*)&sfr[nbr_coef]);
                    
                    vst1q_f64((double*)&df1r[0], vaddq_f64(sfr_0, sfr_nbr_coef));
                    vst1q_f64((double*)&df2r[0], vsubq_f64(sfr_0, sfr_nbr_coef));
                    
                    // Process h_nbr_coef coefficients with c2 multiply
                    float64x2_t sfr_h_nbr_coef = vld1q_f64((double*)&sfr[h_nbr_coef]);
                    float64x2_t sfi_h_nbr_coef = vld1q_f64((double*)&sfi[h_nbr_coef]);
                    
                    vst1q_f64((double*)&df1r[h_nbr_coef], vmulq_f64(sfr_h_nbr_coef, c2));
                    vst1q_f64((double*)&df2r[h_nbr_coef], vmulq_f64(sfi_h_nbr_coef, c2));
                    
                    // Process conjugate complex numbers
                    auto df1i = &df1r[h_nbr_coef];
                    auto df2i = &df1i[nbr_coef];
                    
                    // Preload first twiddle factors
                    double c_next, s_next;
                    if (h_nbr_coef > 1) {
                        _twiddle_cache->get_twiddle(pass, 1, c_next, s_next);
                    }
                    
                    for (int j = 1; j < h_nbr_coef; ++j) {
                        // Use preloaded twiddle factors
                        double c = c_next;
                        double s = s_next;
                        
                        // Prefetch next iteration data
                        if (likely(j + 1 < h_nbr_coef)) {
                            __builtin_prefetch(&sfr[j + 1], 0, 3);
                            __builtin_prefetch(&sfi[-(j + 1)], 0, 3);
                            _twiddle_cache->get_twiddle(pass, j + 1, c_next, s_next);
                        }
                        
                        // Load data with proper casting
                        float64x2_t sfr_j = vld1q_f64((double*)&sfr[j]);
                        float64x2_t sfi_neg_j = vld1q_f64((double*)&sfi[-j]);
                        float64x2_t sfi_j = vld1q_f64((double*)&sfi[j]);
                        float64x2_t sfi_nbr_j = vld1q_f64((double*)&sfi[nbr_coef - j]);
                        
                        // Calculate df1r and df1i values
                        vst1q_f64((double*)&df1r[j], vaddq_f64(sfr_j, sfi_neg_j));
                        vst1q_f64((double*)&df1i[j], vsubq_f64(sfi_j, sfi_nbr_j));
                        
                        // Calculate vr and vi
                        float64x2_t vr = vsubq_f64(sfr_j, sfi_neg_j);
                        float64x2_t vi = vaddq_f64(sfi_j, sfi_nbr_j);
                        
                        // Calculate with scalar multiplication (no vmlaq_lane_f64)
                        float64x2_t c_vec = vdupq_n_f64(c);
                        float64x2_t s_vec = vdupq_n_f64(s);
                        
                        float64x2_t vr_c = vmulq_f64(vr, c_vec);
                        float64x2_t vi_s = vmulq_f64(vi, s_vec);
                        float64x2_t df2r_j = vaddq_f64(vr_c, vi_s);
                        
                        float64x2_t vi_c = vmulq_f64(vi, c_vec);
                        float64x2_t vr_s = vmulq_f64(vr, s_vec);
                        float64x2_t df2i_j = vsubq_f64(vi_c, vr_s);
                        
                        // Store results
                        vst1q_f64((double*)&df2r[j], df2r_j);
                        vst1q_f64((double*)&df2i[j], df2i_j);
                    }
                }
                
                // Prepare for next pass
                if (pass < _nbr_bits - 1) {
                    auto tmp = df;
                    df = sf;
                    sf = tmp;
                } else {
                    sf = df;
                    df = df_temp;
                }
            }
            
            // Antepenultimate pass with SQ2_2 optimization
            const float64x2_t sq2_2 = vdupq_n_f64(SQ2_2);
            
            for (auto i = 0; i < _N; i += 8) {
                // Prefetch next block
                if (likely(i + 8 < _N)) {
                    __builtin_prefetch(&sf[i + 8], 0, 3);
                }
                
                // Load with proper casting
                float64x2_t f0 = vld1q_f64((double*)&sf[i]);
                float64x2_t f4 = vld1q_f64((double*)&sf[i+4]);
                
                float64x2_t sum04 = vaddq_f64(f0, f4);
                float64x2_t diff04 = vsubq_f64(f0, f4);
                
                // Store sums and differences
                vst1q_f64((double*)&df[i], sum04);
                vst1q_f64((double*)&df[i+4], diff04);
                
                // Load and process c2 multiplications
                float64x2_t f2 = vld1q_f64((double*)&sf[i+2]);
                float64x2_t f6 = vld1q_f64((double*)&sf[i+6]);
                
                vst1q_f64((double*)&df[i+2], vmulq_f64(f2, c2));
                vst1q_f64((double*)&df[i+6], vmulq_f64(f6, c2));
                
                // Load additional data
                float64x2_t f1 = vld1q_f64((double*)&sf[i+1]);
                float64x2_t f3 = vld1q_f64((double*)&sf[i+3]);
                float64x2_t f5 = vld1q_f64((double*)&sf[i+5]);
                float64x2_t f7 = vld1q_f64((double*)&sf[i+7]);
                
                // Store simple additions and subtractions
                vst1q_f64((double*)&df[i+1], vaddq_f64(f1, f3));
                vst1q_f64((double*)&df[i+3], vsubq_f64(f5, f7));
                
                // Calculate vr and vi for SQ2_2 operations
                float64x2_t vr = vsubq_f64(f1, f3);
                float64x2_t vi = vaddq_f64(f5, f7);
                
                // Calculate SQ2_2 multiplications
                vst1q_f64((double*)&df[i+5], vmulq_f64(vaddq_f64(vr, vi), sq2_2));
                vst1q_f64((double*)&df[i+7], vmulq_f64(vsubq_f64(vi, vr), sq2_2));
            }
            
            // Penultimate and last pass with bit-reversal
            auto lut_ptr = _bit_rev_lut->get_ptr();
            
            for (auto i = 0; i < _N; i += 8) {
                auto lut = lut_ptr + i;
                auto sf2 = &df[i];
                
                // Prefetch output locations
                if (likely(i + 8 < _N)) {
                    __builtin_prefetch(&x[lut[8]], 1, 0);
                }
                
                // Process first 4 outputs
                {
                    float64x2_t sf0 = vld1q_f64((double*)&sf2[0]);
                    float64x2_t sf1 = vld1q_f64((double*)&sf2[1]);
                    float64x2_t sf2val = vld1q_f64((double*)&sf2[2]);
                    float64x2_t sf3 = vld1q_f64((double*)&sf2[3]);
                    
                    // Calculate butterfly values
                    float64x2_t b_0 = vaddq_f64(sf0, sf2val);
                    float64x2_t b_2 = vsubq_f64(sf0, sf2val);
                    float64x2_t b_1 = vmulq_f64(sf1, c2);
                    float64x2_t b_3 = vmulq_f64(sf3, c2);
                    
                    // Apply scaling and store with bit-reversal
                    vst1q_f64((double*)&x[lut[0]], vmulq_f64(vaddq_f64(b_0, b_1), mul));
                    vst1q_f64((double*)&x[lut[1]], vmulq_f64(vsubq_f64(b_0, b_1), mul));
                    vst1q_f64((double*)&x[lut[2]], vmulq_f64(vaddq_f64(b_2, b_3), mul));
                    vst1q_f64((double*)&x[lut[3]], vmulq_f64(vsubq_f64(b_2, b_3), mul));
                }
                
                // Process second 4 outputs
                {
                    float64x2_t sf4 = vld1q_f64((double*)&sf2[4]);
                    float64x2_t sf5 = vld1q_f64((double*)&sf2[5]);
                    float64x2_t sf6 = vld1q_f64((double*)&sf2[6]);
                    float64x2_t sf7 = vld1q_f64((double*)&sf2[7]);
                    
                    // Calculate butterfly values
                    float64x2_t b_0 = vaddq_f64(sf4, sf6);
                    float64x2_t b_2 = vsubq_f64(sf4, sf6);
                    float64x2_t b_1 = vmulq_f64(sf5, c2);
                    float64x2_t b_3 = vmulq_f64(sf7, c2);
                    
                    // Apply scaling and store with bit-reversal
                    vst1q_f64((double*)&x[lut[4]], vmulq_f64(vaddq_f64(b_0, b_1), mul));
                    vst1q_f64((double*)&x[lut[5]], vmulq_f64(vsubq_f64(b_0, b_1), mul));
                    vst1q_f64((double*)&x[lut[6]], vmulq_f64(vaddq_f64(b_2, b_3), mul));
                    vst1q_f64((double*)&x[lut[7]], vmulq_f64(vsubq_f64(b_2, b_3), mul));
                }
            }
        }
        // Special cases for small IFFTs
        else if (unlikely(_nbr_bits == 2)) {
            // 4-point IFFT
            const float64x2_t b_0 = vaddq_f64(vld1q_f64((double*)&f[0]), vld1q_f64((double*)&f[2]));
            const float64x2_t b_2 = vsubq_f64(vld1q_f64((double*)&f[0]), vld1q_f64((double*)&f[2]));
            const float64x2_t f1_c2 = vmulq_f64(vld1q_f64((double*)&f[1]), c2);
            const float64x2_t f3_c2 = vmulq_f64(vld1q_f64((double*)&f[3]), c2);
            
            vst1q_f64((double*)&x[0], vmulq_f64(vaddq_f64(b_0, f1_c2), mul));
            vst1q_f64((double*)&x[2], vmulq_f64(vsubq_f64(b_0, f1_c2), mul));
            vst1q_f64((double*)&x[1], vmulq_f64(vaddq_f64(b_2, f3_c2), mul));
            vst1q_f64((double*)&x[3], vmulq_f64(vsubq_f64(b_2, f3_c2), mul));
        }
        else if (unlikely(_nbr_bits == 1)) {
            // 2-point IFFT
            vst1q_f64((double*)&x[0], vmulq_f64(vaddq_f64(vld1q_f64((double*)&f[0]), vld1q_f64((double*)&f[1])), mul));
            vst1q_f64((double*)&x[1], vmulq_f64(vsubq_f64(vld1q_f64((double*)&f[0]), vld1q_f64((double*)&f[1])), mul));
        }
        else {
            // 1-point IFFT
            vst1q_f64((double*)&x[0], vmulq_f64(vld1q_f64((double*)&f[0]), mul));
        }
        // for (int i = _N2 + 1; i < _N; i++) { f[i] = -f[i]; }
    }
    
    void do_ifft_neon_d4(simd_double4 *_Nonnull f, simd_double4 *_Nonnull x, bool do_scale = false)
    {
        // Initialize constants
        const float64x2_t c2 = vdupq_n_f64(2.0);
        
       // for (int i = _N2 + 1; i < _N; i++) { f[i] = -f[i]; }
        
        // Initialize scaling factor
        float64x2_t mul = vdupq_n_f64(1.0);
        if (unlikely(do_scale)) {
            mul = vdivq_f64(mul, vdupq_n_f64((double)_N));
        }
        
        if (likely(_nbr_bits > 2)) {
            simd_double4 *sf = (simd_double4*)f;
            simd_double4 *df;
            simd_double4 *df_temp;
            
            if (_nbr_bits & 1) {
                df = buffer_ptr;
                df_temp = x;
            } else {
                df = x;
                df_temp = buffer_ptr;
            }
            
            // First pass optimization
            for (auto pass = _nbr_bits - 1; pass >= 3; --pass) {
                auto nbr_coef = 1 << pass;
                auto h_nbr_coef = nbr_coef >> 1;
                auto d_nbr_coef = nbr_coef << 1;
                
                for (auto i = 0; i < _N; i += d_nbr_coef) {
                    auto sfr = &sf[i];
                    auto sfi = &sfr[nbr_coef];
                    auto df1r = &df[i];
                    auto df2r = &df1r[nbr_coef];
                    
                    // Prefetch next block
                    if (likely(i + d_nbr_coef < _N)) {
                        __builtin_prefetch(&sf[i + d_nbr_coef], 0, 3);
                    }
                    
                    // Process extreme coefficients for double4
                    float64x2_t sfr_0_low = vld1q_f64((double*)&sfr[0]);
                    float64x2_t sfr_0_high = vld1q_f64((double*)&sfr[0] + 2);
                    float64x2_t sfr_nbr_coef_low = vld1q_f64((double*)&sfr[nbr_coef]);
                    float64x2_t sfr_nbr_coef_high = vld1q_f64((double*)&sfr[nbr_coef] + 2);   // was .f[2] — plain ptr math (same address; portable to the NDK vector type)
                    
                    vst1q_f64((double*)&df1r[0], vaddq_f64(sfr_0_low, sfr_nbr_coef_low));
                    vst1q_f64((double*)&df1r[0] + 2, vaddq_f64(sfr_0_high, sfr_nbr_coef_high));
                    vst1q_f64((double*)&df2r[0], vsubq_f64(sfr_0_low, sfr_nbr_coef_low));
                    vst1q_f64((double*)&df2r[0] + 2, vsubq_f64(sfr_0_high, sfr_nbr_coef_high));
                    
                    // Process h_nbr_coef with c2 multiply
                    float64x2_t sfr_h_nbr_coef_low = vld1q_f64((double*)&sfr[h_nbr_coef]);
                    float64x2_t sfr_h_nbr_coef_high = vld1q_f64((double*)&sfr[h_nbr_coef] + 2);
                    float64x2_t sfi_h_nbr_coef_low = vld1q_f64((double*)&sfi[h_nbr_coef]);
                    float64x2_t sfi_h_nbr_coef_high = vld1q_f64((double*)&sfi[h_nbr_coef] + 2);
                    
                    vst1q_f64((double*)&df1r[h_nbr_coef], vmulq_f64(sfr_h_nbr_coef_low, c2));
                    vst1q_f64((double*)&df1r[h_nbr_coef] + 2, vmulq_f64(sfr_h_nbr_coef_high, c2));
                    vst1q_f64((double*)&df2r[h_nbr_coef], vmulq_f64(sfi_h_nbr_coef_low, c2));
                    vst1q_f64((double*)&df2r[h_nbr_coef] + 2, vmulq_f64(sfi_h_nbr_coef_high, c2));
                    
                    // Process conjugate complex numbers
                    auto df1i = &df1r[h_nbr_coef];
                    auto df2i = &df1i[nbr_coef];
                    
                    // Preload first twiddle factors
                    double c_next, s_next;
                    if (h_nbr_coef > 1) {
                        _twiddle_cache->get_twiddle(pass, 1, c_next, s_next);
                    }
                    
                    for (int j = 1; j < h_nbr_coef; ++j) {
                        // Use preloaded twiddle factors
                        double c = c_next;
                        double s = s_next;
                        
                        // Prefetch next iteration data
                        if (likely(j + 1 < h_nbr_coef)) {
                            __builtin_prefetch(&sfr[j + 1], 0, 3);
                            __builtin_prefetch(&sfi[-(j + 1)], 0, 3);
                            _twiddle_cache->get_twiddle(pass, j + 1, c_next, s_next);
                        }
                        
                        // Create scalar twiddle factors
                        float64x1_t cos_val = vdup_n_f64(c);
                        float64x1_t sin_val = vdup_n_f64(s);
                        
                        // Load data with optimized patterns for double4
                        float64x2_t sfr_j_low = vld1q_f64((double*)&sfr[j]);
                        float64x2_t sfr_j_high = vld1q_f64((double*)&sfr[j] + 2);
                        float64x2_t sfi_neg_j_low = vld1q_f64((double*)&sfi[-j]);
                        float64x2_t sfi_neg_j_high = vld1q_f64((double*)&sfi[-j] + 2);
                        float64x2_t sfi_j_low = vld1q_f64((double*)&sfi[j]);
                        float64x2_t sfi_j_high = vld1q_f64((double*)&sfi[j] + 2);
                        float64x2_t sfi_nbr_j_low = vld1q_f64((double*)&sfi[nbr_coef-j]);
                        float64x2_t sfi_nbr_j_high = vld1q_f64((double*)&sfi[nbr_coef-j] + 2);
                        
                        // Calculate df1r and df1i
                        vst1q_f64((double*)&df1r[j], vaddq_f64(sfr_j_low, sfi_neg_j_low));
                        vst1q_f64((double*)&df1r[j] + 2, vaddq_f64(sfr_j_high, sfi_neg_j_high));
                        vst1q_f64((double*)&df1i[j], vsubq_f64(sfi_j_low, sfi_nbr_j_low));
                        vst1q_f64((double*)&df1i[j] + 2, vsubq_f64(sfi_j_high, sfi_nbr_j_high));
                        
                        // Calculate vr and vi
                        float64x2_t vr_low = vsubq_f64(sfr_j_low, sfi_neg_j_low);
                        float64x2_t vr_high = vsubq_f64(sfr_j_high, sfi_neg_j_high);
                        float64x2_t vi_low = vaddq_f64(sfi_j_low, sfi_nbr_j_low);
                        float64x2_t vi_high = vaddq_f64(sfi_j_high, sfi_nbr_j_high);
                        
                        // Calculate df2r and df2i values properly for doubles
                        float64x2_t vr_c_low = vmulq_lane_f64(vr_low, cos_val, 0);
                        float64x2_t vr_c_high = vmulq_lane_f64(vr_high, cos_val, 0);
                        float64x2_t vi_s_low = vmulq_lane_f64(vi_low, sin_val, 0);
                        float64x2_t vi_s_high = vmulq_lane_f64(vi_high, sin_val, 0);
                        
                        float64x2_t df2r_j_low = vaddq_f64(vr_c_low, vi_s_low);
                        float64x2_t df2r_j_high = vaddq_f64(vr_c_high, vi_s_high);
                        
                        // Second part for df2i
                        float64x2_t vi_c_low = vmulq_lane_f64(vi_low, cos_val, 0);
                        float64x2_t vi_c_high = vmulq_lane_f64(vi_high, cos_val, 0);
                        float64x2_t vr_s_low = vmulq_lane_f64(vr_low, sin_val, 0);
                        float64x2_t vr_s_high = vmulq_lane_f64(vr_high, sin_val, 0);
                        
                        float64x2_t df2i_j_low = vsubq_f64(vi_c_low, vr_s_low);
                        float64x2_t df2i_j_high = vsubq_f64(vi_c_high, vr_s_high);
                        
                        // Store results
                        vst1q_f64((double*)&df2r[j], df2r_j_low);
                        vst1q_f64((double*)&df2r[j] + 2, df2r_j_high);
                        vst1q_f64((double*)&df2i[j], df2i_j_low);
                        vst1q_f64((double*)&df2i[j] + 2, df2i_j_high);
                    }
                }
                
                // Prepare for next pass
                if (pass < _nbr_bits - 1) {
                    auto tmp = df;
                    df = sf;
                    sf = tmp;
                } else {
                    sf = df;
                    df = df_temp;
                }
            }
            
            // Antepenultimate pass with optimized SQ2_2 calculations
            const float64x1_t sq2_2 = vdup_n_f64(SQ2_2);
            
            for (auto i = 0; i < _N; i += 8) {
                auto df2 = &df[i];
                auto sf2 = &sf[i];
                
                // Prefetch next block
                if (likely(i + 8 < _N)) {
                    __builtin_prefetch(&sf[i + 8], 0, 3);
                }
                
                // Load and process data in halves for double4
                float64x2_t f0_low = vld1q_f64((double*)&sf2[0]);
                float64x2_t f0_high = vld1q_f64((double*)&sf2[0] + 2);
                float64x2_t f4_low = vld1q_f64((double*)&sf2[4]);
                float64x2_t f4_high = vld1q_f64((double*)&sf2[4] + 2);
                
                // Compute sums and differences
                float64x2_t sum04_low = vaddq_f64(f0_low, f4_low);
                float64x2_t sum04_high = vaddq_f64(f0_high, f4_high);
                float64x2_t diff04_low = vsubq_f64(f0_low, f4_low);
                float64x2_t diff04_high = vsubq_f64(f0_high, f4_high);
                
                // Store first part of results
                vst1q_f64((double*)&df2[0], sum04_low);
                vst1q_f64((double*)&df2[0] + 2, sum04_high);
                vst1q_f64((double*)&df2[4], diff04_low);
                vst1q_f64((double*)&df2[4] + 2, diff04_high);
                
                // Load c2 multiplication data
                float64x2_t f2_low = vld1q_f64((double*)&sf2[2]);
                float64x2_t f2_high = vld1q_f64((double*)&sf2[2] + 2);
                float64x2_t f6_low = vld1q_f64((double*)&sf2[6]);
                float64x2_t f6_high = vld1q_f64((double*)&sf2[6] + 2);
                
                // Store c2 multiplications
                vst1q_f64((double*)&df2[2], vmulq_f64(f2_low, c2));
                vst1q_f64((double*)&df2[2] + 2, vmulq_f64(f2_high, c2));
                vst1q_f64((double*)&df2[6], vmulq_f64(f6_low, c2));
                vst1q_f64((double*)&df2[6] + 2, vmulq_f64(f6_high, c2));
                
                // Load additional data
                float64x2_t f1_low = vld1q_f64((double*)&sf2[1]);
                float64x2_t f1_high = vld1q_f64((double*)&sf2[1] + 2);
                float64x2_t f3_low = vld1q_f64((double*)&sf2[3]);
                float64x2_t f3_high = vld1q_f64((double*)&sf2[3] + 2);
                float64x2_t f5_low = vld1q_f64((double*)&sf2[5]);
                float64x2_t f5_high = vld1q_f64((double*)&sf2[5] + 2);
                float64x2_t f7_low = vld1q_f64((double*)&sf2[7]);
                float64x2_t f7_high = vld1q_f64((double*)&sf2[7] + 2);
                
                // Store simple additions
                vst1q_f64((double*)&df2[1], vaddq_f64(f1_low, f3_low));
                vst1q_f64((double*)&df2[1] + 2, vaddq_f64(f1_high, f3_high));
                vst1q_f64((double*)&df2[3], vsubq_f64(f5_low, f7_low));
                vst1q_f64((double*)&df2[3] + 2, vsubq_f64(f5_high, f7_high));
                
                // Calculate vr and vi
                float64x2_t vr_low = vsubq_f64(f1_low, f3_low);
                float64x2_t vr_high = vsubq_f64(f1_high, f3_high);
                float64x2_t vi_low = vaddq_f64(f5_low, f7_low);
                float64x2_t vi_high = vaddq_f64(f5_high, f7_high);
                
                // Calculate SQ2_2 multiplications properly for doubles
                float64x2_t df5_low = vmulq_lane_f64(vaddq_f64(vr_low, vi_low), sq2_2, 0);
                float64x2_t df5_high = vmulq_lane_f64(vaddq_f64(vr_high, vi_high), sq2_2, 0);
                float64x2_t df7_low = vmulq_lane_f64(vsubq_f64(vi_low, vr_low), sq2_2, 0);
                float64x2_t df7_high = vmulq_lane_f64(vsubq_f64(vi_high, vr_high), sq2_2, 0);
                
                // Store SQ2_2 results
                vst1q_f64((double*)&df2[5], df5_low);
                vst1q_f64((double*)&df2[5] + 2, df5_high);
                vst1q_f64((double*)&df2[7], df7_low);
                vst1q_f64((double*)&df2[7] + 2, df7_high);
            }
            
            // Penultimate and last pass with bit reversal
            auto lut_ptr = _bit_rev_lut->get_ptr();
            
            for (auto i = 0; i < _N; i += 8) {
                auto lut = lut_ptr + i;
                auto sf2 = &df[i];
                
                // Prefetch output locations
                if (likely(i + 8 < _N)) {
                    __builtin_prefetch(&x[lut[8]], 1, 0);
                }
                
                // Process first 4 outputs
                {
                    float64x2_t sf0_low = vld1q_f64((double*)&sf2[0]);
                    float64x2_t sf0_high = vld1q_f64((double*)&sf2[0] + 2);
                    float64x2_t sf1_low = vld1q_f64((double*)&sf2[1]);
                    float64x2_t sf1_high = vld1q_f64((double*)&sf2[1] + 2);
                    float64x2_t sf2val_low = vld1q_f64((double*)&sf2[2]);
                    float64x2_t sf2val_high = vld1q_f64((double*)&sf2[2] + 2);
                    float64x2_t sf3_low = vld1q_f64((double*)&sf2[3]);
                    float64x2_t sf3_high = vld1q_f64((double*)&sf2[3] + 2);
                    
                    // Calculate butterfly values
                    float64x2_t b_0_low = vaddq_f64(sf0_low, sf2val_low);
                    float64x2_t b_0_high = vaddq_f64(sf0_high, sf2val_high);
                    float64x2_t b_2_low = vsubq_f64(sf0_low, sf2val_low);
                    float64x2_t b_2_high = vsubq_f64(sf0_high, sf2val_high);
                    float64x2_t b_1_low = vmulq_f64(sf1_low, c2);
                    float64x2_t b_1_high = vmulq_f64(sf1_high, c2);
                    float64x2_t b_3_low = vmulq_f64(sf3_low, c2);
                    float64x2_t b_3_high = vmulq_f64(sf3_high, c2);
                    
                    // Store results with scaling and bit reversal
                    vst1q_f64((double*)&x[lut[0]], vmulq_f64(vaddq_f64(b_0_low, b_1_low), mul));
                    vst1q_f64((double*)&x[lut[0]] + 2, vmulq_f64(vaddq_f64(b_0_high, b_1_high), mul));
                    vst1q_f64((double*)&x[lut[1]], vmulq_f64(vsubq_f64(b_0_low, b_1_low), mul));
                    vst1q_f64((double*)&x[lut[1]] + 2, vmulq_f64(vsubq_f64(b_0_high, b_1_high), mul));
                    vst1q_f64((double*)&x[lut[2]], vmulq_f64(vaddq_f64(b_2_low, b_3_low), mul));
                    vst1q_f64((double*)&x[lut[2]] + 2, vmulq_f64(vaddq_f64(b_2_high, b_3_high), mul));
                    vst1q_f64((double*)&x[lut[3]], vmulq_f64(vsubq_f64(b_2_low, b_3_low), mul));
                    vst1q_f64((double*)&x[lut[3]] + 2, vmulq_f64(vsubq_f64(b_2_high, b_3_high), mul));
                }
                
                // Process second 4 outputs
                {
                    float64x2_t sf4_low = vld1q_f64((double*)&sf2[4]);
                    float64x2_t sf4_high = vld1q_f64((double*)&sf2[4] + 2);
                    float64x2_t sf5_low = vld1q_f64((double*)&sf2[5]);
                    float64x2_t sf5_high = vld1q_f64((double*)&sf2[5] + 2);
                    float64x2_t sf6_low = vld1q_f64((double*)&sf2[6]);
                    float64x2_t sf6_high = vld1q_f64((double*)&sf2[6] + 2);
                    float64x2_t sf7_low = vld1q_f64((double*)&sf2[7]);
                    float64x2_t sf7_high = vld1q_f64((double*)&sf2[7] + 2);
                    
                    // Calculate butterfly values
                    float64x2_t b_0_low = vaddq_f64(sf4_low, sf6_low);
                    float64x2_t b_0_high = vaddq_f64(sf4_high, sf6_high);
                    float64x2_t b_2_low = vsubq_f64(sf4_low, sf6_low);
                    float64x2_t b_2_high = vsubq_f64(sf4_high, sf6_high);
                    float64x2_t b_1_low = vmulq_f64(sf5_low, c2);
                    float64x2_t b_1_high = vmulq_f64(sf5_high, c2);
                    float64x2_t b_3_low = vmulq_f64(sf7_low, c2);
                    float64x2_t b_3_high = vmulq_f64(sf7_high, c2);
                    
                    // Store results with scaling and bit reversal
                    vst1q_f64((double*)&x[lut[4]], vmulq_f64(vaddq_f64(b_0_low, b_1_low), mul));
                    vst1q_f64((double*)&x[lut[4]] + 2, vmulq_f64(vaddq_f64(b_0_high, b_1_high), mul));
                    vst1q_f64((double*)&x[lut[5]], vmulq_f64(vsubq_f64(b_0_low, b_1_low), mul));
                    vst1q_f64((double*)&x[lut[5]] + 2, vmulq_f64(vsubq_f64(b_0_high, b_1_high), mul));
                    vst1q_f64((double*)&x[lut[6]], vmulq_f64(vaddq_f64(b_2_low, b_3_low), mul));
                    vst1q_f64((double*)&x[lut[6]] + 2, vmulq_f64(vaddq_f64(b_2_high, b_3_high), mul));
                    vst1q_f64((double*)&x[lut[7]], vmulq_f64(vsubq_f64(b_2_low, b_3_low), mul));
                    vst1q_f64((double*)&x[lut[7]] + 2, vmulq_f64(vsubq_f64(b_2_high, b_3_high), mul));
                }
            }
        }
        // Special cases for small IFFTs
        else if (unlikely(_nbr_bits == 2)) {
            // 4-point IFFT
            const float64x2_t b_0_low = vaddq_f64(vld1q_f64((double*)&f[0]), vld1q_f64((double*)&f[2]));
            const float64x2_t b_0_high = vaddq_f64(vld1q_f64((double*)&f[0] + 2), vld1q_f64((double*)&f[2] + 2));
            const float64x2_t b_2_low = vsubq_f64(vld1q_f64((double*)&f[0]), vld1q_f64((double*)&f[2]));
            const float64x2_t b_2_high = vsubq_f64(vld1q_f64((double*)&f[0] + 2), vld1q_f64((double*)&f[2] + 2));
            
            const float64x2_t f1_c2_low = vmulq_f64(vld1q_f64((double*)&f[1]), c2);
            const float64x2_t f1_c2_high = vmulq_f64(vld1q_f64((double*)&f[1] + 2), c2);
            const float64x2_t f3_c2_low = vmulq_f64(vld1q_f64((double*)&f[3]), c2);
            const float64x2_t f3_c2_high = vmulq_f64(vld1q_f64((double*)&f[3] + 2), c2);
            
            vst1q_f64((double*)&x[0], vmulq_f64(vaddq_f64(b_0_low, f1_c2_low), mul));
            vst1q_f64((double*)&x[0] + 2, vmulq_f64(vaddq_f64(b_0_high, f1_c2_high), mul));
            vst1q_f64((double*)&x[2], vmulq_f64(vsubq_f64(b_0_low, f1_c2_low), mul));
            vst1q_f64((double*)&x[2] + 2, vmulq_f64(vsubq_f64(b_0_high, f1_c2_high), mul));
            vst1q_f64((double*)&x[1], vmulq_f64(vaddq_f64(b_2_low, f3_c2_low), mul));
            vst1q_f64((double*)&x[1] + 2, vmulq_f64(vaddq_f64(b_2_high, f3_c2_high), mul));
            vst1q_f64((double*)&x[3], vmulq_f64(vsubq_f64(b_2_low, f3_c2_low), mul));
            vst1q_f64((double*)&x[3] + 2, vmulq_f64(vsubq_f64(b_2_high, f3_c2_high), mul));
        }
        else if (unlikely(_nbr_bits == 1)) {
            // 2-point IFFT optimized for double4
            vst1q_f64((double*)&x[0], vmulq_f64(vaddq_f64(vld1q_f64((double*)&f[0]), vld1q_f64((double*)&f[1])), mul));
            vst1q_f64((double*)&x[0] + 2, vmulq_f64(vaddq_f64(vld1q_f64((double*)&f[0] + 2), vld1q_f64((double*)&f[1] + 2)), mul));
            vst1q_f64((double*)&x[1], vmulq_f64(vsubq_f64(vld1q_f64((double*)&f[0]), vld1q_f64((double*)&f[1])), mul));
            vst1q_f64((double*)&x[1] + 2, vmulq_f64(vsubq_f64(vld1q_f64((double*)&f[0] + 2), vld1q_f64((double*)&f[1] + 2)), mul));
        }
        else {
            // 1-point IFFT - simple scaling
            vst1q_f64((double*)&x[0], vmulq_f64(vld1q_f64((double*)&f[0]), mul));
            vst1q_f64((double*)&x[0] + 2, vmulq_f64(vld1q_f64((double*)&f[0] + 2), mul));
        }
        // for (int i = _N2 + 1; i < _N; i++) { f[i] = -f[i]; }
    }
    
    void do_ifft_neon_f8(simd_float8 *_Nonnull f, simd_float8 *_Nonnull x, bool do_scale = false)
    {
        const float32x4_t c2 = vdupq_n_f32(2.0f);
        
       // for (int i = _N2 + 1; i < _N; i++) { f[i] = -f[i]; }
        
        // Initialize scaling factor
        float32x4_t mul = vdupq_n_f32(1.0f);
        if (unlikely(do_scale)) {
            mul = vdivq_f32(mul, vdupq_n_f32((float)_N));
        }
        
        if (likely(_nbr_bits > 2)) {
            simd_float8 *sf = (simd_float8*)f;
            simd_float8 *df;
            simd_float8 *df_temp;
            
            if (_nbr_bits & 1) {
                df = buffer_ptr;
                df_temp = x;
            } else {
                df = x;
                df_temp = buffer_ptr;
            }
            
            // Optimized first pass with prefetching and software pipelining
            for (auto pass = _nbr_bits - 1; pass >= 3; --pass) {
                auto nbr_coef = 1 << pass;
                auto h_nbr_coef = nbr_coef >> 1;
                auto d_nbr_coef = nbr_coef << 1;
                
                for (auto i = 0; i < _N; i += d_nbr_coef) {
                    auto sfr = &sf[i];
                    auto sfi = &sfr[nbr_coef];
                    auto df1r = &df[i];
                    auto df2r = &df1r[nbr_coef];
                    
                    // Prefetch next block
                    if (likely(i + d_nbr_coef < _N)) {
                        __builtin_prefetch(&sf[i + d_nbr_coef], 0, 3);
                        __builtin_prefetch(&sf[i + d_nbr_coef + nbr_coef], 0, 3);
                    }
                    
                    // Optimized extreme coefficient processing
                    float32x4_t sfr_0_low = vld1q_f32((float*)&sfr[0]);
                    float32x4_t sfr_0_high = vld1q_f32((float*)&sfr[0] + 4);
                    float32x4_t sfr_nbr_coef_low = vld1q_f32((float*)&sfr[nbr_coef]);
                    float32x4_t sfr_nbr_coef_high = vld1q_f32((float*)&sfr[nbr_coef] + 4);
                    
                    // Process and store immediately
                    vst1q_f32((float*)&df1r[0], vaddq_f32(sfr_0_low, sfr_nbr_coef_low));
                    vst1q_f32((float*)&df1r[0] + 4, vaddq_f32(sfr_0_high, sfr_nbr_coef_high));
                    vst1q_f32((float*)&df2r[0], vsubq_f32(sfr_0_low, sfr_nbr_coef_low));
                    vst1q_f32((float*)&df2r[0] + 4, vsubq_f32(sfr_0_high, sfr_nbr_coef_high));
                    
                    // Load and process h_nbr_coef values with c2 multiplication
                    float32x4_t sfr_h_nbr_coef_low = vld1q_f32((float*)&sfr[h_nbr_coef]);
                    float32x4_t sfr_h_nbr_coef_high = vld1q_f32((float*)&sfr[h_nbr_coef] + 4);
                    float32x4_t sfi_h_nbr_coef_low = vld1q_f32((float*)&sfi[h_nbr_coef]);
                    float32x4_t sfi_h_nbr_coef_high = vld1q_f32((float*)&sfi[h_nbr_coef] + 4);
                    
                    vst1q_f32((float*)&df1r[h_nbr_coef], vmulq_f32(sfr_h_nbr_coef_low, c2));
                    vst1q_f32((float*)&df1r[h_nbr_coef] + 4, vmulq_f32(sfr_h_nbr_coef_high, c2));
                    vst1q_f32((float*)&df2r[h_nbr_coef], vmulq_f32(sfi_h_nbr_coef_low, c2));
                    vst1q_f32((float*)&df2r[h_nbr_coef] + 4, vmulq_f32(sfi_h_nbr_coef_high, c2));
                    
                    // Process conjugate complex numbers
                    auto df1i = &df1r[h_nbr_coef];
                    auto df2i = &df1i[nbr_coef];
                    
                    // Twiddle factor preloading
                    float c_next, s_next;
                    if (h_nbr_coef > 1) {
                        _twiddle_cache->get_twiddle(pass, 1, c_next, s_next);
                    }
                    
                    for (int j = 1; j < h_nbr_coef; ++j) {
                        // Use preloaded twiddle factors
                        float c = c_next;
                        float s = s_next;
                        
                        // Prefetch for next iteration
                        if (likely(j + 1 < h_nbr_coef)) {
                            __builtin_prefetch(&sfr[j + 1], 0, 3);
                            __builtin_prefetch(&sfi[-(j + 1)], 0, 3);
                            __builtin_prefetch(&sfi[j + 1], 0, 3);
                            __builtin_prefetch(&sfi[nbr_coef - (j + 1)], 0, 3);
                            _twiddle_cache->get_twiddle(pass, j + 1, c_next, s_next);
                        }
                        
                        // Create vectorized twiddle factors
                        float32x4_t c_vec = vdupq_n_f32(c);
                        float32x4_t s_vec = vdupq_n_f32(s);
                        
                        // Load values with grouping for cache efficiency
                        float32x4_t sfr_j_low = vld1q_f32((float*)&sfr[j]);
                        float32x4_t sfr_j_high = vld1q_f32((float*)&sfr[j] + 4);
                        float32x4_t sfi_neg_j_low = vld1q_f32((float*)&sfi[-j]);
                        float32x4_t sfi_neg_j_high = vld1q_f32((float*)&sfi[-j] + 4);
                        float32x4_t sfi_j_low = vld1q_f32((float*)&sfi[j]);
                        float32x4_t sfi_j_high = vld1q_f32((float*)&sfi[j] + 4);
                        float32x4_t sfi_nbr_j_low = vld1q_f32((float*)&sfi[nbr_coef - j]);
                        float32x4_t sfi_nbr_j_high = vld1q_f32((float*)&sfi[nbr_coef - j] + 4);
                        
                        // Compute df1r and df1i values
                        vst1q_f32((float*)&df1r[j], vaddq_f32(sfr_j_low, sfi_neg_j_low));
                        vst1q_f32((float*)&df1r[j] + 4, vaddq_f32(sfr_j_high, sfi_neg_j_high));
                        vst1q_f32((float*)&df1i[j], vsubq_f32(sfi_j_low, sfi_nbr_j_low));
                        vst1q_f32((float*)&df1i[j] + 4, vsubq_f32(sfi_j_high, sfi_nbr_j_high));
                        
                        // Calculate vr and vi
                        float32x4_t vr_low = vsubq_f32(sfr_j_low, sfi_neg_j_low);
                        float32x4_t vr_high = vsubq_f32(sfr_j_high, sfi_neg_j_high);
                        float32x4_t vi_low = vaddq_f32(sfi_j_low, sfi_nbr_j_low);
                        float32x4_t vi_high = vaddq_f32(sfi_j_high, sfi_nbr_j_high);
                        
                        // Compute with optimized FMA operations
                        float32x4_t df2r_j_low = vfmaq_f32(vmulq_f32(vr_low, c_vec), vi_low, s_vec);
                        float32x4_t df2r_j_high = vfmaq_f32(vmulq_f32(vr_high, c_vec), vi_high, s_vec);
                        
                        float32x4_t df2i_j_low = vfmsq_f32(vmulq_f32(vi_low, c_vec), vr_low, s_vec);
                        float32x4_t df2i_j_high = vfmsq_f32(vmulq_f32(vi_high, c_vec), vr_high, s_vec);
                        
                        // Store with optimized memory access
                        vst1q_f32((float*)&df2r[j], df2r_j_low);
                        vst1q_f32((float*)&df2r[j] + 4, df2r_j_high);
                        vst1q_f32((float*)&df2i[j], df2i_j_low);
                        vst1q_f32((float*)&df2i[j] + 4, df2i_j_high);
                    }
                }
                
                // Prepare for next pass
                if (pass < _nbr_bits - 1) {
                    auto tmp = df;
                    df = sf;
                    sf = tmp;
                } else {
                    sf = df;
                    df = df_temp;
                }
            }
            
            // Antepenultimate pass optimization
            const float32x4_t sq2_2 = vdupq_n_f32(SQ2_2);
            
            for (auto i = 0; i < _N; i += 8) {
                auto df2 = &df[i];
                auto sf2 = &sf[i];
                
                // Prefetch for next block
                if (likely(i + 8 < _N)) {
                    __builtin_prefetch(&sf[i + 8], 0, 3);
                }
                
                // Load data with interleaved prefetching and computation
                float32x4_t f0_low = vld1q_f32((float*)&sf2[0]);
                float32x4_t f0_high = vld1q_f32((float*)&sf2[0] + 4);
                float32x4_t f4_low = vld1q_f32((float*)&sf2[4]);
                float32x4_t f4_high = vld1q_f32((float*)&sf2[4] + 4);
                
                // Sum and difference computation
                float32x4_t sum04_low = vaddq_f32(f0_low, f4_low);
                float32x4_t sum04_high = vaddq_f32(f0_high, f4_high);
                float32x4_t diff04_low = vsubq_f32(f0_low, f4_low);
                float32x4_t diff04_high = vsubq_f32(f0_high, f4_high);
                
                // Load c2 multiplications
                float32x4_t f2_low = vld1q_f32((float*)&sf2[2]);
                float32x4_t f2_high = vld1q_f32((float*)&sf2[2] + 4);
                float32x4_t f6_low = vld1q_f32((float*)&sf2[6]);
                float32x4_t f6_high = vld1q_f32((float*)&sf2[6] + 4);
                
                // Store first set of results
                vst1q_f32((float*)&df2[0], sum04_low);
                vst1q_f32((float*)&df2[0] + 4, sum04_high);
                vst1q_f32((float*)&df2[4], diff04_low);
                vst1q_f32((float*)&df2[4] + 4, diff04_high);
                
                // Load additional data
                float32x4_t f1_low = vld1q_f32((float*)&sf2[1]);
                float32x4_t f1_high = vld1q_f32((float*)&sf2[1] + 4);
                float32x4_t f3_low = vld1q_f32((float*)&sf2[3]);
                float32x4_t f3_high = vld1q_f32((float*)&sf2[3] + 4);
                float32x4_t f5_low = vld1q_f32((float*)&sf2[5]);
                float32x4_t f5_high = vld1q_f32((float*)&sf2[5] + 4);
                float32x4_t f7_low = vld1q_f32((float*)&sf2[7]);
                float32x4_t f7_high = vld1q_f32((float*)&sf2[7] + 4);
                
                // Store c2 multiplications
                vst1q_f32((float*)&df2[2], vmulq_f32(f2_low, c2));
                vst1q_f32((float*)&df2[2] + 4, vmulq_f32(f2_high, c2));
                vst1q_f32((float*)&df2[6], vmulq_f32(f6_low, c2));
                vst1q_f32((float*)&df2[6] + 4, vmulq_f32(f6_high, c2));
                
                // Process sum and difference with optimized memory patterns
                vst1q_f32((float*)&df2[1], vaddq_f32(f1_low, f3_low));
                vst1q_f32((float*)&df2[1] + 4, vaddq_f32(f1_high, f3_high));
                vst1q_f32((float*)&df2[3], vsubq_f32(f5_low, f7_low));
                vst1q_f32((float*)&df2[3] + 4, vsubq_f32(f5_high, f7_high));
                
                // Compute vr and vi for SQ2_2 calculations
                float32x4_t vr_low = vsubq_f32(f1_low, f3_low);
                float32x4_t vr_high = vsubq_f32(f1_high, f3_high);
                float32x4_t vi_low = vaddq_f32(f5_low, f7_low);
                float32x4_t vi_high = vaddq_f32(f5_high, f7_high);
                
                // Optimized SQ2_2 multiplication and store
                vst1q_f32((float*)&df2[5], vmulq_f32(vaddq_f32(vr_low, vi_low), sq2_2));
                vst1q_f32((float*)&df2[5] + 4, vmulq_f32(vaddq_f32(vr_high, vi_high), sq2_2));
                vst1q_f32((float*)&df2[7], vmulq_f32(vsubq_f32(vi_low, vr_low), sq2_2));
                vst1q_f32((float*)&df2[7] + 4, vmulq_f32(vsubq_f32(vi_high, vr_high), sq2_2));
            }
            
            // Penultimate and last pass optimized with bit reversal
            auto lut_ptr = _bit_rev_lut->get_ptr();
            
            for (auto i = 0; i < _N; i += 8) {
                auto lut = lut_ptr + i;
                auto sf2 = &df[i];
                
                // Prefetch output locations for better store performance
                if (likely(i + 8 < _N)) {
                    __builtin_prefetch(&x[lut[8]], 1, 0);
                }
                
                // Process first 4 outputs with FMA optimizations
                {
                    float32x4_t sf0_low = vld1q_f32((float*)&sf2[0]);
                    float32x4_t sf0_high = vld1q_f32((float*)&sf2[0] + 4);
                    float32x4_t sf1_low = vld1q_f32((float*)&sf2[1]);
                    float32x4_t sf1_high = vld1q_f32((float*)&sf2[1] + 4);
                    float32x4_t sf2val_low = vld1q_f32((float*)&sf2[2]);
                    float32x4_t sf2val_high = vld1q_f32((float*)&sf2[2] + 4);
                    float32x4_t sf3_low = vld1q_f32((float*)&sf2[3]);
                    float32x4_t sf3_high = vld1q_f32((float*)&sf2[3] + 4);
                    
                    // Calculate butterfly values using FMA operations
                    float32x4_t b_0_low = vaddq_f32(sf0_low, sf2val_low);
                    float32x4_t b_0_high = vaddq_f32(sf0_high, sf2val_high);
                    float32x4_t b_2_low = vsubq_f32(sf0_low, sf2val_low);
                    float32x4_t b_2_high = vsubq_f32(sf0_high, sf2val_high);
                    float32x4_t b_1_low = vmulq_f32(sf1_low, c2);
                    float32x4_t b_1_high = vmulq_f32(sf1_high, c2);
                    float32x4_t b_3_low = vmulq_f32(sf3_low, c2);
                    float32x4_t b_3_high = vmulq_f32(sf3_high, c2);
                    
                    // Apply scaling and store with bit-reversal
                    vst1q_f32((float*)&x[lut[0]], vmulq_f32(vaddq_f32(b_0_low, b_1_low), mul));
                    vst1q_f32((float*)&x[lut[0]] + 4, vmulq_f32(vaddq_f32(b_0_high, b_1_high), mul));
                    vst1q_f32((float*)&x[lut[1]], vmulq_f32(vsubq_f32(b_0_low, b_1_low), mul));
                    vst1q_f32((float*)&x[lut[1]] + 4, vmulq_f32(vsubq_f32(b_0_high, b_1_high), mul));
                    vst1q_f32((float*)&x[lut[2]], vmulq_f32(vaddq_f32(b_2_low, b_3_low), mul));
                    vst1q_f32((float*)&x[lut[2]] + 4, vmulq_f32(vaddq_f32(b_2_high, b_3_high), mul));
                    vst1q_f32((float*)&x[lut[3]], vmulq_f32(vsubq_f32(b_2_low, b_3_low), mul));
                    vst1q_f32((float*)&x[lut[3]] + 4, vmulq_f32(vsubq_f32(b_2_high, b_3_high), mul));
                }
                
                // Process second 4 outputs with similar optimizations
                {
                    float32x4_t sf4_low = vld1q_f32((float*)&sf2[4]);
                    float32x4_t sf4_high = vld1q_f32((float*)&sf2[4] + 4);
                    float32x4_t sf5_low = vld1q_f32((float*)&sf2[5]);
                    float32x4_t sf5_high = vld1q_f32((float*)&sf2[5] + 4);
                    float32x4_t sf6_low = vld1q_f32((float*)&sf2[6]);
                    float32x4_t sf6_high = vld1q_f32((float*)&sf2[6] + 4);
                    float32x4_t sf7_low = vld1q_f32((float*)&sf2[7]);
                    float32x4_t sf7_high = vld1q_f32((float*)&sf2[7] + 4);
                    
                    float32x4_t b_0_low = vaddq_f32(sf4_low, sf6_low);
                    float32x4_t b_0_high = vaddq_f32(sf4_high, sf6_high);
                    float32x4_t b_2_low = vsubq_f32(sf4_low, sf6_low);
                    float32x4_t b_2_high = vsubq_f32(sf4_high, sf6_high);
                    float32x4_t b_1_low = vmulq_f32(sf5_low, c2);
                    float32x4_t b_1_high = vmulq_f32(sf5_high, c2);
                    float32x4_t b_3_low = vmulq_f32(sf7_low, c2);
                    float32x4_t b_3_high = vmulq_f32(sf7_high, c2);
                    
                    vst1q_f32((float*)&x[lut[4]], vmulq_f32(vaddq_f32(b_0_low, b_1_low), mul));
                    vst1q_f32((float*)&x[lut[4]] + 4, vmulq_f32(vaddq_f32(b_0_high, b_1_high), mul));
                    vst1q_f32((float*)&x[lut[5]], vmulq_f32(vsubq_f32(b_0_low, b_1_low), mul));
                    vst1q_f32((float*)&x[lut[5]] + 4, vmulq_f32(vsubq_f32(b_0_high, b_1_high), mul));
                    vst1q_f32((float*)&x[lut[6]], vmulq_f32(vaddq_f32(b_2_low, b_3_low), mul));
                    vst1q_f32((float*)&x[lut[6]] + 4, vmulq_f32(vaddq_f32(b_2_high, b_3_high), mul));
                    vst1q_f32((float*)&x[lut[7]], vmulq_f32(vsubq_f32(b_2_low, b_3_low), mul));
                    vst1q_f32((float*)&x[lut[7]] + 4, vmulq_f32(vsubq_f32(b_2_high, b_3_high), mul));
                }
            }
        }
        // Special cases for small IFFTs with optimized FMA
        else if (unlikely(_nbr_bits == 2)) {
            // 4-point IFFT optimized with vectorized operations
            const float32x4_t b_0_low = vaddq_f32(vld1q_f32((float*)&f[0]), vld1q_f32((float*)&f[2]));
            const float32x4_t b_0_high = vaddq_f32(vld1q_f32((float*)&f[0] + 4), vld1q_f32((float*)&f[2] + 4));
            const float32x4_t b_2_low = vsubq_f32(vld1q_f32((float*)&f[0]), vld1q_f32((float*)&f[2]));
            const float32x4_t b_2_high = vsubq_f32(vld1q_f32((float*)&f[0] + 4), vld1q_f32((float*)&f[2] + 4));
            
            const float32x4_t f1_c2_low = vmulq_f32(vld1q_f32((float*)&f[1]), c2);
            const float32x4_t f1_c2_high = vmulq_f32(vld1q_f32((float*)&f[1] + 4), c2);
            const float32x4_t f3_c2_low = vmulq_f32(vld1q_f32((float*)&f[3]), c2);
            const float32x4_t f3_c2_high = vmulq_f32(vld1q_f32((float*)&f[3] + 4), c2);
            
            vst1q_f32((float*)&x[0], vmulq_f32(vaddq_f32(b_0_low, f1_c2_low), mul));
            vst1q_f32((float*)&x[0] + 4, vmulq_f32(vaddq_f32(b_0_high, f1_c2_high), mul));
            vst1q_f32((float*)&x[2], vmulq_f32(vsubq_f32(b_0_low, f1_c2_low), mul));
            vst1q_f32((float*)&x[2] + 4, vmulq_f32(vsubq_f32(b_0_high, f1_c2_high), mul));
            vst1q_f32((float*)&x[1], vmulq_f32(vaddq_f32(b_2_low, f3_c2_low), mul));
            vst1q_f32((float*)&x[1] + 4, vmulq_f32(vaddq_f32(b_2_high, f3_c2_high), mul));
            vst1q_f32((float*)&x[3], vmulq_f32(vsubq_f32(b_2_low, f3_c2_low), mul));
            vst1q_f32((float*)&x[3] + 4, vmulq_f32(vsubq_f32(b_2_high, f3_c2_high), mul));
        }
        else if (unlikely(_nbr_bits == 1)) {
            // 2-point IFFT
            vst1q_f32((float*)&x[0], vmulq_f32(vaddq_f32(vld1q_f32((float*)&f[0]), vld1q_f32((float*)&f[1])), mul));
            vst1q_f32((float*)&x[0] + 4, vmulq_f32(vaddq_f32(vld1q_f32((float*)&f[0] + 4), vld1q_f32((float*)&f[1] + 4)), mul));
            vst1q_f32((float*)&x[1], vmulq_f32(vsubq_f32(vld1q_f32((float*)&f[0]), vld1q_f32((float*)&f[1])), mul));
            vst1q_f32((float*)&x[1] + 4, vmulq_f32(vsubq_f32(vld1q_f32((float*)&f[0] + 4), vld1q_f32((float*)&f[1] + 4)), mul));
        }
        else {
            // 1-point IFFT
            vst1q_f32(&x[0], vmulq_f32(vld1q_f32(&f[0]), mul));
            vst1q_f32(&x[0] + 4, vmulq_f32(vld1q_f32(&f[0] + 4), mul));
        }
        // for (int i = _N2 + 1; i < _N; i++) { f[i] = -f[i]; }
    }
    
    void do_ifft_neon_d8(simd_double8 *_Nonnull f, simd_double8 *_Nonnull x, bool do_scale = false)
    {
        // Initialize constants
        const float64x2_t c2 = vdupq_n_f64(2.0);
        
       // for (int i = _N2 + 1; i < _N; i++) { f[i] = -f[i]; }
        
        // Initialize scaling factor
        float64x2_t mul = vdupq_n_f64(1.0);
        if (unlikely(do_scale)) {
            mul = vdivq_f64(mul, vdupq_n_f64((double)_N));
        }
        
        if (likely(_nbr_bits > 2)) {
            simd_double8 *sf = (simd_double8*)f;
            simd_double8 *df;
            simd_double8 *df_temp;
            
            if (_nbr_bits & 1) {
                df = buffer_ptr;
                df_temp = x;
            } else {
                df = x;
                df_temp = buffer_ptr;
            }
            
            // First pass optimization with prefetching
            for (auto pass = _nbr_bits - 1; pass >= 3; --pass) {
                auto nbr_coef = 1 << pass;
                auto h_nbr_coef = nbr_coef >> 1;
                auto d_nbr_coef = nbr_coef << 1;
                
                for (auto i = 0; i < _N; i += d_nbr_coef) {
                    auto sfr = &sf[i];
                    auto sfi = &sfr[nbr_coef];
                    auto df1r = &df[i];
                    auto df2r = &df1r[nbr_coef];
                    
                    // Prefetch next block
                    if (likely(i + d_nbr_coef < _N)) {
                        __builtin_prefetch(&sf[i + d_nbr_coef], 0, 3);
                        __builtin_prefetch(&sf[i + d_nbr_coef + nbr_coef], 0, 3);
                    }
                    
                    // Optimized extreme coefficient processing
                    float64x2_t sfr_0_low = vld1q_f64(&sfr[0]);
                    float64x2_t sfr_0_high = vld1q_f64(&sfr[0].f[2]);
                    float64x2_t sfr_nbr_coef_low = vld1q_f64(&sfr[nbr_coef]);
                    float64x2_t sfr_nbr_coef_high = vld1q_f64(&sfr[nbr_coef].f[2]);
                    
                    // Process and store immediately
                    vst1q_f64(&df1r[0], vaddq_f64(sfr_0_low, sfr_nbr_coef_low));
                    vst1q_f64(&df1r[0].f[2], vaddq_f64(sfr_0_high, sfr_nbr_coef_high));
                    vst1q_f64(&df2r[0], vsubq_f64(sfr_0_low, sfr_nbr_coef_low));
                    vst1q_f64(&df2r[0].f[2], vsubq_f64(sfr_0_high, sfr_nbr_coef_high));
                    
                    // Load and process h_nbr_coef values with c2 multiplication
                    float64x2_t sfr_h_nbr_coef_low = vld1q_f64(&sfr[h_nbr_coef]);
                    float64x2_t sfr_h_nbr_coef_high = vld1q_f64(&sfr[h_nbr_coef].f[2]);
                    float64x2_t sfi_h_nbr_coef_low = vld1q_f64(&sfi[h_nbr_coef]);
                    float64x2_t sfi_h_nbr_coef_high = vld1q_f64(&sfi[h_nbr_coef].f[2]);
                    
                    vst1q_f64(&df1r[h_nbr_coef], vmulq_f64(sfr_h_nbr_coef_low, c2));
                    vst1q_f64(&df1r[h_nbr_coef].f[2], vmulq_f64(sfr_h_nbr_coef_high, c2));
                    vst1q_f64(&df2r[h_nbr_coef], vmulq_f64(sfi_h_nbr_coef_low, c2));
                    vst1q_f64(&df2r[h_nbr_coef].f[2], vmulq_f64(sfi_h_nbr_coef_high, c2));
                    
                    // Process conjugate complex numbers
                    auto df1i = &df1r[h_nbr_coef];
                    auto df2i = &df1i[nbr_coef];
                    
                    // Twiddle factor preloading
                    double c_next, s_next;
                    if (h_nbr_coef > 1) {
                        _twiddle_cache->get_twiddle(pass, 1, c_next, s_next);
                    }
                    
                    for (int j = 1; j < h_nbr_coef; ++j) {
                        // Use preloaded twiddle factors
                        double c = c_next;
                        double s = s_next;
                        
                        // Prefetch for next iteration
                        if (likely(j + 1 < h_nbr_coef)) {
                            __builtin_prefetch(&sfr[j + 1], 0, 3);
                            __builtin_prefetch(&sfi[-(j + 1)], 0, 3);
                            __builtin_prefetch(&sfi[j + 1], 0, 3);
                            __builtin_prefetch(&sfi[nbr_coef - (j + 1)], 0, 3);
                            _twiddle_cache->get_twiddle(pass, j + 1, c_next, s_next);
                        }
                        
                        // Create vectorized twiddle factors for doubles
                        float64x1_t cos_val = vdup_n_f64(c);
                        float64x1_t sin_val = vdup_n_f64(s);
                        
                        // Load values with efficient memory access
                        float64x2_t sfr_j_low = vld1q_f64(&sfr[j]);
                        float64x2_t sfr_j_high = vld1q_f64(&sfr[j].f[2]);
                        float64x2_t sfi_neg_j_low = vld1q_f64(&sfi[-j]);
                        float64x2_t sfi_neg_j_high = vld1q_f64(&sfi[-j].f[2]);
                        float64x2_t sfi_j_low = vld1q_f64(&sfi[j]);
                        float64x2_t sfi_j_high = vld1q_f64(&sfi[j].f[2]);
                        float64x2_t sfi_nbr_j_low = vld1q_f64(&sfi[nbr_coef - j]);
                        float64x2_t sfi_nbr_j_high = vld1q_f64(&sfi[nbr_coef - j].f[2]);
                        
                        // Compute df1r and df1i values
                        vst1q_f64(&df1r[j], vaddq_f64(sfr_j_low, sfi_neg_j_low));
                        vst1q_f64(&df1r[j].f[2], vaddq_f64(sfr_j_high, sfi_neg_j_high));
                        vst1q_f64(&df1i[j], vsubq_f64(sfi_j_low, sfi_nbr_j_low));
                        vst1q_f64(&df1i[j].f[2], vsubq_f64(sfi_j_high, sfi_nbr_j_high));
                        
                        // Calculate vr and vi
                        float64x2_t vr_low = vsubq_f64(sfr_j_low, sfi_neg_j_low);
                        float64x2_t vr_high = vsubq_f64(sfr_j_high, sfi_neg_j_high);
                        float64x2_t vi_low = vaddq_f64(sfi_j_low, sfi_nbr_j_low);
                        float64x2_t vi_high = vaddq_f64(sfi_j_high, sfi_nbr_j_high);
                        
                        // Compute with optimized FMA operations for doubles
                        float64x2_t df2r_j_low = vfmaq_lane_f64(vmulq_lane_f64(vr_low, cos_val, 0),
                                                                vi_low, sin_val, 0);
                        float64x2_t df2r_j_high = vfmaq_lane_f64(vmulq_lane_f64(vr_high, cos_val, 0),
                                                                 vi_high, sin_val, 0);
                        
                        float64x2_t df2i_j_low = vfmsq_lane_f64(vmulq_lane_f64(vi_low, cos_val, 0),
                                                                vr_low, sin_val, 0);
                        float64x2_t df2i_j_high = vfmsq_lane_f64(vmulq_lane_f64(vi_high, cos_val, 0),
                                                                 vr_high, sin_val, 0);
                        
                        // Store with optimized memory access
                        vst1q_f64(&df2r[j], df2r_j_low);
                        vst1q_f64(&df2r[j].f[2], df2r_j_high);
                        vst1q_f64(&df2i[j], df2i_j_low);
                        vst1q_f64(&df2i[j].f[2], df2i_j_high);
                    }
                }
                
                // Prepare for next pass
                if (pass < _nbr_bits - 1) {
                    auto tmp = df;
                    df = sf;
                    sf = tmp;
                } else {
                    sf = df;
                    df = df_temp;
                }
            }
            
            // Antepenultimate pass with optimized SQ2_2 calculations
            const float64x1_t sq2_2 = vdup_n_f64(SQ2_2);
            
            for (auto i = 0; i < _N; i += 8) {
                auto df2 = &df[i];
                auto sf2 = &sf[i];
                
                // Prefetch next block
                if (likely(i + 8 < _N)) {
                    __builtin_prefetch(&sf[i + 8], 0, 3);
                }
                
                // Load data with interleaved memory access
                float64x2_t f0_low = vld1q_f64(&sf2[0]);
                float64x2_t f0_high = vld1q_f64(&sf2[0].f[2]);
                float64x2_t f4_low = vld1q_f64(&sf2[4]);
                float64x2_t f4_high = vld1q_f64(&sf2[4].f[2]);
                
                // Sum and difference computation - store immediately to free registers
                float64x2_t sum04_low = vaddq_f64(f0_low, f4_low);
                float64x2_t sum04_high = vaddq_f64(f0_high, f4_high);
                float64x2_t diff04_low = vsubq_f64(f0_low, f4_low);
                float64x2_t diff04_high = vsubq_f64(f0_high, f4_high);
                
                vst1q_f64(&df2[0], sum04_low);
                vst1q_f64(&df2[0].f[2], sum04_high);
                vst1q_f64(&df2[4], diff04_low);
                vst1q_f64(&df2[4].f[2], diff04_high);
                
                // Load more data
                float64x2_t f2_low = vld1q_f64(&sf2[2]);
                float64x2_t f2_high = vld1q_f64(&sf2[2].f[2]);
                float64x2_t f6_low = vld1q_f64(&sf2[6]);
                float64x2_t f6_high = vld1q_f64(&sf2[6].f[2]);
                float64x2_t f1_low = vld1q_f64(&sf2[1]);
                float64x2_t f1_high = vld1q_f64(&sf2[1].f[2]);
                float64x2_t f3_low = vld1q_f64(&sf2[3]);
                float64x2_t f3_high = vld1q_f64(&sf2[3].f[2]);
                
                // Compute c2 multiplications and store
                vst1q_f64(&df2[2], vmulq_f64(f2_low, c2));
                vst1q_f64(&df2[2].f[2], vmulq_f64(f2_high, c2));
                vst1q_f64(&df2[6], vmulq_f64(f6_low, c2));
                vst1q_f64(&df2[6].f[2], vmulq_f64(f6_high, c2));
                
                // Load remaining data
                float64x2_t f5_low = vld1q_f64(&sf2[5]);
                float64x2_t f5_high = vld1q_f64(&sf2[5].f[2]);
                float64x2_t f7_low = vld1q_f64(&sf2[7]);
                float64x2_t f7_high = vld1q_f64(&sf2[7].f[2]);
                
                // Process simple additions and store
                vst1q_f64(&df2[1], vaddq_f64(f1_low, f3_low));
                vst1q_f64(&df2[1].f[2], vaddq_f64(f1_high, f3_high));
                vst1q_f64(&df2[3], vsubq_f64(f5_low, f7_low));
                vst1q_f64(&df2[3].f[2], vsubq_f64(f5_high, f7_high));
                
                // Compute vr and vi for SQ2_2 calculations
                float64x2_t vr_low = vsubq_f64(f1_low, f3_low);
                float64x2_t vr_high = vsubq_f64(f1_high, f3_high);
                float64x2_t vi_low = vaddq_f64(f5_low, f7_low);
                float64x2_t vi_high = vaddq_f64(f5_high, f7_high);
                
                // Optimized SQ2_2 multiplication with FMA
                vst1q_f64(&df2[5], vmulq_lane_f64(vaddq_f64(vr_low, vi_low), sq2_2, 0));
                vst1q_f64(&df2[5].f[2], vmulq_lane_f64(vaddq_f64(vr_high, vi_high), sq2_2, 0));
                vst1q_f64(&df2[7], vmulq_lane_f64(vsubq_f64(vi_low, vr_low), sq2_2, 0));
                vst1q_f64(&df2[7].f[2], vmulq_lane_f64(vsubq_f64(vi_high, vr_high), sq2_2, 0));
            }
            
            // Penultimate and last pass with optimized bit reversal
            auto lut_ptr = _bit_rev_lut->get_ptr();
            
            for (auto i = 0; i < _N; i += 8) {
                auto lut = lut_ptr + i;
                auto sf2 = &df[i];
                
                // Prefetch output locations for reduced store latency
                if (likely(i + 8 < _N)) {
                    __builtin_prefetch(&x[lut[8]], 1, 0);
                    __builtin_prefetch(&x[lut[9]], 1, 0);
                }
                
                // Process first 4 outputs with optimized butterfly
                {
                    float64x2_t sf0_low = vld1q_f64(&sf2[0]);
                    float64x2_t sf0_high = vld1q_f64(&sf2[0].f[2]);
                    float64x2_t sf1_low = vld1q_f64(&sf2[1]);
                    float64x2_t sf1_high = vld1q_f64(&sf2[1].f[2]);
                    float64x2_t sf2val_low = vld1q_f64(&sf2[2]);
                    float64x2_t sf2val_high = vld1q_f64(&sf2[2].f[2]);
                    float64x2_t sf3_low = vld1q_f64(&sf2[3]);
                    float64x2_t sf3_high = vld1q_f64(&sf2[3].f[2]);
                    
                    // Calculate butterfly values with SIMD
                    float64x2_t b_0_low = vaddq_f64(sf0_low, sf2val_low);
                    float64x2_t b_0_high = vaddq_f64(sf0_high, sf2val_high);
                    float64x2_t b_2_low = vsubq_f64(sf0_low, sf2val_low);
                    float64x2_t b_2_high = vsubq_f64(sf0_high, sf2val_high);
                    float64x2_t b_1_low = vmulq_f64(sf1_low, c2);
                    float64x2_t b_1_high = vmulq_f64(sf1_high, c2);
                    float64x2_t b_3_low = vmulq_f64(sf3_low, c2);
                    float64x2_t b_3_high = vmulq_f64(sf3_high, c2);
                    
                    // Apply scaling and store with bit-reversal
                    vst1q_f64(&x[lut[0]], vmulq_f64(vaddq_f64(b_0_low, b_1_low), mul));
                    vst1q_f64(&x[lut[0]].f[2], vmulq_f64(vaddq_f64(b_0_high, b_1_high), mul));
                    vst1q_f64(&x[lut[1]], vmulq_f64(vsubq_f64(b_0_low, b_1_low), mul));
                    vst1q_f64(&x[lut[1]].f[2], vmulq_f64(vsubq_f64(b_0_high, b_1_high), mul));
                    vst1q_f64(&x[lut[2]], vmulq_f64(vaddq_f64(b_2_low, b_3_low), mul));
                    vst1q_f64(&x[lut[2]].f[2], vmulq_f64(vaddq_f64(b_2_high, b_3_high), mul));
                    vst1q_f64(&x[lut[3]], vmulq_f64(vsubq_f64(b_2_low, b_3_low), mul));
                    vst1q_f64(&x[lut[3]].f[2], vmulq_f64(vsubq_f64(b_2_high, b_3_high), mul));
                }
                
                // Process second 4 outputs with similar optimization
                {
                    float64x2_t sf4_low = vld1q_f64(&sf2[4]);
                    float64x2_t sf4_high = vld1q_f64(&sf2[4].f[2]);
                    float64x2_t sf5_low = vld1q_f64(&sf2[5]);
                    float64x2_t sf5_high = vld1q_f64(&sf2[5].f[2]);
                    float64x2_t sf6_low = vld1q_f64(&sf2[6]);
                    float64x2_t sf6_high = vld1q_f64(&sf2[6].f[2]);
                    float64x2_t sf7_low = vld1q_f64(&sf2[7]);
                    float64x2_t sf7_high = vld1q_f64(&sf2[7].f[2]);
                    
                    float64x2_t b_0_low = vaddq_f64(sf4_low, sf6_low);
                    float64x2_t b_0_high = vaddq_f64(sf4_high, sf6_high);
                    float64x2_t b_2_low = vsubq_f64(sf4_low, sf6_low);
                    float64x2_t b_2_high = vsubq_f64(sf4_high, sf6_high);
                    float64x2_t b_1_low = vmulq_f64(sf5_low, c2);
                    float64x2_t b_1_high = vmulq_f64(sf5_high, c2);
                    float64x2_t b_3_low = vmulq_f64(sf7_low, c2);
                    float64x2_t b_3_high = vmulq_f64(sf7_high, c2);
                    
                    vst1q_f64(&x[lut[4]], vmulq_f64(vaddq_f64(b_0_low, b_1_low), mul));
                    vst1q_f64(&x[lut[4]].f[2], vmulq_f64(vaddq_f64(b_0_high, b_1_high), mul));
                    vst1q_f64(&x[lut[5]], vmulq_f64(vsubq_f64(b_0_low, b_1_low), mul));
                    vst1q_f64(&x[lut[5]].f[2], vmulq_f64(vsubq_f64(b_0_high, b_1_high), mul));
                    vst1q_f64(&x[lut[6]], vmulq_f64(vaddq_f64(b_2_low, b_3_low), mul));
                    vst1q_f64(&x[lut[6]].f[2], vmulq_f64(vaddq_f64(b_2_high, b_3_high), mul));
                    vst1q_f64(&x[lut[7]], vmulq_f64(vsubq_f64(b_2_low, b_3_low), mul));
                    vst1q_f64(&x[lut[7]].f[2], vmulq_f64(vsubq_f64(b_2_high, b_3_high), mul));
                }
            }
        }
        // Special cases for small IFFTs optimized with vectorized operations
        else if (unlikely(_nbr_bits == 2)) {
            // 4-point IFFT
            const float64x2_t b_0_low = vaddq_f64(vld1q_f64(&f[0]), vld1q_f64(&f[2]));
            const float64x2_t b_0_high = vaddq_f64(vld1q_f64(&f[0].f[2]), vld1q_f64(&f[2].f[2]));
            const float64x2_t b_2_low = vsubq_f64(vld1q_f64(&f[0]), vld1q_f64(&f[2]));
            const float64x2_t b_2_high = vsubq_f64(vld1q_f64(&f[0].f[2]), vld1q_f64(&f[2].f[2]));
            
            const float64x2_t f1_c2_low = vmulq_f64(vld1q_f64(&f[1]), c2);
            const float64x2_t f1_c2_high = vmulq_f64(vld1q_f64(&f[1].f[2]), c2);
            const float64x2_t f3_c2_low = vmulq_f64(vld1q_f64(&f[3]), c2);
            const float64x2_t f3_c2_high = vmulq_f64(vld1q_f64(&f[3].f[2]), c2);
            
            vst1q_f64(&x[0], vmulq_f64(vaddq_f64(b_0_low, f1_c2_low), mul));
            vst1q_f64(&x[0].f[2], vmulq_f64(vaddq_f64(b_0_high, f1_c2_high), mul));
            vst1q_f64(&x[2], vmulq_f64(vsubq_f64(b_0_low, f1_c2_low), mul));
            vst1q_f64(&x[2].f[2], vmulq_f64(vsubq_f64(b_0_high, f1_c2_high), mul));
            vst1q_f64(&x[1], vmulq_f64(vaddq_f64(b_2_low, f3_c2_low), mul));
            vst1q_f64(&x[1].f[2], vmulq_f64(vaddq_f64(b_2_high, f3_c2_high), mul));
            vst1q_f64(&x[3], vmulq_f64(vsubq_f64(b_2_low, f3_c2_low), mul));
            vst1q_f64(&x[3].f[2], vmulq_f64(vsubq_f64(b_2_high, f3_c2_high), mul));
        }
        else if (unlikely(_nbr_bits == 1)) {
            // 2-point IFFT optimized with vectorized add/sub
            vst1q_f64(&x[0], vmulq_f64(vaddq_f64(vld1q_f64(&f[0]), vld1q_f64(&f[1])), mul));
            vst1q_f64(&x[0].f[2], vmulq_f64(vaddq_f64(vld1q_f64(&f[0].f[2]), vld1q_f64(&f[1].f[2])), mul));
            vst1q_f64(&x[1], vmulq_f64(vsubq_f64(vld1q_f64(&f[0]), vld1q_f64(&f[1])), mul));
            vst1q_f64(&x[1].f[2], vmulq_f64(vsubq_f64(vld1q_f64(&f[0].f[2]), vld1q_f64(&f[1].f[2])), mul));
        }
        else {
            // 1-point IFFT - simple multiplication with scaling
            vst1q_f64(&x[0], vmulq_f64(vld1q_f64(&f[0]), mul));
            vst1q_f64(&x[0].f[2], vmulq_f64(vld1q_f64(&f[0].f[2]), mul));
        }
        // for (int i = _N2 + 1; i < _N; i++) { f[i] = -f[i]; }
    }
#else // NEW_NEON_OPT
    
    void do_fft_neon_d8(const simd_double8 *x, simd_double8 *f)
    {
        if (_nbr_bits > 2) {
            simd_double8 *sf, *df;
            
            if (_nbr_bits & 1) {
                df = buffer_ptr;
                sf = f;
            } else {
                df = f;
                sf = buffer_ptr;
            }
            
            // First stage: bit-reversal and initial butterfly computation
            auto bit_rev_lut_ptr = _bit_rev_lut->get_ptr();
            
            for (int i = 0; i < _N; i += 4) {
                auto df2 = &df[i];
                auto lut = &bit_rev_lut_ptr[i];
                float64x2x4_t x0 = vld4q_f64((double*) &x[lut[0]]);
                float64x2x4_t x1 = vld4q_f64((double*) &x[lut[1]]);
                float64x2x4_t x2 = vld4q_f64((double*) &x[lut[2]]);
                float64x2x4_t x3 = vld4q_f64((double*) &x[lut[3]]);
                
                // Calculate the sums and differences
                float64x2x4_t sum_0 = vaddq_f64_4(x0, x1); // x0 + x1
                float64x2x4_t sum_2 = vaddq_f64_4(x2, x3); // x2 + x3
                
                float64x2x4_t diff_0 = vsubq_f64_4(x0, x1); // x0 - x1
                float64x2x4_t diff_2 = vsubq_f64_4(x2, x3); // x2 - x3
                
                vst4q_f64((double*)&df2[0], vaddq_f64_4(sum_0, sum_2)); // Total sum
                vst4q_f64((double*)&df2[1], diff_0); // x0 - x1
                vst4q_f64((double*)&df2[2], vsubq_f64_4(sum_0, sum_2)); // x0 + x1 - (x2 + x3)
                vst4q_f64((double*)&df2[3], diff_2); // x2 - x3
            }
            
            // Third pass
            float64x2x4_t _SQ2_2 = vdupq_f64_4(SQ2_2);
            
            for (auto i = 0; i < _N; i += 8) {
                auto sf2 = &sf[i];
                auto df2 = &df[i];
                
                float64x2x4_t   f0 = vld4q_f64((double*)&df2[0]), f1 = vld4q_f64((double*)&df2[1]),
                f2 = vld4q_f64((double*)&df2[2]), f3 = vld4q_f64((double*)&df2[3]),
                f4 = vld4q_f64((double*)&df2[4]), f5 = vld4q_f64((double*)&df2[5]),
                f6 = vld4q_f64((double*)&df2[6]), f7 = vld4q_f64((double*)&df2[7]);
                
                vst4q_f64((double*)&sf2[0], vaddq_f64_4(f0, f4));
                vst4q_f64((double*)&sf2[4], vsubq_f64_4(f0, f4));
                vst4q_f64((double*)&sf2[2], f2);
                vst4q_f64((double*)&sf2[6], f6);
                
                float64x2x4_t v1 = vsubq_f64_4(f5, f7);
                v1 = vmulq_f64_4(v1, _SQ2_2);
                vst4q_f64((double*)&sf2[1], vaddq_f64_4(f1, v1));
                vst4q_f64((double*)&sf2[3], vsubq_f64_4(f1, v1));
                
                float64x2x4_t v2 = vaddq_f64_4(f5, f7);
                v2 = vmulq_f64_4(v2, _SQ2_2);
                vst4q_f64((double*)&sf2[5], vaddq_f64_4(v2, f3));
                vst4q_f64((double*)&sf2[7], vsubq_f64_4(v2, f3));
            }
            
            for (auto pass = 3; pass < _nbr_bits; ++pass) {
                auto nbr_coef = 1 << pass;
                auto h_nbr_coef = nbr_coef >> 1;
                auto d_nbr_coef = nbr_coef << 1;
                
                const double *cos_ptr = _trigo_lut.get_ptr(pass);
                for (auto i = 0; i < _N; i += d_nbr_coef) {
                    simd_double8 * const sf1r = sf + i;
                    simd_double8 * const sf2r = sf1r + nbr_coef;
                    simd_double8 * const dfr = df + i;
                    simd_double8 * const dfi = dfr + nbr_coef;
                    
                    float64x2x4_t sf1r0_0 = vld4q_f64((double*)&sf1r[0]);
                    float64x2x4_t sf2r0_0 = vld4q_f64((double*)&sf2r[0]);
                    
                    dfr[0] = sf1r[0] + sf2r[0];
                    dfi[0] = sf1r[0] - sf2r[0]; // dfr[nbr_coef] =
                    dfr[h_nbr_coef] = sf1r[h_nbr_coef];
                    dfi[h_nbr_coef] = sf2r[h_nbr_coef];
                    
                    // Extreme coefficients are always real
                    vst4q_f64((double*)&dfr[0], vaddq_f64_4(sf1r0_0, sf2r0_0));
                    vst4q_f64((double*)&dfi[0], vsubq_f64_4(sf1r0_0, sf2r0_0));
                    
                    dfr[h_nbr_coef] = sf1r[h_nbr_coef];
                    dfi[h_nbr_coef] = sf2r[h_nbr_coef];
                    
                    // Others are conjugate complex numbers
                    const simd_double8 * const sf1i = &sf1r[h_nbr_coef];
                    const simd_double8 * const sf2i = &sf1i[nbr_coef];
                    
                    for (int j = 1; j < h_nbr_coef; ++j)
                    {
                        // Load cosine and sine values into NEON registers
                        float64x2x4_t c = vdupq_f64_4(cos_ptr[j]); // Load the same value in both lanes
                        float64x2x4_t s = vdupq_f64_4(cos_ptr[h_nbr_coef-j]); // Same for sine
                        
                        // Calculate v using NEON operations
                        float64x2x4_t sf2r0_j = vld4q_f64((double*) &sf2r[j]);
                        float64x2x4_t sf2i0_j = vld4q_f64((double*) &sf2i[j]);
                        
                        // v = sf2r[j] * c - sf2i[j] * s
                        float64x2x4_t v_0 = vmlaq_f64_4(vnegq_f64_4(vmulq_f64_4(sf2i0_j, s)), sf2r0_j, c);
                        
                        float64x2x4_t sf1r0_j = vld4q_f64((double*) &sf1r[j]);
                        
                        vst4q_f64((double*) &dfr[ j], vaddq_f64_4(sf1r0_j, v_0));
                        vst4q_f64((double*) &dfi[-j], vsubq_f64_4(sf1r0_j, v_0)); // dfi[nbr_coef - j]
                        
                        float64x2x4_t sf1i0_j = vld4q_f64((double*) &sf1i[j]);
                        
                        // v = sf2r[j] * s + sf2i[j] * c
                        v_0 = vmlaq_f64_4(vmulq_f64_4(sf2i0_j, c), sf2r0_j, s);
                        
                        vst4q_f64((double*) &dfi[j], vaddq_f64_4(v_0, sf1i0_j));
                        vst4q_f64((double*) &dfi[nbr_coef-j], vsubq_f64_4(v_0, sf1i0_j));
                    }
                }
                auto tmp = df;
                df = sf;
                sf = tmp;
            }
        }
        
        // -- Special cases --
        // 4-point FFT
        else if (_nbr_bits == 2) {
            f[1] = x[0] - x[2];
            f[3] = x[1] - x[3];
            
            const simd_double8 b_0 = x[0] + x[2];
            const simd_double8 b_2 = x[1] + x[3];
            
            f[0] = b_0 + b_2;
            f[2] = b_0 - b_2;
        }
        // 2-point FFT
        else if (_nbr_bits == 1) {
            f[0] = x[0] + x[1];
            f[1] = x[0] - x[1];
        }
        // 1-point FFT
        else {
            f[0] = x[0];
        }
    }
    
    
    void do_fft_neon_f8(const simd_float8 *x, simd_float8 *f)
    {
        if (_nbr_bits > 2) {
            simd_float8 *sf, *df;
            
            if (_nbr_bits & 1) {
                df = buffer_ptr;
                sf = f;
            } else {
                df = f;
                sf = buffer_ptr;
            }
            
            // First stage: bit-reversal and initial butterfly computation
            auto bit_rev_lut_ptr = _bit_rev_lut->get_ptr();
            
            for (int i = 0; i < _N; i += 4) {
                auto df2 = &df[i];
                auto lut = &bit_rev_lut_ptr[i];
                float32x4x2_t x0 = vld2q_f32((float*) &x[lut[0]]);
                float32x4x2_t x1 = vld2q_f32((float*) &x[lut[1]]);
                float32x4x2_t x2 = vld2q_f32((float*) &x[lut[2]]);
                float32x4x2_t x3 = vld2q_f32((float*) &x[lut[3]]);
                
                // Calculate the sums and differences
                float32x4x2_t sum_0 = vaddq_f32_4(x0, x1); // x0 + x1
                float32x4x2_t sum_2 = vaddq_f32_4(x2, x3); // x2 + x3
                
                float32x4x2_t diff_0 = vsubq_f32_4(x0, x1); // x0 - x1
                float32x4x2_t diff_2 = vsubq_f32_4(x2, x3); // x2 - x3
                
                vst2q_f32((float*)&df2[0], vaddq_f32_4(sum_0, sum_2)); // Total sum
                vst2q_f32((float*)&df2[1], diff_0); // x0 - x1
                vst2q_f32((float*)&df2[2], vsubq_f32_4(sum_0, sum_2)); // x0 + x1 - (x2 + x3)
                vst2q_f32((float*)&df2[3], diff_2); // x2 - x3
            }
            
            // Third pass
            float32x4x2_t _SQ2_2 = vdupq_f32_4(SQ2_2);
            
            for (auto i = 0; i < _N; i += 8) {
                auto sf2 = &sf[i];
                auto df2 = &df[i];
                
                float32x4x2_t   f0 = vld2q_f32((float*)&df2[0]), f1 = vld2q_f32((float*)&df2[1]),
                f2 = vld2q_f32((float*)&df2[2]), f3 = vld2q_f32((float*)&df2[3]),
                f4 = vld2q_f32((float*)&df2[4]), f5 = vld2q_f32((float*)&df2[5]),
                f6 = vld2q_f32((float*)&df2[6]), f7 = vld2q_f32((float*)&df2[7]);
                
                vst2q_f32((float*)&sf2[0], vaddq_f32_4(f0, f4));
                vst2q_f32((float*)&sf2[4], vsubq_f32_4(f0, f4));
                vst2q_f32((float*)&sf2[2], f2);
                vst2q_f32((float*)&sf2[6], f6);
                
                float32x4x2_t v1 = vsubq_f32_4(f5, f7);
                v1 = vmulq_f32_4(v1, _SQ2_2);
                vst2q_f32((float*)&sf2[1], vaddq_f32_4(f1, v1));
                vst2q_f32((float*)&sf2[3], vsubq_f32_4(f1, v1));
                
                float32x4x2_t v2 = vaddq_f32_4(f5, f7);
                v2 = vmulq_f32_4(v2, _SQ2_2);
                vst2q_f32((float*)&sf2[5], vaddq_f32_4(v2, f3));
                vst2q_f32((float*)&sf2[7], vsubq_f32_4(v2, f3));
            }
            
            for (auto pass = 3; pass < _nbr_bits; ++pass) {
                auto nbr_coef = 1 << pass;
                auto h_nbr_coef = nbr_coef >> 1;
                auto d_nbr_coef = nbr_coef << 1;
                
                const auto cos_ptr = _trigo_lut.get_ptr(pass);
                for (auto i = 0; i < _N; i += d_nbr_coef) {
                    simd_float8 * const sf1r = sf + i;
                    simd_float8 * const sf2r = sf1r + nbr_coef;
                    simd_float8 * const dfr = df + i;
                    simd_float8 * const dfi = dfr + nbr_coef;
                    
                    float32x4x2_t sf1r0_0 = vld2q_f32((float*)&sf1r[0]);
                    float32x4x2_t sf2r0_0 = vld2q_f32((float*)&sf2r[0]);
                    
                    dfr[0] = sf1r[0] + sf2r[0];
                    dfi[0] = sf1r[0] - sf2r[0]; // dfr[nbr_coef] =
                    dfr[h_nbr_coef] = sf1r[h_nbr_coef];
                    dfi[h_nbr_coef] = sf2r[h_nbr_coef];
                    
                    // Extreme coefficients are always real
                    vst2q_f32((float*)&dfr[0], vaddq_f32_4(sf1r0_0, sf2r0_0));
                    vst2q_f32((float*)&dfi[0], vsubq_f32_4(sf1r0_0, sf2r0_0));
                    
                    dfr[h_nbr_coef] = sf1r[h_nbr_coef];
                    dfi[h_nbr_coef] = sf2r[h_nbr_coef];
                    
                    // Others are conjugate complex numbers
                    const simd_float8 * const sf1i = &sf1r[h_nbr_coef];
                    const simd_float8 * const sf2i = &sf1i[nbr_coef];
                    
                    for (int j = 1; j < h_nbr_coef; ++j)
                    {
                        // Load cosine and sine values into NEON registers
                        float32x4x2_t c = vdupq_f32_4(cos_ptr[j]); // Load the same value in both lanes
                        float32x4x2_t s = vdupq_f32_4(cos_ptr[h_nbr_coef-j]); // Same for sine
                        
                        // Calculate v using NEON operations
                        float32x4x2_t sf2r0_j = vld2q_f32((float*) &sf2r[j]);
                        float32x4x2_t sf2i0_j = vld2q_f32((float*) &sf2i[j]);
                        
                        // v = sf2r[j] * c - sf2i[j] * s
                        float32x4x2_t v_0 = vmlaq_f32_4(vnegq_f32_4(vmulq_f32_4(sf2i0_j, s)), sf2r0_j, c);
                        
                        float32x4x2_t sf1r0_j = vld2q_f32((float*) &sf1r[j]);
                        
                        vst2q_f32((float*) &dfr[ j], vaddq_f32_4(sf1r0_j, v_0));
                        vst2q_f32((float*) &dfi[-j], vsubq_f32_4(sf1r0_j, v_0)); // dfi[nbr_coef - j]
                        
                        float32x4x2_t sf1i0_j = vld2q_f32((float*) &sf1i[j]);
                        
                        // v = sf2r[j] * s + sf2i[j] * c
                        v_0 = vmlaq_f32_4(vmulq_f32_4(sf2i0_j, c), sf2r0_j, s);
                        
                        vst2q_f32((float*) &dfi[j], vaddq_f32_4(v_0, sf1i0_j));
                        vst2q_f32((float*) &dfi[nbr_coef-j], vsubq_f32_4(v_0, sf1i0_j));
                    }
                }
                auto tmp = df;
                df = sf;
                sf = tmp;
            }
        }
        
        // -- Special cases --
        // 4-point FFT
        else if (_nbr_bits == 2) {
            f[1] = x[0] - x[2];
            f[3] = x[1] - x[3];
            
            const simd_float8 b_0 = x[0] + x[2];
            const simd_float8 b_2 = x[1] + x[3];
            
            f[0] = b_0 + b_2;
            f[2] = b_0 - b_2;
        }
        // 2-point FFT
        else if (_nbr_bits == 1) {
            f[0] = x[0] + x[1];
            f[1] = x[0] - x[1];
        }
        // 1-point FFT
        else {
            f[0] = x[0];
        }
    }
    
    
    void do_ifft_neon_d8(const simd_double8 *f, simd_double8 *x)
    {
        const double c2 = 2.0;
        
        //  General case
        
        if (_nbr_bits > 2)
        {
            simd_double8 * sf = (T*) f;
            simd_double8 * df;
            simd_double8 * df_temp;
            
            if (_nbr_bits & 1) {
                df = buffer_ptr;
                df_temp = x;
            } else {
                df = x;
                df_temp = buffer_ptr;
            }
            
            // Do the transformation in several pass
            
            // First pass
            
            for (auto pass = _nbr_bits - 1; pass >= 3; --pass)
            {
                auto nbr_coef = 1 << pass;
                auto h_nbr_coef = nbr_coef >> 1;
                auto d_nbr_coef = nbr_coef << 1;
                auto cos_ptr = _trigo_lut.get_ptr (pass);
                
                for (auto i = 0; i < _N; i += d_nbr_coef)
                {
                    auto sfr = &sf [i];
                    auto sfi = &sfr [nbr_coef];
                    auto df1r = &df [i];
                    auto df2r = &df1r [nbr_coef];
                    
                    // Extreme coefficients are always real
                    
                    df1r [0] = sfr [0] + sfr [nbr_coef];
                    df2r [0] = sfr [0] - sfr [nbr_coef];
                    df1r [h_nbr_coef] = sfr [h_nbr_coef] * c2;
                    df2r [h_nbr_coef] = sfi [h_nbr_coef] * c2;
                    
                    // Others are conjugate complex numbers
                    
                    auto df1i = &df1r [h_nbr_coef];
                    auto df2i = &df1i [nbr_coef ];
                    
                    for (auto i = 1; i < h_nbr_coef; ++i)
                    {
                        float64x2x4_t sfr_i    = vld4q_f64((double*) &sfr [i]);
                        float64x2x4_t sfi_mi   = vld4q_f64((double*) &sfi [-i]);
                        float64x2x4_t sfi_i    = vld4q_f64((double*) &sfi [i]);
                        float64x2x4_t sfi_nbr  = vld4q_f64((double*) &sfi [nbr_coef - i]);
                        
                        vst4q_f64((double*) &df1r [i], vaddq_f64_4(sfr_i, sfi_mi));
                        vst4q_f64((double*) &df1i [i], vsubq_f64_4(sfi_i, sfi_nbr));
                        
                        float64x2x4_t c = vdupq_f64_4(cos_ptr [i]);
                        float64x2x4_t s = vdupq_f64_4(cos_ptr [h_nbr_coef - i]);
                        
                        float64x2x4_t vr = vsubq_f64_4(sfr_i, sfi_mi); // - sfr [nbr_coef - i];
                        float64x2x4_t vi = vaddq_f64_4(sfi_i, sfi_nbr);
                        
                        vst4q_f64((double*) &df2r [i], vmlaq_f64_4(vmulq_f64_4(vr, c), vi, s));
                        vst4q_f64((double*) &df2i [i], vmlaq_f64_4(vnegq_f64_4(vmulq_f64_4(vr, s)), vi, c));
                    }
                }
                
                // Prepare to the next pass
                
                if (pass < _nbr_bits - 1) {
                    auto tmp = df;
                    df = sf;
                    sf = tmp;
                } else {
                    sf = df;
                    df = df_temp;
                }
            }
            
            // Antepenultimate pass
            
            float64x2x4_t c2 = vdupq_f64_4(2.0);
            float64x2x4_t sq2_2 = vdupq_f64_4(SQ2_2);
            
            for (auto i = 0; i < _N; i += 8)
            {
                auto sf2 = &sf [i], df2 = &df [i];
                
                float64x2x4_t   f0 = vld4q_f64((double*) &sf2 [0]), f1 = vld4q_f64((double*) &sf2 [1]),
                f2 = vld4q_f64((double*) &sf2 [2]), f3 = vld4q_f64((double*) &sf2 [3]),
                f4 = vld4q_f64((double*) &sf2 [4]), f5 = vld4q_f64((double*) &sf2 [5]),
                f6 = vld4q_f64((double*) &sf2 [6]), f7 = vld4q_f64((double*) &sf2 [7]);
                
                vst4q_f64((double*) &df2 [0], vaddq_f64_4(f0, f4));
                vst4q_f64((double*) &df2 [4], vsubq_f64_4(f0, f4));
                vst4q_f64((double*) &df2 [2], vmulq_f64_4(f2, c2));
                vst4q_f64((double*) &df2 [6], vmulq_f64_4(f6, c2));
                
                vst4q_f64((double*) &df2 [1], vaddq_f64_4(f1, f3));
                vst4q_f64((double*) &df2 [3], vsubq_f64_4(f5, f7));
                
                float64x2x4_t vr = vsubq_f64_4(f1, f3);
                float64x2x4_t vi = vaddq_f64_4(f5, f7);
                
                vst4q_f64((double*) &df2 [5], vmulq_f64_4(vaddq_f64_4(vr, vi), sq2_2));
                vst4q_f64((double*) &df2 [7], vmulq_f64_4(vsubq_f64_4(vi, vr), sq2_2));
            }
            
            // Penultimate and last pass at once
            
            const int * lut = _bit_rev_lut->get_ptr();
            const simd_double8 * sf2 = df;
            
            for (auto i = 0; i < _N; i += 8)
            {
                float64x2x4_t   sf2_0 = vld4q_f64((double*) &sf2 [0]),
                sf2_1 = vld4q_f64((double*) &sf2 [1]),
                sf2_2 = vld4q_f64((double*) &sf2 [2]),
                sf2_3 = vld4q_f64((double*) &sf2 [3]),
                sf2_4 = vld4q_f64((double*) &sf2 [4]),
                sf2_5 = vld4q_f64((double*) &sf2 [5]),
                sf2_6 = vld4q_f64((double*) &sf2 [6]),
                sf2_7 = vld4q_f64((double*) &sf2 [7]);
                
                
                float64x2x4_t   b_0 = vaddq_f64_4(sf2_0, sf2_2),
                b_2 = vsubq_f64_4(sf2_0, sf2_2),
                b_1 = vmulq_f64_4(sf2_1, c2),
                b_3 = vmulq_f64_4(sf2_3, c2),
                b_4 = vaddq_f64_4(sf2_4, sf2_6),
                b_7 = vsubq_f64_4(sf2_4, sf2_6),
                b_5 = vmulq_f64_4(sf2_5, c2),
                b_6 = vmulq_f64_4(sf2_7, c2);
                
                vst4q_f64((double*) &x[lut[0]], vaddq_f64_4(b_0, b_1));
                vst4q_f64((double*) &x[lut[1]], vsubq_f64_4(b_0, b_1));
                vst4q_f64((double*) &x[lut[2]], vaddq_f64_4(b_2, b_3));
                vst4q_f64((double*) &x[lut[3]], vsubq_f64_4(b_2, b_3));
                
                vst4q_f64((double*) &x[lut[4]], vaddq_f64_4(b_4, b_5));
                vst4q_f64((double*) &x[lut[5]], vsubq_f64_4(b_4, b_5));
                vst4q_f64((double*) &x[lut[6]], vaddq_f64_4(b_6, b_7));
                vst4q_f64((double*) &x[lut[7]], vsubq_f64_4(b_6, b_7));
                
                sf2 += 8;
                lut += 8;
            }
        }
        
        //   Special cases
        
        // 4-point IFFT
        else if (_nbr_bits == 2) {
            auto b_0 = f[0] + f[2];
            auto b_2 = f[0] - f[2];
            
            x[0] = b_0 + f[1] * c2;
            x[2] = b_0 - f[1] * c2;
            x[1] = b_2 + f[3] * c2;
            x[3] = b_2 - f[3] * c2;
        }
        // 2-point IFFT
        else if (_nbr_bits == 1) {
            x[0] = f[0] + f[1];
            x[1] = f[0] - f[1];
        }
        // 1-point IFFT
        else {
            x[0] = f[0];
        }
    }
    
    void do_ifft_neon_f8(const simd_float8 *f, simd_float8 *x)
    {
        const float c2 = 2.0f;
        
        //  General case
        
        if (_nbr_bits > 2)
        {
            simd_float8 * sf = (T*) f;
            simd_float8 * df;
            simd_float8 * df_temp;
            
            if (_nbr_bits & 1) {
                df = buffer_ptr;
                df_temp = x;
            } else {
                df = x;
                df_temp = buffer_ptr;
            }
            
            // Do the transformation in several pass
            
            // First pass
            
            for (auto pass = _nbr_bits - 1; pass >= 3; --pass)
            {
                auto nbr_coef = 1 << pass;
                auto h_nbr_coef = nbr_coef >> 1;
                auto d_nbr_coef = nbr_coef << 1;
                auto cos_ptr = _trigo_lut.get_ptr (pass);
                
                for (auto i = 0; i < _N; i += d_nbr_coef)
                {
                    auto sfr = &sf [i];
                    auto sfi = &sfr [nbr_coef];
                    auto df1r = &df [i];
                    auto df2r = &df1r [nbr_coef];
                    
                    // Extreme coefficients are always real
                    
                    df1r [0] = sfr [0] + sfr [nbr_coef];
                    df2r [0] = sfr [0] - sfr [nbr_coef];
                    df1r [h_nbr_coef] = sfr [h_nbr_coef] * c2;
                    df2r [h_nbr_coef] = sfi [h_nbr_coef] * c2;
                    
                    // Others are conjugate complex numbers
                    
                    auto df1i = &df1r [h_nbr_coef];
                    auto df2i = &df1i [nbr_coef ];
                    
                    for (auto i = 1; i < h_nbr_coef; ++i)
                    {
                        float32x4x2_t sfr_i    = vld2q_f32((float*) &sfr [i]);
                        float32x4x2_t sfi_mi   = vld2q_f32((float*) &sfi [-i]);
                        float32x4x2_t sfi_i    = vld2q_f32((float*) &sfi [i]);
                        float32x4x2_t sfi_nbr  = vld2q_f32((float*) &sfi [nbr_coef - i]);
                        
                        vst2q_f32((float*) &df1r [i], vaddq_f32_4(sfr_i, sfi_mi));
                        vst2q_f32((float*) &df1i [i], vsubq_f32_4(sfi_i, sfi_nbr));
                        
                        float32x4x2_t c = vdupq_f32_4(cos_ptr [i]);
                        float32x4x2_t s = vdupq_f32_4(cos_ptr [h_nbr_coef - i]);
                        
                        float32x4x2_t vr = vsubq_f32_4(sfr_i, sfi_mi); // - sfr [nbr_coef - i];
                        float32x4x2_t vi = vaddq_f32_4(sfi_i, sfi_nbr);
                        
                        vst2q_f32((float*) &df2r [i], vmlaq_f32_4(vmulq_f32_4(vr, c), vi, s));
                        vst2q_f32((float*) &df2i [i], vmlaq_f32_4(vnegq_f32_4(vmulq_f32_4(vr, s)), vi, c));
                    }
                }
                
                // Prepare to the next pass
                
                if (pass < _nbr_bits - 1) {
                    auto tmp = df;
                    df = sf;
                    sf = tmp;
                } else {
                    sf = df;
                    df = df_temp;
                }
            }
            
            // Antepenultimate pass
            
            float32x4x2_t c2 = vdupq_f32_4(2.0);
            float32x4x2_t sq2_2 = vdupq_f32_4(SQ2_2);
            
            for (auto i = 0; i < _N; i += 8)
            {
                auto sf2 = &sf [i], df2 = &df [i];
                
                float32x4x2_t   f0 = vld2q_f32((float*) &sf2 [0]), f1 = vld2q_f32((float*) &sf2 [1]),
                f2 = vld2q_f32((float*) &sf2 [2]), f3 = vld2q_f32((float*) &sf2 [3]),
                f4 = vld2q_f32((float*) &sf2 [4]), f5 = vld2q_f32((float*) &sf2 [5]),
                f6 = vld2q_f32((float*) &sf2 [6]), f7 = vld2q_f32((float*) &sf2 [7]);
                
                vst2q_f32((float*) &df2 [0], vaddq_f32_4(f0, f4));
                vst2q_f32((float*) &df2 [4], vsubq_f32_4(f0, f4));
                vst2q_f32((float*) &df2 [2], vmulq_f32_4(f2, c2));
                vst2q_f32((float*) &df2 [6], vmulq_f32_4(f6, c2));
                
                vst2q_f32((float*) &df2 [1], vaddq_f32_4(f1, f3));
                vst2q_f32((float*) &df2 [3], vsubq_f32_4(f5, f7));
                
                float32x4x2_t vr = vsubq_f32_4(f1, f3);
                float32x4x2_t vi = vaddq_f32_4(f5, f7);
                
                vst2q_f32((float*) &df2 [5], vmulq_f32_4(vaddq_f32_4(vr, vi), sq2_2));
                vst2q_f32((float*) &df2 [7], vmulq_f32_4(vsubq_f32_4(vi, vr), sq2_2));
            }
            
            // Penultimate and last pass at once
            
            auto lut_ptr = _bit_rev_lut->get_ptr();
            
            
            for (auto i = 0; i < _N; i += 8)
            {
                auto df2 = &df [i];
                auto lut = &lut_ptr [i];
                float32x4x2_t   sf2_0 = vld2q_f32((float*) &df2 [0]),
                sf2_1 = vld2q_f32((float*) &df2 [1]),
                sf2_2 = vld2q_f32((float*) &df2 [2]),
                sf2_3 = vld2q_f32((float*) &df2 [3]),
                sf2_4 = vld2q_f32((float*) &df2 [4]),
                sf2_5 = vld2q_f32((float*) &df2 [5]),
                sf2_6 = vld2q_f32((float*) &df2 [6]),
                sf2_7 = vld2q_f32((float*) &df2 [7]);
                
                float32x4x2_t   b_0 = vaddq_f32_4(sf2_0, sf2_2),
                b_2 = vsubq_f32_4(sf2_0, sf2_2),
                b_1 = vmulq_f32_4(sf2_1, c2),
                b_3 = vmulq_f32_4(sf2_3, c2),
                
                b_4 = vaddq_f32_4(sf2_4, sf2_6),
                b_7 = vsubq_f32_4(sf2_4, sf2_6),
                b_5 = vmulq_f32_4(sf2_5, c2),
                b_6 = vmulq_f32_4(sf2_7, c2);
                
                vst2q_f32((float*) &x[lut[0]], vaddq_f32_4(b_0, b_1));
                vst2q_f32((float*) &x[lut[1]], vsubq_f32_4(b_0, b_1));
                vst2q_f32((float*) &x[lut[2]], vaddq_f32_4(b_2, b_3));
                vst2q_f32((float*) &x[lut[3]], vsubq_f32_4(b_2, b_3));
                
                vst2q_f32((float*) &x[lut[4]], vaddq_f32_4(b_4, b_5));
                vst2q_f32((float*) &x[lut[5]], vsubq_f32_4(b_4, b_5));
                vst2q_f32((float*) &x[lut[6]], vaddq_f32_4(b_6, b_7));
                vst2q_f32((float*) &x[lut[7]], vsubq_f32_4(b_6, b_7));
            }
        }
        
        //   Special cases
        
        // 4-point IFFT
        else if (_nbr_bits == 2) {
            auto b_0 = f[0] + f[2];
            auto b_2 = f[0] - f[2];
            
            x[0] = b_0 + f[1] * c2;
            x[2] = b_0 - f[1] * c2;
            x[1] = b_2 + f[3] * c2;
            x[3] = b_2 - f[3] * c2;
        }
        // 2-point IFFT
        else if (_nbr_bits == 1) {
            x[0] = f[0] + f[1];
            x[1] = f[0] - f[1];
        }
        // 1-point IFFT
        else {
            x[0] = f[0];
        }
    }
#endif
    
#endif // FFT_USE_NEON
};

namespace fft_simd_helpers {

template <class S, int W> using fr_v = S __attribute__((ext_vector_type(W)));

template <class S, int W>
static inline fr_v<S, W> fr_ld(const S *_Nonnull p) {
    fr_v<S, W> v;
    __builtin_memcpy(&v, p, sizeof v);
    return v;
}

template <class S, int W>
static inline void fr_st(S *_Nonnull p, fr_v<S, W> v) {
    __builtin_memcpy(p, &v, sizeof v);
}

template <class S, int W>
static inline fr_v<S, W> fr_rev(fr_v<S, W> v) {
    if constexpr (W == 8)
        return __builtin_shufflevector(v, v, 7, 6, 5, 4, 3, 2, 1, 0);
    else if constexpr (W == 4)
        return __builtin_shufflevector(v, v, 3, 2, 1, 0);
    else
        return __builtin_shufflevector(v, v, 1, 0);
}

// forward pairs j … j+W-1 of one block
template <class S, int W>
static inline void fr_fwd_pairs(int j, int nbr, const S *_Nonnull cp, const S *_Nonnull sp,
                                const S *_Nonnull s1r, const S *_Nonnull s1i, const S *_Nonnull s2r, const S *_Nonnull s2i,
                                S *_Nonnull dr, S *_Nonnull di) {
    using V = fr_v<S, W>;
    const V c = fr_ld<S, W>(cp + j);
    const V sn = fr_ld<S, W>(sp + j);
    const V a1r = fr_ld<S, W>(s1r + j);
    const V a1i = fr_ld<S, W>(s1i + j);
    const V a2r = fr_ld<S, W>(s2r + j);
    const V a2i = fr_ld<S, W>(s2i + j);
    V v = a2r * c - a2i * sn;
    fr_st<S, W>(dr + j, a1r + v);
    fr_st<S, W>(di - j - (W - 1), fr_rev<S, W>(a1r - v));          // dfi[-j]
    v = a2r * sn + a2i * c;
    fr_st<S, W>(di + j, v + a1i);
    fr_st<S, W>(di + nbr - j - (W - 1), fr_rev<S, W>(v - a1i));    // dfi[nbr - j]
}

// inverse pairs j … j+W-1 of one block
template <class S, int W>
static inline void fr_inv_pairs(int j, int nbr, const S *_Nonnull cp, const S *_Nonnull sp,
                                const S *_Nonnull sr, const S *_Nonnull si,
                                S *_Nonnull d1r, S *_Nonnull d1i, S *_Nonnull d2r, S *_Nonnull d2i) {
    using V = fr_v<S, W>;
    const V a = fr_ld<S, W>(sr + j);
    const V b = fr_rev<S, W>(fr_ld<S, W>(si - j - (W - 1)));          // sfi[-j]
    const V e = fr_ld<S, W>(si + j);
    const V g = fr_rev<S, W>(fr_ld<S, W>(si + nbr - j - (W - 1)));    // sfi[nbr - j]
    fr_st<S, W>(d1r + j, a + b);
    fr_st<S, W>(d1i + j, e - g);
    const V c = fr_ld<S, W>(cp + j);
    const V sn = fr_ld<S, W>(sp + j);
    const V vr = a - b;
    const V vi = e + g;
    fr_st<S, W>(d2r + j, vr * c + vi * sn);
    fr_st<S, W>(d2i + j, vi * c - vr * sn);
}

// lanes h … h+3 (h = 0 or 4)
template <class S, int W>
static inline fr_v<S, 4> fr_lanes4(fr_v<S, W> v, int h) {
    if constexpr (W == 4)
        return v;
    else
        return h ? __builtin_shufflevector(v, v, 4, 5, 6, 7) : __builtin_shufflevector(v, v, 0, 1, 2, 3);
}

// lanes h … h+3 = a
template <class S, int W>
static inline void fr_set4(fr_v<S, W> &v, int h, fr_v<S, 4> a) {
    if constexpr (W == 4) {
        v = a;
    } else {
        fr_v<S, 4> lo = __builtin_shufflevector(v, v, 0, 1, 2, 3);
        fr_v<S, 4> hi = __builtin_shufflevector(v, v, 4, 5, 6, 7);
        if (h)
            hi = a;
        else
            lo = a;
        v = __builtin_shufflevector(lo, hi, 0, 1, 2, 3, 4, 5, 6, 7);
    }
}

// rows → columns
template <class S>
static inline void fr_tr4(fr_v<S, 4> a, fr_v<S, 4> b, fr_v<S, 4> c, fr_v<S, 4> d,
                          fr_v<S, 4> &r0, fr_v<S, 4> &r1, fr_v<S, 4> &r2, fr_v<S, 4> &r3) {
    const fr_v<S, 4> t0 = __builtin_shufflevector(a, b, 0, 4, 1, 5);
    const fr_v<S, 4> t1 = __builtin_shufflevector(a, b, 2, 6, 3, 7);
    const fr_v<S, 4> t2 = __builtin_shufflevector(c, d, 0, 4, 1, 5);
    const fr_v<S, 4> t3 = __builtin_shufflevector(c, d, 2, 6, 3, 7);
    r0 = __builtin_shufflevector(t0, t2, 0, 1, 4, 5);
    r1 = __builtin_shufflevector(t0, t2, 2, 3, 6, 7);
    r2 = __builtin_shufflevector(t1, t3, 0, 1, 4, 5);
    r3 = __builtin_shufflevector(t1, t3, 2, 3, 6, 7);
}

// passes 1 + 2 + 3 fused, W = 4 or 8 bases per step
template <class S, int W>
static inline void fr_fwd_first3(const S *_Nonnull x, S *_Nonnull sf, int N, const int *_Nonnull lut) {
    using V = fr_v<S, W>;
    const int Q = N >> 2;
    const int E = N >> 3;
    const S sq2 = fr_sq2_2<S>;
    for (int b = 0; b < E; b += W) {
        const V x0 = fr_ld<S, W>(x + b);
        const V x1 = fr_ld<S, W>(x + b + 2 * Q);
        const V x2 = fr_ld<S, W>(x + b + Q);
        const V x3 = fr_ld<S, W>(x + b + 3 * Q);
        const V y0 = fr_ld<S, W>(x + b + E);
        const V y1 = fr_ld<S, W>(x + b + E + 2 * Q);
        const V y2 = fr_ld<S, W>(x + b + E + Q);
        const V y3 = fr_ld<S, W>(x + b + E + 3 * Q);
        // passes 1 + 2: group g, then g + 1
        const V d0 = x0 + x1 + x2 + x3;
        const V d1 = x0 - x1;
        const V d2 = x0 + x1 - x2 - x3;
        const V d3 = x2 - x3;
        const V d4 = y0 + y1 + y2 + y3;
        const V d5 = y0 - y1;
        const V d6 = y0 + y1 - y2 - y3;
        const V d7 = y2 - y3;
        // pass 3
        const V s0 = d0 + d4;
        const V s4 = d0 - d4;
        const V s2 = d2;
        const V s6 = d6;
        V v = (d5 - d7) * sq2;
        const V s1 = d1 + v;
        const V s3 = d1 - v;
        v = (d5 + d7) * sq2;
        const V s5 = v + d3;
        const V s7 = v - d3;
        for (int h = 0; h < W; h += 4) {
            fr_v<S, 4> r0, r1, r2, r3, q0, q1, q2, q3;
            fr_tr4<S>(fr_lanes4<S, W>(s0, h), fr_lanes4<S, W>(s1, h), fr_lanes4<S, W>(s2, h), fr_lanes4<S, W>(s3, h), r0, r1, r2, r3);
            fr_tr4<S>(fr_lanes4<S, W>(s4, h), fr_lanes4<S, W>(s5, h), fr_lanes4<S, W>(s6, h), fr_lanes4<S, W>(s7, h), q0, q1, q2, q3);
            const int bb = b + h;
            S *p0 = sf + 4 * lut[4 * bb];
            S *p1 = sf + 4 * lut[4 * (bb + 1)];
            S *p2 = sf + 4 * lut[4 * (bb + 2)];
            S *p3 = sf + 4 * lut[4 * (bb + 3)];
            fr_st<S, 4>(p0, r0);
            fr_st<S, 4>(p0 + 4, q0);
            fr_st<S, 4>(p1, r1);
            fr_st<S, 4>(p1 + 4, q1);
            fr_st<S, 4>(p2, r2);
            fr_st<S, 4>(p2 + 4, q2);
            fr_st<S, 4>(p3, r3);
            fr_st<S, 4>(p3 + 4, q3);
        }
    }
}

// antepenultimate + last two passes with the bit-reversed scatter, fused
template <class S, int W>
static inline void fr_inv_last3(const S *_Nonnull sf, S *_Nonnull x, int N, const int *_Nonnull lut, S mul) {
    using V = fr_v<S, W>;
    const int Q = N >> 2;
    const int E = N >> 3;
    const S sq2 = fr_sq2_2<S>;
    const S c2 = 2.0;
    for (int b = 0; b < E; b += W) {
        V s0, s1, s2, s3, s4, s5, s6, s7;
        for (int h = 0; h < W; h += 4) {
            const int bb = b + h;
            const S *p0 = sf + 4 * lut[4 * bb];
            const S *p1 = sf + 4 * lut[4 * (bb + 1)];
            const S *p2 = sf + 4 * lut[4 * (bb + 2)];
            const S *p3 = sf + 4 * lut[4 * (bb + 3)];
            fr_v<S, 4> a0, a1, a2, a3, a4, a5, a6, a7;
            fr_tr4<S>(fr_ld<S, 4>(p0), fr_ld<S, 4>(p1), fr_ld<S, 4>(p2), fr_ld<S, 4>(p3), a0, a1, a2, a3);
            fr_tr4<S>(fr_ld<S, 4>(p0 + 4), fr_ld<S, 4>(p1 + 4), fr_ld<S, 4>(p2 + 4), fr_ld<S, 4>(p3 + 4), a4, a5, a6, a7);
            fr_set4<S, W>(s0, h, a0);
            fr_set4<S, W>(s1, h, a1);
            fr_set4<S, W>(s2, h, a2);
            fr_set4<S, W>(s3, h, a3);
            fr_set4<S, W>(s4, h, a4);
            fr_set4<S, W>(s5, h, a5);
            fr_set4<S, W>(s6, h, a6);
            fr_set4<S, W>(s7, h, a7);
        }
        // antepenultimate pass
        const V vr = s1 - s3;
        const V vi = s5 + s7;
        const V d0 = s0 + s4;
        const V d1 = s1 + s3;
        const V d2 = s2 * c2;
        const V d3 = s5 - s7;
        const V d4 = s0 - s4;
        const V d5 = (vr + vi) * sq2;
        const V d6 = s6 * c2;
        const V d7 = (vi - vr) * sq2;
        // penultimate + last: group g, then g + 1
        V b_0 = d0 + d2;
        V b_2 = d0 - d2;
        V b_1 = d1 * c2;
        V b_3 = d3 * c2;
        fr_st<S, W>(x + b, (b_0 + b_1) * mul);
        fr_st<S, W>(x + b + 2 * Q, (b_0 - b_1) * mul);
        fr_st<S, W>(x + b + Q, (b_2 + b_3) * mul);
        fr_st<S, W>(x + b + 3 * Q, (b_2 - b_3) * mul);
        b_0 = d4 + d6;
        b_2 = d4 - d6;
        b_1 = d5 * c2;
        b_3 = d7 * c2;
        fr_st<S, W>(x + b + E, (b_0 + b_1) * mul);
        fr_st<S, W>(x + b + E + 2 * Q, (b_0 - b_1) * mul);
        fr_st<S, W>(x + b + E + Q, (b_2 + b_3) * mul);
        fr_st<S, W>(x + b + E + 3 * Q, (b_2 - b_3) * mul);
    }
}

template <class S>
static inline void fr_fft(const S *_Nonnull x, S *_Nonnull f, int N, int nbr_bits, const int *_Nonnull lut, S *_Nonnull buffer_ptr,
                          const typename FFTReal<S>::TwiddleCache *_Nonnull tw) {
    if (nbr_bits > 2) {
        S *sf;
        S *df;
        if (nbr_bits & 1) {
            df = buffer_ptr;
            sf = f;
        } else {
            df = f;
            sf = buffer_ptr;
        }
        if (N >= 64) {
            fr_fwd_first3<S, 8>(x, sf, N, lut);
        } else if (N == 32) {
            fr_fwd_first3<S, 4>(x, sf, N, lut);
        } else {
            // passes 1 + 2 (bit-reversed gather)
            for (int i = 0; i < N; i += 4) {
                const S x0 = x[lut[i]];
                const S x1 = x[lut[i + 1]];
                const S x2 = x[lut[i + 2]];
                const S x3 = x[lut[i + 3]];
                S *d2 = df + i;
                d2[0] = x0 + x1 + x2 + x3;
                d2[1] = x0 - x1;
                d2[2] = x0 + x1 - x2 - x3;
                d2[3] = x2 - x3;
            }
            // pass 3
            const S sq2 = fr_sq2_2<S>;
            for (int i = 0; i < N; i += 8) {
                S *s2 = sf + i;
                const S *d2 = df + i;
                s2[0] = d2[0] + d2[4];
                s2[4] = d2[0] - d2[4];
                s2[2] = d2[2];
                s2[6] = d2[6];
                S v = (d2[5] - d2[7]) * sq2;
                s2[1] = d2[1] + v;
                s2[3] = d2[1] - v;
                v = (d2[5] + d2[7]) * sq2;
                s2[5] = v + d2[3];
                s2[7] = v - d2[3];
            }
        }
        for (int pass = 3; pass < nbr_bits; ++pass) {
            const int nbr = 1 << pass;
            const int h = nbr >> 1;
            const int dn = nbr << 1;
            const S *cp = tw->get_cos_ptr(pass);
            const S *sp = tw->get_sin_ptr(pass);
            for (int i = 0; i < N; i += dn) {
                const S *s1r = sf + i;
                const S *s2r = s1r + nbr;
                const S *s1i = s1r + h;
                const S *s2i = s1i + nbr;
                S *dr = df + i;
                S *di = dr + nbr;
                // extreme coefficients are real
                dr[0] = s1r[0] + s2r[0];
                di[0] = s1r[0] - s2r[0];
                dr[h] = s1r[h];
                di[h] = s2r[h];
                int j = 1;
                for (; j + 8 <= h; j += 8)
                    fr_fwd_pairs<S, 8>(j, nbr, cp, sp, s1r, s1i, s2r, s2i, dr, di);
                if (j + 4 <= h) {
                    fr_fwd_pairs<S, 4>(j, nbr, cp, sp, s1r, s1i, s2r, s2i, dr, di);
                    j += 4;
                }
                if (j + 2 <= h) {
                    fr_fwd_pairs<S, 2>(j, nbr, cp, sp, s1r, s1i, s2r, s2i, dr, di);
                    j += 2;
                }
                for (; j < h; ++j) {
                    const S c = cp[j];
                    const S sn = sp[j];
                    S v = s2r[j] * c - s2i[j] * sn;
                    dr[j] = s1r[j] + v;
                    di[-j] = s1r[j] - v;
                    v = s2r[j] * sn + s2i[j] * c;
                    di[j] = v + s1i[j];
                    di[nbr - j] = v - s1i[j];
                }
            }
            S *t = df;
            df = sf;
            sf = t;
        }
    } else if (nbr_bits == 2) {
        f[1] = x[0] - x[2];
        f[3] = x[1] - x[3];
        const S b_0 = x[0] + x[2];
        const S b_2 = x[1] + x[3];
        f[0] = b_0 + b_2;
        f[2] = b_0 - b_2;
    } else if (nbr_bits == 1) {
        f[0] = x[0] + x[1];
        f[1] = x[0] - x[1];
    } else {
        f[0] = x[0];
    }
}

template <class S>
static inline void fr_ifft(S *_Nonnull f, S *_Nonnull x, int N, int nbr_bits, const int *_Nonnull lut_ptr, S *_Nonnull buffer_ptr,
                           const typename FFTReal<S>::TwiddleCache *_Nonnull tw, bool do_scale) {
    const S c2 = 2.0;
    const S mul = do_scale ? S(1) / (S)N : S(1);
    if (nbr_bits > 2) {
        S *sf = f;
        S *df;
        S *df_temp;
        // the last 3 passes fused: the passes >= 3 must end in the scratch buffer, never in x
        const bool fused = N >= 32;
        if ((nbr_bits & 1) != fused) {
            df = buffer_ptr;
            df_temp = x;
        } else {
            df = x;
            df_temp = buffer_ptr;
        }
        for (int pass = nbr_bits - 1; pass >= 3; --pass) {
            const int nbr = 1 << pass;
            const int h = nbr >> 1;
            const int dn = nbr << 1;
            const S *cp = tw->get_cos_ptr(pass);
            const S *sp = tw->get_sin_ptr(pass);
            for (int i = 0; i < N; i += dn) {
                const S *sr = sf + i;
                const S *si = sr + nbr;
                S *d1r = df + i;
                S *d2r = d1r + nbr;
                S *d1i = d1r + h;
                S *d2i = d1i + nbr;
                // extreme coefficients are real
                d1r[0] = sr[0] + sr[nbr];
                d2r[0] = sr[0] - sr[nbr];
                d1r[h] = sr[h] * c2;
                d2r[h] = si[h] * c2;
                int j = 1;
                for (; j + 8 <= h; j += 8)
                    fr_inv_pairs<S, 8>(j, nbr, cp, sp, sr, si, d1r, d1i, d2r, d2i);
                if (j + 4 <= h) {
                    fr_inv_pairs<S, 4>(j, nbr, cp, sp, sr, si, d1r, d1i, d2r, d2i);
                    j += 4;
                }
                if (j + 2 <= h) {
                    fr_inv_pairs<S, 2>(j, nbr, cp, sp, sr, si, d1r, d1i, d2r, d2i);
                    j += 2;
                }
                for (; j < h; ++j) {
                    d1r[j] = sr[j] + si[-j];
                    d1i[j] = si[j] - si[nbr - j];
                    const S c = cp[j];
                    const S sn = sp[j];
                    const S vr = sr[j] - si[-j];
                    const S vi = si[j] + si[nbr - j];
                    d2r[j] = vr * c + vi * sn;
                    d2i[j] = vi * c - vr * sn;
                }
            }
            if (pass < nbr_bits - 1) {
                S *t = df;
                df = sf;
                sf = t;
            } else {
                sf = df;
                df = df_temp;
            }
        }
        if (fused) {
            if (N >= 64)
                fr_inv_last3<S, 8>(sf, x, N, lut_ptr, mul);
            else
                fr_inv_last3<S, 4>(sf, x, N, lut_ptr, mul);
            return;
        }
        // antepenultimate pass
        const S sq2 = fr_sq2_2<S>;
        for (int i = 0; i < N; i += 8) {
            S *d2 = df + i;
            const S *s2 = sf + i;
            const S vr = s2[1] - s2[3];
            const S vi = s2[5] + s2[7];
            d2[0] = s2[0] + s2[4];
            d2[1] = s2[1] + s2[3];
            d2[2] = s2[2] * c2;
            d2[3] = s2[5] - s2[7];
            d2[4] = s2[0] - s2[4];
            d2[5] = (vr + vi) * sq2;
            d2[6] = s2[6] * c2;
            d2[7] = (vi - vr) * sq2;
        }
        // penultimate + last pass (bit-reversed scatter)
        for (int i = 0; i < N; i += 8) {
            const int *lut = lut_ptr + i;
            const S *s2 = df + i;
            S b_0 = s2[0] + s2[2];
            S b_2 = s2[0] - s2[2];
            S b_1 = s2[1] * c2;
            S b_3 = s2[3] * c2;
            x[lut[0]] = (b_0 + b_1) * mul;
            x[lut[1]] = (b_0 - b_1) * mul;
            x[lut[2]] = (b_2 + b_3) * mul;
            x[lut[3]] = (b_2 - b_3) * mul;
            b_0 = s2[4] + s2[6];
            b_2 = s2[4] - s2[6];
            b_1 = s2[5] * c2;
            b_3 = s2[7] * c2;
            x[lut[4]] = (b_0 + b_1) * mul;
            x[lut[5]] = (b_0 - b_1) * mul;
            x[lut[6]] = (b_2 + b_3) * mul;
            x[lut[7]] = (b_2 - b_3) * mul;
        }
    } else if (nbr_bits == 2) {
        const S b_0 = f[0] + f[2];
        const S b_2 = f[0] - f[2];
        x[0] = (b_0 + f[1] * c2) * mul;
        x[2] = (b_0 - f[1] * c2) * mul;
        x[1] = (b_2 + f[3] * c2) * mul;
        x[3] = (b_2 - f[3] * c2) * mul;
    } else if (nbr_bits == 1) {
        x[0] = (f[0] + f[1]) * mul;
        x[1] = (f[0] - f[1]) * mul;
    } else {
        x[0] = f[0] * mul;
    }
}

inline void do_fft_simd_f1_impl(const float* _Nonnull x, float* _Nonnull f, int N, int nbr_bits,
                                const int* _Nonnull bit_rev_lut, float* _Nonnull buffer_ptr,
                                void* _Nonnull twiddle_cache_ptr) {
    fr_fft<float>(x, f, N, nbr_bits, bit_rev_lut, buffer_ptr, static_cast<const FFTReal<float>::TwiddleCache*>(twiddle_cache_ptr));
}

inline void do_fft_simd_d1_impl(const double* _Nonnull x, double* _Nonnull f, int N, int nbr_bits,
                                const int* _Nonnull bit_rev_lut, double* _Nonnull buffer_ptr,
                                void* _Nonnull twiddle_cache_ptr) {
    fr_fft<double>(x, f, N, nbr_bits, bit_rev_lut, buffer_ptr, static_cast<const FFTReal<double>::TwiddleCache*>(twiddle_cache_ptr));
}

inline void do_ifft_simd_f1_impl(float* _Nonnull f, float* _Nonnull x, int N, int nbr_bits,
                                 const int* _Nonnull bit_rev_lut, float* _Nonnull buffer_ptr,
                                 void* _Nonnull twiddle_cache_ptr, bool do_scale) {
    fr_ifft<float>(f, x, N, nbr_bits, bit_rev_lut, buffer_ptr, static_cast<const FFTReal<float>::TwiddleCache*>(twiddle_cache_ptr), do_scale);
}

inline void do_ifft_simd_d1_impl(double* _Nonnull f, double* _Nonnull x, int N, int nbr_bits,
                                 const int* _Nonnull bit_rev_lut, double* _Nonnull buffer_ptr,
                                 void* _Nonnull twiddle_cache_ptr, bool do_scale) {
    fr_ifft<double>(f, x, N, nbr_bits, bit_rev_lut, buffer_ptr, static_cast<const FFTReal<double>::TwiddleCache*>(twiddle_cache_ptr), do_scale);
}

// ── F2 / F4 / D2 / D4: element e of a C-lane T = scalars e·C … e·C + C − 1, 8 / C elements per 8-wide vector

// elements reversed, lanes kept
template <class S, int C, int K, size_t... I>
static inline fr_v<S, C * K> fr_erev_l(fr_v<S, C * K> v, std::index_sequence<I...>) {
    if constexpr (K == 1)
        return v;
    else
        return __builtin_shufflevector(v, v, (int)((K - 1 - (int)I / C) * C + (int)I % C)...);
}

// K twiddles, each over its element's C lanes
template <class S, int C, int K, size_t... I>
static inline fr_v<S, C * K> fr_twx_l(const S *_Nonnull p, std::index_sequence<I...>) {
    if constexpr (K == 1) {
        return (fr_v<S, C>)p[0];
    } else {
        const fr_v<S, K> t = fr_ld<S, K>(p);
        return __builtin_shufflevector(t, t, (int)((int)I / C)...);
    }
}

// forward pairs j … j+K-1 of one block
template <class S, int C, int K>
static inline void fr_fwd_pairs_l(int j, int nbr, const S *_Nonnull cp, const S *_Nonnull sp,
                                  const S *_Nonnull s1r, const S *_Nonnull s1i, const S *_Nonnull s2r, const S *_Nonnull s2i,
                                  S *_Nonnull dr, S *_Nonnull di) {
    constexpr int W = C * K;
    using V = fr_v<S, W>;
    using IS = std::make_index_sequence<W>;
    const int o = j * C;
    const V c = fr_twx_l<S, C, K>(cp + j, IS{});
    const V sn = fr_twx_l<S, C, K>(sp + j, IS{});
    const V a1r = fr_ld<S, W>(s1r + o);
    const V a1i = fr_ld<S, W>(s1i + o);
    const V a2r = fr_ld<S, W>(s2r + o);
    const V a2i = fr_ld<S, W>(s2i + o);
    V v = a2r * c - a2i * sn;
    fr_st<S, W>(dr + o, a1r + v);
    fr_st<S, W>(di - (j + K - 1) * C, fr_erev_l<S, C, K>(a1r - v, IS{}));             // dfi[-j]
    v = a2r * sn + a2i * c;
    fr_st<S, W>(di + o, v + a1i);
    fr_st<S, W>(di + (nbr - j - (K - 1)) * C, fr_erev_l<S, C, K>(v - a1i, IS{}));    // dfi[nbr - j]
}

// inverse pairs j … j+K-1 of one block
template <class S, int C, int K>
static inline void fr_inv_pairs_l(int j, int nbr, const S *_Nonnull cp, const S *_Nonnull sp,
                                  const S *_Nonnull sr, const S *_Nonnull si,
                                  S *_Nonnull d1r, S *_Nonnull d1i, S *_Nonnull d2r, S *_Nonnull d2i) {
    constexpr int W = C * K;
    using V = fr_v<S, W>;
    using IS = std::make_index_sequence<W>;
    const int o = j * C;
    const V a = fr_ld<S, W>(sr + o);
    const V b = fr_erev_l<S, C, K>(fr_ld<S, W>(si - (j + K - 1) * C), IS{});           // sfi[-j]
    const V e = fr_ld<S, W>(si + o);
    const V g = fr_erev_l<S, C, K>(fr_ld<S, W>(si + (nbr - j - (K - 1)) * C), IS{});    // sfi[nbr - j]
    fr_st<S, W>(d1r + o, a + b);
    fr_st<S, W>(d1i + o, e - g);
    const V c = fr_twx_l<S, C, K>(cp + j, IS{});
    const V sn = fr_twx_l<S, C, K>(sp + j, IS{});
    const V vr = a - b;
    const V vi = e + g;
    fr_st<S, W>(d2r + o, vr * c + vi * sn);
    fr_st<S, W>(d2i + o, vi * c - vr * sn);
}

// (a's element M, b's element M)
template <class S, int C, int W, int M, size_t... I>
static inline fr_v<S, 2 * C> fr_pick2_l(fr_v<S, W> a, fr_v<S, W> b, std::index_sequence<I...>) {
    return __builtin_shufflevector(a, b, (int)((int)I < C ? M * C + (int)I : W + M * C + (int)I - C)...);
}

// (a's first element, b's first element)
template <class S, int C, size_t... I>
static inline fr_v<S, 2 * C> fr_lolo_l(fr_v<S, 2 * C> a, fr_v<S, 2 * C> b, std::index_sequence<I...>) {
    return __builtin_shufflevector(a, b, (int)((int)I < C ? (int)I : 2 * C + (int)I - C)...);
}

// (a's second element, b's second element)
template <class S, int C, size_t... I>
static inline fr_v<S, 2 * C> fr_hihi_l(fr_v<S, 2 * C> a, fr_v<S, 2 * C> b, std::index_sequence<I...>) {
    return __builtin_shufflevector(a, b, (int)((int)I < C ? C + (int)I : 3 * C + (int)I - C)...);
}

// a then b
template <class S, int H, size_t... I>
static inline fr_v<S, 2 * H> fr_cat_l(fr_v<S, H> a, fr_v<S, H> b, std::index_sequence<I...>) {
    return __builtin_shufflevector(a, b, (int)I...);
}

// base M's s[0][M] … s[7][M] → its 8-group at d
template <class S, int C, int W, int M>
static inline void fr_put8_l(S *_Nonnull d, const fr_v<S, W> *_Nonnull s) {
    using P = std::make_index_sequence<2 * C>;
    fr_st<S, 2 * C>(d, fr_pick2_l<S, C, W, M>(s[0], s[1], P{}));
    fr_st<S, 2 * C>(d + 2 * C, fr_pick2_l<S, C, W, M>(s[2], s[3], P{}));
    fr_st<S, 2 * C>(d + 4 * C, fr_pick2_l<S, C, W, M>(s[4], s[5], P{}));
    fr_st<S, 2 * C>(d + 6 * C, fr_pick2_l<S, C, W, M>(s[6], s[7], P{}));
}

// every base of the step to its 8-group (at 4·lut[4·base])
template <class S, int C, int KB, size_t... M>
static inline void fr_scatter8_l(S *_Nonnull sf, const int *_Nonnull lut, int b, const fr_v<S, C * KB> *_Nonnull s, std::index_sequence<M...>) {
    (fr_put8_l<S, C, C * KB, (int)M>(sf + 4 * lut[4 * (b + (int)M)] * C, s), ...);
}

// s[k] = element k of the 8-groups of bases b … b+KB-1
template <class S, int C, int KB>
static inline void fr_gather8_l(const S *_Nonnull sf, const int *_Nonnull lut, int b, fr_v<S, C * KB> *_Nonnull s) {
    using P = std::make_index_sequence<2 * C>;
    const S *g0 = sf + 4 * lut[4 * b] * C;
    if constexpr (KB == 1) {                                  // F8: one base per step, each element is already a whole vector
        for (int k = 0; k < 8; ++k) s[k] = fr_ld<S, C>(g0 + k * C);
    } else if constexpr (KB == 2) {
        const S *g1 = sf + 4 * lut[4 * (b + 1)] * C;
        for (int p = 0; p < 4; ++p) {
            const fr_v<S, 2 * C> P0 = fr_ld<S, 2 * C>(g0 + 2 * p * C);
            const fr_v<S, 2 * C> P1 = fr_ld<S, 2 * C>(g1 + 2 * p * C);
            s[2 * p] = fr_lolo_l<S, C>(P0, P1, P{});
            s[2 * p + 1] = fr_hihi_l<S, C>(P0, P1, P{});
        }
    } else {
        const S *g1 = sf + 4 * lut[4 * (b + 1)] * C;
        const S *g2 = sf + 4 * lut[4 * (b + 2)] * C;
        const S *g3 = sf + 4 * lut[4 * (b + 3)] * C;
        using P4 = std::make_index_sequence<4 * C>;
        for (int p = 0; p < 4; ++p) {
            const fr_v<S, 2 * C> P0 = fr_ld<S, 2 * C>(g0 + 2 * p * C);
            const fr_v<S, 2 * C> P1 = fr_ld<S, 2 * C>(g1 + 2 * p * C);
            const fr_v<S, 2 * C> P2 = fr_ld<S, 2 * C>(g2 + 2 * p * C);
            const fr_v<S, 2 * C> P3 = fr_ld<S, 2 * C>(g3 + 2 * p * C);
            s[2 * p] = fr_cat_l<S, 2 * C>(fr_lolo_l<S, C>(P0, P1, P{}), fr_lolo_l<S, C>(P2, P3, P{}), P4{});
            s[2 * p + 1] = fr_cat_l<S, 2 * C>(fr_hihi_l<S, C>(P0, P1, P{}), fr_hihi_l<S, C>(P2, P3, P{}), P4{});
        }
    }
}

// fr_fwd_first3 on elements: KB bases per step
template <class S, int C, int KB>
static inline void fr_fwd_first3_l(const S *_Nonnull x, S *_Nonnull sf, int N, const int *_Nonnull lut) {
    constexpr int W = C * KB;
    using V = fr_v<S, W>;
    const int Q = N >> 2;
    const int E = N >> 3;
    const S sq2 = fr_sq2_2<S>;
    for (int b = 0; b < E; b += KB) {
        const S *xb = x + b * C;
        const V x0 = fr_ld<S, W>(xb);
        const V x1 = fr_ld<S, W>(xb + 2 * Q * C);
        const V x2 = fr_ld<S, W>(xb + Q * C);
        const V x3 = fr_ld<S, W>(xb + 3 * Q * C);
        const V y0 = fr_ld<S, W>(xb + E * C);
        const V y1 = fr_ld<S, W>(xb + (E + 2 * Q) * C);
        const V y2 = fr_ld<S, W>(xb + (E + Q) * C);
        const V y3 = fr_ld<S, W>(xb + (E + 3 * Q) * C);
        // passes 1 + 2: group g, then g + 1
        const V d0 = x0 + x1 + x2 + x3;
        const V d1 = x0 - x1;
        const V d2 = x0 + x1 - x2 - x3;
        const V d3 = x2 - x3;
        const V d4 = y0 + y1 + y2 + y3;
        const V d5 = y0 - y1;
        const V d6 = y0 + y1 - y2 - y3;
        const V d7 = y2 - y3;
        // pass 3
        V s[8];
        s[0] = d0 + d4;
        s[4] = d0 - d4;
        s[2] = d2;
        s[6] = d6;
        V v = (d5 - d7) * sq2;
        s[1] = d1 + v;
        s[3] = d1 - v;
        v = (d5 + d7) * sq2;
        s[5] = v + d3;
        s[7] = v - d3;
        fr_scatter8_l<S, C, KB>(sf, lut, b, s, std::make_index_sequence<KB>{});
    }
}

// fr_inv_last3 on elements
template <class S, int C, int KB>
static inline void fr_inv_last3_l(const S *_Nonnull sf, S *_Nonnull x, int N, const int *_Nonnull lut, S mul) {
    constexpr int W = C * KB;
    using V = fr_v<S, W>;
    const int Q = N >> 2;
    const int E = N >> 3;
    const S sq2 = fr_sq2_2<S>;
    const S c2 = 2.0;
    for (int b = 0; b < E; b += KB) {
        V s[8];
        fr_gather8_l<S, C, KB>(sf, lut, b, s);
        // antepenultimate pass
        const V vr = s[1] - s[3];
        const V vi = s[5] + s[7];
        const V d0 = s[0] + s[4];
        const V d1 = s[1] + s[3];
        const V d2 = s[2] * c2;
        const V d3 = s[5] - s[7];
        const V d4 = s[0] - s[4];
        const V d5 = (vr + vi) * sq2;
        const V d6 = s[6] * c2;
        const V d7 = (vi - vr) * sq2;
        // penultimate + last: group g, then g + 1
        V b_0 = d0 + d2;
        V b_2 = d0 - d2;
        V b_1 = d1 * c2;
        V b_3 = d3 * c2;
        S *xb = x + b * C;
        fr_st<S, W>(xb, (b_0 + b_1) * mul);
        fr_st<S, W>(xb + 2 * Q * C, (b_0 - b_1) * mul);
        fr_st<S, W>(xb + Q * C, (b_2 + b_3) * mul);
        fr_st<S, W>(xb + 3 * Q * C, (b_2 - b_3) * mul);
        b_0 = d4 + d6;
        b_2 = d4 - d6;
        b_1 = d5 * c2;
        b_3 = d7 * c2;
        fr_st<S, W>(xb + E * C, (b_0 + b_1) * mul);
        fr_st<S, W>(xb + (E + 2 * Q) * C, (b_0 - b_1) * mul);
        fr_st<S, W>(xb + (E + Q) * C, (b_2 + b_3) * mul);
        fr_st<S, W>(xb + (E + 3 * Q) * C, (b_2 - b_3) * mul);
    }
}

#ifndef FFTREAL_LANES_FUSE
#define FFTREAL_LANES_FUSE 1   // 2026-11-30: two radix-2 stages per memory pass (radix-4) in the lanes kernel; 0 = one stage per pass
#endif

// Two forward stages (pass, pass + 1) in one memory pass. Stage p's pair j writes T(b, j), T(b, nbr - j), T(b, nbr + j),
// T(b, 2nbr - j) of both half-blocks b = 0, 2nbr; stage p + 1 at j' = j and j' = nbr - j reads exactly those: closed. The rest
// (stage p's j = 0, h -> stage p + 1's 0, nbr, and its j' = h) is a second closed set.
template <class S, int C, class TW>
static inline void fr_fwd_fused2_l(const S *_Nonnull sf, S *_Nonnull df, int i0, int i1, int pass, const TW *_Nonnull tw) {
    using E = fr_v<S, C>;
    const int nbr = 1 << pass, h = nbr >> 1, G = nbr << 2;
    const S *cp1 = tw->get_cos_ptr(pass), *sp1 = tw->get_sin_ptr(pass);
    const S *cp2 = tw->get_cos_ptr(pass + 1), *sp2 = tw->get_sin_ptr(pass + 1);
    for (int i = i0; i < i1; i += G) {
        const S *src = sf + i * C;
        S *dst = df + i * C;
        auto L = [&](int k) { return fr_ld<S, C>(src + k * C); };
        auto ST = [&](int k, E v) { fr_st<S, C>(dst + k * C, v); };
        // closed set 1: stage p's j = 0, h of both halves; stage p + 1's 0, nbr and j' = h
        const E a0 = L(0), a1 = L(nbr), b0 = L(2 * nbr), b1 = L(3 * nbr);
        const E T0a = a0 + a1, Tna = a0 - a1, T0b = b0 + b1, Tnb = b0 - b1;
        const E Tha = L(h), Tnha = L(nbr + h), Thb = L(2 * nbr + h), Tnhb = L(3 * nbr + h);
        ST(0, T0a + T0b);
        ST(2 * nbr, T0a - T0b);
        ST(nbr, Tna);
        ST(3 * nbr, Tnb);
        {
            const S c = cp2[h], sn = sp2[h];
            const E v1 = Thb * c - Tnhb * sn, v2 = Thb * sn + Tnhb * c;
            ST(h, Tha + v1); ST(2 * nbr - h, Tha - v1); ST(2 * nbr + h, v2 + Tnha); ST(4 * nbr - h, v2 - Tnha);
        }
        // closed set 2: every j = 1 .. h - 1
        for (int j = 1; j < h; ++j) {
            const S c = cp1[j], sn = sp1[j];
            E Tj[2], Tnmj[2], Tnpj[2], T2nmj[2];
            for (int q = 0; q < 2; ++q) {
                const int b = q * 2 * nbr;
                const E s1r = L(b + j), s1i = L(b + h + j), s2r = L(b + nbr + j), s2i = L(b + nbr + h + j);
                const E v1 = s2r * c - s2i * sn, v2 = s2r * sn + s2i * c;
                Tj[q] = s1r + v1; Tnmj[q] = s1r - v1; Tnpj[q] = v2 + s1i; T2nmj[q] = v2 - s1i;
            }
            {   // stage p + 1, j' = j
                const S c2 = cp2[j], s2 = sp2[j];
                const E v1 = Tj[1] * c2 - Tnpj[1] * s2, v2 = Tj[1] * s2 + Tnpj[1] * c2;
                ST(j, Tj[0] + v1); ST(2 * nbr - j, Tj[0] - v1); ST(2 * nbr + j, v2 + Tnpj[0]); ST(4 * nbr - j, v2 - Tnpj[0]);
            }
            {   // stage p + 1, j' = nbr - j
                const S c2 = cp2[nbr - j], s2 = sp2[nbr - j];
                const E v1 = Tnmj[1] * c2 - T2nmj[1] * s2, v2 = Tnmj[1] * s2 + T2nmj[1] * c2;
                ST(nbr - j, Tnmj[0] + v1); ST(nbr + j, Tnmj[0] - v1); ST(3 * nbr - j, v2 + T2nmj[0]); ST(3 * nbr + j, v2 - T2nmj[0]);
            }
        }
    }
}

// Two inverse stages (P, P - 1) in one memory pass. Stage P splits each 4m block into U, V (2m each); stage P - 1 splits each of those.
// Stage P at J = j' and J = m - j' produces exactly what stage P - 1's pair j' reads (of U and of V): closed. Stage P's J = 0, m, m/2
// feed stage P - 1's 0 and h' = m/2: the second closed set.
template <class S, int C, class TW>
static inline void fr_inv_fused2_l(const S *_Nonnull sf, S *_Nonnull df, int i0, int i1, int P, const TW *_Nonnull tw) {
    using E = fr_v<S, C>;
    const int m = 1 << (P - 1), hh = m >> 1, G = m << 2;
    const S c2s = 2.0;
    const S *cpP = tw->get_cos_ptr(P), *spP = tw->get_sin_ptr(P);
    const S *cpQ = tw->get_cos_ptr(P - 1), *spQ = tw->get_sin_ptr(P - 1);
    for (int i = i0; i < i1; i += G) {
        const S *src = sf + i * C;
        S *dst = df + i * C;
        auto L = [&](int k) { return fr_ld<S, C>(src + k * C); };
        auto ST = [&](int k, E v) { fr_st<S, C>(dst + k * C, v); };
        // stage P, pair J: U[J], U[m + J], V[J], V[m + J]
        auto stP = [&](int J, E &uJ, E &umJ, E &vJ, E &vmJ) {
            const E a = L(J), b = L(2 * m - J), e = L(2 * m + J), g = L(4 * m - J);
            uJ = a + b; umJ = e - g;
            const S c = cpP[J], sn = spP[J];
            const E vr = a - b, vi = e + g;
            vJ = vr * c + vi * sn; vmJ = vi * c - vr * sn;
        };
        // stage P - 1 on X (U at 0 / V at 2m): pair j' from X[j'], X[m - j'], X[m + j'], X[2m - j']
        auto stQ = [&](int off, int jj, E a, E b, E e, E g) {
            ST(off + jj, a + b); ST(off + hh + jj, e - g);
            const S c = cpQ[jj], sn = spQ[jj];
            const E vr = a - b, vi = e + g;
            ST(off + m + jj, vr * c + vi * sn); ST(off + m + hh + jj, vi * c - vr * sn);
        };
        {   // closed set 1
            const E s0 = L(0), s2m = L(2 * m);
            const E U0 = s0 + s2m, V0 = s0 - s2m, Um = L(m) * c2s, Vm = L(3 * m) * c2s;
            E Uh, Umh, Vh, Vmh;
            stP(hh, Uh, Umh, Vh, Vmh);
            ST(0, U0 + Um); ST(m, U0 - Um); ST(hh, Uh * c2s); ST(m + hh, Umh * c2s);
            ST(2 * m, V0 + Vm); ST(3 * m, V0 - Vm); ST(2 * m + hh, Vh * c2s); ST(3 * m + hh, Vmh * c2s);
        }
        for (int jj = 1; jj < hh; ++jj) {   // closed set 2
            E Uj, Umj, Vj, Vmj, Uk, Umk, Vk, Vmk;   // J = jj and J = m - jj
            stP(jj, Uj, Umj, Vj, Vmj);
            stP(m - jj, Uk, Umk, Vk, Vmk);
            // X[j'] = Xj, X[m - j'] = Xk, X[m + j'] = Xmj, X[2m - j'] = Xmk
            stQ(0, jj, Uj, Uk, Umj, Umk);
            stQ(2 * m, jj, Vj, Vk, Vmj, Vmk);
        }
    }
}

#ifndef FFTREAL_LANES_BLOCK_BYTES
#define FFTREAL_LANES_BLOCK_BYTES 32768   // 2026-11-30 cache blocking: the stages whose groups fit this (per buffer) run depth-first on one
                                          // L1-sized sub-block after another; 0 = every pass sweeps the whole array (as before)
#endif

// one forward radix-2 stage on the blocks in [i0, i1)
template <class S, int C, class TW>
static inline void fr_fwd_single_l(const S *_Nonnull sf, S *_Nonnull df, int i0, int i1, int pass, const TW *_Nonnull tw) {
    constexpr int KM = 8 / C;
    using E = fr_v<S, C>;
    const int nbr = 1 << pass, h = nbr >> 1, dn = nbr << 1;
    const S *cp = tw->get_cos_ptr(pass), *sp = tw->get_sin_ptr(pass);
    for (int i = i0; i < i1; i += dn) {
        const S *s1r = sf + i * C;
        const S *s2r = s1r + nbr * C;
        const S *s1i = s1r + h * C;
        const S *s2i = s1i + nbr * C;
        S *dr = df + i * C;
        S *di = dr + nbr * C;
        // extreme coefficients are real
        const E e1 = fr_ld<S, C>(s1r);
        const E e2 = fr_ld<S, C>(s2r);
        fr_st<S, C>(dr, e1 + e2);
        fr_st<S, C>(di, e1 - e2);
        fr_st<S, C>(dr + h * C, fr_ld<S, C>(s1r + h * C));
        fr_st<S, C>(di + h * C, fr_ld<S, C>(s2r + h * C));
        int j = 1;
        for (; j + KM <= h; j += KM)
            fr_fwd_pairs_l<S, C, KM>(j, nbr, cp, sp, s1r, s1i, s2r, s2i, dr, di);
        if constexpr (KM == 4) {
            if (j + 2 <= h) {
                fr_fwd_pairs_l<S, C, 2>(j, nbr, cp, sp, s1r, s1i, s2r, s2i, dr, di);
                j += 2;
            }
        }
        for (; j < h; ++j)
            fr_fwd_pairs_l<S, C, 1>(j, nbr, cp, sp, s1r, s1i, s2r, s2i, dr, di);
    }
}

// one inverse radix-2 stage on the blocks in [i0, i1)
template <class S, int C, class TW>
static inline void fr_inv_single_l(const S *_Nonnull sf, S *_Nonnull df, int i0, int i1, int pass, const TW *_Nonnull tw) {
    constexpr int KM = 8 / C;
    using E = fr_v<S, C>;
    const S c2 = 2.0;
    const int nbr = 1 << pass, h = nbr >> 1, dn = nbr << 1;
    const S *cp = tw->get_cos_ptr(pass), *sp = tw->get_sin_ptr(pass);
    for (int i = i0; i < i1; i += dn) {
        const S *sr = sf + i * C;
        const S *si = sr + nbr * C;
        S *d1r = df + i * C;
        S *d2r = d1r + nbr * C;
        S *d1i = d1r + h * C;
        S *d2i = d1i + nbr * C;
        // extreme coefficients are real (si[0] = sr[nbr])
        const E e1 = fr_ld<S, C>(sr);
        const E e2 = fr_ld<S, C>(si);
        fr_st<S, C>(d1r, e1 + e2);
        fr_st<S, C>(d2r, e1 - e2);
        fr_st<S, C>(d1r + h * C, fr_ld<S, C>(sr + h * C) * c2);
        fr_st<S, C>(d2r + h * C, fr_ld<S, C>(si + h * C) * c2);
        int j = 1;
        for (; j + KM <= h; j += KM)
            fr_inv_pairs_l<S, C, KM>(j, nbr, cp, sp, sr, si, d1r, d1i, d2r, d2i);
        if constexpr (KM == 4) {
            if (j + 2 <= h) {
                fr_inv_pairs_l<S, C, 2>(j, nbr, cp, sp, sr, si, d1r, d1i, d2r, d2i);
                j += 2;
            }
        }
        for (; j < h; ++j)
            fr_inv_pairs_l<S, C, 1>(j, nbr, cp, sp, sr, si, d1r, d1i, d2r, d2i);
    }
}

// the memory passes after the first 3 stages: (first stage, fused = 2 stages) and each one's group size (points)
struct FrLanePass { int pass; bool fused; int group; };
template <bool FUSE>
static inline int fr_lane_plan(int nbr_bits, bool inverse, FrLanePass *_Nonnull out) {
    int n = 0;
    if (!inverse) {
        for (int p = 3; p < nbr_bits; ) {
            if (FUSE && p + 1 < nbr_bits) { out[n++] = { p, true, 4 << p }; p += 2; }
            else { out[n++] = { p, false, 2 << p }; p += 1; }
        }
    } else {
        for (int p = nbr_bits - 1; p >= 3; ) {
            if (FUSE && p - 1 >= 3) { out[n++] = { p, true, 2 << p }; p -= 2; }   // stages P, P-1: groups of 2^(P+1)
            else { out[n++] = { p, false, 2 << p }; p -= 1; }
        }
    }
    return n;
}

// FFTReal<T>::do_fft for T = C lanes of S, N >= 32
template <class S, int C, class TW>
inline void fr_fft_lanes(const S *_Nonnull x, S *_Nonnull f, int N, int nbr_bits, const int *_Nonnull lut, S *_Nonnull buffer_ptr,
                         const TW *_Nonnull tw) {
    constexpr int KM = 8 / C;
    constexpr bool FUSE = FFTREAL_LANES_FUSE && C >= 4;                   // float2: the single pass already fills 8 floats (4 bases), fused was 10-18 % slower
    FrLanePass plan[32];
    const int npass = fr_lane_plan<FUSE>(nbr_bits, false, plan);          // memory passes (each swaps the buffers)
    S *sf;
    S *df;
    if (!(npass & 1)) {                                                   // an even number of swaps: start in f
        df = buffer_ptr;
        sf = f;
    } else {
        df = f;
        sf = buffer_ptr;
    }
    fr_fwd_first3_l<S, C, KM>(x, sf, N, lut);
    auto run = [&](const FrLanePass &q, const S *src, S *dst, int i0, int i1) {
        if constexpr (FUSE) { if (q.fused) { fr_fwd_fused2_l<S, C>(src, dst, i0, i1, q.pass, tw); return; } }
        fr_fwd_single_l<S, C>(src, dst, i0, i1, q.pass, tw);
    };
    // cache blocking: the leading passes whose groups fit one block run depth-first, block by block
    const int blk = FFTREAL_LANES_BLOCK_BYTES ? std::max(1, (int)(FFTREAL_LANES_BLOCK_BYTES / (int)(C * sizeof(S)))) : 0;
    int nloc = 0;
    if (blk > 0 && blk < N) while (nloc < npass && plan[nloc].group <= blk) ++nloc;
    if (nloc > 0) {
        for (int b0 = 0; b0 < N; b0 += blk) {
            S *s_ = sf, *d_ = df;
            for (int k = 0; k < nloc; ++k) { run(plan[k], s_, d_, b0, b0 + blk); S *t = d_; d_ = s_; s_ = t; }
        }
        if (nloc & 1) { S *t = df; df = sf; sf = t; }
    }
    for (int k = nloc; k < npass; ++k) {
        run(plan[k], sf, df, 0, N);
        S *t = df; df = sf; sf = t;
    }
}

// FFTReal<T>::do_ifft for T = C lanes of S, N >= 32
template <class S, int C, class TW>
inline void fr_ifft_lanes(S *_Nonnull f, S *_Nonnull x, int N, int nbr_bits, const int *_Nonnull lut, S *_Nonnull buffer_ptr,
                          const TW *_Nonnull tw, bool do_scale) {
    constexpr int KM = 8 / C;
    constexpr bool FUSE = FFTREAL_LANES_FUSE && C >= 4;
    const S mul = do_scale ? S(1) / (S)N : S(1);
    FrLanePass plan[32];
    const int npass = fr_lane_plan<FUSE>(nbr_bits, true, plan);
    // the last 3 stages are fused into fr_inv_last3_l (fr_ifft's parity rule): the passes before end in the scratch buffer, never in x;
    // the first pass reads f and writes d0, then the passes alternate between d1 and d0 (f is never written)
    S *d0, *d1;
    if (npass & 1) { d0 = buffer_ptr; d1 = x; } else { d0 = x; d1 = buffer_ptr; }
    const S *srcs[32]; S *dsts[32];
    {
        const S *s_ = f; S *d_ = d0;
        for (int k = 0; k < npass; ++k) {
            srcs[k] = s_; dsts[k] = d_;
            s_ = d_; d_ = (k == 0) ? d1 : (S *)srcs[k];               // alternate between the two scratch buffers
        }
    }
    auto run = [&](const FrLanePass &q, const S *src, S *dst, int i0, int i1) {
        if constexpr (FUSE) { if (q.fused) { fr_inv_fused2_l<S, C>(src, dst, i0, i1, q.pass, tw); return; } }
        fr_inv_single_l<S, C>(src, dst, i0, i1, q.pass, tw);
    };
    // cache blocking: the trailing passes whose groups fit one block run depth-first
    const int blk = FFTREAL_LANES_BLOCK_BYTES ? std::max(1, (int)(FFTREAL_LANES_BLOCK_BYTES / (int)(C * sizeof(S)))) : 0;
    int kloc = npass;
    if (blk > 0 && blk < N) while (kloc > 0 && plan[kloc - 1].group <= blk) --kloc;
    for (int k = 0; k < kloc; ++k) run(plan[k], srcs[k], dsts[k], 0, N);
    if (kloc < npass)
        for (int b0 = 0; b0 < N; b0 += blk)
            for (int k = kloc; k < npass; ++k) run(plan[k], srcs[k], dsts[k], b0, b0 + blk);
    const S *last = npass ? dsts[npass - 1] : f;
    fr_inv_last3_l<S, C, KM>(last, x, N, lut, mul);
}

template <class TW> inline void do_fft_simd_f2_impl(const float* _Nonnull x, float* _Nonnull f, int N, int nbr_bits,
                       const int* _Nonnull bit_rev_lut, float* _Nonnull buffer_ptr,
                       const TW* _Nonnull twiddle_cache) {
    fr_fft_lanes<float, 2>(x, f, N, nbr_bits, bit_rev_lut, buffer_ptr, twiddle_cache);
}
template <class TW> inline void do_fft_simd_f4_impl(const float* _Nonnull x, float* _Nonnull f, int N, int nbr_bits,
                       const int* _Nonnull bit_rev_lut, float* _Nonnull buffer_ptr,
                       const TW* _Nonnull twiddle_cache) {
    fr_fft_lanes<float, 4>(x, f, N, nbr_bits, bit_rev_lut, buffer_ptr, twiddle_cache);
}
template <class TW> inline void do_fft_simd_f8_impl(const float* _Nonnull x, float* _Nonnull f, int N, int nbr_bits,
                       const int* _Nonnull bit_rev_lut, float* _Nonnull buffer_ptr,
                       const TW* _Nonnull twiddle_cache) {
    fr_fft_lanes<float, 8>(x, f, N, nbr_bits, bit_rev_lut, buffer_ptr, twiddle_cache);
}
template <class TW> inline void do_fft_simd_d2_impl(const double* _Nonnull x, double* _Nonnull f, int N, int nbr_bits,
                       const int* _Nonnull bit_rev_lut, double* _Nonnull buffer_ptr,
                       const TW* _Nonnull twiddle_cache) {
    fr_fft_lanes<double, 2>(x, f, N, nbr_bits, bit_rev_lut, buffer_ptr, twiddle_cache);
}
template <class TW> inline void do_fft_simd_d4_impl(const double* _Nonnull x, double* _Nonnull f, int N, int nbr_bits,
                       const int* _Nonnull bit_rev_lut, double* _Nonnull buffer_ptr,
                       const TW* _Nonnull twiddle_cache) {
    fr_fft_lanes<double, 4>(x, f, N, nbr_bits, bit_rev_lut, buffer_ptr, twiddle_cache);
}
template <class TW> inline void do_ifft_simd_f2_impl(float* _Nonnull f, float* _Nonnull x, int N,
                        int nbr_bits, const int* _Nonnull bit_rev_lut,
                        float* _Nonnull buffer_ptr,
                        const TW* _Nonnull twiddle_cache,
                        bool do_scale) {
    fr_ifft_lanes<float, 2>(f, x, N, nbr_bits, bit_rev_lut, buffer_ptr, twiddle_cache, do_scale);
}
template <class TW> inline void do_ifft_simd_f4_impl(float* _Nonnull f, float* _Nonnull x, int N,
                        int nbr_bits, const int* _Nonnull bit_rev_lut,
                        float* _Nonnull buffer_ptr,
                        const TW* _Nonnull twiddle_cache,
                        bool do_scale) {
    fr_ifft_lanes<float, 4>(f, x, N, nbr_bits, bit_rev_lut, buffer_ptr, twiddle_cache, do_scale);
}
template <class TW> inline void do_ifft_simd_f8_impl(float* _Nonnull f, float* _Nonnull x, int N,
                        int nbr_bits, const int* _Nonnull bit_rev_lut,
                        float* _Nonnull buffer_ptr,
                        const TW* _Nonnull twiddle_cache,
                        bool do_scale) {
    fr_ifft_lanes<float, 8>(f, x, N, nbr_bits, bit_rev_lut, buffer_ptr, twiddle_cache, do_scale);
}
template <class TW> inline void do_ifft_simd_d2_impl(double* _Nonnull f, double* _Nonnull x, int N,
                        int nbr_bits, const int* _Nonnull bit_rev_lut,
                        double* _Nonnull buffer_ptr,
                        const TW* _Nonnull twiddle_cache,
                        bool do_scale) {
    fr_ifft_lanes<double, 2>(f, x, N, nbr_bits, bit_rev_lut, buffer_ptr, twiddle_cache, do_scale);
}
template <class TW> inline void do_ifft_simd_d4_impl(double* _Nonnull f, double* _Nonnull x, int N,
                        int nbr_bits, const int* _Nonnull bit_rev_lut,
                        double* _Nonnull buffer_ptr,
                        const TW* _Nonnull twiddle_cache,
                        bool do_scale) {
    fr_ifft_lanes<double, 4>(f, x, N, nbr_bits, bit_rev_lut, buffer_ptr, twiddle_cache, do_scale);
}

} // namespace fft_simd_helpers

