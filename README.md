<b>FFTReal v3.0</b>   --  The most optimized and versatile simd entrinsics vector or scalar 
                     forward/inverse FFT real/complex transform developed by the inventor 
                     of MacAmp and Winamp
 
<b>NEW (v3.0)</b> Proper credentials added to the Pascal reference that the method is based off. But has been since upgraded a little ;)
       @reference fftreal.pas © 1999 Laurent de Soras e-mail: ldesoras@club-internet.fr
  @location https://www.musicdsp.org/en/latest/Analysis/82-fft-classes-in-c-and-object-pascal.html  
  
<b>v2.8:</b> Super optimized to match vDSP performance, and more accurate than Apple's vDSP comparing to DFT reference.
                   Added shared tables to reduce footprint in multiple use within same code tree. Added
                   F2/D2/F4/D4 optimizations using vector F8/D8, same technique as for scalars F1/D1 before that,
                   pffft's style

How to reach me: 
            Dmitry Boldyrev <subband@gmail.com> or 
                            <subband@protonmail.com>

This is the best (fastest, most precise and best sounding) real FFT/iFFT transform available 
in existence! I have gone through at least 10, and kept upgrading until I found this 
one, so I arranged it into a templated class that suports base types like float and double
as well as simd vectors like simd_float8, simd_double4, which can be specified as a template
parameter T. 

<img width="929" height="376" alt="image" src="https://github.com/user-attachments/assets/fa80ad05-ae55-4db1-8151-17efdea90225" />

<img width="1280" height="276" alt="image" src="https://github.com/user-attachments/assets/176be783-1690-4003-a5f6-2cecdb0ce218" />

<img width="849" height="282" alt="image" src="https://github.com/user-attachments/assets/c5590891-884c-4d63-8f17-e1174a521f28" />

This is what I am using for now in all of my audio projects instead of AVFFT, PFFFT,
etc. It is by far the best sounding and precise FFT algorithm I found. Now, go make some awesome
audio apps! 
      // compute_fft_size() is an inline const function in your class
     
      const int fft_size = compute_fft_size(1024); 
      { 
            // Delcare instance of FFTReal
            FFTReal<simd_double2> fft(fft_size);

            fft.real_fft(data_in, data_out);
            
            // ... process data_out here ...
            
            // 3rd parameter optional, true = scale by 1/length, 
            // omitted or false = don't scale
            
            fft.real_ifft(data_out, data_in, true); 
      }
      
This style of initialization was not possible the way class was setup before (static),
which required maximum FFT size initialization. Well, enjoy the world's best FFT class
in the world! =)

Dmitry <subband@protonmail.com>
