//! Phase-vocoder time-stretch and pitch-shift for the StemLoop mod.
//!
//! Both reuse the crate's STFT/iSTFT. Time-stretch changes the length while
//! holding pitch (propagating each bin's instantaneous phase onto a longer or
//! shorter synthesis hop); pitch-shift time-stretches by the pitch ratio and
//! resamples back to the original length. All compute in `f64`; callers work in
//! `f32` and run one channel at a time.

use std::f64::consts::TAU;

use rustfft::num_complex::Complex;

use crate::Dsp;

/// FFT length for the phase vocoder.
const NFFT: usize = 2048;
/// Analysis hop (75% overlap).
const HOP: usize = 512;

/// Time-stretch `mono` by `ratio`: output length is about `len * ratio`, pitch
/// preserved. `ratio > 1` lengthens (slower), `< 1` shortens (faster).
#[must_use]
pub fn time_stretch(mono: &[f64], ratio: f64) -> Vec<f64> {
    if !ratio.is_finite() || ratio <= 0.0 || mono.len() < NFFT * 2 || (ratio - 1.0).abs() < 1e-4 {
        return mono.to_vec();
    }
    let dsp = Dsp::with_nfft(NFFT);
    let (z, f, t_count) = dsp.stft_row(mono, HOP);
    let hop_s = ((HOP as f64) * ratio).round().max(1.0) as usize;
    // Expected phase advance per analysis hop, for each bin.
    let omega: Vec<f64> = (0..f)
        .map(|k| TAU * k as f64 * HOP as f64 / NFFT as f64)
        .collect();

    let mut out = vec![Complex::new(0.0, 0.0); f * t_count];
    let mut prev_phase = vec![0.0_f64; f];
    let mut synth_phase = vec![0.0_f64; f];
    // First frame keeps its phase; it seeds the accumulators.
    for k in 0..f {
        let c = z[k * t_count];
        prev_phase[k] = c.arg();
        synth_phase[k] = c.arg();
        out[k * t_count] = c;
    }
    for t in 1..t_count {
        for k in 0..f {
            let c = z[k * t_count + t];
            let phase = c.arg();
            // Deviation from the expected advance, wrapped to (-pi, pi]: the bin's
            // true instantaneous frequency.
            let mut dphi = phase - prev_phase[k] - omega[k];
            dphi -= TAU * (dphi / TAU).round();
            let inst = omega[k] + dphi;
            synth_phase[k] += inst * ratio; // advance by the synthesis hop
            prev_phase[k] = phase;
            out[k * t_count + t] = Complex::from_polar(c.norm(), synth_phase[k]);
        }
    }
    let out_len = ((mono.len() as f64) * ratio).round() as usize;
    dsp.istft_row(&out, t_count, hop_s, out_len)
}

/// Linear-interpolated resample by `factor`: output is `len / factor` samples.
fn resample(x: &[f64], factor: f64) -> Vec<f64> {
    if !factor.is_finite() || factor <= 0.0 || x.is_empty() {
        return x.to_vec();
    }
    let out_len = ((x.len() as f64) / factor).floor() as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = i as f64 * factor;
        let j = pos.floor() as usize;
        let frac = pos - j as f64;
        let a = x[j];
        let b = if j + 1 < x.len() { x[j + 1] } else { a };
        out.push(a + (b - a) * frac);
    }
    out
}

/// Pitch-shift `mono` by `semitones`, preserving length. Positive is up.
#[must_use]
pub fn pitch_shift(mono: &[f64], semitones: f64) -> Vec<f64> {
    if !semitones.is_finite() || semitones.abs() < 1e-4 || mono.len() < NFFT * 2 {
        return mono.to_vec();
    }
    let ratio = 2f64.powf(semitones / 12.0);
    // Stretch by the pitch ratio, then play it back `ratio` times faster: the
    // length returns to the original and the pitch scales by `ratio`.
    let stretched = time_stretch(mono, ratio);
    resample(&stretched, ratio)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    fn sine(freq: f64, rate: u32, n: usize) -> Vec<f64> {
        (0..n)
            .map(|i| (2.0 * PI * freq * i as f64 / f64::from(rate)).sin())
            .collect()
    }

    /// Upward zero-crossings per second -- a cheap pitch estimate.
    fn freq_of(x: &[f64], rate: u32) -> f64 {
        let crossings = (1..x.len()).filter(|&i| x[i - 1] <= 0.0 && x[i] > 0.0).count();
        crossings as f64 * f64::from(rate) / x.len() as f64
    }

    /// Stretching by 2x roughly doubles the length and keeps the pitch.
    #[test]
    fn stretch_doubles_length_keeps_pitch() {
        let rate = 44_100;
        let x = sine(220.0, rate, rate as usize); // 1 s
        let y = time_stretch(&x, 2.0);
        let r = y.len() as f64 / x.len() as f64;
        assert!((r - 2.0).abs() < 0.05, "length ratio {r}");
        assert!((freq_of(&y, rate) - 220.0).abs() < 8.0, "freq {}", freq_of(&y, rate));
    }

    /// Pitching up an octave roughly doubles the frequency, same length.
    #[test]
    fn pitch_up_octave_doubles_freq() {
        let rate = 44_100;
        let x = sine(220.0, rate, rate as usize);
        let y = pitch_shift(&x, 12.0);
        let r = y.len() as f64 / x.len() as f64;
        assert!((r - 1.0).abs() < 0.05, "length ratio {r}");
        let f = freq_of(&y, rate);
        assert!((f - 440.0).abs() < 15.0, "freq {f}");
    }
}
