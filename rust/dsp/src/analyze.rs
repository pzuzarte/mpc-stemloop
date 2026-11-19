//! Loop analysis for the StemLoop mod: onset slicing, tempo, and key.
//!
//! All three read the selected loop's audio and run on the host CPU with the
//! same `rustfft` plans the stem pipeline uses. None of them loads a model, so
//! they cost almost nothing in storage or memory next to the ONNX net.
//!
//! * [`onsets`] -- transient positions (in frames) for a clean auto-chop,
//!   derived from spectral flux with an adaptive threshold.
//! * [`analyze`] -- a loop's estimated tempo and musical key, for display.
//!
//! The inputs are the interleaved `f32` the SDK hands back from a selection;
//! [`to_mono`] folds them to the `f64` these routines compute in.

use crate::Dsp;

/// FFT length for onset / tempo analysis (good time resolution).
const ONSET_NFFT: usize = 2048;
/// Hop for onset / tempo analysis (~11.6 ms at 44.1 kHz).
const ONSET_HOP: usize = 512;
/// FFT length for chroma / key analysis (good low-frequency resolution).
const CHROMA_NFFT: usize = 8192;
/// Hop for chroma / key analysis.
const CHROMA_HOP: usize = 4096;
/// The app keeps at most this many slices on a sample.
const MAX_SLICES: usize = 128;
/// A sane ceiling on auto-chop slices so a noisy loop does not flood the view.
const SLICE_CAP: usize = 64;

/// Pitch-class names, index 0 = C.
const NOTE_NAMES: [&str; 12] = [
    "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
];

/// Krumhansl-Schmuckler major key profile (tonic at index 0).
const MAJOR_PROFILE: [f64; 12] = [
    6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88,
];
/// Krumhansl-Schmuckler minor key profile (tonic at index 0).
const MINOR_PROFILE: [f64; 12] = [
    6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17,
];

/// A loop's estimated tempo and key, for on-screen display.
#[derive(Clone, Debug, PartialEq)]
pub struct Analysis {
    /// Estimated tempo in beats per minute.
    pub bpm: f32,
    /// Estimated key, e.g. `"C"` (major) or `"Am"` (minor).
    pub key: String,
}

/// Fold interleaved samples to a mono `f64` row (an average of the channels).
#[must_use]
pub fn to_mono(interleaved: &[f32], channels: usize) -> Vec<f64> {
    if channels <= 1 {
        return interleaved.iter().map(|&v| f64::from(v)).collect();
    }
    let frames = interleaved.len() / channels;
    let mut mono = Vec::with_capacity(frames);
    let scale = 1.0 / channels as f64;
    for frame in 0..frames {
        let base = frame * channels;
        let mut sum = 0.0_f64;
        for c in 0..channels {
            sum += f64::from(interleaved[base + c]);
        }
        mono.push(sum * scale);
    }
    mono
}

/// Per-frame magnitude spectrum of `mono`, as `(frames, bins)` row-major.
fn magnitudes(dsp: &Dsp, mono: &[f64], hop: usize, bins: usize) -> (Vec<f64>, usize) {
    let (z, f, t_count) = dsp.stft_row(mono, hop);
    let bins = bins.min(f);
    let mut mag = vec![0.0_f64; t_count * bins];
    for t in 0..t_count {
        for bin in 0..bins {
            mag[t * bins + bin] = z[bin * t_count + t].norm();
        }
    }
    (mag, t_count)
}

/// Spectral-flux onset envelope: positive magnitude change summed over bins.
fn flux_envelope(mag: &[f64], frames: usize, bins: usize) -> Vec<f64> {
    let mut env = vec![0.0_f64; frames];
    for t in 1..frames {
        let mut sum = 0.0_f64;
        for bin in 0..bins {
            let diff = mag[t * bins + bin] - mag[(t - 1) * bins + bin];
            if diff > 0.0 {
                sum += diff;
            }
        }
        env[t] = sum;
    }
    let peak = env.iter().copied().fold(0.0_f64, f64::max);
    if peak > 0.0 {
        for v in &mut env {
            *v /= peak;
        }
    }
    env
}

/// Onset positions (in frames) for an auto-chop of `mono`, sorted and starting
/// at 0. `sensitivity` in `0.0..=1.0` trades fewer, surer cuts for more cuts.
///
/// Returns at least `[0]`; callers treat a single boundary as "no transients".
#[must_use]
pub fn onsets(mono: &[f64], rate: u32, sensitivity: f32) -> Vec<u32> {
    let total = u32::try_from(mono.len()).unwrap_or(u32::MAX);
    if mono.len() < ONSET_NFFT * 2 {
        return vec![0];
    }
    let dsp = Dsp::with_nfft(ONSET_NFFT);
    let (mag, frames) = magnitudes(&dsp, mono, ONSET_HOP, ONSET_NFFT / 2);
    let bins = ONSET_NFFT / 2;
    let env = flux_envelope(&mag, frames, bins);

    // Adaptive threshold: a local mean times a sensitivity-driven factor. More
    // sensitivity lowers the factor, so more peaks clear it.
    let sens = f64::from(sensitivity.clamp(0.0, 1.0));
    let factor = 1.4 + (1.0 - sens) * 2.2;
    let floor = 0.02 + (1.0 - sens) * 0.06;
    let half = 8_usize; // local-mean half-window (~0.19 s)
    let min_gap = ((f64::from(rate) * 0.05) / ONSET_HOP as f64).ceil() as usize; // ~50 ms
    let min_gap = min_gap.max(2);

    let mut positions = vec![0_u32];
    let mut last = 0_usize;
    for t in (half + 1)..frames.saturating_sub(half) {
        let lo = t - half;
        let hi = t + half;
        let mut mean = 0.0_f64;
        for v in &env[lo..=hi] {
            mean += *v;
        }
        mean /= (hi - lo + 1) as f64;
        let thr = (mean * factor + floor).max(floor);
        let is_peak = env[t] >= env[t - 1] && env[t] > env[t + 1];
        if is_peak && env[t] >= thr && (t - last) >= min_gap {
            let pos = u32::try_from(t * ONSET_HOP).unwrap_or(total).min(total - 1);
            if pos > 0 {
                positions.push(pos);
                last = t;
            }
            if positions.len() >= SLICE_CAP.min(MAX_SLICES) {
                break;
            }
        }
    }
    positions.dedup();
    positions
}

/// Sensitivity used to gather onsets for the beat grid to snap to.
const GRID_SNAP_SENS: f32 = 0.6;

/// Beat-grid slice boundaries (in frames) for a musical auto-chop.
///
/// A plain transient chop cuts on every hit, which on a melodic loop lands mid-
/// phrase and feels random. Instead this lays a grid at the detected tempo -- one
/// cut per beat -- and snaps each grid line to the nearest real transient within
/// a third of a beat, so the slices both line up with the groove and land on
/// actual hits. Far fewer, musically sensible cuts.
///
/// Returns `[0]` when the loop is too short or no tempo is found.
#[must_use]
pub fn grid_slices(mono: &[f64], rate: u32) -> Vec<u32> {
    let total = u32::try_from(mono.len()).unwrap_or(u32::MAX);
    if mono.len() < ONSET_NFFT * 2 {
        return vec![0];
    }
    let dsp = Dsp::with_nfft(ONSET_NFFT);
    let (mag, frames) = magnitudes(&dsp, mono, ONSET_HOP, ONSET_NFFT / 2);
    let env = flux_envelope(&mag, frames, ONSET_NFFT / 2);
    let bpm = estimate_bpm(&env, rate, total);
    if bpm <= 0.0 {
        return vec![0];
    }
    let beat = f64::from(rate) * 60.0 / f64::from(bpm);
    if beat < 1.0 {
        return vec![0];
    }
    let window = (beat / 3.0) as u32; // snap tolerance: +/- 1/3 beat
    let onsets = onsets(mono, rate, GRID_SNAP_SENS);
    let mut out: Vec<u32> = Vec::new();
    let mut k = 0_usize;
    loop {
        let grid = (k as f64 * beat).round();
        if grid >= f64::from(total) {
            break;
        }
        let g = grid as u32;
        // Snap the grid line to the nearest transient within the window.
        let mut best = g;
        let mut best_d = window + 1;
        for &o in &onsets {
            let d = o.abs_diff(g);
            if d <= window && d < best_d {
                best_d = d;
                best = o;
            }
        }
        out.push(best);
        k += 1;
        if out.len() >= SLICE_CAP {
            break;
        }
    }
    out.sort_unstable();
    out.dedup();
    if out.first() != Some(&0) {
        out.insert(0, 0);
    }
    out
}

/// Autocorrelation of the onset envelope at one lag (overlap-normalised).
fn acf_at(env: &[f64], lag: usize) -> f64 {
    let n = env.len();
    if lag == 0 || lag >= n {
        return 0.0;
    }
    let mut score = 0.0_f64;
    for t in lag..n {
        score += env[t] * env[t - lag];
    }
    score / (n - lag) as f64
}

/// Tempo estimate from the onset periodicity itself.
///
/// The beat period comes from the onset autocorrelation, reinforced by its
/// octaves so the true beat (energy at the beat, the half-bar and the bar) wins
/// over a sub-pattern or a lone syncopation. The loop length is used only to snap
/// a near-whole-bar loop onto its exact value -- a loop that is *not* cut to a
/// whole number of beats keeps the measured tempo, so an imperfect cut no longer
/// throws the reading off.
fn estimate_bpm(env: &[f64], rate: u32, frames_total: u32) -> f32 {
    let frame_rate = f64::from(rate) / ONSET_HOP as f64;
    let n = env.len();
    if n < 4 {
        return 0.0;
    }
    let dur = f64::from(frames_total) / f64::from(rate);
    if dur <= 0.0 {
        return 0.0;
    }
    // Reinforced autocorrelation: a true beat repeats at the beat, the half-bar
    // and the bar, so summing those lags favours it over a lone sub-pattern.
    let score = |lag: usize| {
        acf_at(env, lag) + 0.7 * acf_at(env, lag * 2) + 0.4 * acf_at(env, lag * 3)
    };

    // The whole-beat tempo the loop length implies, scored by that periodicity.
    // This is the right answer for a cleanly cut loop (an exact number of beats).
    let mut len_bpm = 0.0_f64;
    let mut len_score = f64::NEG_INFINITY;
    for beats in [2_u32, 4, 6, 8, 12, 16, 24, 32] {
        let bpm = f64::from(beats) * 60.0 / dur;
        if !(70.0..=180.0).contains(&bpm) {
            continue;
        }
        let lag = (60.0 * frame_rate / bpm).round() as usize;
        if lag == 0 || lag >= n {
            continue;
        }
        let s = score(lag);
        if s > len_score {
            len_score = s;
            len_bpm = bpm;
        }
    }

    // The measured tempo from the groove itself, independent of the cut. Folded
    // into a musical band so the octave is chosen, not left to the search bounds.
    let lag_min = (60.0 * frame_rate / 200.0).floor().max(1.0) as usize;
    let lag_max = (60.0 * frame_rate / 55.0).ceil() as usize;
    let mut acf_lag = 0_usize;
    let mut acf_score = 0.0_f64;
    for lag in lag_min..=lag_max.min(n - 1) {
        let s = score(lag);
        if s > acf_score {
            acf_score = s;
            acf_lag = lag;
        }
    }
    let mut acf_bpm = if acf_lag > 0 {
        60.0 * frame_rate / acf_lag as f64
    } else {
        0.0
    };
    while acf_bpm > 0.0 && acf_bpm < 70.0 {
        acf_bpm *= 2.0;
    }
    while acf_bpm > 160.0 {
        acf_bpm /= 2.0;
    }

    // Prefer the clean whole-beat tempo, which is usually the musician's intent;
    // fall back to the measured tempo only when the loop clearly is not cut to a
    // whole number of beats (its best whole-beat period is much weaker than the
    // groove's actual periodicity).
    if len_bpm > 0.0 && len_score >= 0.6 * acf_score {
        len_bpm as f32
    } else {
        acf_bpm as f32
    }
}

/// Pearson correlation of two length-12 vectors.
fn correlate(a: &[f64; 12], b: &[f64; 12]) -> f64 {
    let mean_a = a.iter().sum::<f64>() / 12.0;
    let mean_b = b.iter().sum::<f64>() / 12.0;
    let mut num = 0.0_f64;
    let mut da = 0.0_f64;
    let mut db = 0.0_f64;
    for i in 0..12 {
        let xa = a[i] - mean_a;
        let xb = b[i] - mean_b;
        num += xa * xb;
        da += xa * xa;
        db += xb * xb;
    }
    let den = (da * db).sqrt();
    if den > 0.0 { num / den } else { 0.0 }
}

/// Estimate the key of `mono` as a pitch class plus major/minor, via a chroma
/// vector correlated against the Krumhansl profiles.
fn estimate_key(mono: &[f64], rate: u32) -> String {
    if mono.len() < CHROMA_NFFT {
        return "--".to_string();
    }
    let dsp = Dsp::with_nfft(CHROMA_NFFT);
    let bins = CHROMA_NFFT / 2;
    let (mag, frames) = magnitudes(&dsp, mono, CHROMA_HOP, bins);
    let mut chroma = [0.0_f64; 12];
    let mut bass = [0.0_f64; 12]; // log-summed bass-fundamental band
    let mut low_energy = 0.0_f64; // raw energy in the bass-fundamental band
    let mut full_energy = 0.0_f64; // raw energy across the pitched band
    let bin_hz = f64::from(rate) / CHROMA_NFFT as f64;
    for t in 0..frames {
        // Accumulate this frame on its own, then add it normalised, so each
        // time-frame votes equally: a loud snare frame cannot outweigh the many
        // quieter frames where the pitched instruments sustain the key.
        let mut frame = [0.0_f64; 12];
        for bin in 1..bins {
            let freq = bin as f64 * bin_hz;
            // Focus on the band where bass, guitar and vocals sit; above this is
            // mostly cymbals and broadband drum energy that muddies the chroma.
            if !(65.0..=1500.0).contains(&freq) {
                continue;
            }
            let m = mag[t * bins + bin];
            let midi = 69.0 + 12.0 * (freq / 440.0).log2();
            let pc = (midi.round() as i64).rem_euclid(12) as usize;
            frame[pc] += m;
            full_energy += m;
            // The bass / low-mid band, log-compressed so the sustained bass note
            // shapes it rather than a loud kick transient.
            if freq <= 300.0 {
                bass[pc] += (1.0 + m).ln();
                low_energy += m;
            }
        }
        let sum: f64 = frame.iter().sum();
        if sum > 0.0 {
            for pc in 0..12 {
                chroma[pc] += frame[pc] / sum;
            }
        }
    }
    let total: f64 = chroma.iter().sum();
    if total <= 0.0 {
        return "--".to_string();
    }
    for v in &mut chroma {
        *v /= total;
    }

    let mut best_score = f64::NEG_INFINITY;
    let mut best_tonic = 0_usize;
    let mut best_minor = false;
    for tonic in 0..12 {
        let mut maj = [0.0_f64; 12];
        let mut min = [0.0_f64; 12];
        for i in 0..12 {
            let src = (i + 12 - tonic) % 12;
            maj[i] = MAJOR_PROFILE[src];
            min[i] = MINOR_PROFILE[src];
        }
        let maj_score = correlate(&chroma, &maj);
        if maj_score > best_score {
            best_score = maj_score;
            best_tonic = tonic;
            best_minor = false;
        }
        let min_score = correlate(&chroma, &min);
        if min_score > best_score {
            best_score = min_score;
            best_tonic = tonic;
            best_minor = true;
        }
    }
    // Resolve the relative major/minor ambiguity (Krumhansl readily confuses the
    // two, which share every note) by the bassline: the real root is whichever of
    // the relative pair the low band settles on. The relative of a minor key is 3
    // semitones up; of a major key, 3 down.
    let (rel_tonic, rel_minor) = if best_minor {
        ((best_tonic + 3) % 12, false)
    } else {
        ((best_tonic + 9) % 12, true)
    };
    // Break only the relative tie (not the whole key): of the two candidates that
    // share every note, the one the bassline emphasises is the tonic. Comparing
    // just these two low notes sidesteps the kick, whose own pitch would derail a
    // global root search. Gated on the low band carrying real energy, so a tone
    // with no bass (its sub-fundamental leakage) never triggers a swap.
    let has_bass = full_energy > 0.0 && low_energy / full_energy > 0.04;
    if has_bass && bass[rel_tonic] > bass[best_tonic] {
        best_tonic = rel_tonic;
        best_minor = rel_minor;
    }

    let mut key = NOTE_NAMES[best_tonic].to_string();
    if best_minor {
        key.push('m');
    }
    key
}

/// Estimate just the tempo of a mono loop (for the loop-fitting tool).
#[must_use]
pub fn tempo(mono: &[f64], rate: u32) -> f32 {
    let frames_total = u32::try_from(mono.len()).unwrap_or(u32::MAX);
    if mono.len() < ONSET_NFFT * 2 {
        return 0.0;
    }
    let dsp = Dsp::with_nfft(ONSET_NFFT);
    let bins = ONSET_NFFT / 2;
    let (mag, frames) = magnitudes(&dsp, mono, ONSET_HOP, bins);
    let env = flux_envelope(&mag, frames, bins);
    estimate_bpm(&env, rate, frames_total)
}

/// Estimate the tempo and key of a mono loop.
#[must_use]
pub fn analyze(mono: &[f64], rate: u32) -> Analysis {
    let frames_total = u32::try_from(mono.len()).unwrap_or(u32::MAX);
    let bpm = if mono.len() >= ONSET_NFFT * 2 {
        let dsp = Dsp::with_nfft(ONSET_NFFT);
        let bins = ONSET_NFFT / 2;
        let (mag, frames) = magnitudes(&dsp, mono, ONSET_HOP, bins);
        let env = flux_envelope(&mag, frames, bins);
        estimate_bpm(&env, rate, frames_total)
    } else {
        0.0
    };
    Analysis {
        bpm,
        key: estimate_key(mono, rate),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    /// A click train at a known period yields onsets near that period.
    #[test]
    fn onsets_find_a_click_train() {
        let rate = 44_100_u32;
        let period = rate as usize / 4; // 4 clicks per second
        let mut x = vec![0.0_f64; rate as usize]; // 1 s
        let mut at = 0;
        while at < x.len() {
            for k in 0..64.min(x.len() - at) {
                x[at + k] = if k < 8 { 1.0 } else { 0.0 };
            }
            at += period;
        }
        let pos = onsets(&x, rate, 0.5);
        // First boundary is 0; expect at least a few clicks detected.
        assert_eq!(pos[0], 0);
        assert!(pos.len() >= 3, "found {} onsets", pos.len());
    }

    /// A steady 120 BPM click gives a beat grid of ~half-second slices.
    #[test]
    fn beat_grid_follows_the_tempo() {
        let rate = 44_100_u32;
        let beat = rate as usize / 2; // 0.5 s = 120 BPM
        let mut x = vec![0.0_f64; rate as usize * 4]; // 4 s
        let mut at = 0;
        while at < x.len() {
            for k in 0..64.min(x.len() - at) {
                x[at + k] = if k < 8 { 1.0 } else { 0.0 };
            }
            at += beat;
        }
        let grid = grid_slices(&x, rate);
        assert_eq!(grid[0], 0);
        assert!(grid.len() >= 4, "grid had {} slices", grid.len());
        // Consecutive slices are about one beat apart.
        let step = i64::from(grid[1]) - i64::from(grid[0]);
        assert!(
            (step - beat as i64).abs() < beat as i64 / 3,
            "step {step} not near {beat}"
        );
    }

    /// A pure A440 tone is read as an A-rooted key.
    #[test]
    fn key_of_a440_is_a() {
        let rate = 44_100_u32;
        let n = rate as usize * 2;
        let x: Vec<f64> = (0..n)
            .map(|i| (2.0 * PI * 440.0 * i as f64 / f64::from(rate)).sin())
            .collect();
        let key = estimate_key(&x, rate);
        assert!(key.starts_with('A'), "key was {key}");
    }

    /// A D-minor triad rooted on a low D reads as D minor, not its relative F
    /// major -- the bass tie-breaker resolves the shared-note ambiguity.
    #[test]
    fn dm_triad_over_low_d_is_minor() {
        let rate = 44_100_u32;
        let n = rate as usize * 2;
        // D3 (bass) + F3 + A3: the notes of a Dm chord, rooted on D.
        let freqs = [146.83_f64, 174.61, 220.0];
        let x: Vec<f64> = (0..n)
            .map(|i| {
                freqs
                    .iter()
                    .map(|f| (2.0 * PI * f * i as f64 / f64::from(rate)).sin())
                    .sum::<f64>()
                    / 3.0
            })
            .collect();
        assert_eq!(estimate_key(&x, rate), "Dm");
    }

    /// Mono folding averages channels and halves the length for stereo.
    #[test]
    fn to_mono_folds_stereo() {
        let stereo = [1.0_f32, -1.0, 0.5, 0.5];
        let mono = to_mono(&stereo, 2);
        assert_eq!(mono.len(), 2);
        assert!((mono[0] - 0.0).abs() < 1e-9);
        assert!((mono[1] - 0.5).abs() < 1e-9);
    }
}
