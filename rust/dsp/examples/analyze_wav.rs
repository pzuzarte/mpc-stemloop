//! Run the StemLoop analysis on a real WAV, off-device.
//!
//! `cargo run --example analyze_wav -- <file.wav>` -- parses a PCM or float WAV,
//! prints the detected onset count (at a few sensitivities), BPM and key. A
//! throwaway harness: a minimal RIFF reader, enough for 16/24/32-bit PCM and
//! 32-bit float, which is what the device writes.

use mpc_stemloop_dsp::analyze;

fn le16(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}
fn le32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

/// Parse a WAV into interleaved f32, returning (samples, channels, rate).
fn read_wav(path: &str) -> Result<(Vec<f32>, usize, u32), String> {
    let b = std::fs::read(path).map_err(|e| e.to_string())?;
    if b.len() < 12 || &b[0..4] != b"RIFF" || &b[8..12] != b"WAVE" {
        return Err("not a RIFF/WAVE file".into());
    }
    let (mut fmt, mut rate, mut channels, mut bits) = (0u16, 0u32, 0u16, 0u16);
    let mut data: Option<(usize, usize)> = None;
    let mut p = 12;
    while p + 8 <= b.len() {
        let id = &b[p..p + 4];
        let size = le32(&b, p + 4) as usize;
        let body = p + 8;
        if id == b"fmt " && body + 16 <= b.len() {
            fmt = le16(&b, body);
            channels = le16(&b, body + 2);
            rate = le32(&b, body + 4);
            bits = le16(&b, body + 14);
        } else if id == b"data" {
            data = Some((body, size.min(b.len() - body)));
        }
        p = body + size + (size & 1); // chunks are word-aligned
    }
    let (off, len) = data.ok_or("no data chunk")?;
    let ch = channels.max(1) as usize;
    let mut out = Vec::new();
    match (fmt, bits) {
        (3, 32) => {
            for c in b[off..off + len].chunks_exact(4) {
                out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
        }
        (1, 16) => {
            for c in b[off..off + len].chunks_exact(2) {
                out.push(f32::from(i16::from_le_bytes([c[0], c[1]])) / 32768.0);
            }
        }
        (1, 24) => {
            for c in b[off..off + len].chunks_exact(3) {
                let v = (i32::from(c[0]) << 8 | i32::from(c[1]) << 16 | i32::from(c[2]) << 24) >> 8;
                out.push(v as f32 / 8_388_608.0);
            }
        }
        (1, 32) => {
            for c in b[off..off + len].chunks_exact(4) {
                out.push(i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32 / 2_147_483_648.0);
            }
        }
        _ => return Err(format!("unsupported format {fmt} / {bits}-bit")),
    }
    Ok((out, ch, rate))
}

fn main() {
    let path = std::env::args().nth(1).expect("usage: analyze_wav <file.wav>");
    let (audio, channels, rate) = read_wav(&path).expect("read wav");
    let mono = analyze::to_mono(&audio, channels);
    let dur = mono.len() as f64 / f64::from(rate);
    println!("file: {path}");
    println!("  {channels} ch, {rate} Hz, {:.3} s, {} mono frames", dur, mono.len());

    for sens in [0.4_f32, 0.55, 0.7, 0.85] {
        let pos = analyze::onsets(&mono, rate, sens);
        let secs: Vec<String> = pos
            .iter()
            .map(|&p| format!("{:.2}", f64::from(p) / f64::from(rate)))
            .collect();
        println!(
            "  onsets @ sens {sens:.2}: {} slices  [{}]",
            pos.len(),
            secs.join(" ")
        );
    }

    let grid = analyze::grid_slices(&mono, rate);
    let gsecs: Vec<String> = grid
        .iter()
        .map(|&p| format!("{:.2}", f64::from(p) / f64::from(rate)))
        .collect();
    println!("  BEAT GRID: {} slices  [{}]", grid.len(), gsecs.join(" "));

    let a = analyze::analyze(&mono, rate);
    println!("  BPM: {:.1}   half: {:.1}   key: {}", a.bpm, a.bpm / 2.0, a.key);
}
