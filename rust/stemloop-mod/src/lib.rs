//! StemLoop -- an MPC Sample mod: a small toolkit on the Sample page.
//!
//! SHIFT + DATA opens a menu; the DATA encoder scrolls it and a DATA press runs
//! the highlighted tool. Three tools share one host DSP core (no extra models):
//!
//! * Stem Split -- separate the selected loop into four stems (drums / bass /
//!   other / vocals) and write each to its own free pad via the app's Extract.
//!   Runs the real engine (`mpc_stemloop_engine`): host STFT + ONNX net + iSTFT,
//!   on an SDK `Task` worker so the UI never blocks.
//! * Auto-Chop -- slice the loop on detected transients (spectral flux) and
//!   write the slice markers through the app's own Chop calls, far cleaner than
//!   the stock threshold chop.
//! * BPM + Key -- estimate the loop's tempo and musical key and show them on the
//!   status line and banner (the Sample page shows neither on its own).
//!
//! On-screen notices (a banner + short messages) are drawn in `on_paint` on the
//! UI thread -- no background repaint pump (an earlier pump raced the app's
//! renderer at Extract and crashed it).
//!
//! Nothing here may panic -- a panic in a preloaded library aborts the sampler.

#![deny(clippy::panic, clippy::todo, clippy::unimplemented)]

mod live;

use std::sync::Mutex;

use core::ffi::CStr;

use mpc_sample_sdk::image;
use mpc_sample_sdk::platform::{clock, extract, page, pads, selection, slice, status};
use mpc_sample_sdk::render::{RenderJob, RenderOutput};
use mpc_sample_sdk::task::{Task, TaskError};
use mpc_sample_sdk::{
    ButtonEvent, ButtonFlow, EncoderEvent, EncoderFlow, Mod, PaintEvent, draw, sites,
};
use mpc_stemloop_dsp::{analyze, pv};
use mpc_stemloop_engine::{Engine, SR};

/// DATA / encoder-push key code (see SDK docs/02-buttons.md).
const KEY_DATA: u32 = 0x6f;
/// CHOP button key code; replaying it toggles the chop view.
const KEY_CHOP: u8 = 0x4b;
/// Our render-job kind tag for the split worker.
const KIND_SPLIT: i32 = 0;
/// The four demucs stems, in order, as Extract pad names.
const STEMS: [&CStr; 4] = [c"Drums", c"Bass", c"Other", c"Vocals"];
/// Longest loop (seconds) the split processes; longer input is truncated.
const MAX_SECS: usize = 8;
/// Largest model bucket we ship = the chunk window for longer loops.
const WINDOW_SECS: usize = 4;
/// Longest span (seconds) the analysis tools read, to bound UI-thread work.
const ANALYZE_MAX_SECS: usize = 30;
/// How long (ms) a one-shot notice (not the running banner) stays on screen.
const NOTICE_MS: i64 = 4000;
/// How long (ms) after a split we watch for the chop view, to leave it.
const CHOP_EXIT_MS: i64 = 4000;
/// How long (ms) we wait for the chop view to open before writing slices.
const CHOP_SET_MS: i64 = 4000;
/// How long (ms) the tool menu stays open without input.
const MENU_MS: i64 = 6000;
/// How long (ms) the startup banner stays on screen.
const STARTUP_MS: i64 = 3000;

/// The tools in the menu, in display order.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Tool {
    Split,
    Chop,
    Analyze,
    Fit,
    Declick,
    Pitch,
    Stretch,
    Reloop,
    Mods,
}

/// The menu entries: a tool and its label.
const TOOLS: [(Tool, &str); 9] = [
    (Tool::Split, "Stem Split"),
    (Tool::Chop, "Auto-Chop"),
    (Tool::Analyze, "BPM + Key"),
    (Tool::Fit, "Fit Loop"),
    (Tool::Declick, "Declick Loop"),
    (Tool::Pitch, "Pitch"),
    (Tool::Stretch, "Time Stretch"),
    (Tool::Reloop, "Reloop"),
    (Tool::Mods, "Switch Mod..."),
];

/// Pitch range the Pitch tool allows, in semitones.
const PITCH_RANGE: i32 = 24;
/// Pad name for a pitched or stretched loop.
const PV_NAME: &CStr = c"Loop";
/// Pitch-class names for the pitched-key display, index 0 = C.
const NOTE_NAMES: [&str; 12] = [
    "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
];

/// Pad name for a fitted loop.
const FIT_NAME: &CStr = c"Loop";
/// Bar-count options the Fit Loop tool cycles through.
const FIT_BARS: [u32; 4] = [1, 2, 4, 8];

/// Trim-point offsets inside a pad's layer object (firmware 1.3.0.12). The
/// playback Start and End are each stored twice (an editor copy and a pad copy),
/// as `u32` frame indices; writing both and repainting moves the loop points
/// non-destructively. Found empirically by diffing the layer while moving the
/// Start knob. `[state + LAYERS]` is the layer object.
const LAYERS: usize = 0x22e8;
const TRIM_START: [usize; 2] = [0x7b8, 0x868];
const TRIM_END: [usize; 2] = [0x810, 0x8c0];
/// Loop-mode flag in the layer (0 = off, 1 = on). Found by diffing the layer
/// while pressing LOOP.
const LOOP_FLAG: usize = 0x738;

/// A short on-screen notice (text, deadline-ms); drawn in `on_paint`.
static NOTICE: Mutex<(String, i64)> = Mutex::new((String::new(), 0));
/// Objects the encoder hook was called for that aren't the encoder (see on_encoder).
static NOT_ENCODERS: Mutex<Vec<usize>> = Mutex::new(Vec::new());

/// The raw bytes of the trigger button event, captured for a later replay: both
/// the split's chop-exit and the auto-chop's chop-enter replay CHOP with these.
static TRIGGER: Mutex<[u8; 16]> = Mutex::new([0; 16]);

/// One ONNX engine kept alive across splits, keyed by its window size.
///
/// Loading the net costs ~30 s cold and ~335 MB resident. On the 2 GB device a
/// *second* cold load cannot allocate its weights alongside the first (the first
/// split's freed heap is retained by glibc), so a fresh engine per split made
/// the second split fail. Caching reuses the loaded net: the repeat split is
/// instant and allocates nothing new.
static ENGINE: Mutex<Option<(usize, Engine)>> = Mutex::new(None);

/// Return freed heap pages to the OS (glibc keeps them mapped otherwise).
fn trim_heap() {
    unsafe extern "C" {
        fn malloc_trim(pad: usize) -> i32;
    }
    // SAFETY: `malloc_trim` only releases unused top-of-heap pages; it never
    // touches live allocations and is safe to call at any time on glibc.
    unsafe {
        malloc_trim(0);
    }
}

/// Show a one-shot notice for `ms` and ask for a repaint.
fn notice_for(text: &str, ms: i64) {
    if let Ok(mut n) = NOTICE.lock() {
        *n = (text.to_string(), clock::now_ms() + ms);
    }
    draw::show_toast(text);
    draw::repaint_painted();
}

/// Show a one-shot notice for `NOTICE_MS`.
fn notice(text: &str) {
    notice_for(text, NOTICE_MS);
}

/// Dismiss any on-screen notice immediately (used on any key press).
fn clear_notice() {
    if let Ok(mut n) = NOTICE.lock() {
        n.1 = 0;
    }
}

/// Whether a notice is currently within its display window.
fn notice_active() -> bool {
    NOTICE
        .lock()
        .is_ok_and(|n| clock::now_ms() < n.1 && !n.0.is_empty())
}

/// Whether SampQOL (`mpcqol.so`) is preloaded alongside us. In that combined
/// setup we stay quiet at startup -- the banner is only for our standalone mod.
fn combined_with_other() -> bool {
    std::env::var_os("LD_PRELOAD")
        .and_then(|v| v.into_string().ok())
        .is_some_and(|s| s.contains("mpcqol"))
}

/// Draw the StemLoop banner with a title and a line of text (320x240 screen).
fn draw_banner(g: draw::Graphics, title: &str, line: &str) {
    g.colour(0xff10_1014);
    g.rect(20, 80, 280, 80);
    g.colour(0xffff_cc00);
    g.text(title, 36, 90, 248, 24, 18.0);
    g.colour(0xffff_ffff);
    g.text(line, 36, 120, 248, 30, 20.0);
}

/// Draw the Pitch / Time Stretch tool: the dialled value and the result.
fn draw_pv(g: draw::Graphics, s: &PvState) {
    g.colour(0xff10_1014);
    g.rect(20, 82, 280, 76);
    g.colour(0xffff_cc00);
    let title = match s.kind {
        PvKind::Pitch => "PITCH",
        PvKind::Stretch => "TIME STRETCH",
    };
    g.text(title, 36, 90, 248, 20, 15.0);
    g.colour(0xffff_ffff);
    let line = match s.kind {
        PvKind::Pitch => {
            if s.key_pc >= 0 {
                let np = ((s.key_pc + s.semitones).rem_euclid(12)) as usize;
                let mut key = NOTE_NAMES[np].to_string();
                if s.key_minor {
                    key.push('m');
                }
                format!("{:+} st    {key}", s.semitones)
            } else {
                format!("{:+} st", s.semitones)
            }
        }
        PvKind::Stretch => format!("{} -> {} BPM", s.bpm.round() as i32, s.target_bpm),
    };
    g.text(&line, 36, 116, 248, 24, 18.0);
    g.colour(0xff80_8088);
    g.text("turn: adjust   DATA: render", 36, 144, 248, 12, 9.0);
}

/// Draw the Reloop tool: the rotation point within the sample.
fn draw_reloop(g: draw::Graphics, r: &ReloopState) {
    g.colour(0xff10_1014);
    g.rect(20, 82, 280, 76);
    g.colour(0xffff_cc00);
    g.text("RELOOP", 36, 90, 248, 20, 15.0);
    g.colour(0xffff_ffff);
    let secs = f64::from(r.pos) / f64::from(r.rate.max(1));
    g.text(&format!("start @ {secs:.2}s"), 36, 116, 248, 24, 18.0);
    g.colour(0xff80_8088);
    g.text("turn: scroll   DATA: render", 36, 144, 248, 12, 9.0);
    // Position marker within the sample.
    g.colour(0xff30_3036);
    g.rect(36, 164, 248, 6);
    let total = f64::from(r.total.max(1));
    let x = 36 + (248.0 * f64::from(r.pos) / total) as i32;
    g.colour(0xffff_cc00);
    g.rect(x, 162, 3, 10);
}

/// Draw the tool menu with `index` highlighted.
fn draw_menu(g: draw::Graphics, index: usize) {
    g.colour(0xff10_1014);
    g.rect(24, 26, 272, 206);
    g.colour(0xffff_cc00);
    g.text("STEMLOOP", 40, 30, 240, 15, 12.0);
    g.colour(0xff80_8088);
    g.text("turn: choose    DATA: run", 40, 47, 240, 12, 9.0);
    for (i, (_, label)) in TOOLS.iter().enumerate() {
        let y = 64 + (i as i32) * 18;
        if i == index {
            g.colour(0xffff_cc00);
            g.rect(40, y - 2, 240, 18);
            g.colour(0xff10_1014);
        } else {
            g.colour(0xffff_ffff);
        }
        g.text(label, 48, y, 224, 14, 11.0);
    }
}

/// The picker card boots straight into StemLoop when it's the last choice, so the mod
/// menu is reached from here: restart the app into the picker (staged by autorun.sh).
fn switch_mod() {
    const PICKER: &str = "/run/picker.so";
    const SELECT_SH: &str = "/run/picker-select.sh";
    if !std::path::Path::new(PICKER).exists() || !std::path::Path::new(SELECT_SH).exists() {
        notice("no mod picker on this card");
        return;
    }
    notice("opening the mod picker...");
    draw::repaint_painted();
    // setsid so the helper outlives the app restart it causes.
    // Asked for, so the picker waits for a choice instead of counting down.
    let _ = std::fs::write("/run/picker-wanted", b"1");
    let _ = std::process::Command::new("setsid").arg("sh").arg(SELECT_SH).arg(PICKER).spawn();
}

/// Draw the Fit Loop wizard: a window bar plus the current step's value.
fn draw_fit(g: draw::Graphics, f: &FitState) {
    g.colour(0xff10_1014);
    g.rect(20, 72, 280, 96);
    g.colour(0xffff_cc00);
    g.text(
        &format!("FIT LOOP   {} BPM", f.bpm.round() as i32),
        36,
        80,
        248,
        20,
        14.0,
    );
    let rate = f64::from(f.rate.max(1));
    let (line, hint) = match f.phase {
        FitPhase::Bars => (format!("Bars: {}", f.bars), "turn: bars     DATA: next"),
        FitPhase::Declick => (
            format!("Declick: {}", if f.declick { "on" } else { "off" }),
            "turn: toggle   DATA: next",
        ),
        FitPhase::Slide => {
            let (s, e) = f.bounds();
            let a = f64::from(s) / rate;
            let b = f64::from(e) / rate;
            (format!("{a:.2}s - {b:.2}s"), "hold pad to hear  turn: slide")
        }
        FitPhase::Dest => (
            if f.in_place {
                "Keep in place".to_string()
            } else {
                "-> next open pad".to_string()
            },
            "turn: choose   DATA: apply",
        ),
    };
    g.colour(0xffff_ffff);
    g.text(&line, 36, 104, 248, 22, 17.0);
    g.colour(0xff80_8088);
    g.text(hint, 36, 132, 248, 12, 9.0);
    // Position bar: the window within the whole sample.
    g.colour(0xff30_3036);
    g.rect(36, 150, 248, 8);
    let total = f64::from(f.total.max(1));
    let x = 36 + (248.0 * f64::from(f.start) / total) as i32;
    let w = ((248.0 * f64::from(f.window()) / total) as i32).max(2);
    g.colour(0xffff_cc00);
    g.rect(x, 150, w, 8);
}

/// Directory holding the per-bucket net ONNX files (set by the autorun).
fn model_dir() -> std::path::PathBuf {
    std::env::var_os("STEMLOOP_MODEL_DIR")
        .map_or_else(|| std::path::PathBuf::from("."), std::path::PathBuf::from)
}

/// A queued auto-chop: the onset boundaries to write once the chop view opens.
struct ChopPlan {
    /// The sample the boundaries were computed for (re-checked before writing).
    sample: usize,
    /// Slice boundaries in frames, starting at 0.
    positions: Vec<u32>,
    /// The sample's total length in frames.
    frames: u32,
    /// Deadline (ms) to give up waiting for the chop view.
    until: i64,
}

/// The step of the Fit Loop wizard the user is on.
#[derive(Clone, Copy, PartialEq, Eq)]
enum FitPhase {
    /// Choosing the number of bars.
    Bars,
    /// Toggling the zero-crossing declick.
    Declick,
    /// Sliding the window across the sample.
    Slide,
    /// Choosing where the fitted loop goes.
    Dest,
}

/// The live state of the Fit Loop tool: a window of whole bars at the detected
/// tempo that the user positions, auditions, then extracts.
struct FitState {
    screen: usize,
    sample: usize,
    total: u32,   // source length in frames
    rate: u32,
    bpm: f32,
    bar: u32,     // frames per bar at the detected tempo
    bars: u32,    // chosen number of bars (window length = bars * bar)
    start: u32,   // window start in frames
    phase: FitPhase,
    in_place: bool, // destination: overwrite the current pad vs a free pad
    declick: bool,  // snap the loop points to zero-crossings
    layers: usize,  // the pad's layer object, for writing the live loop trim
    orig_start: u32, // the pad's trim before we opened, to restore on cancel
    orig_end: u32,
    orig_loop: u32,  // the pad's loop-mode flag before we opened
    mono: Vec<f64>, // the loop audio, for the zero-crossing declick
}

impl FitState {
    /// Window length in frames, clamped to the sample.
    fn window(&self) -> u32 {
        (self.bars * self.bar).min(self.total)
    }
    /// Largest start that keeps the whole window inside the sample.
    fn max_start(&self) -> u32 {
        self.total.saturating_sub(self.window())
    }
    /// The loop bounds (start, end), snapped to zero-crossings when declick is on.
    fn bounds(&self) -> (u32, u32) {
        let start = self.start;
        let end = (self.start + self.window()).min(self.total);
        if self.declick {
            let s = snap_zero(&self.mono, start);
            let e = snap_zero(&self.mono, end);
            if e > s {
                return (s, e);
            }
        }
        (start, end)
    }
}

/// Which phase-vocoder operation the Pitch/Stretch tool runs.
#[derive(Clone, Copy, PartialEq, Eq)]
enum PvKind {
    Pitch,
    Stretch,
}

/// The live state of the Pitch / Time Stretch tool: a value the user dials, then
/// renders (phase vocoder) to a new pad.
struct PvState {
    kind: PvKind,
    screen: usize,
    sample: usize,
    bpm: f32,       // detected tempo (stretch display + ratio)
    key_pc: i32,    // detected tonic pitch class, or -1
    key_minor: bool,
    semitones: i32, // Pitch amount
    target_bpm: i32, // Stretch target
}

/// The live state of the Reloop tool: a rotation point the user scrolls, then
/// renders (rotate + declick) to a new pad.
struct ReloopState {
    screen: usize,
    sample: usize,
    total: u32, // source length in frames
    rate: u32,
    pos: u32,       // the new start position in frames
    mono: Vec<f64>, // for the zero-crossing declick
}

/// Parse a key label like "Dm" or "F#" into (pitch class, is-minor).
fn parse_key(key: &str) -> (i32, bool) {
    let minor = key.ends_with('m');
    let root = key.strip_suffix('m').unwrap_or(key);
    let pc = NOTE_NAMES.iter().position(|&n| n == root);
    (pc.map_or(-1, |p| p as i32), minor)
}

/// Nearest upward zero-crossing (<=0 then >0) to `pos`, for a clean loop seam.
fn snap_zero(mono: &[f64], pos: u32) -> u32 {
    const SEARCH: usize = 2048; // ~46 ms at 44.1 kHz
    let p = pos as usize;
    if p == 0 || p >= mono.len() {
        return pos;
    }
    let lo = p.saturating_sub(SEARCH).max(1);
    let hi = (p + SEARCH).min(mono.len() - 1);
    let mut best = pos;
    let mut best_d = usize::MAX;
    for i in lo..=hi {
        if mono[i - 1] <= 0.0 && mono[i] > 0.0 {
            let d = i.abs_diff(p);
            if d < best_d {
                best_d = d;
                best = i as u32;
            }
        }
    }
    best
}

/// Write the loop's Start/End trim into the pad layer and ask for a repaint, so
/// a held pad auditions the current window live.
fn write_trim(layers: usize, start: u32, end: u32) {
    let (sb, eb) = (start.to_le_bytes(), end.to_le_bytes());
    for off in TRIM_START {
        let _ = image::write(layers + off, &sb);
    }
    for off in TRIM_END {
        let _ = image::write(layers + off, &eb);
    }
    draw::repaint_painted();
}

/// Restore a pad's loop points and loop-mode flag to captured values.
fn restore_pad(layers: usize, start: u32, end: u32, loop_mode: u32) {
    write_trim(layers, start, end);
    let _ = image::write(layers + LOOP_FLAG, &loop_mode.to_le_bytes());
}

/// The mod. The one render in flight lives here; the instance persists across
/// callbacks, so no process statics are needed for it.
#[derive(Default)]
pub struct StemLoop {
    task: Option<Task<RenderJob>>,
    /// Deadline (ms) until which we replay CHOP once the chop view appears; 0 off.
    exit_chop_until: i64,
    /// Whether the one-shot "StemLoop ready" startup banner has been shown.
    startup_shown: bool,
    /// Whether the tool menu is open.
    menu_open: bool,
    /// The highlighted tool in the menu.
    menu_index: usize,
    /// Deadline (ms) to auto-close the menu after the last input.
    menu_until: i64,
    /// A queued auto-chop waiting for the chop view to open.
    pending_chop: Option<ChopPlan>,
    /// The live Fit Loop tool, when open.
    fit: Option<FitState>,
    /// The live Pitch / Time Stretch tool, when open.
    pv: Option<PvState>,
    /// The live Reloop tool, when open.
    reloop: Option<ReloopState>,
}

impl StemLoop {
    /// Start a Stem Split on the selected sample, on a worker thread.
    fn start(&mut self) {
        if self.task.is_some() {
            return; // one at a time
        }
        let screen = page::screen();
        let Some(source) = selection::current(screen) else {
            notice("select a sample first");
            return;
        };
        // Refuse (rather than overwrite) when there aren't 4 free pads.
        if !pads::has_room(selection::program(source.state), STEMS.len()) {
            notice("need 4 free pads");
            return;
        }
        let input = match source.read_audio() {
            Ok(audio) => audio,
            Err(_) => {
                notice("cannot read this sample");
                return;
            }
        };
        let channels = usize::from(source.channels);
        let total = usize::try_from(source.frames).unwrap_or(0);
        let frames = total.min(MAX_SECS * SR); // cap the processed length
        // Always the 4s window so there is ONE cached engine that is never
        // rebuilt: a second split (even of a different-length sample) reuses the
        // loaded net and its arena instead of allocating a second ~335 MB net.
        let window = WINDOW_SECS;
        let model = model_dir().join(format!("hdemucs_mmi_{window}s_net.onnx"));
        let job = RenderJob::new(source, KIND_SPLIT, input);
        let task = Task::spawn(screen, job, move |job| {
            split_worker(job, channels, frames, window, &model)
        });
        self.task = Some(task);
        status::set_status("Stem Split: separating...");
        draw::show_toast("Stem Split: separating...");
        draw::repaint_painted();
    }

    /// Read the selected loop's audio, folded to mono and capped for analysis.
    /// Shared by Auto-Chop and BPM + Key; shows a notice and returns `None` on
    /// any problem.
    fn read_mono(&self, screen: usize) -> Option<(selection::Selection, Vec<f64>)> {
        if self.task.is_some() {
            notice("busy -- wait for the split");
            return None;
        }
        let Some(sel) = selection::current(screen) else {
            notice("select a sample first");
            return None;
        };
        let audio = match sel.read_audio() {
            Ok(audio) => audio,
            Err(_) => {
                notice("cannot read this sample");
                return None;
            }
        };
        let channels = usize::from(sel.channels);
        let mut mono = analyze::to_mono(&audio, channels);
        let cap = ANALYZE_MAX_SECS * SR;
        if mono.len() > cap {
            mono.truncate(cap);
        }
        Some((sel, mono))
    }

    /// Auto-Chop: detect transients and queue the slice write for the chop view.
    fn run_autochop(&mut self, screen: usize) {
        if self.pending_chop.is_some() {
            return;
        }
        let Some((sel, mono)) = self.read_mono(screen) else {
            return;
        };
        // Beat-grid chop: one slice per beat at the detected tempo, snapped to
        // the nearest real transient -- musical, far fewer cuts than per-hit.
        let positions = analyze::grid_slices(&mono, sel.rate);
        if positions.len() < 2 {
            notice("could not chop this loop");
            return;
        }
        self.pending_chop = Some(ChopPlan {
            sample: sel.sample,
            positions,
            frames: sel.frames,
            until: clock::now_ms() + CHOP_SET_MS,
        });
        status::set_status("Auto-Chop: slicing...");
        notice("slicing...");
        // Open the chop view (where the app owns the slice list) if not already in
        // it; `apply_chop` writes the markers once it appears.
        if !page::chop_mode(screen) {
            if let Ok(bytes) = TRIGGER.lock() {
                let _ = sites::replay_button(&bytes, KEY_CHOP);
            }
        }
        draw::repaint_painted();
    }

    /// Once the chop view is up and the app has a slice list, write the queued
    /// onset boundaries. UI-thread, bounded by the plan's deadline.
    fn apply_chop(&mut self, screen: usize) {
        let Some(plan) = self.pending_chop.as_ref() else {
            return;
        };
        if clock::now_ms() >= plan.until {
            self.pending_chop = None;
            notice("auto-chop timed out");
            return;
        }
        if !page::chop_mode(screen) {
            draw::repaint_painted(); // keep waiting for the chop view
            return;
        }
        let Some(sel) = selection::current(screen) else {
            draw::repaint_painted();
            return;
        };
        if sel.sample != plan.sample {
            self.pending_chop = None; // selection changed under us; abort
            return;
        }
        if slice::slice_count(sel.sample).is_none() {
            draw::repaint_painted(); // slice list not allocated yet
            return;
        }
        let positions = plan.positions.clone();
        let frames = plan.frames;
        let count = positions.len();
        self.pending_chop = None;
        let _ = slice::set_manual(screen);
        if slice::write_markers(sel.sample, &positions, frames, screen) {
            status::set_status(&format!("Auto-Chop: {count} slices"));
            notice(&format!("chopped: {count} slices"));
        } else {
            notice("auto-chop failed");
        }
    }

    /// BPM + Key: estimate tempo and key, and show them.
    fn run_analyze(&mut self, screen: usize) {
        let Some((sel, mono)) = self.read_mono(screen) else {
            return;
        };
        let result = analyze::analyze(&mono, sel.rate);
        let bpm = result.bpm.round() as i32;
        let text = format!("{bpm} BPM   {}", result.key);
        status::set_prefixed("Analyze", &text);
        notice(&text);
    }

    /// Fit Loop: detect the tempo and open the window wizard.
    fn run_fitloop(&mut self, screen: usize) {
        let Some((sel, mono)) = self.read_mono(screen) else {
            return;
        };
        let bpm = analyze::tempo(&mono, sel.rate);
        if bpm <= 0.0 {
            notice("could not find a tempo");
            return;
        }
        // A bar is four beats; the window is a whole number of bars.
        let bar = (f64::from(sel.rate) * 4.0 * 60.0 / f64::from(bpm)).round() as u32;
        if bar == 0 || bar > sel.frames {
            notice("loop too short to fit");
            return;
        }
        // The pad's layer holds the live loop trim; we need it to audition.
        let Some(layers) = image::read_pointer(sel.state + LAYERS) else {
            notice("cannot open loop");
            return;
        };
        let orig_start = image::read_u32(layers + TRIM_START[0]).unwrap_or(0);
        let orig_end = image::read_u32(layers + TRIM_END[0]).unwrap_or(sel.frames);
        let orig_loop = image::read_u32(layers + LOOP_FLAG).unwrap_or(0);
        // Round, so a loop that is a hair under N whole bars still offers N.
        let max_bars = (f64::from(sel.frames) / f64::from(bar)).round().max(1.0) as u32;
        // Default to a 2-bar window when it fits, otherwise one bar.
        let bars = if max_bars >= 2 { 2 } else { 1 };
        let fit = FitState {
            screen,
            sample: sel.sample,
            total: sel.frames,
            rate: sel.rate,
            bpm,
            bar,
            bars,
            start: 0,
            phase: FitPhase::Bars,
            in_place: true,
            declick: false,
            layers,
            orig_start,
            orig_end,
            orig_loop,
            mono,
        };
        // Set the loop to the initial window and turn Loop on, so a held pad
        // auditions the loop at once.
        let (s, e) = fit.bounds();
        write_trim(layers, s, e);
        let _ = image::write(layers + LOOP_FLAG, &1_u32.to_le_bytes());
        self.fit = Some(fit);
        draw::repaint_painted();
    }

    /// Encoder turn while the Fit Loop wizard is open.
    fn fit_encoder(&mut self, delta: i32) {
        let Some(f) = self.fit.as_mut() else {
            return;
        };
        let dir = delta.signum();
        match f.phase {
            FitPhase::Bars => {
                let max_bars = (f64::from(f.total) / f64::from(f.bar)).round().max(1.0) as u32;
                let valid: Vec<u32> = FIT_BARS.iter().copied().filter(|&b| b <= max_bars).collect();
                let valid = if valid.is_empty() { vec![1] } else { valid };
                let cur = valid.iter().position(|&b| b == f.bars).unwrap_or(0) as i32;
                let idx = (cur + dir).rem_euclid(valid.len() as i32) as usize;
                f.bars = valid[idx];
                f.start = f.start.min(f.max_start());
            }
            FitPhase::Declick => {
                f.declick = !f.declick;
            }
            FitPhase::Slide => {
                let step = (f.bar / 16).max(1); // a sixteenth-note per detent
                let max_start = f.max_start();
                let next = i64::from(f.start) + i64::from(dir) * i64::from(step);
                f.start = next.clamp(0, i64::from(max_start)) as u32;
            }
            FitPhase::Dest => {
                f.in_place = !f.in_place;
            }
        }
        // Keep the live loop in sync with the window so a held pad auditions it.
        if !matches!(f.phase, FitPhase::Dest) {
            let (s, e) = f.bounds();
            write_trim(f.layers, s, e);
        }
        draw::repaint_painted();
    }

    /// Advance the Fit Loop wizard on a DATA press (extracting at the last step).
    fn fit_advance(&mut self) {
        let phase = match self.fit.as_ref() {
            Some(f) => f.phase,
            None => return,
        };
        let next = match phase {
            FitPhase::Bars => Some(FitPhase::Declick),
            FitPhase::Declick => Some(FitPhase::Slide),
            FitPhase::Slide => Some(FitPhase::Dest),
            FitPhase::Dest => None,
        };
        match next {
            Some(p) => {
                if let Some(f) = self.fit.as_mut() {
                    f.phase = p;
                }
            }
            None => self.execute_fit(),
        }
        draw::repaint_painted();
    }

    /// Extract the chosen window, in place (overwrite the current pad) or to the
    /// next free pad.
    fn execute_fit(&mut self) {
        let Some(f) = self.fit.take() else {
            return;
        };
        // The window, with the declick zero-crossing snap already applied.
        let (start, end) = f.bounds();
        if end <= start {
            notice("fit: invalid range");
            return;
        }
        let Some(sel) = selection::current(f.screen) else {
            notice("fit: selection changed");
            return;
        };
        if sel.sample != f.sample {
            notice("fit: selection changed");
            return;
        }

        if f.in_place {
            // Non-destructive: the live trim is already the window; make it final.
            write_trim(f.layers, start, end);
            notice("fit: trimmed in place");
            return;
        }

        // New pad: restore the source pad's own loop first (it should be left as
        // it was), then cut the window and write it with the app's Extract.
        restore_pad(f.layers, f.orig_start, f.orig_end, f.orig_loop);
        let program = selection::program(sel.state);
        if !pads::has_room(program, 1) {
            notice("need a free pad");
            return;
        }
        let Ok(audio) = sel.read_audio() else {
            notice("fit: cannot read sample");
            return;
        };
        let ch = usize::from(sel.channels);
        let lo = start as usize * ch;
        let hi = (end as usize * ch).min(audio.len());
        if hi <= lo {
            notice("fit: invalid range");
            return;
        }
        let window = &audio[lo..hi];
        let frames = u32::try_from((hi - lo) / ch).unwrap_or(0);
        let ok = extract::run(&extract::Request {
            screen: sel.screen,
            state: sel.state,
            name: FIT_NAME,
            buffer: window.get(..),
            source_frames: frames,
            channels: sel.channels.into(),
            start: 0,
            end: frames,
            destination: None,
        })
        .is_ok();
        if ok {
            notice("fit: loop -> new pad");
            // Extract opens the chop view; arm the replay to return to the page.
            self.exit_chop_until = clock::now_ms() + CHOP_EXIT_MS;
        } else {
            notice("fit: extract failed");
        }
    }

    /// Take the worker's result (if ready) and write the stems to pads.
    fn finish(&mut self, screen: usize) {
        let Some(mut task) = self.task.take() else {
            return;
        };
        match task.take() {
            Err(TaskError::Running) => {
                self.task = Some(task); // not done yet; keep waiting
            }
            Err(TaskError::Render(code)) => {
                // Name where it failed on-screen (the device has no console).
                notice(match code {
                    2 => "failed: load model",
                    3 => "failed: separate",
                    4 => "failed: write stem",
                    _ => "processing failed",
                });
            }
            Err(_) => {
                notice("processing failed");
            }
            Ok(job) => {
                if finish_ok(&job, screen) {
                    // The app opens the chop view after an Extract; arm a replay
                    // of CHOP to return to the sample page once it appears.
                    self.exit_chop_until = clock::now_ms() + CHOP_EXIT_MS;
                }
            }
        }
    }

    /// Once the app's post-Extract chop view appears, toggle back to the sample
    /// page by replaying CHOP. Runs on the UI thread, bounded by a deadline so it
    /// never fires on a chop view the user opens later, and clears its own flag
    /// before the replay so a reentrant paint cannot replay twice.
    fn leave_chop(&mut self, screen: usize) {
        if self.exit_chop_until == 0 {
            return;
        }
        if clock::now_ms() >= self.exit_chop_until {
            self.exit_chop_until = 0; // the chop view never appeared; give up
        } else if page::chop_mode(screen) {
            // In chop now: clear first (so a reentrant paint cannot replay twice),
            // then replay CHOP to toggle back to the sample page.
            self.exit_chop_until = 0;
            if let Ok(bytes) = TRIGGER.lock() {
                let _ = sites::replay_button(&bytes, KEY_CHOP);
            }
        } else {
            // Not in chop yet: ask for another paint so we keep polling until the
            // app's post-Extract chop view appears (bounded by the deadline).
            draw::repaint_painted();
        }
    }

    /// Run the highlighted tool and close the menu.
    fn run_selected(&mut self) {
        self.menu_open = false;
        let screen = page::screen();
        match TOOLS.get(self.menu_index).map(|&(tool, _)| tool) {
            Some(Tool::Split) => self.start(),
            Some(Tool::Chop) => self.run_autochop(screen),
            Some(Tool::Analyze) => self.run_analyze(screen),
            Some(Tool::Fit) => self.run_fitloop(screen),
            Some(Tool::Declick) => self.run_declick(screen),
            Some(Tool::Pitch) => self.open_pv(screen, PvKind::Pitch),
            Some(Tool::Stretch) => self.open_pv(screen, PvKind::Stretch),
            Some(Tool::Reloop) => self.run_reloop(screen),
            Some(Tool::Mods) => switch_mod(),
            None => {}
        }
    }

    /// Declick Loop: snap the selected sample's current Start/End to the nearest
    /// zero-crossings, cleaning the loop seam without the Fit Loop wizard.
    fn run_declick(&mut self, screen: usize) {
        let Some((sel, mono)) = self.read_mono(screen) else {
            return;
        };
        let Some(layers) = image::read_pointer(sel.state + LAYERS) else {
            notice("declick: cannot read loop");
            return;
        };
        let start = image::read_u32(layers + TRIM_START[0]).unwrap_or(0);
        let end = image::read_u32(layers + TRIM_END[0]).unwrap_or(sel.frames);
        let (s, e) = (snap_zero(&mono, start), snap_zero(&mono, end));
        if e <= s {
            notice("declick: no loop set");
            return;
        }
        write_trim(layers, s, e);
        notice("declicked");
    }

    /// Open the Pitch or Time Stretch tool on the selected sample.
    fn open_pv(&mut self, screen: usize, kind: PvKind) {
        let Some((sel, mono)) = self.read_mono(screen) else {
            return;
        };
        let result = analyze::analyze(&mono, sel.rate);
        let (key_pc, key_minor) = parse_key(&result.key);
        let target_bpm = (result.bpm.round() as i32).clamp(40, 240);
        self.pv = Some(PvState {
            kind,
            screen,
            sample: sel.sample,
            bpm: result.bpm,
            key_pc,
            key_minor,
            semitones: 0,
            target_bpm,
        });
        draw::repaint_painted();
    }

    /// Encoder turn while the Pitch / Stretch tool is open.
    fn pv_encoder(&mut self, delta: i32) {
        let Some(state) = self.pv.as_mut() else {
            return;
        };
        let dir = delta.signum();
        match state.kind {
            PvKind::Pitch => {
                state.semitones = (state.semitones + dir).clamp(-PITCH_RANGE, PITCH_RANGE);
            }
            PvKind::Stretch => {
                state.target_bpm = (state.target_bpm + dir).clamp(40, 240);
            }
        }
        draw::repaint_painted();
    }

    /// Render the pitched / stretched loop (phase vocoder) to the next free pad.
    fn pv_render(&mut self) {
        let Some(state) = self.pv.take() else {
            return;
        };
        let Some(sel) = selection::current(state.screen) else {
            notice("selection changed");
            return;
        };
        if sel.sample != state.sample {
            notice("selection changed");
            return;
        }
        if !pads::has_room(selection::program(sel.state), 1) {
            notice("need a free pad");
            return;
        }
        let Ok(audio) = sel.read_audio() else {
            notice("cannot read sample");
            return;
        };
        let ch = usize::from(sel.channels);
        if ch == 0 {
            return;
        }
        let frames = audio.len() / ch;
        if frames > 20 * SR {
            notice("loop too long to process");
            return;
        }
        // Process each channel through the phase vocoder, then re-interleave.
        let mut out_chans: Vec<Vec<f64>> = Vec::with_capacity(ch);
        for c in 0..ch {
            let chan: Vec<f64> = (0..frames).map(|i| f64::from(audio[i * ch + c])).collect();
            let done = match state.kind {
                PvKind::Pitch => pv::pitch_shift(&chan, f64::from(state.semitones)),
                PvKind::Stretch => {
                    let ratio = if state.target_bpm > 0 {
                        f64::from(state.bpm) / f64::from(state.target_bpm)
                    } else {
                        1.0
                    };
                    pv::time_stretch(&chan, ratio)
                }
            };
            out_chans.push(done);
        }
        let out_frames = out_chans.iter().map(Vec::len).min().unwrap_or(0);
        if out_frames == 0 {
            notice("render failed");
            return;
        }
        let mut buf = vec![0.0_f32; out_frames * ch];
        for i in 0..out_frames {
            for (c, chan) in out_chans.iter().enumerate() {
                buf[i * ch + c] = chan[i] as f32;
            }
        }
        let n = u32::try_from(out_frames).unwrap_or(0);
        let ok = extract::run(&extract::Request {
            screen: sel.screen,
            state: sel.state,
            name: PV_NAME,
            buffer: buf.get(..),
            source_frames: n,
            channels: u32::from(sel.channels),
            start: 0,
            end: n,
            destination: None,
        })
        .is_ok();
        if ok {
            notice(match state.kind {
                PvKind::Pitch => "pitched -> new pad",
                PvKind::Stretch => "stretched -> new pad",
            });
            self.exit_chop_until = clock::now_ms() + CHOP_EXIT_MS;
        } else {
            notice("render failed");
        }
    }

    /// Open the Reloop tool on the selected sample.
    fn run_reloop(&mut self, screen: usize) {
        let Some((sel, mono)) = self.read_mono(screen) else {
            return;
        };
        self.reloop = Some(ReloopState {
            screen,
            sample: sel.sample,
            total: sel.frames,
            rate: sel.rate,
            pos: 0,
            mono,
        });
        draw::repaint_painted();
    }

    /// Encoder turn while the Reloop tool is open: scroll the rotation point.
    fn reloop_encoder(&mut self, delta: i32) {
        let Some(st) = self.reloop.as_mut() else {
            return;
        };
        // A detent moves ~1/256 of the sample, so one turn sweeps a good range.
        let step = (st.total / 256).max(1);
        let next = i64::from(st.pos) + i64::from(delta.signum()) * i64::from(step);
        st.pos = next.clamp(0, i64::from(st.total.saturating_sub(1))) as u32;
        draw::repaint_painted();
    }

    /// Rotate the loop so the chosen (declicked) position is the new start, with
    /// the audio before it appended to the end, and write it to the next pad.
    fn reloop_render(&mut self) {
        let Some(st) = self.reloop.take() else {
            return;
        };
        let Some(sel) = selection::current(st.screen) else {
            notice("selection changed");
            return;
        };
        if sel.sample != st.sample {
            notice("selection changed");
            return;
        }
        if !pads::has_room(selection::program(sel.state), 1) {
            notice("need a free pad");
            return;
        }
        let Ok(audio) = sel.read_audio() else {
            notice("cannot read sample");
            return;
        };
        let ch = usize::from(sel.channels);
        if ch == 0 {
            return;
        }
        let frames = audio.len() / ch;
        // Declick: snap the rotation point to the nearest zero-crossing.
        let s = (snap_zero(&st.mono, st.pos) as usize).min(frames);
        let cut = s * ch;
        if cut == 0 || cut >= audio.len() {
            notice("reloop: pick a position");
            return;
        }
        // Rotate: [cut..] then [..cut].
        let mut buf = Vec::with_capacity(audio.len());
        buf.extend_from_slice(&audio[cut..]);
        buf.extend_from_slice(&audio[..cut]);
        let n = u32::try_from(frames).unwrap_or(0);
        let ok = extract::run(&extract::Request {
            screen: sel.screen,
            state: sel.state,
            name: PV_NAME,
            buffer: buf.get(..),
            source_frames: n,
            channels: u32::from(sel.channels),
            start: 0,
            end: n,
            destination: None,
        })
        .is_ok();
        if ok {
            notice("relooped -> new pad");
            self.exit_chop_until = clock::now_ms() + CHOP_EXIT_MS;
        } else {
            notice("reloop failed");
        }
    }
}

/// The worker: run the real separation engine and push the four stems.
fn split_worker(
    job: &mut RenderJob,
    channels: usize,
    frames: usize,
    window: usize,
    model: &std::path::Path,
) -> Result<(), i32> {
    // Reuse the cached engine when the window matches; otherwise (re)build it.
    let mut guard = ENGINE.lock().map_err(|_| 2_i32)?;
    if guard.as_ref().is_none_or(|(w, _)| *w != window) {
        *guard = None; // drop the old engine before loading the new net
        trim_heap();
        eprintln!("stemloop: worker: building engine (window={window}s)...");
        let engine = Engine::new(model, window).map_err(|e| {
            eprintln!("stemloop: worker: Engine::new FAILED (code 2): {e}");
            2_i32
        })?;
        *guard = Some((window, engine));
    } else {
        eprintln!("stemloop: worker: reusing cached engine (window={window}s)");
    }
    let (_, engine) = guard.as_mut().ok_or(2_i32)?;
    eprintln!("stemloop: worker: separating...");
    let stems = engine.separate(&job.input, channels, frames).map_err(|_| {
        eprintln!("stemloop: worker: separate FAILED (code 3)");
        3_i32
    })?;
    eprintln!("stemloop: worker: {} stems produced", stems.len());
    for stem in stems {
        let output = RenderOutput::new(stem.audio, stem.channels).ok_or(4_i32)?;
        job.push_output(output);
    }
    // Release the lock, then return this split's transient buffers to the OS so
    // the next split starts from the same baseline. The cached engine stays put.
    drop(guard);
    trim_heap();
    eprintln!("stemloop: worker: done, requesting repaint");
    // The worker's completion is the only event that reaches an idle UI.
    draw::repaint_painted();
    Ok(())
}

/// Write each rendered stem to the next free pad via the app's Extract command.
///
/// Returns whether any stem was written (so the caller can arm the chop-exit).
fn finish_ok(job: &RenderJob, screen: usize) -> bool {
    if job.source.screen != screen || !job.source.is_current() {
        notice("cancelled");
        return false;
    }
    let mut wrote = 0_usize;
    for (i, output) in job.outputs.iter().enumerate() {
        let Some(&name) = STEMS.get(i) else { break };
        // The stem's own length (bucket-trimmed), so the pad is exactly the clean
        // separated audio -- not the full source length (which bled other audio).
        let n = u32::try_from(output.frames).unwrap_or(0);
        let ok = extract::run(&extract::Request {
            screen: job.source.screen,
            state: job.source.state,
            name,
            buffer: output.audio.get(..),
            source_frames: n,
            channels: output.channels,
            start: 0,
            end: n,
            destination: None,
        })
        .is_ok();
        if ok {
            wrote += 1;
        }
    }
    if wrote == STEMS.len() {
        notice("done: 4 stems created");
    } else if wrote > 0 {
        notice("partial: some stems failed");
    } else {
        notice("could not create pads");
    }
    wrote > 0
}

impl Mod for StemLoop {
    fn on_start(&mut self) {
        // Lets MPC Grid turn pad knobs live while it plays. See live.rs.
        live::start();
    }

    fn on_button(&mut self, event: ButtonEvent) -> ButtonFlow {
        // Any key press dismisses a lingering notice (e.g. the startup banner),
        // so it can always be cleared by hand, not only by its timeout.
        if event.pressed && !self.menu_open {
            clear_notice();
        }
        // The Fit Loop wizard owns DATA while it is open.
        if self.fit.is_some() && event.code == KEY_DATA && event.pressed {
            if event.shift {
                // SHIFT + DATA cancels; restore the pad's loop to how it was.
                if let Some(f) = self.fit.take() {
                    restore_pad(f.layers, f.orig_start, f.orig_end, f.orig_loop);
                }
                draw::repaint_painted();
            } else {
                self.fit_advance(); // step through bars -> declick -> slide -> dest
            }
            return ButtonFlow::Consume;
        }
        // The Pitch / Stretch tool owns DATA while it is open.
        if self.pv.is_some() && event.code == KEY_DATA && event.pressed {
            if event.shift {
                self.pv = None; // cancel
                draw::repaint_painted();
            } else {
                self.pv_render();
            }
            return ButtonFlow::Consume;
        }
        // The Reloop tool owns DATA while it is open.
        if self.reloop.is_some() && event.code == KEY_DATA && event.pressed {
            if event.shift {
                self.reloop = None; // cancel
                draw::repaint_painted();
            } else {
                self.reloop_render();
            }
            return ButtonFlow::Consume;
        }
        if event.code == KEY_DATA && event.pressed {
            if event.shift {
                // SHIFT + DATA toggles the tool menu. Keep the raw event for a
                // later CHOP replay (split chop-exit / auto-chop chop-enter).
                if let Ok(mut t) = TRIGGER.lock() {
                    *t = event.bytes;
                }
                self.menu_open = !self.menu_open;
                self.menu_until = clock::now_ms() + MENU_MS;
                draw::repaint_painted();
                return ButtonFlow::Consume;
            }
            if self.menu_open {
                // DATA press with the menu open runs the highlighted tool.
                self.run_selected();
                return ButtonFlow::Consume;
            }
        }
        ButtonFlow::Forward
    }

    fn on_encoder(&mut self, event: EncoderEvent) -> EncoderFlow {
        // While a project loads, the app calls the encoder hook for each object it
        // builds, 8 times with 0..7 -- not turns. A real turn never reads 0, so an
        // object that sends a 0 is passed straight on from then on.
        if let Ok(mut fake) = NOT_ENCODERS.lock() {
            if event.delta == 0 || fake.contains(&event.surface) {
                if event.delta == 0 && !fake.contains(&event.surface) && fake.len() < 4096 {
                    fake.push(event.surface);
                }
                return EncoderFlow::Forward;
            }
        }
        if self.reloop.is_some() {
            self.reloop_encoder(event.delta);
            return EncoderFlow::Consume;
        }
        if self.pv.is_some() {
            self.pv_encoder(event.delta);
            return EncoderFlow::Consume;
        }
        if self.fit.is_some() {
            self.fit_encoder(event.delta);
            return EncoderFlow::Consume;
        }
        if !self.menu_open {
            return EncoderFlow::Forward;
        }
        let count = TOOLS.len();
        if event.delta > 0 {
            self.menu_index = (self.menu_index + 1) % count;
        } else if event.delta < 0 {
            self.menu_index = (self.menu_index + count - 1) % count;
        }
        self.menu_until = clock::now_ms() + MENU_MS;
        draw::repaint_painted();
        EncoderFlow::Consume
    }

    fn on_paint(&mut self, graphics: &mut draw::Graphics, event: PaintEvent) {
        // Only act on the Sample page: off it, do nothing so the app's own
        // screens (e.g. the SEQ tempo dialog) stay responsive.
        if !event.sample_page {
            return;
        }
        // On the first Sample-page paint after loading, confirm the mod is live.
        // Standalone only -- stay quiet when combined with another mod.
        if !self.startup_shown {
            self.startup_shown = true;
            if !combined_with_other() {
                notice_for("ready -- SHIFT+DATA for tools", STARTUP_MS);
            }
        }
        // Auto-close the menu after a spell of no input.
        if self.menu_open && clock::now_ms() >= self.menu_until {
            self.menu_open = false;
        }
        // Draw on the UI thread only (no background pump).
        if let Some(r) = self.reloop.as_ref() {
            draw_reloop(*graphics, r);
        } else if let Some(s) = self.pv.as_ref() {
            draw_pv(*graphics, s);
        } else if let Some(f) = self.fit.as_ref() {
            draw_fit(*graphics, f);
        } else if self.menu_open {
            draw_menu(*graphics, self.menu_index);
        } else if self.task.is_some() {
            draw_banner(*graphics, "STEM SPLIT", "separation in progress...");
        } else if let Ok(n) = NOTICE.lock() {
            if clock::now_ms() < n.1 && !n.0.is_empty() {
                draw_banner(*graphics, "STEMLOOP", &n.0);
            }
        }
        // While the menu or a notice is on screen, keep asking for repaints so it
        // erases itself the moment it expires. An idle app paints only on events,
        // so without this the last banner frame could linger well past its time.
        if self.menu_open
            || self.fit.is_some()
            || self.pv.is_some()
            || self.reloop.is_some()
            || notice_active()
        {
            draw::repaint_painted();
        }
        let screen = page::screen();
        self.finish(screen);
        self.apply_chop(screen);
        self.leave_chop(screen);
    }
}

mpc_sample_sdk::export_mod!(StemLoop);
