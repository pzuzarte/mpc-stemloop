//! Boot-time mod PICKER for the MPC Sample.
//!
//! A card can hold several feature mods under `autorun/mods/`; autorun.sh copies
//! them to `/run/mods/` (the card is noexec) and LD_PRELOADs THIS picker instead
//! of a feature mod. At startup the picker draws a selectable list, counts down
//! (defaulting to the last choice, persisted in /data), reads the encoder/pads,
//! then loads the chosen mod and hands over.
//!
//! HANDOFF = restart-with-preload. The picker writes a systemd drop-in setting
//! `LD_PRELOAD` to the chosen mod and restarts the `ac50` service, so the chosen
//! mod comes up as the SOLE preload in a fresh process. This is the only way to
//! host mods that hook by ALSA symbol INTERPOSITION (e.g. SampQOL's mpcqol.so,
//! and our SDK's audio taps): a late dlopen cannot interpose symbols the app has
//! already bound. It also sidesteps the SDK hook-collision entirely (one mod per
//! process) and works for any mod type (SDK-hooked or interposition). The cost is
//! a brief (~10s) app relaunch on selection.
//!
//! Nothing here may panic -- a panic in a preloaded library aborts the sampler.

use std::sync::Mutex;

use mpc_sample_sdk::platform::clock;
use mpc_sample_sdk::{
    ButtonEvent, ButtonFlow, EncoderEvent, EncoderFlow, Mod, PadAction, PadEvent, PadFlow,
    PaintEvent, draw,
};

/// Where autorun.sh stages the feature mods (the card is noexec).
const MODS_DIR: &str = "/run/mods";
/// Helper script (staged by autorun.sh) that sets the LD_PRELOAD drop-in and
/// restarts ac50 into the chosen mod.
const SELECT_SH: &str = "/run/picker-select.sh";
/// Persisted last choice (mod file name).
const CHOICE_FILE: &str = "/data/picker_choice.txt";
/// Diagnostics.
const LOG_FILE: &str = "/data/picker.txt";
/// Countdown before auto-selecting the default, in ms.
const COUNTDOWN_MS: i64 = 6000;
/// Left by StemLoop's "Switch Mod...": the picker was asked for, so it waits for a
/// choice instead of counting down.
const WANTED_FILE: &str = "/run/picker-wanted";
/// DATA / encoder-push key code.
const KEY_DATA: u32 = 0x6f;
/// Sentinel "file" for the "boot stock, no mod" menu entry. picker-select.sh
/// clears LD_PRELOAD (not even the picker) for this one.
const NONE_SENTINEL: &str = "__none__";

/// One shared picker state (driven from the app's UI thread; a Mutex keeps it
/// sound and simple).
struct State {
    /// (display name, file name) of each feature mod found.
    mods: Vec<(String, String)>,
    /// Highlighted entry.
    index: usize,
    /// Countdown deadline (ms); 0 until the first paint.
    deadline: i64,
    /// Whether the list has been scanned.
    inited: bool,
    /// Whether a mod has been handed off to (picker goes passive).
    handed_off: bool,
    /// Objects the encoder hook was called for that aren't the encoder.
    not_encoders: Vec<usize>,
    /// Opened from "Switch Mod...": wait for a choice, no countdown.
    waiting: bool,
}

static STATE: Mutex<State> = Mutex::new(State {
    mods: Vec::new(),
    index: 0,
    deadline: 0,
    inited: false,
    handed_off: false,
    not_encoders: Vec::new(),
    waiting: false,
});

fn log(line: &str) {
    use std::io::Write;
    if let Ok(mut file) = std::fs::OpenOptions::new().create(true).append(true).open(LOG_FILE) {
        let _ = file.write_all(line.as_bytes());
    }
}

/// A friendly label for a mod file name.
fn pretty(name: &str) -> String {
    let stem = name.strip_suffix(".so").unwrap_or(name);
    let low = stem.to_ascii_lowercase();
    if low.contains("qol") {
        "SampQOL".to_string()
    } else if low.contains("stemloop") {
        "StemLoop".to_string()
    } else {
        stem.to_string()
    }
}

/// Scan MODS_DIR for *.so (any name; the picker itself is not placed here).
fn scan_mods() -> Vec<(String, String)> {
    let mut out = Vec::new();
    if let Ok(entries) = std::fs::read_dir(MODS_DIR) {
        for e in entries.flatten() {
            let path = e.path();
            if path.extension().and_then(|s| s.to_str()) == Some("so") {
                if let Some(file) = path.file_name().and_then(|s| s.to_str()) {
                    out.push((pretty(file), file.to_string()));
                }
            }
        }
    }
    out.sort();
    out
}

impl State {
    /// Scan + load the last choice; start the countdown. Runs on the first paint.
    fn init(&mut self) {
        self.inited = true;
        // The "boot stock" entry is always first, then the scanned mods.
        let mut mods = vec![("None (stock)".to_string(), NONE_SENTINEL.to_string())];
        mods.extend(scan_mods());
        self.mods = mods;
        // Fresh card (no saved choice) defaults to the first real mod, not stock,
        // so the card is useful out of the box. A persisted choice (incl. "None")
        // overrides this.
        // StemLoop when it's on the card, else the first real mod.
        self.index = self.mods.iter().position(|(_, f)| f.to_ascii_lowercase().contains("stemloop"))
            .unwrap_or(usize::from(self.mods.len() > 1));
        if let Ok(last) = std::fs::read_to_string(CHOICE_FILE) {
            let last = last.trim();
            if let Some(i) = self.mods.iter().position(|(_, f)| f == last) {
                self.index = i;
            }
        }
        self.waiting = std::path::Path::new(WANTED_FILE).exists();
        self.deadline = clock::now_ms() + COUNTDOWN_MS;
        log(&format!(
            "picker init: {} mod(s) in {MODS_DIR}, default idx {}\n",
            self.mods.len(),
            self.index
        ));
    }

    /// Commit the highlighted mod: persist, then spawn the helper that sets the
    /// LD_PRELOAD drop-in and restarts ac50 into it.
    fn handoff(&mut self) {
        if self.handed_off || self.mods.is_empty() {
            return;
        }
        let (label, file) = self.mods[self.index.min(self.mods.len() - 1)].clone();
        let _ = std::fs::write(CHOICE_FILE, &file);
        let _ = std::fs::remove_file(WANTED_FILE);
        self.handed_off = true;
        // "None" -> clear LD_PRELOAD (boot stock); a mod -> preload its .so.
        let arg = if file == NONE_SENTINEL {
            "none".to_string()
        } else {
            format!("{MODS_DIR}/{file}")
        };
        log(&format!("picker handoff {label} ({file}): arg={arg} + restart ac50\n"));
        // setsid so the helper survives the ac50 restart that kills this process.
        let _ = std::process::Command::new("setsid")
            .arg("sh")
            .arg(SELECT_SH)
            .arg(&arg)
            .spawn();
    }
}

/// The picker mod.
#[derive(Default)]
pub struct Picker;

impl Mod for Picker {
    fn on_paint(&mut self, graphics: &mut draw::Graphics, _event: PaintEvent) {
        let Ok(mut st) = STATE.lock() else {
            return;
        };
        if st.handed_off {
            return;
        }
        if !st.inited {
            st.init();
        }
        let now = clock::now_ms();
        if !st.waiting && now >= st.deadline {
            st.handoff();
            return;
        }
        let remaining = ((st.deadline - now) / 1000) + 1;
        let hint = if st.waiting {
            "turn: choose   DATA/pad: load".to_string()
        } else {
            format!("turn: choose   DATA/pad: load   ({remaining}s)")
        };

        let g = *graphics;
        g.colour(0xff10_1014);
        g.rect(16, 16, 288, 208);
        g.colour(0xffff_cc00);
        g.text("SELECT MOD", 32, 22, 256, 16, 13.0);
        g.colour(0xff80_8088);
        g.text(
            &hint,
            32,
            41,
            256,
            12,
            9.0,
        );

        if st.mods.is_empty() {
            g.colour(0xffff_6060);
            g.text("no mods in /run/mods", 40, 90, 240, 16, 11.0);
        } else {
            for (i, (label, _)) in st.mods.iter().enumerate().take(8) {
                let y = 62 + (i as i32) * 20;
                if i == st.index {
                    g.colour(0xffff_cc00);
                    g.rect(32, y - 2, 240, 20);
                    g.colour(0xff10_1014);
                } else {
                    g.colour(0xffff_ffff);
                }
                g.text(label, 40, y, 224, 16, 11.0);
            }
        }
        draw::repaint_painted();
    }

    fn on_encoder(&mut self, event: EncoderEvent) -> EncoderFlow {
        if let Ok(mut st) = STATE.lock() {
            if st.handed_off || st.mods.is_empty() {
                return EncoderFlow::Forward;
            }
            // While the app loads a project, the encoder hook is also called for each
            // object it builds, 8 times with 0..7 -- not turns. These moved the choice
            // off the default and kept restarting the countdown. A real turn never
            // reads 0, so an object that sends a 0 is ignored from then on.
            if event.delta == 0 || st.not_encoders.contains(&event.surface) {
                if event.delta == 0 && !st.not_encoders.contains(&event.surface) {
                    st.not_encoders.push(event.surface);
                }
                // They come while the app is still loading, behind its loading screen,
                // so the countdown waits until they stop and the menu can be seen.
                st.deadline = clock::now_ms() + COUNTDOWN_MS;
                return EncoderFlow::Forward;
            }
            let n = st.mods.len();
            if event.delta > 0 {
                st.index = (st.index + 1) % n;
            } else if event.delta < 0 {
                st.index = (st.index + n - 1) % n;
            }
            st.deadline = clock::now_ms() + COUNTDOWN_MS;
            draw::repaint_painted();
            return EncoderFlow::Consume;
        }
        EncoderFlow::Forward
    }

    fn on_button(&mut self, event: ButtonEvent) -> ButtonFlow {
        if event.code == KEY_DATA && event.pressed {
            if let Ok(mut st) = STATE.lock() {
                if !st.handed_off {
                    st.handoff();
                    return ButtonFlow::Consume;
                }
            }
        }
        ButtonFlow::Forward
    }

    fn on_pad(&mut self, event: PadEvent) -> PadFlow {
        if matches!(event.action, PadAction::Press) {
            if let Ok(mut st) = STATE.lock() {
                if !st.handed_off && !st.mods.is_empty() {
                    let pad = event.pad.max(0) as usize;
                    if pad < st.mods.len() {
                        st.index = pad;
                    }
                    st.handoff();
                    return PadFlow::Consume;
                }
            }
        }
        PadFlow::Forward
    }
}

mpc_sample_sdk::export_mod!(Picker);
