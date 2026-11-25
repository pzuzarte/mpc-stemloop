//! Live knobs: lets MPC Grid turn a pad's knobs while it plays, so drawn knob
//! movements can be heard as they are edited.
//!
//! MPC Grid sends each value as a small SysEx message:
//!   F0 7D 4D 47 01 (<pad> <op hi7> <op lo7> <value hi7> <value lo7>)... F7
//! (7D = non-commercial ID, "MG" = MPC Grid, 01 = set). `pad` is the pad's index
//! (0 = A01), `op` the parameter number the project's own automation uses
//! (514 cutoff, 515 resonance, 1082 filter type, 1043 pitch, 1044 fine pitch)
//! and the value 0..16383 maps to 0..1. Each one goes through the app's own
//! control setter, exactly as turning that pad's knob on the MPC would.
//!
//! The mod opens its own ALSA sequencer client (it runs inside the app
//! process) and subscribes to the USB and DIN MIDI inputs alongside the app,
//! which keeps getting all its MIDI as before and ignores this SysEx. The
//! setter is called from this listener's thread: the app's own screens don't
//! all reach the mod's paint hook, so waiting for the UI thread would hold the
//! values back while the SEQ screen is showing. Stress-tested in the emulator
//! (3200 sets in 8 s while playing and turning K1). libasound is opened at run
//! time, so nothing else in the mod depends on it, and nothing here panics.

use core::ffi::{CStr, c_char, c_int, c_uint, c_void};
use core::sync::atomic::{AtomicBool, Ordering};

use mpc_sample_sdk::platform::control;

const SND_SEQ_OPEN_INPUT: c_int = 2;
const CAP_WRITE: c_uint = 1 << 1;
const CAP_SUBS_WRITE: c_uint = 1 << 6;
const TYPE_MIDI_GENERIC: c_uint = 1 << 1;
const TYPE_APPLICATION: c_uint = 1 << 20;
const EVENT_SYSEX: u8 = 130;
const HEADER: [u8; 5] = [0xF0, 0x7D, 0x4D, 0x47, 0x01];
/// The parameters MPC Grid may set; anything else is ignored.
const PARAMETERS: [i32; 5] = [514, 515, 1082, 1043, 1044];

type Open = unsafe extern "C" fn(*mut *mut c_void, *const c_char, c_int, c_int) -> c_int;
type SetName = unsafe extern "C" fn(*mut c_void, *const c_char) -> c_int;
type CreatePort = unsafe extern "C" fn(*mut c_void, *const c_char, c_uint, c_uint) -> c_int;
type ConnectFrom = unsafe extern "C" fn(*mut c_void, c_int, c_int, c_int) -> c_int;
type EventInput = unsafe extern "C" fn(*mut c_void, *mut *mut u8) -> c_int;

/// Look up one ALSA function.
///
/// # Safety
///
/// `T` must be the function's real signature.
unsafe fn symbol<T>(library: *mut c_void, name: &CStr) -> Option<T> {
    // SAFETY: a plain symbol lookup in a library we opened.
    let address = unsafe { libc::dlsym(library, name.as_ptr()) };
    // SAFETY: the caller's contract on `T`.
    (!address.is_null()).then(|| unsafe { core::mem::transmute_copy::<*mut c_void, T>(&address) })
}

/// The kernel MIDI inputs to listen to: USB ("f_midi") and the DIN jack, but
/// not the pads and knobs ("Control Surface") or the system clients.
fn sources() -> Vec<(c_int, c_int)> {
    let text = std::fs::read_to_string("/proc/asound/seq/clients").unwrap_or_default();
    let mut found = Vec::new();
    let mut client: Option<c_int> = None;
    for line in text.lines() {
        // Client  24 : "External MIDI" [Kernel Legacy]
        if let Some(rest) = line.strip_prefix("Client ") {
            let number = rest.split(':').next().unwrap_or("").trim();
            let name = rest.split('"').nth(1).unwrap_or("");
            let wanted = rest.contains("[Kernel")
                && !name.contains("System")
                && !name.contains("Control Surface")
                && !name.contains("Midi Through");
            client = if wanted { number.parse().ok() } else { None };
        } else if let (Some(number), Some(rest)) = (client, line.trim_start().strip_prefix("Port ")) {
            //   Port   0 : "f_midi" (RWeX) [In/Out]
            let port = rest.split(':').next().unwrap_or("").trim().parse().unwrap_or(0);
            if rest.rsplit('(').next().unwrap_or("").starts_with('R') {
                found.push((number, port));
            }
        }
    }
    found
}

/// Start listening, once. Returns at once; the listening runs on its own thread.
pub fn start() {
    static STARTED: AtomicBool = AtomicBool::new(false);
    if STARTED.swap(true, Ordering::AcqRel) {
        return;
    }
    let _ = std::thread::Builder::new().name("live-knobs".into()).spawn(listen);
}

fn listen() {
    // SAFETY: plain dlopen of the system's ALSA library.
    let library = unsafe { libc::dlopen(c"libasound.so.2".as_ptr(), libc::RTLD_NOW) };
    if library.is_null() {
        return;
    }
    // SAFETY: these are the ALSA functions' signatures.
    let (Some(open), Some(set_name), Some(create_port), Some(connect_from), Some(input)) = (unsafe {
        (
            symbol::<Open>(library, c"snd_seq_open"),
            symbol::<SetName>(library, c"snd_seq_set_client_name"),
            symbol::<CreatePort>(library, c"snd_seq_create_simple_port"),
            symbol::<ConnectFrom>(library, c"snd_seq_connect_from"),
            symbol::<EventInput>(library, c"snd_seq_event_input"),
        )
    }) else {
        return;
    };
    let mut seq: *mut c_void = core::ptr::null_mut();
    // SAFETY: ALSA's own calls on our own handle.
    unsafe {
        if open(&mut seq, c"default".as_ptr(), SND_SEQ_OPEN_INPUT, 0) < 0 || seq.is_null() {
            return;
        }
        set_name(seq, c"StemLoop Live Knobs".as_ptr());
    }
    // SAFETY: as above.
    let port = unsafe {
        create_port(seq, c"in".as_ptr(), CAP_WRITE | CAP_SUBS_WRITE, TYPE_MIDI_GENERIC | TYPE_APPLICATION)
    };
    if port < 0 {
        return;
    }
    for (client, source) in sources() {
        // SAFETY: as above.
        let _ = unsafe { connect_from(seq, port, client, source) };
    }
    let mut message: Vec<u8> = Vec::new();
    loop {
        let mut event: *mut u8 = core::ptr::null_mut();
        // SAFETY: blocking read of the next event; ALSA owns its memory.
        let result = unsafe { input(seq, &mut event) };
        if result < 0 || event.is_null() {
            if result != -libc::ENOSPC {
                std::thread::sleep(core::time::Duration::from_millis(5));
            }
            continue;
        }
        // SAFETY: snd_seq_event_t has its type at 0 and, for SysEx, the packed
        // `{ u32 len; void *ptr }` at 16.
        let (kind, length, data) = unsafe {
            (
                *event,
                core::ptr::read_unaligned(event.add(16).cast::<u32>()) as usize,
                core::ptr::read_unaligned(event.add(20).cast::<*const u8>()),
            )
        };
        if kind != EVENT_SYSEX || data.is_null() || length == 0 || length > 4096 {
            continue;
        }
        // SAFETY: ALSA gives `length` bytes at `data`.
        let bytes = unsafe { core::slice::from_raw_parts(data, length) };
        // A long SysEx can come in pieces; join them until the F7.
        if bytes.first() == Some(&0xF0) {
            message.clear();
        }
        if message.len() + bytes.len() > 4096 {
            message.clear();
            continue;
        }
        message.extend_from_slice(bytes);
        if message.last() == Some(&0xF7) {
            handle(&message);
            message.clear();
        }
    }
}

/// Apply every set in one message.
fn handle(message: &[u8]) {
    let Some(body) = message.strip_prefix(&HEADER).and_then(|rest| rest.strip_suffix(&[0xF7])) else {
        return;
    };
    for set in body.chunks_exact(5) {
        let pad = i32::from(set[0] & 0x7F);
        let op = (i32::from(set[1] & 0x7F) << 7) | i32::from(set[2] & 0x7F);
        let value = ((u32::from(set[3] & 0x7F) << 7) | u32::from(set[4] & 0x7F)) as f32 / 16383.0;
        if PARAMETERS.contains(&op) {
            let _ = control::set(pad, op, value);
        }
    }
}
