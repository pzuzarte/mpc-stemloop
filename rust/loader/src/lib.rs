//! Phase 0 spike: a minimal LD_PRELOAD loader. Its `.init_array` constructor
//! runs at app startup and `dlopen()`s the real feature mod
//! (`/run/feature-mod.so`) with RTLD_NOW|RTLD_GLOBAL, instead of the feature mod
//! being preloaded directly. This proves whether the SDK's hook install (an
//! `.init_array` -> code-patching path) still works when the mod is loaded late
//! via dlopen rather than by the dynamic loader's preload.
//!
//! Writes a one-line result to /data/loader.txt for diagnostics.

use core::ffi::{c_char, c_int, c_void};

// dlopen/dlerror live in libc on this glibc; declare them directly so the loader
// needs no crate dependencies.
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

const RTLD_NOW: c_int = 2;
const RTLD_GLOBAL: c_int = 0x100;

/// Path to the feature mod the loader pulls in at startup.
const FEATURE_MOD: &[u8] = b"/run/feature-mod.so\0";

#[used]
#[cfg_attr(target_os = "linux", unsafe(link_section = ".init_array"))]
static LOADER_ENTRY: extern "C" fn() = {
    extern "C" fn start() {
        // SAFETY: FEATURE_MOD is a NUL-terminated C string; dlopen reads it.
        let handle = unsafe { dlopen(FEATURE_MOD.as_ptr() as *const c_char, RTLD_NOW | RTLD_GLOBAL) };
        let msg = if handle.is_null() {
            // SAFETY: dlerror returns a NUL-terminated string or null.
            let err = unsafe { dlerror() };
            let detail = if err.is_null() {
                String::from("(no dlerror)")
            } else {
                // SAFETY: err is a valid NUL-terminated C string.
                unsafe { core::ffi::CStr::from_ptr(err) }
                    .to_string_lossy()
                    .into_owned()
            };
            format!("dlopen FAILED: {detail}\n")
        } else {
            format!("dlopen OK: handle={handle:p}\n")
        };
        let _ = std::fs::write("/data/loader.txt", msg);
    }
    start
};
