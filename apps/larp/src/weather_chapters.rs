//! The weather season following the story chapters (`LARP_WEATHER=chapters`, opt-in), after
//! ZiZc3's VI-Patch ("Weather fix" 3.3 by ZiZc3, TaPiOn- and idarius, github.com/ZiZc3/VI-Patch,
//! PS5 01.002.001): the same logic, found again in the Xbox title (game_scarlett_master.exe
//! 1.0.2.1, image offsets below) and written here in Rust. Only the retail build is touched.
//!
//! The bug: the weather stays in the first chapter's season (winter) whatever the story's
//! progress, so the weather of the later seasons never comes. Each time the title updates its
//! weather (+0x2370f50, entered through a hook on its first bytes), this:
//! 1. leaves everything alone while a script or mission holds the weather (the weather
//!    manager's override fields: +0xab461d0 a byte, +0xab461e8 a type or -1, +0xab461cc a
//!    transition or below zero; the title's own update reads the same fields);
//! 2. looks up five story flags, latest first, in the title's flag table (+0x9df7a28 its
//!    capacity, a power of two; +0x9df7a2c the count used; +0x9df7a30 its entries, 12 bytes
//!    each, keyed by the flag's hash at `hash & (capacity - 1)` and probed on, 0 empty; the
//!    title's own lookup is at +0x1ac6620);
//! 3. for the first flag there, asks for that chapter's season (a weather cycle set and a
//!    cycle of it, by hash) through the title's own +0x2370890, under the weather lock
//!    (+0xab45e60; +0x4b40 takes it, +0x4d9dab0 lets it go), as its callers at +0x4c39af0 do;
//! 4. watches the next 600 updates and asks again (once a quarter as long) if the title went
//!    back to the cycle it had before. After 8 failed asks it leaves that chapter alone.
//!
//! The active cycle is read as the title keeps it: +0xab46538 the cycle sets (24 bytes each:
//! the hash, the cycles at +8, their count at +0x10), +0xab46540 their count, +0xab46548 the
//! active set and +0xab4654c the active cycle (cycles of 40 bytes, the hash first).
//!
//! Unlike VI-Patch the state starts again when the flag table is emptied or replaced (another
//! save loading), so a loaded save gets its chapter's season again. Every address is checked
//! against the instructions that use it before anything is hooked; a mismatch leaves this out.

/// The retail build these offsets are for (1.0.2.1, the BLAKE3 of the exe).
const RETAIL_BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

/// Hooks the weather update when `LARP_WEATHER=chapters` asks for it and the image (BLAKE3
/// `hash`, `size` bytes at `base`) is the retail build. Call before the title runs.
pub fn install_if_asked(hash: &str, base: usize, size: usize) {
    let asked = std::env::var("LARP_WEATHER").is_ok_and(|v| v.trim().eq_ignore_ascii_case("chapters"));
    if !asked {
        return;
    }
    if hash != RETAIL_BUILD {
        tracing::warn!("title patch: LARP_WEATHER=chapters left out: its offsets are for the 1.0.2.1 retail build only");
        return;
    }
    match install(base, size) {
        Ok(done) => tracing::info!("title patch: {done}"),
        Err(why) => tracing::warn!("title patch: LARP_WEATHER=chapters left out: {why}"),
    }
}

use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering::Relaxed};

const WEATHER_UPDATE: usize = 0x237_0f50;
/// push rsi ; sub rsp, 0x50
const WEATHER_UPDATE_PROLOGUE: [u8; 5] = [0x56, 0x48, 0x83, 0xec, 0x50];
const HELD_BY_SCRIPT: usize = 0xab4_61d0;
const FORCED_TYPE: usize = 0xab4_61e8;
const TRANSITION: usize = 0xab4_61cc;
const FLAGS_CAPACITY: usize = 0x9df_7a28;
const FLAGS_USED: usize = 0x9df_7a2c;
const FLAGS_ENTRIES: usize = 0x9df_7a30;
const SETS: usize = 0xab4_6538;
const SET_COUNT: usize = 0xab4_6540;
const ACTIVE_SET: usize = 0xab4_6548;
const ACTIVE_CYCLE: usize = 0xab4_654c;
const WEATHER_LOCK: usize = 0xab4_5e60;
const LOCK: usize = 0x4b40;
const UNLOCK: usize = 0x4d9_dab0;
const SET_CYCLE_BY_HASH: usize = 0x237_0890;

/// The chapters, latest first: the story flag, the cycle set (season) and its cycle (VI-Patch's).
const CHAPTERS: [(u32, u32, u32, &str); 5] = [
    (0x9817_5b29, 0x6c51_f409, 0xb0f3_4e0c, "autumn"),
    (0x47b0_3a5c, 0x91f6_d955, 0xe402_eeea, "summer"),
    (0x35c1_167e, 0x6a4f_dbc9, 0x6f9d_6d8a, "spring"),
    (0x63f7_f2eb, 0x6a4f_dbc9, 0x011c_fbc6, "spring (late)"),
    (0x0161_2dbb, 0x3eac_282a, 0xd74c_17e3, "winter"),
];
const WATCH: u32 = 600;
const MOST_ASKS: u32 = 8;

static BASE: AtomicUsize = AtomicUsize::new(0);
/// The chapter cycle asked for (0: none yet), the updates left to watch, the asks that failed,
/// the cycle the title had before, and the flag table's entries as last seen.
static TARGET: AtomicU32 = AtomicU32::new(0);
static WATCHING: AtomicU32 = AtomicU32::new(0);
static FAILED: AtomicU32 = AtomicU32::new(0);
static BEFORE: AtomicU32 = AtomicU32::new(0);
static SEEN_ENTRIES: AtomicUsize = AtomicUsize::new(0);

/// The target of the rip-relative operand of the instruction of `len` bytes at `at` whose
/// displacement starts at byte `disp`, or of its rel32 for a call or jump (`disp` 1, `len` 5).
fn operand(base: usize, size: usize, at: usize, len: usize, disp: usize) -> Option<usize> {
    if at + len > size {
        return None;
    }
    // SAFETY: inside the mapped image (checked against its size).
    let d = unsafe { std::ptr::read_unaligned((base + at + disp) as *const i32) };
    Some((at as i64 + len as i64 + i64::from(d)) as usize)
}

fn opcode(base: usize, at: usize, want: &[u8]) -> bool {
    // SAFETY: callers check `at` against the image's size through `operand` first.
    unsafe { std::slice::from_raw_parts((base + at) as *const u8, want.len()) == want }
}

/// Every address above, checked against the instructions of the title that use it.
fn checks(base: usize, size: usize) -> Result<(), String> {
    // (where, length, displacement at, opcode bytes, what it must reach, what it is)
    let uses: [(usize, usize, usize, &[u8], usize, &str); 14] = [
        (0x237_0f62, 7, 2, &[0x80, 0x3d], HELD_BY_SCRIPT, "the update's held-by-script test"),
        (0x237_0f9b, 7, 2, &[0x83, 0x3d], TRANSITION, "the update's transition test"),
        (0x237_0976, 6, 2, &[0x8b, 0x05], FORCED_TYPE, "the forced type read"),
        (0x237_0fa8, 6, 2, &[0x8b, 0x05], ACTIVE_SET, "the update's active set read"),
        (0x237_0fae, 7, 3, &[0x48, 0x8b, 0x0d], SETS, "the update's cycle sets read"),
        (0x237_0fb5, 6, 2, &[0x8b, 0x15], ACTIVE_CYCLE, "the update's active cycle read"),
        (0x236_fb3c, 7, 3, &[0x0f, 0xb7, 0x15], SET_COUNT, "the cycle set count read"),
        (0x1ac_662f, 7, 3, &[0x44, 0x8b, 0x05], FLAGS_CAPACITY, "the flag lookup's capacity read"),
        (0x1ac_6642, 7, 3, &[0x48, 0x8b, 0x05], FLAGS_ENTRIES, "the flag lookup's entries read"),
        (0x3b2_6d10, 6, 2, &[0xff, 0x05], FLAGS_USED, "the flag insert's count"),
        (0x4c3_9b00, 7, 3, &[0x48, 0x8d, 0x0d], WEATHER_LOCK, "the weather lock"),
        (0x4c3_9b07, 5, 1, &[0xe8], LOCK, "the lock call"),
        (0x4c3_9b46, 5, 1, &[0xe8], SET_CYCLE_BY_HASH, "the set-cycle-by-hash call"),
        (0x4c3_9b59, 5, 1, &[0xe9], UNLOCK, "the unlock jump"),
    ];
    for (at, len, disp, op, want, what) in uses {
        match operand(base, size, at, len, disp) {
            Some(got) if got == want && opcode(base, at, op) => {}
            got => return Err(format!("{what} at title+{at:#x} does not reach title+{want:#x} ({got:x?})")),
        }
    }
    if !opcode(base, WEATHER_UPDATE, &WEATHER_UPDATE_PROLOGUE) {
        return Err(format!("the weather update at title+{WEATHER_UPDATE:#x} does not start as expected"));
    }
    Ok(())
}

/// Hooks the weather update of the image of `size` bytes at `base`. Call before the title runs.
pub fn install(base: usize, size: usize) -> Result<String, String> {
    checks(base, size)?;
    BASE.store(base, Relaxed);
    // SAFETY: the title's mapped code, its prologue compared in `checks` (position independent,
    // whole instructions); no title thread runs yet.
    unsafe { larp_loader::callhook::hook_entry(base + WEATHER_UPDATE, &WEATHER_UPDATE_PROLOGUE, on_update) }
        .map_err(|e| format!("the weather update not hooked: {e}"))?;
    Ok("weather follows the story chapters' seasons (LARP_WEATHER=chapters; after ZiZc3's VI-Patch Weather fix 3.3)".into())
}

fn at<T: Copy>(rva: usize) -> T {
    // SAFETY: a global of the mapped image (checked in `checks`).
    unsafe { std::ptr::read_volatile((BASE.load(Relaxed) + rva) as *const T) }
}

/// Whether `hash` is in the title's flag table.
fn flag_set(capacity: u32, entries: usize, hash: u32) -> bool {
    let mask = capacity - 1;
    let mut slot = hash & mask;
    for _ in 0..capacity {
        // SAFETY: an entry of the title's table (`capacity` entries of 12 bytes at `entries`).
        let key = unsafe { std::ptr::read_volatile((entries + slot as usize * 12) as *const u32) };
        if key == 0 {
            return false;
        }
        if key == hash {
            return true;
        }
        slot = (slot + 1) & mask;
    }
    false
}

/// The hash of the active weather cycle, if the title has one.
fn active_cycle() -> Option<u32> {
    let (set, cycle, count, sets) = (at::<u32>(ACTIVE_SET), at::<u32>(ACTIVE_CYCLE), at::<u16>(SET_COUNT), at::<usize>(SETS));
    if set >= u32::from(count) || sets == 0 {
        return None;
    }
    let entry = sets + set as usize * 24;
    // SAFETY: the title's cycle set `set` of `count` (checked), as its own code reads it.
    let (cycles, cycle_count) = unsafe {
        (std::ptr::read_volatile((entry + 8) as *const usize), std::ptr::read_volatile((entry + 0x10) as *const u16))
    };
    if cycle >= u32::from(cycle_count) || cycles == 0 {
        return None;
    }
    // SAFETY: the set's cycle `cycle` of `cycle_count` (checked).
    Some(unsafe { std::ptr::read_volatile((cycles + cycle as usize * 40) as *const u32) })
}

/// Asks the title for the cycle set `set` and its cycle `cycle`, as its own callers do.
fn ask(set: u32, cycle: u32) {
    let base = BASE.load(Relaxed);
    // SAFETY: the title's lock, unlock and set-by-hash functions (checked in `checks`), called
    // on the title thread that runs its weather update, with the arguments its callers pass.
    unsafe {
        let lock: unsafe extern "C" fn(usize) = std::mem::transmute(base + LOCK);
        let unlock: unsafe extern "C" fn(usize) = std::mem::transmute(base + UNLOCK);
        let set_by_hash: unsafe extern "C" fn(u32, u32) = std::mem::transmute(base + SET_CYCLE_BY_HASH);
        lock(base + WEATHER_LOCK);
        set_by_hash(set, cycle);
        unlock(base + WEATHER_LOCK);
    }
}

unsafe extern "C" fn on_update(_regs: *mut larp_loader::callhook::Regs) {
    tick();
}

/// What the fix last reported once (so a state is named in the log once, not every update).
static SAID: AtomicU32 = AtomicU32::new(u32::MAX);

/// Logs `what` once each time it changes.
fn say(what: u32, line: impl FnOnce()) {
    if SAID.swap(what, Relaxed) != what {
        line();
    }
}

fn tick() {
    if at::<u8>(HELD_BY_SCRIPT) != 0 || at::<u32>(FORCED_TYPE) != u32::MAX || at::<i32>(TRANSITION) >= 0 {
        say(1, || {
            tracing::info!(
                held = at::<u8>(HELD_BY_SCRIPT),
                forced = at::<i32>(FORCED_TYPE),
                transition = at::<i32>(TRANSITION),
                "weather: held by a script or mission; the chapter's season waits"
            )
        });
    }
    if at::<u8>(HELD_BY_SCRIPT) != 0 || at::<u32>(FORCED_TYPE) != u32::MAX || at::<i32>(TRANSITION) >= 0 {
        return;
    }
    let (capacity, entries, used) = (at::<u32>(FLAGS_CAPACITY), at::<usize>(FLAGS_ENTRIES), at::<u32>(FLAGS_USED));
    if capacity == 0 || !capacity.is_power_of_two() || entries == 0 {
        return;
    }
    // Another table (or, below, an empty one while a save loads): start again.
    if SEEN_ENTRIES.swap(entries, Relaxed) != entries {
        TARGET.store(0, Relaxed);
        WATCHING.store(0, Relaxed);
        FAILED.store(0, Relaxed);
    }
    let Some(&(_, set, cycle, season)) = CHAPTERS.iter().find(|c| flag_set(capacity, entries, c.0)) else {
        say(2, || tracing::info!(capacity, used, "weather: no chapter flag set yet; the title's weather as it is"));
        TARGET.store(0, Relaxed);
        return;
    };
    say(3 + cycle % 1000, || {
        tracing::info!(season, active = format_args!("{:#010x}", active_cycle().unwrap_or(0)), "weather: the story's chapter found")
    });
    let target = TARGET.load(Relaxed);
    if target == cycle && WATCHING.load(Relaxed) == 0 {
        return;
    }
    let Some(now) = active_cycle() else { return };
    if target == cycle {
        // Watching: ask again if the title went back to what it had.
        let left = WATCHING.load(Relaxed).saturating_sub(1);
        WATCHING.store(left, Relaxed);
        if now != cycle && now == BEFORE.load(Relaxed) && CHAPTERS.iter().any(|c| c.2 == now) {
            WATCHING.store(left / 4, Relaxed);
            ask(set, cycle);
            tracing::info!(season, from = format_args!("{now:#010x}"), "weather: the chapter's season asked for again");
        }
        return;
    }
    BEFORE.store(now, Relaxed);
    if now == cycle {
        TARGET.store(cycle, Relaxed);
        WATCHING.store(WATCH, Relaxed);
        FAILED.store(0, Relaxed);
        tracing::info!(season, "weather: the title already has the chapter's season");
        return;
    }
    ask(set, cycle);
    if active_cycle() == Some(cycle) {
        TARGET.store(cycle, Relaxed);
        WATCHING.store(WATCH, Relaxed);
        FAILED.store(0, Relaxed);
        tracing::info!(season, from = format_args!("{now:#010x}"), "weather: the chapter's season set");
    } else if FAILED.fetch_add(1, Relaxed) + 1 >= MOST_ASKS {
        TARGET.store(cycle, Relaxed);
        WATCHING.store(0, Relaxed);
        FAILED.store(0, Relaxed);
        tracing::warn!(season, "weather: the title did not take the chapter's season; left as it is");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_flag_is_found_where_the_title_probes_for_it() {
        let mut table = vec![0u32; 16 * 3];
        let entries = table.as_mut_ptr() as usize;
        // 0x0161_2dbb & 15 = 11; put it one further on (its slot taken).
        table[11 * 3] = 0x1000_000b;
        table[12 * 3] = 0x0161_2dbb;
        assert!(flag_set(16, entries, 0x0161_2dbb));
        assert!(flag_set(16, entries, 0x1000_000b));
        assert!(!flag_set(16, entries, 0x9817_5b29));
    }

    #[test]
    fn other_bytes_are_left_alone() {
        let image = vec![0xccu8; 0x600_0000];
        assert!(install(image.as_ptr() as usize, image.len()).is_err());
        assert!(install(image.as_ptr() as usize, 16).is_err());
    }

    #[test]
    fn the_chapters_cycles_differ() {
        for (i, a) in CHAPTERS.iter().enumerate() {
            for b in &CHAPTERS[i + 1..] {
                assert_ne!(a.2, b.2);
                assert_ne!(a.0, b.0);
            }
        }
    }
}
