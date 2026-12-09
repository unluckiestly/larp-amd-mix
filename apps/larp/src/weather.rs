//! Opt-in weather progression, expired-hold cleanup, and stale-lock release
//! for Xbox Series `1.0.2.1` (`LARP_WEATHER_FIX=1`), ported from
//! `lowbit/ps5-gta6-weather` (using VI-Patch's story-flag season mapping).
//!
//! Uses zero code detours: a lightweight background worker polls the title's
//! weather, clock, and story-flag globals every 3 seconds, validates every
//! heap pointer via `VirtualQuery` and season table hashes before reading,
//! and applies atomic 32/64-bit stores only when no script holds the weather.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicI32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, UNIX_EPOCH};

const BUILD_1_0_2_1_BLAKE3: &str =
    "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

const POLL_INTERVAL: Duration = Duration::from_secs(3);
/// In-game minute delta between polls treated as a save load or time skip.
const JUMP_MINUTES: i64 = 15;
/// In-game minutes (~2.6 real hours) before a continuous script pin is considered stale.
const STALE_PIN_MINUTES: i64 = 24 * 60;
/// In-game minutes (~1 real minute) after a save before a still-active pin is released
/// (GTA never saves during a mission).
const SAVE_GRACE_MINUTES: i64 = 10;

// Xbox Series 1.0.2.1 RVAs (verified against `game_scarlett_master.exe` via Hex-Rays).
const RVA_FLAG_COUNT: usize = 0x9df_7a28;
const RVA_FLAG_TABLE: usize = 0x9df_7a30;
const RVA_DAY_OFFSET: usize = 0xab4_6140;
const RVA_TARGET: usize = 0xab4_61b0;
const RVA_HOLD_UNTIL: usize = 0xab4_61c8;
const RVA_PINNED: usize = 0xab4_61cc;
const RVA_PATTERN_COUNT: usize = 0xab4_6530;
const RVA_SETS: usize = 0xab4_6538;
const RVA_SET_COUNT: usize = 0xab4_6540;
const RVA_ACTIVE: usize = 0xab4_6548;
const RVA_CLOCK: usize = 0xab5_cdc0;

const SET_COUNT: usize = 4;
const MAX_CYCLES: usize = 8;
const MAX_FLAG_SLOTS: usize = 65_536;

/// Story flag -> (season set JOAAT, cycle JOAAT, label), furthest in the story first.
const STORY: [(u32, u32, u32, &str); 5] = [
    (0x9817_5b29, 0x6c51_f409, 0xb0f3_4e0c, "AUTUMN cycle 0"),
    (0x47b0_3a5c, 0x91f6_d955, 0xe402_eeea, "SUMMER cycle 0"),
    (0x35c1_167e, 0x6a4f_dbc9, 0x6f9d_6d8a, "SPRING cycle 1"),
    (0x63f7_f2eb, 0x6a4f_dbc9, 0x011c_fbc6, "SPRING cycle 0"),
    (0x0161_2dbb, 0x3eac_282a, 0xd74c_17e3, "WINTER cycle 1"),
];

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct Clock {
    weekday: i32,
    day: i32,
    month: i32, // 0..=11
    year: i32,
    hour: i32,
    minute: i32,
    second: i32,
    ms: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SetEntry {
    hash: u32,
    pad: u32,
    cycles: u64,
    count: u16,
    capacity: u16,
    pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CycleEntry {
    hash: u32,
    start: i32,
    days: u64,
    count: u16,
    capacity: u16,
    rest: [u8; 20],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FlagEntry {
    hash: u32,
    value: u32,
    extra: u32,
}

const _: () = assert!(
    size_of::<Clock>() == 32
        && size_of::<SetEntry>() == 0x18
        && size_of::<CycleEntry>() == 0x28
        && size_of::<FlagEntry>() == 12
);

/// Stops and joins the background weather worker before the title image unmaps.
pub(crate) struct Guard {
    stop: Arc<(Mutex<bool>, Condvar)>,
    worker: Option<JoinHandle<()>>,
}

impl Drop for Guard {
    fn drop(&mut self) {
        let (lock, cv) = &*self.stop;
        *lock.lock().unwrap_or_else(|e| e.into_inner()) = true;
        cv.notify_all();
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

fn enabled() -> bool {
    std::env::var("LARP_WEATHER_FIX").ok().is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "on" | "yes"
        )
    })
}

/// Starts the opt-in weather worker when `LARP_WEATHER_FIX=1` and `hash` is
/// Xbox Series `1.0.2.1`.
pub(crate) fn start(hash: &str, base: usize, storage: PathBuf) -> Option<Guard> {
    if !enabled()
        || !hash.eq_ignore_ascii_case(BUILD_1_0_2_1_BLAKE3)
        || base == 0
        || !base.is_multiple_of(8)
    {
        return None;
    }
    let stop = Arc::new((Mutex::new(false), Condvar::new()));
    let stop_worker = Arc::clone(&stop);
    let worker = thread::Builder::new()
        .name("larp-weather".into())
        .spawn(move || {
            let mut session = Session::new();
            let (lock, cv) = &*stop_worker;
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            while !*guard {
                drop(guard);
                // SAFETY: `base` stays mapped until `Guard::drop` joins this thread.
                unsafe { poll_once(&mut session, base, &storage) };
                guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                if *guard {
                    break;
                }
                let (g, _) = cv
                    .wait_timeout(guard, POLL_INTERVAL)
                    .unwrap_or_else(|e| e.into_inner());
                guard = g;
            }
        })
        .ok()?;
    tracing::info!("weather: opt-in weather fix active (LARP_WEATHER_FIX=1)");
    Some(Guard {
        stop,
        worker: Some(worker),
    })
}

fn known_season(hash: u32) -> bool {
    matches!(hash, 0x3eac_282a | 0x6a4f_dbc9 | 0x91f6_d955 | 0x6c51_f409)
}

fn clock_valid(c: &Clock) -> bool {
    (0..12).contains(&c.month)
        && (1..=31).contains(&c.day)
        && (0..24).contains(&c.hour)
        && (0..60).contains(&c.minute)
        && (1901..2600).contains(&c.year)
}

/// Monotonic minute key for elapsed/jump comparisons (31-day months).
fn clock_minutes(c: &Clock) -> i64 {
    (((i64::from(c.year) * 12 + i64::from(c.month)) * 31 + i64::from(c.day)) * 1440)
        + i64::from(c.hour) * 60
        + i64::from(c.minute)
}

/// Game time in seconds since 1970-01-01, matching the scale of `HOLD_UNTIL`.
fn clock_seconds(c: &Clock, day_offset: i32) -> i64 {
    let y = i64::from(c.year) - i64::from(c.month < 2);
    let m = i64::from(c.month) + 1;
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let doy = (153 * if m > 2 { m - 3 } else { m + 9 } + 2) / 5 + i64::from(c.day) - 1;
    let days =
        era * 146_097 + yoe * 365 + yoe / 4 - yoe / 100 + doy - 719_468 + i64::from(day_offset);
    days * 86_400 + i64::from(c.hour) * 3600 + i64::from(c.minute) * 60 + i64::from(c.second)
}

#[cfg(windows)]
fn readable_range(addr: usize, len: usize) -> bool {
    const MEM_COMMIT: u32 = 0x1000;
    const PAGE_NOACCESS: u32 = 0x01;
    const PAGE_GUARD: u32 = 0x100;
    const READABLE_MASK: u32 = 0x02 | 0x04 | 0x08 | 0x20 | 0x40 | 0x80;

    #[repr(C)]
    #[derive(Default)]
    struct MemBasicInfo {
        base: usize,
        alloc_base: usize,
        alloc_protect: u32,
        partition_id: u16,
        _pad: u16,
        region_size: usize,
        state: u32,
        protect: u32,
        mem_type: u32,
    }
    #[cfg(target_pointer_width = "64")]
    const _: () = assert!(size_of::<MemBasicInfo>() == 48);
    unsafe extern "system" {
        fn VirtualQuery(
            addr: *const core::ffi::c_void,
            buf: *mut MemBasicInfo,
            len: usize,
        ) -> usize;
    }

    if addr == 0 || len == 0 {
        return false;
    }
    let Some(end) = addr.checked_add(len) else {
        return false;
    };
    let mut cur = addr;
    while cur < end {
        let mut info = MemBasicInfo::default();
        // SAFETY: `info` is a valid output buffer for `VirtualQuery`.
        let queried = unsafe {
            VirtualQuery(
                cur as *const core::ffi::c_void,
                &mut info,
                size_of::<MemBasicInfo>(),
            )
        };
        if queried == 0
            || info.state != MEM_COMMIT
            || info.protect & (PAGE_NOACCESS | PAGE_GUARD) != 0
            || info.protect & READABLE_MASK == 0
        {
            return false;
        }
        let Some(region_end) = info.base.checked_add(info.region_size) else {
            return false;
        };
        if region_end <= cur {
            return false;
        }
        cur = region_end;
    }
    true
}

#[cfg(not(windows))]
fn readable_range(_addr: usize, _len: usize) -> bool {
    false
}

/// Newest modification time (unix seconds) of save files under `storage`, or 0.
fn latest_save_in(storage: &Path) -> i64 {
    let Ok(entries) = std::fs::read_dir(storage) else {
        return 0;
    };
    let mut newest = 0i64;
    let mut check = |p: &Path| {
        if let Ok(meta) = p.metadata()
            && let Ok(mtime) = meta.modified()
            && let Ok(d) = mtime.duration_since(UNIX_EPOCH)
        {
            newest = newest.max(d.as_secs() as i64);
        }
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if matches!(name.as_ref(), "settings" | "cloudcache" | "cloudpers") {
            continue;
        }
        let path = entry.path();
        if path.is_dir() {
            if let Ok(inner) = std::fs::read_dir(&path) {
                for file in inner.flatten() {
                    check(&file.path());
                }
            }
        } else {
            check(&path);
        }
    }
    newest
}

#[derive(Debug)]
struct Session {
    have_last: bool,
    pending: bool,
    idle: bool,
    have_active: bool,
    step: usize,
    last_active: [u32; 2],
    written: [u32; 2],
    last_minutes: i64,
    pin_since: i64,
    saved_at: i64,
    last_save: i64,
    pin_type: i32,
}

#[derive(Debug, PartialEq, Eq)]
struct Decision {
    clear_hold: bool,
    release_pin: Option<&'static str>,
    set_season: Option<([u32; 2], &'static str)>,
}

impl Session {
    fn new() -> Self {
        Self {
            have_last: false,
            pending: false,
            idle: false,
            have_active: false,
            step: usize::MAX,
            last_active: [0; 2],
            written: [u32::MAX; 2],
            last_minutes: 0,
            pin_since: 0,
            saved_at: -1,
            last_save: -1,
            pin_type: -1,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn decide(
        &mut self,
        clock: &Clock,
        day_offset: i32,
        active: [u32; 2],
        want: Option<[u32; 2]>,
        step: usize,
        mut pinned: i32,
        target: i32,
        mut hold_until: i32,
        save_mtime: i64,
    ) -> Decision {
        let clear_hold = hold_until > 0 && i64::from(hold_until) < clock_seconds(clock, day_offset);
        if clear_hold {
            hold_until = 0;
        }
        let minutes = clock_minutes(clock);
        let jumped = self.have_last
            && (minutes < self.last_minutes || minutes - self.last_minutes > JUMP_MINUTES);
        let changed = self.have_active && active != self.last_active;
        let ours = active == self.written;
        if !self.have_last || jumped || step != self.step {
            self.pending = true;
        } else if changed && !ours {
            // A script picked this season on purpose: leave it until the next load or story step.
            self.pending = false;
        }
        self.have_last = true;
        self.last_minutes = minutes;
        self.step = step;
        self.have_active = true;
        self.last_active = active;

        let held = target >= 0 || hold_until != 0;
        let saved = self.last_save >= 0 && save_mtime > self.last_save;
        if save_mtime > self.last_save {
            self.last_save = save_mtime;
        }
        let mut release_pin = None;
        if pinned < 0 || held {
            self.pin_type = -1;
        } else if pinned != self.pin_type || jumped {
            self.pin_type = pinned;
            self.pin_since = minutes;
            self.saved_at = if saved && !jumped { minutes } else { -1 };
        } else {
            if saved {
                self.saved_at = minutes;
            }
            let why = if self.saved_at >= 0 && minutes - self.saved_at >= SAVE_GRACE_MINUTES {
                Some("still on after a save")
            } else if minutes - self.pin_since >= STALE_PIN_MINUTES {
                Some("on for a whole in-game day")
            } else {
                None
            };
            if let Some(why) = why {
                release_pin = Some(why);
                self.pin_type = -1;
                pinned = -1;
            }
        }

        let mut set_season = None;
        if self.pending {
            match want {
                None => self.pending = false,
                Some(w) if w == active => self.pending = false,
                Some(w) if pinned < 0 && !held => {
                    set_season = Some((w, STORY[step].3));
                }
                Some(_) => {}
            }
        }
        Decision {
            clear_hold,
            release_pin,
            set_season,
        }
    }
}

/// # Safety
/// `base` is the mapped title image for `BUILD_1_0_2_1_BLAKE3`.
unsafe fn read_rva<T: Copy>(base: usize, rva: usize) -> Option<T> {
    let addr = base.checked_add(rva)?;
    if !readable_range(addr, size_of::<T>()) {
        return None;
    }
    // SAFETY: `readable_range` confirmed `[addr, addr + size_of::<T>())` is committed & readable.
    Some(unsafe { (addr as *const T).read_unaligned() })
}

/// Index into `STORY` of the furthest set story flag, or `STORY.len()` if none.
///
/// # Safety
/// `base` is the mapped title image for `BUILD_1_0_2_1_BLAKE3`.
unsafe fn story_step(base: usize) -> Option<usize> {
    let slots = unsafe { read_rva::<u32>(base, RVA_FLAG_COUNT)? } as usize;
    let table = unsafe { read_rva::<u64>(base, RVA_FLAG_TABLE)? } as usize;
    if slots == 0 || table == 0 {
        return Some(STORY.len());
    }
    if slots > MAX_FLAG_SLOTS || !slots.is_power_of_two() {
        return None;
    }
    let bytes = slots.checked_mul(size_of::<FlagEntry>())?;
    if !readable_range(table, bytes) {
        return None;
    }
    let mut best = STORY.len();
    for i in 0..slots {
        // SAFETY: `readable_range(table, slots * 12)` verified every entry is readable.
        let entry = unsafe { (table as *const FlagEntry).add(i).read_unaligned() };
        for (k, &(flag, ..)) in STORY[..best].iter().enumerate() {
            if entry.hash == flag {
                best = k;
                break;
            }
        }
    }
    Some(best)
}

enum TableCheck {
    NotLoaded,
    Mismatch,
    Ok(Option<[u32; 2]>),
}

/// # Safety
/// `base` is the mapped title image for `BUILD_1_0_2_1_BLAKE3`.
unsafe fn story_season(base: usize, step: usize, active: [u32; 2]) -> TableCheck {
    let (Some(sets_ptr), Some(set_count), Some(pattern_count)) = (
        unsafe { read_rva::<u64>(base, RVA_SETS) },
        unsafe { read_rva::<u16>(base, RVA_SET_COUNT) },
        unsafe { read_rva::<u16>(base, RVA_PATTERN_COUNT) },
    ) else {
        return TableCheck::NotLoaded;
    };
    if set_count == 0 || pattern_count == 0 {
        return TableCheck::NotLoaded;
    }
    if usize::from(set_count) != SET_COUNT || active[0] as usize >= SET_COUNT {
        return TableCheck::Mismatch;
    }
    let sets_addr = sets_ptr as usize;
    if !readable_range(sets_addr, SET_COUNT * size_of::<SetEntry>()) {
        return TableCheck::NotLoaded;
    }
    let mut found = None;
    for s in 0..SET_COUNT {
        // SAFETY: verified by `readable_range(sets_addr, SET_COUNT * 0x18)`.
        let set = unsafe { (sets_addr as *const SetEntry).add(s).read_unaligned() };
        let n = usize::from(set.count);
        if !known_season(set.hash) || n == 0 || n > MAX_CYCLES {
            return TableCheck::Mismatch;
        }
        let cycles_addr = set.cycles as usize;
        if !readable_range(cycles_addr, n * size_of::<CycleEntry>()) {
            return TableCheck::NotLoaded;
        }
        if s == active[0] as usize && active[1] as usize >= n {
            return TableCheck::Mismatch;
        }
        for i in 0..n {
            // SAFETY: verified by `readable_range(cycles_addr, n * 0x28)`.
            let cycle = unsafe { (cycles_addr as *const CycleEntry).add(i).read_unaligned() };
            if cycle.count == 0 || u32::from(cycle.count) > u32::from(pattern_count) * 4 {
                return TableCheck::Mismatch;
            }
            if step < STORY.len() && set.hash == STORY[step].1 && cycle.hash == STORY[step].2 {
                found = Some([s as u32, i as u32]);
            }
        }
    }
    if step < STORY.len() && found.is_none() {
        TableCheck::Mismatch
    } else {
        TableCheck::Ok(found)
    }
}

/// # Safety
/// `base` is the mapped title image for `BUILD_1_0_2_1_BLAKE3`.
unsafe fn poll_once(session: &mut Session, base: usize, storage: &Path) {
    if session.idle {
        return;
    }
    let (Some(clock), Some(active), Some(pinned), Some(target), Some(hold_until), Some(day_offset)) = (
        unsafe { read_rva::<Clock>(base, RVA_CLOCK) },
        unsafe { read_rva::<[u32; 2]>(base, RVA_ACTIVE) },
        unsafe { read_rva::<i32>(base, RVA_PINNED) },
        unsafe { read_rva::<i32>(base, RVA_TARGET) },
        unsafe { read_rva::<i32>(base, RVA_HOLD_UNTIL) },
        unsafe { read_rva::<i32>(base, RVA_DAY_OFFSET) },
    ) else {
        return;
    };
    if !clock_valid(&clock) {
        return;
    }
    let Some(step) = (unsafe { story_step(base) }) else {
        return;
    };
    let want = match unsafe { story_season(base, step, active) } {
        TableCheck::NotLoaded => return,
        TableCheck::Mismatch => {
            session.idle = true;
            tracing::warn!("weather: season tables do not match expected 1.0.2.1 layout; idling");
            return;
        }
        TableCheck::Ok(w) => w,
    };
    let save_mtime = latest_save_in(storage);
    let decision = session.decide(
        &clock, day_offset, active, want, step, pinned, target, hold_until, save_mtime,
    );
    if decision.clear_hold {
        // SAFETY: aligned 4-byte global inside the mapped title `.bss`.
        unsafe {
            AtomicI32::from_ptr((base + RVA_HOLD_UNTIL) as *mut i32).store(0, Ordering::Release)
        };
        tracing::info!(
            date = %format!("{}-{:02}-{:02} {:02}:{:02}", clock.year, clock.month + 1, clock.day, clock.hour, clock.minute),
            "weather: cleared expired weather hold"
        );
    }
    if let Some(why) = decision.release_pin {
        // SAFETY: aligned 4-byte global inside the mapped title `.bss`.
        unsafe {
            AtomicI32::from_ptr((base + RVA_PINNED) as *mut i32).store(-1, Ordering::Release)
        };
        tracing::info!(
            pinned,
            why,
            date = %format!("{}-{:02}-{:02} {:02}:{:02}", clock.year, clock.month + 1, clock.day, clock.hour, clock.minute),
            "weather: released stale script weather lock"
        );
    }
    if let Some((want_idx, name)) = decision.set_season {
        let packed = u64::from(want_idx[0]) | (u64::from(want_idx[1]) << 32);
        // SAFETY: aligned 8-byte globals (`ACTIVE` = `[u32; 2]`, `DAY_OFFSET` = `i32 + f32`).
        unsafe {
            AtomicU64::from_ptr((base + RVA_ACTIVE) as *mut u64).store(packed, Ordering::Release);
            AtomicU64::from_ptr((base + RVA_DAY_OFFSET) as *mut u64).store(0, Ordering::Release);
        }
        session.pending = false;
        session.written = want_idx;
        session.last_active = want_idx;
        tracing::info!(
            from_set = active[0],
            from_cycle = active[1],
            to = name,
            date = %format!("{}-{:02}-{:02} {:02}:{:02}", clock.year, clock.month + 1, clock.day, clock.hour, clock.minute),
            "weather: switched season to match story progress"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_clock(year: i32, month: i32, day: i32, hour: i32, minute: i32) -> Clock {
        Clock {
            weekday: 0,
            day,
            month,
            year,
            hour,
            minute,
            second: 0,
            ms: 0,
        }
    }

    #[test]
    fn clock_epoch_seconds_match_known_dates_and_offsets() {
        assert_eq!(clock_seconds(&mk_clock(1970, 0, 1, 0, 0), 0), 0);
        assert_eq!(clock_seconds(&mk_clock(1970, 0, 1, 1, 2), 1), 86_400 + 3720);
        // 2024-03-01 (leap year): 19783 days since 1970-01-01.
        assert_eq!(
            clock_seconds(&mk_clock(2024, 2, 1, 0, 0), 0),
            19_783 * 86_400
        );
        assert!(clock_valid(&mk_clock(2026, 5, 15, 12, 30)));
        assert!(!clock_valid(&mk_clock(0, 0, 0, 0, 0)));
    }

    #[test]
    fn session_respects_script_seasons_and_clears_expired_holds() {
        let mut s = Session::new();
        let c0 = mk_clock(2026, 0, 10, 12, 0);
        let expired = (clock_seconds(&c0, 0) - 60) as i32;
        // First sight with expired hold: clears hold and switches to SUMMER (set 2, cycle 0).
        let d = s.decide(&c0, 0, [0, 0], Some([2, 0]), 1, -1, -1, expired, 100);
        assert_eq!(
            d,
            Decision {
                clear_hold: true,
                release_pin: None,
                set_season: Some(([2, 0], "SUMMER cycle 0")),
            }
        );
        s.pending = false;
        s.written = [2, 0];
        s.last_active = [2, 0];

        // A script intentionally switches season to [3, 0]: leave it alone on next poll.
        let c1 = mk_clock(2026, 0, 10, 12, 5);
        let d = s.decide(&c1, 0, [3, 0], Some([2, 0]), 1, -1, -1, 0, 100);
        assert_eq!(d.set_season, None);

        // After a save load / time jump (>15 min), re-arms and restores story season.
        let c2 = mk_clock(2026, 0, 10, 14, 0);
        let d = s.decide(&c2, 0, [3, 0], Some([2, 0]), 1, -1, -1, 0, 100);
        assert_eq!(d.set_season, Some(([2, 0], "SUMMER cycle 0")));
    }

    #[test]
    fn stale_pin_releases_after_save_grace_or_full_day_but_not_during_hold() {
        let mut s = Session::new();
        // Establish baseline save mtime = 100 with pin = 3.
        let c0 = mk_clock(2026, 0, 10, 10, 0);
        assert_eq!(
            s.decide(&c0, 0, [0, 0], None, STORY.len(), 3, -1, 0, 100)
                .release_pin,
            None
        );
        // New save arrives at 10:05 while pin is still 3: wait for SAVE_GRACE_MINUTES (10 min).
        let c1 = mk_clock(2026, 0, 10, 10, 5);
        assert_eq!(
            s.decide(&c1, 0, [0, 0], None, STORY.len(), 3, -1, 0, 200)
                .release_pin,
            None
        );
        // Still on at 10:15 (10 min post-save): released.
        let c2 = mk_clock(2026, 0, 10, 10, 15);
        assert_eq!(
            s.decide(&c2, 0, [0, 0], None, STORY.len(), 3, -1, 0, 200)
                .release_pin,
            Some("still on after a save")
        );

        // Active scripted transition (`target >= 0`) or future timed hold blocks pin release & season switch.
        let future_hold = (clock_seconds(&c2, 0) + 3600) as i32;
        let d_hold = s.decide(&c2, 0, [0, 0], Some([2, 0]), 1, 3, -1, future_hold, 300);
        assert_eq!(d_hold.release_pin, None);
        assert_eq!(d_hold.set_season, None);
        let d_target = s.decide(&c2, 0, [0, 0], Some([2, 0]), 1, 3, 2, 0, 300);
        assert_eq!(d_target.release_pin, None);
        assert_eq!(d_target.set_season, None);

        // Without any save, a pin held across 24 in-game hours (in small steps) is released.
        let mut t = mk_clock(2026, 0, 11, 0, 0);
        assert_eq!(
            s.decide(&t, 0, [0, 0], None, STORY.len(), 5, -1, 0, 200)
                .release_pin,
            None
        );
        let mut released = None;
        for step in 1..=145 {
            t.hour = (step * 10) / 60 % 24;
            t.minute = (step * 10) % 60;
            t.day = 11 + (step * 10) / 1440;
            if let Some(why) = s
                .decide(&t, 0, [0, 0], None, STORY.len(), 5, -1, 0, 200)
                .release_pin
            {
                released = Some(why);
                break;
            }
        }
        assert_eq!(released, Some("on for a whole in-game day"));
    }

    #[cfg(windows)]
    #[test]
    fn readable_range_accepts_live_stack_and_rejects_null() {
        let buf = [0u64; 8];
        assert!(readable_range(buf.as_ptr().addr(), size_of_val(&buf)));
        assert!(!readable_range(0, 8));
        assert!(!readable_range(0x1000, 8));
    }
}
