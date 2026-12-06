//! The title's first-person view (`larp_game::hooks::FirstPerson`) and
//! first-person field of view overrides (`first_person_fov` /
//! `first_person_vehicle_fov`).
//!
//! The title's own test for first-person view is true when its view mode is 2;
//! its camera selector then picks the first-person camera. While the option is
//! on, the mode is kept at 2 from the selector's entry ([`selecting`]), which
//! runs on the title's camera thread; switched off, the value found there is put
//! back.
//!
//! When a horizontal FOV override is set, an entry/return hook on the
//! first-person camera's finalize routine ([`install_fov`]) replaces the
//! vertical FOV written at `cam + vfov_at` while preserving ADS zoom and sprint
//! FOV scaling proportionally against the title's unzoomed hipfire vertical FOV.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};

use larp_loader::callhook::{self, Regs};

const FIRST_PERSON: u32 = 2;
const MIN_HFOV_DEG: f32 = 70.0;
const MAX_HFOV_DEG: f32 = 120.0;
const VEH_FOV_FOLLOW: f32 = -1.0;

/// Override mode for first-person FOV inside vehicles.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum VehicleFov {
    /// Follow the main `first_person_fov` setting.
    Follow,
    /// Leave the title's own vehicle FOV unchanged.
    Title,
    /// Use an explicit 16:9 horizontal FOV override (`70..=120`).
    Fixed(f32),
}

static ON: AtomicBool = AtomicBool::new(false);
/// The mode is ours, and what the title's was.
static HELD: AtomicBool = AtomicBool::new(false);
static SAVED: AtomicU32 = AtomicU32::new(0);

/// Target 1P horizontal FOV in 16:9-equivalent degrees (`0.0` keeps the title's own FOV).
static TARGET_HFOV_BITS: AtomicU32 = AtomicU32::new(0.0f32.to_bits());
/// Target 1P vehicle horizontal FOV (`-1.0` follows `TARGET_HFOV_BITS`, `0.0` keeps title FOV).
static TARGET_VEH_HFOV_BITS: AtomicU32 = AtomicU32::new(VEH_FOV_FOLLOW.to_bits());
/// Observed unzoomed hipfire vertical FOV on foot (`0.0` until sampled).
static HIPFIRE_VFOV_FOOT_BITS: AtomicU32 = AtomicU32::new(0.0f32.to_bits());
/// Observed unzoomed hipfire vertical FOV inside a vehicle (`0.0` until sampled).
static HIPFIRE_VFOV_VEH_BITS: AtomicU32 = AtomicU32::new(0.0f32.to_bits());

static FP_AFTER: AtomicUsize = AtomicUsize::new(0);
static FP_VFOV_AT: AtomicUsize = AtomicUsize::new(0);
static FP_FOV_MULT_AT: AtomicUsize = AtomicUsize::new(0);
static FP_ZOOM_X_AT: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    static FP_CALLS: RefCell<Vec<(u64, u64)>> = const { RefCell::new(Vec::new()) };
}

/// Sets the first-person view switch (`crate::settings`).
pub fn set(on: bool) {
    ON.store(on, Ordering::Release);
}

pub fn on() -> bool {
    ON.load(Ordering::Acquire)
}

/// Sets the target first-person horizontal FOV in 16:9-equivalent degrees (`None` restores title default).
pub fn set_fov(hfov_deg: Option<f32>) {
    let bits = hfov_deg
        .filter(|v| v.is_finite() && (MIN_HFOV_DEG..=MAX_HFOV_DEG).contains(v))
        .unwrap_or(0.0)
        .to_bits();
    TARGET_HFOV_BITS.store(bits, Ordering::Release);
}

/// Returns the active main first-person horizontal FOV override, or `None` when using the title default.
pub fn fov() -> Option<f32> {
    let v = f32::from_bits(TARGET_HFOV_BITS.load(Ordering::Acquire));
    (MIN_HFOV_DEG..=MAX_HFOV_DEG).contains(&v).then_some(v)
}

/// Sets the vehicle first-person horizontal FOV override (`VehicleFov::Follow` tracks `first_person_fov`).
pub fn set_vehicle_fov(mode: VehicleFov) {
    let raw = match mode {
        VehicleFov::Follow => VEH_FOV_FOLLOW,
        VehicleFov::Title => 0.0,
        VehicleFov::Fixed(v) if v.is_finite() && (MIN_HFOV_DEG..=MAX_HFOV_DEG).contains(&v) => v,
        VehicleFov::Fixed(_) => VEH_FOV_FOLLOW,
    };
    TARGET_VEH_HFOV_BITS.store(raw.to_bits(), Ordering::Release);
}

/// Returns the active vehicle first-person FOV mode.
pub fn vehicle_fov() -> VehicleFov {
    let v = f32::from_bits(TARGET_VEH_HFOV_BITS.load(Ordering::Acquire));
    if v < 0.0 {
        VehicleFov::Follow
    } else if (MIN_HFOV_DEG..=MAX_HFOV_DEG).contains(&v) {
        VehicleFov::Fixed(v)
    } else {
        VehicleFov::Title
    }
}

/// Resolves the target horizontal FOV for the current on-foot or in-vehicle camera.
fn resolve_target_fov(in_vehicle: bool, foot: Option<f32>, vehicle: VehicleFov) -> Option<f32> {
    if !in_vehicle {
        return foot;
    }
    match vehicle {
        VehicleFov::Follow => foot,
        VehicleFov::Title => None,
        VehicleFov::Fixed(v) => Some(v),
    }
}

fn any_fov_override() -> bool {
    fov().is_some() || matches!(vehicle_fov(), VehicleFov::Fixed(_))
}

/// Converts a 16:9 horizontal FOV in degrees into vertical FOV in degrees (Hor+).
fn hfov_16_9_to_vfov(hfov_deg: f32) -> f32 {
    let half_h = (hfov_deg * 0.5).to_radians();
    let tan_v = half_h.tan() * (9.0 / 16.0);
    (2.0 * tan_v.atan()).to_degrees()
}

/// Scales a vertical FOV by multiplying `tan(vfov / 2)` by `scale`.
fn scale_vfov(vfov_deg: f32, scale: f32) -> f32 {
    let half = (vfov_deg * 0.5).to_radians();
    let scaled = (half.tan() * scale).atan() * 2.0;
    scaled.to_degrees().clamp(1.0, 145.0)
}

/// Computes the replacement first-person vertical FOV, preserving ADS zoom and sprint FOV kicks proportionally.
fn compute_fp_vfov(orig_vfov: f32, hipfire_vfov: f32, target_hfov: Option<f32>) -> f32 {
    let Some(hfov) = target_hfov else {
        return orig_vfov;
    };
    let target_vfov = hfov_16_9_to_vfov(hfov);
    let hip = if hipfire_vfov > 10.0 { hipfire_vfov } else { orig_vfov };
    let orig_tan = (orig_vfov.clamp(1.0, 130.0) * 0.5).to_radians().tan();
    let hip_tan = (hip.clamp(20.0, 110.0) * 0.5).to_radians().tan();
    // Preserves both scope zoom-in (down to 16x) and sprint/speed FOV kicks (up to +35%).
    let tan_scale = (orig_tan / hip_tan.max(1e-4)).clamp(1.0 / 16.0, 1.35);
    scale_vfov(target_vfov, tan_scale)
}

fn ptr_ok(addr: u64) -> bool {
    addr >= 0x10000 && addr < 0x0000_7FFF_FFFF_0000
}

unsafe extern "C" fn fp_finalize_entered(regs: *mut Regs) {
    // SAFETY: `callhook` saved volatile registers and the stack return slot.
    let regs = unsafe { &mut *regs };
    if !any_fov_override() || !ptr_ok(regs.rcx) {
        return;
    }
    FP_CALLS.with(|c| c.borrow_mut().push((regs.ret, regs.rcx)));
    regs.ret = FP_AFTER.load(Ordering::Acquire) as u64;
}

unsafe extern "C" fn fp_finalize_returned(_rax: u64, slot: *mut u64) {
    let Some((ret, cam)) = FP_CALLS.with(|c| c.borrow_mut().pop()) else {
        std::process::abort();
    };
    // SAFETY: `after_stub` stack return slot.
    unsafe { *slot = ret };

    let in_vehicle = crate::vehicle::seat() != crate::vehicle::Seat::None;
    let Some(target) = resolve_target_fov(in_vehicle, fov(), vehicle_fov()) else {
        return;
    };
    let hip_slot = if in_vehicle { &HIPFIRE_VFOV_VEH_BITS } else { &HIPFIRE_VFOV_FOOT_BITS };
    let vfov_at = FP_VFOV_AT.load(Ordering::Acquire);
    let fov_mult_at = FP_FOV_MULT_AT.load(Ordering::Acquire);
    let zoom_x_at = FP_ZOOM_X_AT.load(Ordering::Acquire);
    // SAFETY: `cam` is the live first-person camera whose finalize just wrote `cam + vfov_at`.
    unsafe {
        let p = cam as *mut u8;
        let field = p.add(vfov_at).cast::<f32>();
        let orig_vfov = field.read_unaligned();
        if !orig_vfov.is_finite() || !(1.0..=130.0).contains(&orig_vfov) {
            return;
        }
        let mult_f = p.add(fov_mult_at).cast::<f32>().read_unaligned();
        let zoom_x = p.add(zoom_x_at).cast::<f32>().read_unaligned();
        if mult_f.is_finite()
            && (mult_f - 1.0).abs() < 0.03
            && (!zoom_x.is_finite() || zoom_x >= 0.96)
            && orig_vfov >= 35.0
        {
            hip_slot.store(orig_vfov.clamp(35.0, 95.0).to_bits(), Ordering::Relaxed);
        }
        let hip = f32::from_bits(hip_slot.load(Ordering::Relaxed));
        field.write_unaligned(compute_fp_vfov(orig_vfov, hip, Some(target)));
    }
}

/// Installs the first-person FOV finalize hook on the mapped title image at `base`.
///
/// # Safety
/// `base` is the mapped title image and no title thread runs yet.
pub unsafe fn install_fov(
    base: usize,
    rva: usize,
    entry: &[u8],
    vfov_at: usize,
    fov_mult_at: usize,
    zoom_x_at: usize,
) {
    let Ok(stub) = callhook::after_stub(fp_finalize_returned) else {
        tracing::warn!("first-person FOV: failed to allocate return stub");
        return;
    };
    FP_VFOV_AT.store(vfov_at, Ordering::Release);
    FP_FOV_MULT_AT.store(fov_mult_at, Ordering::Release);
    FP_ZOOM_X_AT.store(zoom_x_at, Ordering::Release);
    FP_AFTER.store(stub, Ordering::Release);
    // SAFETY: caller guarantees mapped image before title threads start; `hook_entry` validates `entry`.
    match unsafe { callhook::hook_entry(base + rva, entry, fp_finalize_entered) } {
        Ok(()) => tracing::debug!(rva = format_args!("{rva:#x}"), "hook: first-person FOV finalize installed"),
        Err(e) => tracing::warn!(error = %e, rva = format_args!("{rva:#x}"), "first-person FOV: hook failed"),
    }
}

/// At the entry of the title's camera selector: the view mode at `mode`
/// is made first person while the option is on, and the title's own again
/// once it is off.
///
/// # Safety
/// `mode` is the title's view mode, readable and writable, on the thread
/// that selects the camera.
pub unsafe fn selecting(mode: *mut u32) {
    // SAFETY: the caller's view mode.
    let now = unsafe { mode.read_unaligned() };
    if on() {
        if now != FIRST_PERSON {
            if !HELD.swap(true, Ordering::Relaxed) {
                SAVED.store(now, Ordering::Relaxed);
            }
            // SAFETY: as above.
            unsafe { mode.write_unaligned(FIRST_PERSON) };
        }
    } else if HELD.swap(false, Ordering::Relaxed) {
        // SAFETY: as above.
        unsafe { mode.write_unaligned(SAVED.load(Ordering::Relaxed)) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn holds_first_person_and_gives_the_titles_mode_back() {
        let mut mode = 1u32;
        // SAFETY: a u32 of the test's own.
        let mut select = || unsafe {
            selecting(&mut mode);
            mode
        };
        assert_eq!(select(), 1);
        set(true);
        assert_eq!(select(), FIRST_PERSON);
        // Held: a second look does not take 2 for the title's mode.
        assert_eq!(select(), FIRST_PERSON);
        set(false);
        assert_eq!(select(), 1);
        assert_eq!(select(), 1);
    }

    #[test]
    fn resolves_foot_and_vehicle_fov_overrides() {
        assert_eq!(resolve_target_fov(false, Some(100.0), VehicleFov::Follow), Some(100.0));
        assert_eq!(resolve_target_fov(true, Some(100.0), VehicleFov::Follow), Some(100.0));
        assert_eq!(resolve_target_fov(true, None, VehicleFov::Follow), None);
        assert_eq!(resolve_target_fov(true, Some(100.0), VehicleFov::Title), None);
        assert_eq!(resolve_target_fov(true, Some(100.0), VehicleFov::Fixed(115.0)), Some(115.0));
        assert_eq!(resolve_target_fov(true, None, VehicleFov::Fixed(95.0)), Some(95.0));
        assert_eq!(resolve_target_fov(false, None, VehicleFov::Fixed(95.0)), None);
    }

    #[test]
    fn converts_16_9_horizontal_fov_and_preserves_ads_and_sprint_scaling() {
        let v70 = hfov_16_9_to_vfov(70.0);
        assert!((v70 - 42.98).abs() < 0.05);
        let v90 = hfov_16_9_to_vfov(90.0);
        assert!((v90 - 58.7155).abs() < 0.05);
        let v120 = hfov_16_9_to_vfov(120.0);
        assert!((v120 - 88.497).abs() < 0.05);

        assert_eq!(compute_fp_vfov(v70, v70, None), v70);

        // Uninitialized hipfire (0.0) falls back to `orig_vfov` instead of shrinking FOV.
        let uninit = compute_fp_vfov(v70, 0.0, Some(95.0));
        assert!((uninit - hfov_16_9_to_vfov(95.0)).abs() < 0.05);

        // Hipfire at 70 base hFOV maps 1:1 to target hFOV.
        let hip = compute_fp_vfov(v70, v70, Some(110.0));
        assert!((hip - hfov_16_9_to_vfov(110.0)).abs() < 0.05);

        // ADS (title halves tan(vfov/2)) scales target FOV proportionally.
        let ads_orig = scale_vfov(v70, 0.5);
        let ads = compute_fp_vfov(ads_orig, v70, Some(110.0));
        let expected_ads = scale_vfov(hfov_16_9_to_vfov(110.0), 0.5);
        assert!((ads - expected_ads).abs() < 0.1);

        // Sprint FOV kick (+10% tan) widens target FOV proportionally.
        let sprint_orig = scale_vfov(v70, 1.1);
        let sprint = compute_fp_vfov(sprint_orig, v70, Some(100.0));
        let expected_sprint = scale_vfov(hfov_16_9_to_vfov(100.0), 1.1);
        assert!((sprint - expected_sprint).abs() < 0.1);
    }
}
