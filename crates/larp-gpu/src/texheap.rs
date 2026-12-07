//! Host textures for the textures the title places, cut from heaps that
//! stay.
//!
//! A committed texture is an allocation of the graphics kernel's on
//! Microsoft's runtime, and the title places textures by the thousand a
//! second while it streams: a capture of a drive had 171,774 of them in
//! 150 s at 0.31 ms each on the title's render thread, 72% of the time of
//! its long frames. A texture placed in a heap that
//! is there already asks the kernel for nothing.
//!
//! The heaps and their pieces are D3D12 Memory Allocator's (`d3d12ma/`,
//! built by `build.rs`), behind the functions here: heaps of [`BLOCK`]
//! bytes in two pools of the layer's, by what they may hold
//! (`d3d12ma/shim.cpp` has why the pools are the layer's and their heaps of
//! one size), and a piece taken back when the host destroys the texture
//! placed in it (the piece is the texture's private data).
//!
//! Whether a heap may be made for a texture is the budget's word
//! (`crate::cardmem::may_grow`): while the card's use with one more heap is
//! at or under the target, it may; from there a texture takes free space of
//! the heaps there are, which `crate::mips` holds free by dropping kept
//! textures. A texture that finds no room there has a heap made all the
//! same, counted: it is one the title shows. A texture larger than a heap
//! has a heap of its own, counted.
//!
//! A texture that takes 128 KiB or less at the default 64 KiB is placed
//! on 4 KiB instead where the host allows it and it then takes less
//! (`d3d12ma/shim.cpp` `on_4k`): the title streams tens of thousands of
//! textures smaller than 64 KiB, and at the default each takes that. They
//! have heaps of their own, so that their coming and going leaves the
//! larger textures' heaps whole spaces.
//! Counted with the budget's line (`crate::cardmem`).
//!
//! The layer lets a texture go only once the submissions that name
//! it have finished, so a piece is not taken again while the card may use
//! it. A piece holds what the texture before it held: the levels a
//! placement shows are uploaded before they are read
//! (`crate::texevents`).

use std::ffi::c_void;
use std::sync::OnceLock;

use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_DESC, D3D12_RESOURCE_STATES, ID3D12Resource};
use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter, IDXGIFactory4};
use windows::core::{HRESULT, Interface};

unsafe extern "C" {
    fn larp_d3d12ma_create(device: *mut c_void, adapter: *mut c_void, block: u64, heaps: *mut *mut c_void) -> HRESULT;
    fn larp_d3d12ma_texture(
        heaps: *mut c_void,
        device: *mut c_void,
        desc: *const D3D12_RESOURCE_DESC,
        state: i32,
        grow: i32,
        texture: *mut *mut c_void,
        bytes: *mut u64,
        how: *mut u32,
        saved: *mut u64,
    ) -> HRESULT;
    fn larp_d3d12ma_prereserve(on: u32);
    fn larp_d3d12ma_size_once(on: u32);
    fn larp_d3d12ma_bytes(heaps: *mut c_void, all: *mut u64, taken: *mut u64);
    fn larp_d3d12ma_blocks(heaps: *mut c_void, count: *mut u64, bytes: *mut u64);
}

/// The size of a heap of the pools': textures of up to this are cut from
/// such heaps (the allocator's own default size for its heaps).
pub(crate) const BLOCK: u64 = 64 << 20;

/// The allocator and its pools (the shim's `Heaps`), kept for the run.
struct Allocator(*mut c_void);
// SAFETY: D3D12 Memory Allocator's allocator is made for use from any
// thread (its own locks).
unsafe impl Send for Allocator {}
// SAFETY: as above.
unsafe impl Sync for Allocator {}

static ALLOCATOR: OnceLock<Option<Allocator>> = OnceLock::new();

fn allocator(host: &crate::host::Host) -> Option<&'static Allocator> {
    ALLOCATOR
        .get_or_init(|| {
            // SAFETY: plain queries and object creation; the allocator
            // holds the device and the adapter it is given.
            let made = unsafe {
                (|| -> windows::core::Result<Allocator> {
                    let adapter: IDXGIAdapter = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))?
                        .EnumAdapterByLuid(host.device.GetAdapterLuid())?;
                    let mut allocator = std::ptr::null_mut();
                    larp_d3d12ma_create(host.device.as_raw(), adapter.as_raw(), BLOCK, &mut allocator).ok()?;
                    Ok(Allocator(allocator))
                })()
            };
            match made {
                Ok(allocator) => {
                    tracing::info!(
                        "placed textures: host textures cut from D3D12 Memory Allocator's heaps of {} MB in the \
                         layer's pools, a heap made while the card's budget allows",
                        BLOCK >> 20
                    );
                    Some(allocator)
                }
                Err(e) => {
                    tracing::error!(error = %e, "placed textures: no allocator for their host textures: none is made");
                    None
                }
            }
        })
        .as_ref()
}

/// A host texture of `desc` (the host's layout) in `state`, placed in a
/// piece of a heap of the allocator's (module comment: whether one may be
/// made for it). `None`, said once, if the allocator or the host refuses
/// it.
#[track_caller]
pub(crate) fn texture(
    host: &crate::host::Host,
    desc: *const D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
) -> Option<ID3D12Resource> {
    init_switches();
    let allocator = allocator(host)?;
    if prereserve() {
        spare_thread(allocator);
    }
    let mut texture = std::ptr::null_mut();
    let (mut bytes, mut how, mut saved) = (0u64, 0u32, 0u64);
    let grow = crate::cardmem::may_grow(BLOCK);
    // SAFETY: the allocator and the device are live; `desc` is a whole
    // description the caller holds; the out pointers are ours.
    let made = unsafe {
        larp_d3d12ma_texture(
            allocator.0,
            host.device.as_raw(),
            desc,
            state.0,
            grow.into(),
            &mut texture,
            &mut bytes,
            &mut how,
            &mut saved,
        )
    };
    if made.is_err() || texture.is_null() {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::error!(
                error = %windows::core::Error::from(made),
                bytes,
                "placed textures: a host texture could not be placed in a heap: none is made (said once)"
            );
        });
        return None;
    }
    match how & 3 {
        1 => crate::cardmem::add(crate::cardmem::PAST_TARGET, 1),
        2 => crate::cardmem::add(crate::cardmem::OWN_HEAP, 1),
        _ => {}
    }
    crate::cardmem::add(crate::cardmem::PLACED, 1);
    if how & 4 != 0 {
        crate::cardmem::add(crate::cardmem::PLACED_SMALL, 1);
        crate::cardmem::add(crate::cardmem::PLACED_SMALL_SAVED, saved);
    }
    crate::made::at("texture placed in a heap", bytes);
    if size_once() {
        PLACED_BYTES.set(bytes);
    }
    // SAFETY: a reference the call gave us.
    Some(unsafe { ID3D12Resource::from_raw(texture) })
}

/// `LARP_TEX_SIZE_ONCE` (on by default, `=0` turns it off): a placed texture's size is asked of the device once per description
/// (the allocator's asks go through a cache) and `texture` leaves the size it placed it with for the caller
/// ([`take_placed_bytes`]), which no longer asks again.
pub(crate) fn size_once() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| flag_on("LARP_TEX_SIZE_ONCE"))
}

thread_local! {
    /// The bytes the last `texture` of this thread placed a texture with (0: none).
    static PLACED_BYTES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Forgets the size left by a `texture` (call before one that may place nothing).
pub(crate) fn clear_placed_bytes() {
    PLACED_BYTES.set(0);
}

/// The size the last `texture` on this thread placed its texture with, once.
pub(crate) fn take_placed_bytes() -> Option<u64> {
    Some(PLACED_BYTES.replace(0)).filter(|&b| b != 0)
}

/// Sets the allocator's switches, once, before the first texture.
fn init_switches() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        // SAFETY: plain stores of words read by the allocator; set before the first texture.
        unsafe {
            larp_d3d12ma_prereserve(u32::from(prereserve()));
            larp_d3d12ma_size_once(u32::from(size_once()));
        }
        if prereserve() {
            tracing::info!("placed textures: a heap is made ahead for each pool's next block (LARP_TEX_PRERESERVE)");
        }
        if size_once() {
            tracing::info!("placed textures: the device's size for a description is asked once (LARP_TEX_SIZE_ONCE)");
        }
    });
}

/// The bytes of the heaps on the card and, of them, those in pieces taken
/// (the allocator's own counts); `None` before the first texture. A piece
/// given back is free space of its heap, for the next texture: the heap
/// itself goes back to the system only when it is empty, so letting
/// textures go lowers the second figure and, as a rule, not the card's
/// memory in use.
pub(crate) fn bytes() -> Option<[u64; 2]> {
    let allocator = ALLOCATOR.get()?.as_ref()?;
    let (mut heaps, mut taken) = (0u64, 0u64);
    // SAFETY: the allocator is live for the run; the out pointers are ours.
    unsafe { larp_d3d12ma_bytes(allocator.0, &mut heaps, &mut taken) };
    Some([heaps, taken])
}

/// The pools' heaps, their count and bytes, and the bytes of all the
/// allocator's heaps (the rest are heaps of one texture); `None` before
/// the first texture. A pass over the heaps: for a line, not a frame.
pub(crate) fn blocks() -> Option<[u64; 3]> {
    let allocator = ALLOCATOR.get()?.as_ref()?;
    let (mut count, mut pooled, mut all, mut taken) = (0u64, 0u64, 0u64, 0u64);
    // SAFETY: the allocator is live for the run; the out pointers are ours.
    unsafe {
        larp_d3d12ma_blocks(allocator.0, &mut count, &mut pooled);
        larp_d3d12ma_bytes(allocator.0, &mut all, &mut taken);
    }
    Some([count, pooled, all])
}

unsafe extern "C" {
    fn larp_d3d12ma_ready(heaps: *mut c_void, which: i32) -> u32;
    fn larp_d3d12ma_unready(heaps: *mut c_void, which: i32, idle_ms: u64) -> u32;
    fn larp_d3d12ma_wait(ms: u32);
}

/// How long a heap made ahead may wait for a block to take it before it is let go.
const AHEAD_IDLE_MS: u64 = 30_000;
/// The longest the thread that makes heaps ahead waits for a pool to make a block: it looks again at the
/// card's budget (and at the age of the heaps made ahead) that often.
const AHEAD_LOOK_MS: u32 = 500;

/// A switch that is on unless set to `0`/`off`/empty.
fn flag_on(name: &str) -> bool {
    std::env::var(name).map_or(true, |v| !matches!(v.as_str(), "0" | "off" | ""))
}

/// `LARP_TEX_PRERESERVE` (on by default, `=0` or `off` turns it off): a thread keeps one heap of each pool made
/// ahead, so that the texture that finds no room in the others (the title's render thread, or the submit thread
/// through the drain's `texture`) does not wait for the system to make a 64 MiB heap (`CreateHeap`: tens to
/// hundreds of ms on the submitting thread). The heap is made by that thread with no lock of the pool held and
/// handed to the next new block of the pool, whenever the card's budget allows one more
/// (`crate::cardmem::may_grow`). One heap in flight at a time.
pub(crate) fn prereserve() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| flag_on("LARP_TEX_PRERESERVE"))
}

/// Made once, from the first texture's allocator. Wakes when a pool makes a block (which takes the heap made
/// ahead, so the next is wanted), or at most every [`AHEAD_LOOK_MS`]. Each wake it:
///
/// - lets go of the heaps made ahead if the card is over its target (`cardmem::may_grow(0)` is false), and of
///   those that have waited [`AHEAD_IDLE_MS`] for a block to take them (the pool then makes none until it makes
///   a block again);
/// - makes a heap for a pool only if `cardmem::may_grow(BLOCK)` says one more fits, asked again before each
///   pool: heaps made ahead are counted by [`bytes`] from the moment they are made, so each one is in the
///   figures the next pool is asked with.
fn spare_thread(allocator: &'static Allocator) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let _ = std::thread::Builder::new().name("texture heaps ahead".into()).spawn(move || {
            let mut made = 0u64;
            loop {
                // SAFETY: a plain wait on the event made when PRERESERVE was set.
                unsafe { larp_d3d12ma_wait(AHEAD_LOOK_MS) };
                let over = !crate::cardmem::may_grow(0);
                for which in 0..3 {
                    // SAFETY: the allocator lives for the run; its pools lock for themselves.
                    unsafe { larp_d3d12ma_unready(allocator.0, which, if over { 0 } else { AHEAD_IDLE_MS }) };
                    if over || !crate::cardmem::may_grow(BLOCK) {
                        continue;
                    }
                    // SAFETY: as above.
                    if unsafe { larp_d3d12ma_ready(allocator.0, which) } != 0 {
                        made += 1;
                        if made <= 3 || made % 50 == 0 {
                            tracing::info!(made, which, "placed textures: a heap made ahead");
                        }
                    }
                }
            }
        });
    });
}
