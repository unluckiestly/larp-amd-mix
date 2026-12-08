//! Environment-variable feature flags for GPU CPU-overhead optimizations.
//! Every optimization defaults to ON; set `<FLAG>=0` or `<FLAG>=off` to
//! disable it for A/B testing without rebuilding.

use std::sync::OnceLock;

#[inline]
pub(crate) fn env_bool(cell: &OnceLock<bool>, var: &str, label: &str) -> bool {
    *cell.get_or_init(|| {
        let on = flag_on(std::env::var_os(var).as_deref());
        tracing::info!(on, "perf: {label} ({var})");
        on
    })
}

/// Whether a flag's value leaves its optimization on: unset, or anything but
/// `0` / `off`. The value is trimmed first: `set LARP_OPT_COPY_BATCH=0 ` in a
/// `.cmd` keeps the space, and the switch must still turn the path off.
fn flag_on(value: Option<&std::ffi::OsStr>) -> bool {
    value
        .and_then(|v| v.to_str())
        .map(str::trim)
        .is_none_or(|v| v != "0" && !v.eq_ignore_ascii_case("off"))
}

#[inline]
pub(crate) fn fast_heap_tables() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_FAST_HEAP_TABLES", "fast heap table cache")
}

/// `LARP_HEAP_PASS_FAST` (on by default, `=0` turns it off): the heap pass (`crate::draw`) finds the watches a
/// change meets through a sorted index instead of a scan of all of them, and keeps the list of copy spans
/// between passes.
#[inline]
pub(crate) fn heap_pass_fast() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_HEAP_PASS_FAST", "heap pass sorted watch index")
}

#[inline]
pub(crate) fn opt_copy_batch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_COPY_BATCH", "copy-upload batching & coalescing")
}

#[inline]
pub(crate) fn opt_view_mirror() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_VIEW_MIRROR", "descriptor view mirror fast path")
}

#[inline]
pub(crate) fn opt_list_reuse() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_OPT_LIST_REUSE", "command-list reset/recycle fast path")
}

#[inline]
pub(crate) fn opt_release_held() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_OPT_RELEASE_HELD",
        "non-blocking release_held + bounded COM reaper",
    )
}

/// An announcement's bytes are taken with the fed heap's lock let go
/// (`crate::heapfeed`, `Feed`), not under it.
#[inline]
pub(crate) fn opt_feed_unlocked() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_OPT_FEED_UNLOCKED",
        "heap bytes taken with the feed's lock let go",
    )
}

#[inline]
pub(crate) fn opt_skip_untouched_lists() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_OPT_SKIP_UNTOUCHED_LISTS",
        "skip submitting untouched title command lists",
    )
}

/// Emit targeted `D3D12_BUFFER_BARRIER` entries for title `GROUP_BUFFER`
/// records that resolve into the fed graphics heap instead of widening them
/// to `D3D12_GLOBAL_BARRIER` (`LARP_BUFFER_BARRIERS`, default ON).
#[inline]
pub(crate) fn opt_buffer_barriers() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_BUFFER_BARRIERS",
        "targeted D3D12_BUFFER_BARRIER for fed-heap buffer barriers",
    )
}

/// Sanitize depth-only access/sync bits on the colour-twin global barrier so
/// depth-twin transitions do not fall back to `[ACCESS_COMMON, ACCESS_COMMON]`
/// (`LARP_TWIN_BARRIERS`, default ON).
#[inline]
pub(crate) fn opt_twin_barriers() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_TWIN_BARRIERS",
        "avoid ACCESS_COMMON fallback on depth-twin global barriers",
    )
}

/// Back the fed graphics heap with a ReBAR `D3D12_HEAP_TYPE_GPU_UPLOAD` heap
/// so CPU announcements write directly to VRAM instead of staging through
/// `copy_queue` (`LARP_HEAP_GPU_UPLOAD`, default ON).
#[inline]
pub(crate) fn opt_heap_gpu_upload() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_HEAP_GPU_UPLOAD",
        "ReBAR GPU_UPLOAD direct VRAM writes for fed graphics heap",
    )
}

/// Back uploaded buffer objects (`Shadow::uploaded_copy`) with ReBAR
/// `D3D12_HEAP_TYPE_GPU_UPLOAD` buffers (up to a bounded VRAM budget) so
/// writes bypass staging and `copy_queue` (`LARP_BUFOBJ_GPU_UPLOAD`, default ON).
#[inline]
pub(crate) fn opt_bufobj_gpu_upload() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_BUFOBJ_GPU_UPLOAD",
        "ReBAR GPU_UPLOAD direct VRAM writes for buffer objects",
    )
}

#[cfg(test)]
mod tests {
    use super::flag_on;
    use std::ffi::OsStr;

    #[test]
    fn unset_or_other_values_leave_the_optimization_on() {
        assert!(flag_on(None));
        assert!(flag_on(Some(OsStr::new("1"))));
        assert!(flag_on(Some(OsStr::new("on"))));
        assert!(flag_on(Some(OsStr::new(""))));
    }

    #[test]
    fn zero_or_off_turn_it_off_even_with_spaces() {
        for v in ["0", "off", "OFF", "Off", "0 ", " 0", "off ", "\t0\r\n"] {
            assert!(
                !flag_on(Some(OsStr::new(v))),
                "{v:?} should turn the flag off"
            );
        }
    }
}
