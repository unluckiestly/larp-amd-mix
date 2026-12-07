//! The title's views of its physical pages, as the runtime maps them
//! (`larp_hle` xmem: each allocation of physical pages a section, each
//! mapping a view of consecutive pages of it): which title memory views
//! show now ([`shown`], what makes it readable in place), and which other
//! addresses show the same bytes ([`aliases_of_block`], for the write
//! guards).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::hash::{BuildHasher, Hasher};
use std::sync::atomic::{AtomicUsize, Ordering, fence};
use std::sync::{LazyLock, RwLock};

/// Fast non-cryptographic hasher with SplitMix64 avalanche finalization for
/// `(section, offset)` keys whose offsets are 64 KiB-aligned (low 16 bits zero).
#[derive(Clone, Default)]
struct FastBuildHasher;

impl BuildHasher for FastBuildHasher {
    type Hasher = FastHasher;

    #[inline]
    fn build_hasher(&self) -> FastHasher {
        FastHasher(0)
    }
}

struct FastHasher(u64);

impl FastHasher {
    #[inline]
    fn mix(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

impl Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        let mut h = self.0;
        h ^= h >> 33;
        h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
        h ^= h >> 33;
        h
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.mix(u64::from(b));
        }
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.mix(i as u64);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.mix(i);
    }
}

/// Addresses of the view blocks showing a given `(section, offset)`.
///
/// Almost every physical block is mapped at a single virtual address; storing
/// it inline avoids a per-block `BTreeSet` heap allocation on `title_memory_view`
/// and `views_gone` while preserving O(log K) updates and sorted alias queries
/// when a physical page is shared across many views (e.g. Bink planes or the
/// title's zero page).
enum Holders {
    One(usize),
    Many(BTreeSet<usize>),
}

/// Cache-line-aligned seqlock summary of the live view table, published under
/// `ViewTable::inner.write()`. Readers take a lock-free snapshot to answer
/// out-of-bounds `shown()` / `views_gone()` and no-alias `aliases_of_block()`
/// without touching the `RwLock`.
#[repr(align(64))]
struct ViewBounds {
    seq: AtomicUsize,
    min_start: AtomicUsize,
    max_end: AtomicUsize,
    /// Number of `(section, offset)` keys with >= 2 holders plus the number of
    /// live views whose start/offset/len are not `ALIAS_BLOCK`-aligned.
    /// Whenever this is 0, `aliases_of_block(block)` is guaranteed empty for
    /// every `block`.
    alias_candidates: AtomicUsize,
}

#[derive(Clone, Copy)]
struct BoundsSnap {
    min_start: usize,
    max_end: usize,
    alias_candidates: usize,
}

impl ViewBounds {
    const fn new() -> Self {
        Self {
            seq: AtomicUsize::new(0),
            min_start: AtomicUsize::new(usize::MAX),
            max_end: AtomicUsize::new(0),
            alias_candidates: AtomicUsize::new(0),
        }
    }

    /// Publishes a consistent summary. Caller MUST hold `ViewTable::inner.write()`.
    #[inline]
    fn publish(&self, min_start: usize, max_end: usize, alias_candidates: usize) {
        let s = self.seq.load(Ordering::Relaxed);
        self.seq.store(s.wrapping_add(1), Ordering::Relaxed);
        fence(Ordering::Release);
        self.min_start.store(min_start, Ordering::Relaxed);
        self.max_end.store(max_end, Ordering::Relaxed);
        self.alias_candidates.store(alias_candidates, Ordering::Relaxed);
        self.seq.store(s.wrapping_add(2), Ordering::Release);
    }

    /// Lock-free snapshot; returns `None` if a writer is concurrently publishing.
    ///
    /// Ordering follows Boehm (2012) §4 ("Can Seqlocks Get Along with
    /// Programming Language Memory Models?"): `s1` (`Acquire`) synchronizes
    /// with the writer's final even `Release` store, the `Acquire` fence before
    /// `s2` pairs with the writer's `Release` fence after the odd `seq` store so
    /// no relaxed payload load can observe a newer write while `s2` still sees
    /// `s1`, and `s2` itself is loaded with `Acquire`.
    #[inline]
    fn load(&self) -> Option<BoundsSnap> {
        let s1 = self.seq.load(Ordering::Acquire);
        if s1 & 1 != 0 {
            return None;
        }
        let min_start = self.min_start.load(Ordering::Relaxed);
        let max_end = self.max_end.load(Ordering::Relaxed);
        let alias_candidates = self.alias_candidates.load(Ordering::Relaxed);
        fence(Ordering::Acquire);
        let s2 = self.seq.load(Ordering::Acquire);
        (s1 == s2).then_some(BoundsSnap { min_start, max_end, alias_candidates })
    }
}

struct Views {
    /// By address: bytes, the section's handle, the offset in it.
    views: BTreeMap<usize, (usize, usize, u64)>,
    /// By section bytes, one 64 KiB block at a time (section, offset): the
    /// addresses of the views' blocks that show them. The title maps the
    /// same physical pages at more than one address (Bink's video planes:
    /// once for the GPU, once 0x600000000 lower for its decoder), and the
    /// write guards must guard every address a block shows at
    /// ([`aliases_of_block`]).
    by_bytes: HashMap<(usize, u64), Holders, FastBuildHasher>,
    /// Exact maximum `base.saturating_add(len)` over all entries in `views` (0 if empty).
    max_end: usize,
    /// Number of keys in `by_bytes` currently in `Holders::Many`.
    multi_blocks: usize,
    /// Number of entries in `views` not aligned to `ALIAS_BLOCK` in start, offset, or len.
    unaligned_views: usize,
}

/// The unit of [`Views::by_bytes`]: the write guards' block.
const ALIAS_BLOCK: usize = 64 << 10;

/// Stack buffer capacity for affected view bases in [`ViewTable::views_gone`].
const GONE_INLINE: usize = 8;

#[inline]
fn is_unaligned(at: usize, len: usize, offset: u64) -> bool {
    at % ALIAS_BLOCK != 0 || offset % ALIAS_BLOCK as u64 != 0 || len % ALIAS_BLOCK != 0
}

impl Views {
    fn new() -> Self {
        Self {
            views: BTreeMap::new(),
            by_bytes: HashMap::with_hasher(FastBuildHasher),
            max_end: 0,
            multi_blocks: 0,
            unaligned_views: 0,
        }
    }

    #[inline]
    fn min_start(&self) -> usize {
        self.views.first_key_value().map_or(usize::MAX, |(&k, _)| k)
    }

    #[inline]
    fn alias_candidates(&self) -> usize {
        self.multi_blocks.saturating_add(self.unaligned_views)
    }

    /// Adds (or, with `add` false, removes) the blocks of the view at `at`
    /// to [`Views::by_bytes`]. Views not aligned to blocks are left out.
    fn index(&mut self, at: usize, (len, section, offset): (usize, usize, u64), add: bool) {
        if at % ALIAS_BLOCK != 0 || offset % ALIAS_BLOCK as u64 != 0 {
            return;
        }
        let blocks = len / ALIAS_BLOCK;
        if add && blocks > 0 {
            self.by_bytes.reserve(blocks);
        }
        for i in 0..blocks {
            let key = (section, offset + (i * ALIAS_BLOCK) as u64);
            let address = at + i * ALIAS_BLOCK;
            if add {
                match self.by_bytes.get_mut(&key) {
                    None => {
                        self.by_bytes.insert(key, Holders::One(address));
                    }
                    Some(holders) => match holders {
                        Holders::One(existing) => {
                            if *existing != address {
                                let mut set = BTreeSet::new();
                                set.insert(*existing);
                                set.insert(address);
                                *holders = Holders::Many(set);
                                self.multi_blocks += 1;
                            }
                        }
                        Holders::Many(set) => {
                            set.insert(address);
                        }
                    },
                }
            } else if let Some(holders) = self.by_bytes.get_mut(&key) {
                let remove_key = match holders {
                    Holders::One(existing) => *existing == address,
                    Holders::Many(set) => {
                        set.remove(&address);
                        if set.len() == 1 {
                            let remaining = *set.iter().next().expect("len == 1");
                            *holders = Holders::One(remaining);
                            self.multi_blocks -= 1;
                            false
                        } else if set.is_empty() {
                            self.multi_blocks -= 1;
                            true
                        } else {
                            false
                        }
                    }
                };
                if remove_key {
                    self.by_bytes.remove(&key);
                }
            }
        }
    }

    fn recompute_max_end(&mut self) {
        self.max_end = self.views.iter().map(|(&b, &(l, ..))| b.saturating_add(l)).max().unwrap_or(0);
    }
}

struct ViewTable {
    bounds: ViewBounds,
    inner: RwLock<Views>,
}

impl ViewTable {
    fn new() -> Self {
        Self { bounds: ViewBounds::new(), inner: RwLock::new(Views::new()) }
    }

    #[inline]
    fn read(&self) -> std::sync::RwLockReadGuard<'_, Views> {
        self.inner.read().unwrap_or_else(|e| e.into_inner())
    }

    #[inline]
    fn write(&self) -> std::sync::RwLockWriteGuard<'_, Views> {
        self.inner.write().unwrap_or_else(|e| e.into_inner())
    }

    #[inline]
    fn publish(&self, v: &Views) {
        self.bounds.publish(v.min_start(), v.max_end, v.alias_candidates());
    }

    fn insert_view(&self, at: usize, len: usize, section: usize, offset: u64) {
        let mut v = self.write();
        let new_end = at.saturating_add(len);
        let mut recompute = false;
        if let Some(old) = v.views.insert(at, (len, section, offset)) {
            if is_unaligned(at, old.0, old.2) {
                v.unaligned_views -= 1;
            }
            v.index(at, old, false);
            if at.saturating_add(old.0) >= v.max_end && new_end < v.max_end {
                recompute = true;
            }
        }
        if is_unaligned(at, len, offset) {
            v.unaligned_views += 1;
        }
        v.index(at, (len, section, offset), true);
        if recompute {
            v.recompute_max_end();
        } else {
            v.max_end = v.max_end.max(new_end);
        }
        self.publish(&v);
    }

    fn views_gone(&self, at: usize, len: usize) {
        if len == 0 {
            return;
        }
        let end = at.saturating_add(len);
        if let Some(snap) = self.bounds.load()
            && (snap.max_end == 0 || at >= snap.max_end || end <= snap.min_start)
        {
            return;
        }
        let mut v = self.write();
        if v.views.is_empty() {
            return;
        }
        let mut inline = [0usize; GONE_INLINE];
        let mut inline_len = 0usize;
        let mut spilled: Vec<usize> = Vec::new();
        let mut push_base = |base: usize| {
            if inline_len < GONE_INLINE {
                inline[inline_len] = base;
                inline_len += 1;
            } else {
                spilled.push(base);
            }
        };
        if let Some((&base, _)) = v.views.range(..=at).next_back().filter(|(base, view)| base.saturating_add(view.0) > at)
        {
            push_base(base);
        }
        let after = at.saturating_add(1);
        if after < end {
            for (&base, _) in v.views.range(after..end) {
                push_base(base);
            }
        }
        if inline_len == 0 {
            return;
        }
        let mut hit_max = false;
        let max_end = v.max_end;
        for &base in inline[..inline_len].iter().chain(spilled.iter()) {
            if let Some(view) = v.views.remove(&base) {
                if is_unaligned(base, view.0, view.2) {
                    v.unaligned_views -= 1;
                }
                if base.saturating_add(view.0) >= max_end {
                    hit_max = true;
                }
                v.index(base, view, false);
            }
        }
        if v.views.is_empty() {
            v.max_end = 0;
        } else if hit_max {
            v.recompute_max_end();
        }
        self.publish(&v);
    }

    fn aliases_of_block(&self, block: usize) -> Vec<usize> {
        if let Some(snap) = self.bounds.load()
            && (snap.alias_candidates == 0 || block < snap.min_start || block >= snap.max_end)
        {
            return Vec::new();
        }
        let v = self.read();
        let Some((&base, &(_, section, offset))) =
            v.views.range(..=block).next_back().filter(|(b, w)| b.saturating_add(w.0) > block)
        else {
            return Vec::new();
        };
        let key = (section, offset + (block - base) as u64);
        match v.by_bytes.get(&key) {
            None => Vec::new(),
            Some(Holders::One(addr)) => {
                if *addr != block {
                    vec![*addr]
                } else {
                    Vec::new()
                }
            }
            Some(Holders::Many(set)) => set.iter().copied().filter(|&a| a != block).collect(),
        }
    }

    fn shown(&self, at: usize, len: usize) -> bool {
        let Some(end) = at.checked_add(len.max(1)) else {
            return false;
        };
        if let Some(snap) = self.bounds.load()
            && (snap.max_end == 0 || at < snap.min_start || end > snap.max_end)
        {
            return false;
        }
        let v = self.read();
        let Some((&base, &(bytes, ..))) =
            v.views.range(..=at).next_back().filter(|(base, view)| base.saturating_add(view.0) > at)
        else {
            return false;
        };
        let mut reached = base.saturating_add(bytes);
        while reached < end {
            let Some(&(bytes, ..)) = v.views.get(&reached) else {
                return false;
            };
            if bytes == 0 {
                return false;
            }
            reached = reached.saturating_add(bytes);
        }
        true
    }
}

static VIEWS: LazyLock<ViewTable> = LazyLock::new(ViewTable::new);

/// The other addresses (block starts) whose views show the same section
/// bytes as the block at `block` (a block start), if a view holds it.
pub(crate) fn aliases_of_block(block: usize) -> Vec<usize> {
    VIEWS.aliases_of_block(block)
}

/// For each block of `[at, at + len)` (block starts, from the one `at`
/// lies in): the other addresses that show its bytes, as
/// [`aliases_of_block`] gives them, where they are fewer than `fewer_than`
/// (else none). One look at the views for the whole range: a view's blocks
/// follow one another, so the view a block lies in is looked up again only
/// past the end of the last one.
pub(crate) fn aliases_of_range(
    at: usize,
    len: usize,
    fewer_than: usize,
    mut each: impl FnMut(usize),
) {
    if let Some(snap) = VIEWS.bounds.load()
        && (snap.alias_candidates == 0
            || at.saturating_add(len) <= snap.min_start
            || at >= snap.max_end)
    {
        return;
    }
    let v = VIEWS.read();
    let first = at / ALIAS_BLOCK;
    let end = at.saturating_add(len).div_ceil(ALIAS_BLOCK);
    let mut view: Option<(usize, (usize, usize, u64))> = None;
    for block in (first..end).map(|b| b * ALIAS_BLOCK) {
        if !view.is_some_and(|(base, w)| base <= block && base.saturating_add(w.0) > block) {
            view = v
                .views
                .range(..=block)
                .next_back()
                .filter(|(b, w)| b.saturating_add(w.0) > block)
                .map(|(&b, &w)| (b, w));
        }
        let Some((base, (_, section, offset))) = view else {
            continue;
        };
        let key = (section, offset + (block - base) as u64);
        match v.by_bytes.get(&key) {
            None => {}
            Some(Holders::One(addr)) => {
                if *addr != block && 1 < fewer_than {
                    each(*addr);
                }
            }
            Some(Holders::Many(set)) => {
                if set.len() - usize::from(set.contains(&block)) < fewer_than {
                    for &addr in set {
                        if addr != block {
                            each(addr);
                        }
                    }
                }
            }
        }
    }
}

/// The runtime mapped `[at, at + len)` as a view of `section` from
/// `offset` on. Call after [`crate::title_memory_remapped`] of the range.
pub fn title_memory_view(at: usize, len: usize, section: usize, offset: u64) {
    VIEWS.insert_view(at, len, section, offset);
    // Writable from now on: guarded blocks at other addresses of these
    // bytes are noted written (`crate::watch`; not under our lock, which
    // the guards take after their own).
    crate::watch::views_mapped(at, len);
}

/// What `[at, at + len)` showed is gone ([`crate::title_memory_remapped`]):
/// the views that touch it are forgotten (the runtime tells again those it
/// maps anew).
pub(crate) fn views_gone(at: usize, len: usize) {
    VIEWS.views_gone(at, len);
}

/// Whether views the runtime mapped show every byte of `[at, at + len)`
/// now (`crate::safecopy::read`: what makes a step's source readable
/// in place). Holds only while the caller excludes changes of the mapping
/// over the range (`crate::watch::title_memory_reading_now`).
pub(crate) fn shown(at: usize, len: usize) -> bool {
    VIEWS.shown(at, len)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Simple reference implementation mirroring the pre-optimization BTreeMap + BTreeSet logic.
    struct RefViews {
        views: BTreeMap<usize, (usize, usize, u64)>,
        by_bytes: BTreeMap<(usize, u64), BTreeSet<usize>>,
    }

    impl RefViews {
        fn new() -> Self {
            Self { views: BTreeMap::new(), by_bytes: BTreeMap::new() }
        }

        fn index(&mut self, at: usize, (len, section, offset): (usize, usize, u64), add: bool) {
            if at % ALIAS_BLOCK != 0 || offset % ALIAS_BLOCK as u64 != 0 {
                return;
            }
            for i in 0..len / ALIAS_BLOCK {
                let key = (section, offset + (i * ALIAS_BLOCK) as u64);
                let address = at + i * ALIAS_BLOCK;
                if add {
                    self.by_bytes.entry(key).or_default().insert(address);
                } else if let Some(set) = self.by_bytes.get_mut(&key) {
                    set.remove(&address);
                    if set.is_empty() {
                        self.by_bytes.remove(&key);
                    }
                }
            }
        }

        fn insert_view(&mut self, at: usize, len: usize, section: usize, offset: u64) {
            if let Some(old) = self.views.insert(at, (len, section, offset)) {
                self.index(at, old, false);
            }
            self.index(at, (len, section, offset), true);
        }

        fn views_gone(&mut self, at: usize, len: usize) {
            if len == 0 || self.views.is_empty() {
                return;
            }
            let end = at.saturating_add(len);
            let first = self
                .views
                .range(..=at)
                .next_back()
                .filter(|(base, view)| base.saturating_add(view.0) > at)
                .map(|(base, _)| *base);
            let after = at.saturating_add(1);
            let mut gone: Vec<usize> = first.into_iter().collect();
            if after < end {
                gone.extend(self.views.range(after..end).map(|(&b, _)| b));
            }
            for base in gone {
                if let Some(view) = self.views.remove(&base) {
                    self.index(base, view, false);
                }
            }
        }

        fn aliases_of_block(&self, block: usize) -> Vec<usize> {
            let Some((&base, &(_, section, offset))) =
                self.views.range(..=block).next_back().filter(|(b, w)| b.saturating_add(w.0) > block)
            else {
                return Vec::new();
            };
            let key = (section, offset + (block - base) as u64);
            self.by_bytes
                .get(&key)
                .map(|set| set.iter().copied().filter(|&a| a != block).collect())
                .unwrap_or_default()
        }

        fn shown(&self, at: usize, len: usize) -> bool {
            let Some(end) = at.checked_add(len.max(1)) else {
                return false;
            };
            let Some((&base, &(bytes, ..))) =
                self.views.range(..=at).next_back().filter(|(base, view)| base.saturating_add(view.0) > at)
            else {
                return false;
            };
            let mut reached = base.saturating_add(bytes);
            while reached < end {
                let Some(&(bytes, ..)) = self.views.get(&reached) else {
                    return false;
                };
                if bytes == 0 {
                    return false;
                }
                reached = reached.saturating_add(bytes);
            }
            true
        }
    }

    #[test]
    fn aliases_holders_transitions_and_unaligned_views_match_reference() {
        let table = ViewTable::new();
        let mut r = RefViews::new();

        // Empty table.
        assert!(!table.shown(0x10000, 0x1000));
        assert!(table.aliases_of_block(0x10000).is_empty());
        table.views_gone(0x10000, 0);
        table.views_gone(0x10000, 0x10000);

        // Single view -> zero alias candidates.
        table.insert_view(0x10_0000, 4 * ALIAS_BLOCK, 1, 0);
        r.insert_view(0x10_0000, 4 * ALIAS_BLOCK, 1, 0);
        assert_eq!(table.bounds.load().unwrap().alias_candidates, 0);
        assert!(table.shown(0x10_0000, 4 * ALIAS_BLOCK));
        assert!(!table.shown(0x10_0000, 4 * ALIAS_BLOCK + 1));
        assert!(table.aliases_of_block(0x10_0000).is_empty());

        // Second view aliasing blocks 1 and 2 of section 1.
        table.insert_view(0x50_0000, 2 * ALIAS_BLOCK, 1, ALIAS_BLOCK as u64);
        r.insert_view(0x50_0000, 2 * ALIAS_BLOCK, 1, ALIAS_BLOCK as u64);
        assert_eq!(table.bounds.load().unwrap().alias_candidates, 2);
        for b in [0x10_0000, 0x11_0000, 0x12_0000, 0x13_0000, 0x50_0000, 0x51_0000] {
            assert_eq!(table.aliases_of_block(b), r.aliases_of_block(b));
        }

        // Third alias on block 1 -> Many stays Many; removing one demotes back to Many (2) then One (1).
        table.insert_view(0x90_0000, ALIAS_BLOCK, 1, ALIAS_BLOCK as u64);
        r.insert_view(0x90_0000, ALIAS_BLOCK, 1, ALIAS_BLOCK as u64);
        assert_eq!(table.bounds.load().unwrap().alias_candidates, 2);
        assert_eq!(table.aliases_of_block(0x11_0000), vec![0x50_0000, 0x90_0000]);

        table.views_gone(0x90_0000, ALIAS_BLOCK);
        r.views_gone(0x90_0000, ALIAS_BLOCK);
        assert_eq!(table.bounds.load().unwrap().alias_candidates, 2);
        assert_eq!(table.aliases_of_block(0x11_0000), vec![0x50_0000]);

        table.views_gone(0x50_0000, 2 * ALIAS_BLOCK);
        r.views_gone(0x50_0000, 2 * ALIAS_BLOCK);
        assert_eq!(table.bounds.load().unwrap().alias_candidates, 0);
        assert!(table.aliases_of_block(0x11_0000).is_empty());

        // Unaligned view sharing the same shifted (section, offset) as an aligned view.
        table.insert_view(0x20_1000, 2 * ALIAS_BLOCK, 1, 0x1000);
        r.insert_view(0x20_1000, 2 * ALIAS_BLOCK, 1, 0x1000);
        assert_eq!(table.bounds.load().unwrap().alias_candidates, 1);
        assert_eq!(table.aliases_of_block(0x21_0000), r.aliases_of_block(0x21_0000));
        assert_eq!(table.aliases_of_block(0x21_0000), vec![0x11_0000]);

        // Unaligned length tail sharing section bytes with another aligned view.
        table.views_gone(0x20_1000, 2 * ALIAS_BLOCK);
        r.views_gone(0x20_1000, 2 * ALIAS_BLOCK);
        table.insert_view(0x30_0000, ALIAS_BLOCK + 0x8000, 1, 0);
        r.insert_view(0x30_0000, ALIAS_BLOCK + 0x8000, 1, 0);
        assert_eq!(table.aliases_of_block(0x31_0000), r.aliases_of_block(0x31_0000));
        assert_eq!(table.aliases_of_block(0x31_0000), vec![0x11_0000]);

        // Contiguous views spanning > GONE_INLINE (12 views) removed in one views_gone call.
        for i in 0..12usize {
            let addr = 0x100_0000 + i * ALIAS_BLOCK;
            table.insert_view(addr, ALIAS_BLOCK, 2, (i * ALIAS_BLOCK) as u64);
            r.insert_view(addr, ALIAS_BLOCK, 2, (i * ALIAS_BLOCK) as u64);
        }
        assert!(table.shown(0x100_0000, 12 * ALIAS_BLOCK));
        table.views_gone(0x100_0000, 12 * ALIAS_BLOCK);
        r.views_gone(0x100_0000, 12 * ALIAS_BLOCK);
        assert!(!table.shown(0x100_0000, ALIAS_BLOCK));
        assert_eq!(table.shown(0x10_0000, 4 * ALIAS_BLOCK), r.shown(0x10_0000, 4 * ALIAS_BLOCK));
    }

    #[test]
    fn randomized_operations_match_reference_model() {
        let table = ViewTable::new();
        let mut r = RefViews::new();
        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        for step in 0..600 {
            let op = next() % 10;
            if op < 5 {
                let slot = (next() % 48) as usize;
                let blocks = 1 + (next() % 5) as usize;
                let at = 0x1_0000_0000 + slot * ALIAS_BLOCK;
                let len = blocks * ALIAS_BLOCK;
                let section = 1 + (next() % 3) as usize;
                let offset = ((next() % 12) as u64) * ALIAS_BLOCK as u64;
                // Follow xmem protocol (views_gone before insert) most of the time,
                // occasionally replace in-place to exercise overwrite handling too.
                if step % 7 != 0 {
                    table.views_gone(at, len);
                    r.views_gone(at, len);
                }
                table.insert_view(at, len, section, offset);
                r.insert_view(at, len, section, offset);
            } else {
                let slot = (next() % 52) as usize;
                let blocks = (next() % 6) as usize;
                let at = 0x1_0000_0000 + slot * ALIAS_BLOCK;
                let len = blocks * ALIAS_BLOCK;
                table.views_gone(at, len);
                r.views_gone(at, len);
            }

            // Probe shown & aliases across in-bounds and out-of-bounds slots.
            for slot in [0usize, 1, 10, 23, 47, 50, 55] {
                let addr = 0x1_0000_0000 + slot * ALIAS_BLOCK;
                assert_eq!(table.aliases_of_block(addr), r.aliases_of_block(addr), "step={step} addr={addr:#x}");
                for span in [0usize, 1, ALIAS_BLOCK, 3 * ALIAS_BLOCK] {
                    assert_eq!(table.shown(addr, span), r.shown(addr, span), "step={step} addr={addr:#x} span={span:#x}");
                }
            }
            assert_eq!(table.shown(0x2000, 0x1000), r.shown(0x2000, 0x1000));
            assert_eq!(table.shown(usize::MAX, 1), false);
        }
    }

    #[test]
    fn holders_one_many_transitions_and_hash_collisions() {
        use std::hash::{BuildHasher, Hash, Hasher};

        // 1. Explicit Holders::One <-> Holders::Many state-machine transitions.
        let mut v = Views::new();
        let sec = 7usize;
        let off = 2 * ALIAS_BLOCK as u64;
        // 0 -> One(A)
        v.index(0x10_0000, (ALIAS_BLOCK, sec, off), true);
        assert_eq!(v.multi_blocks, 0);
        assert!(matches!(v.by_bytes.get(&(sec, off)), Some(Holders::One(0x10_0000))));
        // Duplicate insert on One(A) stays One(A).
        v.index(0x10_0000, (ALIAS_BLOCK, sec, off), true);
        assert_eq!(v.multi_blocks, 0);
        assert!(matches!(v.by_bytes.get(&(sec, off)), Some(Holders::One(0x10_0000))));
        // Removing a non-present address leaves One(A) intact.
        v.index(0x99_0000, (ALIAS_BLOCK, sec, off), false);
        assert!(matches!(v.by_bytes.get(&(sec, off)), Some(Holders::One(0x10_0000))));
        // One(A) -> Many({A, B})
        v.index(0x20_0000, (ALIAS_BLOCK, sec, off), true);
        assert_eq!(v.multi_blocks, 1);
        assert!(matches!(v.by_bytes.get(&(sec, off)), Some(Holders::Many(s)) if s.len() == 2));
        // Many({A, B}) -> Many({A, B, C}) + duplicate C
        v.index(0x30_0000, (ALIAS_BLOCK, sec, off), true);
        v.index(0x30_0000, (ALIAS_BLOCK, sec, off), true);
        assert_eq!(v.multi_blocks, 1);
        assert!(matches!(v.by_bytes.get(&(sec, off)), Some(Holders::Many(s)) if s.len() == 3));
        // Many({A, B, C}) -> remove B -> Many({A, C})
        v.index(0x20_0000, (ALIAS_BLOCK, sec, off), false);
        assert_eq!(v.multi_blocks, 1);
        assert!(matches!(v.by_bytes.get(&(sec, off)), Some(Holders::Many(s)) if s.len() == 2));
        // Many({A, C}) -> remove A -> demotes back to One(C)
        v.index(0x10_0000, (ALIAS_BLOCK, sec, off), false);
        assert_eq!(v.multi_blocks, 0);
        assert!(matches!(v.by_bytes.get(&(sec, off)), Some(Holders::One(0x30_0000))));
        // One(C) -> remove C -> key removed
        v.index(0x30_0000, (ALIAS_BLOCK, sec, off), false);
        assert_eq!(v.multi_blocks, 0);
        assert!(!v.by_bytes.contains_key(&(sec, off)));

        // 2. Hash bucket collisions in the `(section, offset)` index:
        // Find distinct keys colliding modulo a power-of-two bucket mask (e.g. 64 buckets)
        // AND insert 1,024 keys (with aliases on half of them) to exercise dense SwissTable probing.
        let hash_key = |k: (usize, u64)| -> u64 {
            let mut h = FastBuildHasher.build_hasher();
            k.hash(&mut h);
            h.finish()
        };
        let mut by_bucket: BTreeMap<u64, Vec<(usize, u64)>> = BTreeMap::new();
        for s in 1..=32usize {
            for blk in 0..32u64 {
                let k = (s, blk * ALIAS_BLOCK as u64);
                by_bucket.entry(hash_key(k) & 63).or_default().push(k);
            }
        }
        // Every bucket modulo 64 must have multiple colliding keys.
        let colliding_group = by_bucket.values().find(|g| g.len() >= 8).expect("pigeonhole collision").clone();
        let table = ViewTable::new();
        let mut r = RefViews::new();
        for (i, &(s, off)) in colliding_group.iter().enumerate() {
            let a = 0x10_0000_0000 + i * ALIAS_BLOCK;
            table.insert_view(a, ALIAS_BLOCK, s, off);
            r.insert_view(a, ALIAS_BLOCK, s, off);
            if i % 2 == 0 {
                let b = 0x20_0000_0000 + i * ALIAS_BLOCK;
                table.insert_view(b, ALIAS_BLOCK, s, off);
                r.insert_view(b, ALIAS_BLOCK, s, off);
            }
        }
        for i in 0..colliding_group.len() {
            let a = 0x10_0000_0000 + i * ALIAS_BLOCK;
            let b = 0x20_0000_0000 + i * ALIAS_BLOCK;
            assert_eq!(table.aliases_of_block(a), r.aliases_of_block(a));
            assert_eq!(table.aliases_of_block(b), r.aliases_of_block(b));
        }
        // Remove half the colliding keys and verify the remaining colliding entries stay intact.
        for i in (0..colliding_group.len()).step_by(2) {
            let b = 0x20_0000_0000 + i * ALIAS_BLOCK;
            table.views_gone(b, ALIAS_BLOCK);
            r.views_gone(b, ALIAS_BLOCK);
        }
        assert_eq!(table.bounds.load().unwrap().alias_candidates, 0);
        for i in 0..colliding_group.len() {
            let a = 0x10_0000_0000 + i * ALIAS_BLOCK;
            assert_eq!(table.aliases_of_block(a), r.aliases_of_block(a));
        }
    }

    #[test]
    fn seqlock_snapshot_never_mixes_bounds_and_alias_generations() {
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;

        // Generation A: single view at [0x2_0000_0000, 0x2_0001_0000), alias_candidates == 0.
        // Generation B: two aliased views at [0x4_0000_0000, 0x4_0001_0000) and
        //               [0x4_0002_0000, 0x4_0003_0000) sharing (sec 77, off 0), alias_candidates == 1.
        // Under a single writer transitioning cleanly via `views_gone` + `insert_view`,
        // every consistent `ViewBounds::load()` snapshot MUST correspond to one exact
        // intermediate or final state — NEVER mixing Generation A's bounds with Generation B's
        // `alias_candidates`, or vice versa.
        const GEN_A: usize = 0x2_0000_0000;
        const GEN_B1: usize = 0x4_0000_0000;
        const GEN_B2: usize = 0x4_0002_0000;

        let table = Arc::new(ViewTable::new());
        table.insert_view(GEN_A, ALIAS_BLOCK, 11, 0);
        let stop = Arc::new(AtomicBool::new(false));
        let mut readers = Vec::new();
        for _ in 0..4 {
            let table = Arc::clone(&table);
            let stop = Arc::clone(&stop);
            readers.push(std::thread::spawn(move || {
                let mut snaps = 0u64;
                while !stop.load(Ordering::Relaxed) {
                    if let Some(s) = table.bounds.load() {
                        snaps += 1;
                        // Valid states during A -> empty -> B1 -> B1+B2 -> B2 -> empty -> A:
                        let valid = (s.min_start == usize::MAX && s.max_end == 0 && s.alias_candidates == 0)
                            || (s.min_start == GEN_A && s.max_end == GEN_A + ALIAS_BLOCK && s.alias_candidates == 0)
                            || (s.min_start == GEN_B1 && s.max_end == GEN_B1 + ALIAS_BLOCK && s.alias_candidates == 0)
                            || (s.min_start == GEN_B1 && s.max_end == GEN_B2 + ALIAS_BLOCK && s.alias_candidates == 1)
                            || (s.min_start == GEN_B2 && s.max_end == GEN_B2 + ALIAS_BLOCK && s.alias_candidates == 0);
                        assert!(
                            valid,
                            "observed mixed/torn snapshot: min={:#x} max={:#x} aliases={}",
                            s.min_start, s.max_end, s.alias_candidates
                        );
                    }
                    // Also race full `aliases_of_block` and `shown`: GEN_A can NEVER appear as an alias of GEN_B1.
                    let aliases = table.aliases_of_block(GEN_B1);
                    assert!(aliases.is_empty() || aliases == vec![GEN_B2], "unexpected aliases for GEN_B1: {aliases:?}");
                    let _ = table.shown(GEN_A, ALIAS_BLOCK);
                }
                snaps
            }));
        }

        for _ in 0..2_000 {
            // A -> empty -> B1 -> B1+B2
            table.views_gone(GEN_A, ALIAS_BLOCK);
            table.insert_view(GEN_B1, ALIAS_BLOCK, 77, 0);
            table.insert_view(GEN_B2, ALIAS_BLOCK, 77, 0);
            // B1+B2 -> B2 -> empty -> A
            table.views_gone(GEN_B1, ALIAS_BLOCK);
            table.views_gone(GEN_B2, ALIAS_BLOCK);
            table.insert_view(GEN_A, ALIAS_BLOCK, 11, 0);
        }
        stop.store(true, Ordering::Relaxed);
        for h in readers {
            assert!(h.join().unwrap() > 0);
        }
    }

    #[test]
    fn concurrent_seqlock_stress_no_stale_or_torn_reads() {
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;

        let table = Arc::new(ViewTable::new());
        // Keep one permanent mapped view at 0x2_0000_0000..0x2_0004_0000.
        table.insert_view(0x2_0000_0000, 4 * ALIAS_BLOCK, 10, 0);
        let stop = Arc::new(AtomicBool::new(false));
        let mut readers = Vec::new();
        for tid in 0..4usize {
            let table = Arc::clone(&table);
            let stop = Arc::clone(&stop);
            readers.push(std::thread::spawn(move || {
                let mut iters = 0u64;
                while !stop.load(Ordering::Relaxed) {
                    // Permanent view is always shown.
                    assert!(table.shown(0x2_0000_0000 + (tid % 4) * ALIAS_BLOCK, ALIAS_BLOCK));
                    // Address well below all views is never shown.
                    assert!(!table.shown(0x1000_0000, ALIAS_BLOCK));
                    // Permanent view's section 10 is never aliased.
                    assert!(table.aliases_of_block(0x2_0000_0000).is_empty());
                    iters += 1;
                }
                iters
            }));
        }

        // Writer churns views in a disjoint high range with and without aliases.
        for i in 0..2_000usize {
            let a = 0x3_0000_0000 + (i % 16) * ALIAS_BLOCK;
            let b = 0x4_0000_0000 + (i % 16) * ALIAS_BLOCK;
            table.insert_view(a, ALIAS_BLOCK, 20, 0);
            if i % 3 == 0 {
                table.insert_view(b, ALIAS_BLOCK, 20, 0);
            }
            table.views_gone(a, ALIAS_BLOCK);
            table.views_gone(b, ALIAS_BLOCK);
        }
        stop.store(true, Ordering::Relaxed);
        for h in readers {
            assert!(h.join().unwrap() > 0);
        }
    }

    #[test]
    #[ignore = "manual release benchmark"]
    fn benchmark_titleviews_concurrent_shown_aliases_and_remaps() {
        use std::hint::black_box;
        use std::sync::{Arc, Mutex};
        use std::time::Instant;

        const THREADS: usize = 8;
        const QUERIES_PER_THREAD: usize = 500_000;
        const VIEWS_COUNT: usize = 256;

        let new_table = Arc::new(ViewTable::new());
        let old_table = Arc::new(Mutex::new(RefViews::new()));
        for i in 0..VIEWS_COUNT {
            let base = 0x2_0000_0000 + i * 4 * ALIAS_BLOCK;
            new_table.insert_view(base, 4 * ALIAS_BLOCK, 1, (i * 4 * ALIAS_BLOCK) as u64);
            old_table.lock().unwrap().insert_view(base, 4 * ALIAS_BLOCK, 1, (i * 4 * ALIAS_BLOCK) as u64);
        }

        // 1. Concurrent `shown()` in-span hits (8 threads: RwLock vs Mutex).
        let t0 = Instant::now();
        let handles: Vec<_> = (0..THREADS)
            .map(|tid| {
                let old = Arc::clone(&old_table);
                std::thread::spawn(move || {
                    let mut hits = 0usize;
                    for i in 0..QUERIES_PER_THREAD {
                        let base = 0x2_0000_0000 + (((i + tid * 17) % VIEWS_COUNT) * 4) * ALIAS_BLOCK;
                        if old.lock().unwrap().shown(black_box(base), ALIAS_BLOCK) {
                            hits += 1;
                        }
                    }
                    hits
                })
            })
            .collect();
        let old_shown_hits: usize = handles.into_iter().map(|h| h.join().unwrap()).sum();
        let old_shown_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let handles: Vec<_> = (0..THREADS)
            .map(|tid| {
                let new = Arc::clone(&new_table);
                std::thread::spawn(move || {
                    let mut hits = 0usize;
                    for i in 0..QUERIES_PER_THREAD {
                        let base = 0x2_0000_0000 + (((i + tid * 17) % VIEWS_COUNT) * 4) * ALIAS_BLOCK;
                        if new.shown(black_box(base), ALIAS_BLOCK) {
                            hits += 1;
                        }
                    }
                    hits
                })
            })
            .collect();
        let new_shown_hits: usize = handles.into_iter().map(|h| h.join().unwrap()).sum();
        let new_shown_ms = t1.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(old_shown_hits, new_shown_hits);

        // 2. Concurrent `aliases_of_block()` when no aliases exist (8 threads).
        let t2 = Instant::now();
        let handles: Vec<_> = (0..THREADS)
            .map(|tid| {
                let old = Arc::clone(&old_table);
                std::thread::spawn(move || {
                    let mut count = 0usize;
                    for i in 0..QUERIES_PER_THREAD {
                        let base = 0x2_0000_0000 + (((i + tid * 17) % VIEWS_COUNT) * 4) * ALIAS_BLOCK;
                        count += old.lock().unwrap().aliases_of_block(black_box(base)).len();
                    }
                    count
                })
            })
            .collect();
        let old_alias_count: usize = handles.into_iter().map(|h| h.join().unwrap()).sum();
        let old_alias_ms = t2.elapsed().as_secs_f64() * 1000.0;

        let t3 = Instant::now();
        let handles: Vec<_> = (0..THREADS)
            .map(|tid| {
                let new = Arc::clone(&new_table);
                std::thread::spawn(move || {
                    let mut count = 0usize;
                    for i in 0..QUERIES_PER_THREAD {
                        let base = 0x2_0000_0000 + (((i + tid * 17) % VIEWS_COUNT) * 4) * ALIAS_BLOCK;
                        count += new.aliases_of_block(black_box(base)).len();
                    }
                    count
                })
            })
            .collect();
        let new_alias_count: usize = handles.into_iter().map(|h| h.join().unwrap()).sum();
        let new_alias_ms = t3.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(old_alias_count, new_alias_count);

        // 2b. Concurrent `aliases_of_block()` when an alias exists elsewhere (in-span RwLock + HashMap + Holders::One vs Mutex + BTreeMap + BTreeSet).
        new_table.insert_view(0x6_0000_0000, ALIAS_BLOCK, 99, 0);
        new_table.insert_view(0x6_1000_0000, ALIAS_BLOCK, 99, 0);
        old_table.lock().unwrap().insert_view(0x6_0000_0000, ALIAS_BLOCK, 99, 0);
        old_table.lock().unwrap().insert_view(0x6_1000_0000, ALIAS_BLOCK, 99, 0);

        let t2b = Instant::now();
        let handles: Vec<_> = (0..THREADS)
            .map(|tid| {
                let old = Arc::clone(&old_table);
                std::thread::spawn(move || {
                    let mut count = 0usize;
                    for i in 0..QUERIES_PER_THREAD {
                        let base = 0x2_0000_0000 + (((i + tid * 17) % VIEWS_COUNT) * 4) * ALIAS_BLOCK;
                        count += old.lock().unwrap().aliases_of_block(black_box(base)).len();
                    }
                    count
                })
            })
            .collect();
        let old_alias_inspan: usize = handles.into_iter().map(|h| h.join().unwrap()).sum();
        let old_alias_inspan_ms = t2b.elapsed().as_secs_f64() * 1000.0;

        let t3b = Instant::now();
        let handles: Vec<_> = (0..THREADS)
            .map(|tid| {
                let new = Arc::clone(&new_table);
                std::thread::spawn(move || {
                    let mut count = 0usize;
                    for i in 0..QUERIES_PER_THREAD {
                        let base = 0x2_0000_0000 + (((i + tid * 17) % VIEWS_COUNT) * 4) * ALIAS_BLOCK;
                        count += new.aliases_of_block(black_box(base)).len();
                    }
                    count
                })
            })
            .collect();
        let new_alias_inspan: usize = handles.into_iter().map(|h| h.join().unwrap()).sum();
        let new_alias_inspan_ms = t3b.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(old_alias_inspan, new_alias_inspan);

        // 3. Single-thread streaming remap churn (map + unmap 16-block views, 5,000 cycles).
        const CHURN: usize = 5_000;
        let t4 = Instant::now();
        {
            let mut old = old_table.lock().unwrap();
            for i in 0..CHURN {
                let base = 0x5_0000_0000 + (i % 64) * 16 * ALIAS_BLOCK;
                old.views_gone(base, 16 * ALIAS_BLOCK);
                old.insert_view(base, 16 * ALIAS_BLOCK, 9, ((i % 64) * 16 * ALIAS_BLOCK) as u64);
            }
        }
        let old_churn_ms = t4.elapsed().as_secs_f64() * 1000.0;

        let t5 = Instant::now();
        for i in 0..CHURN {
            let base = 0x5_0000_0000 + (i % 64) * 16 * ALIAS_BLOCK;
            new_table.views_gone(base, 16 * ALIAS_BLOCK);
            new_table.insert_view(base, 16 * ALIAS_BLOCK, 9, ((i % 64) * 16 * ALIAS_BLOCK) as u64);
        }
        let new_churn_ms = t5.elapsed().as_secs_f64() * 1000.0;

        // 4. Mixed read+write contention (1 writer churning remaps + 7 readers calling shown() & aliases_of_block()).
        // Reports BOTH read-side latency and write-side cost under contention.
        const MIXED_WRITES: usize = 2_000;
        const MIXED_READS: usize = 200_000;
        let run_mixed_old = || -> (f64, f64) {
            let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let t_start = Instant::now();
            let readers: Vec<_> = (0..7usize)
                .map(|tid| {
                    let old = Arc::clone(&old_table);
                    std::thread::spawn(move || {
                        let t_r = Instant::now();
                        let mut acc = 0usize;
                        for i in 0..MIXED_READS {
                            let base = 0x2_0000_0000 + (((i + tid * 17) % VIEWS_COUNT) * 4) * ALIAS_BLOCK;
                            acc += usize::from(old.lock().unwrap().shown(black_box(base), ALIAS_BLOCK));
                            acc += old.lock().unwrap().aliases_of_block(black_box(base)).len();
                        }
                        black_box(acc);
                        t_r.elapsed().as_secs_f64() * 1000.0
                    })
                })
                .collect();
            let t_w = Instant::now();
            for i in 0..MIXED_WRITES {
                let base = 0x5_0000_0000 + (i % 64) * 16 * ALIAS_BLOCK;
                let mut old = old_table.lock().unwrap();
                old.views_gone(base, 16 * ALIAS_BLOCK);
                old.insert_view(base, 16 * ALIAS_BLOCK, 9, ((i % 64) * 16 * ALIAS_BLOCK) as u64);
            }
            let write_ms = t_w.elapsed().as_secs_f64() * 1000.0;
            stop.store(true, Ordering::Relaxed);
            let read_ms = readers.into_iter().map(|h| h.join().unwrap()).fold(0.0f64, f64::max);
            let _ = t_start;
            (read_ms, write_ms)
        };
        let run_mixed_new = || -> (f64, f64) {
            let readers: Vec<_> = (0..7usize)
                .map(|tid| {
                    let new = Arc::clone(&new_table);
                    std::thread::spawn(move || {
                        let t_r = Instant::now();
                        let mut acc = 0usize;
                        for i in 0..MIXED_READS {
                            let base = 0x2_0000_0000 + (((i + tid * 17) % VIEWS_COUNT) * 4) * ALIAS_BLOCK;
                            acc += usize::from(new.shown(black_box(base), ALIAS_BLOCK));
                            acc += new.aliases_of_block(black_box(base)).len();
                        }
                        black_box(acc);
                        t_r.elapsed().as_secs_f64() * 1000.0
                    })
                })
                .collect();
            let t_w = Instant::now();
            for i in 0..MIXED_WRITES {
                let base = 0x5_0000_0000 + (i % 64) * 16 * ALIAS_BLOCK;
                new_table.views_gone(base, 16 * ALIAS_BLOCK);
                new_table.insert_view(base, 16 * ALIAS_BLOCK, 9, ((i % 64) * 16 * ALIAS_BLOCK) as u64);
            }
            let write_ms = t_w.elapsed().as_secs_f64() * 1000.0;
            let read_ms = readers.into_iter().map(|h| h.join().unwrap()).fold(0.0f64, f64::max);
            (read_ms, write_ms)
        };
        let (old_mix_r, old_mix_w) = run_mixed_old();
        let (new_mix_r, new_mix_w) = run_mixed_new();

        println!(
            "titleviews shown() in-span ({THREADS}T x {QUERIES_PER_THREAD}): old={old_shown_ms:.2} ms -> new={new_shown_ms:.2} ms ({:.2}x)",
            old_shown_ms / new_shown_ms
        );
        println!(
            "titleviews aliases_of_block() no-alias ({THREADS}T x {QUERIES_PER_THREAD}): old={old_alias_ms:.2} ms -> new={new_alias_ms:.2} ms ({:.2}x)",
            old_alias_ms / new_alias_ms
        );
        println!(
            "titleviews aliases_of_block() with-active-aliases ({THREADS}T x {QUERIES_PER_THREAD}): old={old_alias_inspan_ms:.2} ms -> new={new_alias_inspan_ms:.2} ms ({:.2}x)",
            old_alias_inspan_ms / new_alias_inspan_ms
        );
        println!(
            "titleviews streaming remap churn (16-blk views x {CHURN}, write-only): old={old_churn_ms:.2} ms -> new={new_churn_ms:.2} ms ({:.2}x)",
            old_churn_ms / new_churn_ms
        );
        println!(
            "titleviews mixed 7R+1W contention (read wall): old={old_mix_r:.2} ms -> new={new_mix_r:.2} ms ({:.2}x)",
            old_mix_r / new_mix_r
        );
        println!(
            "titleviews mixed 7R+1W contention (write wall, {MIXED_WRITES} remaps): old={old_mix_w:.2} ms -> new={new_mix_w:.2} ms ({:.2}x)",
            old_mix_w / new_mix_w
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Maps `[at, at + len)` as a view of `section` from `offset`, as
    /// [`title_memory_view`] does, without telling the write guards.
    fn map(at: usize, len: usize, section: usize, offset: u64) {
        let mut v = views();
        if let Some(old) = v.views.insert(at, (len, section, offset)) {
            v.index(at, old, false);
        }
        v.index(at, (len, section, offset), true);
    }

    /// What [`aliases_of_range`] gives, as the blocks' own answers would.
    fn by_block(at: usize, len: usize, fewer_than: usize) -> Vec<usize> {
        (at / ALIAS_BLOCK..(at + len).div_ceil(ALIAS_BLOCK))
            .flat_map(|b| {
                let aliases = aliases_of_block(b * ALIAS_BLOCK);
                if aliases.len() < fewer_than {
                    aliases
                } else {
                    Vec::new()
                }
            })
            .collect()
    }

    fn by_range(at: usize, len: usize, fewer_than: usize) -> Vec<usize> {
        let mut out = Vec::new();
        aliases_of_range(at, len, fewer_than, |a| out.push(a));
        out
    }

    #[test]
    fn a_range_gives_what_its_blocks_give() {
        let (section, base) = (0x5ec7_1001, 0x7400_0000_0000);
        let b = ALIAS_BLOCK;
        // Two views of 8 blocks, the second an alias of the first's last 4
        // and 4 blocks of their own; a third view at an unaligned address;
        // and a hole between the views.
        map(base, 8 * b, section, 0);
        map(base + 16 * b, 8 * b, section, 4 * b as u64);
        map(base + 30 * b + 0x1000, 2 * b, section, 0);
        // A block shown at 5 other addresses: listed under 6, not under 5.
        for i in 0..5 {
            map(base + (40 + i) * b, b, section, 2 * b as u64);
        }
        for (at, len) in [
            (base, 8 * b),
            (base + 16 * b, 8 * b),
            (base + 4 * b + 0x10, 20 * b),
            (base, 46 * b),
            (base + 29 * b, 3 * b),
        ] {
            for fewer_than in [5, 6, 64] {
                assert_eq!(
                    by_range(at, len, fewer_than),
                    by_block(at, len, fewer_than),
                    "at {at:#x} len {len:#x} under {fewer_than}"
                );
            }
        }
        // The second view's first 4 blocks show the first view's last 4.
        assert_eq!(
            by_range(base + 16 * b, 4 * b, 64),
            (4..8).map(|i| base + i * b).collect::<Vec<_>>()
        );
    }

    #[test]
    fn a_range_no_view_holds_has_no_aliases() {
        assert!(by_range(0x7500_0000_0000, 8 * ALIAS_BLOCK, 64).is_empty());
    }

    /// Not a check: how long the views of a frame reset take to look up, by
    /// block and by range (`cargo test --release -p larp-gpu -- --ignored
    /// --nocapture titleviews`). The shape measured in game: about 28,000
    /// views, most of 5 to 33 or more blocks, most blocks shown at a few
    /// other addresses.
    #[test]
    #[ignore]
    fn time_a_frame_reset_of_views() {
        let (section, base) = (0x5ec7_1002, 0x7600_0000_0000);
        let b = ALIAS_BLOCK;
        let (views_n, blocks, shown_at) = (28_000usize, 24usize, 4usize);
        let mut ranges = Vec::new();
        for i in 0..views_n {
            let at = base + i * (blocks + 1) * b;
            // Every `shown_at` views show the same bytes.
            map(
                at,
                blocks * b,
                section,
                ((i / shown_at) * blocks * b) as u64,
            );
            ranges.push(at);
        }
        let t = std::time::Instant::now();
        let mut n = 0;
        for &at in &ranges {
            n += by_block(at, blocks * b, 64).len();
        }
        let old = t.elapsed();
        let t = std::time::Instant::now();
        let mut m = 0;
        for &at in &ranges {
            aliases_of_range(at, blocks * b, 64, |_| m += 1);
        }
        let new = t.elapsed();
        assert_eq!(n, m);
        println!(
            "{views_n} views of {blocks} blocks, each shown at {shown_at} addresses: by block {old:?}, by range {new:?} ({n} aliases)"
        );
    }
}
