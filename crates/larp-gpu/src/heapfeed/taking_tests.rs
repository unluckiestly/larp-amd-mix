//! Bytes taken with the feed's lock let go ([`Taking`]): the feed's own
//! queue, arenas and drain, with upload memory that has no host behind it
//! (`crate::staging::fake`). The drains here are for submission 0, which has
//! always finished: nothing but the pieces that wait keeps an arena.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering::SeqCst};
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::time::Duration;

use super::*;
use crate::staging::fake::{self, Upload};

const MIB: usize = 1 << 20;

/// Long enough for a drain that does not wait to come back.
const SOON: Duration = Duration::from_millis(100);

/// Title memory of `len` bytes, each `byte`.
fn title(len: usize, byte: u8) -> Vec<AtomicU8> {
    (0..len).map(|_| AtomicU8::new(byte)).collect()
}

/// Title bytes `[from, to)` of `title` queued, in `made` where there is some.
fn queue(feed: &mut Feed, title: &[AtomicU8], from: usize, to: usize, made: Option<Made>) -> Result<Owed, Want> {
    let start = title.as_ptr() as usize;
    let mut made = made;
    feed.queue(start, start + from, start + to, &mut made).map(|owed| owed.expect("no check in a test"))
}

/// What a drained copy would send, read as plain memory: only the drain
/// orders this read after the takers' writes.
fn sent(upload: &Upload, q: &Queued) -> Vec<u8> {
    let piece = &upload.bytes[q.offset as usize..][..q.len as usize];
    let mut bytes = vec![0; piece.len()];
    // SAFETY: the piece's bytes; its copy is drained, so no one writes them.
    unsafe { std::ptr::copy_nonoverlapping(piece.as_ptr().cast(), bytes.as_mut_ptr(), bytes.len()) };
    bytes
}

/// Every idle arena but the current one is given back.
fn trim(feed: &mut Feed) -> usize {
    feed.staging.trim(u64::MAX, 0);
    feed.staging.trim(u64::MAX, u64::MAX).len()
}

/// A delayed taker: a drain does not come back, the arena is neither cut from
/// again nor given back, and the bytes arrive in it; then all of it happens.
#[test]
fn an_arena_is_kept_until_the_taking_has_ended() {
    let feed = Mutex::new(Feed::new());
    let unfinished = Unfinished::new();
    let title = title(4 * MIB, 7);
    let (made, first) = fake::arena();

    let mut held = feed.lock().unwrap();
    let owed = queue(&mut held, &title, 0, 4 * MIB, Some(made)).ok().unwrap();
    let taking = unfinished.begin(&mut held, owed);
    // The arena's other three pieces, their bytes taken.
    for _ in 0..3 {
        queue(&mut held, &title, 0, 4 * MIB, None).ok().unwrap().take();
    }
    // Full, and not begun again: another is wanted.
    assert!(queue(&mut held, &title, 0, 16, None).is_err());
    let (made, _second) = fake::arena();
    queue(&mut held, &title, 0, 16, Some(made)).ok().unwrap().take();
    // No longer the current one, and not given back.
    assert_eq!(trim(&mut held), 0);
    drop(held);

    std::thread::scope(|s| {
        let (done, drained) = channel();
        let (feed, unfinished) = (&feed, &unfinished);
        s.spawn(move || {
            let mut held = feed.lock().unwrap();
            let queued = held.drain(unfinished, Vec::new(), 0);
            done.send(queued).unwrap();
        });
        assert!(matches!(drained.recv_timeout(SOON), Err(RecvTimeoutError::Timeout)), "drained under a taker");
        assert!(first.references.load(SeqCst) > 0);
        taking.take();
        let queued = drained.recv().unwrap();
        assert_eq!(queued.len(), 5);
        assert!(sent(&first, &queued[0]).iter().all(|&b| b == 7));
    });

    // Nothing waits in it now: the same calls give it back.
    assert_eq!(trim(&mut feed.lock().unwrap()), 1);
    assert_eq!(first.references.load(SeqCst), 0);
}

/// The same for a buffer of its own, which only its queued copy holds.
#[test]
fn a_buffer_of_its_own_is_kept_until_the_taking_has_ended() {
    let feed = Mutex::new(Feed::new());
    let unfinished = Unfinished::new();
    let title = title(5 * MIB, 9);
    let (made, upload) = fake::own(5 * MIB as u64);

    let mut held = feed.lock().unwrap();
    let owed = queue(&mut held, &title, 0, 5 * MIB, Some(made)).ok().unwrap();
    let taking = unfinished.begin(&mut held, owed);
    drop(held);

    std::thread::scope(|s| {
        let (done, drained) = channel();
        let (feed, unfinished, upload) = (&feed, &unfinished, &upload);
        s.spawn(move || {
            let queued = feed.lock().unwrap().drain(unfinished, Vec::new(), 0);
            assert!(sent(upload, &queued[0]).iter().all(|&b| b == 9));
            drop(queued);
            done.send(()).unwrap();
        });
        assert!(matches!(drained.recv_timeout(SOON), Err(RecvTimeoutError::Timeout)), "drained under a taker");
        assert_eq!(upload.references.load(SeqCst), 1);
        taking.take();
        drained.recv().unwrap();
    });
    assert_eq!(upload.references.load(SeqCst), 0);
}

/// The count falls on every way out of a taking, each time after the last use
/// of the upload memory, and a drain then comes back.
#[test]
fn the_count_falls_on_every_way_out() {
    let feed = Mutex::new(Feed::new());
    let unfinished = Unfinished::new();
    let title = title(64, 3);
    let (made, _upload) = fake::arena();
    let mut made = Some(made);
    let mut begin = || {
        let mut held = feed.lock().unwrap_or_else(|e| e.into_inner());
        let owed = queue(&mut held, &title, 0, 64, made.take()).ok().unwrap();
        let taking = unfinished.begin(&mut held, owed);
        assert_eq!(unfinished.0.load(SeqCst), 1);
        taking
    };
    let ended = |way: &str| {
        assert_eq!(unfinished.0.load(SeqCst), 0, "{way}");
        let mut held = feed.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(held.drain(&unfinished, Vec::new(), 0).len(), 1, "{way}");
    };

    begin().take();
    ended("taken");

    // Counted through the whole of the copy.
    begin().take_by(|src, dst, len| {
        take(src, dst, len);
        assert_eq!(unfinished.0.load(SeqCst), 1);
    });
    ended("taken, counted to the end");

    let taking = begin();
    let early = |taking: Taking<'_>, leave: bool| {
        if leave {
            return;
        }
        taking.take();
    };
    early(taking, true);
    ended("returned before the bytes were taken");

    let taking = begin();
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        taking.take_by(|src, dst, len| {
            take(src, dst, len / 2);
            panic!("a test's: in the copy");
        })
    }));
    assert!(unwound.is_err());
    ended("unwound in the copy");

    let taking = begin();
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        let _taking = taking;
        panic!("a test's: before the copy");
    }));
    assert!(unwound.is_err());
    ended("unwound before the copy");

    // Under the lock, which is poisoned: `feed()` goes on with it all the same.
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        let mut held = feed.lock().unwrap();
        let owed = queue(&mut held, &title, 0, 64, None).ok().unwrap();
        let _taking = unfinished.begin(&mut held, owed);
        panic!("a test's: before the lock was let go");
    }));
    assert!(unwound.is_err() && feed.is_poisoned());
    ended("unwound under the lock");
}

/// Many takers end before one drain, which then reads what each of them wrote.
/// The writes and the reads are plain and the threads share nothing else that
/// orders them: the count alone does, for every taker and not only the last.
/// Processors of this kind hide a missing order; Miri does not (`cargo miri
/// test -p larp-gpu --lib every_takers_plain_writes`).
#[test]
fn a_drain_sees_every_takers_plain_writes() {
    const TAKERS: usize = 4;
    const LEN: usize = 64;
    for round in 0..if cfg!(miri) { 2 } else { 500 } {
        let feed = Mutex::new(Feed::new());
        let unfinished = Unfinished::new();
        let titles: Vec<_> = (0..TAKERS).map(|t| title(LEN, (round + t + 1) as u8)).collect();
        let mut uploads = Vec::new();
        std::thread::scope(|s| {
            // All begun, then all let go: they end in any order.
            let mut held = feed.lock().unwrap();
            for title in &titles {
                let (made, upload) = fake::own(LEN as u64);
                uploads.push(upload);
                let owed = queue(&mut held, title, 0, LEN, Some(made)).ok().unwrap();
                let taking = Sent(unfinished.begin(&mut held, owed));
                s.spawn(move || {
                    let taking = taking;
                    let Sent(taking) = taking;
                    if cfg!(miri) {
                        // SAFETY: the title's bytes and the piece's, both of
                        // `len` bytes (the copy routine is assembly).
                        taking.take_by(|src, dst, len| unsafe {
                            std::ptr::copy_nonoverlapping(src as *const u8, dst, len)
                        });
                    } else {
                        taking.take();
                    }
                });
            }
            let queued = held.drain(&unfinished, Vec::new(), 0);
            // Before the threads are joined, which would order it all.
            for (t, (q, upload)) in queued.iter().zip(&uploads).enumerate() {
                assert_eq!(sent(upload, q), [(round + t + 1) as u8; LEN]);
            }
        });
    }
}

/// A taking handed to another thread, as no announcement does.
struct Sent<'a>(Taking<'a>);

// SAFETY: its upload memory is written by whoever has it, and no one else.
unsafe impl Send for Sent<'_> {}

/// Two announcements of the same bytes, the first taken last: the queue keeps
/// the order of the places, each copy holds the bytes as they were when it
/// took them, and the last has every write announced before it.
#[test]
fn a_late_taker_keeps_its_place_before_a_later_announcement() {
    let mut feed = Feed::new();
    let unfinished = Unfinished::new();
    let title = title(96, 1);
    let write = |from: usize, to: usize, byte: u8| title[from..to].iter().for_each(|b| b.store(byte, SeqCst));
    let (made, upload) = fake::arena();

    write(0, 64, 2);
    let owed = queue(&mut feed, &title, 0, 64, Some(made)).ok().unwrap();
    let first = unfinished.begin(&mut feed, owed);
    write(32, 96, 3);
    let owed = queue(&mut feed, &title, 32, 96, None).ok().unwrap();
    let second = unfinished.begin(&mut feed, owed);

    second.take();
    // Written, and announced by neither: the first still takes it, the second
    // has taken its bytes.
    write(0, 96, 4);
    first.take();

    let queued = feed.drain(&unfinished, Vec::new(), 0);
    assert_eq!(queued.iter().map(|q| (q.at, q.len)).collect::<Vec<_>>(), [(0, 64), (32, 64)]);
    assert_eq!(sent(&upload, &queued[0]), [4; 64]);
    assert_eq!(sent(&upload, &queued[1]), [3; 64]);
}

/// One writer fewer when it goes, also where it fails: the drain ends.
struct Left<'a>(&'a AtomicUsize);

impl Drop for Left<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, SeqCst);
    }
}

/// Threads write and announce overlapping ranges while others' bytes are
/// still being taken, late and in halves, and a drain runs all the time.
/// Bytes only grow, so a copy that missed a write announced before it, a
/// piece sent half taken and a copy out of its order are all seen.
#[test]
fn overlapping_announcements_with_late_takers_all_arrive() {
    const THREADS: usize = 6;
    const ROUNDS: usize = 250;
    const BYTES: usize = 4096;
    for pass in 0..4 {
        let title = title(BYTES, 0);
        let (made, upload) = fake::arena();
        let unfinished = Unfinished::new();
        let mut feed = Feed::new();
        queue(&mut feed, &title, 0, 1, Some(made)).ok().unwrap().take();
        feed.drain(&unfinished, Vec::new(), 0);
        // Under the one lock, beside the feed: what each place must hold at
        // least, the title's bytes when it was queued.
        let locked = Mutex::new((feed, Vec::<Vec<u8>>::new()));
        let (writing, late) = (AtomicUsize::new(THREADS), AtomicUsize::new(0));
        let mut over = false;
        let mut card = vec![0u8; BYTES];
        std::thread::scope(|s| {
            for t in 0..THREADS {
                let (title, locked, unfinished, writing, late) = (&title, &locked, &unfinished, &writing, &late);
                s.spawn(move || {
                    let _left = Left(writing);
                    let mut seed = ((pass * THREADS + t + 1) as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                    let mut random = move |below: usize| {
                        seed ^= seed << 13;
                        seed ^= seed >> 7;
                        seed ^= seed << 17;
                        (seed >> 32) as usize % below
                    };
                    for round in 1..=ROUNDS {
                        let from = random(BYTES - 512);
                        let to = from + 1 + random(512);
                        for b in &title[from..to] {
                            b.fetch_max(round as u8, SeqCst);
                        }
                        let mut held = locked.lock().unwrap();
                        let (feed, least) = &mut *held;
                        let owed = queue(feed, title, from, to, None).ok().unwrap();
                        least.push(title[from..to].iter().map(|b| b.load(SeqCst)).collect());
                        let taking = unfinished.begin(feed, owed);
                        drop(held);
                        match random(8) {
                            0 => {
                                late.fetch_add(1, SeqCst);
                                taking.take_by(|src, dst, len| {
                                    std::thread::sleep(Duration::from_micros(200));
                                    take(src, dst, len / 2);
                                    std::thread::sleep(Duration::from_micros(200));
                                    // SAFETY: the second half of the piece.
                                    take(src + len / 2, unsafe { dst.add(len / 2) }, len - len / 2);
                                });
                            }
                            1 => {
                                std::thread::yield_now();
                                taking.take();
                            }
                            _ => taking.take(),
                        }
                    }
                });
            }
            let mut places = 0;
            while !over {
                // Asked before the drain: what was announced by then is in it.
                over = writing.load(SeqCst) == 0;
                let mut held = locked.lock().unwrap();
                let (feed, least) = &mut *held;
                let queued = feed.drain(&unfinished, Vec::new(), 0);
                let least = std::mem::take(least);
                assert_eq!(queued.len(), least.len());
                places += queued.len();
                for (q, least) in queued.iter().zip(&least) {
                    let bytes = sent(&upload, q);
                    assert!(bytes.iter().zip(least).all(|(b, l)| b >= l), "a write announced before its place is missing");
                    card[q.at as usize..][..bytes.len()].copy_from_slice(&bytes);
                }
                drop(held);
                std::thread::yield_now();
            }
            assert_eq!(places, THREADS * ROUNDS);
        });
        assert!(late.load(SeqCst) > 0);
        let now: Vec<u8> = title.iter().map(|b| b.load(SeqCst)).collect();
        assert!(card == now, "the copies in the queue's order are not the title's bytes");
    }
}
