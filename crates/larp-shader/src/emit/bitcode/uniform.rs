//! `LARP_UNIFORM_LOADS` ([`crate::emit::uniform_loads`]): in a compute program, each 32-bit
//! element a buffer or texture read gives at a wave-uniform place goes through
//! `WaveReadLaneFirst` at once, so that the driver's compiler sees it as the wave-wide value
//! it is.
//!
//! The console's compiler took a read at a wave-uniform address as uniform and kept what it
//! read in scalar registers (and branched on it as the whole wave). The AMD compiler of the
//! PC driver takes such reads as per-lane values and holds them, and all that is computed
//! from them, in vector registers (CS 6697dff1: 198 VGPRs and 7 waves; 192 and 8 with the
//! first-lane reads). A first-lane read right after the read is exact: every lane that runs
//! the read at that moment reads the same bytes, so the first lane's value is each lane's
//! own; and it is the form any compiler knows to be uniform.
//!
//! Uniform here is what can be told from the module alone ([`Module::varying`]), on the
//! host's own waves (after the lane pairs, [`super::pairs`], when they were made):
//! - Varying are the lane's own system values ([`SOURCES`]), every wave or quad operation but
//!   those whose result is the whole wave's ([`WAVE_WIDE`]), a read through a pointer (group
//!   memory: other lanes store there; a lane's own variable: each lane stores its own value;
//!   only the module's constant tables, globals nothing stores to, are read as their index
//!   is), atomics, the results of calls with an effect (a ray query's handle, so its
//!   state too), and reads other than the resource reads of [`READS`] (an implicit-derivative
//!   sample, a ray query's state).
//! - Everything else is uniform where all its operands are.
//! - A join: a phi in a block two ways from a varying branch both reach (before they meet at
//!   the branch's immediate post-dominator) varies unless all its incoming values are one
//!   value.
//! - A loop a varying branch inside it can leave apart: before the two ways meet, one reaches
//!   a block outside the loop (at once or behind a uniform branch only some lanes then take)
//!   or comes back to the loop's header (those lanes skip a test of this iteration that the
//!   others make). Its lanes may leave it in different iterations, so what it defines varies
//!   after it, and the blocks it leaves to are joins. Inside it the lanes still there run each
//!   iteration together (its back edge is taken by the whole wave), so a value it makes
//!   varies there only as above.
//! - A module whose loops are not all natural (a back edge to a block that does not dominate
//!   it): everything varies.
//!
//! Ported from cool_fox 1e316adbe (`VICTORY_UNIFORM_LOADS`), with these changes: a loop is
//! left apart by a varying branch where any way from it leaves the loop or comes back to its
//! header (cool_fox: only where one of the branch's two sides is outside the loop, which
//! missed a `continue` past the loop's exit test), reads through pointers and calls with an
//! effect vary, only the known resource reads are uniform where their operands are, and a
//! module with a loop of two ways in is left as it is.

use std::collections::HashMap;

use super::opt::{Effect, effect};
use super::pairs::idoms;
use super::{Attr, Module, Op, Term, V, map_operands, successors};

/// `dx.op` codes whose result is the lane's own, whatever the operands.
const SOURCES: &[i64] = &[
    4,   // loadInput
    83,  // derivCoarseX
    84,  // derivCoarseY
    85,  // derivFineX
    86,  // derivFineY
    87,  // evalSnapped
    88,  // evalSampleIndex
    89,  // evalCentroid
    90,  // sampleIndex
    91,  // coverage
    92,  // innerCoverage
    93,  // threadId
    95,  // threadIdInGroup
    96,  // flattenedThreadIdInGroup
    97,  // domainLocation
    100, // gsInstanceID
    104, // loadOutputControlPoint
    105, // loadPatchConstant
    107, // outputControlPointID
    108, // primitiveID
    110, // waveIsFirstLane
    111, // waveGetLaneIndex
    121, // wavePrefixOp
    122, // quadReadLaneAt
    123, // quadOp
    136, // wavePrefixBitCount
    137, // attributeAtVertex
    138, // viewID
    221, // isHelperLane
];

/// `dx.op` codes whose result is the same in every lane of the wave, whatever the operands.
const WAVE_WIDE: &[i64] = &[
    112, // waveGetLaneCount
    113, // waveAnyTrue
    114, // waveAllTrue
    115, // waveActiveAllEqual
    116, // waveActiveBallot
    118, // waveReadLaneFirst
    119, // waveActiveOp
    120, // waveActiveBit
    135, // waveActiveCountBits
];

/// `waveReadLaneAt`: uniform where the lane read is.
const WAVE_READ_AT: i64 = 117;
/// `waveReadLaneFirst`.
const WAVE_READ_FIRST: u32 = 118;

/// Resource reads whose result is uniform where their operands are: they read memory every
/// lane sees the same, at a place (and level, or gradients) their operands give.
const READS: &[&str] = &[
    "dx.op.bufferLoad.",
    "dx.op.rawBufferLoad.",
    "dx.op.textureLoad.",
    "dx.op.sampleLevel.",
    "dx.op.sampleGrad.",
    "dx.op.sampleCmpLevelZero.",
    "dx.op.textureGather.",
];

/// The reads whose 32-bit elements go through a first-lane read where they are uniform (as
/// cool_fox measured them).
const FIRST_LANE: &[&str] = &[
    "dx.op.bufferLoad.",
    "dx.op.rawBufferLoad.",
    "dx.op.textureLoad.",
    "dx.op.sampleLevel.",
    "dx.op.textureGather.",
];

impl Module {
    /// The global pointer `p` points into (the global, or an element or cast of a pointer
    /// into it); `None` where that cannot be told (a select or join of pointers).
    fn base_global(&self, p: V) -> Option<u32> {
        match p {
            V::Global(g) => Some(g),
            V::Inst(i) => match &self.insts[i as usize].op {
                Op::Gep(_, base, _) | Op::Cast(_, base) => self.base_global(*base),
                _ => None,
            },
            _ => None,
        }
    }

    /// Per global: whether the module may change it (a store or an atomic through a pointer
    /// into it). Every global where a store's pointer cannot be followed to its global.
    fn written_globals(&self) -> Vec<bool> {
        let mut written = vec![false; self.globals.len()];
        for inst in &self.insts {
            let (Op::Store(p, _) | Op::AtomicRmw(_, p, _) | Op::CmpXchg(p, _, _)) = &inst.op else {
                continue;
            };
            match self.base_global(*p) {
                Some(g) => written[g as usize] = true,
                None => return vec![true; self.globals.len()],
            }
        }
        written
    }

    /// Whether pointer `p` points into one of the module's constant tables (a global with an
    /// initialiser that nothing stores to, or an element of one): memory no lane changes. A
    /// global with an initialiser that the program stores to (a lane's own variable, HLSL's
    /// `static`, as `LARP_LOOP_EXIT`'s flag) is not one: `written` ([`Self::written_globals`]).
    fn constant_place(&self, p: V, written: &[bool]) -> bool {
        self.base_global(p)
            .is_some_and(|g| self.globals[g as usize].init.is_some() && !written[g as usize])
    }

    /// Whether call `i` of function `f` (a body instruction) may give the lanes that run it
    /// together different values, with `varies` saying it of an operand.
    fn call_varies(&self, i: u32, f: u32, args: &[V], varies: impl Fn(V) -> bool) -> bool {
        match self.dx_code(i) {
            Some(code) if SOURCES.contains(&code) => return true,
            Some(code) if WAVE_WIDE.contains(&code) => return false,
            Some(WAVE_READ_AT) => return args.get(2).is_none_or(|&l| varies(l)),
            _ => {}
        }
        let func = &self.funcs[f as usize];
        match effect(func) {
            Effect::Pure => args.iter().any(|&a| varies(a)),
            Effect::Reads if READS.iter().any(|r| func.name.starts_with(r)) => {
                args.iter().any(|&a| varies(a))
            }
            _ => true,
        }
    }

    /// Per instruction: whether its value may differ between the lanes of a wave that run it
    /// together (see the module notes). Instructions of unreached blocks stay `false`.
    pub(super) fn varying(&self) -> Vec<bool> {
        let n = self.blocks.len();
        let count = self.insts.len();
        let everything = vec![true; count];
        if n == 0 {
            return everything;
        }
        let (rpo, preds, idom) = self.analyze();
        let written = self.written_globals();
        let mut order = vec![usize::MAX; n];
        for (k, &b) in rpo.iter().enumerate() {
            order[b] = k;
        }
        let dominates = |a: usize, mut b: usize| loop {
            if a == b {
                return true;
            }
            if b == 0 || idom[b] == usize::MAX {
                return false;
            }
            b = idom[b];
        };
        // Natural loops, one per header (all its back edges); a back edge to a block that does
        // not dominate it (a loop with two ways in) leaves every value varying.
        let mut by_header: HashMap<usize, usize> = HashMap::new();
        let mut loops: Vec<Vec<bool>> = Vec::new();
        for &b in &rpo {
            for &h in successors(self.blocks[b].term).iter() {
                if order[h] > order[b] {
                    continue;
                }
                if !dominates(h, b) {
                    return everything;
                }
                let l = *by_header.entry(h).or_insert_with(|| {
                    let mut body = vec![false; n];
                    body[h] = true;
                    loops.push(body);
                    loops.len() - 1
                });
                // (`h` is inside, so the walk never goes past it)
                let mut work = Vec::new();
                if !loops[l][b] {
                    loops[l][b] = true;
                    work.push(b);
                }
                while let Some(x) = work.pop() {
                    for &p in &preds[x] {
                        if !loops[l][p] {
                            loops[l][p] = true;
                            work.push(p);
                        }
                    }
                }
            }
        }
        let mut loops_of: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (l, body) in loops.iter().enumerate() {
            for b in (0..n).filter(|&b| body[b]) {
                loops_of[b].push(l);
            }
        }
        // Immediate post-dominators: the reversed graph from an exit (`n`) behind every
        // block that ends the program.
        let ipdom = {
            let mut back: Vec<Vec<usize>> = vec![Vec::new(); n + 1];
            for &b in &rpo {
                let s = successors(self.blocks[b].term);
                if s.is_empty() {
                    back[n].push(b);
                }
                for &t in s.iter() {
                    back[t].push(b);
                }
            }
            idoms(&back, n)
        };
        let mut block_of = vec![usize::MAX; count];
        for &b in &rpo {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                block_of[i as usize] = b;
            }
        }

        let mut var = vec![false; count];
        let mut join = vec![false; n];
        let mut done = vec![false; n];
        let mut left = vec![false; loops.len()];
        // `v` read in block `at`: varying, defined in no reached block, or made in a loop its
        // lanes leave apart that `at` lies outside of
        let varies = |var: &[bool], left: &[bool], at: usize, v: V| -> bool {
            let V::Inst(i) = v else { return false };
            let d = block_of[i as usize];
            var[i as usize]
                || d == usize::MAX
                || loops_of[d].iter().any(|&l| left[l] && !loops[l][at])
        };
        let mut changed = true;
        while changed {
            changed = false;
            for &b in &rpo {
                for &i in &self.blocks[b].phis {
                    if var[i as usize] {
                        continue;
                    }
                    let Op::Phi(inc) = &self.insts[i as usize].op else {
                        continue;
                    };
                    // (the value as the phi's block sees it: one a loop left apart made is
                    // the lane's own there)
                    let v = inc.iter().any(|&(v, _)| varies(&var, &left, b, v))
                        || join[b] && inc.iter().any(|&(v, _)| v != inc[0].0);
                    if v {
                        var[i as usize] = true;
                        changed = true;
                    }
                }
                for &i in &self.blocks[b].body {
                    if var[i as usize] {
                        continue;
                    }
                    let operand = |v: V| varies(&var, &left, b, v);
                    let v = match &self.insts[i as usize].op {
                        Op::Load(p) => !self.constant_place(*p, &written) || operand(*p),
                        Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
                        Op::Call(f, args) => self.call_varies(i, *f, args, operand),
                        op => {
                            let mut any = false;
                            super::for_each_operand(op, |v| any |= operand(v));
                            any
                        }
                    };
                    if v {
                        var[i as usize] = true;
                        changed = true;
                    }
                }
                let Some(Term::CondBr(c, t, f)) = self.blocks[b].term else {
                    continue;
                };
                if t == f || done[b] || !varies(&var, &left, b, c) {
                    continue;
                }
                done[b] = true;
                changed = true;
                // Where the two ways go before they meet (the branch again is the next
                // iteration's branch, not this one's), and the loops around the branch whose
                // header a way comes back to first: those lanes go on in the next iteration
                // while the others are still in this one, and may leave the loop in another.
                let stop = ipdom[b];
                let mut reach = vec![0u8; n];
                let mut around: Vec<usize> = Vec::new();
                for s in [t, f] {
                    let mut seen = vec![false; n];
                    let mut work = vec![s];
                    while let Some(x) = work.pop() {
                        if x != stop
                            && let Some(&l) = by_header.get(&x)
                            && loops[l][b]
                            && !around.contains(&l)
                        {
                            around.push(l);
                        }
                        if x == b || seen[x] {
                            continue;
                        }
                        seen[x] = true;
                        reach[x] += 1;
                        if x != stop {
                            work.extend(successors(self.blocks[x].term).iter().copied());
                        }
                    }
                }
                for x in 0..n {
                    if reach[x] > 1 {
                        join[x] = true;
                    }
                }
                // (a loop is left apart where a way leaves it, at once or behind a uniform
                // branch only some lanes take, or comes back to its header)
                for &l in &loops_of[b] {
                    if left[l]
                        || !around.contains(&l) && !(0..n).any(|x| reach[x] > 0 && !loops[l][x])
                    {
                        continue;
                    }
                    left[l] = true;
                    for x in (0..n).filter(|&x| loops[l][x]) {
                        for &s in successors(self.blocks[x].term).iter() {
                            if !loops[l][s] {
                                join[s] = true;
                            }
                        }
                    }
                }
            }
        }
        var
    }

    /// `LARP_UNIFORM_LOADS`: each 32-bit element (`f32` or `i32`) a read of [`FIRST_LANE`]
    /// gives at a uniform place ([`Self::varying`]) goes through `WaveReadLaneFirst` right
    /// after it is taken from the read, and everything that read it reads the first lane's.
    /// The number of first-lane reads made.
    pub(crate) fn first_lane_loads(&mut self) -> usize {
        let var = self.varying();
        let (f32t, i32t) = (self.float(), self.int(32));
        let (rpo, _, _) = self.analyze();
        let read = |m: &Module, v: V| -> bool {
            let V::Inst(c) = v else { return false };
            let Op::Call(f, _) = &m.insts[c as usize].op else {
                return false;
            };
            let name = &m.funcs[*f as usize].name;
            !var[c as usize] && FIRST_LANE.iter().any(|r| name.starts_with(r))
        };
        let mut made: Vec<(usize, u32)> = Vec::new();
        for &b in &rpo {
            for &i in &self.blocks[b].body {
                let Op::Extract(agg, _) = self.insts[i as usize].op else {
                    continue;
                };
                let ty = self.insts[i as usize].ty;
                if (ty == f32t || ty == i32t) && read(self, agg) {
                    made.push((b, i));
                }
            }
        }
        if made.is_empty() {
            return 0;
        }
        let code = self.i32(WAVE_READ_FIRST);
        let mut repl: HashMap<u32, V> = HashMap::new();
        let mut blocks: Vec<usize> = Vec::new();
        for &(b, i) in &made {
            let ty = self.insts[i as usize].ty;
            let name = if ty == f32t {
                "waveReadLaneFirst.f32"
            } else {
                "waveReadLaneFirst.i32"
            };
            let f = self.dx_func(name, Attr::NoUnwind, ty, &[ty]);
            let r = self.insts.len() as u32;
            self.insts.push(super::Inst {
                ty,
                op: Op::Call(f, vec![code, V::Inst(i)]),
            });
            repl.insert(i, V::Inst(r));
            blocks.push(b);
        }
        // (each right after its element)
        blocks.dedup();
        for b in blocks {
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut out = Vec::with_capacity(body.len());
            for i in body {
                out.push(i);
                if let Some(&V::Inst(r)) = repl.get(&i) {
                    out.push(r);
                }
            }
            self.blocks[b].body = out;
        }
        // (every reader but the first-lane reads themselves, the last instructions made)
        let fresh = self.insts.len() - made.len();
        for inst in &mut self.insts[..fresh] {
            map_operands(&mut inst.op, |v| {
                if let V::Inst(x) = *v
                    && let Some(&r) = repl.get(&x)
                {
                    *v = r;
                }
            });
        }
        for blk in &mut self.blocks {
            if let Some(Term::CondBr(V::Inst(x), t, f)) = blk.term
                && let Some(&r) = repl.get(&x)
            {
                blk.term = Some(Term::CondBr(r, t, f));
            }
        }
        made.len()
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Attr, Module, Op, Term, V, pred};

    /// A compute module's pieces: `main`, a buffer read, the thread's index in its group and
    /// a call that uses two values.
    struct Parts {
        load: V,
        tid: V,
        sink: V,
        /// A read that is not one of [`super::READS`] (an implicit-derivative sample's kind).
        other_read: V,
        /// A call with an effect that gives a value (a ray query's handle's kind).
        effectful: V,
    }

    fn parts(m: &mut Module) -> Parts {
        let (i32t, f32t, void) = (m.int(32), m.float(), m.void());
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        let ret = m.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let load_ty = m.func_ty(ret, vec![i32t, i32t, i32t]);
        m.ptr(load_ty);
        let load = m.function("dx.op.bufferLoad.f32", load_ty, Some(Attr::ReadOnly), false);
        let tid_ty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(tid_ty);
        let tid = m.function(
            "dx.op.threadIdInGroup.i32",
            tid_ty,
            Some(Attr::ReadNone),
            false,
        );
        let sink_ty = m.func_ty(void, vec![i32t, f32t, f32t]);
        m.ptr(sink_ty);
        let sink = m.function("dx.op.sink", sink_ty, Some(Attr::NoUnwind), false);
        let other_read = m.function("dx.op.sample.f32", load_ty, Some(Attr::ReadOnly), false);
        let effectful_ty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(effectful_ty);
        let effectful = m.function("dx.op.allocateRayQuery", effectful_ty, Some(Attr::NoUnwind), false);
        Parts {
            load,
            tid,
            sink,
            other_read,
            effectful,
        }
    }

    /// Whether instruction `v` may differ between lanes ([`Module::varying`]).
    fn varies(m: &Module, v: V) -> bool {
        let V::Inst(i) = v else { return false };
        m.varying()[i as usize]
    }

    /// The function call `v` (an instruction) makes, by name.
    fn callee(m: &Module, v: V) -> Option<&str> {
        let V::Inst(i) = v else { return None };
        let Op::Call(f, _) = &m.insts[i as usize].op else {
            return None;
        };
        Some(&m.funcs[*f as usize].name)
    }

    /// The arguments of call `v`.
    fn args(m: &Module, v: V) -> Vec<V> {
        let V::Inst(i) = v else { panic!() };
        let Op::Call(_, a) = &m.insts[i as usize].op else {
            panic!()
        };
        a.clone()
    }

    #[test]
    fn a_load_at_a_uniform_index_is_read_from_the_first_lane_and_a_per_lane_one_is_not() {
        let mut m = Module::default();
        let p = parts(&mut m);
        let b = m.new_block();
        let (k68, k95, k0, k5, k1) = (m.i32(68), m.i32(95), m.i32(0), m.i32(5), m.i32(1));
        let lane = m.call(b, p.tid, vec![k95, k0]);
        let at_five = m.call(b, p.load, vec![k68, k1, k5]);
        let uniform = m.extract(b, at_five, 0);
        let at_lane = m.call(b, p.load, vec![k68, k1, lane]);
        let per_lane = m.extract(b, at_lane, 0);
        let s = m.call(b, p.sink, vec![k0, uniform, per_lane]);
        m.terminate(b, Term::Ret);
        assert_eq!(m.first_lane_loads(), 1);
        let a = args(&m, s);
        assert_eq!(callee(&m, a[1]), Some("dx.op.waveReadLaneFirst.f32"));
        assert_eq!(args(&m, a[1])[1], uniform);
        assert_eq!(a[2], per_lane, "a per-lane read stays as it is");
        let _ = m.write();
    }

    #[test]
    fn a_join_of_a_per_lane_branch_is_per_lane() {
        let mut m = Module::default();
        let p = parts(&mut m);
        let i32t = m.int(32);
        let (b0, t, j) = (m.new_block(), m.new_block(), m.new_block());
        let (k95, k0, k7) = (m.i32(95), m.i32(0), m.i32(7));
        let lane = m.call(b0, p.tid, vec![k95, k0]);
        let c = m.cmp(b0, pred::EQ, lane, k0);
        m.terminate(b0, Term::CondBr(c, t, j));
        m.terminate(t, Term::Br(j));
        let phi = m.phi(j, i32t);
        m.set_phi(phi, vec![(k7, t), (k0, b0)]);
        m.terminate(j, Term::Ret);
        let var = m.varying();
        let V::Inst(phi) = phi else { unreachable!() };
        assert!(
            var[phi as usize],
            "two constants joined after a per-lane branch differ by lane"
        );
    }

    /// How the loop of [`loop_read`] runs.
    #[derive(Clone, Copy)]
    enum Shape {
        /// Every lane runs the exit test in `side` each iteration.
        Together,
        /// A per-lane branch in the header sends some lanes straight to the latch, past this
        /// iteration's exit test (a `continue`).
        Continue,
        /// A per-lane branch in the header sends some lanes out of the loop (a `break`).
        Break,
    }

    /// A counted loop `h -> side -> latch -> h` whose exit test in `side` is uniform, shaped by
    /// `shape`. In the header a read at a constant place (of a buffer the loop may store to:
    /// another value each iteration), after the loop a read at the place the first one gave.
    /// Whether each went through the first lane.
    fn loop_read(shape: Shape) -> (bool, bool) {
        let mut m = Module::default();
        let p = parts(&mut m);
        let i32t = m.int(32);
        let (pre, h, side, latch, exit) = (
            m.new_block(),
            m.new_block(),
            m.new_block(),
            m.new_block(),
            m.new_block(),
        );
        let (k68, k95, k0, k1, k3, k5) =
            (m.i32(68), m.i32(95), m.i32(0), m.i32(1), m.i32(3), m.i32(5));
        let lane = m.call(pre, p.tid, vec![k95, k0]);
        m.terminate(pre, Term::Br(h));
        let count = m.phi(h, i32t);
        let r = m.call(h, p.load, vec![k68, k1, k5]);
        let inside = m.extract(h, r, 0);
        let place = m.extract(h, r, 4);
        let mine = m.cmp(h, pred::EQ, lane, count);
        m.terminate(
            h,
            match shape {
                Shape::Together => Term::Br(side),
                Shape::Continue => Term::CondBr(mine, latch, side),
                Shape::Break => Term::CondBr(mine, exit, side),
            },
        );
        // (uniform: the same in every lane that gets here in an iteration)
        let done = m.cmp(side, pred::IUGE, count, k3);
        m.terminate(side, Term::CondBr(done, exit, latch));
        let next = m.bin(latch, super::super::Bin::Add, count, k1);
        m.terminate(latch, Term::Br(h));
        m.set_phi(count, vec![(k0, pre), (next, latch)]);
        let after = m.call(exit, p.load, vec![k68, k1, place]);
        let after = m.extract(exit, after, 0);
        let s = m.call(exit, p.sink, vec![k0, inside, after]);
        m.terminate(exit, Term::Ret);
        m.first_lane_loads();
        let a = args(&m, s);
        let first = |v: V| callee(&m, v) == Some("dx.op.waveReadLaneFirst.f32");
        let _ = m.write();
        (first(a[1]), first(a[2]))
    }

    #[test]
    fn a_read_after_a_loop_all_lanes_leave_together_is_uniform() {
        assert_eq!(loop_read(Shape::Together), (true, true));
    }

    #[test]
    fn a_read_after_a_loop_lanes_leave_apart_is_per_lane() {
        // (inside the loop the lanes still in it run the iteration together; after it, a
        // lane that left in the fourth iteration and one that left in the fifth hold what
        // their own last iteration read)
        assert_eq!(
            loop_read(Shape::Continue),
            (true, false),
            "a continue past the exit test"
        );
        assert_eq!(loop_read(Shape::Break), (true, false), "a break");
    }

    #[test]
    fn a_read_of_group_memory_is_per_lane() {
        let mut m = Module::default();
        let p = parts(&mut m);
        let i32t = m.int(32);
        let arr = m.array(64, i32t);
        let lds = m.global("lds", arr, 3);
        let b = m.new_block();
        let (k68, k95, k0, k1) = (m.i32(68), m.i32(95), m.i32(0), m.i32(1));
        let lane = m.call(b, p.tid, vec![k95, k0]);
        let slot = m.element(b, lds, k0);
        m.store(b, slot, lane);
        let index = m.load(b, slot);
        let r = m.call(b, p.load, vec![k68, k1, index]);
        let x = m.extract(b, r, 0);
        let s = m.call(b, p.sink, vec![k0, x, x]);
        m.terminate(b, Term::Ret);
        assert_eq!(
            m.first_lane_loads(),
            0,
            "each lane may read another lane's store"
        );
        assert_eq!(args(&m, s)[1], x);
    }

    #[test]
    fn calls_with_an_effect_and_reads_not_listed_are_per_lane_whatever_their_operands() {
        let mut m = Module::default();
        let p = parts(&mut m);
        let b = m.new_block();
        let (k68, k0, k1, k5, k178) = (m.i32(68), m.i32(0), m.i32(1), m.i32(5), m.i32(178));
        // (every operand a constant: only the call's kind can make it vary)
        let query = m.call(b, p.effectful, vec![k178, k0]);
        let sampled = m.call(b, p.other_read, vec![k68, k1, k5]);
        let sampled = m.extract(b, sampled, 0);
        let listed = m.call(b, p.load, vec![k68, k1, k5]);
        let listed = m.extract(b, listed, 0);
        // a listed read at a place an effectful call gave varies with it
        let at_query = m.call(b, p.load, vec![k68, k1, query]);
        let at_query = m.extract(b, at_query, 0);
        m.call(b, p.sink, vec![k0, sampled, at_query]);
        m.call(b, p.sink, vec![k0, listed, listed]);
        m.terminate(b, Term::Ret);
        assert!(varies(&m, query), "a ray query's handle, so its state");
        assert!(varies(&m, sampled), "a read that is not listed");
        assert!(varies(&m, at_query));
        assert!(!varies(&m, listed));
        assert_eq!(m.first_lane_loads(), 1, "only the listed read at a constant place");
    }

    #[test]
    fn a_global_the_program_stores_to_is_per_lane_and_a_constant_table_is_not() {
        let mut m = Module::default();
        let p = parts(&mut m);
        let b = m.new_block();
        let (k68, k95, k0, k1) = (m.i32(68), m.i32(95), m.i32(0), m.i32(1));
        // `LARP_LOOP_EXIT`'s flag's kind: an initialised global each lane stores its own value to
        let own = m.constant_global("loop_stuck", k0);
        let table = m.constant_global("code", k1);
        let lane = m.call(b, p.tid, vec![k95, k0]);
        let stopped = m.cmp(b, pred::EQ, lane, k1);
        let set = m.select(b, stopped, k1, k0);
        m.store(b, own, set);
        let flag = m.load(b, own);
        let entry = m.load(b, table);
        let at_flag = m.call(b, p.load, vec![k68, k1, flag]);
        let at_flag = m.extract(b, at_flag, 0);
        let at_entry = m.call(b, p.load, vec![k68, k1, entry]);
        let at_entry = m.extract(b, at_entry, 0);
        let s = m.call(b, p.sink, vec![k0, at_flag, at_entry]);
        m.terminate(b, Term::Ret);
        assert!(varies(&m, flag), "a lane's own variable");
        assert!(!varies(&m, entry), "a table nothing stores to");
        assert_eq!(m.first_lane_loads(), 1);
        let a = args(&m, s);
        assert_eq!(a[1], at_flag, "a read at the flag stays per lane");
        assert_eq!(callee(&m, a[2]), Some("dx.op.waveReadLaneFirst.f32"));
    }

    #[test]
    fn a_join_of_one_value_stays_uniform_and_what_a_per_lane_join_feeds_is_per_lane() {
        let mut m = Module::default();
        let p = parts(&mut m);
        let i32t = m.int(32);
        let (b0, t, j) = (m.new_block(), m.new_block(), m.new_block());
        let (k68, k95, k0, k1, k7) = (m.i32(68), m.i32(95), m.i32(0), m.i32(1), m.i32(7));
        let lane = m.call(b0, p.tid, vec![k95, k0]);
        let c = m.cmp(b0, pred::EQ, lane, k0);
        m.terminate(b0, Term::CondBr(c, t, j));
        m.terminate(t, Term::Br(j));
        let same = m.phi(j, i32t);
        m.set_phi(same, vec![(k7, t), (k7, b0)]);
        let apart = m.phi(j, i32t);
        m.set_phi(apart, vec![(k7, t), (k1, b0)]);
        let at_same = m.call(j, p.load, vec![k68, k1, same]);
        let at_same = m.extract(j, at_same, 0);
        let at_apart = m.call(j, p.load, vec![k68, k1, apart]);
        let at_apart = m.extract(j, at_apart, 0);
        m.call(j, p.sink, vec![k0, at_same, at_apart]);
        m.terminate(j, Term::Ret);
        assert!(!varies(&m, same), "every way in gives the same value");
        assert!(varies(&m, apart));
        assert!(varies(&m, at_apart), "a read at a per-lane join's value");
        assert_eq!(m.first_lane_loads(), 1);
    }

    /// A counted loop `h -> body -> latch -> h` (exit test in `latch`, uniform) with a per-lane
    /// `if` in `body` whose two sides meet again in `latch`: no lane leaves or skips anything.
    #[test]
    fn a_per_lane_branch_that_meets_again_inside_the_loop_does_not_part_its_lanes() {
        let mut m = Module::default();
        let p = parts(&mut m);
        let i32t = m.int(32);
        let (pre, h, side, latch, exit) =
            (m.new_block(), m.new_block(), m.new_block(), m.new_block(), m.new_block());
        let (k68, k95, k0, k1, k3) = (m.i32(68), m.i32(95), m.i32(0), m.i32(1), m.i32(3));
        let lane = m.call(pre, p.tid, vec![k95, k0]);
        m.terminate(pre, Term::Br(h));
        let count = m.phi(h, i32t);
        let mine = m.cmp(h, pred::EQ, lane, count);
        m.terminate(h, Term::CondBr(mine, side, latch));
        m.terminate(side, Term::Br(latch));
        let next = m.bin(latch, super::super::Bin::Add, count, k1);
        let done = m.cmp(latch, pred::IUGE, next, k3);
        m.terminate(latch, Term::CondBr(done, exit, h));
        m.set_phi(count, vec![(k0, pre), (next, latch)]);
        let r = m.call(exit, p.load, vec![k68, k1, next]);
        let after = m.extract(exit, r, 0);
        m.call(exit, p.sink, vec![k0, after, after]);
        m.terminate(exit, Term::Ret);
        assert!(!varies(&m, count));
        assert!(!varies(&m, next), "every lane leaves in the same iteration");
        assert_eq!(m.first_lane_loads(), 1);
    }

    /// The loop of [`loop_read`] with a `continue` or `break`: the count the lanes leave with
    /// is their own after the loop (one skipped an iteration's exit test, or left early), and
    /// so is everything made from it, inside the loop it is not.
    #[test]
    fn a_count_lanes_leave_a_loop_with_apart_is_per_lane_after_it() {
        for shape in [Shape::Continue, Shape::Break] {
            let mut m = Module::default();
            let p = parts(&mut m);
            let i32t = m.int(32);
            let (pre, h, side, latch, exit) =
                (m.new_block(), m.new_block(), m.new_block(), m.new_block(), m.new_block());
            let (k68, k95, k0, k1, k3) = (m.i32(68), m.i32(95), m.i32(0), m.i32(1), m.i32(3));
            let lane = m.call(pre, p.tid, vec![k95, k0]);
            m.terminate(pre, Term::Br(h));
            let count = m.phi(h, i32t);
            let mine = m.cmp(h, pred::EQ, lane, count);
            m.terminate(
                h,
                match shape {
                    Shape::Continue => Term::CondBr(mine, latch, side),
                    _ => Term::CondBr(mine, exit, side),
                },
            );
            let done = m.cmp(side, pred::IUGE, count, k3);
            m.terminate(side, Term::CondBr(done, exit, latch));
            let next = m.bin(latch, super::super::Bin::Add, count, k1);
            m.terminate(latch, Term::Br(h));
            m.set_phi(count, vec![(k0, pre), (next, latch)]);
            let twice = m.bin(exit, super::super::Bin::Add, count, count);
            let r = m.call(exit, p.load, vec![k68, k1, twice]);
            let after = m.extract(exit, r, 0);
            let inside = m.bin(h, super::super::Bin::Add, count, k1);
            m.call(exit, p.sink, vec![k0, after, after]);
            m.terminate(exit, Term::Ret);
            assert!(!varies(&m, count), "inside the loop the lanes still in it run together");
            assert!(!varies(&m, inside));
            assert!(varies(&m, twice), "made after the loop from its count");
            assert!(varies(&m, after));
            assert_eq!(m.first_lane_loads(), 0);
        }
    }

    #[test]
    fn a_loop_entered_in_two_places_leaves_everything_per_lane() {
        let mut m = Module::default();
        let p = parts(&mut m);
        let (b0, x, y) = (m.new_block(), m.new_block(), m.new_block());
        let (k68, k0, k1) = (m.i32(68), m.i32(0), m.i32(1));
        let r = m.call(b0, p.load, vec![k68, k1, k0]);
        let _ = m.extract(b0, r, 0);
        let c = m.cmp(b0, pred::EQ, k0, k1);
        m.terminate(b0, Term::CondBr(c, x, y));
        m.terminate(x, Term::CondBr(c, y, x));
        m.terminate(y, Term::CondBr(c, x, y));
        assert!(m.varying().iter().all(|&v| v));
        assert_eq!(m.first_lane_loads(), 0);
    }
}
