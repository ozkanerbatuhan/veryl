//! What compiled code is made with and calls back into: the ways from
//! statements to machine code, and the pieces a simulation runs it by.

use crate::backend::code_memory::{place, publish};
use crate::backend::lir::{self, Step};
use crate::backend::native::runs::Runs;
use crate::backend::native::{self, Abi, Code};
use crate::ir::{Config, ProtoStatement, VarOffset};

pub use crate::FuncPtr;

/// Refusal point for a chunk's explicit stack slots — an eighth of the
/// simulation thread's stack, leaving room for the frame and its callees.
const MAX_CHUNK_FRAME_BYTES: u64 = (crate::IR_WALK_STACK_BYTES / 8) as u64;

/// The dirty words, and the bits in them, of the cells reading a range.
pub type Readers = Vec<(u32, u64)>;

/// What a dataflow cell watches: the comb ranges other cells read, and the
/// dirty bits to set when any of them changed.
pub struct CellWatch<'a> {
    pub boundary: &'a [(u32, u32)],
    pub consumers: &'a [(u32, u64)],
    /// Mark the consumers on every run, without comparing.
    pub always: bool,
    /// Per boundary range, its readers, and the byte offset from the dirty
    /// words of the range shadows: each range is compared with the value it
    /// had at this cell's last run and marks only its own readers.
    pub shadow: Option<(&'a [Readers], u32)>,
    /// Dirty bits a `word_cell` sets on every run.
    pub on_run: &'a [(u32, u64)],
    /// The cell's own dirty word, whose marks it returns instead of storing.
    pub own: u32,
}

/// Above this many bytes, a cell's boundary marks its readers whenever
/// it runs instead of comparing.
pub(crate) const MARK_COMPARE_MAX_BYTES: u32 = 64;

/// Every plane of the comb ranges `locals`.
fn dead_ranges(locals: &[(isize, usize)], four: bool) -> Vec<lir::Loc> {
    let planes = |&(o, nb): &(isize, usize)| {
        (0..1 + four as usize).map(move |k| lir::Loc {
            ff: false,
            off: (o as usize + k * nb) as u32,
            nb: nb as u32,
        })
    };
    locals.iter().flat_map(planes).collect()
}

/// A cell compiled through the low-level IR, which `may_log` FF writes, laid
/// out by `runs`.
pub fn word_cell(
    config: &Config,
    proto: &[ProtoStatement],
    watch: &CellWatch,
    locals: &[(isize, usize)],
    may_log: bool,
    runs: Runs,
) -> Option<Code> {
    if !lir::enabled() || proto_contains_compiled_block(proto) {
        return None;
    }
    let four = config.use_4state;
    let dead = dead_ranges(locals, four);
    let declined = |what: &str, why: &str| {
        if lir::diag() {
            eprintln!("[lir] {what} decline {why}");
        }
    };
    let body = match lir::convert(proto, four) {
        Ok(mut f) => {
            f.finish(&dead);
            if !may_log && !lir::logs_nothing(std::slice::from_ref(&f)) {
                declined("cell", "logs");
                return None;
            }
            lir::Body::Merged(Box::new(f))
        }
        Err(why) => {
            declined("merged", why);
            let parts = lir::convert_code(proto, &dead, four).and_then(|p| {
                let quiet = lir::logs_nothing(&p);
                quiet.then_some(p).ok_or("logs")
            });
            lir::Body::Code(parts.map_err(|why| declined("cell", why)).ok()?)
        }
    };
    compile_words(lir::cell(&body, watch, watch.own), Abi::Cell, runs)
}

/// A cell calling one class of a template instance.
pub fn class_cell(call: lir::ClassCall, watch: &CellWatch) -> Option<Code> {
    if !lir::enabled() {
        return None;
    }
    let words = lir::cell(&lir::Body::Class(call), watch, watch.own);
    compile_words(words, Abi::Cell, Runs::Unknown)
}

/// An event compiled through the low-level IR as one function, `gates` the
/// ranges of statements each gate covers, with its number. One that is `movable` finds its
/// registers in the log the distance in its fourth argument away. In place
/// of the statement at each index in `calls`, it calls a shared body for one
/// of its instances.
pub fn word_event(
    proto: &[ProtoStatement],
    gates: &[(usize, usize, u32)],
    calls: &[(usize, u32, u32)],
    marks: Option<crate::ir::opt::dataflow::StoreMarks>,
    four: bool,
    movable: bool,
    runs: Runs,
) -> Option<Code> {
    let mut cuts: Vec<usize> = gates.iter().flat_map(|g| [g.0, g.1]).collect();
    cuts.extend([0, proto.len()]);
    cuts.extend(calls.iter().flat_map(|c| [c.0, c.0 + 1]));
    cuts.sort_unstable();
    cuts.dedup();
    let mut steps = Vec::new();
    let mut open: Vec<usize> = Vec::new();
    for w in cuts.windows(2) {
        let (lo, hi) = (w[0], w[1]);
        for g in gates.iter().filter(|g| g.0 == lo) {
            steps.push(Step::Open(g.2));
            open.push(g.1);
        }
        let call = calls.binary_search_by_key(&lo, |c| c.0);
        let parts = match call {
            Ok(k) => {
                steps.push(Step::Call(calls[k].1, calls[k].2));
                Ok(Vec::new())
            }
            Err(_) => lir::convert_event(&proto[lo..hi], four, !movable),
        };
        match parts {
            Ok(parts) => steps.extend(parts.into_iter().map(|f| Step::Code(Box::new(f)))),
            Err(why) => {
                if lir::diag() {
                    eprintln!("[lir] event decline {why}");
                }
                return None;
            }
        }
        while open.last() == Some(&hi) {
            open.pop();
            steps.push(Step::Close);
        }
    }
    compile_words(lir::event(&steps, marks, movable)?, Abi::Outer, runs)
}

/// An event's statements in one template, as a function for all instances in
/// `of`; it finds its inputs at `input_at`.
pub fn word_shared_event(
    proto: &[ProtoStatement],
    of: &lir::Shared,
    marks: Option<crate::ir::opt::dataflow::StoreMarks>,
    four: bool,
) -> Option<Code> {
    let parts = lir::convert_event(proto, four, true);
    let parts = parts.map_err(|why| {
        if lir::diag() {
            eprintln!("[lir] shared event decline {why}");
        }
    });
    let words = lir::shared_event(&parts.ok()?, of, marks)?;
    compile_words(words, Abi::Outer, Runs::Unknown)
}

fn compile_words(words: native::wir::Func, abi: native::Abi, runs: Runs) -> Option<Code> {
    let frame: u64 = words.slots.iter().map(|s| s.0 as u64).sum();
    if frame > MAX_CHUNK_FRAME_BYTES {
        return None;
    }
    let text = std::env::var_os("VERYL_DIAG_CODE_DIR").map(|_| words.to_string());
    let made_up = crate::ir::opt::regroup::made_up();
    let made_up = made_up.map(|seed| native::runs::made_up(&words, seed));
    let runs = match (runs, &made_up) {
        (Runs::Unknown, Some(n)) => Runs::Known(n),
        _ => runs,
    };
    let code = native::generate(words, abi, runs)?;
    Some(Code { text, ..code })
}

/// Makes `code`, compiled from `proto`, executable; `given` are the addresses
/// of the bodies it calls.
pub fn place_words(
    code: &Code,
    given: &[u64],
    proto: &[ProtoStatement],
) -> Option<(FuncPtr, Option<memmap2::Mmap>)> {
    let (at, keep) = place(code, given)?;
    emit_jit_perfmap(at, code.bytes.len(), proto);
    if let (Ok(dir), Some(text)) = (std::env::var("VERYL_DIAG_CODE_DIR"), &code.text) {
        let _ = std::fs::write(format!("{dir}/{:x}.bin", at as usize), &code.bytes);
        let _ = std::fs::write(format!("{dir}/{:x}.wir", at as usize), text);
    }
    Some((
        // SAFETY: the code is a complete function of this signature.
        unsafe { std::mem::transmute::<*const u8, FuncPtr>(at) },
        keep,
    ))
}

/// The loads covering the watched byte ranges, each with the mask of its
/// watched bytes.  Ranges a few bytes apart share loads: the bytes between
/// them are masked off, so a change there marks nothing.
pub(crate) fn watch_pieces(boundary: &[(u32, u32)]) -> Vec<(u32, u32, u64)> {
    let mut r: Vec<(u32, u32)> = boundary.to_vec();
    r.sort_unstable();
    let mut spans: Vec<(u32, u32)> = Vec::new();
    for (a, b) in r {
        match spans.last_mut() {
            Some(l) if a <= l.1 + 8 => l.1 = l.1.max(b),
            _ => spans.push((a, b)),
        }
    }
    let inside = |x: u32| boundary.iter().any(|&(a, b)| a <= x && x < b);
    let mut out = Vec::new();
    for (a, b) in spans {
        for (o, nb) in load_pieces(a, b) {
            let mut m = 0u64;
            for k in 0..nb {
                if inside(o + k) {
                    m |= 0xffu64 << (8 * k);
                }
            }
            let full = if nb == 8 {
                u64::MAX
            } else {
                (1u64 << (8 * nb)) - 1
            };
            out.push((o, nb, if m == full { u64::MAX } else { m }));
        }
    }
    out
}

/// The loads covering `[a, b)`, widest first: where each is, and its bytes.
pub(crate) fn load_pieces(a: u32, b: u32) -> Vec<(u32, u32)> {
    let mut out = Vec::new();
    let mut o = a;
    while o < b {
        let nb = 1 << (b - o).min(8).ilog2();
        out.push((o, nb));
        o += nb;
    }
    out
}

pub(crate) fn proto_contains_compiled_block(stmts: &[ProtoStatement]) -> bool {
    stmts.iter().any(|s| match s {
        ProtoStatement::CompiledBlock(_) => true,
        ProtoStatement::SequentialBlock(body) => proto_contains_compiled_block(body),
        ProtoStatement::If(if_stmt) => {
            proto_contains_compiled_block(&if_stmt.true_side)
                || proto_contains_compiled_block(&if_stmt.false_side)
        }
        ProtoStatement::Case(case_stmt) => {
            case_stmt
                .arms
                .iter()
                .any(|arm| proto_contains_compiled_block(&arm.body))
                || proto_contains_compiled_block(&case_stmt.default)
        }
        ProtoStatement::For(for_stmt) => proto_contains_compiled_block(&for_stmt.body),
        _ => false,
    })
}

/// (statement count incl. nested, max destination bit-width) for a chunk, used to
/// label its `perf` map entry so hot wide chunks stand out by shape.
fn chunk_shape(stmts: &[ProtoStatement]) -> (usize, usize) {
    let mut count = 0;
    let mut max_w = 0;
    for s in stmts {
        count += 1;
        match s {
            ProtoStatement::Assign(a) => max_w = max_w.max(a.dst_width),
            ProtoStatement::AssignDynamic(a) => max_w = max_w.max(a.dst_width),
            ProtoStatement::If(x) => {
                let (tc, tw) = chunk_shape(&x.true_side);
                let (fc, fw) = chunk_shape(&x.false_side);
                count += tc + fc;
                max_w = max_w.max(tw).max(fw);
            }
            ProtoStatement::For(x) => {
                let (bc, bw) = chunk_shape(&x.body);
                count += bc;
                max_w = max_w.max(bw);
            }
            ProtoStatement::SequentialBlock(b) => {
                let (bc, bw) = chunk_shape(b);
                count += bc;
                max_w = max_w.max(bw);
            }
            _ => {}
        }
    }
    (count, max_w)
}

/// Anchor for the perf-map name: the chunk's first assignment destination, or
/// None for a chunk whose statements carry no plain destination.
fn first_dst(stmts: &[ProtoStatement]) -> Option<VarOffset> {
    for s in stmts {
        let d = match s {
            ProtoStatement::Assign(a) => Some(a.dst),
            ProtoStatement::AssignDynamic(a) => Some(a.dst_base),
            ProtoStatement::If(x) => first_dst(&x.true_side).or_else(|| first_dst(&x.false_side)),
            ProtoStatement::Case(c) => c
                .arms
                .iter()
                .find_map(|arm| first_dst(&arm.body))
                .or_else(|| first_dst(&c.default)),
            ProtoStatement::For(f) => first_dst(&f.body),
            ProtoStatement::SequentialBlock(b) => first_dst(b),
            _ => None,
        };
        if d.is_some() {
            return d;
        }
    }
    None
}

thread_local! {
    /// A whole-event function being compiled, named in the perf map.
    pub static PERFMAP_TAG: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
    /// The dataflow cell being compiled, named in the perf map.
    pub static PERFMAP_CELL: std::cell::Cell<Option<(usize, usize)>> = const { std::cell::Cell::new(None) };
}

/// Append a `/tmp/perf-<pid>.map` entry so `perf` can symbolize this JIT'd chunk
/// (which otherwise samples as an anonymous-mmap address). Gated by
/// `VERYL_JIT_PERFMAP=1`. The destination offset in the name joins to a
/// `VERYL_DUMP_VARMAP` line, which attributes the samples to a module; the
/// serial keeps identically shaped chunks from sharing one symbol.
/// Best-effort — a failed diagnostic write never aborts a compile.
fn emit_jit_perfmap(addr: *const u8, size: usize, proto: &[ProtoStatement]) {
    use std::sync::atomic::{AtomicUsize, Ordering};
    if !perfmap_enabled() {
        return;
    }
    static SERIAL: AtomicUsize = AtomicUsize::new(0);
    let serial = SERIAL.fetch_add(1, Ordering::Relaxed);
    let (count, max_w) = chunk_shape(proto);
    let anchor = match first_dst(proto) {
        Some(VarOffset::Ff(o)) => format!("_ff{o:x}"),
        Some(VarOffset::Comb(o)) => format!("_cb{o:x}"),
        None => String::new(),
    };
    let anchor = match PERFMAP_CELL.with(|c| c.get()) {
        Some((k, n)) => format!("{anchor}_k{k}of{n}"),
        None => match PERFMAP_TAG.with(|t| t.borrow().clone()) {
            Some(t) => format!("{anchor}_{t}"),
            None => anchor,
        },
    };
    let name = format!("veryl_jit_c{serial}_{count}s_w{max_w}{anchor}");
    emit_perfmap_named(addr, size, &name);
}

fn perfmap_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("VERYL_JIT_PERFMAP").as_deref() == Ok("1"))
}

fn emit_perfmap_named(addr: *const u8, size: usize, name: &str) {
    if !perfmap_enabled() {
        return;
    }
    let line = format!("{:x} {size:x} {name}\n", addr as usize);
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(format!("/tmp/perf-{}.map", std::process::id()))
    {
        use std::io::Write;
        let _ = f.write_all(line.as_bytes());
    }
}

/// Where event code marks when no dataflow settle runs, written and never
/// read: its address and words.
static DIRTY_SINK: std::sync::Mutex<(usize, usize)> = std::sync::Mutex::new((0, 0));

/// Has the sink hold a dirty buffer of `words`. Code placed before keeps the
/// smaller one it was compiled for.
pub(crate) fn hold_dirty_sink(words: usize) {
    let mut sink = DIRTY_SINK.lock().unwrap();
    if sink.1 < words {
        let at = Box::leak(vec![0u64; words].into_boxed_slice()).as_mut_ptr();
        *sink = (at as usize, words);
    }
}

pub(crate) fn dirty_sink() -> *mut u64 {
    DIRTY_SINK.lock().unwrap().0 as *mut u64
}

pub(crate) fn dirty_sink_words() -> usize {
    DIRTY_SINK.lock().unwrap().1
}

/// Runs one compiled cell, returning the marks of its own dirty word.
///
/// # Safety
/// `f` is a compiled cell, the others its arguments.
// On its own it would save every register around each call.
#[inline(always)]
pub unsafe fn call_cell(
    f: FuncPtr,
    ff: *const u8,
    comb: *const u8,
    log: *mut u8,
    dirty: isize,
) -> u64 {
    type Caller = unsafe extern "system" fn(*const u8, *const u8, *mut u8, isize, FuncPtr) -> u64;
    static CALLER: std::sync::OnceLock<(Caller, Option<memmap2::Mmap>)> =
        std::sync::OnceLock::new();
    let (call, _) = CALLER.get_or_init(|| {
        let (p, keep) =
            publish(&native::cell::caller(native::host())).expect("no executable memory");
        // SAFETY: generated for this signature.
        (unsafe { std::mem::transmute::<*const u8, Caller>(p) }, keep)
    });
    // SAFETY: the caller's contract.
    unsafe { call(ff, comb, log, dirty, f) }
}

/// The settle loop over compiled cells: each dirty word is drained lowest
/// bit first, clearing the bit before the cell runs, and reread after each
/// call because a cell marks only later cells, possibly in the same word.
/// `table` holds one entry per cell and must outlive the returned code.
pub fn build_cell_dispatcher(table: &[FuncPtr]) -> Option<(FuncPtr, Option<memmap2::Mmap>)> {
    let bytes = native::cell::dispatcher(table, native::host())?;
    let (code, keepalive) = publish(&bytes)?;
    emit_perfmap_named(code, bytes.len(), "veryl_jit_dispatcher");
    Some((
        unsafe { std::mem::transmute::<*const u8, FuncPtr>(code) },
        keepalive,
    ))
}
