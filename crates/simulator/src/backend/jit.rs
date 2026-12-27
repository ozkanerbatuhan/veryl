//! The native backend: a chunk of statements, or a run of an event's, becomes
//! one function.

pub(crate) mod runtime;

use crate::backend::native::runs::{Counters, Runs};
use crate::backend::shared_events::SharedEvents;
use crate::backend::{ChunkArtifact, CompiledEvent, code_cache, lir};
use crate::ir::opt::dataflow::StoreMarks;
use crate::ir::opt::event_gate::EventGate;
use crate::ir::{ProtoHierEvents, ProtoStatement, ProtoStatementBlock};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// `stmts` as one function that can run at an offset from its FF storage.
pub fn compile_chunk(stmts: &[ProtoStatement], four: bool) -> Option<Arc<ChunkArtifact>> {
    let key = code_cache::key("chunk", stmts, four);
    let make = || runtime::word_event(stmts, &[], &[], None, four, true, Runs::Unknown);
    let code = code_cache::through(key, make)?;
    let (func, mmap) = runtime::place_words(&code, &[], stmts)?;
    Some(Arc::new(ChunkArtifact {
        func,
        // Arena-allocated code needs no keepalive (blocks are never
        // unmapped); only the fallback private mapping does.
        keepalive: mmap.map(|m| Box::new(m) as Box<dyn Send + Sync>),
        content_fp: None,
    }))
}

/// An event with its template nodes whole, the gates over that, and the
/// bodies for the nodes.
pub type EventNodes<'a> = (&'a [ProtoStatement], &'a [EventGate], &'a Arc<SharedEvents>);

/// An event as native code: one function where the backend takes every
/// statement, and otherwise one per run of those it takes, the others left to
/// the interpreter.  The functions mark the readers of what they change.  A
/// gate over statements of more than one piece is dropped.
pub fn compile_event(
    stmts: Vec<ProtoStatement>,
    gates: &[EventGate],
    marks: Option<&(StoreMarks, u128)>,
    nodes: Option<EventNodes>,
    four: bool,
) -> Vec<ProtoStatementBlock> {
    let takes = |s: &ProtoStatement| lir::may_convert(s, true);
    let whole = stmts.iter().all(takes);
    let nodes = nodes.filter(|_| whole);
    let shared = nodes.and_then(|(s, g, bodies)| WordEvent::with_calls(s, g, bodies, four));
    if let Some(code) = shared.and_then(|e| e.place(marks)) {
        return vec![ProtoStatementBlock::Event(code)];
    }
    let mut out = Vec::new();
    let mut at = 0;
    for run in stmts.chunk_by(|a, b| takes(a) == takes(b)) {
        if takes(&run[0]) {
            compile_run(run, at, gates, marks, four, &mut out);
        } else {
            interpret(run, &mut out);
        }
        at += run.len();
    }
    out
}

fn interpret(stmts: &[ProtoStatement], out: &mut Vec<ProtoStatementBlock>) {
    match out.last_mut() {
        Some(ProtoStatementBlock::Interpreted(v)) => v.extend_from_slice(stmts),
        _ => out.push(ProtoStatementBlock::Interpreted(stmts.to_vec())),
    }
}

/// Compiles the statements from the event's `at`th on, in halves where they
/// do not compile together.
fn compile_run(
    stmts: &[ProtoStatement],
    at: usize,
    gates: &[EventGate],
    marks: Option<&(StoreMarks, u128)>,
    four: bool,
    out: &mut Vec<ProtoStatementBlock>,
) {
    let end = at + stmts.len();
    let inside = gates.iter().filter(|g| at <= g.lo && g.hi <= end);
    let inside = inside.map(|g| EventGate {
        lo: g.lo - at,
        hi: g.hi - at,
        ..g.clone()
    });
    let event = WordEvent::laid_out(stmts, &inside.collect::<Vec<_>>(), four);
    if let Some(code) = event.place(marks) {
        out.push(ProtoStatementBlock::Event(code));
    } else if stmts.len() == 1 {
        interpret(stmts, out);
    } else {
        let (a, b) = stmts.split_at(stmts.len() / 2);
        compile_run(a, at, gates, marks, four, out);
        compile_run(b, at + a.len(), gates, marks, four, out);
    }
}

/// A function with what keeps it, and where it counts.
type Built = ((crate::FuncPtr, Option<memmap2::Mmap>), Option<Counters>);

/// What an event's function is compiled from.
struct WordEvent {
    /// The statements, a template node standing where `calls` has a call.
    stmts: Vec<ProtoStatement>,
    /// The gates' ranges and numbers, an outer one before those inside it.
    gates: Vec<(usize, usize, u32)>,
    calls: Vec<Call>,
    /// The bodies the calls are to.
    shared: Option<Arc<SharedEvents>>,
    four: bool,
}

fn ranges(gates: &[EventGate]) -> Vec<(usize, usize, u32)> {
    let gates = gates.iter().filter(|g| g.lo < g.hi);
    let mut out: Vec<_> = gates.map(|g| (g.lo, g.hi, g.id)).collect();
    out.sort_by_key(|g| (g.0, std::cmp::Reverse(g.1)));
    out
}

/// The statement at `at` as a call of `body` for its `instance`.
struct Call {
    at: usize,
    body: usize,
    instance: u32,
}

impl WordEvent {
    fn laid_out(stmts: &[ProtoStatement], gates: &[EventGate], four: bool) -> WordEvent {
        WordEvent {
            stmts: stmts.to_vec(),
            gates: ranges(gates),
            calls: Vec::new(),
            shared: None,
            four,
        }
    }

    /// `None` where no node has a body to call.
    fn with_calls(
        nodes: &[ProtoStatement],
        gates: &[EventGate],
        shared: &Arc<SharedEvents>,
        four: bool,
    ) -> Option<WordEvent> {
        let (mut stmts, mut gates) = (nodes.to_vec(), gates.to_vec());
        let keep = |h: &ProtoHierEvents| {
            let found = shared.find(h);
            found.is_some_and(|(body, _)| shared.func(body).is_some())
        };
        crate::ir::expand_gated_unless(&mut stmts, &mut gates, keep);
        let calls: Vec<Call> = stmts
            .iter()
            .enumerate()
            .filter_map(|(at, s)| match s {
                ProtoStatement::HierEvents(h) => {
                    let (body, instance) = shared.find(h)?;
                    Some(Call { at, body, instance })
                }
                _ => None,
            })
            .collect();
        (!calls.is_empty()).then(|| WordEvent {
            stmts,
            gates: ranges(&gates),
            calls,
            shared: Some(Arc::clone(shared)),
            four,
        })
    }

    fn place(self, marks: Option<&(StoreMarks, u128)>) -> Option<Arc<dyn CompiledEvent>> {
        static SERIAL: AtomicUsize = AtomicUsize::new(0);
        let tag = format!("ev{}", SERIAL.fetch_add(1, Ordering::Relaxed));
        crate::backend::native::census::record(&tag, &self.stmts);
        runtime::PERFMAP_TAG.with(|t| *t.borrow_mut() = Some(tag));
        let code = self.build(marks, Runs::Unknown);
        runtime::PERFMAP_TAG.with(|t| *t.borrow_mut() = None);
        let ((func, _keepalive), counters) = code?;
        Some(Arc::new(NativeEvent {
            func,
            marks: marks.is_some(),
            source: Arc::new(self),
            counters,
            _keepalive,
        }))
    }

    /// The function, marking the readers in `marks`, and where it counts. Of
    /// one with `runs` unknown the files may hold what an earlier run laid out.
    fn build(&self, marks: Option<&(StoreMarks, u128)>, runs: Runs) -> Option<Built> {
        let mut given: Vec<u64> = Vec::new();
        let mut bodies: Vec<usize> = Vec::new();
        let mut calls: Vec<(usize, u32, u32)> = Vec::new();
        for c in &self.calls {
            let k = match bodies.iter().position(|&b| b == c.body) {
                Some(k) => k,
                None => {
                    bodies.push(c.body);
                    bodies.len() - 1
                }
            };
            calls.push((c.at, k as u32, c.instance));
        }
        let shared = self.shared.as_ref();
        for &b in &bodies {
            given.push(shared?.func(b)? as usize as u64);
        }
        let own: Vec<ProtoStatement>;
        let own = if calls.is_empty() {
            &self.stmts[..]
        } else {
            let stmts = self.stmts.iter();
            own = stmts
                .filter(|s| !matches!(s, ProtoStatement::HierEvents(_)))
                .cloned()
                .collect();
            &own[..]
        };
        // Nothing tells a gate what changed without the marks.
        let gates = match marks {
            Some((m, _)) if m.gates.words != 0 => &self.gates[..],
            _ => &[],
        };
        let reads = (self.four, gates, &calls, marks.map(|m| m.1));
        let make = || {
            let marks = marks.map(|m| m.0.clone());
            runtime::word_event(&self.stmts, gates, &calls, marks, self.four, false, runs)
        };
        let key = code_cache::key("event", own, reads);
        let laid_out = key.map(code_cache::Key::laid_out);
        let code = match runs {
            Runs::Unknown => laid_out
                .and_then(code_cache::load_one)
                .or_else(|| code_cache::through(key, make)),
            Runs::Count => make(),
            Runs::Known(_) => {
                let code = make()?;
                if let Some(key) = laid_out {
                    code_cache::save(key, &[Some(&code)]);
                }
                Some(code)
            }
        }?;
        let placed = runtime::place_words(&code, &given, own)?;
        Some((placed, code.counters))
    }
}

struct NativeEvent {
    func: crate::FuncPtr,
    marks: bool,
    source: Arc<WordEvent>,
    /// What `func` counts in.
    counters: Option<Counters>,
    _keepalive: Option<memmap2::Mmap>,
}

// SAFETY: the code is immutable once built.
unsafe impl Send for NativeEvent {}
unsafe impl Sync for NativeEvent {}

impl CompiledEvent for NativeEvent {
    fn run(&self, ff: *const u8, comb: *mut u8, log: *mut u8) {
        // SAFETY: the caller passes the buffers the statements address; the
        // marks are read from the log header, so the fourth argument is the
        // (zero) FF relocation of event code.
        unsafe { (self.func)(ff, comb as *const u8, log, 0) };
    }

    fn marks(&self) -> bool {
        self.marks
    }

    fn remarked(&self, marks: &(StoreMarks, u128), counts: bool) -> Option<Arc<dyn CompiledEvent>> {
        // The bodies it calls would keep their marks.
        if !self.source.calls.is_empty() {
            return None;
        }
        let counted = self.counters.as_ref().map(Counters::read);
        let runs = match &counted {
            _ if counts => Runs::Count,
            // One that never ran shows nothing.
            Some(n) if n.iter().any(|&n| n != 0) => Runs::Known(n),
            _ => Runs::Unknown,
        };
        let ((func, _keepalive), counters) = self.source.build(Some(marks), runs)?;
        Some(Arc::new(NativeEvent {
            func,
            marks: true,
            source: self.source.clone(),
            counters,
            _keepalive,
        }))
    }
}
