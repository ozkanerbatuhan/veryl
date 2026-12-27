//! Compiles statement lists in chunks.
//!
//! Neighbouring statements the native backend takes become chunks of bounded
//! size, one function each; what it declines is left to the interpreter.

use super::ChunkArtifact;
use crate::ir::{Config, ProtoStatement, ProtoStatementBlock};
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex};

/// Cross-test compiled-chunk cache. Keyed by a 128-bit structural fingerprint
/// of the chunk (`Hash` of the statements + the codegen-affecting flags). A
/// chunk artifact addresses storage as `base + offset` with `base` supplied at
/// dispatch, so two chunks with identical statements — same ops AND same baked
/// offsets — compile to interchangeable code. `veryl test` lays every testbench
/// out identically (cross-test relocation delta = 0), so a DUT chunk built for
/// one test serves every later test verbatim, collapsing the per-test
/// chunk JIT that otherwise re-JITs the whole shared DUT comb each run.
///
/// Populated on miss only; a rare concurrent double-compile just overwrites an
/// equivalent artifact. Shared by the compilers of one
/// `BuildSession`, so another IR or backend configuration cannot reuse it.
pub(crate) type ChunkArtifactCache = Arc<Mutex<HashMap<u128, Arc<ChunkArtifact>>>>;

/// Lets the IR's `Hash` impls feed XXH3-128 directly, replacing the old sink
/// that fed `Debug`-formatted strings (its dominant per-test cost). Keying uses
/// `finish_128`; the trait's 64-bit `finish` is unused.
pub(crate) struct Fp128(twox_hash::xxhash3_128::Hasher);

impl Fp128 {
    pub(crate) fn new() -> Self {
        Fp128(twox_hash::xxhash3_128::Hasher::new())
    }

    pub(crate) fn finish_128(&self) -> u128 {
        self.0.finish_128()
    }
}

impl Hasher for Fp128 {
    fn write(&mut self, bytes: &[u8]) {
        self.0.write(bytes);
    }

    fn finish(&self) -> u64 {
        self.0.finish_128() as u64
    }
}

/// Structural 128-bit fingerprint of a chunk. Every `Hash` impl mirrors its
/// `Debug` — derived where `Debug` is derived, hand-written over an exhaustive
/// destructure where `Debug` is — so a codegen-affecting field can never be
/// silently dropped (a missed field would be a false-hit miscompile). `ProtoAssignStatement`'s `token` and `ChunkArtifact`'s
/// `func` address are excluded, so the fingerprint is token- and pointer-agnostic
/// (both are codegen-irrelevant). XXH3-128 gives full 128-bit distribution, so
/// collision odds at ~10^4 unique chunks stay ~2^-100.
fn chunk_fingerprint(use_4state: bool, stmts: &[ProtoStatement]) -> u128 {
    let mut h = Fp128::new();
    h.write_u8(use_4state as u8);
    stmts.hash(&mut h);
    h.finish_128()
}

/// Structural fingerprint of a whole comb statement list plus the extra inputs
/// that determine the sort/DCE/JIT pipeline result: `use_4state` (codegen) and
/// `extra` (a caller-supplied digest of the event-statement liveness census and
/// the DCE protect set — the pieces of dead-var DCE that depend on state outside
/// the comb list). Token- and pointer-agnostic like `chunk_fingerprint`.
pub(crate) fn comb_list_fingerprint(
    use_4state: bool,
    stmts: &(impl Hash + ?Sized),
    extra: u128,
) -> u128 {
    let mut h = Fp128::new();
    h.write_u8(use_4state as u8);
    stmts.hash(&mut h);
    // Domain-separate the extra digest from the statement bytes.
    h.write_u8(0xE5);
    h.write_u128(extra);
    h.finish_128()
}

/// `comb_list_fingerprint` for a caller that hashed the statement list
/// earlier than it builds the key.
pub(crate) fn comb_list_fingerprint_from(stmts_fp: u128, extra: u128) -> u128 {
    let mut h = Fp128::new();
    h.write_u128(stmts_fp);
    h.write_u8(0xE5);
    h.write_u128(extra);
    h.finish_128()
}

/// What a configuration compiles statements with.
#[derive(Clone, Default)]
pub struct Compiler {
    /// Off, every statement is left to the interpreter.
    native: bool,
    four: bool,
    dut_reuse: bool,
    pub(crate) chunk_cache: ChunkArtifactCache,
}

impl Compiler {
    #[cfg(target_family = "wasm")]
    pub fn for_config(_: &Config) -> Self {
        Self::default()
    }

    #[cfg(not(target_family = "wasm"))]
    pub fn for_config(config: &Config) -> Self {
        Self {
            native: config.use_jit && super::lir::enabled(),
            four: config.use_4state,
            dut_reuse: config.dut_reuse,
            chunk_cache: Default::default(),
        }
    }

    /// Whether anything is compiled at all.
    pub fn compiles(&self) -> bool {
        self.native
    }

    /// Whether a chunk may hold `stmt`.
    pub fn takes(&self, stmt: &ProtoStatement) -> bool {
        #[cfg(not(target_family = "wasm"))]
        return self.native && super::lir::may_convert(stmt, false);
        #[cfg(target_family = "wasm")]
        {
            let _ = stmt;
            false
        }
    }

    fn compile(&self, stmts: &[ProtoStatement]) -> Option<Arc<ChunkArtifact>> {
        #[cfg(not(target_family = "wasm"))]
        if self.native {
            return super::jit::compile_chunk(stmts, self.four);
        }
        let _ = stmts;
        None
    }

    /// `stmts` as one function.
    pub fn chunk(&self, stmts: &[ProtoStatement]) -> Option<Arc<ChunkArtifact>> {
        if !self.dut_reuse {
            return self.compile(stmts);
        }
        let key = chunk_fingerprint(self.four, stmts);
        if let Some(artifact) = self.chunk_cache.lock().unwrap().get(&key) {
            return Some(Arc::clone(artifact));
        }
        // Compile outside the lock; a concurrent peer may compile the same
        // chunk, but both artifacts are equivalent so the last insert wins.
        let mut artifact = self.compile(stmts)?;
        // Stamp the fingerprint so a fingerprint over a parent chunk
        // that embeds this as a nested CompiledBlock prints a
        // stable, content-derived id rather than the `func` address. The
        // Arc is fresh here (refcount 1), so `get_mut` always succeeds.
        if let Some(a) = Arc::get_mut(&mut artifact) {
            a.content_fp = Some(key);
        }
        let mut cache = self.chunk_cache.lock().unwrap();
        cache.insert(key, Arc::clone(&artifact));
        Some(artifact)
    }

    /// `stmts` in chunks of at most `max` statements.
    pub(crate) fn chunks(
        &self,
        stmts: Vec<ProtoStatement>,
        max: usize,
        helpers: Helpers,
    ) -> Vec<ProtoStatementBlock> {
        let plans = self.plan(stmts, max);
        let to_compile = plans.iter().filter_map(|p| match p {
            ChunkPlan::Compile(stmts) => Some(stmts),
            ChunkPlan::Interpreted(_) => None,
        });
        let count = to_compile.clone().count();
        let mass = to_compile.flatten().map(ProtoStatement::statement_mass);
        let lent = match helpers {
            Helpers::IfLarge if mass.sum::<usize>() >= PARALLEL_MIN_MASS => {
                Lent(HELPER_BUDGET.swap(0, Ordering::AcqRel))
            }
            _ => Lent(0),
        };
        let threads = match helpers {
            Helpers::All => parallelism(),
            Helpers::IfLarge => lent.0,
        };
        let blocks = spread(plans, threads.min(count), |plan| {
            let mut out = Vec::new();
            match plan {
                ChunkPlan::Interpreted(stmts) => out.push(ProtoStatementBlock::Interpreted(stmts)),
                ChunkPlan::Compile(stmts) => self.compile_or_halve(stmts, &mut out),
            }
            out
        });
        blocks.into_iter().flatten().collect()
    }

    /// One function per group, compiled on helper threads; a group the backend
    /// declines comes back `None`, as the caller keeps the group whole.
    pub(crate) fn groups(&self, groups: &[&[ProtoStatement]]) -> Vec<Option<Arc<ChunkArtifact>>> {
        let threads = parallelism().min(groups.len());
        spread(groups.to_vec(), threads, |g| self.chunk(g))
    }

    /// Cuts `stmts` where `takes` changes, and what it takes into chunks of at
    /// most `max` statements, COUNTING NESTED ONES: an `if` the IR builder
    /// fused is one entry here but a whole function to the backend.  One whose
    /// own tree exceeds the budget cannot be divided (that would duplicate its
    /// guard), so it lands alone and overshoots.
    fn plan(&self, stmts: Vec<ProtoStatement>, max: usize) -> Vec<ChunkPlan> {
        let mut out = Vec::new();
        let mut mass = 0usize;
        for stmt in stmts {
            let takes = self.takes(&stmt);
            let m = if takes { stmt.statement_mass() } else { 0 };
            match out.last_mut() {
                Some(ChunkPlan::Interpreted(v)) if !takes => v.push(stmt),
                Some(ChunkPlan::Compile(v)) if takes && mass + m <= max => {
                    mass += m;
                    v.push(stmt);
                }
                _ if takes => {
                    mass = m;
                    out.push(ChunkPlan::Compile(vec![stmt]));
                }
                _ => out.push(ChunkPlan::Interpreted(vec![stmt])),
            }
        }
        out
    }

    /// Halves a group the backend declines rather than dropping all of it to
    /// the interpreter.  Each half reloads its inputs, so the split preserves
    /// every value.
    fn compile_or_halve(&self, mut group: Vec<ProtoStatement>, out: &mut Vec<ProtoStatementBlock>) {
        if let Some(artifact) = self.chunk(&group) {
            out.push(ProtoStatementBlock::Compiled(artifact));
            return;
        }
        if group.len() == 1 {
            if std::env::var("VERYL_CHUNK_BISECT_DIAG").as_deref() == Ok("1") {
                eprintln!(
                    "[chunk_bisect] isolated uncovered stmt: {}",
                    classify_proto_stmt(&group[0])
                );
            }
            out.push(ProtoStatementBlock::Interpreted(group));
            return;
        }
        let right = group.split_off(group.len() / 2);
        self.compile_or_halve(group, out);
        self.compile_or_halve(right, out);
    }
}

/// One-line classification of a `ProtoStatement` for `VERYL_CHUNK_BISECT_DIAG`:
/// names the construct (and width / dynamic-select dims) a chunk backend
/// declined, so gaps can be prioritised by hotness.
fn classify_proto_stmt(s: &ProtoStatement) -> String {
    match s {
        ProtoStatement::Assign(a) => {
            let dynsel = a.dynamic_select.as_ref().map(|d| {
                format!(
                    " dynsel(elem={} n={} full={})",
                    d.elem_width,
                    d.num_elements,
                    d.elem_width * d.num_elements
                )
            });
            format!(
                "Assign dst_width={}{}{}",
                a.dst_width,
                if a.select.is_some() { " select" } else { "" },
                dynsel.unwrap_or_default(),
            )
        }
        ProtoStatement::AssignDynamic(a) => {
            let full = a.dst_width * a.dst_num_elements;
            format!(
                "AssignDynamic dst_width={} num_elems={} full={}",
                a.dst_width, a.dst_num_elements, full
            )
        }
        ProtoStatement::If(_) => "If".to_string(),
        ProtoStatement::Case(_) => "Case".to_string(),
        ProtoStatement::For(_) => "For".to_string(),
        ProtoStatement::Break => "Break".to_string(),
        ProtoStatement::SystemFunctionCall(_) => "SysFn".to_string(),
        ProtoStatement::CompiledBlock(_) => "CompiledBlock".to_string(),
        ProtoStatement::SequentialBlock(b) => format!("SequentialBlock(len={})", b.len()),
        ProtoStatement::TbMethodCall { .. } => "TbMethodCall".to_string(),
        &ProtoStatement::HierAssign(_) => {
            unreachable!("hierarchical assignment is resolved by resolve_hier_refs")
        }
        &ProtoStatement::HierEvents(_) => {
            unreachable!("template events are expanded by expand_hier_events")
        }
    }
}

enum ChunkPlan {
    Interpreted(Vec<ProtoStatement>),
    Compile(Vec<ProtoStatement>),
}

/// Who compiles beside the calling thread.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Helpers {
    /// A thread per core.  Only for a caller holding a comb-pipeline claim:
    /// the peers blocked on that claim leave their cores idle, which is what
    /// the helpers take.  Elsewhere it costs far more than it saves, and not
    /// in the compiling: every worker spawns a set at once, and each helper's
    /// stack mmap and munmap holds `mmap_lock` against every other thread's
    /// page faults.  Note the claim is per key, so workers converting tops
    /// with different comb lists are not blocked by it.
    All,
    /// What the process-wide budget has left, for work big enough to repay
    /// their start.
    IfLarge,
}

/// Statement mass past which helper threads pay off even without a
/// comb-pipeline claim: their spawn and `mmap_lock` cost is fixed, the
/// compile grows with the mass.
const PARALLEL_MIN_MASS: usize = 1 << 15;

/// Helper threads not lent out, shared by every worker of the process so that
/// together they never exceed the cores.
static HELPER_BUDGET: LazyLock<AtomicUsize> = LazyLock::new(|| AtomicUsize::new(parallelism()));

struct Lent(usize);

impl Drop for Lent {
    fn drop(&mut self) {
        HELPER_BUDGET.fetch_add(self.0, Ordering::AcqRel);
    }
}

/// `f` of every item, in order, on `threads` threads or, below two, this one.
fn spread<I: Send, T: Send>(items: Vec<I>, threads: usize, f: impl Fn(I) -> T + Sync) -> Vec<T> {
    if threads < 2 {
        return items.into_iter().map(f).collect();
    }
    let n = items.len();
    let queue = &Mutex::new(items.into_iter().enumerate());
    let f = &f;
    #[cfg(all(test, not(target_family = "wasm")))]
    let saved_to = &crate::backend::code_cache::TEST_DIR.with(|d| d.borrow().clone());
    let mut done: Vec<Option<T>> = (0..n).map(|_| None).collect();
    let parts: Vec<Vec<(usize, T)>> = std::thread::scope(|s| {
        let run = move || {
            #[cfg(all(test, not(target_family = "wasm")))]
            crate::backend::code_cache::TEST_DIR.set(saved_to.clone());
            let mut mine = Vec::new();
            loop {
                let next = queue.lock().unwrap().next();
                let Some((i, item)) = next else {
                    return mine;
                };
                mine.push((i, f(item)));
            }
        };
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                // The compile recurses over statement trees like the workers do.
                std::thread::Builder::new()
                    .stack_size(crate::IR_WALK_STACK_BYTES)
                    .spawn_scoped(s, run)
                    .expect("spawn chunk compiler")
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for (i, out) in parts.into_iter().flatten() {
        done[i] = Some(out);
    }
    done.into_iter()
        .map(|o| o.expect("every item is claimed exactly once"))
        .collect()
}

fn parallelism() -> usize {
    static N: LazyLock<usize> = LazyLock::new(|| {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    });
    *N
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{
        ExpressionContext, ProtoAssignStatement, ProtoExpression, ProtoIfStatement, VarOffset,
    };
    use veryl_analyzer::value::{Value, ValueU64};
    use veryl_parser::token_range::TokenRange;

    fn assign(off: isize) -> ProtoStatement {
        ProtoStatement::Assign(ProtoAssignStatement {
            dst: VarOffset::Comb(off),
            dst_width: 32,
            select: None,
            dynamic_select: None,
            rhs_select: None,
            expr: ProtoExpression::Value {
                value: Value::U64(ValueU64 {
                    payload: 1,
                    mask_xz: 0,
                    width: 32,
                    signed: false,
                }),
                width: 32,
                expr_context: ExpressionContext {
                    width: 32,
                    signed: false,
                },
            },
            dst_ff_current_offset: -1,
            comb_direct: false,
            token: TokenRange::default(),
        })
    }

    /// An `if` holding `n` assigns per arm: 1 + 2n statements.
    fn fat_if(n: usize) -> ProtoStatement {
        ProtoStatement::If(ProtoIfStatement {
            cond: Some(ProtoExpression::Variable {
                var_offset: VarOffset::Comb(0x8000),
                select: None,
                dynamic_select: None,
                width: 1,
                var_full_width: 1,
                expr_context: ExpressionContext {
                    width: 1,
                    signed: false,
                },
            }),
            true_side: (0..n).map(|i| assign(i as isize * 4)).collect(),
            false_side: (0..n).map(|i| assign(i as isize * 4)).collect(),
        })
    }

    /// The budget is nested statements, so a handful of fat conditionals must
    /// still be split — counting top-level entries let them through as one.
    #[test]
    fn chunking_budgets_nested_statements_not_entries() {
        let config = Config {
            use_jit: true,
            ..Default::default()
        };
        let c = Compiler::for_config(&config);
        if !c.compiles() {
            return;
        }
        // 20 entries x 201 statements = 4020 statements, budget 1024.
        let group: Vec<ProtoStatement> = (0..20).map(|_| fat_if(100)).collect();
        let total: usize = group.iter().map(|s| s.statement_mass()).sum();
        let out = c.chunks(group, 1024, Helpers::IfLarge);
        let chunks = out.len();
        assert!(
            chunks >= total.div_ceil(1024),
            "{total} statements in {chunks} chunk(s) under a 1024 budget: \
             the budget is counting entries, not statements",
        );
        // ...and not shattered: the budget should be roughly filled.
        assert!(
            chunks <= 2 * total.div_ceil(1024),
            "{chunks} chunks is too many"
        );
    }

    #[test]
    fn parallel_compile_matches_the_sequential_chunking() {
        // Planning then compiling on helper threads must hand back the same
        // chunks, in the same order, as the one-thread path.
        let config = Config {
            use_jit: true,
            ..Default::default()
        };
        let c = Compiler::for_config(&config);
        if !c.compiles() {
            return;
        }
        let group: Vec<ProtoStatement> = (0..40).map(|_| fat_if(50)).collect();
        let shape = |out: &[ProtoStatementBlock]| -> Vec<(bool, u128)> {
            out.iter()
                .map(|o| match o {
                    ProtoStatementBlock::Compiled(a) => (true, a.content_fp.unwrap_or(0)),
                    ProtoStatementBlock::Interpreted(s) => (false, s.len() as u128),
                    ProtoStatementBlock::Event(_) => unreachable!(),
                })
                .collect()
        };
        let sequential = shape(&c.chunks(group.clone(), 512, Helpers::IfLarge));
        // Without the chunks of the first run.
        let c = Compiler::for_config(&config);
        let parallel = c.chunks(group, 512, Helpers::All);
        assert!(sequential.len() > 1, "one chunk proves nothing");
        assert_eq!(shape(&parallel), sequential);
    }

    /// A single statement bigger than the budget cannot be divided (splitting
    /// inside a conditional would duplicate its guard), so it lands alone
    /// rather than dragging neighbours into an oversized chunk.
    #[test]
    fn an_oversized_statement_takes_a_chunk_alone() {
        let config = Config {
            use_jit: true,
            ..Default::default()
        };
        let c = Compiler::for_config(&config);
        if !c.compiles() {
            return;
        }
        let group = vec![assign(0), fat_if(2000), assign(4)];
        let out = c.chunks(group, 1024, Helpers::IfLarge);
        assert!(
            out.len() >= 3,
            "the oversized statement must not share a chunk; got {} chunk(s)",
            out.len(),
        );
    }
}
