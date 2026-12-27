//! Backend abstraction for the simulator.
//!
//! The native backend turns statements into functions: a chunk of the comb or
//! of a testbench body ([`chunk`]), an event or a run of its statements
//! ([`jit::compile_event`]), a dataflow cell.  What it declines is left to the
//! interpreter.

use crate::FuncPtr;

#[cfg(not(target_family = "wasm"))]
mod cache_dir;
#[cfg(not(target_family = "wasm"))]
pub mod cell_locals;
pub mod chunk;
#[cfg(not(target_family = "wasm"))]
pub mod code_cache;
#[cfg(not(target_family = "wasm"))]
mod code_memory;
#[cfg(not(target_family = "wasm"))]
pub mod eq_chain;
pub mod inst;
#[cfg(not(target_family = "wasm"))]
pub mod jit;
#[cfg(not(target_family = "wasm"))]
pub mod lir;
#[cfg(not(target_family = "wasm"))]
pub mod native;
#[cfg(not(target_family = "wasm"))]
pub mod shared_events;

/// Comb offsets a cell must not keep in a register, and the runtime-indexed
/// array ranges `(base, elements, stride)`, precomputed in
/// `ProtoModule::conv` while events and derived-clock candidates are in scope
/// (see `cell_locals`).
pub type LocalizeInfo = (crate::HashSet<isize>, Vec<(isize, usize, isize)>);

pub use chunk::Compiler;

/// The function of an event, or of a run of its statements.
pub trait CompiledEvent: Send + Sync {
    /// Runs it on the buffers its statements address.  It marks the readers of
    /// what it changes in the dirty words `log` names, and nothing where that
    /// is null.
    fn run(&self, ff: *const u8, comb: *mut u8, log: *mut u8);

    /// Whether it was built to mark.
    fn marks(&self) -> bool;

    /// The same event setting `marks` instead of its own: one that counts the
    /// runs of its blocks when `counts`, else one laid out by what this one
    /// counted, if it did.
    #[cfg(not(target_family = "wasm"))]
    fn remarked(
        &self,
        marks: &(crate::ir::opt::dataflow::StoreMarks, u128),
        counts: bool,
    ) -> Option<std::sync::Arc<dyn CompiledEvent>>;
}

/// The function a chunk became.  Shared via
/// `Arc<ChunkArtifact>` across consumers so the keepalive lives until
/// the last reference drops.
pub struct ChunkArtifact {
    pub func: FuncPtr,
    /// Backing resources the runtime must keep
    /// alive while `func` is callable.
    pub keepalive: Option<Box<dyn Send + Sync>>,
    /// Stable content fingerprint of the statements this chunk was compiled
    /// from, stamped by `Compiler::chunk`. `Debug` prints this instead of
    /// the (run-varying) `func` address so a fingerprint over statements
    /// containing nested `CompiledBlock`s is deterministic across tests yet
    /// still distinguishes chunks with different code. `None` before a stamp
    /// (non-`dut_reuse` path); `Debug` then falls back to the address.
    pub content_fp: Option<u128>,
}

impl std::fmt::Debug for ChunkArtifact {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut s = f.debug_struct("ChunkArtifact");
        match self.content_fp {
            Some(fp) => s.field("content_fp", &fp),
            None => s.field("func", &(self.func as *const ())),
        };
        s.field("keepalive", &self.keepalive.is_some()).finish()
    }
}

// `content_fp` (stamped on every `dut_reuse` chunk in `Compiler::chunk`) keeps
// the hash deterministic across tests; the run-varying `func` address is used
// only off that path, mirroring `Debug`.
impl std::hash::Hash for ChunkArtifact {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        match self.content_fp {
            Some(fp) => {
                0u8.hash(state);
                fp.hash(state);
            }
            None => {
                1u8.hash(state);
                (self.func as *const () as usize).hash(state);
            }
        }
        self.keepalive.is_some().hash(state);
    }
}
