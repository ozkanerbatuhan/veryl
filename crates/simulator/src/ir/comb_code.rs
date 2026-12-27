//! The chunked comb settle, compiled when something first runs it.
//!
//! A module settling through its dataflow cells needs the chunks only for
//! the settle checks, which most runs never reach, while compiling them costs
//! about as much as compiling the cells.

use super::module::{batch_compiled_statements, jit_chunk_size};
use super::statement::{ProtoStatement, ProtoStatements, Statement};
use crate::backend::Compiler;
use crate::backend::chunk::Helpers;
use std::cell::OnceCell;
use std::sync::{Arc, OnceLock};

/// The settle order of a comb pipeline and the chunks compiled from it, once
/// for every test sharing the pipeline.
pub struct CombCode {
    stmts: Arc<Vec<ProtoStatement>>,
    compiler: Compiler,
    helpers: Helpers,
    blocks: OnceLock<ProtoStatements>,
}

impl CombCode {
    pub(crate) fn new(
        stmts: Arc<Vec<ProtoStatement>>,
        compiler: Compiler,
        helpers: Helpers,
    ) -> Self {
        Self {
            stmts,
            compiler,
            helpers,
            blocks: OnceLock::new(),
        }
    }

    pub fn blocks(&self) -> &ProtoStatements {
        self.blocks.get_or_init(|| {
            // Nested compiled blocks may write comb storage between loads.
            let (stmts, size) = (self.stmts.to_vec(), jit_chunk_size());
            ProtoStatements(self.compiler.chunks(stmts, size, self.helpers))
        })
    }
}

/// How a built module holds its chunked settle.
#[derive(Clone)]
pub enum ProtoComb {
    Ready(ProtoStatements),
    /// Compiled at the first use.
    Lazy(Arc<CombCode>),
}

impl ProtoComb {
    /// The blocks, unless nothing has compiled them yet.
    pub(crate) fn built(&self) -> Option<&ProtoStatements> {
        match self {
            ProtoComb::Ready(b) => Some(b),
            ProtoComb::Lazy(c) => c.blocks.get(),
        }
    }

    pub(crate) fn bind(
        &self,
        ff: (*mut u8, usize),
        comb: (*mut u8, usize),
        use_4state: bool,
    ) -> CombStatements {
        CombStatements {
            list: self
                .built()
                .map(|b| OnceCell::from(lower(b, ff, comb, use_4state)))
                .unwrap_or_default(),
            source: match self {
                ProtoComb::Ready(_) => None,
                ProtoComb::Lazy(code) => Some(Source {
                    code: Arc::clone(code),
                    ff,
                    comb,
                    use_4state,
                    log_buf: std::ptr::null_mut(),
                }),
            },
        }
    }
}

fn lower(
    blocks: &ProtoStatements,
    ff: (*mut u8, usize),
    comb: (*mut u8, usize),
    use_4state: bool,
) -> Vec<Statement> {
    batch_compiled_statements(blocks.to_statements(ff.0, ff.1, comb.0, comb.1, use_4state))
}

struct Source {
    code: Arc<CombCode>,
    ff: (*mut u8, usize),
    comb: (*mut u8, usize),
    use_4state: bool,
    log_buf: *mut u8,
}

/// The unified comb statements bound to one `Ir`'s storage.  Reading them as
/// a slice compiles them if nothing has.
pub struct CombStatements {
    list: OnceCell<Vec<Statement>>,
    source: Option<Source>,
}

impl CombStatements {
    /// The statements, unless nothing has compiled them yet.
    pub fn built(&self) -> Option<&[Statement]> {
        self.list.get().map(Vec::as_slice)
    }

    pub(crate) fn built_mut(&mut self) -> &mut [Statement] {
        self.list.get_mut().map_or(&mut [], Vec::as_mut_slice)
    }

    pub(crate) fn set_log_buf(&mut self, log_buf: *mut u8) {
        for s in self.built_mut() {
            super::patch_stmt_log_buf(s, log_buf);
        }
        if let Some(s) = &mut self.source {
            s.log_buf = log_buf;
        }
    }
}

impl std::ops::Deref for CombStatements {
    type Target = [Statement];

    fn deref(&self) -> &[Statement] {
        self.list.get_or_init(|| {
            let s = self.source.as_ref().expect("an unbuilt list has a source");
            let mut list = lower(s.code.blocks(), s.ff, s.comb, s.use_4state);
            for x in &mut list {
                super::patch_stmt_log_buf(x, s.log_buf);
            }
            list
        })
    }
}

impl<'a> IntoIterator for &'a CombStatements {
    type Item = &'a Statement;
    type IntoIter = std::slice::Iter<'a, Statement>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}
