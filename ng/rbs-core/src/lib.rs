//! rbs-core: grids, fields, stencils and index maps for the RBS-NG elliptic
//! solver.
//!
//! Every convention here mirrors the C oracle (see the crate README and
//! ADR 0001): the grid sizing, the index map, the coordinate map, the
//! field-major storage, and the step-scaled Fornberg stencils emitted by
//! the kernel generators.
//!
//! [`stencil`] is the first core v2 module: Fornberg weights of any even
//! accuracy, with outer closures, built at runtime (design doc D3, D4).
//! [`mesh`] is the v2 grid: two axes with coordinate maps, their metric
//! factors, and ghost filling by parity (D1, D2, D6). [`field`] names the
//! six unknowns and stores them (D9). They sit beside v1 [`grid`] and
//! [`fields`], which stay until every caller has moved over.

pub mod diff;
pub mod field;
pub mod fields;
pub mod grid;
pub mod mesh;
pub mod stencil;
pub mod stencils;
