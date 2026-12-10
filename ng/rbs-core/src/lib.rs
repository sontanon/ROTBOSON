//! rbs-core: grids, fields and finite-difference derivatives for the
//! elliptic solver (the design is `docs/design/core-v2.md`).
//!
//! On a uniform order-4 grid every convention matches the C oracle: the
//! grid sizing, the index map, the coordinate map, the field-major
//! storage and the stencil weights.
//!
//! - [`stencil`]: Fornberg weights of any even accuracy, with outer
//!   closures, built at runtime (design doc D3, D4).
//! - [`mesh`]: the grid, two axes with coordinate maps, their metric
//!   factors, and ghost filling by parity (D1, D2, D6).
//! - [`field`]: the six unknowns as an enum, and their storage (D9).
//! - [`derivative`]: physical derivatives on that grid, with the chain
//!   rule for mapped axes and the mirror rule at the symmetry edges, and
//!   the jets the kernels read (D5, D6, D7, D10).

pub mod derivative;
pub mod field;
pub mod mesh;
pub mod stencil;
