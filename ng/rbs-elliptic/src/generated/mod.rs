//! The generated elliptic kernels: the physical-jet form of
//! `src/rhs_vars.c` + `src/csr_vars.c`, emitted by
//! `tools/generate_rust_kernels.py` (SAN-56, NR-21).
//!
//! The lint allowances below exist because the child module is
//! machine-printed numerics: its shape is chosen to mirror the C kernels
//! term-for-term, not to satisfy hand-code style.
#![allow(clippy::identity_op)]
#![allow(clippy::many_single_char_names)]
#![allow(clippy::suboptimal_flops)]

pub mod kernels;

pub use kernels::{
    jacobian_aux_physical, jacobian_physical, residual_boundary, residual_physical, BoundaryPoint,
    JetPoint, AUX_COLS, AUX_STRUCTURE, GNUM, JAC_COLS, JACOBIAN_STRUCTURE, JET_COMPONENTS,
};
