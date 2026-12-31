//! # teaching-fruitfly
//!
//! Feasibility study: can the real, *fixed* FlyWire v783 *Drosophila* mushroom-body circuit
//! (ALPN -> KC -> MBON), with declared interface and plasticity constraints, **acquire** logical /
//! symbolic tasks when only the KC->MBON numeric synaptic weights change?
//!
//! Module map:
//! * [`flywire`]   - connectome loading (committed CSV export) and wiring controls
//! * [`interface`] - declared symbolic dual-rail glomerular interface (8 bits on real ALPN types)
//! * [`tasks`]     - the logical/symbolic task battery (truth tables)
//! * [`dataset`]   - noisy pattern datasets and the frozen KC code
//! * [`model`]     - Shiu LIF f-I rate model, frozen ALPN->KC, plastic KC->MBON, fixed decoder
//! * [`train`]     - backprop oracle (AdamW) and local three-factor rule; evaluation
//! * [`bench`]     - named conditions/suites, run orchestration
//! * [`metrics`]   - run records (JSONL) and summary tables (CSV)

// Index loops mirror the math (m = MBON, k = KC); trainer entry points take explicit tensors.
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

pub mod bench;
pub mod dataset;
pub mod flywire;
pub mod interface;
pub mod metrics;
pub mod model;
pub mod tasks;
pub mod train;
