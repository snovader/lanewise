// Limit unrolling in map tails to reduce V8's compilation time on first use. See results/loop-hints.txt.
#![feature(loop_hints)]

//! Array kernels written once against `std::simd`, and a chunked bytecode VM
//! that composes them. Every element-wise result is bit-identical to the
//! same computation on JS numbers of the element type.
#![feature(portable_simd)]

pub mod kernels;
pub mod memory;
pub mod ops;
pub mod vector;
pub mod vm;

#[cfg(test)]
mod tests;
