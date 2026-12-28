// Limit unrolling in map tails to reduce V8's compilation time on first use. See results/loop-hints.txt.
#![feature(loop_hints)]

//! Array kernels written once against `std::simd`, and a chunked bytecode VM
//! that composes them. Element-wise results match the corresponding JS
//! operations under `Object.is`. The bit pattern of a NaN result is unspecified.
#![feature(float_minimum_maximum, portable_simd)]

pub mod kernels;
pub mod memory;
pub mod ops;
pub mod vector;
pub mod vm;

#[cfg(test)]
mod tests;
