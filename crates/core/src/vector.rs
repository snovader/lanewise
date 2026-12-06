//! The element types and the vector operations the kernels use, with JS
//! semantics wherever IEEE 754 leaves a choice.

use core::ops::{Add, Div, Mul, Neg, Sub};
use std::simd::cmp::{SimdPartialEq, SimdPartialOrd};
use std::simd::num::SimdFloat;
use std::simd::{Select, Simd, SimdElement, StdFloat};

/// An element type: `f64` or `f32`.
pub trait Element: SimdElement + Copy + Default + PartialEq + 'static {
    /// Vectors for data that stays in L1: 8 × 128 bits per operation.
    type Wide: Vector<Self>;
    /// Vectors for data streamed from L2 or memory: 128 bits per operation.
    type Narrow: Vector<Self>;

    /// Converts a program constant, rounding to nearest like `Math.fround`.
    fn from_f64(value: f64) -> Self;
    fn to_f64(self) -> f64;
    fn is_nan(self) -> bool;
}

impl Element for f64 {
    type Wide = Simd<f64, 16>;
    type Narrow = Simd<f64, 2>;

    #[inline(always)]
    fn from_f64(value: f64) -> f64 {
        value
    }

    #[inline(always)]
    fn to_f64(self) -> f64 {
        self
    }

    #[inline(always)]
    fn is_nan(self) -> bool {
        f64::is_nan(self)
    }
}

impl Element for f32 {
    type Wide = Simd<f32, 32>;
    type Narrow = Simd<f32, 4>;

    #[inline(always)]
    fn from_f64(value: f64) -> f32 {
        value as f32
    }

    #[inline(always)]
    fn to_f64(self) -> f64 {
        self as f64
    }

    #[inline(always)]
    fn is_nan(self) -> bool {
        f32::is_nan(self)
    }
}

/// The operations on `Simd<T, N>` that kernels compose.
///
/// Every operation rounds exactly like the corresponding JS operation on
/// numbers of the element type: `+ - * /`, `Math.sqrt`, `Math.min` and
/// `Math.max` (NaN if either operand is NaN, and −0 < +0), unary minus and
/// `Math.abs`.
pub trait Vector<T: Element>:
    Copy + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Div<Output = Self> + Neg<Output = Self>
{
    const LANES: usize;

    fn splat(value: T) -> Self;
    fn first(self) -> T;
    fn set_first(&mut self, value: T);

    /// # Safety
    /// `p` must be valid for `LANES` reads; no alignment is required.
    unsafe fn load(p: *const T) -> Self;

    /// # Safety
    /// `p` must be valid for `LANES` writes; no alignment is required.
    unsafe fn store(self, p: *mut T);

    fn abs(self) -> Self;
    fn sqrt(self) -> Self;
    fn js_min(self, other: Self) -> Self;
    fn js_max(self, other: Self) -> Self;

    /// Sums the lanes in order, lane 0 first.
    fn reduce_sum(self) -> T;
}

macro_rules! impl_vector {
    ($t:ty) => {
        impl<const N: usize> Vector<$t> for Simd<$t, N> {
            const LANES: usize = N;

            #[inline(always)]
            fn splat(value: $t) -> Self {
                Simd::splat(value)
            }

            #[inline(always)]
            fn first(self) -> $t {
                self[0]
            }

            #[inline(always)]
            fn set_first(&mut self, value: $t) {
                self.as_mut_array()[0] = value;
            }

            #[inline(always)]
            unsafe fn load(p: *const $t) -> Self {
                unsafe { p.cast::<Self>().read_unaligned() }
            }

            #[inline(always)]
            unsafe fn store(self, p: *mut $t) {
                unsafe { p.cast::<Self>().write_unaligned(self) }
            }

            #[inline(always)]
            fn abs(self) -> Self {
                SimdFloat::abs(self)
            }

            #[inline(always)]
            fn sqrt(self) -> Self {
                StdFloat::sqrt(self)
            }

            #[inline(always)]
            fn js_min(self, other: Self) -> Self {
                // simd_min is IEEE minNum (ignores NaN, either zero): build
                // JS semantics. Equal operands differ only for ±0, where OR
                // of the bits picks −0; NaN operands propagate through +.
                let picked = self.simd_lt(other).select(self, other);
                let zeros = Self::from_bits(self.to_bits() | other.to_bits());
                let picked = self.simd_eq(other).select(zeros, picked);
                (self.is_nan() | other.is_nan()).select(self + other, picked)
            }

            #[inline(always)]
            fn js_max(self, other: Self) -> Self {
                let picked = self.simd_gt(other).select(self, other);
                let zeros = Self::from_bits(self.to_bits() & other.to_bits());
                let picked = self.simd_eq(other).select(zeros, picked);
                (self.is_nan() | other.is_nan()).select(self + other, picked)
            }

            #[inline(always)]
            fn reduce_sum(self) -> $t {
                SimdFloat::reduce_sum(self)
            }
        }
    };
}

impl_vector!(f64);
impl_vector!(f32);
