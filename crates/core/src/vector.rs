//! The element types and the vector operations the kernels use, with JS
//! semantics wherever IEEE 754 or the integer width leaves a choice.

use core::ops::{Add, BitAnd, BitOr, BitXor, Div, Mul, Neg, Not, Sub};
use std::simd::cmp::{SimdOrd, SimdPartialEq, SimdPartialOrd};
use std::simd::num::{SimdFloat, SimdInt, SimdUint};
use std::simd::{Select, Simd, SimdElement, StdFloat};

/// The element types, as a program's header names them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum ElementType {
    F64 = 0,
    F32 = 1,
    I32 = 2,
}

impl ElementType {
    pub fn from_word(word: u32) -> Option<ElementType> {
        match word {
            0 => Some(ElementType::F64),
            1 => Some(ElementType::F32),
            2 => Some(ElementType::I32),
            _ => None,
        }
    }

    /// The bytes of one element.
    pub fn size(self) -> usize {
        match self {
            ElementType::F64 => 8,
            ElementType::F32 | ElementType::I32 => 4,
        }
    }

    pub fn is_float(self) -> bool {
        matches!(self, ElementType::F64 | ElementType::F32)
    }

    /// Whether `value` is a program constant of this type: any `f64` for the
    /// floats, which round it, and an exact `i32` for `i32`.
    pub fn admits_constant(self, value: f64) -> bool {
        match self {
            ElementType::F64 | ElementType::F32 => true,
            // Compares bits, so that −0 and NaN, which no i32 is, fail
            ElementType::I32 => f64::from(value as i32).to_bits() == value.to_bits(),
        }
    }
}

/// An element type: `f64`, `f32` or `i32`.
pub trait Element: SimdElement + Copy + Default + PartialEq + 'static {
    const TYPE: ElementType;
    /// The additive identity, which seeds sums.
    const ZERO: Self;

    /// Vectors for data that stays in L1: 8 × 128 bits per operation.
    type Wide: Vector<Self>;
    /// Vectors for data streamed from L2 or memory: 128 bits per operation.
    type Narrow: Vector<Self>;

    /// Converts a program constant that [`ElementType::admits_constant`]
    /// accepts: the floats round to nearest, like `Math.fround` for `f32`,
    /// and an `i32` constant is exact.
    fn from_f64(value: f64) -> Self;
    /// Converts exactly, as every `f32` and `i32` is an `f64`.
    fn to_f64(self) -> f64;
}

impl Element for f64 {
    const TYPE: ElementType = ElementType::F64;
    const ZERO: f64 = 0.0;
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
}

impl Element for f32 {
    const TYPE: ElementType = ElementType::F32;
    const ZERO: f32 = 0.0;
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
}

impl Element for i32 {
    const TYPE: ElementType = ElementType::I32;
    const ZERO: i32 = 0;
    type Wide = Simd<i32, 32>;
    type Narrow = Simd<i32, 4>;

    #[inline(always)]
    fn from_f64(value: f64) -> i32 {
        value as i32
    }

    #[inline(always)]
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
}

/// The operations on `Simd<T, N>` that kernels compose, for every element
/// type.
///
/// Every operation gives exactly what the corresponding JS operation gives on
/// numbers of the element type. For floats, that is `+ - *`, `Math.min` and
/// `Math.max` (NaN if either operand is NaN, and −0 < +0), unary minus and
/// `Math.abs`. For integers, every operation wraps, as `| 0` and `Math.imul`
/// do: the absolute value and the negation of the minimum are the minimum.
pub trait Vector<T: Element>:
    Copy + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Neg<Output = Self>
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
    fn js_min(self, other: Self) -> Self;
    fn js_max(self, other: Self) -> Self;

    /// Sums the lanes in order, lane 0 first.
    fn reduce_sum(self) -> T;
}

/// The operations that only floats have: `/` and `Math.sqrt`.
pub trait FloatVector<T: Element>: Vector<T> + Div<Output = Self> {
    fn sqrt(self) -> Self;
}

/// The operations that only integers have: `& | ^ ~`, and the shifts
/// `<<`, `>>` and `>>>` by a count from 0 to 31 for every lane.
pub trait IntVector<T: Element>:
    Vector<T> + BitAnd<Output = Self> + BitOr<Output = Self> + BitXor<Output = Self> + Not<Output = Self>
{
    fn shl(self, count: u32) -> Self;
    /// Shifts right arithmetically, copying the sign bit, as `>>` does.
    fn shr(self, count: u32) -> Self;
    /// Shifts right logically, shifting in zeros, as `>>>` does.
    fn shru(self, count: u32) -> Self;
}

/// The methods of [`Vector`] that are alike for every element type.
macro_rules! common_vector_methods {
    ($t:ty) => {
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
    };
}

macro_rules! impl_float_vector {
    ($t:ty) => {
        impl<const N: usize> Vector<$t> for Simd<$t, N> {
            common_vector_methods!($t);

            #[inline(always)]
            fn abs(self) -> Self {
                SimdFloat::abs(self)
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

        impl<const N: usize> FloatVector<$t> for Simd<$t, N> {
            #[inline(always)]
            fn sqrt(self) -> Self {
                StdFloat::sqrt(self)
            }
        }
    };
}

impl_float_vector!(f64);
impl_float_vector!(f32);

/// Signed integers, whose `>>>` shifts the bits of the unsigned type of one
/// width. std::simd's integer operations wrap, and its shifts mask the count
/// to the lane width, as JS's do.
macro_rules! impl_signed_vector {
    ($t:ty, $unsigned:ty) => {
        impl<const N: usize> Vector<$t> for Simd<$t, N> {
            common_vector_methods!($t);

            #[inline(always)]
            fn abs(self) -> Self {
                SimdInt::abs(self)
            }

            #[inline(always)]
            fn js_min(self, other: Self) -> Self {
                self.simd_min(other)
            }

            #[inline(always)]
            fn js_max(self, other: Self) -> Self {
                self.simd_max(other)
            }

            #[inline(always)]
            fn reduce_sum(self) -> $t {
                SimdInt::reduce_sum(self)
            }
        }

        impl<const N: usize> IntVector<$t> for Simd<$t, N> {
            #[inline(always)]
            fn shl(self, count: u32) -> Self {
                self << Simd::splat(count as $t)
            }

            #[inline(always)]
            fn shr(self, count: u32) -> Self {
                self >> Simd::splat(count as $t)
            }

            #[inline(always)]
            fn shru(self, count: u32) -> Self {
                (self.cast::<$unsigned>() >> Simd::splat(count as $unsigned)).cast::<$t>()
            }
        }
    };
}

impl_signed_vector!(i32, u32);
