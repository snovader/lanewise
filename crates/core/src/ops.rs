//! Element-wise operations and whole-array kernels that pick a vector width
//! by data size.

use core::sync::atomic::{AtomicUsize, Ordering};

use crate::kernels::{accumulate1, accumulate2, map1, map2, map3};
use crate::vector::{Element, Vector};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unary {
    Neg,
    Abs,
    Sqrt,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Binary {
    Add,
    Sub,
    Mul,
    Div,
    Min,
    Max,
}

/// Three-operand operations with two roundings, bit-identical to the JS
/// expressions `a * b + c` and `a * b - c`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ternary {
    MulAdd,
    MulSub,
}

/// Arrays of at most this many bytes use [`Element::Wide`] vectors, larger
/// ones [`Element::Narrow`]. Measured on an M2 Pro under V8: 8 v128 per
/// iteration is fastest while the operands sit in L1, 1 v128 per iteration
/// once they stream from L2 or memory.
pub const DEFAULT_WIDE_LIMIT_BYTES: usize = 32 * 1024;

static WIDE_LIMIT_BYTES: AtomicUsize = AtomicUsize::new(DEFAULT_WIDE_LIMIT_BYTES);

/// Sets the size up to which kernels use wide vectors, for tuning and
/// benchmarks: 0 always selects narrow vectors, `usize::MAX` always wide.
pub fn set_wide_limit_bytes(bytes: usize) {
    WIDE_LIMIT_BYTES.store(bytes, Ordering::Relaxed);
}

/// Whether arrays of `len` elements of `T` use wide vectors.
#[inline]
pub fn use_wide<T: Element>(len: usize) -> bool {
    len.saturating_mul(size_of::<T>()) <= WIDE_LIMIT_BYTES.load(Ordering::Relaxed)
}

/// Runs `$body` with `$v` bound to the vector type chosen for `$len`.
macro_rules! with_width {
    ($t:ty, $len:expr, |$v:ident| $body:expr) => {
        if use_wide::<$t>($len) {
            type $v = <$t as Element>::Wide;
            $body
        } else {
            type $v = <$t as Element>::Narrow;
            $body
        }
    };
}

/// `out[i] = op(a[i])`.
///
/// # Safety
/// The pointers must be valid for `len` elements; `out` may alias `a`.
#[inline(always)]
pub unsafe fn unary_with<T: Element, V: Vector<T>>(op: Unary, out: *mut T, a: *const T, len: usize) {
    unsafe {
        match op {
            Unary::Neg => map1::<T, V>(out, a, len, |x| -x),
            Unary::Abs => map1::<T, V>(out, a, len, V::abs),
            Unary::Sqrt => map1::<T, V>(out, a, len, V::sqrt),
        }
    }
}

/// `out[i] = op(a[i], b[i])`.
///
/// # Safety
/// The pointers must be valid for `len` elements; `out` may alias an input.
#[inline(always)]
pub unsafe fn binary_with<T: Element, V: Vector<T>>(op: Binary, out: *mut T, a: *const T, b: *const T, len: usize) {
    unsafe {
        match op {
            Binary::Add => map2::<T, V>(out, a, b, len, |x, y| x + y),
            Binary::Sub => map2::<T, V>(out, a, b, len, |x, y| x - y),
            Binary::Mul => map2::<T, V>(out, a, b, len, |x, y| x * y),
            Binary::Div => map2::<T, V>(out, a, b, len, |x, y| x / y),
            Binary::Min => map2::<T, V>(out, a, b, len, V::js_min),
            Binary::Max => map2::<T, V>(out, a, b, len, V::js_max),
        }
    }
}

/// `out[i] = op(a[i], b[i], c[i])`.
///
/// # Safety
/// The pointers must be valid for `len` elements; `out` may alias an input.
#[inline(always)]
pub unsafe fn ternary_with<T: Element, V: Vector<T>>(
    op: Ternary,
    out: *mut T,
    a: *const T,
    b: *const T,
    c: *const T,
    len: usize,
) {
    unsafe {
        match op {
            Ternary::MulAdd => map3::<T, V>(out, a, b, c, len, |x, y, z| x * y + z),
            Ternary::MulSub => map3::<T, V>(out, a, b, c, len, |x, y, z| x * y - z),
        }
    }
}

macro_rules! array_kernels {
    ($t:ident) => {
        /// Whole-array kernels for one element type, with the vector width
        /// chosen by [`use_wide`].
        pub mod $t {
            use super::*;

            /// # Safety
            /// See [`unary_with`].
            pub unsafe fn unary(op: Unary, out: *mut $t, a: *const $t, len: usize) {
                with_width!($t, len, |V| unsafe { unary_with::<$t, V>(op, out, a, len) })
            }

            /// # Safety
            /// See [`binary_with`].
            pub unsafe fn binary(op: Binary, out: *mut $t, a: *const $t, b: *const $t, len: usize) {
                with_width!($t, len, |V| unsafe { binary_with::<$t, V>(op, out, a, b, len) })
            }

            /// # Safety
            /// See [`ternary_with`].
            pub unsafe fn ternary(op: Ternary, out: *mut $t, a: *const $t, b: *const $t, c: *const $t, len: usize) {
                with_width!($t, len, |V| unsafe {
                    ternary_with::<$t, V>(op, out, a, b, c, len)
                })
            }

            /// `sum(a)`, accumulated lane-wise; deterministic for a given
            /// length but not in sequential order.
            ///
            /// Reductions always use the wide vector, whatever the length:
            /// its independent lanes hide the add latency, and the summation
            /// order doesn't depend on the wide limit.
            ///
            /// # Safety
            /// `a` must be valid for `len` elements.
            pub unsafe fn sum(a: *const $t, len: usize) -> $t {
                type W = <$t as Element>::Wide;
                unsafe { accumulate1::<$t, W>(W::splat(0.0), a, len).reduce_sum() }
            }

            /// `sum(a * b)`, accumulated lane-wise without FMA, like [`sum`].
            ///
            /// # Safety
            /// The pointers must be valid for `len` elements.
            pub unsafe fn dot(a: *const $t, b: *const $t, len: usize) -> $t {
                type W = <$t as Element>::Wide;
                unsafe { accumulate2::<$t, W>(W::splat(0.0), a, b, len, |x, y| x * y).reduce_sum() }
            }
        }
    };
}

array_kernels!(f64);
array_kernels!(f32);
