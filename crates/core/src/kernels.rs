//! Loops over raw pointers, generic over the vector type.
//!
//! Kernels take raw pointers so that callers can hand over WASM linear memory
//! and so that an output may alias an input: element-wise kernels read lane
//! `i` of every input before writing lane `i` of the output.
//!
//! Scalar tails run the same vector operation on splatted values, so they
//! round exactly like the vector body.
//!
//! In the map loops, `i` is the exclusive end of the next vector. Subtract
//! one vector width on exit to recover the first scalar index. With the
//! pinned LLVM this gives the narrow VM fewer zero assignments and smaller
//! floating-point loops. See results/map-vector-ends.txt.

use crate::vector::{Element, Vector};

// After the full vectors, len - i equals len % V::LANES. The remainder
// tells LLVM that a narrow tail cannot fill another v128. A wide tail can
// fill several, so keep the loop that LLVM vectorizes for len - i.
#[inline(always)]
fn tail_len<T: Element, V: Vector<T>>(len: usize, i: usize) -> usize {
    if V::LANES == T::Narrow::LANES {
        len % V::LANES
    } else {
        len - i
    }
}

/// `out[i] = f(a[i])`.
///
/// # Safety
/// The pointers must be valid for `len` elements; `out` may alias `a`.
#[inline(always)]
pub unsafe fn map1<T: Element, V: Vector<T>>(out: *mut T, a: *const T, len: usize, f: impl Fn(V) -> V) {
    let mut i = V::LANES;
    // SAFETY: Each vector ends at or before len. The scalar tail starts
    // at the end of the last full vector, or at zero when none fit.
    // Each load precedes the store to the same position if out aliases a.
    unsafe {
        while i <= len {
            let start = i - V::LANES;
            f(V::load(a.add(start))).store(out.add(start));
            i += V::LANES;
        }

        i -= V::LANES;
        #[rustc_unroll(never)]
        for _ in 0..tail_len::<T, V>(len, i) {
            *out.add(i) = f(V::splat(*a.add(i))).first();
            i += 1;
        }
    }
}

/// `out[i] = f(a[i], b[i])`.
///
/// # Safety
/// The pointers must be valid for `len` elements; `out` may alias an input.
#[inline(always)]
pub unsafe fn map2<T: Element, V: Vector<T>>(out: *mut T, a: *const T, b: *const T, len: usize, f: impl Fn(V, V) -> V) {
    let mut i = V::LANES;
    // SAFETY: Each vector ends at or before len. The scalar tail starts
    // at the end of the last full vector, or at zero when none fit.
    // Both inputs are read before a store can overwrite either one.
    unsafe {
        while i <= len {
            let start = i - V::LANES;
            f(V::load(a.add(start)), V::load(b.add(start))).store(out.add(start));
            i += V::LANES;
        }

        i -= V::LANES;
        #[rustc_unroll(never)]
        for _ in 0..tail_len::<T, V>(len, i) {
            *out.add(i) = f(V::splat(*a.add(i)), V::splat(*b.add(i))).first();
            i += 1;
        }
    }
}

/// `out[i] = f(a[i], b[i], c[i])`.
///
/// # Safety
/// The pointers must be valid for `len` elements; `out` may alias an input.
#[inline(always)]
pub unsafe fn map3<T: Element, V: Vector<T>>(
    out: *mut T,
    a: *const T,
    b: *const T,
    c: *const T,
    len: usize,
    f: impl Fn(V, V, V) -> V,
) {
    let mut i = V::LANES;
    // SAFETY: Each vector ends at or before len. The scalar tail starts
    // at the end of the last full vector, or at zero when none fit.
    // All three inputs are read before a store can overwrite one of them.
    unsafe {
        while i <= len {
            let start = i - V::LANES;
            f(V::load(a.add(start)), V::load(b.add(start)), V::load(c.add(start))).store(out.add(start));
            i += V::LANES;
        }

        i -= V::LANES;
        #[rustc_unroll(never)]
        for _ in 0..tail_len::<T, V>(len, i) {
            *out.add(i) = f(V::splat(*a.add(i)), V::splat(*b.add(i)), V::splat(*c.add(i))).first();
            i += 1;
        }
    }
}

/// Adds `f(a[i], b[i])` lane-wise into `acc`; tail elements go to lane 0.
///
/// The accumulator stays a vector so that the VM can carry it across blocks:
/// a blocked reduction then sums in the same order as an unblocked one when
/// the block size is a multiple of the lane count.
///
/// # Safety
/// The pointers must be valid for `len` elements.
#[inline(always)]
pub unsafe fn accumulate2<T: Element, V: Vector<T>>(
    mut acc: V,
    a: *const T,
    b: *const T,
    len: usize,
    f: impl Fn(V, V) -> V,
) -> V {
    let mut i = 0;
    unsafe {
        while i + V::LANES <= len {
            acc = acc + f(V::load(a.add(i)), V::load(b.add(i)));
            i += V::LANES;
        }
        while i < len {
            let term = f(V::splat(*a.add(i)), V::splat(*b.add(i)));
            acc.set_first((V::splat(acc.first()) + term).first());
            i += 1;
        }
    }
    acc
}

/// Adds `a[i]` lane-wise into `acc`; tail elements go to lane 0.
///
/// # Safety
/// `a` must be valid for `len` elements.
#[inline(always)]
pub unsafe fn accumulate1<T: Element, V: Vector<T>>(mut acc: V, a: *const T, len: usize) -> V {
    let mut i = 0;
    unsafe {
        while i + V::LANES <= len {
            acc = acc + V::load(a.add(i));
            i += V::LANES;
        }
        while i < len {
            acc.set_first((V::splat(acc.first()) + V::splat(*a.add(i))).first());
            i += 1;
        }
    }
    acc
}

/// Fills `out[..len]` with `value`.
///
/// # Safety
/// `out` must be valid for `len` writes.
#[inline(always)]
pub unsafe fn fill<T: Element, V: Vector<T>>(out: *mut T, value: T, len: usize) {
    let v = V::splat(value);
    // VM blocks are whole vectors. This bound lets LLVM remove the
    // scalar loop there, while other lengths still get their tail.
    let end = len - len % V::LANES;
    let mut i = 0;
    // SAFETY: end is a multiple of the lane count no greater than len.
    // The full vectors and scalar tail cover exactly 0..len.
    unsafe {
        #[rustc_unroll(never)]
        while i < end {
            v.store(out.add(i));
            i += V::LANES;
        }
        while i < len {
            *out.add(i) = value;
            i += 1;
        }
    }
}
