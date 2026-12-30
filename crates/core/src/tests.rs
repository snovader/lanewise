use std::simd::Simd;

use crate::ops::{
    self, Binary, FloatBinary, FloatUnary, IntBinary, IntUnary, Shift, Ternary, Unary, binary_with, float_binary_with,
    float_unary_with, int_binary_with, int_unary_with, shift_with, ternary_with, unary_with,
};
use crate::vector::{Element, ElementType, FloatVector, IntVector, Vector};
use crate::vm::{MAX_BLOCK, Opcode, Program, Scratch, VERSION, VmElement, VmError};

/// Values that exercise every special case of the operations.
const SPECIAL: [f64; 14] = [
    0.0,
    -0.0,
    1.0,
    -1.0,
    1.5,
    -2.25,
    f64::NAN,
    f64::INFINITY,
    f64::NEG_INFINITY,
    5e-324,
    1e308,
    -1e-310,
    3.0,
    0.1,
];

fn data(len: usize, seed: u64) -> Vec<f64> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..len)
        .map(|i| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            if i % 5 == 0 {
                SPECIAL[(s % SPECIAL.len() as u64) as usize]
            } else {
                (s >> 11) as f64 / (1u64 << 50) as f64 - 4.0
            }
        })
        .collect()
}

/// JS `Math.min` / `Math.max` on one float type.
fn scalar_min<T: Element + PartialOrd>(a: T, b: T, bits_or: impl Fn(T, T) -> T) -> T {
    #[allow(clippy::eq_op, reason = "NaN is the value unequal to itself")]
    let is_nan = |x: T| x != x;
    if is_nan(a) || is_nan(b) {
        return if is_nan(a) { a } else { b };
    }
    if a == b {
        bits_or(a, b)
    } else if a < b {
        a
    } else {
        b
    }
}

macro_rules! scalar_ops {
    ($t:ty, $bits:ty) => {
        pub fn scalar_unary(op: Unary, a: $t) -> $t {
            match op {
                Unary::Neg => -a,
                Unary::Abs => a.abs(),
            }
        }

        pub fn scalar_float_unary(op: FloatUnary, a: $t) -> $t {
            match op {
                FloatUnary::Sqrt => a.sqrt(),
            }
        }

        pub fn scalar_float_binary(op: FloatBinary, a: $t, b: $t) -> $t {
            match op {
                FloatBinary::Div => a / b,
            }
        }

        pub fn scalar_binary(op: Binary, a: $t, b: $t) -> $t {
            match op {
                Binary::Add => a + b,
                Binary::Sub => a - b,
                Binary::Mul => a * b,
                Binary::Min => scalar_min(a, b, |x, y| <$t>::from_bits(x.to_bits() | y.to_bits())),
                Binary::Max => {
                    let neg = scalar_min(-a, -b, |x, y| <$t>::from_bits(x.to_bits() | y.to_bits()));
                    -neg
                }
            }
        }

        pub fn scalar_ternary(op: Ternary, a: $t, b: $t, c: $t) -> $t {
            match op {
                Ternary::MulAdd => a * b + c,
                Ternary::MulSub => a * b - c,
            }
        }

        pub fn same(x: $t, y: $t) -> bool {
            x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan())
        }
    };
}

mod f64_scalar {
    use super::*;
    scalar_ops!(f64, u64);
}

mod f32_scalar {
    use super::*;
    scalar_ops!(f32, u32);
}

const UNARY: [Unary; 2] = [Unary::Neg, Unary::Abs];
const BINARY: [Binary; 5] = [Binary::Add, Binary::Sub, Binary::Mul, Binary::Min, Binary::Max];
const TERNARY: [Ternary; 2] = [Ternary::MulAdd, Ternary::MulSub];

fn test_lengths() -> impl Iterator<Item = usize> {
    // Two 32-lane vectors cover every tail length, both alone and after a full vector.
    (0..=64).chain([100, 1027])
}

#[test]
fn fill_covers_only_the_requested_elements() {
    fn check<T: Element, V: Vector<T>>() {
        for len in test_lengths() {
            let mut out = vec![T::from_f64(9.0); len + 2];
            // SAFETY: the two sentinels leave len writable elements between them.
            unsafe { crate::kernels::fill::<T, V>(out.as_mut_ptr().add(1), T::from_f64(-7.0), len) };
            assert_eq!(out[0].to_f64(), 9.0);
            assert!(out[1..len + 1].iter().all(|x| x.to_f64() == -7.0));
            assert_eq!(out[len + 1].to_f64(), 9.0);
        }
    }

    fn both_widths<T: Element>() {
        check::<T, T::Wide>();
        check::<T, T::Narrow>();
    }

    both_widths::<f64>();
    both_widths::<f32>();
    both_widths::<i32>();
}

macro_rules! element_tests {
    ($name:ident, $t:ident, $scalar:ident) => {
        mod $name {
            use super::*;
            use $scalar::*;

            fn inputs(len: usize) -> [Vec<$t>; 3] {
                [1, 2, 3].map(|seed| data(len, seed).into_iter().map(|x| x as $t).collect())
            }

            fn assert_same(actual: &[$t], expected: impl Fn(usize) -> $t, what: &str) {
                for (i, &x) in actual.iter().enumerate() {
                    let e = expected(i);
                    assert!(same(x, e), "{what}: element {i}: {x:?} != {e:?}");
                }
            }

            fn elementwise<V: FloatVector<$t>>(width: &str) {
                for len in test_lengths() {
                    let [a, b, c] = inputs(len);
                    let mut out = vec![0.0 as $t; len];
                    for op in UNARY {
                        unsafe { unary_with::<$t, V>(op, out.as_mut_ptr(), a.as_ptr(), len) };
                        assert_same(
                            &out,
                            |i| scalar_unary(op, a[i]),
                            &format!("{width} {op:?} len {len}"),
                        );
                    }
                    for op in BINARY {
                        unsafe { binary_with::<$t, V>(op, out.as_mut_ptr(), a.as_ptr(), b.as_ptr(), len) };
                        assert_same(
                            &out,
                            |i| scalar_binary(op, a[i], b[i]),
                            &format!("{width} {op:?} len {len}"),
                        );
                    }
                    for op in TERNARY {
                        unsafe { ternary_with::<$t, V>(op, out.as_mut_ptr(), a.as_ptr(), b.as_ptr(), c.as_ptr(), len) };
                        assert_same(
                            &out,
                            |i| scalar_ternary(op, a[i], b[i], c[i]),
                            &format!("{width} {op:?} len {len}"),
                        );
                    }
                    let op = FloatUnary::Sqrt;
                    unsafe { float_unary_with::<$t, V>(op, out.as_mut_ptr(), a.as_ptr(), len) };
                    assert_same(
                        &out,
                        |i| scalar_float_unary(op, a[i]),
                        &format!("{width} {op:?} len {len}"),
                    );
                    let op = FloatBinary::Div;
                    unsafe { float_binary_with::<$t, V>(op, out.as_mut_ptr(), a.as_ptr(), b.as_ptr(), len) };
                    assert_same(
                        &out,
                        |i| scalar_float_binary(op, a[i], b[i]),
                        &format!("{width} {op:?} len {len}"),
                    );
                }
            }

            #[test]
            fn elementwise_wide_matches_scalar() {
                elementwise::<<$t as Element>::Wide>("wide");
            }

            #[test]
            fn elementwise_narrow_matches_scalar() {
                elementwise::<<$t as Element>::Narrow>("narrow");
            }

            #[test]
            fn min_max_follow_js_for_zeros_and_nan() {
                let v = |x: $t| Simd::<$t, 4>::splat(x);
                assert_eq!(v(0.0).js_min(v(-0.0))[0].to_bits(), (-0.0 as $t).to_bits());
                assert_eq!(v(-0.0).js_max(v(0.0))[0].to_bits(), (0.0 as $t).to_bits());
                assert!(v(1.0).js_min(v(<$t>::NAN))[0].is_nan());
                assert!(v(<$t>::NAN).js_max(v(1.0))[0].is_nan());
            }

            /// Evaluates `sqrt(a * a + b * b) * 0.5 - c` and `max(a, 1.25)`
            /// with temporaries, a constant, an in-place step and a Mov.
            fn program() -> Vec<u32> {
                // r0 = a, r1 = b, r2 = c, r3 = out, r4 = out2, r5 = 0.5,
                // r6 = 1.25, r7 = t0, r8 = t1
                let half = 0.5f64.to_bits();
                let k = 1.25f64.to_bits();
                let insns: [[u32; 5]; 6] = [
                    [Opcode::Mul as u32, 7, 0, 0, 0],
                    [Opcode::MulAdd as u32, 7, 1, 1, 7],
                    [Opcode::Sqrt as u32, 7, 7, 0, 0],
                    [Opcode::MulSub as u32, 3, 7, 5, 2],
                    [Opcode::Max as u32, 8, 0, 6, 0],
                    [Opcode::Mov as u32, 4, 8, 0, 0],
                ];
                let mut code = vec![VERSION, <$t>::TYPE as u32, 5, 2, 2, 0, insns.len() as u32];
                code.extend([half as u32, (half >> 32) as u32, k as u32, (k >> 32) as u32]);
                code.extend(insns.iter().flatten());
                code
            }

            #[test]
            fn vm_matches_scalar_for_every_block_size() {
                let program = Program::new(&program()).unwrap();
                for len in test_lengths() {
                    for block in [0, 1, 8, 100, 1024, MAX_BLOCK + 1, u32::MAX as usize, usize::MAX] {
                        let [a, b, c] = inputs(len);
                        let mut out = vec![<$t>::NAN; len];
                        let mut out2 = vec![<$t>::NAN; len];
                        let args = [
                            a.as_ptr().cast_mut(),
                            b.as_ptr().cast_mut(),
                            c.as_ptr().cast_mut(),
                            out.as_mut_ptr(),
                            out2.as_mut_ptr(),
                        ];
                        unsafe { program.run::<$t>(&args, len, block, &mut Scratch::new(), &mut []) }.unwrap();
                        let what = format!("len {len} block {block}");
                        assert_same(
                            &out,
                            |i| {
                                let s = (a[i] * a[i] + b[i] * b[i]).sqrt();
                                s * (0.5 as $t) - c[i]
                            },
                            &what,
                        );
                        assert_same(&out2, |i| scalar_binary(Binary::Max, a[i], 1.25 as $t), &what);
                    }
                }
            }

            #[test]
            fn vm_reductions_match_kernels_bit_for_bit() {
                // acc0 = sum(a * b) via Dot, acc1 = sum(a * b) via Mul + Sum.
                let code: Vec<u32> = [VERSION, <$t>::TYPE as u32, 2, 0, 1, 2, 3]
                    .into_iter()
                    .chain([
                        Opcode::Dot as u32,
                        0,
                        0,
                        1,
                        0,
                        Opcode::Mul as u32,
                        2,
                        0,
                        1,
                        0,
                        Opcode::Sum as u32,
                        1,
                        2,
                        0,
                        0,
                    ])
                    .collect();
                let program = Program::new(&code).unwrap();
                for len in [0, 1, 17, 1000, 10_000] {
                    let [a, b, _] = inputs(len);
                    let finite = |x: &$t| if x.is_finite() { *x } else { 1.0 };
                    let a: Vec<$t> = a.iter().map(finite).collect();
                    let b: Vec<$t> = b.iter().map(finite).collect();
                    let expected = unsafe { ops::$t::dot(a.as_ptr(), b.as_ptr(), len) } as f64;
                    for block in [0, 64, 1024, MAX_BLOCK + 1, u32::MAX as usize, usize::MAX] {
                        let mut accs = [0.0; 2];
                        let args = [a.as_ptr().cast_mut(), b.as_ptr().cast_mut()];
                        unsafe { program.run::<$t>(&args, len, block, &mut Scratch::new(), &mut accs) }.unwrap();
                        assert_eq!(
                            accs[0].to_bits(),
                            expected.to_bits(),
                            "dot len {len} block {block}"
                        );
                        assert_eq!(
                            accs[1].to_bits(),
                            expected.to_bits(),
                            "mul+sum len {len} block {block}"
                        );
                    }
                }
            }
        }
    };
}

element_tests!(f64_tests, f64, f64_scalar);
element_tests!(f32_tests, f32, f32_scalar);

/// Wrapping integers that exercise the extremes of every operation.
const SPECIAL_I32: [i32; 10] = [
    0,
    1,
    -1,
    2,
    i32::MIN,
    i32::MAX,
    i32::MIN + 1,
    i32::MAX - 1,
    0x0001_0000,
    -0x0001_0000,
];

fn data_i32(len: usize, seed: u64) -> Vec<i32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..len)
        .map(|i| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            match i % 4 {
                0 => SPECIAL_I32[(s % SPECIAL_I32.len() as u64) as usize],
                1 => (s >> 40) as i32 - (1 << 23),
                _ => (s >> 32) as i32,
            }
        })
        .collect()
}

/// The JS references of the design: `(a + b) | 0`, `Math.imul(a, b)` and
/// the other operations on int32 values, which wrap.
mod i32_scalar {
    use super::*;

    pub fn unary(op: Unary, a: i32) -> i32 {
        match op {
            Unary::Neg => a.wrapping_neg(),
            Unary::Abs => a.wrapping_abs(),
        }
    }

    pub fn binary(op: Binary, a: i32, b: i32) -> i32 {
        match op {
            Binary::Add => a.wrapping_add(b),
            Binary::Sub => a.wrapping_sub(b),
            Binary::Mul => a.wrapping_mul(b),
            Binary::Min => a.min(b),
            Binary::Max => a.max(b),
        }
    }

    pub fn ternary(op: Ternary, a: i32, b: i32, c: i32) -> i32 {
        match op {
            Ternary::MulAdd => a.wrapping_mul(b).wrapping_add(c),
            Ternary::MulSub => a.wrapping_mul(b).wrapping_sub(c),
        }
    }

    pub fn int_unary(op: IntUnary, a: i32) -> i32 {
        match op {
            IntUnary::Not => !a,
        }
    }

    pub fn int_binary(op: IntBinary, a: i32, b: i32) -> i32 {
        match op {
            IntBinary::And => a & b,
            IntBinary::Or => a | b,
            IntBinary::Xor => a ^ b,
        }
    }

    pub fn shift(op: Shift, a: i32, count: u32) -> i32 {
        match op {
            Shift::Shl => a.wrapping_shl(count),
            Shift::Shr => a.wrapping_shr(count),
            Shift::Shru => (a as u32).wrapping_shr(count) as i32,
        }
    }

    /// The sequential sums `s = (s + a[i]) | 0` and
    /// `s = (s + Math.imul(a[i], b[i])) | 0`.
    pub fn sum(a: &[i32]) -> i32 {
        a.iter().fold(0, |s, &x| s.wrapping_add(x))
    }

    pub fn dot(a: &[i32], b: &[i32]) -> i32 {
        a.iter().zip(b).fold(0, |s, (&x, &y)| s.wrapping_add(x.wrapping_mul(y)))
    }
}

mod i32_tests {
    use super::*;

    const INT_UNARY: [IntUnary; 1] = [IntUnary::Not];
    const INT_BINARY: [IntBinary; 3] = [IntBinary::And, IntBinary::Or, IntBinary::Xor];
    const SHIFTS: [Shift; 3] = [Shift::Shl, Shift::Shr, Shift::Shru];

    fn inputs(len: usize) -> [Vec<i32>; 3] {
        [1, 2, 3].map(|seed| data_i32(len, seed))
    }

    fn assert_same(actual: &[i32], expected: impl Fn(usize) -> i32, what: &str) {
        for (i, &x) in actual.iter().enumerate() {
            let e = expected(i);
            assert_eq!(x, e, "{what}: element {i}");
        }
    }

    fn elementwise<V: IntVector<i32>>(width: &str) {
        for len in test_lengths() {
            let [a, b, c] = inputs(len);
            let mut out = vec![0; len];
            let (o, a_, b_, c_) = (out.as_mut_ptr(), a.as_ptr(), b.as_ptr(), c.as_ptr());
            for op in UNARY {
                unsafe { unary_with::<i32, V>(op, o, a_, len) };
                assert_same(
                    &out,
                    |i| i32_scalar::unary(op, a[i]),
                    &format!("{width} {op:?} len {len}"),
                );
            }
            for op in BINARY {
                unsafe { binary_with::<i32, V>(op, o, a_, b_, len) };
                assert_same(
                    &out,
                    |i| i32_scalar::binary(op, a[i], b[i]),
                    &format!("{width} {op:?} len {len}"),
                );
            }
            for op in TERNARY {
                unsafe { ternary_with::<i32, V>(op, o, a_, b_, c_, len) };
                let expected = |i| i32_scalar::ternary(op, a[i], b[i], c[i]);
                assert_same(&out, expected, &format!("{width} {op:?} len {len}"));
            }
            for op in INT_UNARY {
                unsafe { int_unary_with::<i32, V>(op, o, a_, len) };
                assert_same(
                    &out,
                    |i| i32_scalar::int_unary(op, a[i]),
                    &format!("{width} {op:?} len {len}"),
                );
            }
            for op in INT_BINARY {
                unsafe { int_binary_with::<i32, V>(op, o, a_, b_, len) };
                let expected = |i| i32_scalar::int_binary(op, a[i], b[i]);
                assert_same(&out, expected, &format!("{width} {op:?} len {len}"));
            }
            for op in SHIFTS {
                for count in [0, 1, 7, 16, 31] {
                    unsafe { shift_with::<i32, V>(op, o, a_, count, len) };
                    let expected = |i| i32_scalar::shift(op, a[i], count);
                    assert_same(&out, expected, &format!("{width} {op:?} {count} len {len}"));
                }
            }
        }
    }

    #[test]
    fn elementwise_wide_matches_scalar() {
        elementwise::<<i32 as Element>::Wide>("wide");
    }

    #[test]
    fn elementwise_narrow_matches_scalar() {
        elementwise::<<i32 as Element>::Narrow>("narrow");
    }

    #[test]
    fn operations_wrap_at_the_extremes() {
        let v = |x: i32| Simd::<i32, 4>::splat(x);
        assert_eq!((-v(i32::MIN))[0], i32::MIN);
        assert_eq!(v(i32::MIN).abs()[0], i32::MIN);
        assert_eq!((v(i32::MAX) + v(1))[0], i32::MIN);
        assert_eq!((v(i32::MIN) - v(1))[0], i32::MAX);
        assert_eq!((v(0x1_0001) * v(0x1_0001))[0], 0x2_0001);
        assert_eq!(v(-1).shru(1)[0], i32::MAX);
        assert_eq!(v(-1).shr(31)[0], -1);
        assert_eq!(v(1).shl(31)[0], i32::MIN);
    }

    #[test]
    fn sums_wrap_and_match_the_sequential_sum() {
        for len in [0, 1, 17, 31, 32, 33, 1000, 10_000] {
            let [a, b, _] = inputs(len);
            let sum = unsafe { ops::i32::sum(a.as_ptr(), len) };
            let dot = unsafe { ops::i32::dot(a.as_ptr(), b.as_ptr(), len) };
            assert_eq!(sum, i32_scalar::sum(&a), "sum len {len}");
            assert_eq!(dot, i32_scalar::dot(&a, &b), "dot len {len}");
        }
        let overflows = [i32::MAX, 1, i32::MAX, 2];
        assert_eq!(unsafe { ops::i32::sum(overflows.as_ptr(), 4) }, 1);
    }

    /// Evaluates `((a * b + c) >>> 3) ^ 0xff000000` and `~min(a, -5) << 4`
    /// with temporaries, constants and a Mov, and `sum(a * b)` and `sum(a)`.
    fn program() -> Vec<u32> {
        // r0 = a, r1 = b, r2 = c, r3 = out, r4 = out2, r5 = 0xff000000 | 0,
        // r6 = -5, r7 = t0, r8 = t1
        let mask = f64::from(0xff00_0000_u32 as i32).to_bits();
        let k = (-5f64).to_bits();
        let insns: [[u32; 5]; 9] = [
            [Opcode::MulAdd as u32, 7, 0, 1, 2],
            [Opcode::Shru as u32, 7, 7, 3, 0],
            [Opcode::Xor as u32, 3, 7, 5, 0],
            [Opcode::Min as u32, 8, 0, 6, 0],
            [Opcode::Not as u32, 8, 8, 0, 0],
            [Opcode::Shl as u32, 8, 8, 4, 0],
            [Opcode::Mov as u32, 4, 8, 0, 0],
            [Opcode::Dot as u32, 0, 0, 1, 0],
            [Opcode::Sum as u32, 1, 0, 0, 0],
        ];
        let mut code = vec![VERSION, ElementType::I32 as u32, 5, 2, 2, 2, insns.len() as u32];
        code.extend([mask as u32, (mask >> 32) as u32, k as u32, (k >> 32) as u32]);
        code.extend(insns.iter().flatten());
        code
    }

    #[test]
    fn vm_matches_scalar_for_every_block_size() {
        let program = Program::new(&program()).unwrap();
        for len in test_lengths().chain([10_000]) {
            for block in [0, 1, 8, 100, 1024, MAX_BLOCK + 1, usize::MAX] {
                let [a, b, c] = inputs(len);
                let mut out = vec![0; len];
                let mut out2 = vec![0; len];
                let mut accs = [f64::NAN; 2];
                let args = [
                    a.as_ptr().cast_mut(),
                    b.as_ptr().cast_mut(),
                    c.as_ptr().cast_mut(),
                    out.as_mut_ptr(),
                    out2.as_mut_ptr(),
                ];
                unsafe { program.run::<i32>(&args, len, block, &mut Scratch::new(), &mut accs) }.unwrap();
                let what = format!("len {len} block {block}");
                assert_same(
                    &out,
                    |i| ((a[i].wrapping_mul(b[i]).wrapping_add(c[i]) as u32 >> 3) as i32) ^ (0xff00_0000_u32 as i32),
                    &what,
                );
                assert_same(&out2, |i| !a[i].min(-5) << 4, &what);
                assert_eq!(accs[0], f64::from(i32_scalar::dot(&a, &b)), "dot {what}");
                assert_eq!(accs[1], f64::from(i32_scalar::sum(&a)), "sum {what}");
            }
        }
    }
}

fn header(element_type: ElementType, n_args: u32, n_consts: u32, n_temps: u32, n_accs: u32) -> Vec<u32> {
    vec![VERSION, element_type as u32, n_args, n_consts, n_temps, n_accs]
}

fn code(
    element_type: ElementType,
    n_args: u32,
    n_consts: u32,
    n_temps: u32,
    n_accs: u32,
    insns: &[[u32; 5]],
) -> Vec<u32> {
    let mut code = header(element_type, n_args, n_consts, n_temps, n_accs);
    code.push(insns.len() as u32);
    code.extend(std::iter::repeat_n(0, 2 * n_consts as usize));
    code.extend(insns.iter().flatten());
    code
}

/// A program with these constants and no instructions.
fn constants(element_type: ElementType, values: &[f64]) -> Vec<u32> {
    let mut code = header(element_type, 1, values.len() as u32, 0, 0);
    code.push(0);
    for value in values {
        let bits = value.to_bits();
        code.extend([bits as u32, (bits >> 32) as u32]);
    }
    code
}

#[test]
fn rejects_invalid_programs() {
    use ElementType::F64;
    let err = |code: Vec<u32>| Program::new(&code).unwrap_err();
    assert_eq!(err(vec![VERSION, 0, 1]), VmError::Truncated);
    assert_eq!(err(vec![1, 0, 0, 0, 0, 0, 0]), VmError::UnsupportedVersion);
    assert_eq!(err(vec![VERSION, 3, 0, 0, 0, 0, 0]), VmError::UnsupportedElementType);
    assert_eq!(
        err(code(F64, 2, 0, 0, 0, &[[Opcode::Add as u32, 2, 0, 1, 0]])),
        VmError::BadRegister
    );
    assert_eq!(
        err(code(F64, 2, 1, 0, 0, &[[Opcode::Add as u32, 2, 0, 1, 0]])),
        VmError::ConstantDestination
    );
    assert_eq!(err(code(F64, 2, 0, 0, 0, &[[99, 0, 0, 1, 0]])), VmError::BadOpcode);
    assert_eq!(
        err(code(F64, 2, 0, 0, 1, &[[Opcode::Sum as u32, 1, 0, 0, 0]])),
        VmError::BadRegister
    );
    assert_eq!(err(code(F64, 40, 0, 30, 0, &[])), VmError::TooManyRegisters);
    // Counts whose sum wraps a 32-bit usize, as on wasm32
    assert_eq!(
        err(vec![VERSION, 0, u32::MAX, 1, 0, 0, 0, 0, 0]),
        VmError::TooManyRegisters
    );
    assert_eq!(err(vec![VERSION, 0, 1, 0, u32::MAX, 0, 0]), VmError::TooManyRegisters);
    let mut truncated = code(F64, 2, 0, 0, 0, &[[Opcode::Add as u32, 1, 0, 1, 0]]);
    truncated.pop();
    assert_eq!(err(truncated), VmError::Truncated);
}

#[test]
fn accepts_each_opcode_only_for_its_family() {
    let float_only = [Opcode::Sqrt, Opcode::Div];
    let int_only = [
        Opcode::And,
        Opcode::Or,
        Opcode::Xor,
        Opcode::Not,
        Opcode::Shl,
        Opcode::Shr,
        Opcode::Shru,
    ];
    let program =
        |element_type, opcode: Opcode| Program::new(&code(element_type, 2, 0, 0, 0, &[[opcode as u32, 1, 0, 0, 0]]));
    for element_type in [ElementType::F64, ElementType::F32] {
        for opcode in float_only {
            assert!(program(element_type, opcode).is_ok(), "{element_type:?} {opcode:?}");
        }
        for opcode in int_only {
            let err = program(element_type, opcode).unwrap_err();
            assert_eq!(err, VmError::OpcodeForOtherType, "{element_type:?} {opcode:?}");
        }
        // The family first, before a count that would be out of range
        for opcode in [Opcode::Shl, Opcode::Shr, Opcode::Shru] {
            let shift = code(element_type, 2, 0, 0, 0, &[[opcode as u32, 1, 0, 32, 0]]);
            let err = Program::new(&shift).unwrap_err();
            assert_eq!(err, VmError::OpcodeForOtherType, "{element_type:?} {opcode:?}");
        }
    }
    for opcode in float_only {
        let err = program(ElementType::I32, opcode).unwrap_err();
        assert_eq!(err, VmError::OpcodeForOtherType, "{opcode:?}");
    }
    for opcode in int_only {
        assert!(program(ElementType::I32, opcode).is_ok(), "{opcode:?}");
    }
}

#[test]
fn takes_a_shift_count_from_0_to_31_rather_than_a_register() {
    let shift = |count| {
        Program::new(&code(
            ElementType::I32,
            2,
            0,
            0,
            0,
            &[[Opcode::Shl as u32, 1, 0, count, 0]],
        ))
    };
    assert!(shift(31).is_ok());
    assert_eq!(shift(32).unwrap_err(), VmError::BadShiftCount);
    assert_eq!(shift(u32::MAX).unwrap_err(), VmError::BadShiftCount);
}

#[test]
fn takes_only_exact_constants_for_i32() {
    use ElementType::{F32, F64, I32};
    let exact = [0.0, 1.0, -1.0, 2_147_483_647.0, -2_147_483_648.0];
    let inexact = [-0.0, 0.5, 2_147_483_648.0, -2_147_483_649.0, f64::NAN, f64::INFINITY];
    assert!(Program::new(&constants(I32, &exact)).is_ok());
    for value in inexact {
        let err = Program::new(&constants(I32, &[1.0, value])).unwrap_err();
        assert_eq!(err, VmError::InexactConstant, "{value}");
    }
    for element_type in [F64, F32] {
        assert!(Program::new(&constants(element_type, &inexact)).is_ok());
    }
}

#[test]
fn run_checks_element_type_and_argument_count() {
    let program = Program::new(&code(ElementType::F64, 2, 0, 0, 0, &[[Opcode::Add as u32, 1, 0, 1, 0]])).unwrap();
    let args = [core::ptr::null_mut::<f64>()];
    assert_eq!(
        unsafe { program.run(&args, 0, 0, &mut Scratch::new(), &mut []) },
        Err(VmError::WrongArgumentCount)
    );
    let args = [core::ptr::null_mut::<i32>(); 2];
    assert_eq!(
        unsafe { program.run(&args, 0, 0, &mut Scratch::new(), &mut []) },
        Err(VmError::WrongElementType)
    );
}

/// `out = a * 3 + -2` and `sum(a * 3)`, through a temporary, with two
/// constants and an accumulator: three scratch blocks.
fn scratch_program(element_type: ElementType) -> Program {
    // r0 = a, r1 = out, r2 = 3, r3 = -2, r4 = t0
    let mut code = header(element_type, 2, 2, 1, 1);
    code.push(3);
    for value in [3f64, -2.0] {
        let bits = value.to_bits();
        code.extend([bits as u32, (bits >> 32) as u32]);
    }
    code.extend(
        [
            [Opcode::Mul as u32, 4, 0, 2, 0],
            [Opcode::Add as u32, 1, 4, 3, 0],
            [Opcode::Sum as u32, 0, 4, 0, 0],
        ]
        .iter()
        .flatten(),
    );
    Program::new(&code).unwrap()
}

/// Small integers, whose products and sums every element type holds exactly,
/// so that the three types' results are the same numbers.
fn small_integers(len: usize) -> Vec<f64> {
    (0..len).map(|i| (i % 17) as f64 - 8.0).collect()
}

/// Runs [`scratch_program`] on `T` with a fresh scratch, and gives the
/// output, the sum and the scratch's bytes.
fn run_with_fresh_scratch<T: VmElement>(len: usize, block: usize) -> (Vec<f64>, f64, usize) {
    let program = scratch_program(T::TYPE);
    let a: Vec<T> = small_integers(len).into_iter().map(T::from_f64).collect();
    let mut out = vec![T::default(); len];
    let mut scratch = Scratch::new();
    let mut accs = [f64::NAN];
    let args = [a.as_ptr().cast_mut(), out.as_mut_ptr()];
    unsafe { program.run::<T>(&args, len, block, &mut scratch, &mut accs) }.unwrap();
    (out.into_iter().map(T::to_f64).collect(), accs[0], scratch.bytes())
}

/// The bytes of scratch that a run over `len` elements with an explicit
/// `block` takes: a wide vector per accumulator, and three blocks of no more
/// elements than the run takes at once, rounded up to whole wide vectors,
/// and 8 bytes to align them for v128.
fn scratch_needed<T: Element>(len: usize, block: usize) -> usize {
    let lanes = <T::Wide as Vector<T>>::LANES;
    (lanes + 3 * block.min(MAX_BLOCK).min(len.max(1)).next_multiple_of(lanes)) * size_of::<T>() + 8
}

fn check_scratch_scales_with_the_run<T: VmElement>() {
    let lanes = <T::Wide as Vector<T>>::LANES;
    let lengths = [
        0,
        1,
        lanes - 1,
        lanes,
        lanes + 1,
        3 * lanes,
        100,
        1000,
        1027,
        MAX_BLOCK + 3,
    ];
    for len in lengths {
        let expected_out: Vec<f64> = small_integers(len).iter().map(|x| x * 3.0 - 2.0).collect();
        let expected_sum: f64 = small_integers(len).iter().map(|x| x * 3.0).sum();
        for block in [0, 1, 64, 100, 1024, MAX_BLOCK, usize::MAX] {
            let what = format!("{:?} len {len} block {block}", T::TYPE);
            let (out, sum, scratch) = run_with_fresh_scratch::<T>(len, block);
            assert_eq!(out, expected_out, "{what}");
            assert_eq!(sum, expected_sum, "{what}");
            if block == 0 {
                // An automatic block is the run's length, rounded, up to 128
                // elements at least, and keeps the blocks within 32 KiB.
                if len <= 128 {
                    assert_eq!(scratch, scratch_needed::<T>(len, MAX_BLOCK), "{what}");
                }
                assert!(scratch - lanes * size_of::<T>() - 8 <= 32 * 1024, "{what}");
            } else {
                assert_eq!(scratch, scratch_needed::<T>(len, block), "{what}");
            }
        }
    }
}

#[test]
fn scratch_scales_with_the_run_rather_than_the_block() {
    check_scratch_scales_with_the_run::<f64>();
    check_scratch_scales_with_the_run::<f32>();
    check_scratch_scales_with_the_run::<i32>();
}

#[test]
fn scratch_holds_16_elements_of_constants_for_a_run_of_16() {
    // The audit's case: two f64 constants, at a block of 65,536, took 1 MiB.
    let (_, _, scratch) = run_with_fresh_scratch::<f64>(16, MAX_BLOCK);
    assert_eq!(scratch, (16 + 3 * 16) * 8 + 8);
}

#[test]
fn kept_scratch_grows_for_a_longer_run_and_is_kept_for_a_shorter_one() {
    let program = scratch_program(ElementType::F64);
    let mut scratch = Scratch::new();
    let mut bytes_seen = Vec::new();
    for len in [16, 1000, 16, 0, 5000, 1] {
        let a = small_integers(len);
        let mut out = vec![0.0; len];
        let mut accs = [f64::NAN];
        let args = [a.as_ptr().cast_mut(), out.as_mut_ptr()];
        unsafe { program.run::<f64>(&args, len, MAX_BLOCK, &mut scratch, &mut accs) }.unwrap();
        let expected: Vec<f64> = a.iter().map(|x| x * 3.0 - 2.0).collect();
        assert_eq!(out, expected, "len {len}");
        assert_eq!(accs[0], a.iter().map(|x| x * 3.0).sum::<f64>(), "len {len}");
        bytes_seen.push(scratch.bytes());
    }
    let longest = |len| scratch_needed::<f64>(len, MAX_BLOCK);
    assert_eq!(
        bytes_seen,
        [
            longest(16),
            longest(1000),
            longest(1000),
            longest(1000),
            longest(5000),
            longest(5000)
        ]
    );
}

#[test]
fn a_program_without_scratch_blocks_or_accumulators_allocates_no_scratch() {
    // out = a * b + c, which lays out nothing
    let program = Program::new(&code(
        ElementType::F64,
        4,
        0,
        0,
        0,
        &[[Opcode::MulAdd as u32, 3, 0, 1, 2]],
    ))
    .unwrap();
    for len in [0, 1, 16, 1000] {
        for block in [0, MAX_BLOCK] {
            let [a, b, c] = [1.5, 2.0, -0.5].map(|x| vec![x; len]);
            let mut out = vec![f64::NAN; len];
            let mut scratch = Scratch::new();
            let args = [
                a.as_ptr().cast_mut(),
                b.as_ptr().cast_mut(),
                c.as_ptr().cast_mut(),
                out.as_mut_ptr(),
            ];
            unsafe { program.run::<f64>(&args, len, block, &mut scratch, &mut []) }.unwrap();
            assert_eq!(out, vec![2.5; len], "len {len} block {block}");
            assert_eq!(scratch.bytes(), 0, "len {len} block {block}");
        }
    }
}

#[test]
fn every_type_gives_the_same_results_with_a_capped_block() {
    for len in [0, 1, 15, 16, 17, 33, 1027, MAX_BLOCK + 3] {
        for block in [0, 64, MAX_BLOCK] {
            let f64_run = run_with_fresh_scratch::<f64>(len, block);
            let f32_run = run_with_fresh_scratch::<f32>(len, block);
            let i32_run = run_with_fresh_scratch::<i32>(len, block);
            assert_eq!(f64_run.0, f32_run.0, "f32 len {len} block {block}");
            assert_eq!(f64_run.0, i32_run.0, "i32 len {len} block {block}");
            assert_eq!(f64_run.1, f32_run.1, "f32 sum len {len} block {block}");
            assert_eq!(f64_run.1, i32_run.1, "i32 sum len {len} block {block}");
        }
    }
}

#[test]
fn scratch_is_aligned_for_v128_at_every_size() {
    fn check<T: Element>(scratch: &mut Scratch, len: usize) {
        // As a run does: room is made only when it falls short
        if !scratch.holds(len * size_of::<T>()) {
            scratch.make_room::<T>(len, 0, 0, || len);
        }
        assert!(scratch.holds(len * size_of::<T>()), "{len}");
        let p = scratch.base::<T>();
        assert_eq!(p.addr() % 16, 0, "{len} of {}", size_of::<T>());
        assert!(scratch.bytes() >= len * size_of::<T>(), "{len} of {}", size_of::<T>());
    }
    let mut scratch = Scratch::new();
    check::<f64>(&mut scratch, 0);
    assert_eq!(scratch.bytes(), 0);
    // Growing step by step moves the buffer to wherever the allocator has room
    for len in (1..2000).step_by(37) {
        check::<f64>(&mut scratch, len);
        check::<f32>(&mut scratch, 3 * len);
        check::<i32>(&mut scratch, 5 * len);
    }
}

#[test]
fn an_element_types_size_is_its_elements() {
    assert_eq!(ElementType::F64.size(), size_of::<f64>());
    assert_eq!(ElementType::F32.size(), size_of::<f32>());
    assert_eq!(ElementType::I32.size(), size_of::<i32>());
}

/// Runs [`scratch_program`] on `f64` over `len` elements with a kept
/// scratch, checks its results, and gives the scratch's bytes.
fn run_with_kept_scratch(program: &Program, scratch: &mut Scratch, len: usize, block: usize) -> usize {
    let a = small_integers(len);
    let mut out = vec![0.0; len];
    let mut accs = [f64::NAN];
    let args = [a.as_ptr().cast_mut(), out.as_mut_ptr()];
    unsafe { program.run::<f64>(&args, len, block, scratch, &mut accs) }.unwrap();
    let expected: Vec<f64> = a.iter().map(|x| x * 3.0 - 2.0).collect();
    assert_eq!(out, expected, "len {len} block {block}");
    assert_eq!(
        accs[0],
        a.iter().map(|x| x * 3.0).sum::<f64>(),
        "len {len} block {block}"
    );
    scratch.bytes()
}

#[test]
fn a_longer_run_takes_the_blocks_that_the_scratch_holds_rather_than_grow_it() {
    // The reviews' case: grown for 65,536 elements after 65,520, the scratch
    // was reallocated beside an array, or doubled
    let program = scratch_program(ElementType::F64);
    let mut scratch = Scratch::new();
    let held = run_with_kept_scratch(&program, &mut scratch, MAX_BLOCK - 16, MAX_BLOCK);
    assert_eq!(held, scratch_needed::<f64>(MAX_BLOCK - 16, MAX_BLOCK));
    for len in [MAX_BLOCK, MAX_BLOCK + 3, 5 * MAX_BLOCK] {
        assert_eq!(
            run_with_kept_scratch(&program, &mut scratch, len, MAX_BLOCK),
            held,
            "len {len}"
        );
    }
}

#[test]
fn a_longer_run_within_32_kib_of_blocks_grows_the_scratch() {
    // Run on held blocks, a run within them made room on every call: on 32
    // elements after one on 16, that took 1.15× as long
    let program = scratch_program(ElementType::F64);
    // An automatic block of three f64 blocks within 32 KiB is 1,024
    for (block, shorter, longer) in [(MAX_BLOCK, 16, 32), (MAX_BLOCK, 640, 1024), (0, 1008, 1024)] {
        let mut scratch = Scratch::new();
        let held = run_with_kept_scratch(&program, &mut scratch, shorter, block);
        let grown = run_with_kept_scratch(&program, &mut scratch, longer, block);
        assert!(grown > held, "{shorter} then {longer} at block {block}");
        assert!(
            grown >= scratch_needed::<f64>(longer, block),
            "{shorter} then {longer} at block {block}"
        );
    }
}

#[test]
fn a_run_on_the_held_blocks_gives_the_results_of_its_own() {
    // out = a * 3 + -2 and sum(a * 3), on numbers whose sum rounds
    let program = scratch_program(ElementType::F64);
    let run = |scratch: &mut Scratch, a: &[f64]| {
        let mut out = vec![0.0; a.len()];
        let mut accs = [f64::NAN];
        let args = [a.as_ptr().cast_mut(), out.as_mut_ptr()];
        unsafe { program.run::<f64>(&args, a.len(), MAX_BLOCK, scratch, &mut accs) }.unwrap();
        (out, accs[0].to_bits())
    };
    for (held, len) in [(2000, 3999), (4096, 8000), (20_000, 39_000)] {
        let a: Vec<f64> = (0..len).map(|i| (i as f64 * 0.37).sin() * 1e3).collect();
        let alone = run(&mut Scratch::new(), &a);
        let mut scratch = Scratch::new();
        run(&mut scratch, &a[..held]);
        let bytes = scratch.bytes();
        assert_eq!(run(&mut scratch, &a), alone, "held {held} len {len}");
        assert_eq!(scratch.bytes(), bytes, "held {held} len {len}");
    }
}

#[test]
fn scratch_grows_a_few_times_for_lengths_that_rise_step_by_step() {
    let program = scratch_program(ElementType::F64);
    let mut scratch = Scratch::new();
    let mut sizes = Vec::new();
    for len in (16..=8192).step_by(16) {
        let bytes = run_with_kept_scratch(&program, &mut scratch, len, MAX_BLOCK);
        if sizes.last() != Some(&bytes) {
            sizes.push(bytes);
        }
    }
    // From 520 bytes, doubling to 266,240 for the 196,744 of the longest: 10
    // sizes, where growing by each step's need took 512
    assert!(sizes.len() <= 11, "{sizes:?}");
    assert!(
        *sizes.last().unwrap() <= 2 * scratch_needed::<f64>(8192, MAX_BLOCK),
        "{sizes:?}"
    );
}
