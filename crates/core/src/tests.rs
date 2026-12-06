use std::simd::Simd;

use crate::ops::{self, Binary, Ternary, Unary, binary_with, ternary_with, unary_with};
use crate::vector::{Element, Vector};
use crate::vm::{MAX_BLOCK, Opcode, Program, VERSION, VmError};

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

/// JS `Math.min` / `Math.max` on one element type.
fn scalar_min<T: Element + PartialOrd>(a: T, b: T, bits_or: impl Fn(T, T) -> T) -> T {
    if a.is_nan() || b.is_nan() {
        return if a.is_nan() { a } else { b };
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
                Unary::Sqrt => a.sqrt(),
            }
        }

        pub fn scalar_binary(op: Binary, a: $t, b: $t) -> $t {
            match op {
                Binary::Add => a + b,
                Binary::Sub => a - b,
                Binary::Mul => a * b,
                Binary::Div => a / b,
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

const UNARY: [Unary; 3] = [Unary::Neg, Unary::Abs, Unary::Sqrt];
const BINARY: [Binary; 6] = [
    Binary::Add,
    Binary::Sub,
    Binary::Mul,
    Binary::Div,
    Binary::Min,
    Binary::Max,
];
const TERNARY: [Ternary; 2] = [Ternary::MulAdd, Ternary::MulSub];
const LENGTHS: [usize; 8] = [0, 1, 3, 16, 31, 64, 100, 1027];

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

            fn elementwise<V: Vector<$t>>(width: &str) {
                for len in LENGTHS {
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
                let mut code = vec![VERSION, 5, 2, 2, 0, insns.len() as u32];
                code.extend([half as u32, (half >> 32) as u32, k as u32, (k >> 32) as u32]);
                code.extend(insns.iter().flatten());
                code
            }

            #[test]
            fn vm_matches_scalar_for_every_block_size() {
                let program = Program::new(&program()).unwrap();
                for len in LENGTHS {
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
                        unsafe { program.run::<$t>(&args, len, block, &mut Vec::new(), &mut []) }.unwrap();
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
                let code: Vec<u32> = [VERSION, 2, 0, 1, 2, 3]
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
                        unsafe { program.run::<$t>(&args, len, block, &mut Vec::new(), &mut accs) }.unwrap();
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

fn header(n_args: u32, n_consts: u32, n_temps: u32, n_accs: u32, insns: &[[u32; 5]]) -> Vec<u32> {
    let mut code = vec![VERSION, n_args, n_consts, n_temps, n_accs, insns.len() as u32];
    code.extend(std::iter::repeat_n(0, 2 * n_consts as usize));
    code.extend(insns.iter().flatten());
    code
}

#[test]
fn rejects_invalid_programs() {
    let err = |code: Vec<u32>| Program::new(&code).unwrap_err();
    assert_eq!(err(vec![VERSION, 1]), VmError::Truncated);
    assert_eq!(err(vec![99, 0, 0, 0, 0, 0]), VmError::UnsupportedVersion);
    assert_eq!(
        err(header(2, 0, 0, 0, &[[Opcode::Add as u32, 2, 0, 1, 0]])),
        VmError::BadRegister
    );
    assert_eq!(
        err(header(2, 1, 0, 0, &[[Opcode::Add as u32, 2, 0, 1, 0]])),
        VmError::ConstantDestination
    );
    assert_eq!(err(header(2, 0, 0, 0, &[[99, 0, 0, 1, 0]])), VmError::BadOpcode);
    assert_eq!(
        err(header(2, 0, 0, 1, &[[Opcode::Sum as u32, 1, 0, 0, 0]])),
        VmError::BadRegister
    );
    assert_eq!(err(header(40, 0, 30, 0, &[])), VmError::TooManyRegisters);
    // Counts whose sum wraps a 32-bit usize, as on wasm32
    assert_eq!(
        err(vec![VERSION, u32::MAX, 1, 0, 0, 0, 0, 0]),
        VmError::TooManyRegisters
    );
    assert_eq!(err(vec![VERSION, 1, 0, u32::MAX, 0, 0]), VmError::TooManyRegisters);
    let mut truncated = header(2, 0, 0, 0, &[[Opcode::Add as u32, 1, 0, 1, 0]]);
    truncated.pop();
    assert_eq!(err(truncated), VmError::Truncated);
}

#[test]
fn run_checks_argument_count() {
    let program = Program::new(&header(2, 0, 0, 0, &[[Opcode::Add as u32, 1, 0, 1, 0]])).unwrap();
    let args = [core::ptr::null_mut::<f64>()];
    assert_eq!(
        unsafe { program.run(&args, 0, 0, &mut Vec::new(), &mut []) },
        Err(VmError::WrongArgumentCount)
    );
}
