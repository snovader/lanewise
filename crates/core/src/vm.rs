//! A chunked bytecode VM in the numexpr style: one call evaluates a whole
//! expression block by block, so intermediates live in scratch buffers that
//! stay in L1 instead of full-length temporaries.
//!
//! Program layout, as `u32` words:
//!
//! ```text
//! [VERSION, n_args, n_consts, n_temps, n_accs, n_insns,
//!  constants as (low, high) words of f64 bits * n_consts,
//!  (opcode, dst, a, b, c) * n_insns]
//! ```
//!
//! Registers `0..n_args` are caller arrays, inputs and outputs alike, indexed
//! at the current block. The next `n_consts` registers hold constants
//! broadcast to a block, rounded to the element type; the next `n_temps` are
//! scratch blocks. Reductions name an accumulator `0..n_accs` as `dst`.
//! Operands an instruction doesn't use must still name a valid register.

use crate::kernels::{accumulate1, accumulate2, fill, map1};
use crate::ops::{Binary, Ternary, Unary, binary_with, ternary_with, unary_with, use_wide};
use crate::vector::{Element, Vector};

pub const VERSION: u32 = 1;
pub const MAX_REGS: usize = 64;
pub const MAX_ACCS: usize = 16;
const HEADER_WORDS: usize = 6;
const INSN_WORDS: usize = 5;

/// Scratch blocks for constants and temporaries share this budget when the
/// caller asks for an automatic block size: half the 64 KiB L1D of small
/// cores, leaving room for the input blocks.
const AUTO_BLOCK_BYTES: usize = 32 * 1024;
const MIN_AUTO_BLOCK: usize = 128;
const MAX_AUTO_BLOCK: usize = 1024;
/// The largest block, in elements, shared with the TypeScript compiler. Larger
/// requests are clamped to it, which keeps `blocks * block` far from
/// overflowing a 32-bit `usize`, and the scratch buffer within 32 MiB.
pub const MAX_BLOCK: usize = 1 << 16;

/// Opcodes, shared with the TypeScript compiler.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Opcode {
    Mov = 0,
    Neg = 1,
    Abs = 2,
    Sqrt = 3,
    Add = 4,
    Sub = 5,
    Mul = 6,
    Div = 7,
    Min = 8,
    Max = 9,
    MulAdd = 10,
    MulSub = 11,
    Sum = 12,
    Dot = 13,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum VmError {
    UnsupportedVersion = 1,
    Truncated = 2,
    TooManyRegisters = 3,
    TooManyAccumulators = 4,
    BadOpcode = 5,
    BadRegister = 6,
    ConstantDestination = 7,
    WrongArgumentCount = 8,
    AccumulatorBufferTooSmall = 9,
}

#[derive(Clone, Copy, Debug)]
enum Insn {
    Mov { dst: u8, a: u8 },
    Unary { op: Unary, dst: u8, a: u8 },
    Binary { op: Binary, dst: u8, a: u8, b: u8 },
    Ternary { op: Ternary, dst: u8, a: u8, b: u8, c: u8 },
    Sum { acc: u8, a: u8 },
    Dot { acc: u8, a: u8, b: u8 },
}

/// A validated program: decode once, run many times.
#[derive(Debug)]
pub struct Program {
    n_args: usize,
    consts: Box<[f64]>,
    n_temps: usize,
    n_accs: usize,
    insns: Box<[Insn]>,
}

impl Program {
    /// Decodes and validates a program in the layout described above.
    pub fn new(code: &[u32]) -> Result<Program, VmError> {
        let header = code.get(..HEADER_WORDS).ok_or(VmError::Truncated)?;
        if header[0] != VERSION {
            return Err(VmError::UnsupportedVersion);
        }
        let [n_args, n_consts, n_temps, n_accs, n_insns] = [1, 2, 3, 4, 5].map(|i| header[i] as usize);
        // Checked, since three u32 counts can overflow wasm32's usize
        let n_regs = n_args
            .checked_add(n_consts)
            .and_then(|n| n.checked_add(n_temps))
            .filter(|&n| n <= MAX_REGS)
            .ok_or(VmError::TooManyRegisters)?;
        if n_accs > MAX_ACCS {
            return Err(VmError::TooManyAccumulators);
        }

        let consts_end = HEADER_WORDS + 2 * n_consts;
        let consts = code
            .get(HEADER_WORDS..consts_end)
            .ok_or(VmError::Truncated)?
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&[low, high]| f64::from_bits(u64::from(low) | (u64::from(high) << 32)))
            .collect();
        let body = n_insns
            .checked_mul(INSN_WORDS)
            .and_then(|words| code.get(consts_end..consts_end + words))
            .ok_or(VmError::Truncated)?;

        let layout = Layout {
            n_args,
            n_consts,
            n_regs,
            n_accs,
        };
        let insns = body
            .as_chunks::<INSN_WORDS>()
            .0
            .iter()
            .map(|w| decode_insn(w, &layout))
            .collect::<Result<_, _>>()?;

        Ok(Program {
            n_args,
            consts,
            n_temps,
            n_accs,
            insns,
        })
    }

    pub fn n_args(&self) -> usize {
        self.n_args
    }

    pub fn n_accs(&self) -> usize {
        self.n_accs
    }

    /// Evaluates the program over `len` elements.
    ///
    /// `block` is the number of elements per block, at most [`MAX_BLOCK`] and
    /// rounded up to a multiple of the wide vector's lane count; 0 picks one
    /// that keeps the scratch blocks within 32 KiB. `scratch` is grown on
    /// demand, so a caller that keeps it between calls allocates once. Reduction results go to `accs_out[..n_accs]`.
    /// Reductions sum lane-wise into wide vectors at either width (see
    /// [`crate::ops::f64::sum`]), and blocks are whole wide vectors, so the
    /// summation order depends only on `len`.
    ///
    /// # Safety
    /// Each `args[i]` must be valid for `len` elements; outputs may alias
    /// inputs, element for element.
    pub unsafe fn run<T: Element>(
        &self,
        args: &[*mut T],
        len: usize,
        block: usize,
        scratch: &mut Vec<T>,
        accs_out: &mut [f64],
    ) -> Result<(), VmError> {
        if args.len() != self.n_args {
            return Err(VmError::WrongArgumentCount);
        }
        if accs_out.len() < self.n_accs {
            return Err(VmError::AccumulatorBufferTooSmall);
        }
        unsafe {
            if use_wide::<T>(len) {
                self.run_with::<T, T::Wide>(args, len, block, scratch, accs_out);
            } else {
                self.run_with::<T, T::Narrow>(args, len, block, scratch, accs_out);
            }
        }
        Ok(())
    }

    unsafe fn run_with<T: Element, V: Vector<T>>(
        &self,
        args: &[*mut T],
        len: usize,
        block: usize,
        scratch: &mut Vec<T>,
        accs_out: &mut [f64],
    ) {
        let blocks = self.consts.len() + self.n_temps;
        let block = if block == 0 {
            (AUTO_BLOCK_BYTES / (blocks.max(1) * size_of::<T>())).clamp(MIN_AUTO_BLOCK, MAX_AUTO_BLOCK)
        } else {
            block.min(MAX_BLOCK)
        };
        let block = block.next_multiple_of(<T::Wide as Vector<T>>::LANES);

        // Scratch layout: accumulators, then constant blocks, then temporaries.
        let acc_len = self.n_accs * <T::Wide as Vector<T>>::LANES;
        let needed = acc_len + blocks * block;
        if scratch.len() < needed {
            scratch.resize(needed, T::default());
        }
        let base = scratch.as_mut_ptr();

        let mut regs = [core::ptr::null_mut::<T>(); MAX_REGS];
        let first_fill = block.min(len);
        unsafe {
            fill::<T, V>(base, T::default(), acc_len);
            for (k, &value) in self.consts.iter().enumerate() {
                let p = base.add(acc_len + k * block);
                fill::<T, V>(p, T::from_f64(value), first_fill);
                regs[self.n_args + k] = p;
            }
            for t in 0..self.n_temps {
                regs[self.n_args + self.consts.len() + t] = base.add(acc_len + (self.consts.len() + t) * block);
            }
        }

        let mut start = 0;
        while start < len {
            let n = block.min(len - start);
            for (reg, &arg) in regs.iter_mut().zip(args) {
                // SAFETY: start < len, within each caller array.
                *reg = unsafe { arg.add(start) };
            }
            for insn in &self.insns {
                // SAFETY: new() validated every register and accumulator
                // index, and each register points at ≥ n valid elements.
                unsafe { step::<T, V>(insn, &regs, base, n) };
            }
            start += n;
        }

        for (k, out) in accs_out[..self.n_accs].iter_mut().enumerate() {
            // SAFETY: the accumulators occupy the first acc_len elements.
            let acc = unsafe { T::Wide::load(base.add(k * <T::Wide as Vector<T>>::LANES)) };
            *out = acc.reduce_sum().to_f64();
        }
    }
}

struct Layout {
    n_args: usize,
    n_consts: usize,
    n_regs: usize,
    n_accs: usize,
}

fn decode_insn(&[opcode, dst, a, b, c]: &[u32; INSN_WORDS], layout: &Layout) -> Result<Insn, VmError> {
    let [dst, a, b, c] = [dst, a, b, c].map(|w| w as usize);
    if a >= layout.n_regs || b >= layout.n_regs || c >= layout.n_regs {
        return Err(VmError::BadRegister);
    }
    let [dst8, a, b, c] = [dst, a, b, c].map(|r| r as u8);

    let reduction = opcode == Opcode::Sum as u32 || opcode == Opcode::Dot as u32;
    if reduction {
        if dst >= layout.n_accs {
            return Err(VmError::BadRegister);
        }
    } else if dst >= layout.n_regs {
        return Err(VmError::BadRegister);
    } else if (layout.n_args..layout.n_args + layout.n_consts).contains(&dst) {
        return Err(VmError::ConstantDestination);
    }

    let dst = dst8;
    Ok(match opcode {
        0 => Insn::Mov { dst, a },
        1 => Insn::Unary { op: Unary::Neg, dst, a },
        2 => Insn::Unary { op: Unary::Abs, dst, a },
        3 => Insn::Unary {
            op: Unary::Sqrt,
            dst,
            a,
        },
        4 => Insn::Binary {
            op: Binary::Add,
            dst,
            a,
            b,
        },
        5 => Insn::Binary {
            op: Binary::Sub,
            dst,
            a,
            b,
        },
        6 => Insn::Binary {
            op: Binary::Mul,
            dst,
            a,
            b,
        },
        7 => Insn::Binary {
            op: Binary::Div,
            dst,
            a,
            b,
        },
        8 => Insn::Binary {
            op: Binary::Min,
            dst,
            a,
            b,
        },
        9 => Insn::Binary {
            op: Binary::Max,
            dst,
            a,
            b,
        },
        10 => Insn::Ternary {
            op: Ternary::MulAdd,
            dst,
            a,
            b,
            c,
        },
        11 => Insn::Ternary {
            op: Ternary::MulSub,
            dst,
            a,
            b,
            c,
        },
        12 => Insn::Sum { acc: dst, a },
        13 => Insn::Dot { acc: dst, a, b },
        _ => return Err(VmError::BadOpcode),
    })
}

#[inline(always)]
unsafe fn step<T: Element, V: Vector<T>>(insn: &Insn, regs: &[*mut T; MAX_REGS], accs: *mut T, n: usize) {
    let reg = |i: u8| unsafe { *regs.get_unchecked(i as usize) };
    unsafe {
        match *insn {
            Insn::Mov { dst, a } => map1::<T, V>(reg(dst), reg(a), n, |x| x),
            Insn::Unary { op, dst, a } => unary_with::<T, V>(op, reg(dst), reg(a), n),
            Insn::Binary { op, dst, a, b } => binary_with::<T, V>(op, reg(dst), reg(a), reg(b), n),
            Insn::Ternary { op, dst, a, b, c } => ternary_with::<T, V>(op, reg(dst), reg(a), reg(b), reg(c), n),
            // Accumulators are wide vectors at either width.
            Insn::Sum { acc, a } => {
                let p = accs.add(acc as usize * <T::Wide as Vector<T>>::LANES);
                accumulate1::<T, T::Wide>(T::Wide::load(p), reg(a), n).store(p);
            }
            Insn::Dot { acc, a, b } => {
                let p = accs.add(acc as usize * <T::Wide as Vector<T>>::LANES);
                accumulate2::<T, T::Wide>(T::Wide::load(p), reg(a), reg(b), n, |x, y| x * y).store(p);
            }
        }
    }
}
