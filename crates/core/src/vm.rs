//! A chunked bytecode VM in the numexpr style: one call evaluates a whole
//! expression block by block, so intermediates live in scratch buffers that
//! stay in L1 instead of full-length temporaries.
//!
//! Program layout, as `u32` words:
//!
//! ```text
//! [VERSION, element type, n_args, n_consts, n_temps, n_accs, n_insns,
//!  constants as (low, high) words of f64 bits * n_consts,
//!  (opcode, dst, a, b, c) * n_insns]
//! ```
//!
//! The element type is an [`ElementType`]. Registers `0..n_args` are caller
//! arrays, inputs and outputs alike, indexed at the current block. The next
//! `n_consts` registers hold constants broadcast to a block, rounded to a
//! float type or, for an integer type, exact; the next `n_temps` are scratch
//! blocks. Reductions name an accumulator `0..n_accs` as `dst`. A shift's `b`
//! is its count, from 0 to 31, rather than a register. Operands an
//! instruction doesn't use must still name a valid register.

use core::mem::MaybeUninit;
use core::ptr;

use crate::kernels::{accumulate1, accumulate2, fill, map1};
use crate::ops::{
    Binary, FloatBinary, FloatUnary, IntBinary, IntUnary, Shift, Ternary, Unary, binary_with, float_binary_with,
    float_unary_with, int_binary_with, int_unary_with, shift_with, ternary_with, unary_with, use_wide,
};
use crate::vector::{Element, ElementType, FloatVector, IntVector, Vector};

pub const VERSION: u32 = 2;
pub const MAX_REGS: usize = 64;
pub const MAX_ACCS: usize = 16;
const HEADER_WORDS: usize = 7;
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
/// The alignment of a [`Scratch`], a v128's, as arrays have.
const SCRATCH_ALIGN: usize = 16;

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
    And = 14,
    Or = 15,
    Xor = 16,
    Not = 17,
    Shl = 18,
    Shr = 19,
    Shru = 20,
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
    UnsupportedElementType = 10,
    /// An opcode of the floats in an integer program, or the reverse.
    OpcodeForOtherType = 11,
    /// An integer program's constant that isn't an exact integer of the type.
    InexactConstant = 12,
    BadShiftCount = 13,
    /// [`Program::run`] on arrays of another element type than the program's.
    WrongElementType = 14,
}

#[derive(Clone, Copy, Debug)]
enum Insn {
    Mov { dst: u8, a: u8 },
    Unary { op: Unary, dst: u8, a: u8 },
    Binary { op: Binary, dst: u8, a: u8, b: u8 },
    Ternary { op: Ternary, dst: u8, a: u8, b: u8, c: u8 },
    Sum { acc: u8, a: u8 },
    Dot { acc: u8, a: u8, b: u8 },
    FloatUnary { op: FloatUnary, dst: u8, a: u8 },
    FloatBinary { op: FloatBinary, dst: u8, a: u8, b: u8 },
    IntUnary { op: IntUnary, dst: u8, a: u8 },
    IntBinary { op: IntBinary, dst: u8, a: u8, b: u8 },
    Shift { op: Shift, dst: u8, a: u8, count: u8 },
}

/// Memory for a run's accumulators and scratch blocks, aligned for v128, of
/// any element type. Keep one between calls of [`Program::run`]: it grows
/// when a run needs more than any before it, and never shrinks.
///
/// It grows to twice what it held, so that runs on lengths that rise step by
/// step reallocate it a few times rather than at each step, but no further
/// than the program's blocks at their full size, which a run of it took
/// before blocks were cut to a run's length. Doubled without that bound, a
/// run on 65,536 elements after one on 65,520 took 2 MiB more, by
/// `results/scratch-by-length.txt`.
///
/// dlmalloc aligns its allocations on wasm32 for 8 bytes. Growing step by
/// step had left a `Vec<f64>` at 8 bytes past a v128, and a reduction on one
/// element then took 70 ns where it took 31 ns. Aligning it by an offset on
/// each call took a run on 16 elements 1 ns longer, as the offset delayed
/// every block's pointer. A `Vec` of 16-byte chunks is aligned as it is, but
/// dlmalloc reallocates only its own alignment in place, and copies the rest:
/// a first pass over lengths doubling to 65,536 took 254 µs where it took
/// 177, and grew the memory twice. So the buffer is aligned for 8 bytes, and
/// its first address aligned for v128 is found when it grows, by
/// `results/scratch-by-length.txt`.
#[derive(Debug)]
pub struct Scratch {
    buffer: Vec<u64>,
    /// The first address in `buffer` aligned for v128, or a dangling one,
    /// aligned too, while `buffer` is empty.
    base: *mut u8,
    /// The bytes from `base` to the end of `buffer`.
    room: usize,
}

impl Scratch {
    pub const fn new() -> Scratch {
        Scratch {
            buffer: Vec::new(),
            base: ptr::without_provenance_mut(SCRATCH_ALIGN),
            room: 0,
        }
    }

    /// The bytes it has allocated.
    pub fn bytes(&self) -> usize {
        self.buffer.capacity() * size_of::<u64>()
    }

    /// Room for `len` elements of `T`, at an address aligned for v128, where
    /// `most()` is the most elements that the program could ask for: the
    /// bound of its growth. A scratch asked for none allocates nothing, and
    /// gives a dangling pointer.
    pub(crate) fn reserve<T: Element>(&mut self, len: usize, most: impl FnOnce() -> usize) -> *mut T {
        const { assert!(align_of::<T>() <= SCRATCH_ALIGN) };
        let bytes = len * size_of::<T>();
        if self.room < bytes {
            self.grow(bytes, most() * size_of::<T>());
        }
        // The buffer's words take any element's bits.
        self.base.cast()
    }

    #[cold]
    fn grow(&mut self, bytes: usize, most: usize) {
        // The buffer is aligned for 8 bytes, so its first address aligned for
        // v128 is 0 or 8 bytes in, and a word more leaves `bytes` after it.
        let words = |bytes: usize| bytes.div_ceil(size_of::<u64>()) + 1;
        let needed = words(bytes);
        let capacity = self.buffer.capacity();
        if needed > capacity {
            let target = needed.max((2 * capacity).min(words(most)));
            self.buffer.reserve_exact(target - self.buffer.len());
        }
        self.buffer.resize(needed, 0);
        let start = self.buffer.as_mut_ptr().cast::<u8>();
        let offset = start.addr().wrapping_neg() % SCRATCH_ALIGN;
        // SAFETY: offset is 0 or 8, below the buffer's length, which is at
        // least bytes + 8. Only `grow` moves the buffer, and it sets `base`
        // again.
        self.base = unsafe { start.add(offset) };
        // Only the length, which `resize` zeroed: a run within the capacity
        // beyond it grows the length without moving the buffer.
        self.room = needed * size_of::<u64>() - offset;
    }
}

impl Default for Scratch {
    fn default() -> Scratch {
        Scratch::new()
    }
}

/// A validated program: decode once, run many times.
#[derive(Debug)]
pub struct Program {
    element_type: ElementType,
    n_args: usize,
    consts: Box<[f64]>,
    n_temps: usize,
    n_accs: usize,
    insns: Box<[Insn]>,
    /// The block for a caller's 0: its scratch blocks within
    /// [`AUTO_BLOCK_BYTES`]. Chosen here rather than on each run, where its
    /// division delayed the scratch's pointers, and with the cut at a run's
    /// length took a run on 16 elements 1 ns longer.
    auto_block: usize,
}

impl Program {
    /// Decodes and validates a program in the layout described above.
    pub fn new(code: &[u32]) -> Result<Program, VmError> {
        let header = code.get(..HEADER_WORDS).ok_or(VmError::Truncated)?;
        if header[0] != VERSION {
            return Err(VmError::UnsupportedVersion);
        }
        let element_type = ElementType::from_word(header[1]).ok_or(VmError::UnsupportedElementType)?;
        let [n_args, n_consts, n_temps, n_accs, n_insns] = [2, 3, 4, 5, 6].map(|i| header[i] as usize);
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
        let consts: Box<[f64]> = code
            .get(HEADER_WORDS..consts_end)
            .ok_or(VmError::Truncated)?
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&[low, high]| f64::from_bits(u64::from(low) | (u64::from(high) << 32)))
            .collect();
        if !consts.iter().all(|&value| element_type.admits_constant(value)) {
            return Err(VmError::InexactConstant);
        }
        let body = n_insns
            .checked_mul(INSN_WORDS)
            .and_then(|words| code.get(consts_end..consts_end + words))
            .ok_or(VmError::Truncated)?;

        let layout = Layout {
            element_type,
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

        let blocks = consts.len() + n_temps;
        let auto_block =
            (AUTO_BLOCK_BYTES / (blocks.max(1) * element_type.size())).clamp(MIN_AUTO_BLOCK, MAX_AUTO_BLOCK);
        Ok(Program {
            element_type,
            n_args,
            consts,
            n_temps,
            n_accs,
            insns,
            auto_block,
        })
    }

    pub fn element_type(&self) -> ElementType {
        self.element_type
    }

    pub fn n_args(&self) -> usize {
        self.n_args
    }

    pub fn n_accs(&self) -> usize {
        self.n_accs
    }

    /// Evaluates the program over `len` elements of its element type, `T`.
    ///
    /// `block` is the number of elements per block, at most [`MAX_BLOCK`]; 0
    /// picks one that keeps the scratch blocks within 32 KiB. A block longer
    /// than `len` is cut to it, and either is rounded up to a multiple of the
    /// wide vector's lane count. `scratch` holds the reduction's accumulators
    /// and a block per constant and temporary, and is grown on demand and
    /// never shrunk, so a caller that keeps it between calls allocates only
    /// when a call needs more than any before it.
    /// Reduction results go to `accs_out[..n_accs]`. Reductions sum lane-wise
    /// into wide vectors at either width (see [`crate::ops::f64::sum`]), and
    /// blocks are whole wide vectors, so the summation order depends only on
    /// `len`.
    ///
    /// # Safety
    /// Each `args[i]` must be valid for `len` elements; outputs may alias
    /// inputs, element for element.
    pub unsafe fn run<T: VmElement>(
        &self,
        args: &[*mut T],
        len: usize,
        block: usize,
        scratch: &mut Scratch,
        accs_out: &mut [f64],
    ) -> Result<(), VmError> {
        if T::TYPE != self.element_type {
            return Err(VmError::WrongElementType);
        }
        if args.len() != self.n_args {
            return Err(VmError::WrongArgumentCount);
        }
        if accs_out.len() < self.n_accs {
            return Err(VmError::AccumulatorBufferTooSmall);
        }
        unsafe { T::run_at_width(self, args, len, block, scratch, accs_out) };
        Ok(())
    }

    /// Runs the blocks with vectors `V`, and with `family` for the
    /// instructions of `T`'s family.
    ///
    /// A function of its own for each element type and width, rather than
    /// inlined into the caller, as V8 compiles a WebAssembly function lazily,
    /// and whole, on its first call. Inlined, all six were part of `vm_run`,
    /// which a program's first run compiled whole, for any element type: it
    /// took 1.7 ms on an Apple M2 Pro, and 0.33 ms with them apart, as
    /// `results/cold-start.txt` records. Apart, a first run compiles only
    /// its own, at the cost of a call.
    #[inline(never)]
    unsafe fn run_with<T: Element, V: Vector<T>>(
        &self,
        args: &[*mut T],
        len: usize,
        block: usize,
        scratch: &mut Scratch,
        accs_out: &mut [f64],
        family: impl Fn(&Insn, &Registers<T>, usize),
    ) {
        let blocks = self.consts.len() + self.n_temps;
        let requested = block;
        let block = block_stride::<T>(requested, self.auto_block, len);

        // Scratch layout: accumulators, then constant blocks, then
        // temporaries, each block `block` elements from the last.
        let acc_len = self.n_accs * <T::Wide as Vector<T>>::LANES;
        let layout = acc_len + blocks * block;
        // Grown and never shrunk, so that a short run after a long one keeps
        // the buffer, and a call allocates only when it needs more. A program
        // without accumulators, constants or temporaries, such as `a * b + c`,
        // lays out nothing, and allocates nothing: its first run would
        // otherwise cost V8 a compilation of the growth, by
        // `results/scratch-by-length.txt`.
        let base = scratch.reserve::<T>(layout, || {
            acc_len + blocks * block_stride::<T>(requested, self.auto_block, usize::MAX)
        });

        // Only the program's registers are set: zeroing all MAX_REGS cost
        // about 3 ns a call, as much as a kernel's loop on a short array.
        let mut regs = Registers::new();
        // Every block of the loop below has `block.min(len)` elements at most.
        let first_fill = block.min(len);
        // SAFETY: from `base`, the scratch buffer holds at least `layout`
        // elements: acc_len, and then `block` per constant and temporary, so
        // each block's pointer, at acc_len + k * block for k < blocks, starts
        // `block` elements or more before the buffer's end, and each fill
        // writes at most `block`. new() checked that the arguments,
        // constants and temporaries are MAX_REGS registers at most.
        unsafe {
            fill::<T, V>(base, T::ZERO, acc_len);
            for (k, &value) in self.consts.iter().enumerate() {
                let p = base.add(acc_len + k * block);
                fill::<T, V>(p, T::from_f64(value), first_fill);
                regs.set(self.n_args + k, p);
            }
            for t in 0..self.n_temps {
                regs.set(
                    self.n_args + self.consts.len() + t,
                    base.add(acc_len + (self.consts.len() + t) * block),
                );
            }
        }

        let mut start = 0;
        while start < len {
            let n = block.min(len - start);
            for (i, &arg) in args.iter().enumerate() {
                // SAFETY: start < len, within each caller array, and run()
                // checked that there are n_args of them, below MAX_REGS.
                unsafe { regs.set(i, arg.add(start)) };
            }
            for insn in &self.insns {
                // SAFETY: new() validated every register and accumulator
                // index, which are below n_args + n_consts + n_temps, and
                // all of those registers were set above, each pointing at
                // ≥ n valid elements: n ≤ block for the scratch blocks, and
                // start + n ≤ len for the caller's arrays.
                unsafe { step::<T, V>(insn, &regs, base, n, &family) };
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

/// The elements per block for a run over `len` elements: the stride between
/// scratch blocks, and the most elements that one block of the run takes.
///
/// It's the caller's `block`, at most [`MAX_BLOCK`], or for 0 the program's
/// `auto_block`, and then at most `len`, rounded up to whole wide vectors. The cap at `len` changes no block that
/// the run takes: an array no longer than the block is one block of `len`
/// elements either way. It only keeps a short run's scratch short, where a
/// block of 65,536 took 512 KiB per `f64` constant for 16 elements.
/// `len.max(1)` keeps the stride above 0 for an empty run, whose blocks are
/// then distinct and within the buffer, though no instruction runs on them.
fn block_stride<T: Element>(block: usize, auto_block: usize, len: usize) -> usize {
    let block = if block == 0 { auto_block } else { block.min(MAX_BLOCK) };
    block.min(len.max(1)).next_multiple_of(<T::Wide as Vector<T>>::LANES)
}

/// An element type that programs run on. Each reaches the instructions of its
/// own family, the floats' or the integers', through its vectors' traits.
pub trait VmElement: Element {
    /// Runs `program` with the vectors that suit `len`. See [`Program::run`],
    /// which checks the arguments first.
    ///
    /// # Safety
    /// As for [`Program::run`], and `program` must be of this element type.
    #[doc(hidden)]
    unsafe fn run_at_width(
        program: &Program,
        args: &[*mut Self],
        len: usize,
        block: usize,
        scratch: &mut Scratch,
        accs_out: &mut [f64],
    );
}

macro_rules! vm_element {
    ($t:ty, $family:ident) => {
        impl VmElement for $t {
            unsafe fn run_at_width(
                program: &Program,
                args: &[*mut $t],
                len: usize,
                block: usize,
                scratch: &mut Scratch,
                accs_out: &mut [f64],
            ) {
                type W = <$t as Element>::Wide;
                type N = <$t as Element>::Narrow;
                // SAFETY: guaranteed by the caller. `step` calls the family's
                // step only with the registers it was given, which new()
                // validated, and only for an instruction of the family.
                unsafe {
                    if use_wide::<$t>(len) {
                        program.run_with::<$t, W>(args, len, block, scratch, accs_out, |insn, regs, n| {
                            $family::<$t, W>(insn, regs, n)
                        });
                    } else {
                        program.run_with::<$t, N>(args, len, block, scratch, accs_out, |insn, regs, n| {
                            $family::<$t, N>(insn, regs, n)
                        });
                    }
                }
            }
        }
    };
}

vm_element!(f64, float_step);
vm_element!(f32, float_step);
vm_element!(i32, int_step);

struct Layout {
    element_type: ElementType,
    n_args: usize,
    n_consts: usize,
    n_regs: usize,
    n_accs: usize,
}

fn decode_insn(&[opcode, dst, a, b, c]: &[u32; INSN_WORDS], layout: &Layout) -> Result<Insn, VmError> {
    check_family(opcode, layout.element_type)?;
    let shift = (Opcode::Shl as u32..=Opcode::Shru as u32).contains(&opcode);
    let [dst, a, b, c] = [dst, a, b, c].map(|w| w as usize);
    if shift && b > 31 {
        return Err(VmError::BadShiftCount);
    }
    if a >= layout.n_regs || (!shift && b >= layout.n_regs) || c >= layout.n_regs {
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
    match opcode {
        0 => Ok(Insn::Mov { dst, a }),
        1 => Ok(Insn::Unary { op: Unary::Neg, dst, a }),
        2 => Ok(Insn::Unary { op: Unary::Abs, dst, a }),
        3 => Ok(Insn::FloatUnary {
            op: FloatUnary::Sqrt,
            dst,
            a,
        }),
        4 => Ok(Insn::Binary {
            op: Binary::Add,
            dst,
            a,
            b,
        }),
        5 => Ok(Insn::Binary {
            op: Binary::Sub,
            dst,
            a,
            b,
        }),
        6 => Ok(Insn::Binary {
            op: Binary::Mul,
            dst,
            a,
            b,
        }),
        7 => Ok(Insn::FloatBinary {
            op: FloatBinary::Div,
            dst,
            a,
            b,
        }),
        8 => Ok(Insn::Binary {
            op: Binary::Min,
            dst,
            a,
            b,
        }),
        9 => Ok(Insn::Binary {
            op: Binary::Max,
            dst,
            a,
            b,
        }),
        10 => Ok(Insn::Ternary {
            op: Ternary::MulAdd,
            dst,
            a,
            b,
            c,
        }),
        11 => Ok(Insn::Ternary {
            op: Ternary::MulSub,
            dst,
            a,
            b,
            c,
        }),
        12 => Ok(Insn::Sum { acc: dst, a }),
        13 => Ok(Insn::Dot { acc: dst, a, b }),
        14 => Ok(Insn::IntBinary {
            op: IntBinary::And,
            dst,
            a,
            b,
        }),
        15 => Ok(Insn::IntBinary {
            op: IntBinary::Or,
            dst,
            a,
            b,
        }),
        16 => Ok(Insn::IntBinary {
            op: IntBinary::Xor,
            dst,
            a,
            b,
        }),
        17 => Ok(Insn::IntUnary {
            op: IntUnary::Not,
            dst,
            a,
        }),
        18 => Ok(Insn::Shift {
            op: Shift::Shl,
            dst,
            a,
            count: b,
        }),
        19 => Ok(Insn::Shift {
            op: Shift::Shr,
            dst,
            a,
            count: b,
        }),
        20 => Ok(Insn::Shift {
            op: Shift::Shru,
            dst,
            a,
            count: b,
        }),
        _ => Err(VmError::BadOpcode),
    }
}

/// Rejects an opcode of the other family of element types, before its
/// operands, so that a float program's shift reports its opcode rather than
/// its count.
fn check_family(opcode: u32, element_type: ElementType) -> Result<(), VmError> {
    let float_only = opcode == Opcode::Sqrt as u32 || opcode == Opcode::Div as u32;
    let int_only = (Opcode::And as u32..=Opcode::Shru as u32).contains(&opcode);
    let float = element_type.is_float();
    if (float_only && !float) || (int_only && float) {
        Err(VmError::OpcodeForOtherType)
    } else {
        Ok(())
    }
}

/// Block pointers by register. A program uses only its first
/// `n_args + n_consts + n_temps`, which `Program::run_with` sets before it
/// runs an instruction, so the others stay uninitialized.
struct Registers<T>([MaybeUninit<*mut T>; MAX_REGS]);

impl<T> Registers<T> {
    fn new() -> Registers<T> {
        Registers([MaybeUninit::uninit(); MAX_REGS])
    }

    /// Sets register `index`, without a bounds check: one in the loop over a
    /// program's constants made the compiler emit that loop's fill twice, by
    /// `results/unchecked-registers.txt`.
    ///
    /// # Safety
    /// `index` must be below `MAX_REGS`.
    #[inline(always)]
    unsafe fn set(&mut self, index: usize, block: *mut T) {
        // SAFETY: guaranteed by the caller.
        unsafe { self.0.get_unchecked_mut(index) }.write(block);
    }

    /// The block of register `index`.
    ///
    /// # Safety
    /// `index` must be below `MAX_REGS`, and the register set.
    #[inline(always)]
    unsafe fn get(&self, index: u8) -> *mut T {
        // SAFETY: guaranteed by the caller.
        unsafe { self.0.get_unchecked(usize::from(index)).assume_init() }
    }
}

/// Runs an instruction on `n` elements. `family` runs those of the element
/// type's family.
#[inline(always)]
unsafe fn step<T: Element, V: Vector<T>>(
    insn: &Insn,
    regs: &Registers<T>,
    accs: *mut T,
    n: usize,
    family: &impl Fn(&Insn, &Registers<T>, usize),
) {
    // SAFETY: new() validated every register index, and run_with set them.
    let reg = |i: u8| unsafe { regs.get(i) };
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
            Insn::FloatUnary { .. }
            | Insn::FloatBinary { .. }
            | Insn::IntUnary { .. }
            | Insn::IntBinary { .. }
            | Insn::Shift { .. } => family(insn, regs, n),
        }
    }
}

/// Runs an instruction of the floats on `n` elements.
///
/// # Safety
/// As for [`step`].
#[inline(always)]
unsafe fn float_step<T: Element, V: FloatVector<T>>(insn: &Insn, regs: &Registers<T>, n: usize) {
    // SAFETY: new() validated every register index, and run_with set them.
    let reg = |i: u8| unsafe { regs.get(i) };
    unsafe {
        match *insn {
            Insn::FloatUnary { op, dst, a } => float_unary_with::<T, V>(op, reg(dst), reg(a), n),
            Insn::FloatBinary { op, dst, a, b } => float_binary_with::<T, V>(op, reg(dst), reg(a), reg(b), n),
            _ => unreachable!("Program::new admits only a float program's instructions"),
        }
    }
}

/// Runs an instruction of the integers on `n` elements.
///
/// # Safety
/// As for [`step`].
#[inline(always)]
unsafe fn int_step<T: Element, V: IntVector<T>>(insn: &Insn, regs: &Registers<T>, n: usize) {
    // SAFETY: new() validated every register index, and run_with set them.
    let reg = |i: u8| unsafe { regs.get(i) };
    unsafe {
        match *insn {
            Insn::IntUnary { op, dst, a } => int_unary_with::<T, V>(op, reg(dst), reg(a), n),
            Insn::IntBinary { op, dst, a, b } => int_binary_with::<T, V>(op, reg(dst), reg(a), reg(b), n),
            Insn::Shift { op, dst, a, count } => shift_with::<T, V>(op, reg(dst), reg(a), u32::from(count), n),
            _ => unreachable!("Program::new admits only an integer program's instructions"),
        }
    }
}
