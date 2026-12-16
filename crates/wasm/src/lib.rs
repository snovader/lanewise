//! WASM exports for the TypeScript package: plain `extern "C"` functions over
//! linear-memory offsets. `v128` cannot cross the JS boundary, so arrays stay
//! in linear memory and calls pass pointers and lengths.
//!
//! Status codes: 0 is success, anything else a `VmError` discriminant.

// Without simd128, std::simd lowers to scalar code, which runs, only slower
#[cfg(all(target_arch = "wasm32", not(target_feature = "simd128")))]
compile_error!("build for wasm32 with simd128, which .cargo/config.toml turns on unless RUSTFLAGS is set");

use std::alloc::{Layout, alloc as std_alloc, alloc_zeroed, dealloc as std_dealloc};
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicU32, Ordering};

use std::thread::LocalKey;

use simd_core::ops::{self, Binary, FloatBinary, FloatUnary, IntBinary, IntUnary, Shift, Ternary, Unary};
use simd_core::vector::ElementType;
use simd_core::vm::{Program, Scratch, VmElement, VmError};

/// Returned by the kernel exports for an opcode they don't implement.
const STATUS_BAD_OPCODE: u32 = VmError::BadOpcode as u32;

#[cfg(target_arch = "wasm32")]
mod allocator;

/// Grows linear memory by half its size, up to 64 MiB, rather than by each
/// request: see `simd_core::memory`.
#[cfg(target_arch = "wasm32")]
#[global_allocator]
static ALLOCATOR: allocator::Allocator = allocator::Allocator::new();

static LAST_ERROR: AtomicU32 = AtomicU32::new(0);

// The VM's scratch blocks, kept between calls so that a call allocates only
// when a run needs more than any before it: a program's blocks are as long as
// its runs' arrays, up to its block size. An UnsafeCell rather than a
// RefCell, whose borrow cost about 1 ns a call: see `run` for why a call has
// the buffer to itself.
thread_local! {
    static SCRATCH_F64: UnsafeCell<Scratch> = const { UnsafeCell::new(Scratch::new()) };
    static SCRATCH_F32: UnsafeCell<Scratch> = const { UnsafeCell::new(Scratch::new()) };
    static SCRATCH_I32: UnsafeCell<Scratch> = const { UnsafeCell::new(Scratch::new()) };
}

/// Allocates zeroed memory; returns 0 when out of memory or for an invalid
/// layout. Zeroing keeps new arrays defined. dlmalloc zeroes even pages that a
/// grow just delivered zeroed, as it doesn't track which pages were written,
/// so a first allocation costs about as much as writing its bytes.
#[unsafe(no_mangle)]
pub extern "C" fn alloc(size: usize, align: usize) -> *mut u8 {
    match Layout::from_size_align(size.max(1), align) {
        // SAFETY: the layout has non-zero size.
        Ok(layout) => unsafe { alloc_zeroed(layout) },
        Err(_) => core::ptr::null_mut(),
    }
}

/// Frees memory from [`alloc`] or [`alloc_uninit`] with the same size and
/// alignment.
///
/// # Safety
/// `ptr` must come from `alloc(size, align)` or `alloc_uninit(size, align)`,
/// and not be freed twice.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dealloc(ptr: *mut u8, size: usize, align: usize) {
    // SAFETY: alloc or alloc_uninit accepted this layout.
    unsafe { std_dealloc(ptr, Layout::from_size_align_unchecked(size.max(1), align)) }
}

/// [`alloc`] without zeroing: the bytes are whatever the memory held, for a
/// caller that writes every one of them before reading any.
#[unsafe(no_mangle)]
pub extern "C" fn alloc_uninit(size: usize, align: usize) -> *mut u8 {
    match Layout::from_size_align(size.max(1), align) {
        // SAFETY: the layout has non-zero size.
        Ok(layout) => unsafe { std_alloc(layout) },
        Err(_) => core::ptr::null_mut(),
    }
}

/// See [`ops::set_wide_limit_bytes`].
#[unsafe(no_mangle)]
pub extern "C" fn set_wide_limit_bytes(bytes: usize) {
    ops::set_wide_limit_bytes(bytes);
}

/// Decodes and validates a program; returns a handle, or 0 with the reason in
/// [`vm_last_error`].
///
/// # Safety
/// `code` must be valid for `words` reads.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vm_compile(code: *const u32, words: usize) -> *mut Program {
    // SAFETY: guaranteed by the caller.
    let code = unsafe { core::slice::from_raw_parts(code, words) };
    match Program::new(code) {
        Ok(program) => Box::into_raw(Box::new(program)),
        Err(e) => {
            LAST_ERROR.store(e as u32, Ordering::Relaxed);
            core::ptr::null_mut()
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn vm_last_error() -> u32 {
    LAST_ERROR.load(Ordering::Relaxed)
}

/// # Safety
/// `program` must come from [`vm_compile`] and not be dropped twice.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vm_drop(program: *mut Program) {
    // SAFETY: guaranteed by the caller.
    drop(unsafe { Box::from_raw(program) });
}

/// Runs a program on `n_args` arrays of `len` elements of its element type;
/// reduction results go to the f64 array `accs`. See `Program::run`.
///
/// # Safety
/// `program` must be live; `args` must hold `n_args` pointers to arrays of
/// `len` elements; `accs` must be valid for `n_accs` writes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vm_run(
    program: *const Program,
    args: *const *mut u8,
    n_args: usize,
    len: usize,
    block: usize,
    accs: *mut f64,
    n_accs: usize,
) -> u32 {
    // SAFETY: guaranteed by the caller.
    let (program, accs) = unsafe { (&*program, core::slice::from_raw_parts_mut(accs, n_accs)) };
    // SAFETY: guaranteed by the caller, with arrays of the program's type.
    unsafe {
        match program.element_type() {
            ElementType::F64 => run::<f64>(program, &SCRATCH_F64, args.cast(), n_args, len, block, accs),
            ElementType::F32 => run::<f32>(program, &SCRATCH_F32, args.cast(), n_args, len, block, accs),
            ElementType::I32 => run::<i32>(program, &SCRATCH_I32, args.cast(), n_args, len, block, accs),
        }
    }
}

/// [`vm_run`] for the element type `T`, with its scratch buffer.
///
/// # Safety
/// As for [`vm_run`].
unsafe fn run<T: VmElement>(
    program: &Program,
    scratch: &'static LocalKey<UnsafeCell<Scratch>>,
    args: *const *mut T,
    n_args: usize,
    len: usize,
    block: usize,
    accs: &mut [f64],
) -> u32 {
    // SAFETY: guaranteed by the caller.
    let args = unsafe { core::slice::from_raw_parts(args, n_args) };
    scratch.with(|scratch| {
        // SAFETY: the buffer is this thread's, and no other reference to it
        // lives during the call: only `run` takes one, and nothing it calls
        // runs `run` again, as `Program::run` calls only the kernels.
        let scratch = unsafe { &mut *scratch.get() };
        // SAFETY: guaranteed by the caller.
        match unsafe { program.run::<T>(args, len, block, scratch, accs) } {
            Ok(()) => 0,
            Err(e) => e as u32,
        }
    })
}

/// The kernel exports of one element type: `$unary` and `$binary` take the
/// VM's opcodes of every type, and those of the type's family that `$family`
/// names.
macro_rules! element_exports {
    ($t:ident, $family:ident, $unary:ident, $binary:ident, $ternary:ident, $sum:ident, $dot:ident) => {
        /// `out = op(a)` for the VM's unary opcodes of this type.
        ///
        /// # Safety
        /// The pointers must be valid for `len` elements.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $unary(op: u32, out: *mut $t, a: *const $t, len: usize) -> u32 {
            let op = match op {
                1 => Unary::Neg,
                2 => Unary::Abs,
                // SAFETY: guaranteed by the caller.
                _ => return unsafe { $family!(unary $t, op, out, a, len) },
            };
            unsafe { ops::$t::unary(op, out, a, len) };
            0
        }

        /// `out = op(a, b)` for the VM's binary opcodes of this type.
        ///
        /// # Safety
        /// The pointers must be valid for `len` elements.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $binary(op: u32, out: *mut $t, a: *const $t, b: *const $t, len: usize) -> u32 {
            let op = match op {
                4 => Binary::Add,
                5 => Binary::Sub,
                6 => Binary::Mul,
                8 => Binary::Min,
                9 => Binary::Max,
                // SAFETY: guaranteed by the caller.
                _ => return unsafe { $family!(binary $t, op, out, a, b, len) },
            };
            unsafe { ops::$t::binary(op, out, a, b, len) };
            0
        }

        /// `out = op(a, b, c)` for the VM's ternary opcodes.
        ///
        /// # Safety
        /// The pointers must be valid for `len` elements.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $ternary(
            op: u32,
            out: *mut $t,
            a: *const $t,
            b: *const $t,
            c: *const $t,
            len: usize,
        ) -> u32 {
            let op = match op {
                10 => Ternary::MulAdd,
                11 => Ternary::MulSub,
                _ => return STATUS_BAD_OPCODE,
            };
            unsafe { ops::$t::ternary(op, out, a, b, c, len) };
            0
        }

        /// # Safety
        /// `a` must be valid for `len` elements.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $sum(a: *const $t, len: usize) -> f64 {
            unsafe { ops::$t::sum(a, len) as f64 }
        }

        /// # Safety
        /// The pointers must be valid for `len` elements.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $dot(a: *const $t, b: *const $t, len: usize) -> f64 {
            unsafe { ops::$t::dot(a, b, len) as f64 }
        }
    };
}

/// The floats' own unary and binary opcodes, for [`element_exports`]: runs
/// the kernel and gives the status.
macro_rules! float_ops {
    (unary $t:ident, $op:expr, $out:ident, $a:ident, $len:ident) => {
        match $op {
            3 => {
                ops::$t::float_unary(FloatUnary::Sqrt, $out, $a, $len);
                0
            }
            _ => STATUS_BAD_OPCODE,
        }
    };
    (binary $t:ident, $op:expr, $out:ident, $a:ident, $b:ident, $len:ident) => {
        match $op {
            7 => {
                ops::$t::float_binary(FloatBinary::Div, $out, $a, $b, $len);
                0
            }
            _ => STATUS_BAD_OPCODE,
        }
    };
}

/// The integers' own unary and binary opcodes, for [`element_exports`].
macro_rules! int_ops {
    (unary $t:ident, $op:expr, $out:ident, $a:ident, $len:ident) => {
        match $op {
            17 => {
                ops::$t::int_unary(IntUnary::Not, $out, $a, $len);
                0
            }
            _ => STATUS_BAD_OPCODE,
        }
    };
    (binary $t:ident, $op:expr, $out:ident, $a:ident, $b:ident, $len:ident) => {{
        let op = match $op {
            14 => IntBinary::And,
            15 => IntBinary::Or,
            16 => IntBinary::Xor,
            _ => return STATUS_BAD_OPCODE,
        };
        ops::$t::int_binary(op, $out, $a, $b, $len);
        0
    }};
}

element_exports!(f64, float_ops, unary_f64, binary_f64, ternary_f64, sum_f64, dot_f64);
element_exports!(f32, float_ops, unary_f32, binary_f32, ternary_f32, sum_f32, dot_f32);
element_exports!(i32, int_ops, unary_i32, binary_i32, ternary_i32, sum_i32, dot_i32);

/// `out = op(a, count)` for the VM's shift opcodes; the count is masked to 0–31,
/// as JS masks it.
///
/// # Safety
/// The pointers must be valid for `len` elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn shift_i32(op: u32, out: *mut i32, a: *const i32, count: u32, len: usize) -> u32 {
    let op = match op {
        18 => Shift::Shl,
        19 => Shift::Shr,
        20 => Shift::Shru,
        _ => return STATUS_BAD_OPCODE,
    };
    unsafe { ops::i32::shift(op, out, a, count & 31, len) };
    0
}
