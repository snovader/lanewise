//! WASM exports for the TypeScript package: plain `extern "C"` functions over
//! linear-memory offsets. `v128` cannot cross the JS boundary, so arrays stay
//! in linear memory and calls pass pointers and lengths.
//!
//! Status codes: 0 is success, anything else a `VmError` discriminant.

// Without simd128, std::simd lowers to scalar code, which runs, only slower
#[cfg(all(target_arch = "wasm32", not(target_feature = "simd128")))]
compile_error!("build for wasm32 with simd128, which .cargo/config.toml turns on unless RUSTFLAGS is set");

use std::alloc::{Layout, alloc_zeroed, dealloc as std_dealloc};
use std::cell::RefCell;
use std::sync::atomic::{AtomicU32, Ordering};

use simd_core::ops::{self, Binary, Ternary, Unary};
use simd_core::vm::{Program, VmError};

/// Returned by the kernel exports for an opcode they don't implement.
const STATUS_BAD_OPCODE: u32 = VmError::BadOpcode as u32;

static LAST_ERROR: AtomicU32 = AtomicU32::new(0);

thread_local! {
    static SCRATCH_F64: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
    static SCRATCH_F32: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

/// Allocates zeroed memory; returns 0 when out of memory or for an invalid
/// layout. Zeroing keeps new arrays defined and costs little on fresh pages.
#[unsafe(no_mangle)]
pub extern "C" fn alloc(size: usize, align: usize) -> *mut u8 {
    match Layout::from_size_align(size.max(1), align) {
        // SAFETY: the layout has non-zero size.
        Ok(layout) => unsafe { alloc_zeroed(layout) },
        Err(_) => core::ptr::null_mut(),
    }
}

/// Frees memory from [`alloc`] with the same size and alignment.
///
/// # Safety
/// `ptr` must come from `alloc(size, align)` and not be freed twice.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dealloc(ptr: *mut u8, size: usize, align: usize) {
    // SAFETY: alloc accepted this layout.
    unsafe { std_dealloc(ptr, Layout::from_size_align_unchecked(size.max(1), align)) }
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

macro_rules! element_exports {
    ($t:ident, $scratch:ident, $vm_run:ident, $unary:ident, $binary:ident, $ternary:ident, $sum:ident, $dot:ident) => {
        /// Runs a program on `n_args` arrays of `len` elements; reduction
        /// results go to the f64 array `accs`. See `Program::run`.
        ///
        /// # Safety
        /// `program` must be live; `args` must hold `n_args` pointers to
        /// arrays of `len` elements; `accs` must be valid for `n_accs` writes.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $vm_run(
            program: *const Program,
            args: *const *mut $t,
            n_args: usize,
            len: usize,
            block: usize,
            accs: *mut f64,
            n_accs: usize,
        ) -> u32 {
            // SAFETY: guaranteed by the caller.
            let (program, args, accs) = unsafe {
                (
                    &*program,
                    core::slice::from_raw_parts(args, n_args),
                    core::slice::from_raw_parts_mut(accs, n_accs),
                )
            };
            $scratch.with_borrow_mut(
                |scratch| match unsafe { program.run::<$t>(args, len, block, scratch, accs) } {
                    Ok(()) => 0,
                    Err(e) => e as u32,
                },
            )
        }

        /// `out = op(a)` for the VM's unary opcodes.
        ///
        /// # Safety
        /// The pointers must be valid for `len` elements.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $unary(op: u32, out: *mut $t, a: *const $t, len: usize) -> u32 {
            let op = match op {
                1 => Unary::Neg,
                2 => Unary::Abs,
                3 => Unary::Sqrt,
                _ => return STATUS_BAD_OPCODE,
            };
            unsafe { ops::$t::unary(op, out, a, len) };
            0
        }

        /// `out = op(a, b)` for the VM's binary opcodes.
        ///
        /// # Safety
        /// The pointers must be valid for `len` elements.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $binary(op: u32, out: *mut $t, a: *const $t, b: *const $t, len: usize) -> u32 {
            let op = match op {
                4 => Binary::Add,
                5 => Binary::Sub,
                6 => Binary::Mul,
                7 => Binary::Div,
                8 => Binary::Min,
                9 => Binary::Max,
                _ => return STATUS_BAD_OPCODE,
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

element_exports!(
    f64,
    SCRATCH_F64,
    vm_run_f64,
    unary_f64,
    binary_f64,
    ternary_f64,
    sum_f64,
    dot_f64
);
element_exports!(
    f32,
    SCRATCH_F32,
    vm_run_f32,
    unary_f32,
    binary_f32,
    ternary_f32,
    sum_f32,
    dot_f32
);
