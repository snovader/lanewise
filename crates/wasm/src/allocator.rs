//! The global allocator: dlmalloc, the allocator that std links for wasm32,
//! with a system layer of its own that grows linear memory by the policy of
//! `simd_core::memory` rather than by each request alone.
//!
//! The policy belongs where memory grows: dlmalloc asks its system layer for
//! pages only when its free memory can't serve a request, and keeps whatever
//! the layer returns beyond the request for later ones. A wrapper around std's
//! allocator, or the `alloc` export, would see a grow only after it happened,
//! and could reserve more only with another allocation.

use core::alloc::{GlobalAlloc, Layout};
use core::arch::wasm32::{memory_grow, memory_size};
use core::cell::UnsafeCell;
use core::ptr;

use dlmalloc::Dlmalloc;
use simd_core::memory::{PAGE_BYTES, grow};

// The allocator has no lock: wasm32 without atomics runs one thread.
#[cfg(target_feature = "atomics")]
compile_error!("the global allocator assumes one thread, which wasm32 has without atomics");

pub struct Allocator(UnsafeCell<Dlmalloc<System>>);

impl Allocator {
    pub const fn new() -> Allocator {
        Allocator(UnsafeCell::new(Dlmalloc::new_with_allocator(System)))
    }

    /// # Safety
    /// No other reference to the allocator may be live, which holds within
    /// one call of `GlobalAlloc`, as below.
    // The UnsafeCell makes this sound, given the caller's guarantee
    #[allow(clippy::mut_from_ref)]
    unsafe fn dlmalloc(&self) -> &mut Dlmalloc<System> {
        // SAFETY: guaranteed by the caller.
        unsafe { &mut *self.0.get() }
    }
}

// SAFETY: wasm32 without atomics runs one thread, so that no two calls of the
// allocator overlap.
unsafe impl Sync for Allocator {}

// SAFETY: dlmalloc upholds GlobalAlloc's contract, as in std. Each call takes
// the only reference to it: there's one thread, and dlmalloc doesn't allocate
// through the global allocator, so no call runs inside another.
unsafe impl GlobalAlloc for Allocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: as for the impl.
        unsafe { self.dlmalloc().malloc(layout.size(), layout.align()) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: as for the impl.
        unsafe { self.dlmalloc().calloc(layout.size(), layout.align()) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: as for the impl.
        unsafe { self.dlmalloc().free(ptr, layout.size(), layout.align()) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: as for the impl.
        unsafe { self.dlmalloc().realloc(ptr, layout.size(), layout.align(), new_size) }
    }
}

/// dlmalloc's source of memory: pages that linear memory grows by.
///
/// dlmalloc's own wasm32 layer first offers the initial memory beyond the
/// module's data, when it holds the first request. It never did here: dlmalloc
/// asks for more than 64 KiB at least, and the first allocation of std's
/// allocator grew the memory.
pub struct System;

// SAFETY: `alloc` returns pages that a grow added, which nothing else uses,
// and which WebAssembly delivers zeroed. Nothing is ever released.
unsafe impl dlmalloc::Allocator for System {
    fn alloc(&self, bytes: usize) -> (*mut u8, usize, u32) {
        let needed = bytes.div_ceil(PAGE_BYTES);
        let grown = grow(memory_size::<0>(), needed, |pages| {
            let previous = memory_grow::<0>(pages);
            (previous != usize::MAX).then_some(previous)
        });
        let Some((first, pages)) = grown else {
            return (ptr::null_mut(), 0, 0);
        };

        let base = first * PAGE_BYTES;
        let mut size = pages * PAGE_BYTES;
        // A memory of 4 GiB ends at address 0 once wrapped, and no pointer may
        // wrap: leave its last bytes out, as dlmalloc's own layer does.
        if base.wrapping_add(size) == 0 {
            size -= 16;
        }

        // memory.grow returns a page index. The new pages belong to dlmalloc.
        (ptr::with_exposed_provenance_mut(base), size, 0)
    }

    fn remap(&self, _ptr: *mut u8, _old_size: usize, _new_size: usize, _can_move: bool) -> *mut u8 {
        ptr::null_mut()
    }

    fn free_part(&self, _ptr: *mut u8, _old_size: usize, _new_size: usize) -> bool {
        false
    }

    fn free(&self, _ptr: *mut u8, _size: usize) -> bool {
        false
    }

    fn can_release_part(&self, _flags: u32) -> bool {
        false
    }

    fn allocates_zeros(&self) -> bool {
        true
    }

    fn page_size(&self) -> usize {
        PAGE_BYTES
    }
}
