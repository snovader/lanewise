//! Single-threaded talc with lanewise's linear memory growth policy.
//!
//! Talc asks for pages only when its free lists can't serve an allocation.
//! It keeps the extra space from each grow for later allocations.

use core::alloc::Layout;
use core::arch::wasm32::{memory_grow, memory_size};
use core::ptr::{self, NonNull};

use simd_core::memory::{PAGE_BYTES, grow};
use talc::base::binning::{Binning, linear_extent_then_linearly_divided_exponential_binning};
use talc::base::{CHUNK_UNIT, Talc};
use talc::cell::TalcSyncCell;
use talc::source::Source;

#[cfg(target_feature = "atomics")]
compile_error!("the global allocator assumes one thread, which wasm32 has without atomics");

#[global_allocator]
static ALLOCATOR: TalcSyncCell<Pages, ArrayBinning> = TalcSyncCell::new_wasm(Pages { end: None });

/// Talc searches bins guaranteed to fit before the one that might fit.
/// With WasmBinning's two bins per doubling this often skips a freed array
/// of the requested size. Use eight bins per doubling above 512 bytes, as
/// measured in `results/talc.txt`.
struct ArrayBinning;

impl Binning for ArrayBinning {
    type AvailabilityBitField = [u64; 4];

    #[inline]
    fn size_to_bin(size: usize) -> u32 {
        // A multiple of 16 bytes takes an extra chunk for its trailing word.
        // Shift the bins so powers of two fall at the start of a bin.
        // size_to_bin_ceil can pass CHUNK_UNIT - 1.
        linear_extent_then_linearly_divided_exponential_binning::<8, 4>(size.saturating_sub(CHUNK_UNIT))
    }
}

/// Only claim pages added by this source. If the host grows memory in
/// between, the next grow starts a separate heap.
#[derive(Debug)]
struct Pages {
    end: Option<NonNull<u8>>,
}

// SAFETY: this source never calls the global allocator. It only supplies
// pages that it owns through the Talc reference provided by acquire.
unsafe impl Source for Pages {
    fn acquire<B: Binning>(talc: &mut Talc<Self, B>, layout: Layout) -> Result<(), ()> {
        let current = memory_size::<0>();
        let needed = pages_for::<B>(layout, talc.is_metadata_established());
        let (first, pages) = grow(current, needed, grow_pages)
            .or_else(|| grow_for_extension(talc, current, layout, needed))
            .ok_or(())?;

        let base = first * PAGE_BYTES;
        let bytes = pages * PAGE_BYTES;
        talc.source.end = if let Some(end) = talc.source.end
            && end.as_ptr().addr() == base
        {
            // At 4 GiB the exclusive end would wrap to null. Talc rounds down
            // to a whole chunk when given the last representable address.
            let new_end = ptr::with_exposed_provenance_mut(base.saturating_add(bytes));
            // SAFETY: end came from this heap's last claim or extension. The
            // grow added the pages directly after it for our exclusive use.
            Some(unsafe { talc.extend(end, new_end) })
        } else {
            // SAFETY: memory.grow returned new pages that nothing else uses.
            unsafe { talc.claim(ptr::with_exposed_provenance_mut(base), bytes) }
        };
        talc.source.end.map(|_| ()).ok_or(())
    }
}

fn grow_pages(pages: usize) -> Option<usize> {
    let previous = memory_grow::<0>(pages);
    (previous != usize::MAX).then_some(previous)
}

/// The normal growth policy ran out of room for a whole new heap. A
/// contiguous extension also has the space above the last live chunk.
/// Count it only on failure to preserve the normal growth sequence.
fn grow_for_extension<B: Binning>(
    talc: &Talc<Pages, B>,
    current: usize,
    layout: Layout,
    needed: usize,
) -> Option<(usize, usize)> {
    let end = talc.source.end?;
    let base = current.checked_mul(PAGE_BYTES)?;
    if end.as_ptr().addr() != base {
        // The host grew memory. Its pages separate the two regions.
        return None;
    }

    // SAFETY: end came from the last successful claim or extension.
    // Failed grows did not change it, and only this source resizes heaps.
    let top = unsafe { talc.reserved(end) }.up_to.as_ptr().addr();
    // The address is known here. Charge only the padding this layout needs.
    let start = top.checked_next_multiple_of(layout.align())?;
    let required_end = start.checked_add(chunk_bytes(layout))?;
    let pages = required_end.checked_sub(base)?.div_ceil(PAGE_BYTES);
    if pages == 0 || pages >= needed {
        return None;
    }
    grow_pages(pages).map(|first| (first, pages))
}

/// Account for the first heap's free lists. Otherwise a request just
/// below a page boundary can exhaust the new pages and grow twice.
/// Subsequent heaps need only their header and any over-alignment.
fn pages_for<B: Binning>(layout: Layout, has_metadata: bool) -> usize {
    let header = if has_metadata {
        CHUNK_UNIT
    } else {
        talc::min_first_heap_layout::<B>().size()
    };
    let padding = if layout.align() > CHUNK_UNIT { layout.align() } else { 0 };
    (chunk_bytes(layout) + header + padding).div_ceil(PAGE_BYTES)
}

/// Talc 5.2 rounds each allocation with its trailing word up to a chunk.
fn chunk_bytes(layout: Layout) -> usize {
    (layout.size() + size_of::<usize>()).next_multiple_of(CHUNK_UNIT)
}
