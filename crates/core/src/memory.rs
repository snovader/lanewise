//! How the allocator grows the instance's linear memory: by half its size, up
//! to 64 MiB at a time, rather than by each request alone.
//!
//! In V8 on macOS, where it was measured, a grow costs more the more grows came
//! before it, when pages were written between them. Growing in proportion keeps
//! the count of grows logarithmic in the memory's size, until the cap, and
//! linear after it with a step large enough that the count stays small: from
//! the module's initial 17 pages, requests of a page reach 4 GiB in 79 grows,
//! where growing by each request takes 65,519. The pages that a grow adds
//! beyond the request stay in the allocator's free memory, for the allocations
//! that follow.
//!
//! The functions here are the policy, independent of the platform, so that
//! they're tested natively; `crates/wasm` applies them with `memory.grow`.

/// Bytes of a WebAssembly page.
pub const PAGE_BYTES: usize = 64 * 1024;

/// The most that one grow adds when the request is smaller: 64 MiB, which
/// bounds the address space held beyond the arrays of a large memory.
pub const MAX_STEP_PAGES: usize = 1024;

/// The pages that a memory of `current` pages grows by for a request of
/// `needed` pages: half the memory, up to [`MAX_STEP_PAGES`], or the request,
/// when that's more.
pub fn step_pages(current: usize, needed: usize) -> usize {
    needed.max((current / 2).min(MAX_STEP_PAGES))
}

/// Grows a memory of `current` pages for a request of `needed` pages, with
/// `grow`, which adds pages and returns the previous size in pages, or `None`
/// when the memory can't grow by that many. It tries [`step_pages`] first, and
/// half as many each time the memory can't take them, down to the request, so
/// that a request that fits is never refused, and that a memory near its limit
/// still grows in few steps. A grow that fails costs little: V8 compares it
/// with the limit and changes nothing.
///
/// Returns the first page that was added and the count of pages, or `None`
/// when not even the request fits.
pub fn grow(current: usize, needed: usize, mut grow: impl FnMut(usize) -> Option<usize>) -> Option<(usize, usize)> {
    let mut pages = step_pages(current, needed);
    loop {
        if let Some(previous) = grow(pages) {
            return Some((previous, pages));
        }
        if pages == needed {
            return None;
        }
        pages = (pages / 2).max(needed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A linear memory of `pages`, which can't grow beyond `max` pages.
    struct Memory {
        pages: usize,
        max: usize,
        grows: usize,
    }

    impl Memory {
        fn new(pages: usize, max: usize) -> Memory {
            Memory { pages, max, grows: 0 }
        }

        /// Allocates `needed` pages as the allocator does, when its free
        /// pages run out, and gives the pages that it grew by.
        fn grow_for(&mut self, needed: usize) -> Option<(usize, usize)> {
            grow(self.pages, needed, |pages| {
                (self.pages + pages <= self.max).then(|| {
                    let previous = self.pages;
                    self.pages += pages;
                    self.grows += 1;
                    previous
                })
            })
        }
    }

    #[test]
    fn grows_by_half_the_memory_up_to_the_cap() {
        assert_eq!(step_pages(17, 1), 8);
        assert_eq!(step_pages(1000, 1), 500);
        assert_eq!(step_pages(1000, 600), 600);
        assert_eq!(step_pages(65_000, 1), MAX_STEP_PAGES);
        assert_eq!(step_pages(65_000, 2000), 2000);
    }

    #[test]
    fn halves_the_step_down_to_the_request_when_it_does_not_fit() {
        let mut memory = Memory::new(100, 130);
        assert_eq!(memory.grow_for(10), Some((100, 25)));
        assert_eq!(memory.grow_for(6), None);
        assert_eq!(memory.grow_for(5), Some((125, 5)));
        assert_eq!(memory.grow_for(1), None);
        assert_eq!(memory.pages, 130);
    }

    #[test]
    fn takes_the_step_when_it_fits() {
        let mut memory = Memory::new(100, 1000);
        assert_eq!(memory.grow_for(1), Some((100, 50)));
        assert_eq!(memory.grow_for(1), Some((150, 75)));
        assert_eq!(memory.grow_for(200), Some((225, 200)));
    }

    /// Fills a 4 GiB memory one page at a time, as an allocator would if each
    /// request took a page: the grows stay few, and the pages held beyond the
    /// requests stay within the step.
    #[test]
    fn reaches_4_gib_in_few_grows() {
        const MAX: usize = 65_536;
        let mut memory = Memory::new(17, MAX);
        let mut free = 0;
        let mut requested = 0;
        while requested + 17 < MAX {
            if free == 0 {
                let (_, pages) = memory.grow_for(1).unwrap();
                free += pages;
            }
            free -= 1;
            requested += 1;
            assert!(
                free <= MAX_STEP_PAGES.min(memory.pages / 3),
                "{free} pages free of {}",
                memory.pages
            );
        }
        assert_eq!(memory.pages, MAX);
        assert!(memory.grows < 80, "{} grows", memory.grows);
    }
}
