// How linear memory grows as arrays are allocated, and what happens near its
// limit, which V8's flag lowers for the whole process: node:test runs each
// test file in a process of its own.
import { setFlagsFromString } from 'node:v8';
import { describe, expect, it } from 'hypotes';
import { Lanewise, type DType } from 'lanewise';

const PAGE_BYTES = 64 * 1024;
const PAGE_ELEMENTS = PAGE_BYTES / Float64Array.BYTES_PER_ELEMENT;

/** Pages of linear memory, read through an array's view, as a caller can */
function memoryPages(simd: Lanewise): number {
    using probe = simd.f64(0);
    return probe.view().buffer.byteLength / PAGE_BYTES;
}

/**
 * Pages of a fresh instance's memory after it runs `x * 1.25 + 2.5`, whose
 * constants take two scratch blocks, twice on `length` elements in place
 */
async function pagesAfterRuns(
    type: DType,
    length: number,
    block: number
): Promise<{ before: number; after: number; detached: boolean }> {
    const simd = await Lanewise.load();
    using a = simd[type](length).fill(2);
    using program = simd.compile(x => x.mul(1.25).add(2.5), { dtype: type, block });
    const view = a.view();
    const before = memoryPages(simd);

    program.run(a, a);
    program.run(a, a);

    return { before, after: memoryPages(simd), detached: view.buffer.byteLength === 0 };
}

type Order = 'upfront' | 'after the first run' | 'after freeing the first';

/**
 * Pages of a fresh instance's memory after `x * 1.25 + 2.5` runs in place at
 * the largest block on 65,520 elements and then on 65,536, whose array is
 * allocated before the first run, after it, or after freeing the first array
 */
async function pagesAfterSequentialRuns(order: Order): Promise<number> {
    const simd = await Lanewise.load();
    using program = simd.compile(x => x.mul(1.25).add(2.5), { block: 2 ** 16 });
    const shorter = simd.f64(2 ** 16 - 16).fill(2);
    let longer = order === 'upfront' ? simd.f64(2 ** 16).fill(2) : undefined;

    program.run(shorter, shorter);
    if (order === 'after freeing the first') {
        shorter.free();
    }
    longer ??= simd.f64(2 ** 16).fill(2);
    program.run(longer, longer);

    expect(longer.view().every(x => x === 5)).toBe(true);
    return memoryPages(simd);
}

describe('linear memory', () => {
    it('uses no more memory for a first array just under 512 KiB than for 512 KiB', async () => {
        // Without room for the allocator's free lists, the shorter array
        // grew memory twice, to 37 pages, where the longer one took 26.
        const length = 8 * PAGE_ELEMENTS;
        using shorter = (await Lanewise.load()).f64(length - 16);
        using longer = (await Lanewise.load()).f64(length);

        expect(shorter.view().buffer.byteLength).toBeLessThanOrEqual(
            longer.view().buffer.byteLength
        );
    });

    it('replaces two arrays of different sizes without growing memory', async () => {
        // Talc's WASM bins skipped the freed 128 KiB array. With 128 bins,
        // 4.5 and 5 MiB still shared the last bin and the larger went first.
        const sizesInPages = [
            [2, 4],
            [72, 80]
        ] as const;
        for (const [small, large] of sizesInPages) {
            const simd = await Lanewise.load();
            const first = simd.f64(small * PAGE_ELEMENTS);
            using between = simd.f64(16);
            const second = simd.f64(large * PAGE_ELEMENTS);
            const before = between.view().buffer.byteLength;

            // The live array keeps the two spaces apart. If the smaller
            // replacement takes the larger space, the second has to grow.
            first.free();
            second.free();

            using nextSmall = simd.f64(small * PAGE_ELEMENTS);
            expect(nextSmall.view().buffer.byteLength).toBe(before);

            using nextLarge = simd.f64(large * PAGE_ELEMENTS);
            expect(nextLarge.view().buffer.byteLength).toBe(before);
        }
    });

    it('reuses space across consecutive grows for a single larger array', async () => {
        const simd = await Lanewise.load();
        const first = simd.f64(6 * PAGE_ELEMENTS);
        const second = simd.f64(8 * PAGE_ELEMENTS);
        const before = second.view().buffer.byteLength;
        first.free();
        second.free();

        // Neither grow alone added fourteen pages.
        using combined = simd.f64(14 * PAGE_ELEMENTS);
        expect(combined.view().buffer.byteLength).toBe(before);
    });

    it('does not grow for the scratch of a short run with the largest block', async () => {
        // Two f64 blocks of 65,536 took 1 MiB of scratch for 16 elements
        const { before, after, detached } = await pagesAfterRuns('f64', 16, 2 ** 16);

        expect(after).toBe(before);
        expect(detached).toBe(false);
    });

    it('takes as much memory for a short run with the largest block as with the automatic one', async () => {
        for (const type of ['f64', 'f32'] as const) {
            for (const length of [16, 1024]) {
                const largest = await pagesAfterRuns(type, length, 2 ** 16);
                const automatic = await pagesAfterRuns(type, length, 0);

                expect(largest.after).toBe(automatic.after);
            }
        }
    });

    it('does not grow for a run slightly longer than the last, with the largest block', async () => {
        // Doubled, the scratch of 65,520 elements took 2 MiB more for 65,536
        const simd = await Lanewise.load();
        using shorter = simd.f64(2 ** 16 - 16).fill(2);
        using longer = simd.f64(2 ** 16).fill(2);
        using program = simd.compile(x => x.mul(1.25).add(2.5), { block: 2 ** 16 });

        program.run(shorter, shorter);
        const view = longer.view();
        const before = memoryPages(simd);
        program.run(longer, longer);

        expect(memoryPages(simd)).toBe(before);
        expect(view.buffer.byteLength).not.toBe(0);
        expect(longer.view()[2 ** 16 - 1]).toBe(5);
    });

    it('takes as much memory for a slightly longer run whichever arrays were allocated between runs', async () => {
        // Grown beside an array allocated after the first run, the scratch
        // was reallocated elsewhere: 82 pages where main took 55, and a trap
        // under a limit of 64
        const orders = ['upfront', 'after the first run', 'after freeing the first'] as const;
        const pages = [];
        for (const order of orders) {
            pages.push(await pagesAfterSequentialRuns(order));
        }

        expect(pages[1]).toBe(pages[0]);
        expect(pages[2]).toBe(pages[0]);
    });

    it('completes a slightly longer run, whichever arrays were allocated between runs, under a limit', async () => {
        setFlagsFromString('--wasm-max-mem-pages=64');
        try {
            for (const order of ['after the first run', 'after freeing the first'] as const) {
                expect(await pagesAfterSequentialRuns(order)).toBeLessThanOrEqual(64);
            }
        } finally {
            // V8's default, which leaves the limit to the engine
            setFlagsFromString('--wasm-max-mem-pages=4294967295');
        }
    });

    it('runs on the blocks that its scratch holds when the memory has no room for more', async () => {
        setFlagsFromString('--wasm-max-mem-pages=64');
        try {
            const simd = await Lanewise.load();
            using program = simd.compile(x => x.mul(1.25).add(2.5), { block: 2 ** 16 });
            using short = simd.f64(2 ** 14).fill(2);
            program.run(short, short);
            using long = simd.f64(2 ** 16).fill(2);
            // Fills the memory to its limit, and frees two pages: too few for
            // blocks of 65,536, four times those the scratch holds
            const fillers = [];
            try {
                for (;;) {
                    fillers.push(simd.f64(PAGE_ELEMENTS));
                }
            } catch (error) {
                expect(error).toBeInstanceOf(RangeError);
            }
            fillers.at(-1)?.free();
            fillers.at(-2)?.free();

            program.run(long, long);

            expect(memoryPages(simd)).toBeLessThanOrEqual(64);
            expect(long.view().every(x => x === 5)).toBe(true);
        } finally {
            setFlagsFromString('--wasm-max-mem-pages=4294967295');
        }
    });

    it('runs a program of more blocks than its scratch holds when the memory has no room for them', async () => {
        // The scratch, grown for blocks of 16, holds no wide vector for each
        // of the reduction's blocks, and the memory has no room for them at
        // their full size: the run trapped
        setFlagsFromString('--wasm-max-mem-pages=64');
        try {
            const simd = await Lanewise.load();
            using elementwise = simd.compile(x => x.mul(1.25).add(2.5), { block: 2 ** 16 });
            using reduction = simd.compile(x => x.mul(1.25).add(2.5).sum(), { block: 2 ** 15 });
            using short = simd.f64(16).fill(2);
            elementwise.run(short, short);
            using first = simd.f64(81_920).fill(2);
            using second = simd.f64(2 ** 17);

            const sum = reduction.run(first);

            expect(sum).toBe(409_600);
            expect(memoryPages(simd)).toBeLessThanOrEqual(64);
            expect(second).toHaveLength(2 ** 17);
        } finally {
            setFlagsFromString('--wasm-max-mem-pages=4294967295');
        }
    });

    it('grows in few steps as arrays accumulate, each by half the memory at most', async () => {
        const simd = await Lanewise.load();
        const sizes = [memoryPages(simd)];
        using arrays = new DisposableStack();

        // 64 MiB of arrays of a page, which would grow the memory 1,024
        // times if it grew by each request alone
        for (let i = 0; i < 1024; i++) {
            arrays.use(simd.f64(PAGE_ELEMENTS));
            const pages = memoryPages(simd);
            if (pages !== sizes.at(-1)) {
                sizes.push(pages);
            }
        }

        expect(sizes.length).toBeLessThan(16);
        for (let i = 1; i < sizes.length; i++) {
            expect(sizes[i]).toBeLessThanOrEqual(sizes[i - 1] * 1.5 + 2);
        }
    });

    it('extends the free space after the last array when a whole new allocation would exceed the limit', async () => {
        setFlagsFromString('--wasm-max-mem-pages=64');
        try {
            const simd = await Lanewise.load();
            using first = simd.f64(30 * PAGE_ELEMENTS).fill(1);
            using second = simd.f64(10 * PAGE_ELEMENTS).fill(2);

            // Of 60 pages, just under three are free at the end. Four more
            // are allowed. A new heap would take six, an extension three.
            using third = simd.f64(5 * PAGE_ELEMENTS);
            expect(third.view().every(x => x === 0)).toBe(true);
            expect(second.view().every(x => x === 2)).toBe(true);
            expect(first.view().every(x => x === 1)).toBe(true);
            expect(memoryPages(simd)).toBeLessThanOrEqual(64);
        } finally {
            setFlagsFromString('--wasm-max-mem-pages=4294967295');
        }
    });

    it('allocates what fits near its limit, where a step would not, and throws a RangeError beyond it', async () => {
        const limit = 64;
        setFlagsFromString(`--wasm-max-mem-pages=${limit}`);
        try {
            const simd = await Lanewise.load();
            simd.f64(30 * PAGE_ELEMENTS);
            const pages = memoryPages(simd);
            const room = limit - pages;
            // Growing by half the memory would pass the limit
            expect(Math.floor(pages / 2)).toBeGreaterThan(room);

            simd.f64((room - 2) * PAGE_ELEMENTS);
            expect(memoryPages(simd)).toBeLessThanOrEqual(limit);
            expect(() => simd.f64(3 * PAGE_ELEMENTS)).toThrow(
                new RangeError(`cannot allocate ${3 * PAGE_BYTES} bytes in WASM memory`)
            );
        } finally {
            // V8's default, which leaves the limit to the engine
            setFlagsFromString('--wasm-max-mem-pages=4294967295');
        }
    });
});
