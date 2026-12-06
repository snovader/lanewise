// How linear memory grows as arrays are allocated, and what happens near its
// limit, which V8's flag lowers for the whole process: node:test runs each
// test file in a process of its own.
import { setFlagsFromString } from 'node:v8';
import { describe, expect, it } from 'hypotes';
import { Lanewise } from 'lanewise';

const PAGE_BYTES = 64 * 1024;
const PAGE_ELEMENTS = PAGE_BYTES / Float64Array.BYTES_PER_ELEMENT;

/** Pages of linear memory, read through an array's view, as a caller can */
function memoryPages(simd: Lanewise): number {
    using probe = simd.f64(0);
    return probe.view().buffer.byteLength / PAGE_BYTES;
}

describe('linear memory', () => {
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
