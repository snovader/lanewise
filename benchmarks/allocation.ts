// Times first-time allocation: filling a fresh instance with arrays that are
// kept, not freed, so that every allocation is new to the allocator and the
// memory grows as they accumulate. Against keeping as many Float64Arrays.
// After the tables, it gives the memory that each fill left the instance with.
//
// Run: yarn bench:allocation, with benk's options after it, such as
// --filter '1 KiB' or --rounds 11 for a quicker run.
import { readFile } from 'node:fs/promises';
import { bench, compiledCopy, type Group } from '@snovader/benk';
import { Lanewise, type SimdArray } from 'lanewise';

const KiB = 1024;
const MiB = 1024 * KiB;
const ARRAY_BYTES = [KiB, 64 * KiB, MiB];
const TOTAL_BYTES = [16 * MiB, 128 * MiB, 512 * MiB];

const WASM = new URL('../dist/lanewise.wasm', import.meta.url);

interface Fill {
    name: string;
    /** Elements of each array */
    length: number;
    /** Arrays in a fill */
    count: number;
}

type F64 = SimdArray<'f64'>;

const module = await WebAssembly.compile(new Uint8Array(await readFile(WASM)));

const FILLS: Fill[] = TOTAL_BYTES.flatMap(total =>
    ARRAY_BYTES.map(bytes => ({
        name: `${formatBytes(total)} in arrays of ${formatBytes(bytes)}`,
        length: bytes / Float64Array.BYTES_PER_ELEMENT,
        count: total / bytes
    }))
);

/** A fresh instance, of the module that the library's import compiled */
function freshInstance(): Promise<Lanewise> {
    return Lanewise.load();
}

function fillGroup(fill: Fill): Group {
    const { length, count } = fill;
    const fillTypedArrays = compiledCopy(typedArraysOf);
    const fillSimdArrays = compiledCopy(simdArraysOf);
    let instances: Lanewise[] = [];
    let filled: F64[][] = [];

    return {
        name: `fill ${fill.name}`,
        variants: [
            // Both are async, as loading an instance is, so that both run in
            // the same loop, whose cost is negligible next to a fill's
            {
                name: 'new Float64Array',
                async: true,
                run: () => Promise.resolve(fillTypedArrays(length, count))
            },
            {
                name: 'f64() on a fresh instance',
                async: true,
                // Loading isn't timed, and the arrays are freed after the
                // loop, as a loop that never yields would never reclaim them
                setup: async (calls: number) => {
                    instances = await Promise.all(
                        Array.from({ length: calls }, freshInstance)
                    );
                },
                run: () => {
                    const arrays = fillSimdArrays(
                        instances.pop()!,
                        length,
                        count
                    );
                    filled.push(arrays);
                    return Promise.resolve(arrays);
                },
                teardown: () => {
                    filled.forEach(freeAll);
                    filled = [];
                }
            }
        ]
    };
}

function typedArraysOf(length: number, count: number): Float64Array[] {
    const arrays = new Array<Float64Array>(count);
    for (let i = 0; i < count; i++) {
        arrays[i] = new Float64Array(length);
    }
    return arrays;
}

function simdArraysOf(simd: Lanewise, length: number, count: number): F64[] {
    const arrays = new Array<F64>(count);
    for (let i = 0; i < count; i++) {
        arrays[i] = simd.f64(length);
    }
    return arrays;
}

function freeAll(arrays: F64[]): void {
    for (const array of arrays) {
        array.free();
    }
}

/** Bytes of linear memory, read through an array's view, as a caller can */
function memoryBytes(simd: Lanewise): number {
    const probe = simd.f64(0);
    const bytes = probe.view().buffer.byteLength;
    probe.free();
    return bytes;
}

interface Footprint {
    fill: Fill;
    /** Bytes of linear memory once the arrays were allocated */
    memory: number;
}

/**
 * Fills a fresh instance once, checks that every array is zero-filled, as
 * `f64()` promises, and gives the memory that it took
 */
async function footprintOf(fill: Fill): Promise<Footprint> {
    const simd = await freshInstance();
    const arrays = simdArraysOf(simd, fill.length, fill.count);
    for (const array of arrays) {
        if (array.view().some(value => !Object.is(value, 0))) {
            throw new Error(`${fill.name}: an array isn't zero-filled`);
        }
    }

    const memory = memoryBytes(simd);
    freeAll(arrays);
    return { fill, memory };
}

/**
 * The module's initial memory: its stack and data. Read from an instance of
 * its own, as any allocation through the API may grow the memory first.
 */
const initialMemory = (
    (await WebAssembly.instantiate(module, {})).exports
        .memory as WebAssembly.Memory
).buffer.byteLength;
const footprints: Footprint[] = [];
for (const fill of FILLS) {
    footprints.push(await footprintOf(fill));
}

function printFootprints(print: (line: string) => void): void {
    print('');
    print(
        `Linear memory after one fill of a fresh instance, whose memory starts at ${formatBytes(initialMemory)}:`
    );
    print(
        'the arrays, the memory that the fill added, and its share beyond the arrays.'
    );
    for (const { fill, memory } of footprints) {
        const arrays =
            fill.length * Float64Array.BYTES_PER_ELEMENT * fill.count;
        const added = memory - initialMemory;
        const beyond = (100 * (added - arrays)) / arrays;
        print(
            `  ${fill.name.padEnd(32)} ${formatBytes(arrays).padStart(9)} ${formatBytes(added).padStart(11)} ${beyond.toFixed(1).padStart(6)}%`
        );
    }
}

function formatBytes(bytes: number): string {
    if (bytes >= MiB) {
        return `${+(bytes / MiB).toFixed(1)} MiB`;
    }
    return `${+(bytes / KiB).toFixed(1)} KiB`;
}

await bench(FILLS.map(fillGroup), {
    after: printFootprints
});
