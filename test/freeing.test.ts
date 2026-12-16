import { setTimeout } from 'node:timers/promises';
import { setFlagsFromString } from 'node:v8';
import { runInNewContext } from 'node:vm';
import { describe, expect } from 'hypotes';
import { fc, it } from 'hypotes/fast-check';
import { Lanewise, type DType, type SimdArray } from 'lanewise';
import { dtype } from './arbitraries.ts';
import { expectSameElements } from './expectations.ts';
import { simd } from './instance.ts';

// The arrays forgotten without free() are freed by a FinalizationRegistry,
// whose callbacks run only after a collection, once the event loop turns.
setFlagsFromString('--expose-gc');
const gc = runInNewContext('gc') as () => void;

const MiB = 1024 * 1024;
const BYTES: Record<DType, number> = { f64: 8, f32: 4, i32: 4 };

/** Collects garbage, and lets the registry's callbacks run */
async function collectGarbage(): Promise<void> {
    for (let turn = 0; turn < 2; turn++) {
        gc();
        await setTimeout(0);
    }
}

/**
 * Creates `count` arrays of `length` elements, and forgets them. A function
 * of its own, so that no register of an async test keeps one reachable.
 */
function forget(instance: Lanewise, count: number, length: number): number[] {
    const pointers: number[] = [];
    for (let i = 0; i < count; i++) {
        pointers.push(instance.f64(length).fill(1).pointer);
    }
    return pointers;
}

/**
 * Creates two arrays, frees the first, and forgets the second, which keeps
 * their cohort's registration; returns the first's pointer.
 */
function freeBesideForgotten(instance: Lanewise): number {
    const freed = instance.f64(16);
    instance.f64(16).fill(1);
    const pointer = freed.pointer;
    freed.free();
    return pointer;
}

/** The bytes of the instance's linear memory, which never shrinks */
function memoryBytes(instance: Lanewise): number {
    using probe = instance.f64(0);
    return probe.view().buffer.byteLength;
}

/**
 * Creates `count` arrays of 16 elements, which it returns, and between them
 * arrays of 8 KiB, which it forgets: each cohort holds both.
 */
function keepBesideForgotten(instance: Lanewise, count: number): SimdArray[] {
    const kept: SimdArray[] = [];
    for (let i = 0; i < count; i++) {
        kept.push(instance.f64(16));
        instance.f64(1024).fill(1);
    }
    return kept;
}

/** The value that `run` throws, or undefined */
function thrownBy(run: () => unknown): unknown {
    try {
        run();
    } catch (error) {
        return error;
    }
    return undefined;
}

type Step =
    | { kind: 'create'; type: DType; length: number }
    | { kind: 'free' | 'forget'; at: number }
    | { kind: 'collect' };

/**
 * Lengths of up to 64 elements share cohorts of 32 arrays, and those of 256
 * to 6,000 cohorts of fewer arrays, or are registered alone from 8 KiB and 1
 * element: 1,025 f64 or 2,049 f32 or i32 elements.
 */
const step: fc.Arbitrary<Step> = fc.oneof(
    {
        weight: 4,
        arbitrary: fc.record({
            kind: fc.constant('create' as const),
            type: dtype,
            length: fc.oneof(fc.nat({ max: 64 }), fc.integer({ min: 256, max: 6000 }))
        })
    },
    { weight: 2, arbitrary: fc.record({ kind: fc.constant('free' as const), at: fc.nat() }) },
    { weight: 2, arbitrary: fc.record({ kind: fc.constant('forget' as const), at: fc.nat() }) },
    { weight: 1, arbitrary: fc.constant({ kind: 'collect' as const }) }
);

/** An array that the steps keep, filled with the index of the step that created it */
interface Kept {
    array: SimdArray;
    value: number;
}

/** Runs `steps` on `instance`, and returns the arrays that it keeps */
async function runSteps(instance: Lanewise, steps: Step[]): Promise<Kept[]> {
    const kept: Kept[] = [];
    for (const [index, { kind, ...rest }] of steps.entries()) {
        if (kind === 'collect') {
            await collectGarbage();
        } else if (kind === 'create') {
            const { type, length } = rest as { type: DType; length: number };
            kept.push({ array: instance[type](length).fill(index), value: index });
        } else if (kept.length > 0) {
            const [{ array }] = kept.splice((rest as { at: number }).at % kept.length, 1);
            if (kind === 'free') {
                array.free();
            }
        }
    }
    await collectGarbage();
    return kept;
}

/** Throws unless no two of the arrays share a byte of linear memory */
function expectDisjoint(arrays: SimdArray[]): void {
    const ranges = arrays
        .map(array => [array.pointer, array.pointer + array.length * BYTES[array.dtype]])
        .toSorted(([a], [b]) => a - b);
    for (let i = 1; i < ranges.length; i++) {
        expect(ranges[i][0]).toBeGreaterThanOrEqual(ranges[i - 1][1]);
    }
}

describe('freeing arrays', () => {
    it('throws on any use after free(), and frees an array once however often free() is called', () => {
        const a = simd.f64(4);
        a.free();
        a.free();
        using b = simd.f64(4).fill(2);
        a.free();
        using c = simd.f64(4);
        const error = new Error('SimdArray used after free()');

        expect(a.freed).toBe(true);
        expect(() => a.pointer).toThrow(error);
        expect(() => a.view()).toThrow(error);
        expect(() => a.set([1])).toThrow(error);
        expect(() => a.fill(1)).toThrow(error);
        expect(() => a.toArray()).toThrow(error);
        expect(() => simd.neg(b, a)).toThrow(error);
        expect(() => simd.sum(a)).toThrow(error);
        expect(c.pointer).not.toBe(b.pointer);
        expect([...b.view()]).toStrictEqual([2, 2, 2, 2]);
    });

    it.prop([fc.array(step, { maxLength: 40 })], { numRuns: 40 })(
        'keeps the memory of every array not freed, whatever was freed, forgotten and collected',
        async steps => {
            const instance = await Lanewise.load();
            const kept = await runSteps(instance, steps);
            // New arrays are zero-filled: one in memory that a finalizer freed
            // too early, or twice, would overwrite a kept array's elements
            using stack = new DisposableStack();
            const added = steps.map(() => stack.use(instance.f64(16)));

            expectDisjoint([...kept.map(({ array }) => array), ...added]);
            for (const { array, value } of kept) {
                expectSameElements(array.view(), new Array<number>(array.length).fill(value));
                array.free();
            }
        }
    );

    it('frees forgotten arrays once the event loop turns', async () => {
        const instance = await Lanewise.load();
        const before = memoryBytes(instance);

        for (let round = 0; round < 16; round++) {
            // 2 MiB of arrays of 8 KiB, which share cohorts, and 2 MiB of
            // arrays of 1 MiB, which are registered alone
            forget(instance, 256, 1024);
            forget(instance, 2, 128 * 1024);
            await collectGarbage();
        }

        expect(memoryBytes(instance) - before).toBeLessThan(16 * MiB);
    });

    // A new array of 32 MiB grows the memory unless it can take the memory
    // of the one forgotten before it, which the registry must have freed
    it('frees the array forgotten last, though none is created after it', async () => {
        const instance = await Lanewise.load();
        const length = 4 * MiB;
        forget(instance, 1, length);
        await collectGarbage();
        const before = memoryBytes(instance);
        using again = instance.f64(length);

        expect(memoryBytes(instance) - before).toBeLessThan(length * BYTES[again.dtype]);
    });

    it('never frees the memory of a freed array again, once another array holds it', async () => {
        const instance = await Lanewise.load();
        const pointer = freeBesideForgotten(instance);
        // The end of the job closes the open cohort
        await Promise.resolve();
        using stack = new DisposableStack();
        const holders = Array.from({ length: 8 }, () => stack.use(instance.f64(16).fill(3)));
        await collectGarbage();
        const added = Array.from({ length: 8 }, () => stack.use(instance.f64(16)));

        // The precondition: the allocator gave the freed block to a holder
        expect(holders.map(holder => holder.pointer)).toContain(pointer);
        expectDisjoint([...holders, ...added]);
        for (const holder of holders) {
            expectSameElements(holder.view(), new Array<number>(16).fill(3));
        }
    });

    // Without free(), the copies would wait for the event loop, and 32 of 1
    // MiB would grow the memory by about 32 MiB in this loop
    it('frees a copy at once when an element getter throws, and throws its error', async () => {
        const instance = await Lanewise.load();
        const length = 128 * 1024;
        const failure = new Error('the first element cannot be read');
        let reads = 0;
        const values = { length } as ArrayLike<number>;
        Object.defineProperty(values, 0, {
            get(): never {
                reads++;
                throw failure;
            }
        });
        const before = memoryBytes(instance);

        const errors = Array.from({ length: 32 }, () => thrownBy(() => instance.from(values)));
        const after = memoryBytes(instance);
        using next = instance.f64(length);

        expect(errors.every(error => error === failure)).toBe(true);
        expect(reads).toBe(32);
        expect(after - before).toBeLessThan(4 * MiB);
        // The freed block serves the next array without growing the memory
        expect(memoryBytes(instance)).toBe(after);
        expect(next).toHaveLength(length);
    });

    it('frees a copy at once when converting a view of its own memory throws after the memory grew', async () => {
        const instance = await Lanewise.load();
        const length = MiB;
        using array = instance.f64(length);
        const source = new BigInt64Array(array.view().buffer, array.pointer, length);
        const before = source.buffer.byteLength;
        // The error of the same conversion without growth
        const mixed = thrownBy(() => new Float64Array(1).set(new BigInt64Array(1) as never));

        expect(() => instance.from(source as unknown as ArrayLike<number>)).toThrow(mixed);
        const after = memoryBytes(instance);
        using next = instance.f64(length);

        expect(after).toBeGreaterThan(before);
        expect(memoryBytes(instance)).toBe(after);
        expect(next).toHaveLength(length);
    });

    it("frees a copy at once when converting a view throws, and throws its error, though its memory's buffer has a byteLength getter of its own that throws", async () => {
        const instance = await Lanewise.load();
        const length = 1024;
        using array = instance.f64(length);
        const source = new BigInt64Array(array.view().buffer, array.pointer, length);
        // The error of the same conversion
        const mixed = thrownBy(() => new Float64Array(1).set(new BigInt64Array(1) as never));
        Object.defineProperty(source.buffer, 'byteLength', {
            get(): never {
                throw new Error('byteLength was read');
            }
        });

        expect(() => instance.from(source as unknown as ArrayLike<number>)).toThrow(mixed);
        using next = instance.f64(length);

        // The same buffer: the memory didn't grow, which reading its
        // byteLength can't tell here
        expect(next.view().buffer).toBe(source.buffer);
        expect(next).toHaveLength(length);
    });

    it("frees a copy at once when a view's length property says fewer elements than it has, after the memory grew", async () => {
        const instance = await Lanewise.load();
        const length = MiB;
        using array = instance.f64(length + 2);
        const source = array.view().subarray(1, length + 1);
        Object.defineProperty(source, 'length', { value: length - 1 });
        const before = source.buffer.byteLength;

        expect(() => instance.from(source)).toThrow(RangeError);
        const after = memoryBytes(instance);
        using next = instance.f64(length - 1);

        expect(after).toBeGreaterThan(before);
        expect(memoryBytes(instance)).toBe(after);
        expect(next).toHaveLength(length - 1);
    });

    // Freed arrays that stay reachable must not keep their cohorts, and the
    // 2 MiB of arrays forgotten beside them in each round, from being freed
    it('frees arrays forgotten beside kept ones once those are freed', async () => {
        const instance = await Lanewise.load();
        const before = memoryBytes(instance);
        const freed: SimdArray[] = [];

        for (let round = 0; round < 8; round++) {
            const kept = keepBesideForgotten(instance, 256);
            await collectGarbage();
            for (const array of kept) {
                array.free();
                freed.push(array);
            }
            await collectGarbage();
        }

        expect(memoryBytes(instance) - before).toBeLessThan(8 * MiB);
        expect(freed.every(array => array.freed)).toBe(true);
    });
});
