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

/** The pointers of new arrays of `length` elements, which are freed */
function newPointers(instance: Lanewise, count: number, length: number): number[] {
    using stack = new DisposableStack();
    return Array.from({ length: count }, () => stack.use(instance.f64(length)).pointer);
}

function byValue(a: number, b: number): number {
    return a - b;
}

type Step =
    | { kind: 'create'; type: DType; length: number }
    | { kind: 'free' | 'forget'; at: number }
    | { kind: 'collect' };

/**
 * Lengths of up to 64 elements share cohorts of 32 arrays, and those of 2,048
 * to 12,000 cohorts of fewer arrays, or one of their own from 64 KiB: 8,192
 * f64 or 16,384 f32 or i32 elements.
 */
const step: fc.Arbitrary<Step> = fc.oneof(
    {
        weight: 4,
        arbitrary: fc.record({
            kind: fc.constant('create' as const),
            type: dtype,
            length: fc.oneof(fc.nat({ max: 64 }), fc.integer({ min: 2048, max: 12_000 }))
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
            // 2 MiB of arrays of 32 KiB, which share cohorts, and 2 MiB of
            // arrays of 1 MiB, which have one each
            forget(instance, 64, 4096);
            forget(instance, 2, 128 * 1024);
            await collectGarbage();
        }

        expect(memoryBytes(instance) - before).toBeLessThan(16 * MiB);
    });

    // In a new instance, the allocator gives new arrays the blocks freed at
    // the lowest addresses before memory that it hasn't used: they take the
    // memory of the forgotten arrays only if the registry freed those.
    it('frees the arrays forgotten last, though none is created after them', async () => {
        const instance = await Lanewise.load();
        const forgotten = forget(instance, 3, 16);
        await collectGarbage();

        expect(newPointers(instance, 3, 16).toSorted(byValue)).toStrictEqual(
            forgotten.toSorted(byValue)
        );
    });

    it('never frees the memory of a freed array again, once another array holds it', async () => {
        const instance = await Lanewise.load();
        const pointer = freeBesideForgotten(instance);
        // An array of more than 64 KiB closes the open cohort
        instance.f64(9000).free();
        using holder = instance.f64(16).fill(3);
        await collectGarbage();
        using stack = new DisposableStack();
        const added = Array.from({ length: 8 }, () => stack.use(instance.f64(16)));

        // The precondition: the allocator gave the freed block to the holder
        expect(holder.pointer).toBe(pointer);
        expectDisjoint([holder, ...added]);
        expect([...holder.view()]).toStrictEqual(new Array<number>(16).fill(3));
    });

    it('frees arrays forgotten beside a live one once it is freed', async () => {
        const instance = await Lanewise.load();
        const forgotten = forget(instance, 2, 16);
        const live = instance.f64(32);
        await collectGarbage();
        live.free();
        await collectGarbage();

        expect(newPointers(instance, 2, 16).toSorted(byValue)).toStrictEqual(
            forgotten.toSorted(byValue)
        );
    });
});
