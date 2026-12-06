// The arrays that the benchmarks run on: the same values in JS-owned typed
// arrays and in linear memory, in several sets that a variant takes in turn.
import { compiledCopy } from 'benk';
import type { PortableSimd, SimdArray } from 'portable-simd';

/**
 * Sets of input that each variant takes in turn. With one set, V8 inlines a
 * variant's call into benk's timer loop with its arrays as constants, and
 * compiles the call for them, which callers with varying data don't get.
 */
export const TURNS = 4;

export interface Operands<T> {
    a: T;
    b: T;
    c: T;
    out: T;
}

export interface InputSets {
    js: Array<Operands<Float64Array>>;
    wasm: Array<Operands<SimdArray<'f64'>>>;
}

/** `turns` sets of `length` elements in (−4, 4), as JS and WASM arrays */
export function inputSets(
    simd: PortableSimd,
    length: number,
    turns = TURNS
): InputSets {
    const js: Array<Operands<Float64Array>> = [];
    for (let turn = 0; turn < turns; turn++) {
        js.push({
            a: random(length, 4 * turn + 1),
            b: random(length, 4 * turn + 2),
            c: random(length, 4 * turn + 3),
            out: new Float64Array(length)
        });
    }

    const wasm = js.map(({ a, b, c, out }) => ({
        a: simd.from(a),
        b: simd.from(b),
        c: simd.from(c),
        out: simd.from(out)
    }));
    return { js, wasm };
}

/** Frees the linear memory of `sets` */
export function freeSets(sets: InputSets): void {
    for (const { a, b, c, out } of sets.wasm) {
        a.free();
        b.free();
        c.free();
        out.free();
    }
}

/**
 * Throws unless `actual` has the elements of `expected`, compared with
 * Object.is, so that a benchmark times only what computes the same results
 */
export function checkSame(
    actual: ArrayLike<number>,
    expected: ArrayLike<number>,
    what: string
): void {
    for (let i = 0; i < expected.length; i++) {
        if (!Object.is(actual[i], expected[i])) {
            throw new Error(
                `${what}: element ${i} is ${actual[i]}, where JS gives ${expected[i]}`
            );
        }
    }
}

/** Deterministic values in (−4, 4), from a linear congruential generator */
function random(length: number, seed: number): Float64Array {
    const values = new Float64Array(length);
    let state = seed;
    for (let i = 0; i < length; i++) {
        state = (Math.imul(state, 1_103_515_245) + 12_345) >>> 0;
        values[i] = (state / 2 ** 32) * 8 - 4;
    }
    return values;
}

/**
 * A variant's call of `fn` on the operands that `next` returns in turn. It's
 * compiled for each caller, as `compiledCopy()` compiles it: closures of one
 * function would share their call sites' feedback across groups, where `fn`
 * differs, and V8 would leave the calls in a lower tier.
 */
export function operandsCall<T>(
    next: () => Operands<T>,
    fn: (out: T, a: T, b: T, c: T) => void
): () => void {
    return compiledCopy(callOnOperands)(next, fn);
}

/** As `operandsCall()`, for a call on `a` and `b` that returns a number */
export function pairCall<T>(
    next: () => Operands<T>,
    fn: (a: T, b: T) => number
): () => number {
    return compiledCopy(callOnPair)(next, fn);
}

function callOnOperands<T>(
    next: () => Operands<T>,
    fn: (out: T, a: T, b: T, c: T) => void
): () => void {
    return () => {
        const operands = next();
        fn(operands.out, operands.a, operands.b, operands.c);
    };
}

function callOnPair<T>(
    next: () => Operands<T>,
    fn: (a: T, b: T) => number
): () => number {
    return () => {
        const operands = next();
        return fn(operands.a, operands.b);
    };
}
