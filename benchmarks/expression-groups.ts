// The groups that time an expression against its JS loop at one length: the
// loop, the compiled expression, and the kernels that compute the same.
import { compiledCopy, inTurn, type Group, type Variant } from '@snovader/benk';
import type { Lanewise, SimdArray } from 'lanewise';
import { checkSame, operandsCall, pairCall, type InputSets } from './inputs.ts';

type F64 = SimdArray<'f64'>;

/** A group of one expression's variants, on `sets` of `length` elements */
export type ExpressionGroup = (
    simd: Lanewise,
    sets: InputSets,
    length: number
) => Group;

export const EXPRESSION_GROUPS: readonly ExpressionGroup[] = [
    mulAddGroup,
    hypotGroup,
    dotGroup
];

// The JS loops take their arrays as parameters, as a caller's code does.
// Each variant runs a compiledCopy() of its loop, whose type feedback no
// other variant shares.

export function mulAddLoop(
    out: Float64Array,
    a: Float64Array,
    b: Float64Array,
    c: Float64Array
): void {
    for (let i = 0; i < out.length; i++) {
        out[i] = a[i] * b[i] + c[i];
    }
}

function hypotLoop(
    out: Float64Array,
    a: Float64Array,
    b: Float64Array,
    c: Float64Array
): void {
    for (let i = 0; i < out.length; i++) {
        out[i] = Math.sqrt(a[i] * a[i] + b[i] * b[i]) * c[i] - 1;
    }
}

function dotLoop(a: Float64Array, b: Float64Array): number {
    let sum = 0;
    for (let i = 0; i < a.length; i++) {
        sum += a[i] * b[i];
    }
    return sum;
}

/** `out = a * b + c`: JS, a compiled expression, and the `mulAdd` kernel */
export function mulAddGroup(
    simd: Lanewise,
    sets: InputSets,
    length: number
): Group {
    const loop = compiledCopy(mulAddLoop);
    const compiled = simd.compile((a, b, c) => a.mul(b).add(c));
    const js = inTurn(sets.js);
    const wasm = inTurn(sets.wasm);
    const kernel = inTurn(sets.wasm);

    const [first] = sets.js;
    loop(first.out, first.a, first.b, first.c);
    const [arrays] = sets.wasm;
    compiled.run(arrays.out, arrays.a, arrays.b, arrays.c);
    checkSame(arrays.out.view(), first.out, 'compiled a * b + c');
    simd.mulAdd(arrays.out, arrays.a, arrays.b, arrays.c);
    checkSame(arrays.out.view(), first.out, 'mulAdd');

    const variants: Variant[] = [
        {
            name: 'JS loop',
            run: operandsCall(js, loop)
        },
        {
            name: 'compiled',
            run: operandsCall(wasm, (out, a, b, c) => {
                compiled.run(out, a, b, c);
            })
        },
        {
            name: 'mulAdd kernel',
            run: operandsCall(kernel, (out, a, b, c) => {
                simd.mulAdd(out, a, b, c);
            })
        }
    ];
    return { name: `a * b + c, ${length} elements`, variants };
}

/**
 * `out = sqrt(a * a + b * b) * c - 1`: JS, a compiled expression, and one
 * kernel call for each operation, through full-length temporaries
 */
export function hypotGroup(
    simd: Lanewise,
    sets: InputSets,
    length: number
): Group {
    const loop = compiledCopy(hypotLoop);
    const compiled = simd.compile((a, b, c) =>
        a.mul(a).add(b.mul(b)).sqrt().mul(c).sub(1)
    );
    const t0 = simd.f64(length);
    const t1 = simd.f64(length);
    const ones = simd.f64(length).fill(1);
    const js = inTurn(sets.js);
    const wasm = inTurn(sets.wasm);
    const chained = inTurn(sets.wasm);

    const chain = (out: F64, a: F64, b: F64, c: F64): void => {
        simd.mul(t0, a, a);
        simd.mul(t1, b, b);
        simd.add(t0, t0, t1);
        simd.sqrt(t0, t0);
        simd.mul(t0, t0, c);
        simd.sub(out, t0, ones);
    };

    const [first] = sets.js;
    loop(first.out, first.a, first.b, first.c);
    const [arrays] = sets.wasm;
    compiled.run(arrays.out, arrays.a, arrays.b, arrays.c);
    checkSame(arrays.out.view(), first.out, 'compiled hypot');
    chain(arrays.out, arrays.a, arrays.b, arrays.c);
    checkSame(arrays.out.view(), first.out, 'kernel chain');

    const variants: Variant[] = [
        {
            name: 'JS loop',
            run: operandsCall(js, loop)
        },
        {
            name: 'compiled',
            run: operandsCall(wasm, (out, a, b, c) => {
                compiled.run(out, a, b, c);
            })
        },
        {
            name: '6 kernel calls',
            run: operandsCall(chained, chain)
        }
    ];
    return {
        name: `sqrt(a * a + b * b) * c - 1, ${length} elements`,
        variants
    };
}

/** `sum(a * b)`: JS, a compiled reduction, and the `dot` kernel */
export function dotGroup(
    simd: Lanewise,
    sets: InputSets,
    length: number
): Group {
    const loop = compiledCopy(dotLoop);
    const compiled = simd.compile((a, b) => a.mul(b).sum());
    const js = inTurn(sets.js);
    const wasm = inTurn(sets.wasm);
    const kernel = inTurn(sets.wasm);

    // Sums accumulate per lane, so they may differ from the sequential sum
    // in their last bits, by at most n·ε of the sum of magnitudes
    const [first] = sets.js;
    const [arrays] = sets.wasm;
    const expected = loop(first.a, first.b);
    const bound = (length + 1) * 2 ** -52 * length * 16;
    for (const [what, value] of [
        ['compiled sum(a * b)', compiled.run(arrays.a, arrays.b)],
        ['dot', simd.dot(arrays.a, arrays.b)]
    ] as const) {
        if (!(Math.abs(value - expected) <= bound)) {
            throw new Error(`${what} is ${value}, where JS gives ${expected}`);
        }
    }

    const variants: Variant[] = [
        {
            name: 'JS loop',
            run: pairCall(js, loop)
        },
        {
            name: 'compiled',
            run: pairCall(wasm, (a, b) => compiled.run(a, b))
        },
        {
            name: 'dot kernel',
            run: pairCall(kernel, (a, b) => simd.dot(a, b))
        }
    ];
    return { name: `sum(a * b), ${length} elements`, variants };
}
