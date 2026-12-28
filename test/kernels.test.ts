import { afterEach, describe, expect } from 'hypotes';
import { fc, it } from 'hypotes/fast-check';
import type { DType, SimdArray } from 'lanewise';
import { dtype, inputArrays, operationsOf, wideLimit } from './arbitraries.ts';
import { expectSameElements } from './expectations.ts';
import { simd, DEFAULT_WIDE_LIMIT, WIDE_LIMITS } from './instance.ts';
import { evaluate } from './reference.ts';

afterEach(() => {
    simd.setWideLimitBytes(DEFAULT_WIDE_LIMIT);
});

/**
 * Calls the kernel `name`. A table of names can't call the kernels by their
 * own types, as those of one family narrow to its element types.
 */
function callKernel(name: string, ...args: Array<SimdArray | number>): void {
    const kernels = simd as unknown as Record<
        string,
        (...operands: Array<SimdArray | number>) => void
    >;
    kernels[name](...args);
}

const kernelCase = fc
    .tuple(dtype, wideLimit)
    .chain(([type, limit]) =>
        fc.tuple(
            fc.constant(type),
            fc.constant(limit),
            inputArrays(3, 300, type),
            fc.oneof(fc.nat({ max: 31 }), fc.integer({ min: -100, max: 100 }))
        )
    );

it.prop([kernelCase])(
    'each kernel matches the same JS operation on each element',
    ([type, limit, [as, bs, cs], count]) => {
        simd.setWideLimitBytes(limit);
        using a = simd.from(as, type);
        using b = simd.from(bs, type);
        using c = simd.from(cs, type);
        using out = simd[type](as.length);
        const views = [a.view(), b.view(), c.view()];
        const operations = operationsOf(type);

        for (const op of operations.unary) {
            callKernel(op, out, a);
            expectSameElements(
                out.view(),
                evaluate(type, views, ([x]) => x[op]())
            );
        }
        for (const op of operations.binary) {
            callKernel(op, out, a, b);
            expectSameElements(
                out.view(),
                evaluate(type, views, ([x, y]) => x[op](y))
            );
        }
        for (const op of operations.ternary) {
            callKernel(op, out, a, b, c);
            expectSameElements(
                out.view(),
                evaluate(type, views, ([x, y, z]) => x[op](y, z))
            );
        }
        for (const op of operations.shift) {
            callKernel(op, out, a, count);
            expectSameElements(
                out.view(),
                evaluate(type, views, ([x]) => x[op](count))
            );
        }
    }
);

it('min and max follow Math.min and Math.max for signed zeros, NaNs and infinities', () => {
    // All 49 pairs exercise whole vectors and a tail at both widths.
    const values = [0, -0, Number.NaN, -1, 1, Number.NEGATIVE_INFINITY, Number.POSITIVE_INFINITY];
    const xs = values.flatMap(x => values.map(() => x));
    const ys = values.flatMap(() => values);
    const min = xs.map((x, i) => Math.min(x, ys[i]));
    const max = xs.map((x, i) => Math.max(x, ys[i]));

    for (const type of ['f32', 'f64'] as const) {
        using a = simd.from(xs, type);
        using b = simd.from(ys, type);
        using out = simd[type](xs.length);

        for (const limit of WIDE_LIMITS) {
            simd.setWideLimitBytes(limit);
            simd.min(out, a, b);
            expectSameElements(out.view(), min);
            simd.max(out, a, b);
            expectSameElements(out.view(), max);
        }
    }
});

describe('i32 kernels', () => {
    const MIN = -(2 ** 31);
    const MAX = 2 ** 31 - 1;

    it('wrap at the extremes, as | 0 and Math.imul do', () => {
        using a = simd.from(new Int32Array([MIN, MAX, 0x10001, -1]));
        using b = simd.from(new Int32Array([-1, 1, 0x10001, MIN]));
        using out = simd.i32(4);

        simd.neg(out, a);
        expect([...out.view()]).toStrictEqual([MIN, -MAX, -0x10001, 1]);
        simd.abs(out, a);
        expect([...out.view()]).toStrictEqual([MIN, MAX, 0x10001, 1]);
        simd.add(out, a, b);
        expect([...out.view()]).toStrictEqual([MAX, MIN, 0x20002, MAX]);
        simd.mul(out, a, b);
        expect([...out.view()]).toStrictEqual([MIN, MAX, 0x20001, MIN]);
    });

    it.prop([fc.nat({ max: 3000 }), wideLimit])(
        'may write into one of their inputs',
        (length, limit) => {
            simd.setWideLimitBytes(limit);
            const values = Array.from({ length }, (_, i) => Math.imul(i, 0x9e3779b9));
            using a = simd.from(values, 'i32');
            using b = simd.from(values.toReversed(), 'i32');
            const expected = evaluate('i32', [a.view(), b.view()], ([x, y]) => x.xor(y).shr(5));

            simd.xor(a, a, b);
            simd.shr(a, a, 5);

            expectSameElements(a.view(), expected);
        }
    );

    it('mask a shift count to 0–31, as JS does', () => {
        using a = simd.from(new Int32Array([1, -1, MIN]));
        using out = simd.i32(3);

        simd.shl(out, a, 33);
        expect([...out.view()]).toStrictEqual([2, -2, 0]);
        simd.shr(out, a, -1);
        expect([...out.view()]).toStrictEqual([0, -1, -1]);
        simd.shru(out, a, 31.9);
        expect([...out.view()]).toStrictEqual([0, 1, 1]);
    });
});

describe('kernels of one family of element types', () => {
    const floatOnly = ['div', 'sqrt'] as const;
    const integerOnly = ['and', 'or', 'xor', 'not', 'shl', 'shr', 'shru'] as const;

    /** Expects `error` from the kernel `name`, which leaves its array as it was */
    function expectRejected(name: string, type: DType, error: TypeError): void {
        using a = simd.from([1.5, -0, Number.NaN, -3], type);
        const before = [...a.view()];

        expect(() => callKernel(name, a, a, a)).toThrow(error);
        expectSameElements(a.view(), before);
    }

    it('throw a TypeError for an element type that lacks them, and write nothing', () => {
        for (const name of floatOnly) {
            expectRejected(
                name,
                'i32',
                new TypeError(`${name} needs a float element type, not i32`)
            );
        }
        for (const type of ['f64', 'f32'] as const) {
            for (const name of integerOnly) {
                expectRejected(
                    name,
                    type,
                    new TypeError(`${name} needs an integer element type, not ${type}`)
                );
            }
        }
    });
});

it.prop([fc.oneof(fc.integer({ max: -1 }), fc.constant(Number.NaN))])(
    'a wide limit is never negative or NaN',
    limit => {
        expect(() => simd.setWideLimitBytes(limit)).toThrow(
            new RangeError(`invalid wide limit ${limit}`)
        );
    }
);
