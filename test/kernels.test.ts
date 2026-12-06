import { afterEach, expect } from 'hypotes';
import { fc, it } from 'hypotes/fast-check';
import { dtype, inputArrays, wideLimit } from './arbitraries.ts';
import { expectSameElements } from './expectations.ts';
import { simd, DEFAULT_WIDE_LIMIT } from './instance.ts';
import { evaluate } from './reference.ts';

afterEach(() => {
    simd.setWideLimitBytes(DEFAULT_WIDE_LIMIT);
});

const UNARY = ['neg', 'abs', 'sqrt'] as const;
const BINARY = ['add', 'sub', 'mul', 'div', 'min', 'max'] as const;
const TERNARY = ['mulAdd', 'mulSub'] as const;

it.prop([inputArrays(3, 300), dtype, wideLimit])(
    'each kernel is bit-identical to the same JS operation on each element',
    ([as, bs, cs], type, limit) => {
        simd.setWideLimitBytes(limit);
        using a = simd.from(as, type);
        using b = simd.from(bs, type);
        using c = simd.from(cs, type);
        using out = simd[type](as.length);
        const views = [a.view(), b.view(), c.view()];

        for (const op of UNARY) {
            simd[op](out, a);
            expectSameElements(
                out.view(),
                evaluate(type, views, ([x]) => x[op]())
            );
        }
        for (const op of BINARY) {
            simd[op](out, a, b);
            expectSameElements(
                out.view(),
                evaluate(type, views, ([x, y]) => x[op](y))
            );
        }
        for (const op of TERNARY) {
            simd[op](out, a, b, c);
            expectSameElements(
                out.view(),
                evaluate(type, views, ([x, y, z]) => x[op](y, z))
            );
        }
    }
);

it('min and max follow Math.min and Math.max for zeros and NaN', () => {
    using a = simd.from([0, -0, Number.NaN, 1, -0]);
    using b = simd.from([-0, 0, 1, Number.NaN, -0]);
    using out = simd.f64(5);

    simd.min(out, a, b);
    expectSameElements(out.view(), [-0, -0, Number.NaN, Number.NaN, -0]);

    simd.max(out, a, b);
    expectSameElements(out.view(), [0, 0, Number.NaN, Number.NaN, -0]);
});

it.prop([fc.oneof(fc.integer({ max: -1 }), fc.constant(Number.NaN))])(
    'a wide limit is never negative or NaN',
    limit => {
        expect(() => simd.setWideLimitBytes(limit)).toThrow(
            new RangeError(`invalid wide limit ${limit}`)
        );
    }
);
