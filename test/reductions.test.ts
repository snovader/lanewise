import { afterEach, expect } from 'hypotes';
import { fc, it } from 'hypotes/fast-check';
import { block, dtype, wideLimit } from './arbitraries.ts';
import { simd, DEFAULT_WIDE_LIMIT } from './instance.ts';

afterEach(() => {
    simd.setWideLimitBytes(DEFAULT_WIDE_LIMIT);
});

/**
 * Two arrays of one length, of finite elements whose products and sums stay
 * finite, so that sums that differ show as different numbers rather than as
 * the same infinity or NaN. Lengths reach past the default switch to narrow
 * vectors, at 4,096 f64 and 8,192 f32 elements.
 */
const pair = fc.nat({ max: 10_000 }).chain(length => {
    const values = fc.array(fc.double({ min: -1e3, max: 1e3, noNaN: true }), {
        minLength: length,
        maxLength: length
    });
    return fc.tuple(values, values);
});

it.prop([pair, dtype, block, wideLimit], { numRuns: 40 })(
    'sums are the same from the kernels and the VM, at any block size and width',
    ([as, bs], type, blockSize, limit) => {
        using a = simd.from(as, type);
        using b = simd.from(bs, type);
        using product = simd[type](as.length);
        using dot = simd.compile((x, y) => x.mul(y).sum(), { dtype: type, block: blockSize });
        using sum = simd.compile(x => x.sum(), { dtype: type, block: blockSize });
        const expected = simd.dot(a, b);

        simd.setWideLimitBytes(limit);
        simd.mul(product, a, b);

        expect(simd.dot(a, b)).toBe(expected);
        expect(dot.run(a, b)).toBe(expected);
        expect(simd.sum(product)).toBe(expected);
        expect(sum.run(product)).toBe(expected);
    }
);

it.prop([pair, dtype], { numRuns: 40 })(
    'sums are within the error bound of a sequential sum',
    ([as, bs], type) => {
        using a = simd.from(as, type);
        using b = simd.from(bs, type);
        using product = simd[type](as.length);
        simd.mul(product, a, b);

        let sequential = 0;
        let magnitude = 0;
        for (const x of product.view()) {
            sequential += x;
            magnitude += Math.abs(x);
        }

        // Any order of summation is within n·ε of the sum of magnitudes
        const epsilon = type === 'f32' ? 2 ** -23 : 2 ** -52;
        const bound = (as.length + 1) * epsilon * magnitude;
        expect(Math.abs(simd.dot(a, b) - sequential)).toBeLessThanOrEqual(bound);
    }
);
