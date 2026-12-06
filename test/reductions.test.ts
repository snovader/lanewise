import { afterEach, expect } from 'hypotes';
import { fc, it } from 'hypotes/fast-check';
import type { DType } from 'portable-simd';
import { block, dtype, floatType, wideLimit } from './arbitraries.ts';
import { simd, DEFAULT_WIDE_LIMIT } from './instance.ts';

afterEach(() => {
    simd.setWideLimitBytes(DEFAULT_WIDE_LIMIT);
});

/**
 * Two arrays of one length. Float elements are finite and their products and
 * sums stay finite, so that sums that differ show as different numbers rather
 * than as the same infinity or NaN. Integer elements span the int32 range, so
 * that products and sums wrap. Lengths reach past the default switch to
 * narrow vectors, at 4,096 f64 and 8,192 f32 and i32 elements.
 */
function pairOf(type: DType): fc.Arbitrary<[number[], number[]]> {
    const element = type === 'i32' ? fc.integer() : fc.double({ min: -1e3, max: 1e3, noNaN: true });
    return fc.nat({ max: 10_000 }).chain(length => {
        const values = fc.array(element, { minLength: length, maxLength: length });
        return fc.tuple(values, values);
    });
}

const typedPair = dtype.chain(type => fc.tuple(fc.constant(type), pairOf(type)));

it.prop([typedPair, block, wideLimit], { numRuns: 60 })(
    'sums are the same from the kernels and the VM, at any block size and width',
    ([type, [as, bs]], blockSize, limit) => {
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

const floatPair = floatType.chain(type => fc.tuple(fc.constant(type), pairOf(type)));

it.prop([floatPair], { numRuns: 40 })(
    'float sums are within the error bound of a sequential sum',
    ([type, [as, bs]]) => {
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

it.prop([pairOf('i32'), block, wideLimit], { numRuns: 40 })(
    'i32 sums wrap and equal the sequential JS loop',
    ([as, bs], blockSize, limit) => {
        using a = simd.from(as, 'i32');
        using b = simd.from(bs, 'i32');
        using dot = simd.compile((x, y) => x.mul(y).sum(), { dtype: 'i32', block: blockSize });
        using sum = simd.compile(x => x.sum(), { dtype: 'i32', block: blockSize });
        let sequentialSum = 0;
        let sequentialDot = 0;
        for (let i = 0; i < as.length; i++) {
            sequentialSum = (sequentialSum + as[i]) | 0;
            sequentialDot = (sequentialDot + Math.imul(as[i], bs[i])) | 0;
        }

        simd.setWideLimitBytes(limit);

        expect(simd.sum(a)).toBe(sequentialSum);
        expect(sum.run(a)).toBe(sequentialSum);
        expect(simd.dot(a, b)).toBe(sequentialDot);
        expect(dot.run(a, b)).toBe(sequentialDot);
    }
);
