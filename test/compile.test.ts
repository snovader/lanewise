import { afterEach, describe, expect } from 'hypotes';
import { fc, it } from 'hypotes/fast-check';
import type { DType, Expr, SimdArray } from 'portable-simd';
import { block, build, dtype, expressionCase, wideLimit } from './arbitraries.ts';
import { expectSameElements } from './expectations.ts';
import { simd, DEFAULT_WIDE_LIMIT } from './instance.ts';
import { evaluate } from './reference.ts';

afterEach(() => {
    simd.setWideLimitBytes(DEFAULT_WIDE_LIMIT);
});

/** Arrays of `values` in linear memory, which `stack` frees */
function arraysOf<D extends DType>(
    stack: DisposableStack,
    type: D,
    values: number[][]
): Array<SimdArray<D>> {
    return values.map(elements => stack.use(simd.from(elements, type)));
}

describe('compiled expressions', () => {
    it.prop([expressionCase, dtype, block, wideLimit], { numRuns: 200 })(
        'are bit-identical to the same JS operations on each element',
        ({ recipe, arrays }, type, blockSize, limit) => {
            simd.setWideLimitBytes(limit);
            using stack = new DisposableStack();
            const inputs = arraysOf(stack, type, arrays);
            using out = simd[type](arrays[0].length);
            using program = simd.compile((...xs: Expr[]) => build(recipe, xs), {
                dtype: type,
                inputs: recipe.inputs,
                block: blockSize
            });

            program.run(out, ...inputs);

            const views = inputs.map(input => input.view());
            const expected = evaluate(type, views, xs => build(recipe, xs));
            expectSameElements(out.view(), expected);
        }
    );

    it.prop([fc.nat({ max: 3000 }), dtype])(
        'may write into one of their inputs',
        (length, type) => {
            using a = simd.from(
                Array.from({ length }, (_, i) => Math.sin(i)),
                type
            );
            using b = simd.from(
                Array.from({ length }, (_, i) => Math.cos(i)),
                type
            );
            const expected = evaluate(type, [a.view(), b.view()], ([x, y]) =>
                x.mul(y).add(x).sqrt()
            );

            using program = simd.compile((x, y) => x.mul(y).add(x).sqrt(), {
                dtype: type
            });
            program.run(a, a, b);

            expectSameElements(a.view(), expected);
        }
    );

    it('copies an input that is the result', () => {
        using a = simd.from([1, -0, Number.NaN]);
        using out = simd.f64(3);
        using copy = simd.compile(x => x);

        copy.run(out, a);

        expect(copy.listing).toStrictEqual(['out = mov in0']);
        expectSameElements(out.view(), [1, -0, Number.NaN]);
    });

    it('compiles a chain of 20,000 operations, which needs one temporary', () => {
        const chain = <T extends { mul(y: number): T; add(y: number): T }>(x: T): T => {
            let e = x;
            for (let i = 0; i < 10_000; i++) {
                e = e.mul(0.5).add(1);
            }
            return e;
        };
        using a = simd.from([0, -0, 3, -1e300, Number.NaN, Number.POSITIVE_INFINITY]);
        using out = simd.f64(a.length);
        using program = simd.compile(chain);
        using sum = simd.compile(x => chain(x).sum());

        program.run(out, a);

        expect(program.listing).toHaveLength(10_000);
        expect(program.listing.at(0)).toBe('t0 = muladd in0, 0.5, 1');
        expect(program.listing.at(-2)).toBe('t0 = muladd t0, 0.5, 1');
        expect(program.listing.at(-1)).toBe('out = muladd t0, 0.5, 1');
        expectSameElements(
            out.view(),
            evaluate('f64', [a.view()], ([x]) => chain(x))
        );
        expect(sum.run(out)).toBe(simd.sum(out));
    });

    it('rejects a block size that is not an integer from 0 to 65,536', () => {
        for (const size of [-1, 1.5, Number.NaN, 2 ** 16 + 1, Number.POSITIVE_INFINITY]) {
            expect(() => simd.compile(x => x.neg(), { block: size })).toThrow(
                new RangeError(`invalid block size ${size}`)
            );
        }
    });
});

describe('fusion and scheduling', () => {
    it('fuses a product with one use into an add, a subtract or a sum', () => {
        expect(simd.compile((a, b, c) => a.mul(b).add(c)).listing).toStrictEqual([
            'out = muladd in0, in1, in2'
        ]);
        expect(simd.compile((a, b, c) => c.add(a.mul(b))).listing).toStrictEqual([
            'out = muladd in0, in1, in2'
        ]);
        expect(simd.compile((a, b, c) => a.mul(b).sub(c)).listing).toStrictEqual([
            'out = mulsub in0, in1, in2'
        ]);
        expect(simd.compile((a, b) => a.mul(b).sum()).listing).toStrictEqual([
            'acc0 = dot in0, in1'
        ]);
        expect(simd.compile((a, b) => a.add(b).sum()).listing).toStrictEqual([
            't0 = add in0, in1',
            'acc0 = sum t0'
        ]);
    });

    it('computes a product with another use once, without fusing it', () => {
        const program = simd.compile((a, b, c) => a.mul(b).add(c).div(a.mul(b)));

        expect(program.listing).toStrictEqual([
            't0 = mul in0, in1',
            't1 = add t0, in2',
            'out = div t1, t0'
        ]);
    });

    it('rounds constants to the element type and shares equal ones', () => {
        const f32 = simd.compile(a => a.mul(0.1), { dtype: 'f32' });
        const zeros = simd.compile(a => a.add(-0).sub(-0).mul(0));

        expect(f32.listing).toStrictEqual([`out = mul in0, ${Math.fround(0.1)}`]);
        expect(zeros.listing).toStrictEqual([
            't0 = add in0, -0',
            't0 = sub t0, -0',
            'out = mul t0, 0'
        ]);
    });

    it('reuses temporaries, and evaluates the costlier operand first', () => {
        const temps = (listing: string[]): string[] =>
            [...new Set(listing.flatMap(line => line.match(/t\d+/g) ?? []))].sort();
        // (a + b) * (a - b) + (b + 1) * (b - 1) fuses into
        // muladd(a + b, a - b, (b + 1) * (b - 1)): evaluating the product
        // first needs three temporaries instead of four
        const products = simd.compile((a, b) =>
            a
                .add(b)
                .mul(a.sub(b))
                .add(b.add(1).mul(b.sub(1)))
        );
        const chain = simd.compile(a => a.add(1).mul(2).sqrt().neg().abs());

        expect(temps(products.listing)).toStrictEqual(['t0', 't1', 't2']);
        expect(temps(chain.listing)).toStrictEqual(['t0']);
    });
});
