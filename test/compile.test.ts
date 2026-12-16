import { afterEach, describe, expect } from 'hypotes';
import { fc, it } from 'hypotes/fast-check';
import type { DType, Expr, SimdArray } from 'lanewise';
import { block, build, expressionCase, floatType, wideLimit } from './arbitraries.ts';
import { expectSameElements } from './expectations.ts';
import { simd, DEFAULT_WIDE_LIMIT } from './instance.ts';
import { evaluate, type Arith } from './reference.ts';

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
    it.prop([expressionCase, block, wideLimit], { numRuns: 300 })(
        'are bit-identical to the same JS operations on each element',
        ({ dtype: type, recipe, arrays }, blockSize, limit) => {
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

    it.prop([fc.nat({ max: 3000 }), floatType])(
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

    it.prop([fc.nat({ max: 3000 })])('may write into one of their inputs, for i32 too', length => {
        using a = simd.from(
            Array.from({ length }, (_, i) => Math.imul(i, 0x9e3779b9)),
            'i32'
        );
        using b = simd.from(
            Array.from({ length }, (_, i) => i * 7919 - 2 ** 30),
            'i32'
        );
        const expected = evaluate('i32', [a.view(), b.view()], ([x, y]) => x.mul(y).add(x).shru(3));

        using program = simd.compile((x, y) => x.mul(y).add(x).shru(3), {
            dtype: 'i32'
        });
        program.run(a, a, b);

        expectSameElements(a.view(), expected);
    });

    it('gives the same results when one program runs on lengths that change', () => {
        // Constants and temporaries, whose scratch blocks follow the length
        const floats = <T extends Arith<T>>(x: T, y: T): T =>
            x.mul(1.25).add(y.mul(y)).sub(2.5).abs();
        const ints = <T extends Arith<T>>(x: T, y: T): T =>
            x.mul(3).add(y.mul(y)).sub(5).xor(x.shl(2));
        const lengths = [16, 65_536, 1024, 0, 17, 65_536 + 3, 16];

        for (const type of ['f64', 'f32', 'i32'] as const) {
            const expression = type === 'i32' ? ints : floats;
            for (const block of [0, 1024, 2 ** 16]) {
                using program = simd.compile(expression, { dtype: type, block });
                using dot = simd.compile((x, y) => x.mul(y).sum(), { dtype: type, block });
                for (const length of lengths) {
                    using x = simd.from(valuesOf(type, length, 1), type);
                    using y = simd.from(valuesOf(type, length, 2), type);
                    using out = simd[type](length);
                    const expected = evaluate(type, [x.view(), y.view()], ([a, b]) =>
                        expression(a, b)
                    );

                    program.run(out, x, y);

                    expectSameElements(out.view(), expected);
                    expect(dot.run(x, y)).toBe(simd.dot(x, y));
                }
            }
        }
    });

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

    it('rejects an operation that the element type lacks with a TypeError', () => {
        const i32 = { dtype: 'i32' as const };

        expect(() => simd.compile(x => x.div(2), i32)).toThrow(
            new TypeError('div needs a float element type, not i32')
        );
        expect(() => simd.compile(x => x.sqrt(), i32)).toThrow(
            new TypeError('sqrt needs a float element type, not i32')
        );
        // Before it converts a constant that i32 can't take
        expect(() => simd.compile(x => x.div(1.5), i32)).toThrow(
            new TypeError('div needs a float element type, not i32')
        );
        for (const type of ['f64', 'f32'] as const) {
            const options = { dtype: type };
            const error = (name: string): TypeError =>
                new TypeError(`${name} needs an integer element type, not ${type}`);
            expect(() => simd.compile(x => x.and(x), options)).toThrow(error('and'));
            expect(() => simd.compile(x => x.or(1), options)).toThrow(error('or'));
            expect(() => simd.compile(x => x.xor(1), options)).toThrow(error('xor'));
            expect(() => simd.compile(x => x.not(), options)).toThrow(error('not'));
            expect(() => simd.compile(x => x.shl(1), options)).toThrow(error('shl'));
            expect(() => simd.compile(x => x.shr(1), options)).toThrow(error('shr'));
            expect(() => simd.compile(x => x.shru(1), options)).toThrow(error('shru'));
        }
    });

    it.prop([
        fc.oneof(
            fc.double().filter(x => !Number.isInteger(x)),
            fc.nat().map(x => 2 ** 32 + x),
            fc.nat().map(x => -(2 ** 31) - 1 - x)
        )
    ])('rejects an i32 constant that is not an integer from -2^31 to 2^32 - 1', value => {
        expect(() => simd.compile(x => x.add(value), { dtype: 'i32' })).toThrow(
            new RangeError(
                `an i32 constant must be an integer from -2^31 to 2^32 - 1, not ${value}`
            )
        );
    });

    it.prop([
        fc.constantFrom('min' as const, 'max' as const),
        fc.oneof(
            fc.integer({ min: 0, max: 2 ** 31 - 1 }).map(x => x + 2 ** 31),
            fc.double().filter(x => !Number.isInteger(x)),
            fc.nat().map(x => -(2 ** 31) - 1 - x)
        )
    ])('rejects an i32 constant of min or max that is not an int32', (op, value) => {
        const error = new RangeError(
            `an i32 constant of ${op} must be an integer from -2^31 to 2^31 - 1, not ${value}`
        );

        // JS compares the constant before it wraps: Math.max(5, 0x80000000) | 0
        // is -2^31, where max(5, 0x80000000 | 0) would be 5
        expect(() => simd.compile(x => x[op](value), { dtype: 'i32' })).toThrow(error);
        expect(() => simd.compile(x => x.add(x)[op](value), { dtype: 'i32' })).toThrow(error);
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

    it('wraps an i32 constant from -2^31 to 2^32 - 1 as | 0 does', () => {
        const masks = simd.compile(
            a =>
                a
                    .and(0xff000000)
                    .or(-0)
                    .xor(2 ** 32 - 1),
            {
                dtype: 'i32'
            }
        );

        expect(masks.listing).toStrictEqual([
            't0 = and in0, -16777216',
            't0 = or t0, 0',
            'out = xor t0, -1'
        ]);
    });

    it('lists a shift count, masked to 0-31, as its second operand', () => {
        const shifts = simd.compile(a => a.shl(33).shr(31).shru(-1), { dtype: 'i32' });

        expect(shifts.listing).toStrictEqual([
            't0 = shl in0, 1',
            't0 = shr t0, 31',
            'out = shru t0, 31'
        ]);
    });

    it('fuses an i32 product with one use as it fuses a float one', () => {
        const options = { dtype: 'i32' as const };

        expect(simd.compile((a, b, c) => a.mul(b).add(c), options).listing).toStrictEqual([
            'out = muladd in0, in1, in2'
        ]);
        expect(simd.compile((a, b) => a.mul(b).sum(), options).listing).toStrictEqual([
            'acc0 = dot in0, in1'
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

/** `length` deterministic values of `type`: spread over the int32 range, or small floats */
function valuesOf(type: DType, length: number, seed: number): number[] {
    return Array.from({ length }, (_, i) =>
        type === 'i32' ? Math.imul(i + seed, 0x9e3779b9) : 4 * Math.sin(i * seed)
    );
}
