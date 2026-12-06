import assert from 'node:assert/strict';
import { describe, test } from 'node:test';
import { PortableSimd, type DType, type Expr, type SimdArray } from '../src/index.ts';
import {
    firstMismatch,
    randomRecipe,
    sameNumber,
    testData,
    ScalarExpr,
    type Arith
} from './support.ts';

const simd = await PortableSimd.load();

const DTYPES: DType[] = ['f64', 'f32'];
// 4096 f64 / 8192 f32 elements is the default switch from wide to narrow
// vectors; 5000 and 9000 cover both sides.
const LENGTHS = [0, 1, 7, 33, 1000, 5000, 9000];

function arrays<D extends DType>(
    dtype: D,
    length: number,
    count: number,
    seed = 1
): Array<SimdArray<D>> {
    return Array.from({ length: count }, (_, i) => simd.from(testData(length, seed + i), dtype));
}

/** Evaluates a recipe per element on ScalarExprs. */
function reference(
    dtype: DType,
    inputs: SimdArray[],
    recipe: (xs: ScalarExpr[]) => ScalarExpr
): number[] {
    const views = inputs.map(input => input.view());
    return Array.from(
        { length: inputs[0].length },
        (_, i) => recipe(views.map(view => new ScalarExpr(view[i], dtype))).value
    );
}

describe('compiled expressions', () => {
    test('random expressions are bit-identical to scalar JS', () => {
        for (const dtype of DTYPES) {
            for (let seed = 1; seed <= 150; seed++) {
                const nInputs = 1 + (seed % 3);
                const recipe = randomRecipe(seed, 2 + (seed % 9));
                const program = simd.compile((...xs: Expr[]) => recipe(xs), {
                    dtype,
                    inputs: nInputs
                });
                for (const length of [0, 1, 33, 5000, 9000]) {
                    const inputs = arrays(dtype, length, nInputs, seed);
                    const out = simd[dtype](length);
                    program.run(out, ...inputs);
                    const mismatch = firstMismatch(out.view(), reference(dtype, inputs, recipe));
                    assert.equal(
                        mismatch,
                        null,
                        `${dtype} seed ${seed} length ${length}: ${mismatch}\n${program.listing.join('\n')}`
                    );
                    [...inputs, out].forEach(array => array.free());
                }
                program.free();
            }
        }
    });

    test('block size does not change results', () => {
        const build = <T extends Arith<T>>(a: T, b: T, c: T): T =>
            a.mul(b).add(c.mul(0.25)).sqrt().max(b.sub(1));
        for (const dtype of DTYPES) {
            const inputs = arrays(dtype, 3001, 3);
            const expected = reference(dtype, inputs, ([a, b, c]) => build(a, b, c));
            for (const block of [0, 1, 7, 64, 1024, 5000]) {
                const out = simd[dtype](3001);
                simd.compile((a, b, c) => build(a, b, c), { dtype, block }).run(out, ...inputs);
                assert.equal(firstMismatch(out.view(), expected), null, `${dtype} block ${block}`);
            }
        }
    });

    test('the vector width does not change element-wise results', () => {
        const build = (a: Expr, b: Expr): Expr => a.mulSub(b, 1.5).min(a.neg()).div(b.abs());
        for (const dtype of DTYPES) {
            for (const length of LENGTHS) {
                const inputs = arrays(dtype, length, 2);
                const program = simd.compile(build, { dtype });
                const results = [0, Number.MAX_SAFE_INTEGER].map(limit => {
                    simd.setWideLimitBytes(limit);
                    const out = simd[dtype](length);
                    program.run(out, ...inputs);
                    return out.toArray();
                });
                simd.setWideLimitBytes(32 * 1024);
                assert.equal(
                    firstMismatch(results[0], results[1]),
                    null,
                    `${dtype} length ${length}`
                );
            }
        }
    });

    test('output may alias an input', () => {
        const [a, b] = arrays('f64', 5000, 2);
        const expected = reference('f64', [a, b], ([x, y]) => x.mul(y).add(x).sqrt());
        simd.compile((x, y) => x.mul(y).add(x).sqrt()).run(a, a, b);
        assert.equal(firstMismatch(a.view(), expected), null);
    });

    test('an input as the result is copied', () => {
        const [a] = arrays('f64', 100, 1);
        const out = simd.f64(100);
        const copy = simd.compile(x => x);
        copy.run(out, a);
        assert.deepEqual(copy.listing, ['out = mov in0']);
        assert.equal(firstMismatch(out.view(), a.view()), null);
    });
});

describe('fusion and scheduling', () => {
    test('a single-use product fuses into add, sub and sum', () => {
        assert.deepEqual(simd.compile((a, b, c) => a.mul(b).add(c)).listing, [
            'out = muladd in0, in1, in2'
        ]);
        assert.deepEqual(simd.compile((a, b, c) => c.add(a.mul(b))).listing, [
            'out = muladd in0, in1, in2'
        ]);
        assert.deepEqual(simd.compile((a, b, c) => a.mul(b).sub(c)).listing, [
            'out = mulsub in0, in1, in2'
        ]);
        assert.deepEqual(simd.compile((a, b) => a.mul(b).sum()).listing, ['acc0 = dot in0, in1']);
        assert.deepEqual(simd.compile((a, b) => a.add(b).sum()).listing, [
            't0 = add in0, in1',
            'acc0 = sum t0'
        ]);
    });

    test('a product with another use is computed once and not fused', () => {
        const program = simd.compile((a, b, c) => a.mul(b).add(c).div(a.mul(b)));
        assert.deepEqual(program.listing, [
            't0 = mul in0, in1',
            't1 = add t0, in2',
            'out = div t1, t0'
        ]);
    });

    test('constants are rounded to the element type and shared', () => {
        assert.deepEqual(simd.compile(a => a.mul(0.1), { dtype: 'f32' }).listing, [
            `out = mul in0, ${Math.fround(0.1)}`
        ]);
        assert.deepEqual(simd.compile(a => a.add(-0).sub(-0).mul(0)).listing, [
            't0 = add in0, -0',
            't0 = sub t0, -0',
            'out = mul t0, 0'
        ]);
    });

    test('temporaries are reused, and the costlier operand goes first', () => {
        const temps = (program: { listing: string[] }): string[] =>
            [...new Set(program.listing.flatMap(line => line.match(/t\d+/g) ?? []))].sort();
        // (a + b) * (a - b) + (b + 1) * (b - 1) fuses into
        // muladd(a + b, a - b, (b + 1) * (b - 1)): evaluating the product
        // first needs three temporaries instead of four.
        assert.deepEqual(
            temps(
                simd.compile((a, b) =>
                    a
                        .add(b)
                        .mul(a.sub(b))
                        .add(b.add(1).mul(b.sub(1)))
                )
            ),
            ['t0', 't1', 't2']
        );
        // A chain reuses one temporary in place.
        assert.deepEqual(temps(simd.compile(a => a.add(1).mul(2).sqrt().neg().abs())), ['t0']);
    });
});

describe('reductions', () => {
    test('sums are deterministic and agree across kernels and the VM', () => {
        for (const dtype of DTYPES) {
            for (const length of LENGTHS) {
                const data = (seed: number): number[] =>
                    testData(length, seed).map(x =>
                        Number.isFinite(x) && Math.abs(x) < 1e300 ? x : 1
                    );
                const a = simd.from(data(1), dtype);
                const b = simd.from(data(2), dtype);
                const product = simd[dtype](length);
                simd.mul(product, a, b);

                const dot = simd.dot(a, b);
                const fused = simd.compile((x, y) => x.mul(y).sum(), { dtype }).run(a, b);
                const unfused = simd.sum(product);
                const viaVm = simd.compile(x => x.sum(), { dtype }).run(product);
                for (const [name, value] of [
                    ['vm dot', fused],
                    ['kernel sum', unfused],
                    ['vm sum', viaVm]
                ] as const) {
                    assert.ok(
                        sameNumber(value, dot),
                        `${dtype} length ${length}: ${name} ${value} != dot ${dot}`
                    );
                }

                let sequential = 0;
                let scale = 0;
                for (const x of product.view()) {
                    sequential += x;
                    scale += Math.abs(x);
                }
                const eps = dtype === 'f32' ? 2 ** -23 : 2 ** -52;
                assert.ok(
                    Math.abs(dot - sequential) <= (length + 1) * eps * scale,
                    `${dtype} length ${length}: ${dot} vs ${sequential}`
                );
            }
        }
    });

    test('sums do not depend on the vector width or the block size', () => {
        for (const dtype of DTYPES) {
            for (const length of [33, 5000, 9000, 70001]) {
                const [a, b] = arrays(dtype, length, 2).map(array =>
                    array.set(testData(length, 7).map(x => (Number.isFinite(x) ? x : 1)))
                );
                const results: number[] = [];
                for (const limit of [0, Number.MAX_SAFE_INTEGER]) {
                    simd.setWideLimitBytes(limit);
                    results.push(simd.dot(a, b));
                    for (const block of [0, 1, 48, 1000]) {
                        const program = simd.compile((x, y) => x.mul(y).sum(), { dtype, block });
                        results.push(program.run(a, b));
                    }
                }
                simd.setWideLimitBytes(32 * 1024);
                for (const value of results) {
                    assert.ok(
                        sameNumber(value, results[0]),
                        `${dtype} length ${length}: ${results.join(', ')}`
                    );
                }
            }
        }
    });
});

describe('kernels', () => {
    const unary = ['neg', 'abs', 'sqrt'] as const;
    const binary = ['add', 'sub', 'mul', 'div', 'min', 'max'] as const;
    const ternary = ['mulAdd', 'mulSub'] as const;

    test('every kernel is bit-identical to scalar JS', () => {
        for (const dtype of DTYPES) {
            for (const length of LENGTHS) {
                const [a, b, c] = arrays(dtype, length, 3);
                const out = simd[dtype](length);
                for (const op of unary) {
                    simd[op](out, a);
                    assert.equal(
                        firstMismatch(
                            out.view(),
                            reference(dtype, [a], ([x]) => x[op]())
                        ),
                        null,
                        `${dtype} ${op} ${length}`
                    );
                }
                for (const op of binary) {
                    simd[op](out, a, b);
                    assert.equal(
                        firstMismatch(
                            out.view(),
                            reference(dtype, [a, b], ([x, y]) => x[op](y))
                        ),
                        null,
                        `${dtype} ${op} ${length}`
                    );
                }
                for (const op of ternary) {
                    simd[op](out, a, b, c);
                    const expected = reference(dtype, [a, b, c], ([x, y, z]) => x[op](y, z));
                    assert.equal(
                        firstMismatch(out.view(), expected),
                        null,
                        `${dtype} ${op} ${length}`
                    );
                }
            }
        }
    });

    test('min and max follow Math.min and Math.max for zeros and NaN', () => {
        const a = simd.from([0, -0, Number.NaN, 1, -0]);
        const b = simd.from([-0, 0, 1, Number.NaN, -0]);
        const out = simd.f64(5);
        simd.min(out, a, b);
        assert.deepEqual([...out.view()], [-0, -0, Number.NaN, Number.NaN, -0]);
        simd.max(out, a, b);
        assert.deepEqual([...out.view()], [0, 0, Number.NaN, Number.NaN, -0]);
    });
});

describe('arrays and errors', () => {
    test('views are recreated after memory growth', () => {
        const a = simd.from([1, 2, 3]);
        const before = a.view();
        const bytesBefore = before.buffer.byteLength;
        const big = simd.f64(4 * 1024 * 1024);
        assert.ok(a.view().buffer.byteLength > bytesBefore, 'memory grew');
        assert.equal(before.length, 0, 'the old view is detached');
        assert.deepEqual([...a.view()], [1, 2, 3]);
        big.free();
    });

    test('mismatched arrays and freed objects throw', () => {
        const a = simd.f64(4);
        const b = simd.f64(5);
        const c = simd.f32(4);
        const program = simd.compile((x, y) => x.add(y));
        assert.throws(() => program.run(a, a, b), RangeError);
        assert.throws(() => program.run(a, a, c as never), TypeError);
        assert.throws(() => program.run(a, a), TypeError);
        assert.throws(() => simd.add(a, a, b), RangeError);
        b.free();
        assert.throws(() => b.view(), /after free/);
        program.free();
        assert.throws(() => program.run(a, a, a), /after free/);
    });

    test('invalid callbacks are rejected', () => {
        assert.throws(() => simd.compile(() => 1 as never), TypeError);
        assert.throws(() => simd.compile((...xs: Expr[]) => xs[0]), TypeError);
        let leaked: Expr | undefined;
        simd.compile(x => (leaked = x));
        assert.throws(() => simd.compile(x => x.add(leaked!)), /different compile/);
    });

    test('using frees arrays at the end of the block', () => {
        let array: SimdArray | undefined;
        {
            using scoped = simd.f64(10);
            array = scoped;
        }
        assert.equal(array.freed, true);
    });
});
