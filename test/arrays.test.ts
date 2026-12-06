import { describe, expect, it } from 'hypotes';
import type { Expr, SimdArray } from 'portable-simd';
import { simd } from './instance.ts';

describe('arrays', () => {
    it('copies values in and out', () => {
        using a = simd.from([1, 2.5, -0]);
        using b = simd.from(new Float32Array([0.1]));

        expect(a.dtype).toBe('f64');
        expect(b.dtype).toBe('f32');
        expect(a.toArray()).toBeInstanceOf(Float64Array);
        expect([...a.toArray()]).toStrictEqual([1, 2.5, -0]);
        expect(b.view()[0]).toBe(Math.fround(0.1));
    });

    it('starts zero-filled', () => {
        using a = simd.f32(5);

        expect([...a.view()]).toStrictEqual([0, 0, 0, 0, 0]);
    });

    it('gives a new view after linear memory grows', () => {
        using a = simd.from([1, 2, 3]);
        const before = a.view();
        const bytesBefore = before.buffer.byteLength;

        using big = simd.f64(4 * 1024 * 1024);

        expect(big.view().buffer.byteLength).toBeGreaterThan(bytesBefore);
        expect(before).toHaveLength(0);
        expect([...a.view()]).toStrictEqual([1, 2, 3]);
    });

    it('frees an array at the end of the block that declares it with using', () => {
        let array: SimdArray | undefined;
        {
            using scoped = simd.f64(10);
            array = scoped;
        }

        expect(array.freed).toBe(true);
        expect(() => array.view()).toThrow('SimdArray used after free()');
    });

    it('rejects an invalid length', () => {
        expect(() => simd.f64(-1)).toThrow(new RangeError('invalid length -1'));
        expect(() => simd.f64(1.5)).toThrow(new RangeError('invalid length 1.5'));
    });
});

describe('errors', () => {
    it('rejects arrays of another length or element type', () => {
        using a = simd.f64(4);
        using b = simd.f64(5);
        using c = simd.f32(4);
        using program = simd.compile((x, y) => x.add(y));

        expect(() => program.run(a, a, b)).toThrow(new RangeError('length mismatch: 4 and 5'));
        expect(() => program.run(a, a, c as never)).toThrow(
            new TypeError('a f32 array passed to a f64 program')
        );
        expect(() => simd.add(a, a, b)).toThrow(new RangeError('length mismatch: 4 and 5'));
    });

    it('rejects the wrong number of inputs', () => {
        using a = simd.f64(4);
        using program = simd.compile((x, y) => x.add(y));

        expect(() => program.run(a, a)).toThrow(new TypeError('expected 2 inputs, got 1'));
    });

    it('rejects a program after free()', () => {
        using a = simd.f64(4);
        const program = simd.compile((x, y) => x.add(y));
        program.free();

        expect(() => program.run(a, a, a)).toThrow('program used after free()');
    });

    it('rejects callbacks that return something other than an expression of their inputs', () => {
        let leaked: Expr | undefined;
        simd.compile(x => (leaked = x));

        expect(() => simd.compile(() => 1 as never)).toThrow(TypeError);
        expect(() => simd.compile((...xs: Expr[]) => xs[0])).toThrow(TypeError);
        expect(() => simd.compile(x => x.add(leaked as Expr))).toThrow(
            'cannot mix expressions from different compile() calls'
        );
    });
});
