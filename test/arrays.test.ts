import { readFile } from 'node:fs/promises';
import { describe, expect, it } from 'hypotes';
import { PortableSimd, type Exports, type Expr, type SimdArray } from 'portable-simd';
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

    it('types an array copied from a Float32Array as f32', () => {
        using f32 = simd.from(new Float32Array([0.1]));
        using f64 = simd.from([0.1]);
        using chosen = simd.from([0.1], 'f32');
        const values: ArrayLike<number> = new Float32Array([0.1]);
        using either = simd.from(values);
        const types: [
            Same<typeof f32, SimdArray<'f32'>>,
            Same<typeof f64, SimdArray<'f64'>>,
            Same<typeof chosen, SimdArray<'f32'>>,
            // An ArrayLike's element type is known only at runtime
            Same<typeof either, SimdArray>
        ] = [true, true, true, true];

        expect(types).toStrictEqual([true, true, true, true]);
        expect([f32.dtype, f64.dtype, chosen.dtype, either.dtype]).toStrictEqual([
            'f32',
            'f64',
            'f32',
            'f32'
        ]);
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

    it('rejects a length whose bytes WASM memory cannot hold', () => {
        expect(() => simd.f64(2 ** 29 + 1)).toThrow(
            new RangeError('cannot allocate 4294967304 bytes in WASM memory')
        );
        expect(() => simd.f32(2 ** 31)).toThrow(
            new RangeError('cannot allocate 8589934592 bytes in WASM memory')
        );
        expect(() => simd.f64(2 ** 28)).toThrow(
            new RangeError('cannot allocate 2147483648 bytes in WASM memory')
        );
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

    it('rejects arrays of another instance', async () => {
        const other = await PortableSimd.load();
        using foreign = other.from([1, 2, 3, 4]);
        using a = simd.from([10, 20, 30, 40]);
        using program = simd.compile((x, y) => x.add(y));
        using sum = simd.compile(x => x.sum());
        const error = new TypeError('an array of another PortableSimd instance');

        expect(() => simd.add(a, a, foreign)).toThrow(error);
        expect(() => simd.neg(foreign, a)).toThrow(error);
        expect(() => simd.sum(foreign)).toThrow(error);
        expect(() => simd.dot(a, foreign)).toThrow(error);
        expect(() => program.run(a, a, foreign)).toThrow(error);
        expect(() => program.run(foreign, a, a)).toThrow(error);
        expect(() => sum.run(foreign)).toThrow(error);
        expect([...a.view()]).toStrictEqual([10, 20, 30, 40]);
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

    it('drops a compiled program whose buffer cannot be allocated', async () => {
        const bytes = await readFile(new URL('../dist/portable_simd.wasm', import.meta.url));
        const { instance } = await WebAssembly.instantiate(bytes);
        const exports = instance.exports as unknown as Exports;
        const compiled: number[] = [];
        const dropped: number[] = [];
        let allocs = 0;
        let failAt = 0;
        const failing = new PortableSimd({
            ...exports,
            // compile() allocates the bytecode, then the program's buffer
            alloc: (size, align) => (++allocs === failAt ? 0 : exports.alloc(size, align)),
            vm_compile: (code, words) => {
                const handle = exports.vm_compile(code, words);
                compiled.push(handle);
                return handle;
            },
            vm_drop: handle => {
                dropped.push(handle);
                exports.vm_drop(handle);
            }
        });
        failAt = allocs + 2;

        expect(() => failing.compile(x => x.neg())).toThrow(RangeError);
        expect(compiled).toHaveLength(1);
        expect(dropped).toStrictEqual(compiled);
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

/** `true` if X and Y are each assignable to the other, as one type is */
type Same<X, Y> = [X] extends [Y] ? ([Y] extends [X] ? true : false) : false;
