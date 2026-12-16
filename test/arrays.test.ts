import { readFile } from 'node:fs/promises';
import { describe, expect } from 'hypotes';
import { fc, it } from 'hypotes/fast-check';
import {
    Lanewise,
    type DType,
    type ElementwiseProgram,
    type Exports,
    type Expr,
    type ReductionProgram,
    type SimdArray
} from 'lanewise';
import { dtype, elementOf } from './arbitraries.ts';
import { expectSameElements } from './expectations.ts';
import { simd } from './instance.ts';

// An instance whose arrays the programs of `simd` reject
const other = await Lanewise.load();

// The element types, which the tests of copies of linear memory each name
const DTYPES: DType[] = ['f64', 'f32', 'i32'];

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

    it('types an array copied from a Float32Array as f32, and from an Int32Array as i32', () => {
        using f32 = simd.from(new Float32Array([0.1]));
        using i32 = simd.from(new Int32Array([7]));
        using f64 = simd.from([0.1]);
        using chosen = simd.from([0.1], 'f32');
        const values: ArrayLike<number> = new Int32Array([7]);
        using either = simd.from(values);
        const types: [
            Same<typeof f32, SimdArray<'f32'>>,
            Same<typeof i32, SimdArray<'i32'>>,
            Same<typeof f64, SimdArray<'f64'>>,
            Same<typeof chosen, SimdArray<'f32'>>,
            // An ArrayLike's element type is known only at runtime
            Same<typeof either, SimdArray>
        ] = [true, true, true, true, true];

        expect(types).toStrictEqual([true, true, true, true, true]);
        expect([f32.dtype, i32.dtype, f64.dtype, chosen.dtype, either.dtype]).toStrictEqual([
            'f32',
            'i32',
            'f64',
            'f32',
            'i32'
        ]);
    });

    it('types a program of one element type as a program of any', () => {
        using program = simd.compile((a, b) => a.add(b), { dtype: 'f32' });
        using reduction = simd.compile(a => a.sum(), { dtype: 'i32' });
        const types: [
            Assignable<typeof program, ElementwiseProgram>,
            Assignable<typeof reduction, ReductionProgram>
        ] = [true, true];

        expect(types).toStrictEqual([true, true]);
    });

    it('converts values to i32 as an Int32Array does', () => {
        using a = simd.from([3.7, -3.7, 2 ** 31, 2 ** 32 + 5, -0, Number.NaN], 'i32');
        using b = simd.i32(2).fill(-(2 ** 31) - 1);

        expect(a.toArray()).toBeInstanceOf(Int32Array);
        expect([...a.view()]).toStrictEqual([3, -3, -(2 ** 31), 5, 0, 0]);
        expect([...b.view()]).toStrictEqual([2 ** 31 - 1, 2 ** 31 - 1]);
    });

    it('starts zero-filled', () => {
        using a = simd.f32(5);
        using b = simd.i32(3);

        expect([...a.view()]).toStrictEqual([0, 0, 0, 0, 0]);
        expect([...b.view()]).toStrictEqual([0, 0, 0]);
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
        expect(() => simd.from({ length: 2 ** 29 + 1 })).toThrow(
            new RangeError('cannot allocate 4294967304 bytes in WASM memory')
        );
    });

    it.prop([
        dtype.chain(type =>
            fc.tuple(fc.constant(type), fc.array(elementOf(type), { maxLength: 3000 }))
        )
    ])('copies exactly the values into memory that held others', ([type, values]) => {
        dirtyFreedMemory(type, values.length);
        using array = simd.from(values, type);

        expectSameElements(array.toArray(), TYPED_ARRAYS[type].from(values));
    });

    it.prop([dtype, fc.nat({ max: 3000 })])(
        'zero-fills f64(), f32() and i32() arrays in memory that held other values',
        (type, length) => {
            dirtyFreedMemory(type, length);
            using array = simd[type](length);

            expectSameElements(array.toArray(), new TYPED_ARRAYS[type](length));
        }
    );
});

describe('copies of views of linear memory', () => {
    for (const grow of [true, false]) {
        for (const from of DTYPES) {
            for (const to of [undefined, conversionOf(from)]) {
                const title = `copies a subarray of an ${from} view${to == null ? '' : ` to ${to}`}, ${grow ? 'growing' : 'without growing'} the memory`;
                it(title, async () => {
                    await expectCopyOfOwnView(from, to, grow);
                });
            }
        }
    }

    it("copies a subclass's view of its own memory after a grow from its real offset, without calling its byteOffset getter", async () => {
        const instance = await Lanewise.load();
        const length = MiB;
        let reads = 0;
        class Shifted extends Float64Array {
            override get byteOffset(): number {
                reads++;
                return super.byteOffset + BYTES.f64;
            }
        }
        using array = instance.f64(length + 2);
        array.view().set(SPECIAL);
        const memory = array.view().buffer as ArrayBuffer;
        const source = new Shifted(memory, array.pointer + 16, length);
        const reference = source.slice();
        const bytesBefore = source.buffer.byteLength;
        reads = 0;

        using copy = instance.from(source);

        expect(array.view().buffer.byteLength).toBeGreaterThan(bytesBefore);
        expect(reads).toBe(0);
        expectSameElements(copy.view(), reference);
    });

    for (const grow of [true, false]) {
        const when = grow ? 'after a grow' : 'without one';

        it(`copies a view's own elements ${when}, though its length property says one more`, async () => {
            const instance = await Lanewise.load();
            const length = grow ? MiB : 16;
            using array = instance.f64(length + 2);
            array.view().set(SPECIAL);
            const source = array.view().subarray(1, length + 1);
            const reference = source.slice();
            Object.defineProperty(source, 'length', { value: length + 1 });
            const bytesBefore = source.buffer.byteLength;

            using copy = instance.from(source);

            expect(array.view().buffer.byteLength > bytesBefore).toBe(grow);
            expect(copy).toHaveLength(length + 1);
            expectSameElements(copy.view().subarray(0, length), reference);
        });

        it(`throws a RangeError ${when} for a view whose length property says one fewer`, async () => {
            const instance = await Lanewise.load();
            const length = grow ? MiB : 16;
            using array = instance.f64(length + 2);
            const source = array.view().subarray(1, length + 1);
            Object.defineProperty(source, 'length', { value: length - 1 });
            const bytesBefore = source.buffer.byteLength;

            expect(() => instance.from(source)).toThrow(RangeError);
            expect(array.view().buffer.byteLength > bytesBefore).toBe(grow);
        });
    }

    it("copies a view after a grow, though its memory's buffer has a byteLength getter of its own that throws", async () => {
        const instance = await Lanewise.load();
        const length = MiB;
        using array = instance.f64(length + 2);
        array.view().set(SPECIAL);
        const source = array.view().subarray(1, length + 1);
        const reference = source.slice();
        const bytesBefore = source.buffer.byteLength;
        Object.defineProperty(source.buffer, 'byteLength', {
            get(): never {
                throw new Error('byteLength was read');
            }
        });

        using copy = instance.from(source);

        expect(array.view().buffer.byteLength).toBeGreaterThan(bytesBefore);
        expectSameElements(copy.view(), reference);
    });

    it('copies empty inputs, of linear memory and of JS', () => {
        using array = simd.f64(4);
        using own = simd.from(array.view().subarray(2, 2), 'i32');
        using typed = simd.from(new Float32Array(0));
        using plain = simd.from([]);

        expect([own.dtype, typed.dtype, plain.dtype]).toStrictEqual(['i32', 'f32', 'f64']);
        expect([own.length, typed.length, plain.length]).toStrictEqual([0, 0, 0]);
        expect([own.view(), typed.view(), plain.view()].map(view => view.length)).toStrictEqual([
            0, 0, 0
        ]);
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

    it('rejects i32 arrays mixed with float arrays', () => {
        using a = simd.i32(4);
        using b = simd.f32(4);
        using program = simd.compile((x, y) => x.add(y), { dtype: 'i32' });

        expect(() => program.run(a, a, b as never)).toThrow(
            new TypeError('a f32 array passed to a i32 program')
        );
        expect(() => simd.add(a, a, b as never)).toThrow(
            new TypeError('mixed element types: i32 and f32')
        );
    });

    it('rejects arrays of another instance', async () => {
        const other = await Lanewise.load();
        using foreign = other.from([1, 2, 3, 4]);
        using a = simd.from([10, 20, 30, 40]);
        using program = simd.compile((x, y) => x.add(y));
        using sum = simd.compile(x => x.sum());
        const error = new TypeError('an array of another Lanewise instance');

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

    it.prop([
        fc.integer({ min: 1, max: 6 }),
        fc.boolean(),
        fc.nat(),
        fc.constantFrom('length', 'dtype', 'instance', 'freed')
    ])(
        'checks every array of a program of 1 to 6 inputs, and the count of inputs',
        (count, reduction, at, fault) => {
            // A reduction's only input sets the length, which nothing else has
            fc.pre(fault !== 'length' || count > 1 || !reduction);
            using stack = new DisposableStack();
            const inputs = Array.from({ length: count }, (_, i) =>
                stack.use(simd.f64(4).fill(i + 1))
            );
            const out = stack.use(simd.f64(4));
            const total = (count * (count + 1)) / 2;
            const run = reduction ? reductionRun(stack, count) : elementwiseRun(stack, count);

            // The arrays in the order that a run checks them: the inputs, then out
            const arrays = reduction ? inputs : [...inputs, out];
            const position = at % arrays.length;
            const faulty = arrays.with(position, stack.use(faultyArray(fault)));
            const called = reduction ? faulty : faulty.slice(0, -1);
            const faultyOut = reduction ? out : faulty.at(-1)!;

            expect(() => run(called, faultyOut)).toThrow(faultError(fault, position));
            expect(() => run(inputs.slice(1), out)).toThrow(
                new TypeError(`expected ${count} inputs, got ${count - 1}`)
            );
            expect(() => run([...inputs, inputs[0]], out)).toThrow(
                new TypeError(`expected ${count} inputs, got ${count + 1}`)
            );
            expect(run(inputs, out)).toBe(reduction ? 4 * total : Number.NaN);
            expect([...out.view()]).toStrictEqual(
                reduction ? [0, 0, 0, 0] : [total, total, total, total]
            );
        }
    );

    it('rejects a program after free()', () => {
        using a = simd.f64(4);
        const program = simd.compile((x, y) => x.add(y));
        program.free();

        expect(() => program.run(a, a, a)).toThrow('program used after free()');
    });

    it('drops a compiled program whose buffer cannot be allocated', async () => {
        const bytes = await readFile(new URL('../dist/lanewise.wasm', import.meta.url));
        const { instance } = await WebAssembly.instantiate(bytes);
        const exports = instance.exports as unknown as Exports;
        const compiled: number[] = [];
        const dropped: number[] = [];
        let allocs = 0;
        let failAt = 0;
        const failing = new Lanewise({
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

const TYPED_ARRAYS = { f64: Float64Array, f32: Float32Array, i32: Int32Array } as const;

const BYTES: Record<DType, number> = { f64: 8, f32: 4, i32: 4 };
const MiB = 1024 * 1024;

/**
 * Elements that a copy keeps bit for bit, as each type stores them: signed
 * zeros, NaN, infinities, a subnormal, and the int32 extremes
 */
const SPECIAL = [
    -0,
    0,
    Number.NaN,
    Number.POSITIVE_INFINITY,
    Number.NEGATIVE_INFINITY,
    5e-324,
    1.5,
    -2.5,
    2 ** 31 - 1,
    -(2 ** 31)
];

/** Another element type, for a copy that converts */
function conversionOf(type: DType): DType {
    return DTYPES[(DTYPES.indexOf(type) + 1) % DTYPES.length];
}

/**
 * Copies a subarray of an array's view, 3 elements in, on a fresh instance:
 * of 8 MiB, which the memory can't hold twice, or of 64 elements, which it
 * can. Expects the copy to have converted each element as a typed array of
 * its type would, and the source to hold what it held, through a new view.
 */
async function expectCopyOfOwnView(
    from: DType,
    to: DType | undefined,
    grow: boolean
): Promise<void> {
    const instance = await Lanewise.load();
    const length = grow ? (8 * MiB) / BYTES[from] : 64;
    using array = instance[from](length + 6);
    const view = array.view();
    for (let i = 0; i < view.length; i++) {
        view[i] = SPECIAL[i % SPECIAL.length];
    }
    const source = view.subarray(3, 3 + length);
    const reference = source.slice();
    const expected = new TYPED_ARRAYS[to ?? from](length);
    expected.set(reference);
    const bytesBefore = source.buffer.byteLength;

    using copy = to == null ? instance.from(source) : instance.from(source, to);

    expect(copy.dtype).toBe(to ?? from);
    expect(array.view().buffer.byteLength > bytesBefore).toBe(grow);
    // Growth detached the view that was passed in
    expect(source).toHaveLength(grow ? 0 : length);
    expectSameElements(copy.view(), expected);
    expectSameElements(array.view().subarray(3, 3 + length), reference);
}

/**
 * Leaves memory that the next array of `length` elements of `type` is likely
 * to reuse holding other values: an array of that size, written and freed
 */
function dirtyFreedMemory(type: DType, length: number): void {
    simd[type](length).fill(-1.5).free();
}

/** `true` if X and Y are each assignable to the other, as one type is */
type Same<X, Y> = [X] extends [Y] ? ([Y] extends [X] ? true : false) : false;

/** `true` if X is assignable to Y */
type Assignable<X, Y> = [X] extends [Y] ? true : false;

/** A run of a program on `inputs`, into `out` for an element-wise one, which returns NaN */
type Run = (inputs: Array<SimdArray<'f64'>>, out: SimdArray<'f64'>) => number;

/** A program that sums `count` inputs, run as a `Run` */
function elementwiseRun(stack: DisposableStack, count: number): Run {
    const program = stack.use(simd.compile(sumOf, { inputs: count }));
    return (inputs, out) => {
        program.run(out, ...inputs);
        return Number.NaN;
    };
}

/** A reduction of the sum of `count` inputs, run as a `Run` */
function reductionRun(stack: DisposableStack, count: number): Run {
    const program = stack.use(simd.compile((...xs) => sumOf(...xs).sum(), { inputs: count }));
    return inputs => program.run(...inputs);
}

function sumOf(...xs: Expr[]): Expr {
    return xs.reduce((sum, x) => sum.add(x));
}

type Fault = 'length' | 'dtype' | 'instance' | 'freed';

/** An array that a program of 4-element f64 arrays rejects */
function faultyArray(fault: Fault): SimdArray<'f64'> {
    switch (fault) {
        case 'length':
            return simd.f64(5);
        case 'dtype':
            return simd.f32(4) as never;
        case 'instance':
            return other.f64(4);
        case 'freed': {
            const array = simd.f64(4);
            array.free();
            return array;
        }
    }
}

/** The error of a faulty array at `position`; a first input sets the length */
function faultError(fault: Fault, position: number): Error {
    switch (fault) {
        case 'length':
            return new RangeError(
                position === 0 ? 'length mismatch: 5 and 4' : 'length mismatch: 4 and 5'
            );
        case 'dtype':
            return new TypeError('a f32 array passed to a f64 program');
        case 'instance':
            return new TypeError('an array of another Lanewise instance');
        case 'freed':
            return new Error('SimdArray used after free()');
    }
}
