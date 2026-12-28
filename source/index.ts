// lanewise: array expressions on Rust std::simd kernels in WebAssembly.

import { SimdArray, type DType } from './array.ts';
import { Cohorts } from './cohort.ts';
import { compileGraph } from './compiler.ts';
import { Expr, Graph, Reduction } from './expr.ts';
import {
    byteOffsetOf,
    instantiate,
    typedLengthOf,
    Heap,
    type Exports
} from './heap.ts';
import {
    checkOperation,
    checkStatus,
    MAX_BLOCK,
    Opcode,
    OPCODE_NAMES
} from './opcodes.ts';
import {
    ElementwiseProgram,
    ReductionProgram,
    type ProgramOptions
} from './program.ts';

export { SimdArray, type DType, type TypedArrayOf } from './array.ts';
export { Expr, Reduction, type Operand } from './expr.ts';
export type { Exports } from './heap.ts';
export {
    ElementwiseProgram,
    ReductionProgram,
    type ProgramOptions
} from './program.ts';

export interface CompileOptions<D extends DType> extends ProgramOptions {
    /** Element type of the arrays the program runs on; default `'f64'`. */
    dtype?: D;
    /** Number of inputs; defaults to the callback's parameter count. */
    inputs?: number;
}

type Build<R extends Expr | Reduction> = (...inputs: Expr[]) => R;
/**
 * The element type that `from()` picks: `f32` for a Float32Array, `i32` for
 * an Int32Array, any for an ArrayLike that may be either, and `f64`
 * otherwise.
 */
type DTypeOf<A> = A extends Float32Array
    ? 'f32'
    : A extends Int32Array
      ? 'i32'
      : Float32Array extends A
        ? DType
        : Int32Array extends A
          ? DType
          : 'f64';
type FloatDType = 'f64' | 'f32';
/** The kernel exports of one element type */
interface Kernels {
    unary: Exports['unary_f64'];
    binary: Exports['binary_f64'];
    ternary: Exports['ternary_f64'];
    sum: Exports['sum_f64'];
    dot: Exports['dot_f64'];
}
type ProgramFor<R, D extends DType> = R extends Reduction
    ? ReductionProgram<D>
    : ElementwiseProgram<D>;

/**
 * One WASM instance with its own linear memory. Arrays and programs belong
 * to the instance that created them.
 */
export class Lanewise {
    readonly #heap: Heap;
    readonly #cohorts: Cohorts;
    readonly #kernels: Record<DType, Kernels>;

    /** @internal Use `Lanewise.load()`. */
    constructor(exports: Exports) {
        this.#heap = new Heap(exports);
        this.#cohorts = new Cohorts(this.#heap);
        this.#kernels = kernelsOf(exports);
    }

    /** A new instance of the package's module, `dist/lanewise.wasm`. */
    static async load(): Promise<Lanewise> {
        return new Lanewise(await instantiate());
    }

    /** A zero-filled `f64` array in linear memory. */
    f64(length: number): SimdArray<'f64'> {
        return new SimdArray(this.#cohorts, 'f64', length);
    }

    /** A zero-filled `f32` array in linear memory. */
    f32(length: number): SimdArray<'f32'> {
        return new SimdArray(this.#cohorts, 'f32', length);
    }

    /** A zero-filled `i32` array in linear memory. */
    i32(length: number): SimdArray<'i32'> {
        return new SimdArray(this.#cohorts, 'i32', length);
    }

    /**
     * Copies `values` into a new array, converted as `set()` converts them;
     * the element type defaults to `f32` for a Float32Array, `i32` for an
     * Int32Array and `f64` otherwise.
     *
     * The array isn't zeroed first, since `set()` writes every element. An
     * `ArrayLike` whose length changes between reads, as a getter's may,
     * leaves the elements beyond what `set()` read unspecified. So does one
     * whose elements grow the instance's memory as they're read, as a getter
     * that allocates an array does: the growth detaches the view that `set()`
     * writes through, and the rest of its writes are dropped.
     *
     * A typed array over this instance's memory, as another array's `view()`
     * or a subarray of one, is copied whole, though allocating the new array
     * may grow the memory and detach it. It's copied as `set()` copies it
     * without a grow, by its own offset and length: an own `byteOffset` or
     * `length` that says otherwise, of a subclass or the instance, isn't
     * read for this. If the copy throws, the new array is freed at once, and
     * the error propagates.
     */
    from<D extends DType>(values: ArrayLike<number>, dtype: D): SimdArray<D>;
    from<A extends ArrayLike<number>>(values: A): SimdArray<DTypeOf<A>>;
    from(values: ArrayLike<number>, dtype?: DType): SimdArray {
        const type = dtype ?? dtypeOf(values);
        // The allocation may grow the memory, which detaches the values if
        // they're a view of it, and their byte offset and length with them.
        // set() copies a typed array's own length, whatever its property says
        const memory = this.#heap.buffer();
        const byteOffset = byteOffsetOf(values);
        const length = typedLengthOf(values);

        const array = new SimdArray(this.#cohorts, type, values.length, false);
        try {
            return array.set(values);
        } catch (error) {
            // A copy from a detached typed array throws a TypeError, so the
            // copy's path checks for a grow only here
            return copyAfterGrow(
                this.#heap,
                array,
                values,
                memory,
                byteOffset,
                length,
                error
            );
        }
    }

    /**
     * Compiles an expression over input arrays, for example
     * `simd.compile((a, b, c) => a.mul(b).add(c))` or
     * `simd.compile((a, b) => a.mul(b).sum())`.
     *
     * The callback runs once, on symbolic inputs. Element-wise results match
     * the same JS operations under `Object.is`. The bit pattern of a NaN result
     * is unspecified. Each intermediate is rounded by `Math.fround` for `f32`
     * and wrapped by `| 0` for `i32`. Float sums accumulate per vector lane.
     *
     * An operation that the element type doesn't have throws a TypeError.
     * An `i32` constant must be an integer from −2^31 to 2^32 − 1, or for
     * `min` and `max` from −2^31 to 2^31 − 1 since JS compares it unwrapped.
     * A constant outside that range throws a RangeError.
     */
    compile<R extends Expr | Reduction, D extends DType = 'f64'>(
        build: Build<R>,
        options: CompileOptions<D> = {}
    ): ProgramFor<R, D> {
        const dtype = (options.dtype ?? 'f64') as D;
        const inputs = options.inputs ?? build.length;
        if (!Number.isInteger(inputs) || inputs < 1) {
            throw new TypeError(
                'an expression needs at least one input; pass options.inputs for rest parameters'
            );
        }
        const block = options.block ?? 0;
        if (!Number.isInteger(block) || block < 0 || block > MAX_BLOCK) {
            throw new RangeError(`invalid block size ${block}`);
        }

        const graph = new Graph(dtype);
        const result = build(
            ...Array.from({ length: inputs }, (_, i) => graph.input(i))
        );
        if (
            !(result instanceof Expr || result instanceof Reduction) ||
            result.graph !== graph
        ) {
            throw new TypeError(
                'the callback must return an expression built from its inputs'
            );
        }

        const reduction = result instanceof Reduction;
        const bytecode = compileGraph(result.node, inputs, reduction, dtype);
        const Program = reduction ? ReductionProgram : ElementwiseProgram;
        return new Program(
            this.#heap,
            dtype,
            inputs,
            bytecode,
            options
        ) as ProgramFor<R, D>;
    }

    // Single kernels, without the VM's per-call setup.

    add<D extends DType>(
        out: SimdArray<D>,
        a: SimdArray<D>,
        b: SimdArray<D>
    ): void {
        this.#binary(Opcode.Add, out, a, b);
    }

    sub<D extends DType>(
        out: SimdArray<D>,
        a: SimdArray<D>,
        b: SimdArray<D>
    ): void {
        this.#binary(Opcode.Sub, out, a, b);
    }

    mul<D extends DType>(
        out: SimdArray<D>,
        a: SimdArray<D>,
        b: SimdArray<D>
    ): void {
        this.#binary(Opcode.Mul, out, a, b);
    }

    /** For floats only: an `i32` array throws a TypeError. */
    div<D extends FloatDType>(
        out: SimdArray<D>,
        a: SimdArray<D>,
        b: SimdArray<D>
    ): void {
        this.#binary(Opcode.Div, out, a, b);
    }

    min<D extends DType>(
        out: SimdArray<D>,
        a: SimdArray<D>,
        b: SimdArray<D>
    ): void {
        this.#binary(Opcode.Min, out, a, b);
    }

    max<D extends DType>(
        out: SimdArray<D>,
        a: SimdArray<D>,
        b: SimdArray<D>
    ): void {
        this.#binary(Opcode.Max, out, a, b);
    }

    neg<D extends DType>(out: SimdArray<D>, a: SimdArray<D>): void {
        this.#unary(Opcode.Neg, out, a);
    }

    abs<D extends DType>(out: SimdArray<D>, a: SimdArray<D>): void {
        this.#unary(Opcode.Abs, out, a);
    }

    /** For floats only: an `i32` array throws a TypeError. */
    sqrt<D extends FloatDType>(out: SimdArray<D>, a: SimdArray<D>): void {
        this.#unary(Opcode.Sqrt, out, a);
    }

    /** `out = a & b`, for `i32` only: other arrays throw a TypeError. */
    and(out: SimdArray<'i32'>, a: SimdArray<'i32'>, b: SimdArray<'i32'>): void {
        this.#binary(Opcode.And, out, a, b);
    }

    /** `out = a | b`, for `i32` only. */
    or(out: SimdArray<'i32'>, a: SimdArray<'i32'>, b: SimdArray<'i32'>): void {
        this.#binary(Opcode.Or, out, a, b);
    }

    /** `out = a ^ b`, for `i32` only. */
    xor(out: SimdArray<'i32'>, a: SimdArray<'i32'>, b: SimdArray<'i32'>): void {
        this.#binary(Opcode.Xor, out, a, b);
    }

    /** `out = ~a`, for `i32` only. */
    not(out: SimdArray<'i32'>, a: SimdArray<'i32'>): void {
        this.#unary(Opcode.Not, out, a);
    }

    /** `out = a << count`, for `i32` only: the count is masked to 0–31. */
    shl(out: SimdArray<'i32'>, a: SimdArray<'i32'>, count: number): void {
        this.#shift(Opcode.Shl, out, a, count);
    }

    /** `out = a >> count`, for `i32` only, which copies the sign bit. */
    shr(out: SimdArray<'i32'>, a: SimdArray<'i32'>, count: number): void {
        this.#shift(Opcode.Shr, out, a, count);
    }

    /** `out = (a >>> count) | 0`, for `i32` only, which shifts in zeros. */
    shru(out: SimdArray<'i32'>, a: SimdArray<'i32'>, count: number): void {
        this.#shift(Opcode.Shru, out, a, count);
    }

    /**
     * `out = a * b + c`, rounded twice like the JS expression; for `i32`,
     * `(Math.imul(a, b) + c) | 0`.
     */
    mulAdd<D extends DType>(
        out: SimdArray<D>,
        a: SimdArray<D>,
        b: SimdArray<D>,
        c: SimdArray<D>
    ): void {
        this.#ternary(Opcode.MulAdd, out, a, b, c);
    }

    /**
     * `out = a * b - c`, rounded twice like the JS expression; for `i32`,
     * `(Math.imul(a, b) - c) | 0`.
     */
    mulSub<D extends DType>(
        out: SimdArray<D>,
        a: SimdArray<D>,
        b: SimdArray<D>,
        c: SimdArray<D>
    ): void {
        this.#ternary(Opcode.MulSub, out, a, b, c);
    }

    /**
     * The sum of `a`, accumulated per vector lane. An `i32` sum wraps, as
     * `s = (s + x) | 0` does, and equals the sequential loop's.
     */
    sum(a: SimdArray): number {
        const heap = this.#heap;
        return this.#kernels[a.dtype].sum(a.pointerIn(heap), a.length);
    }

    /**
     * `sum(a * b)`, accumulated per vector lane, without FMA. An `i32` sum
     * wraps, as `s = (s + Math.imul(x, y)) | 0` does.
     */
    dot<D extends DType>(a: SimdArray<D>, b: SimdArray<D>): number {
        checkShape(a, b);
        const heap = this.#heap;
        return this.#kernels[a.dtype].dot(
            a.pointerIn(heap),
            b.pointerIn(heap),
            a.length
        );
    }

    /**
     * Tuning: element-wise operations on arrays up to this many bytes use 8
     * v128 per loop iteration, larger ones 1 (default 32 KiB, measured on an
     * Apple M2 Pro). Sums always use 8. Applies to this instance only.
     * Fractions round down; 2^32 − 1 and above, `Infinity` included, make
     * every array wide. Throws a RangeError for a negative number or NaN.
     */
    setWideLimitBytes(bytes: number): void {
        if (!(bytes >= 0)) {
            throw new RangeError(`invalid wide limit ${bytes}`);
        }
        // The export takes a wasm32 usize, which JS would wrap modulo 2^32
        this.#heap.exports.set_wide_limit_bytes(
            Math.min(Math.floor(bytes), 2 ** 32 - 1)
        );
    }

    #unary<D extends DType>(
        op: Opcode,
        out: SimdArray<D>,
        a: SimdArray<D>
    ): void {
        checkShape(out, a);
        const heap = this.#heap;
        const status = this.#kernels[out.dtype].unary(
            op,
            out.pointerIn(heap),
            a.pointerIn(heap),
            out.length
        );
        if (status !== 0) {
            throwKernelError(status, op, out.dtype);
        }
    }

    #binary<D extends DType>(
        op: Opcode,
        out: SimdArray<D>,
        a: SimdArray<D>,
        b: SimdArray<D>
    ): void {
        checkShape(out, a);
        checkShape(out, b);
        const heap = this.#heap;
        const status = this.#kernels[out.dtype].binary(
            op,
            out.pointerIn(heap),
            a.pointerIn(heap),
            b.pointerIn(heap),
            out.length
        );
        if (status !== 0) {
            throwKernelError(status, op, out.dtype);
        }
    }

    #ternary<D extends DType>(
        op: Opcode,
        out: SimdArray<D>,
        a: SimdArray<D>,
        b: SimdArray<D>,
        c: SimdArray<D>
    ): void {
        checkShape(out, a);
        checkShape(out, b);
        checkShape(out, c);
        const heap = this.#heap;
        const status = this.#kernels[out.dtype].ternary(
            op,
            out.pointerIn(heap),
            a.pointerIn(heap),
            b.pointerIn(heap),
            c.pointerIn(heap),
            out.length
        );
        if (status !== 0) {
            throwKernelError(status, op, out.dtype);
        }
    }

    /**
     * The export masks the count to 0–31, as JS masks it. It reads any
     * arrays as int32 ones, so float arrays, which an untyped caller may pass,
     * throw here.
     */
    #shift(
        op: Opcode,
        out: SimdArray<'i32'>,
        a: SimdArray<'i32'>,
        count: number
    ): void {
        checkShape(out, a);
        if (out.dtype !== 'i32') {
            checkOperation(OPCODE_NAMES[op], out.dtype);
        }
        const heap = this.#heap;
        const status = heap.exports.shift_i32(
            op,
            out.pointerIn(heap),
            a.pointerIn(heap),
            count,
            out.length
        );
        if (status !== 0) {
            throwKernelError(status, op, out.dtype);
        }
    }
}

/**
 * Throws for a kernel's non-zero status. The exports return the unknown
 * opcode's status for an opcode of the other family, which this reports as
 * the TypeError that `checkOperation` throws, so that a successful call
 * doesn't check the operation. The callers test the status themselves: a
 * call of this function on every success cost 24 B of heap per six kernel
 * calls in `yarn bench`.
 */
function throwKernelError(status: number, op: Opcode, dtype: DType): void {
    checkOperation(OPCODE_NAMES[op], dtype);
    checkStatus(status, 'kernel failed');
}

/**
 * Copies `values` into `array` again, over the current memory, if they're a
 * view of `memory` that the allocation of `array` detached by growing it, at
 * the `byteOffset` and of the `length` that they had before. Otherwise, or if
 * that view or copy throws too, frees `array` at once, where the registry
 * would wait for the event loop, and throws the first error that wasn't a
 * detached view's.
 */
function copyAfterGrow(
    heap: Heap,
    array: SimdArray,
    values: ArrayLike<number>,
    memory: ArrayBuffer,
    byteOffset: number,
    length: number,
    error: unknown
): SimdArray {
    try {
        const source = heap.reattach(values, memory, byteOffset, length);
        if (source == null) {
            throw error;
        }
        return array.set(source);
    } catch (copyError) {
        array.free();
        throw copyError;
    }
}

function dtypeOf(values: ArrayLike<number>): DType {
    if (values instanceof Float32Array) {
        return 'f32';
    }
    return values instanceof Int32Array ? 'i32' : 'f64';
}

function kernelsOf(exports: Exports): Record<DType, Kernels> {
    return {
        f64: {
            unary: exports.unary_f64,
            binary: exports.binary_f64,
            ternary: exports.ternary_f64,
            sum: exports.sum_f64,
            dot: exports.dot_f64
        },
        f32: {
            unary: exports.unary_f32,
            binary: exports.binary_f32,
            ternary: exports.ternary_f32,
            sum: exports.sum_f32,
            dot: exports.dot_f32
        },
        i32: {
            unary: exports.unary_i32,
            binary: exports.binary_i32,
            ternary: exports.ternary_i32,
            sum: exports.sum_i32,
            dot: exports.dot_i32
        }
    };
}

/**
 * Checks that `array` has `first`'s element type and length. The kernels
 * check each array against the first with it, rather than all at once with a
 * rest array, which each call allocated.
 */
function checkShape(first: SimdArray, array: SimdArray): void {
    if (array.dtype !== first.dtype || array.length !== first.length) {
        throwShapeMismatch(first, array);
    }
}

function throwShapeMismatch(first: SimdArray, array: SimdArray): never {
    if (array.dtype !== first.dtype) {
        throw new TypeError(
            `mixed element types: ${first.dtype} and ${array.dtype}`
        );
    }
    throw new RangeError(
        `length mismatch: ${first.length} and ${array.length}`
    );
}
