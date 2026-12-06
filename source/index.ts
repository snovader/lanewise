// portable-simd: array expressions on Rust std::simd kernels in WebAssembly.

import { SimdArray, type DType } from './array.ts';
import { compileGraph } from './compiler.ts';
import { Expr, Graph, Reduction } from './expr.ts';
import { instantiate, Heap, type Exports, type WasmSource } from './heap.ts';
import { checkStatus, MAX_BLOCK, Opcode } from './opcodes.ts';
import {
    ElementwiseProgram,
    ReductionProgram,
    type ProgramOptions
} from './program.ts';

export { SimdArray, type DType, type TypedArrayOf } from './array.ts';
export { Expr, Reduction, type Operand } from './expr.ts';
export type { Exports, WasmSource } from './heap.ts';
export {
    ElementwiseProgram,
    ReductionProgram,
    type ProgramOptions
} from './program.ts';

export interface LoadOptions {
    /** The WASM module; defaults to dist/portable_simd.wasm next to source/. */
    wasm?: WasmSource;
}

export interface CompileOptions<D extends DType> extends ProgramOptions {
    /** Element type of the arrays the program runs on; default `'f64'`. */
    dtype?: D;
    /** Number of inputs; defaults to the callback's parameter count. */
    inputs?: number;
}

type Build<R extends Expr | Reduction> = (...inputs: Expr[]) => R;
/**
 * The element type that `from()` picks: `f32` for a Float32Array, either for
 * an ArrayLike that may be one, and `f64` otherwise.
 */
type DTypeOf<A> = A extends Float32Array
    ? 'f32'
    : Float32Array extends A
      ? DType
      : 'f64';
type ProgramFor<R, D extends DType> = R extends Reduction
    ? ReductionProgram<D>
    : ElementwiseProgram<D>;

/**
 * One WASM instance with its own linear memory. Arrays and programs belong
 * to the instance that created them.
 */
export class PortableSimd {
    readonly #heap: Heap;

    /** @internal Use `PortableSimd.load()`. */
    constructor(exports: Exports) {
        this.#heap = new Heap(exports);
    }

    static async load(options: LoadOptions = {}): Promise<PortableSimd> {
        return new PortableSimd(await instantiate(options.wasm));
    }

    /** A zero-filled `f64` array in linear memory. */
    f64(length: number): SimdArray<'f64'> {
        return new SimdArray(this.#heap, 'f64', length);
    }

    /** A zero-filled `f32` array in linear memory. */
    f32(length: number): SimdArray<'f32'> {
        return new SimdArray(this.#heap, 'f32', length);
    }

    /**
     * Copies `values` into a new array; the element type defaults to `f32`
     * for a Float32Array and `f64` otherwise.
     */
    from<D extends DType>(values: ArrayLike<number>, dtype: D): SimdArray<D>;
    from<A extends ArrayLike<number>>(values: A): SimdArray<DTypeOf<A>>;
    from(values: ArrayLike<number>, dtype?: DType): SimdArray {
        const type = dtype ?? (values instanceof Float32Array ? 'f32' : 'f64');
        return new SimdArray(this.#heap, type, values.length).set(values);
    }

    /**
     * Compiles an expression over input arrays, for example
     * `simd.compile((a, b, c) => a.mul(b).add(c))` or
     * `simd.compile((a, b) => a.mul(b).sum())`.
     *
     * The callback runs once, on symbolic inputs. Results are bit-identical
     * to evaluating the same JS operations per element (for `f32`, with every
     * intermediate rounded by `Math.fround`), except that sums accumulate
     * per vector lane.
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
        const bytecode = compileGraph(result.node, inputs, reduction);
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

    div<D extends DType>(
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

    sqrt<D extends DType>(out: SimdArray<D>, a: SimdArray<D>): void {
        this.#unary(Opcode.Sqrt, out, a);
    }

    /** `out = a * b + c`, rounded twice like the JS expression. */
    mulAdd<D extends DType>(
        out: SimdArray<D>,
        a: SimdArray<D>,
        b: SimdArray<D>,
        c: SimdArray<D>
    ): void {
        this.#ternary(Opcode.MulAdd, out, a, b, c);
    }

    /** `out = a * b - c`, rounded twice like the JS expression. */
    mulSub<D extends DType>(
        out: SimdArray<D>,
        a: SimdArray<D>,
        b: SimdArray<D>,
        c: SimdArray<D>
    ): void {
        this.#ternary(Opcode.MulSub, out, a, b, c);
    }

    /** The sum of `a`, accumulated per vector lane. */
    sum(a: SimdArray): number {
        const heap = this.#heap;
        const x = heap.exports;
        return a.dtype === 'f64'
            ? x.sum_f64(a.pointerIn(heap), a.length)
            : x.sum_f32(a.pointerIn(heap), a.length);
    }

    /** `sum(a * b)`, accumulated per vector lane, without FMA. */
    dot<D extends DType>(a: SimdArray<D>, b: SimdArray<D>): number {
        const len = sameShape(a, b);
        const heap = this.#heap;
        const x = heap.exports;
        return a.dtype === 'f64'
            ? x.dot_f64(a.pointerIn(heap), b.pointerIn(heap), len)
            : x.dot_f32(a.pointerIn(heap), b.pointerIn(heap), len);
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
        const len = sameShape(out, a);
        const heap = this.#heap;
        const kernel =
            out.dtype === 'f64'
                ? heap.exports.unary_f64
                : heap.exports.unary_f32;
        checkStatus(
            kernel(op, out.pointerIn(heap), a.pointerIn(heap), len),
            'kernel failed'
        );
    }

    #binary<D extends DType>(
        op: Opcode,
        out: SimdArray<D>,
        a: SimdArray<D>,
        b: SimdArray<D>
    ): void {
        const len = sameShape(out, a, b);
        const heap = this.#heap;
        const kernel =
            out.dtype === 'f64'
                ? heap.exports.binary_f64
                : heap.exports.binary_f32;
        checkStatus(
            kernel(
                op,
                out.pointerIn(heap),
                a.pointerIn(heap),
                b.pointerIn(heap),
                len
            ),
            'kernel failed'
        );
    }

    #ternary<D extends DType>(
        op: Opcode,
        out: SimdArray<D>,
        a: SimdArray<D>,
        b: SimdArray<D>,
        c: SimdArray<D>
    ): void {
        const len = sameShape(out, a, b, c);
        const heap = this.#heap;
        const kernel =
            out.dtype === 'f64'
                ? heap.exports.ternary_f64
                : heap.exports.ternary_f32;
        checkStatus(
            kernel(
                op,
                out.pointerIn(heap),
                a.pointerIn(heap),
                b.pointerIn(heap),
                c.pointerIn(heap),
                len
            ),
            'kernel failed'
        );
    }
}

/** Checks that arrays share an element type and length; returns the length. */
function sameShape(first: SimdArray, ...rest: SimdArray[]): number {
    for (const array of rest) {
        if (array.dtype !== first.dtype) {
            throw new TypeError(
                `mixed element types: ${first.dtype} and ${array.dtype}`
            );
        }
        if (array.length !== first.length) {
            throw new RangeError(
                `length mismatch: ${first.length} and ${array.length}`
            );
        }
    }
    return first.length;
}
