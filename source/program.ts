// Compiled programs: bytecode validated once by the WASM module, run many
// times on SimdArrays.

import type { DType, SimdArray } from './array.ts';
import type { Bytecode } from './compiler.ts';
import type { Heap } from './heap.ts';
import { checkStatus } from './opcodes.ts';

export interface ProgramOptions {
    /**
     * Elements per block, an integer from 0 to 65,536, which the VM rounds up
     * to whole wide vectors. Default 0 picks one that keeps the scratch blocks
     * for constants and temporaries within 32 KiB.
     */
    block?: number;
}

// The types of `run` are those of methods, which they're looked up from:
// TypeScript compares a method's parameters both ways, and a function type's
// only contravariantly, which would keep a program of one element type from
// being a program of any, as `ElementwiseProgram<'f64'>` is an
// `ElementwiseProgram`.
type ElementwiseRun<D extends DType> = {
    run(out: SimdArray<D>, ...inputs: Array<SimdArray<D>>): void;
}['run'];
type ReductionRun<D extends DType> = {
    run(...inputs: Array<SimdArray<D>>): number;
}['run'];

/**
 * A compiled program in the WASM module, with its buffer of argument
 * pointers and accumulators: the checks and the VM call of each run.
 */
class Runner<D extends DType> {
    readonly dtype: D;
    readonly inputs: number;
    /** The index of the first argument pointer in 32-bit words. */
    readonly first: number;
    readonly #heap: Heap;
    readonly #handle: number;
    /** Argument pointers (u32 each), then accumulators (f64 each). */
    readonly #buffer: number;
    readonly #bytes: number;
    readonly #accumulators: number;
    readonly #nArgs: number;
    readonly #nAccs: number;
    readonly #block: number;
    #freed = false;

    constructor(
        heap: Heap,
        dtype: D,
        inputs: number,
        bytecode: Bytecode,
        block: number
    ) {
        const accumulators = accumulatorOffset(bytecode.nArgs);
        const bytes = accumulators + 8 * bytecode.nAccs;
        const handle = compileBytecode(heap, bytecode.code);
        let buffer: number;
        try {
            buffer = heap.alloc(bytes);
        } catch (error) {
            heap.exports.vm_drop(handle);
            throw error;
        }

        this.dtype = dtype;
        this.inputs = inputs;
        this.#heap = heap;
        this.#handle = handle;
        this.#buffer = buffer;
        this.#bytes = bytes;
        this.first = buffer >>> 2;
        this.#accumulators = buffer + accumulators;
        this.#nArgs = bytecode.nArgs;
        this.#nAccs = bytecode.nAccs;
        this.#block = block;
    }

    /**
     * Starts a call with `count` inputs: throws after `free()` and for
     * another number of inputs than the program's, so that the caller then
     * reads its inputs within range. Returns the view of memory to write
     * the arguments' pointers to, from word `first` on.
     */
    start(count: number): Uint32Array {
        if (this.#freed) {
            throwFreed();
        }
        if (count !== this.inputs) {
            throwInputCount(this.inputs, count);
        }
        return this.#heap.u32();
    }

    /** `array`'s pointer, after checking it against the program and `len`. */
    pointer(array: SimdArray<D>, len: number): number {
        if (array.dtype !== this.dtype || array.length !== len) {
            throwMismatch(this.dtype, array, len);
        }
        return array.pointerIn(this.#heap);
    }

    /** Runs over `len` elements of the arguments. */
    execute(len: number): void {
        const status = this.#heap.exports.vm_run(
            this.#handle,
            this.#buffer,
            this.#nArgs,
            len,
            this.#block,
            this.#accumulators,
            this.#nAccs
        );
        if (status !== 0) {
            checkStatus(status, 'program failed');
        }
    }

    /** The first accumulator after `execute()`. */
    sum(): number {
        return this.#heap.f64()[this.#accumulators >>> 3];
    }

    free(): void {
        if (this.#freed) {
            return;
        }
        this.#freed = true;
        const heap = this.#heap;
        heap.exports.vm_drop(this.#handle);
        heap.free(this.#buffer, this.#bytes);
    }
}

// Frees the runner of a program that becomes unreachable without free(). It
// watches the program's `run`, which the program keeps alive, rather than the
// program, since a caller may keep only `run`, which doesn't refer to it.
const registry = new FinalizationRegistry<Runner<DType>>(release);

/**
 * What element-wise and reduction programs share.
 *
 * `run` is a function of the program's own, which the constructor picks for
 * its number of inputs, rather than a method. A call costs tens of
 * nanoseconds, as much as a JS loop's work on a few dozen elements, and two
 * things cost most besides the VM:
 *
 * - The rest array. V8 reads the elements of one that doesn't escape in
 *   place, without allocating it, but only at constant indices: passing it
 *   on, or a loop's variable index, made every call allocate it.
 * - Inlining. V8 inlines about 920 bytes of bytecode into an optimized
 *   function. One method for every count of inputs took a third of that
 *   itself, and the checks of the last arrays became calls: 33.6 ns a call
 *   of `a * b + c` on one element, where a function for three inputs alone
 *   took 25.0 ns.
 *
 * So each `run` reads up to four inputs one by one, and only more in a loop,
 * which allocates.
 */
abstract class CompiledProgram<D extends DType> {
    readonly dtype: D;
    readonly inputs: number;
    /** The instructions, one per line, for inspection. */
    readonly listing: string[];
    readonly #runner: Runner<D>;

    /** @internal */
    constructor(runner: Runner<D>, listing: string[], run: object) {
        this.dtype = runner.dtype;
        this.inputs = runner.inputs;
        this.listing = listing;
        this.#runner = runner;
        registry.register(run, runner, this);
    }

    free(): void {
        registry.unregister(this);
        this.#runner.free();
    }

    [Symbol.dispose](): void {
        this.free();
    }
}

/** A compiled element-wise expression. */
export class ElementwiseProgram<
    D extends DType = DType
> extends CompiledProgram<D> {
    /**
     * Evaluates the expression on `inputs` into `out`; all arrays must have
     * the program's element type and one length. `out` may be one of the
     * inputs.
     */
    readonly run: ElementwiseRun<D>;

    /** @internal Use `Lanewise.compile()`. */
    constructor(
        heap: Heap,
        dtype: D,
        inputs: number,
        bytecode: Bytecode,
        options: ProgramOptions
    ) {
        const block = options.block ?? 0;
        const runner = new Runner(heap, dtype, inputs, bytecode, block);
        const run = elementwiseRun(runner);
        super(runner, bytecode.listing, run);
        this.run = run;
    }
}

/** A compiled sum over an expression. */
export class ReductionProgram<
    D extends DType = DType
> extends CompiledProgram<D> {
    /**
     * Returns the sum over `inputs`; all arrays must have the program's
     * element type and one length.
     */
    readonly run: ReductionRun<D>;

    /** @internal Use `Lanewise.compile()`. */
    constructor(
        heap: Heap,
        dtype: D,
        inputs: number,
        bytecode: Bytecode,
        options: ProgramOptions
    ) {
        const block = options.block ?? 0;
        const runner = new Runner(heap, dtype, inputs, bytecode, block);
        const run = reductionRun(runner);
        super(runner, bytecode.listing, run);
        this.run = run;
    }
}

/**
 * The `run` of an element-wise program, for its number of inputs. Each
 * passes the inputs, then `out`, as the program's arguments.
 */
function elementwiseRun<D extends DType>(runner: Runner<D>): ElementwiseRun<D> {
    switch (runner.inputs) {
        case 1:
            return (out, ...inputs) => {
                const words = runner.start(inputs.length);
                const { first } = runner;
                const len = inputs[0].length;
                words[first] = runner.pointer(inputs[0], len);
                words[first + 1] = runner.pointer(out, len);
                runner.execute(len);
            };
        case 2:
            return (out, ...inputs) => {
                const words = runner.start(inputs.length);
                const { first } = runner;
                const len = inputs[0].length;
                words[first] = runner.pointer(inputs[0], len);
                words[first + 1] = runner.pointer(inputs[1], len);
                words[first + 2] = runner.pointer(out, len);
                runner.execute(len);
            };
        case 3:
            return (out, ...inputs) => {
                const words = runner.start(inputs.length);
                const { first } = runner;
                const len = inputs[0].length;
                words[first] = runner.pointer(inputs[0], len);
                words[first + 1] = runner.pointer(inputs[1], len);
                words[first + 2] = runner.pointer(inputs[2], len);
                words[first + 3] = runner.pointer(out, len);
                runner.execute(len);
            };
        case 4:
            return (out, ...inputs) => {
                const words = runner.start(inputs.length);
                const { first } = runner;
                const len = inputs[0].length;
                words[first] = runner.pointer(inputs[0], len);
                words[first + 1] = runner.pointer(inputs[1], len);
                words[first + 2] = runner.pointer(inputs[2], len);
                words[first + 3] = runner.pointer(inputs[3], len);
                words[first + 4] = runner.pointer(out, len);
                runner.execute(len);
            };
        default:
            return (out, ...inputs) => {
                const words = runner.start(inputs.length);
                const { first } = runner;
                const len = inputs[0].length;
                for (let i = 0; i < inputs.length; i++) {
                    words[first + i] = runner.pointer(inputs[i], len);
                }
                words[first + inputs.length] = runner.pointer(out, len);
                runner.execute(len);
            };
    }
}

/** The `run` of a reduction, for its number of inputs. */
function reductionRun<D extends DType>(runner: Runner<D>): ReductionRun<D> {
    switch (runner.inputs) {
        case 1:
            return (...inputs) => {
                const words = runner.start(inputs.length);
                const { first } = runner;
                const len = inputs[0].length;
                words[first] = runner.pointer(inputs[0], len);
                runner.execute(len);
                return runner.sum();
            };
        case 2:
            return (...inputs) => {
                const words = runner.start(inputs.length);
                const { first } = runner;
                const len = inputs[0].length;
                words[first] = runner.pointer(inputs[0], len);
                words[first + 1] = runner.pointer(inputs[1], len);
                runner.execute(len);
                return runner.sum();
            };
        case 3:
            return (...inputs) => {
                const words = runner.start(inputs.length);
                const { first } = runner;
                const len = inputs[0].length;
                words[first] = runner.pointer(inputs[0], len);
                words[first + 1] = runner.pointer(inputs[1], len);
                words[first + 2] = runner.pointer(inputs[2], len);
                runner.execute(len);
                return runner.sum();
            };
        case 4:
            return (...inputs) => {
                const words = runner.start(inputs.length);
                const { first } = runner;
                const len = inputs[0].length;
                words[first] = runner.pointer(inputs[0], len);
                words[first + 1] = runner.pointer(inputs[1], len);
                words[first + 2] = runner.pointer(inputs[2], len);
                words[first + 3] = runner.pointer(inputs[3], len);
                runner.execute(len);
                return runner.sum();
            };
        default:
            return (...inputs) => {
                const words = runner.start(inputs.length);
                const { first } = runner;
                const len = inputs[0].length;
                for (let i = 0; i < inputs.length; i++) {
                    words[first + i] = runner.pointer(inputs[i], len);
                }
                runner.execute(len);
                return runner.sum();
            };
    }
}

function throwFreed(): never {
    throw new Error('program used after free()');
}

function throwInputCount(expected: number, count: number): never {
    throw new TypeError(`expected ${expected} inputs, got ${count}`);
}

function throwMismatch(dtype: DType, array: SimdArray, len: number): never {
    if (array.dtype !== dtype) {
        throw new TypeError(
            `a ${array.dtype} array passed to a ${dtype} program`
        );
    }
    throw new RangeError(`length mismatch: ${len} and ${array.length}`);
}

function accumulatorOffset(nArgs: number): number {
    return Math.ceil((nArgs * 4) / 8) * 8;
}

/** Validates `code` in the WASM module; returns the program's handle. */
function compileBytecode(heap: Heap, code: Uint32Array): number {
    const codePtr = heap.alloc(code.byteLength);
    heap.u32().set(code, codePtr >>> 2);
    const handle = heap.exports.vm_compile(codePtr, code.length) >>> 0;
    heap.free(codePtr, code.byteLength);
    if (handle === 0) {
        checkStatus(heap.exports.vm_last_error(), 'invalid program');
    }
    return handle;
}

function release(runner: Runner<DType>): void {
    runner.free();
}
