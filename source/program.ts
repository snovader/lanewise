// Compiled programs: bytecode validated once by the WASM module, run many
// times on SimdArrays.

import type { DType, SimdArray } from './array.ts';
import type { Bytecode } from './compiler.ts';
import type { Heap } from './heap.ts';
import { checkStatus } from './opcodes.ts';

interface Resources {
    heap: Heap;
    handle: number;
    /** Argument pointers (u32 each), then accumulators (f64 each). */
    buffer: number;
    bytes: number;
}

const registry = new FinalizationRegistry<Resources>(release);

export interface ProgramOptions {
    /**
     * Elements per block, an integer from 0 to 65,536, which the VM rounds up
     * to whole wide vectors. Default 0 picks one that keeps the scratch blocks
     * for constants and temporaries within 32 KiB.
     */
    block?: number;
}

/** State and checks shared by element-wise and reduction programs. */
abstract class CompiledProgram<D extends DType> {
    readonly dtype: D;
    readonly inputs: number;
    /** The instructions, one per line, for inspection. */
    readonly listing: string[];
    readonly #nArgs: number;
    readonly #nAccs: number;
    readonly #block: number;
    #resources: Resources | null;

    constructor(
        heap: Heap,
        dtype: D,
        inputs: number,
        bytecode: Bytecode,
        options: ProgramOptions
    ) {
        this.dtype = dtype;
        this.inputs = inputs;
        this.listing = bytecode.listing;
        this.#nArgs = bytecode.nArgs;
        this.#nAccs = bytecode.nAccs;
        this.#block = options.block ?? 0;
        this.#resources = createResources(heap, bytecode);
        registry.register(this, this.#resources, this);
    }

    free(): void {
        if (this.#resources === null) {
            return;
        }
        registry.unregister(this);
        release(this.#resources);
        this.#resources = null;
    }

    [Symbol.dispose](): void {
        this.free();
    }

    /**
     * Runs over `inputs` and `out` (null for a reduction); returns the first
     * accumulator, or NaN without one.
     */
    protected execute(
        inputs: Array<SimdArray<D>>,
        out: SimdArray<D> | null
    ): number {
        const resources = this.#resources;
        if (resources === null) {
            throw new Error('program used after free()');
        }
        if (inputs.length !== this.inputs) {
            throw new TypeError(
                `expected ${this.inputs} inputs, got ${inputs.length}`
            );
        }

        const { heap, handle, buffer } = resources;
        const len = inputs[0].length;
        const words = heap.u32();
        const first = buffer >>> 2;
        for (let i = 0; i < inputs.length; i++) {
            words[first + i] = this.#pointerOf(heap, inputs[i], len);
        }
        if (out !== null) {
            words[first + inputs.length] = this.#pointerOf(heap, out, len);
        }

        const accs = buffer + accumulatorOffset(this.#nArgs);
        const run =
            this.dtype === 'f64'
                ? heap.exports.vm_run_f64
                : heap.exports.vm_run_f32;
        checkStatus(
            run(
                handle,
                buffer,
                this.#nArgs,
                len,
                this.#block,
                accs,
                this.#nAccs
            ),
            'program failed'
        );
        return this.#nAccs > 0 ? heap.f64()[accs >>> 3] : Number.NaN;
    }

    #pointerOf(heap: Heap, array: SimdArray<D>, len: number): number {
        if (array.dtype !== this.dtype) {
            throw new TypeError(
                `a ${array.dtype} array passed to a ${this.dtype} program`
            );
        }
        if (array.length !== len) {
            throw new RangeError(`length mismatch: ${len} and ${array.length}`);
        }
        return array.pointerIn(heap);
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
    run(out: SimdArray<D>, ...inputs: Array<SimdArray<D>>): void {
        this.execute(inputs, out);
    }
}

/** A compiled sum over an expression. */
export class ReductionProgram<
    D extends DType = DType
> extends CompiledProgram<D> {
    run(...inputs: Array<SimdArray<D>>): number {
        return this.execute(inputs, null);
    }
}

function accumulatorOffset(nArgs: number): number {
    return Math.ceil((nArgs * 4) / 8) * 8;
}

function createResources(heap: Heap, bytecode: Bytecode): Resources {
    const { code } = bytecode;
    const codePtr = heap.alloc(code.byteLength);
    heap.u32().set(code, codePtr >>> 2);
    const handle = heap.exports.vm_compile(codePtr, code.length) >>> 0;
    heap.free(codePtr, code.byteLength);
    if (handle === 0) {
        checkStatus(heap.exports.vm_last_error(), 'invalid program');
    }

    const bytes = accumulatorOffset(bytecode.nArgs) + 8 * bytecode.nAccs;
    try {
        return { heap, handle, buffer: heap.alloc(bytes), bytes };
    } catch (error) {
        heap.exports.vm_drop(handle);
        throw error;
    }
}

function release({ heap, handle, buffer, bytes }: Resources): void {
    heap.exports.vm_drop(handle);
    heap.free(buffer, bytes);
}
