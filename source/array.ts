// Arrays that live in WASM linear memory.

import type { Heap } from './heap.ts';

export type DType = 'f64' | 'f32' | 'i32';
export type TypedArrayOf<D extends DType> = D extends 'f64'
    ? Float64Array
    : D extends 'f32'
      ? Float32Array
      : Int32Array;

const BYTES: Record<DType, number> = { f64: 8, f32: 4, i32: 4 };

interface Allocation {
    heap: Heap;
    ptr: number;
    bytes: number;
}

// Frees arrays that become unreachable without free(); free() unregisters.
const registry = new FinalizationRegistry<Allocation>(release);

/**
 * A fixed-length array of `f64`, `f32` or `i32` in WASM linear memory, where
 * the kernels read and write it without copies. Create one with
 * `Lanewise.f64`, `f32`, `i32` or `from`; free it with `free()` or `using`.
 */
export class SimdArray<D extends DType = DType> {
    readonly dtype: D;
    readonly length: number;
    #allocation: Allocation | null;
    #view: TypedArrayOf<D> | null = null;

    /**
     * @internal Use `Lanewise.f64`, `f32`, `i32` or `from`. An array that
     * isn't `zeroed` holds whatever the memory held, for a caller that writes
     * every element before returning it, as `from` does.
     */
    constructor(heap: Heap, dtype: D, length: number, zeroed = true) {
        if (!Number.isSafeInteger(length) || length < 0) {
            throw new RangeError(`invalid length ${length}`);
        }
        const bytes = length * BYTES[dtype];
        this.dtype = dtype;
        this.length = length;
        const ptr = zeroed ? heap.alloc(bytes) : heap.allocUninit(bytes);
        this.#allocation = { heap, ptr, bytes };
        registry.register(this, this.#allocation, this);
    }

    /** The byte offset in linear memory. Throws once freed. */
    get pointer(): number {
        return this.#live().ptr;
    }

    /**
     * @internal The byte offset in `heap`'s memory. Throws for an array of
     * another instance, whose offset is in another memory, and once freed.
     */
    pointerIn(heap: Heap): number {
        const allocation = this.#live();
        if (allocation.heap !== heap) {
            throw new TypeError('an array of another Lanewise instance');
        }
        return allocation.ptr;
    }

    get freed(): boolean {
        return this.#allocation === null;
    }

    /**
     * A typed array over the elements, without copying. Reading and writing
     * it is how JS code accesses the data. A view is invalid after `free()`
     * and after linear memory grows (any allocation may grow it): call
     * `view()` again rather than keeping one.
     */
    view(): TypedArrayOf<D> {
        const { heap, ptr } = this.#live();
        const buffer = heap.buffer();
        if (this.#view === null || this.#view.buffer !== buffer) {
            this.#view = makeView(this.dtype, buffer, ptr, this.length);
        }
        return this.#view;
    }

    /**
     * Copies `values` in, starting at element `offset`, converted as the
     * typed array converts them: an `i32` array truncates and wraps, as `| 0`
     * does.
     */
    set(values: ArrayLike<number>, offset = 0): this {
        this.view().set(values, offset);
        return this;
    }

    fill(value: number): this {
        this.view().fill(value);
        return this;
    }

    /** Copies the elements out into a new JS-owned typed array. */
    toArray(): TypedArrayOf<D> {
        return this.view().slice() as TypedArrayOf<D>;
    }

    free(): void {
        if (this.#allocation === null) {
            return;
        }
        registry.unregister(this);
        release(this.#allocation);
        this.#allocation = null;
        this.#view = null;
    }

    [Symbol.dispose](): void {
        this.free();
    }

    #live(): Allocation {
        if (this.#allocation === null) {
            throw new Error('SimdArray used after free()');
        }
        return this.#allocation;
    }
}

const VIEWS = {
    f64: Float64Array,
    f32: Float32Array,
    i32: Int32Array
} as const;

export function bytesPerElement(dtype: DType): number {
    return BYTES[dtype];
}

function makeView<D extends DType>(
    dtype: D,
    buffer: ArrayBuffer,
    ptr: number,
    length: number
): TypedArrayOf<D> {
    const View = VIEWS[dtype];
    return new View(buffer, ptr, length) as TypedArrayOf<D>;
}

function release({ heap, ptr, bytes }: Allocation): void {
    heap.free(ptr, bytes);
}
