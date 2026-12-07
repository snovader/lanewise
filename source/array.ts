// Arrays that live in WASM linear memory.

import type { Cohorts, Registration } from './cohort.ts';
import type { Heap } from './heap.ts';

export type DType = 'f64' | 'f32' | 'i32';
export type TypedArrayOf<D extends DType> = D extends 'f64'
    ? Float64Array
    : D extends 'f32'
      ? Float32Array
      : Int32Array;

const BYTES: Record<DType, number> = { f64: 8, f32: 4, i32: 4 };

/**
 * A fixed-length array of `f64`, `f32` or `i32` in WASM linear memory, where
 * the kernels read and write it without copies. Create one with
 * `Lanewise.f64`, `f32`, `i32` or `from`; free it with `free()` or `using`.
 */
export class SimdArray<D extends DType = DType> {
    readonly dtype: D;
    readonly length: number;
    readonly #heap: Heap;
    /** The byte offset, 0 once freed */
    #pointer: number;
    /** What frees the array if it's forgotten, null once freed */
    #registration: Registration | null;
    readonly #slot: number;
    #view: TypedArrayOf<D> | null = null;

    /**
     * @internal Use `Lanewise.f64`, `f32`, `i32` or `from`. An array that
     * isn't `zeroed` holds whatever the memory held, for a caller that writes
     * every element before returning it, as `from` does.
     */
    constructor(cohorts: Cohorts, dtype: D, length: number, zeroed = true) {
        if (!Number.isSafeInteger(length) || length < 0) {
            throw new RangeError(`invalid length ${length}`);
        }
        const bytes = length * BYTES[dtype];
        const heap = cohorts.heap;
        const pointer = zeroed ? heap.alloc(bytes) : heap.allocUninit(bytes);
        const registration = cohorts.registrationFor(this, bytes);

        this.dtype = dtype;
        this.length = length;
        this.#heap = heap;
        this.#pointer = pointer;
        this.#registration = registration;
        this.#slot = registration.add(pointer, bytes);
    }

    /** The byte offset in linear memory. Throws once freed. */
    get pointer(): number {
        return this.#live();
    }

    /**
     * @internal The byte offset in `heap`'s memory. Throws for an array of
     * another instance, whose offset is in another memory, and once freed.
     */
    pointerIn(heap: Heap): number {
        const pointer = this.#live();
        if (this.#heap !== heap) {
            throw new TypeError('an array of another Lanewise instance');
        }
        return pointer;
    }

    get freed(): boolean {
        return this.#registration == null;
    }

    /**
     * A typed array over the elements, without copying. Reading and writing
     * it is how JS code accesses the data. A view is invalid after `free()`
     * and after linear memory grows (any allocation may grow it): call
     * `view()` again rather than keeping one.
     */
    view(): TypedArrayOf<D> {
        const pointer = this.#live();
        const buffer = this.#heap.buffer();
        if (this.#view === null || this.#view.buffer !== buffer) {
            this.#view = makeView(this.dtype, buffer, pointer, this.length);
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
        const registration = this.#registration;
        if (registration == null) {
            return;
        }
        registration.free(this.#slot);
        this.#registration = null;
        this.#pointer = 0;
        this.#view = null;
    }

    [Symbol.dispose](): void {
        this.free();
    }

    /** The byte offset; throws once freed. */
    #live(): number {
        if (this.#pointer === 0) {
            throw new Error('SimdArray used after free()');
        }
        return this.#pointer;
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
    pointer: number,
    length: number
): TypedArrayOf<D> {
    const View = VIEWS[dtype];
    return new View(buffer, pointer, length) as TypedArrayOf<D>;
}
