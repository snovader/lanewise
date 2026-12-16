// The WASM instance and its linear memory.

// The module that `yarn build` writes, beside the bundle: the same file from
// `source/heap.ts`, in this repository, and from the published `dist/index.js`.
// A source phase import gives the compiled module, which every instance shares.
// The runtime finds and loads it, or the bundler of an application does.
// oxlint-disable-next-line import/no-relative-parent-imports -- dist/ is where the build writes the module, for the source and the bundle alike
import source wasmModule from '../dist/lanewise.wasm';

/** The exports of dist/lanewise.wasm; pointers are byte offsets. */
export interface Exports {
    memory: WebAssembly.Memory;
    alloc(size: number, align: number): number;
    alloc_uninit(size: number, align: number): number;
    dealloc(ptr: number, size: number, align: number): void;
    set_wide_limit_bytes(bytes: number): void;
    vm_compile(code: number, words: number): number;
    vm_last_error(): number;
    vm_drop(program: number): void;
    vm_run(
        program: number,
        args: number,
        nArgs: number,
        len: number,
        block: number,
        accs: number,
        nAccs: number
    ): number;
    unary_f64: Unary;
    unary_f32: Unary;
    unary_i32: Unary;
    binary_f64: Binary;
    binary_f32: Binary;
    binary_i32: Binary;
    ternary_f64: Ternary;
    ternary_f32: Ternary;
    ternary_i32: Ternary;
    sum_f64: Sum;
    sum_f32: Sum;
    sum_i32: Sum;
    dot_f64: Dot;
    dot_f32: Dot;
    dot_i32: Dot;
    shift_i32(
        op: number,
        out: number,
        a: number,
        count: number,
        len: number
    ): number;
}

type Unary = (op: number, out: number, a: number, len: number) => number;
type Binary = (
    op: number,
    out: number,
    a: number,
    b: number,
    len: number
) => number;
type Ternary = (
    op: number,
    out: number,
    a: number,
    b: number,
    c: number,
    len: number
) => number;
type Sum = (a: number, len: number) => number;
type Dot = (a: number, b: number, len: number) => number;

/** Arrays and buffers are aligned for v128 loads. */
export const ALIGN = 16;

/** The largest `usize` on wasm32: JS passes `alloc` its size modulo 2^32. */
const MAX_ALLOC_BYTES = 2 ** 32 - 1;

/** A new instance of the module, with linear memory of its own */
export async function instantiate(): Promise<Exports> {
    const instance = await WebAssembly.instantiate(wasmModule, {});
    return instance.exports as unknown as Exports;
}

/**
 * Allocation in linear memory, and typed-array views of it that are
 * recreated after the memory grows (growing detaches the old buffer).
 */
export class Heap {
    readonly exports: Exports;
    #buffer: ArrayBuffer;
    #u32: Uint32Array;
    #f64: Float64Array;

    constructor(exports: Exports) {
        this.exports = exports;
        this.#buffer = exports.memory.buffer;
        this.#u32 = new Uint32Array(this.#buffer);
        this.#f64 = new Float64Array(this.#buffer);
    }

    /** Allocates zeroed bytes; throws when linear memory can't hold them. */
    alloc(bytes: number): number {
        const ptr =
            bytes <= MAX_ALLOC_BYTES
                ? this.exports.alloc(bytes, ALIGN) >>> 0
                : 0;
        return ptr === 0 ? cannotAllocate(bytes) : ptr;
    }

    /**
     * Allocates bytes without zeroing them, for a caller that writes every
     * byte before anything reads one; throws as `alloc()` does.
     */
    allocUninit(bytes: number): number {
        const ptr =
            bytes <= MAX_ALLOC_BYTES
                ? this.exports.alloc_uninit(bytes, ALIGN) >>> 0
                : 0;
        return ptr === 0 ? cannotAllocate(bytes) : ptr;
    }

    free(ptr: number, bytes: number): void {
        this.exports.dealloc(ptr, bytes, ALIGN);
    }

    /** The whole memory as 32-bit words, valid until the memory grows. */
    u32(): Uint32Array {
        if (this.#detached()) {
            this.#refresh();
        }
        return this.#u32;
    }

    /** The whole memory as f64 elements, valid until the memory grows. */
    f64(): Float64Array {
        if (this.#detached()) {
            this.#refresh();
        }
        return this.#f64;
    }

    /** The current memory buffer, detached when the memory grows. */
    buffer(): ArrayBuffer {
        if (this.#detached()) {
            this.#refresh();
        }
        return this.#buffer;
    }

    /**
     * `values` over the current memory, if they're a typed array of `memory`,
     * and a grow has detached `memory` since: a typed array of the same kind,
     * at the `byteOffset` and of the `length` that `byteOffsetOf()` and
     * `typedLengthOf()` read before the grow. Null for any other values.
     */
    reattach(
        values: ArrayLike<number>,
        memory: ArrayBuffer,
        byteOffset: number,
        length: number
    ): ArrayLike<number> | null {
        // The memory's buffer changes only when a grow detaches it. Its
        // identity, unlike its byteLength, is no property that a caller can
        // override on the buffer that a view exposes
        if (memory === this.buffer()) {
            return null;
        }
        const kind = kindOf.call(values);
        const View = kind == null ? undefined : TYPED_ARRAYS.get(kind);
        if (View == null || bufferOf.call(values) !== memory) {
            return null;
        }
        return new View(this.buffer(), byteOffset, length);
    }

    /**
     * Reading memory.buffer is an API call that costs about 10 ns; a view of
     * the whole (never empty) memory has length 0 only once growth detached
     * it. The accessors test this themselves and call `#refresh()` only then,
     * so that V8 doesn't inline its rarely run body into each caller, where
     * it took inlining budget from a program's checks.
     */
    #detached(): boolean {
        return this.#u32.length === 0;
    }

    #refresh(): void {
        const buffer = this.exports.memory.buffer;
        this.#buffer = buffer;
        this.#u32 = new Uint32Array(buffer);
        this.#f64 = new Float64Array(buffer);
    }
}

/**
 * A typed array's byte offset, which a grow of its memory sets to 0, or 0 for
 * any other value. Read from its internal slot, which neither a subclass's
 * getter nor a proxy can change, so no caller's code runs and none decides
 * where a copy reads. A property read, which V8 inlines, took about 1 ns less
 * a call of `from()`, by `results/from-growth.txt`.
 */
export function byteOffsetOf(values: unknown): number {
    return kindOf.call(values) == null ? 0 : byteOffsetGetter.call(values);
}

/**
 * A typed array's own length, which a grow of its memory sets to 0, or 0 for
 * any other value. Read as `byteOffsetOf()` reads the offset: `set()` copies
 * this length, not what a `length` property of a subclass or the instance
 * says.
 */
export function typedLengthOf(values: unknown): number {
    return kindOf.call(values) == null ? 0 : lengthGetter.call(values);
}

function cannotAllocate(bytes: number): never {
    throw new RangeError(`cannot allocate ${bytes} bytes in WASM memory`);
}

/**
 * The accessors of `%TypedArray%.prototype`, which read a typed array's
 * internal slots, as neither a subclass nor a proxy can change them. A
 * detached typed array keeps its kind and its buffer, but its offset and
 * length read as 0.
 */
const TYPED_ARRAY_PROTOTYPE = Object.getPrototypeOf(
    Int8Array.prototype
) as object;
/** The kind's name, as `'Float64Array'`, or undefined for any other value */
const kindOf = accessor(Symbol.toStringTag) as (
    this: unknown
) => string | undefined;
const bufferOf = accessor('buffer') as (this: unknown) => ArrayBufferLike;
const byteOffsetGetter = accessor('byteOffset') as (this: unknown) => number;
const lengthGetter = accessor('length') as (this: unknown) => number;

function accessor(key: PropertyKey): (this: unknown) => unknown {
    const descriptor = Object.getOwnPropertyDescriptor(
        TYPED_ARRAY_PROTOTYPE,
        key
    );
    // oxlint-disable-next-line typescript/unbound-method -- the callers call the getter on the typed array that they pass as `this`
    return descriptor?.get as (this: unknown) => unknown;
}

/**
 * The constructors of each kind, by name. `set()` converts the elements of a
 * BigInt64Array as it would have before the grow: it throws a TypeError.
 */
type ViewConstructor = new (
    buffer: ArrayBuffer,
    byteOffset: number,
    length: number
) => ArrayLike<number>;
const TYPED_ARRAYS = new Map<string, ViewConstructor>(
    [
        Int8Array,
        Uint8Array,
        Uint8ClampedArray,
        Int16Array,
        Uint16Array,
        Int32Array,
        Uint32Array,
        Float16Array,
        Float32Array,
        Float64Array,
        BigInt64Array,
        BigUint64Array
    ].map(View => [View.name, View as unknown as ViewConstructor])
);
