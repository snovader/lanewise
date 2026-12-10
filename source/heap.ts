// The WASM instance and its linear memory.

// The module that `yarn build` writes, beside the bundle: the same file from
// `source/heap.ts`, in this repository, and from the published `dist/index.js`.
// A source phase import gives the compiled module, which every instance shares.
// The runtime finds and loads it, or the bundler of an application does.
// oxlint-disable-next-line import/no-relative-parent-imports -- dist/ is where the build writes the module, for the source and the bundle alike
import source defaultModule from '../dist/lanewise.wasm';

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

/**
 * Where to load the WASM module from: bytes, a compiled module, a URL, or a
 * string that is an absolute URL or a file path.
 */
export type WasmSource = BufferSource | WebAssembly.Module | URL | string;

/** Arrays and buffers are aligned for v128 loads. */
export const ALIGN = 16;

/** The largest `usize` on wasm32: JS passes `alloc` its size modulo 2^32. */
const MAX_ALLOC_BYTES = 2 ** 32 - 1;

export async function instantiate(
    source: WasmSource = defaultModule
): Promise<Exports> {
    const module =
        source instanceof WebAssembly.Module
            ? source
            : await WebAssembly.compile(await readBytes(source));
    const instance = await WebAssembly.instantiate(module, {});
    return instance.exports as unknown as Exports;
}

async function readBytes(
    source: BufferSource | URL | string
): Promise<BufferSource> {
    if (!(source instanceof URL) && typeof source !== 'string') {
        return source;
    }
    const url = await urlOf(source);
    if (url.protocol === 'file:') {
        const { readFile } = await import('node:fs/promises');
        return new Uint8Array(await readFile(url));
    }
    const response = await fetch(url);
    if (!response.ok) {
        throw new Error(`failed to fetch ${url}: ${response.status}`);
    }
    return response.arrayBuffer();
}

/**
 * A string is an absolute URL, or else a file path, which Node resolves
 * against the working directory. A Windows path such as `C:\x.wasm` parses
 * as a URL whose scheme is its drive letter, so a one-letter scheme is a path.
 */
async function urlOf(source: URL | string): Promise<URL> {
    if (source instanceof URL) {
        return source;
    }
    if (URL.canParse(source) && !/^[a-z]:/i.test(source)) {
        return new URL(source);
    }
    const { pathToFileURL } = await import('node:url');
    return pathToFileURL(source);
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

function cannotAllocate(bytes: number): never {
    throw new RangeError(`cannot allocate ${bytes} bytes in WASM memory`);
}
