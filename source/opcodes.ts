// VM opcodes and status codes, mirroring crates/core/src/vm.rs.

import type { DType } from './array.ts';

export const VM_VERSION = 2;
export const MAX_REGISTERS = 64;
/** The largest block a program may ask for, in elements; the VM clamps to it. */
export const MAX_BLOCK = 2 ** 16;

export const Opcode = {
    Mov: 0,
    Neg: 1,
    Abs: 2,
    Sqrt: 3,
    Add: 4,
    Sub: 5,
    Mul: 6,
    Div: 7,
    Min: 8,
    Max: 9,
    MulAdd: 10,
    MulSub: 11,
    Sum: 12,
    Dot: 13,
    And: 14,
    Or: 15,
    Xor: 16,
    Not: 17,
    Shl: 18,
    Shr: 19,
    Shru: 20
} as const;

export type Opcode = (typeof Opcode)[keyof typeof Opcode];

export const OPCODE_NAMES: readonly string[] = Object.keys(Opcode).map(name =>
    name.toLowerCase()
);

/** The element types, as a program's header names them. */
export const ELEMENT_TYPES: Readonly<Record<DType, number>> = {
    f64: 0,
    f32: 1,
    i32: 2
};

// Operations of one family of element types, by the names of their methods,
// which are their opcodes' names. vm_compile checks the same.
const FLOAT_ONLY = new Set<string>(['div', 'sqrt']);
const INTEGER_ONLY = new Set<string>([
    'and',
    'or',
    'xor',
    'not',
    'shl',
    'shr',
    'shru'
]);

/** Throws a TypeError for an operation that `dtype` doesn't have. */
export function checkOperation(name: string, dtype: DType): void {
    if (dtype === 'i32' ? FLOAT_ONLY.has(name) : INTEGER_ONLY.has(name)) {
        const family = dtype === 'i32' ? 'a float' : 'an integer';
        throw new TypeError(
            `${name} needs ${family} element type, not ${dtype}`
        );
    }
}

const STATUS_MESSAGES: Record<number, string> = {
    1: 'unsupported program version',
    2: 'truncated program',
    3: 'too many registers',
    4: 'too many accumulators',
    5: 'unknown opcode',
    6: 'register out of range',
    7: 'instruction writes a constant register',
    8: 'wrong number of arrays',
    9: 'accumulator buffer too small',
    10: 'unsupported element type',
    11: 'opcode not defined for the element type',
    12: 'constant not exact in the element type',
    13: 'shift count out of range',
    14: 'arrays of another element type'
};

/** Throws for a non-zero status from the WASM module. */
export function checkStatus(status: number, what: string): void {
    if (status !== 0) {
        throw new Error(
            `${what}: ${STATUS_MESSAGES[status] ?? `status ${status}`}`
        );
    }
}
