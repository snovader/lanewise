// VM opcodes and status codes, mirroring crates/core/src/vm.rs.

export const VM_VERSION = 1;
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
    Dot: 13
} as const;

export type Opcode = (typeof Opcode)[keyof typeof Opcode];

export const OPCODE_NAMES: readonly string[] = Object.keys(Opcode).map(name =>
    name.toLowerCase()
);

const STATUS_MESSAGES: Record<number, string> = {
    1: 'unsupported program version',
    2: 'truncated program',
    3: 'too many registers',
    4: 'too many accumulators',
    5: 'unknown opcode',
    6: 'register out of range',
    7: 'instruction writes a constant register',
    8: 'wrong number of arrays',
    9: 'accumulator buffer too small'
};

/** Throws for a non-zero status from the WASM module. */
export function checkStatus(status: number, what: string): void {
    if (status !== 0) {
        throw new Error(
            `${what}: ${STATUS_MESSAGES[status] ?? `status ${status}`}`
        );
    }
}
