// Expression graphs built by `PortableSimd.compile` callbacks.

import type { DType } from './array.ts';
import { checkOperation } from './opcodes.ts';

export type UnaryOp = 'neg' | 'abs' | 'sqrt' | 'not';
export type BinaryOp =
    | 'add'
    | 'sub'
    | 'mul'
    | 'div'
    | 'min'
    | 'max'
    | 'and'
    | 'or'
    | 'xor';
export type ShiftOp = 'shl' | 'shr' | 'shru';

export type Node =
    | { kind: 'input'; id: number; index: number }
    | { kind: 'const'; id: number; value: number }
    | {
          kind: 'op';
          id: number;
          op: UnaryOp | BinaryOp;
          args: Node[];
      }
    | {
          kind: 'op';
          id: number;
          op: ShiftOp;
          args: [Node];
          /** From 0 to 31 */
          count: number;
      };

export type OpNode = Extract<Node, { kind: 'op' }>;

/**
 * An operand: an expression or a number, rounded to a float element type or,
 * for `i32`, an integer from −2^31 to 2^32 − 1, wrapped as `| 0` wraps it. An
 * `i32` constant of `min` or `max` must be from −2^31 to 2^31 − 1, since JS
 * compares it before it wraps.
 */
export type Operand = Expr | number;

/**
 * A hash-consed expression DAG: structurally equal subexpressions are one
 * node, so `a.mul(b)` written twice is computed once. Constants are converted
 * to the element type.
 */
export class Graph {
    readonly dtype: DType;
    readonly #nodes = new Map<string, Node>();
    readonly #convert: (x: number) => number;

    constructor(dtype: DType) {
        this.dtype = dtype;
        this.#convert = CONVERSIONS[dtype];
    }

    input(index: number): Expr {
        return new Expr(
            this,
            this.#intern(`i${index}`, id => ({ kind: 'input', id, index }))
        );
    }

    constant(value: number): Expr {
        return new Expr(this, this.#constantNode(value));
    }

    /**
     * Applies `op` to `receiver` and `operands`. Throws a TypeError for an
     * operation that the element type doesn't have, before converting the
     * operands, and a RangeError for a constant that `op` can't take.
     */
    apply(
        op: UnaryOp | BinaryOp,
        receiver: Node,
        ...operands: Operand[]
    ): Expr {
        checkOperation(op, this.dtype);
        if (this.dtype === 'i32' && (op === 'min' || op === 'max')) {
            for (const operand of operands) {
                checkComparedInt32(op, operand);
            }
        }
        const args = [
            receiver,
            ...operands.map(operand => this.nodeOf(operand))
        ];
        return new Expr(this, this.#opNode(op, args));
    }

    /** Shifts by `count`, masked to 0–31 as JS masks it. */
    shift(op: ShiftOp, arg: Node, count: number): Expr {
        checkOperation(op, this.dtype);
        const masked = count & 31;
        const key = `${op}(${arg.id};${masked})`;
        return new Expr(
            this,
            this.#intern(key, id => ({
                kind: 'op',
                id,
                op,
                args: [arg],
                count: masked
            }))
        );
    }

    nodeOf(operand: Operand): Node {
        if (typeof operand === 'number') {
            return this.#constantNode(operand);
        }
        if (operand.graph !== this) {
            throw new Error(
                'cannot mix expressions from different compile() calls'
            );
        }
        return operand.node;
    }

    #constantNode(value: number): Node {
        const converted = this.#convert(value);
        return this.#intern(`c${constantKey(converted)}`, id => ({
            kind: 'const',
            id,
            value: converted
        }));
    }

    #opNode(op: UnaryOp | BinaryOp, args: Node[]): Node {
        const key = `${op}(${args.map(arg => arg.id).join(',')})`;
        return this.#intern(key, id => ({ kind: 'op', id, op, args }));
    }

    #intern(key: string, make: (id: number) => Node): Node {
        let node = this.#nodes.get(key);
        if (node === undefined) {
            node = make(this.#nodes.size);
            this.#nodes.set(key, node);
        }
        return node;
    }
}

/**
 * An element-wise array expression. Methods return new expressions; every
 * operation gives what the same JS operation gives on numbers of the element
 * type: for `f32`, as if each result went through `Math.fround`, and for
 * `i32`, as if through `| 0`, with `Math.imul` for products. `div` and `sqrt`
 * are for floats only, and the bitwise operations and shifts for `i32` only:
 * the others throw a TypeError.
 */
export class Expr {
    readonly graph: Graph;
    readonly node: Node;

    constructor(graph: Graph, node: Node) {
        this.graph = graph;
        this.node = node;
    }

    add(other: Operand): Expr {
        return this.#binary('add', other);
    }

    sub(other: Operand): Expr {
        return this.#binary('sub', other);
    }

    mul(other: Operand): Expr {
        return this.#binary('mul', other);
    }

    div(other: Operand): Expr {
        return this.#binary('div', other);
    }

    /** `Math.min`: NaN if either is NaN, and −0 is less than +0. */
    min(other: Operand): Expr {
        return this.#binary('min', other);
    }

    /** `Math.max`: NaN if either is NaN, and +0 is greater than −0. */
    max(other: Operand): Expr {
        return this.#binary('max', other);
    }

    neg(): Expr {
        return this.graph.apply('neg', this.node);
    }

    abs(): Expr {
        return this.graph.apply('abs', this.node);
    }

    sqrt(): Expr {
        return this.graph.apply('sqrt', this.node);
    }

    /** `this & other`, for `i32`. */
    and(other: Operand): Expr {
        return this.#binary('and', other);
    }

    /** `this | other`, for `i32`. */
    or(other: Operand): Expr {
        return this.#binary('or', other);
    }

    /** `this ^ other`, for `i32`. */
    xor(other: Operand): Expr {
        return this.#binary('xor', other);
    }

    /** `~this`, for `i32`. */
    not(): Expr {
        return this.graph.apply('not', this.node);
    }

    /** `this << count`, for `i32`: the count is masked to 0–31, as JS masks it. */
    shl(count: number): Expr {
        return this.graph.shift('shl', this.node, count);
    }

    /** `this >> count`, for `i32`, which copies the sign bit. */
    shr(count: number): Expr {
        return this.graph.shift('shr', this.node, count);
    }

    /** `(this >>> count) | 0`, for `i32`, which shifts in zeros. */
    shru(count: number): Expr {
        return this.graph.shift('shru', this.node, count);
    }

    /**
     * `this * b + c`, rounded twice like the JS expression (no FMA); for
     * `i32`, `(Math.imul(this, b) + c) | 0`.
     */
    mulAdd(b: Operand, c: Operand): Expr {
        return this.mul(b).add(c);
    }

    /**
     * `this * b - c`, rounded twice like the JS expression (no FMA); for
     * `i32`, `(Math.imul(this, b) - c) | 0`.
     */
    mulSub(b: Operand, c: Operand): Expr {
        return this.mul(b).sub(c);
    }

    /**
     * The sum of all elements. Partial sums are accumulated per vector lane,
     * so a float sum is deterministic for a given length but may differ from
     * a sequential JS loop in the last bits. An `i32` sum wraps, as
     * `s = (s + x) | 0` does, and equals the sequential loop's.
     */
    sum(): Reduction {
        return new Reduction(this.graph, this.node);
    }

    #binary(op: BinaryOp, other: Operand): Expr {
        return this.graph.apply(op, this.node, other);
    }
}

/** The sum of an expression over all elements: a scalar result. */
export class Reduction {
    readonly graph: Graph;
    readonly node: Node;

    constructor(graph: Graph, node: Node) {
        this.graph = graph;
        this.node = node;
    }
}

/** How each element type converts a constant. */
const CONVERSIONS: Record<DType, (x: number) => number> = {
    f64: x => x,
    f32: Math.fround,
    i32: toInt32Constant
};

/**
 * An integer from −2^31 to 2^32 − 1, wrapped to an int32 as `| 0` wraps it,
 * so that an unsigned mask such as `0xff000000` is an `i32` constant too.
 * Wrapping first gives what JS gives for every operation but `min` and `max`,
 * which `checkComparedInt32` checks before the constant node is shared.
 */
function toInt32Constant(value: number): number {
    if (!Number.isInteger(value) || value < -(2 ** 31) || value >= 2 ** 32) {
        throw new RangeError(
            `an i32 constant must be an integer from -2^31 to 2^32 - 1, not ${value}`
        );
    }
    return value | 0;
}

/**
 * Checks that a constant of an `i32` `min` or `max` is an int32. JS compares
 * the number before `| 0` wraps the result, so `Math.max(x, 0x80000000) | 0`
 * is −2^31 for every int32 `x`, while wrapping the constant first would give
 * `max(x, −2^31)`, which is `x`.
 */
function checkComparedInt32(op: 'min' | 'max', operand: Operand): void {
    if (
        typeof operand === 'number' &&
        !(
            Number.isInteger(operand) &&
            operand >= -(2 ** 31) &&
            operand < 2 ** 31
        )
    ) {
        throw new RangeError(
            `an i32 constant of ${op} must be an integer from -2^31 to 2^31 - 1, not ${operand}`
        );
    }
}

/** A map key that tells −0 from +0 and treats every NaN alike. */
function constantKey(value: number): string {
    return Object.is(value, -0) ? '-0' : String(value);
}
