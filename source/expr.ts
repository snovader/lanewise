// Expression graphs built by `PortableSimd.compile` callbacks.

import type { DType } from './array.ts';

export type UnaryOp = 'neg' | 'abs' | 'sqrt';
export type BinaryOp = 'add' | 'sub' | 'mul' | 'div' | 'min' | 'max';

export type Node =
    | { kind: 'input'; id: number; index: number }
    | { kind: 'const'; id: number; value: number }
    | {
          kind: 'op';
          id: number;
          op: UnaryOp | BinaryOp;
          args: Node[];
      };

export type OpNode = Extract<Node, { kind: 'op' }>;

/** An operand: an expression or a number, rounded to the element type. */
export type Operand = Expr | number;

/**
 * A hash-consed expression DAG: structurally equal subexpressions are one
 * node, so `a.mul(b)` written twice is computed once. Constants are rounded
 * to the element type.
 */
export class Graph {
    readonly dtype: DType;
    readonly #nodes = new Map<string, Node>();
    readonly #round: (x: number) => number;

    constructor(dtype: DType) {
        this.dtype = dtype;
        this.#round = dtype === 'f32' ? Math.fround : x => x;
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

    apply(op: UnaryOp | BinaryOp, args: Node[]): Expr {
        return new Expr(this, this.#opNode(op, args));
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
        const rounded = this.#round(value);
        return this.#intern(`c${constantKey(rounded)}`, id => ({
            kind: 'const',
            id,
            value: rounded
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
 * operation rounds like the same JS operation on numbers of the element type
 * (for `f32`, as if each result went through `Math.fround`).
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
        return this.graph.apply('neg', [this.node]);
    }

    abs(): Expr {
        return this.graph.apply('abs', [this.node]);
    }

    sqrt(): Expr {
        return this.graph.apply('sqrt', [this.node]);
    }

    /** `this * b + c`, rounded twice like the JS expression (no FMA). */
    mulAdd(b: Operand, c: Operand): Expr {
        return this.mul(b).add(c);
    }

    /** `this * b - c`, rounded twice like the JS expression (no FMA). */
    mulSub(b: Operand, c: Operand): Expr {
        return this.mul(b).sub(c);
    }

    /**
     * The sum of all elements. Partial sums are accumulated per vector lane,
     * so the result is deterministic for a given length but may differ from
     * a sequential JS loop in the last bits.
     */
    sum(): Reduction {
        return new Reduction(this.graph, this.node);
    }

    #binary(op: BinaryOp, other: Operand): Expr {
        return this.graph.apply(op, [this.node, this.graph.nodeOf(other)]);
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

/** A map key that tells −0 from +0 and treats every NaN alike. */
function constantKey(value: number): string {
    return Object.is(value, -0) ? '-0' : String(value);
}
