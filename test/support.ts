// Test data, a scalar reference implementation of the Expr API, and random
// expressions that run on both.

import type { DType } from '../src/index.ts';

export const SPECIAL = [
    0,
    -0,
    1,
    -1,
    1.5,
    -2.25,
    Number.NaN,
    Infinity,
    -Infinity,
    5e-324,
    1e308,
    -1e-310,
    3,
    0.1
];

export function xorshift(seed: number): () => number {
    let s = seed >>> 0 || 1;
    return () => {
        s ^= s << 13;
        s ^= s >>> 17;
        s ^= s << 5;
        return (s >>> 0) / 2 ** 32;
    };
}

/** Mostly finite values in (-4, 4), with a special value every fifth. */
export function testData(length: number, seed: number): number[] {
    const rand = xorshift(seed);
    return Array.from({ length }, (_, i) =>
        i % 5 === 0
            ? SPECIAL[Math.floor(rand() * SPECIAL.length)]
            : (rand() - 0.5) * 8 + rand() * 2 ** -30
    );
}

/** The methods random expressions use, shared by Expr and ScalarExpr. */
export interface Arith<T> {
    add(other: T | number): T;
    sub(other: T | number): T;
    mul(other: T | number): T;
    div(other: T | number): T;
    min(other: T | number): T;
    max(other: T | number): T;
    neg(): T;
    abs(): T;
    sqrt(): T;
    mulAdd(b: T | number, c: T | number): T;
    mulSub(b: T | number, c: T | number): T;
}

/** Expr's semantics on one number per input: the reference. */
export class ScalarExpr implements Arith<ScalarExpr> {
    readonly value: number;
    readonly #round: (x: number) => number;

    constructor(value: number, dtype: DType) {
        this.#round = dtype === 'f32' ? Math.fround : (x: number) => x;
        this.value = this.#round(value);
    }

    add(other: ScalarExpr | number): ScalarExpr {
        return this.#with(this.value + this.#of(other));
    }

    sub(other: ScalarExpr | number): ScalarExpr {
        return this.#with(this.value - this.#of(other));
    }

    mul(other: ScalarExpr | number): ScalarExpr {
        return this.#with(this.value * this.#of(other));
    }

    div(other: ScalarExpr | number): ScalarExpr {
        return this.#with(this.value / this.#of(other));
    }

    min(other: ScalarExpr | number): ScalarExpr {
        return this.#with(Math.min(this.value, this.#of(other)));
    }

    max(other: ScalarExpr | number): ScalarExpr {
        return this.#with(Math.max(this.value, this.#of(other)));
    }

    neg(): ScalarExpr {
        return this.#with(-this.value);
    }

    abs(): ScalarExpr {
        return this.#with(Math.abs(this.value));
    }

    sqrt(): ScalarExpr {
        return this.#with(Math.sqrt(this.value));
    }

    mulAdd(b: ScalarExpr | number, c: ScalarExpr | number): ScalarExpr {
        return this.mul(b).add(c);
    }

    mulSub(b: ScalarExpr | number, c: ScalarExpr | number): ScalarExpr {
        return this.mul(b).sub(c);
    }

    #of(other: ScalarExpr | number): number {
        return typeof other === 'number' ? this.#round(other) : other.value;
    }

    #with(value: number): ScalarExpr {
        return new ScalarExpr(
            value,
            this.#round === Math.fround ? 'f32' : 'f64'
        );
    }
}

type Recipe = <T extends Arith<T>>(inputs: T[]) => T;

const CONSTANTS = [0, -0, 0.5, 2, -3.75, 1e-3, Number.NaN, Infinity];

/**
 * A random expression as a recipe over any number of inputs, so that the
 * same expression can be built from Exprs and from ScalarExprs. Subexpressions
 * are reused, so products feeding adds sometimes have a second use.
 */
export function randomRecipe(seed: number, size: number): Recipe {
    const rand = xorshift(seed);
    const choices: number[] = Array.from({ length: size * 4 }, () => rand());
    return <T extends Arith<T>>(inputs: T[]): T => {
        let k = 0;
        const next = (): number => choices[k++ % choices.length];
        const pool: T[] = [...inputs];
        const pick = (): T => pool[Math.floor(next() * pool.length)];
        const operand = (): T | number =>
            next() < 0.2
                ? CONSTANTS[Math.floor(next() * CONSTANTS.length)]
                : pick();
        for (let i = 0; i < size; i++) {
            const x = pick();
            const choice = Math.floor(next() * 11);
            const ops: Array<() => T> = [
                () => x.add(operand()),
                () => x.sub(operand()),
                () => x.mul(operand()),
                () => x.div(operand()),
                () => x.min(operand()),
                () => x.max(operand()),
                () => x.neg(),
                () => x.abs(),
                () => x.sqrt(),
                () => x.mulAdd(operand(), operand()),
                () => x.mulSub(operand(), operand())
            ];
            pool.push(ops[choice]());
        }
        return pool[pool.length - 1];
    };
}

/** Object.is, except that every NaN equals every NaN. */
export function sameNumber(x: number, y: number): boolean {
    return Object.is(x, y) || (Number.isNaN(x) && Number.isNaN(y));
}

export function firstMismatch(
    actual: ArrayLike<number>,
    expected: ArrayLike<number>
): string | null {
    if (actual.length !== expected.length) {
        return `length ${actual.length} != ${expected.length}`;
    }
    for (let i = 0; i < actual.length; i++) {
        if (!sameNumber(actual[i], expected[i])) {
            return `element ${i}: ${actual[i]} != ${expected[i]}`;
        }
    }
    return null;
}
