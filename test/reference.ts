// A scalar implementation of the operations that expressions have, which the
// tests take as the reference: JS's own operations on numbers.
import type { DType } from 'portable-simd';

/** The operations of `Expr`, which `ScalarExpr` has too */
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

/**
 * One element's value under an expression's operations. For `f32`, each
 * result is rounded by `Math.fround`, as the library rounds intermediates.
 */
export class ScalarExpr implements Arith<ScalarExpr> {
    readonly value: number;
    readonly #dtype: DType;

    constructor(value: number, dtype: DType) {
        this.#dtype = dtype;
        this.value = round(value, dtype);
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
        return typeof other === 'number'
            ? round(other, this.#dtype)
            : other.value;
    }

    #with(value: number): ScalarExpr {
        return new ScalarExpr(value, this.#dtype);
    }
}

/**
 * Evaluates `build` for each element of `inputs`, which have one length, as
 * the reference for a compiled expression
 */
export function evaluate(
    dtype: DType,
    inputs: Array<ArrayLike<number>>,
    build: (values: ScalarExpr[]) => ScalarExpr
): number[] {
    const length = inputs[0]?.length ?? 0;
    const results = new Array<number>(length);
    for (let i = 0; i < length; i++) {
        const values = inputs.map(input => new ScalarExpr(input[i], dtype));
        results[i] = build(values).value;
    }
    return results;
}

function round(value: number, dtype: DType): number {
    return dtype === 'f32' ? Math.fround(value) : value;
}
