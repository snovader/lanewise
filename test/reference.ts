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
    and(other: T | number): T;
    or(other: T | number): T;
    xor(other: T | number): T;
    not(): T;
    shl(count: number): T;
    shr(count: number): T;
    shru(count: number): T;
}

/**
 * One element's value under an expression's operations. For `f32`, each
 * result is rounded by `Math.fround`, as the library rounds intermediates.
 * For `i32`, each result is wrapped by `| 0`, and products are `Math.imul`'s,
 * which `| 0` can't wrap from a product that a double rounded.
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
        return this.#with(
            this.#dtype === 'i32'
                ? Math.imul(this.value, this.#of(other))
                : this.value * this.#of(other)
        );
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

    and(other: ScalarExpr | number): ScalarExpr {
        return this.#with(this.value & this.#of(other));
    }

    or(other: ScalarExpr | number): ScalarExpr {
        return this.#with(this.value | this.#of(other));
    }

    xor(other: ScalarExpr | number): ScalarExpr {
        return this.#with(this.value ^ this.#of(other));
    }

    not(): ScalarExpr {
        return this.#with(~this.value);
    }

    // The counts are JS's, which masks them to 0–31 itself

    shl(count: number): ScalarExpr {
        return this.#with(this.value << count);
    }

    shr(count: number): ScalarExpr {
        return this.#with(this.value >> count);
    }

    shru(count: number): ScalarExpr {
        return this.#with(this.value >>> count);
    }

    /**
     * A number operand as JS's own operation takes it: rounded for `f32`, as
     * the library rounds constants, but an `i32` constant unwrapped, so that
     * `max(0x80000000)` is `Math.max(x, 0x80000000) | 0`
     */
    #of(other: ScalarExpr | number): number {
        if (typeof other !== 'number') {
            return other.value;
        }
        return this.#dtype === 'i32' ? other : round(other, this.#dtype);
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

/**
 * Rounds to `f32`, or wraps to `i32`. A sum or difference of two int32 values
 * is exact in a double, so `| 0` wraps it as the library does.
 */
function round(value: number, dtype: DType): number {
    switch (dtype) {
        case 'f64':
            return value;
        case 'f32':
            return Math.fround(value);
        case 'i32':
            return value | 0;
    }
}
