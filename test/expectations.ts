// Assertions for arrays of numbers, compared as `toBe` compares numbers.
import { expect } from 'hypotes';

/**
 * Expects the same elements, compared with Object.is, which tells −0 from 0
 * and takes every NaN for every other. `toStrictEqual` doesn't tell −0 from
 * 0, and an assertion for each element would be slow for long arrays, so this
 * finds the first that differs.
 */
export function expectSameElements(
    actual: ArrayLike<number>,
    expected: ArrayLike<number>
): void {
    expect(actual).toHaveLength(expected.length);

    let first = -1;
    for (let i = 0; i < expected.length && first === -1; i++) {
        if (!Object.is(actual[i], expected[i])) {
            first = i;
        }
    }

    const mismatch =
        first === -1
            ? null
            : {
                  index: first,
                  actual: actual[first],
                  expected: expected[first]
              };
    expect(mismatch).toBeNull();
}
