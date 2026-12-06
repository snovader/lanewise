// fast-check arbitraries of expressions and of the arrays that they run on.
import { fc } from 'hypotes/fast-check';
import type { DType } from 'portable-simd';
import { WIDE_LIMITS } from './instance.ts';
import type { Arith } from './reference.ts';

type UnaryOp = 'neg' | 'abs' | 'sqrt';
type BinaryOp = 'add' | 'sub' | 'mul' | 'div' | 'min' | 'max';
type TernaryOp = 'mulAdd' | 'mulSub';

/**
 * An expression tree. Every node is part of the result. A binary node whose
 * `y` is `'x'` takes its left operand twice, as `x.mul(x)`, so a value has
 * two uses; structurally equal subtrees are one value too, as
 * `a.mul(b).add(a.mul(b))` computes its product once.
 */
type Tree =
    | { kind: 'input'; index: number }
    | { kind: 'constant'; value: number }
    | { kind: 'unary'; op: UnaryOp; x: Tree }
    | { kind: 'binary'; op: BinaryOp; x: Tree; y: Tree | 'x' }
    | { kind: 'ternary'; op: TernaryOp; x: Tree; y: Tree; z: Tree };

/** An expression over `inputs` input arrays */
export interface Recipe {
    inputs: number;
    tree: Tree;
}

export interface ExpressionCase {
    recipe: Recipe;
    /** One array of elements for each input, of one length */
    arrays: number[][];
}

/**
 * Elements of every kind that the operations treat apart: fast-check's
 * doubles favor −0, NaN, infinities and the extremes, and the small range
 * gives finite results that differ in their last bits.
 */
export const element = fc.oneof(
    fc.double(),
    fc.double({ min: -4, max: 4, noNaN: true })
);

const constant = fc.oneof(
    fc.constantFrom(0, -0, 0.5, 2, 0.1, Number.NaN, Number.POSITIVE_INFINITY),
    fc.double()
);

// Products, sums and differences are weighted, as the compiler fuses them
const binaryOp = fc.oneof(
    { arbitrary: fc.constantFrom<BinaryOp>('add', 'sub', 'mul'), weight: 3 },
    { arbitrary: fc.constantFrom<BinaryOp>('div', 'min', 'max'), weight: 1 }
);

// Constants are operands only: an expression's left operand is an expression,
// as a method's receiver is, so the result is never a constant
const { expr } = fc.letrec<{ expr: Tree; operand: Tree }>(tie => ({
    expr: fc.oneof(
        { maxDepth: 6, depthSize: 'large', depthIdentifier: 'tree' },
        fc.record({
            kind: fc.constant('input' as const),
            index: fc.nat({ max: 2 })
        }),
        {
            arbitrary: fc.record({
                kind: fc.constant('unary' as const),
                op: fc.constantFrom<UnaryOp>('neg', 'abs', 'sqrt'),
                x: tie('expr')
            }),
            weight: 1
        },
        {
            arbitrary: fc.record({
                kind: fc.constant('binary' as const),
                op: binaryOp,
                x: tie('expr'),
                y: fc.oneof(
                    { arbitrary: tie('operand'), weight: 5 },
                    { arbitrary: fc.constant('x' as const), weight: 1 }
                )
            }),
            weight: 3
        },
        fc.record({
            kind: fc.constant('ternary' as const),
            op: fc.constantFrom<TernaryOp>('mulAdd', 'mulSub'),
            x: tie('expr'),
            y: tie('operand'),
            z: tie('operand')
        })
    ),
    operand: fc.oneof(
        { depthSize: 'large', depthIdentifier: 'tree' },
        { arbitrary: tie('expr'), weight: 4 },
        {
            arbitrary: fc.record({
                kind: fc.constant('constant' as const),
                value: constant
            }),
            weight: 1
        }
    )
}));

/**
 * At most 40 leaves, so that the constants and temporaries fit the VM's 64
 * registers
 */
const tree = expr.filter(t => leaves(t) <= 40);

/** Arrays of `count` inputs of up to `maxLength` elements, of one length */
export function inputArrays(
    count: number,
    maxLength: number
): fc.Arbitrary<number[][]> {
    return fc.nat({ max: maxLength }).chain(length =>
        fc.array(fc.array(element, { minLength: length, maxLength: length }), {
            minLength: count,
            maxLength: count
        })
    );
}

/** An expression over 1 to 3 inputs, and arrays of up to 300 elements */
export const expressionCase: fc.Arbitrary<ExpressionCase> = fc
    .integer({ min: 1, max: 3 })
    .chain(inputs =>
        fc.record({
            recipe: fc.record({ inputs: fc.constant(inputs), tree }),
            arrays: inputArrays(inputs, 300)
        })
    );

export const dtype = fc.constantFrom<DType>('f64', 'f32');

/**
 * Block sizes from 1 element, rounded up by the VM, to more than an array,
 * and the largest that `compile()` accepts
 */
export const block = fc.oneof(
    fc.constant(0),
    fc.integer({ min: 1, max: 400 }),
    fc.constant(2 ** 16)
);

export const wideLimit = fc.constantFrom(...WIDE_LIMITS);

/** Builds a recipe's expression from Exprs, or from ScalarExprs */
export function build<T extends Arith<T>>(recipe: Recipe, inputs: T[]): T {
    return buildTree(recipe.tree, inputs) as T;
}

function buildTree<T extends Arith<T>>(t: Tree, inputs: T[]): T | number {
    switch (t.kind) {
        case 'input':
            return inputs[t.index % inputs.length];
        case 'constant':
            return t.value;
        case 'unary':
            return receiver(t.x, inputs)[t.op]();
        case 'binary': {
            const x = receiver(t.x, inputs);
            return x[t.op](t.y === 'x' ? x : buildTree(t.y, inputs));
        }
        case 'ternary':
            return receiver(t.x, inputs)[t.op](
                buildTree(t.y, inputs),
                buildTree(t.z, inputs)
            );
    }
}

/** A left operand, which the arbitrary never makes a constant */
function receiver<T extends Arith<T>>(t: Tree, inputs: T[]): T {
    return buildTree(t, inputs) as T;
}

function leaves(t: Tree): number {
    switch (t.kind) {
        case 'input':
        case 'constant':
            return 1;
        case 'unary':
            return leaves(t.x);
        case 'binary':
            return leaves(t.x) + (t.y === 'x' ? 0 : leaves(t.y));
        case 'ternary':
            return leaves(t.x) + leaves(t.y) + leaves(t.z);
    }
}
