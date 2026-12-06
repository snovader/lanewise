// fast-check arbitraries of expressions and of the arrays that they run on.
import { fc } from 'hypotes/fast-check';
import type { DType } from 'lanewise';
import { WIDE_LIMITS } from './instance.ts';
import type { Arith } from './reference.ts';

type UnaryOp = 'neg' | 'abs' | 'sqrt' | 'not';
type BinaryOp =
    | 'add'
    | 'sub'
    | 'mul'
    | 'div'
    | 'min'
    | 'max'
    | 'and'
    | 'or'
    | 'xor';
type TernaryOp = 'mulAdd' | 'mulSub';
type ShiftOp = 'shl' | 'shr' | 'shru';

/** The operations of one family of element types */
export interface Operations {
    unary: UnaryOp[];
    binary: BinaryOp[];
    ternary: TernaryOp[];
    shift: ShiftOp[];
}

const FLOAT_OPERATIONS: Operations = {
    unary: ['neg', 'abs', 'sqrt'],
    binary: ['add', 'sub', 'mul', 'div', 'min', 'max'],
    ternary: ['mulAdd', 'mulSub'],
    shift: []
};

const INTEGER_OPERATIONS: Operations = {
    unary: ['neg', 'abs', 'not'],
    binary: ['add', 'sub', 'mul', 'min', 'max', 'and', 'or', 'xor'],
    ternary: ['mulAdd', 'mulSub'],
    shift: ['shl', 'shr', 'shru']
};

export function operationsOf(type: DType): Operations {
    return type === 'i32' ? INTEGER_OPERATIONS : FLOAT_OPERATIONS;
}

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
    | { kind: 'ternary'; op: TernaryOp; x: Tree; y: Tree; z: Tree }
    | { kind: 'shift'; op: ShiftOp; x: Tree; count: number };

/** An expression over `inputs` input arrays */
export interface Recipe {
    inputs: number;
    tree: Tree;
}

export interface ExpressionCase {
    dtype: DType;
    recipe: Recipe;
    /** One array of elements for each input, of one length */
    arrays: number[][];
}

/**
 * Elements of every kind that the float operations treat apart: fast-check's
 * doubles favor −0, NaN, infinities and the extremes, and the small range
 * gives finite results that differ in their last bits.
 */
const floatElement = fc.oneof(
    fc.double(),
    fc.double({ min: -4, max: 4, noNaN: true })
);

/**
 * int32 values: the extremes, where operations wrap, values whose products
 * overflow, and small ones, whose products don't.
 */
const integerElement = fc.oneof(
    fc.constantFrom(-(2 ** 31), 2 ** 31 - 1, -(2 ** 31) + 1, -1, 0, 1),
    fc.integer(),
    fc.integer({ min: -1000, max: 1000 })
);

export function elementOf(type: DType): fc.Arbitrary<number> {
    return type === 'i32' ? integerElement : floatElement;
}

/**
 * The constants of one family: those that every operation but `min` and
 * `max` takes, and those that `min` and `max` take
 */
interface Constants {
    wrapped: fc.Arbitrary<number>;
    compared: fc.Arbitrary<number>;
}

const floatConstant = fc.oneof(
    fc.constantFrom(0, -0, 0.5, 2, 0.1, Number.NaN, Number.POSITIVE_INFINITY),
    fc.double()
);

const FLOAT_CONSTANTS: Constants = {
    wrapped: floatConstant,
    compared: floatConstant
};

/**
 * `i32` constants: integers from −2^31 to 2^32 − 1, which wrap, as a mask
 * such as 0xff000000 does, but only int32 values for `min` and `max`, which
 * compare a constant before it wraps
 */
const INTEGER_CONSTANTS: Constants = {
    wrapped: fc.oneof(
        fc.constantFrom(
            0,
            -0,
            1,
            -1,
            0xff,
            0xff000000,
            2 ** 32 - 1,
            -(2 ** 31)
        ),
        fc.integer(),
        fc.integer({ min: 0, max: 2 ** 31 - 1 }).map(x => x + 2 ** 31)
    ),
    compared: fc.oneof(
        fc.constantFrom(0, -0, 1, -1, 0xff, -(2 ** 31), 2 ** 31 - 1),
        fc.integer()
    )
};

/**
 * Shift counts, which JS masks to 0–31: in range, out of range, and
 * fractions, which it truncates
 */
const shiftCount = fc.oneof(
    fc.nat({ max: 31 }),
    fc.integer({ min: -100, max: 100 }),
    fc.double({ min: -64, max: 64 })
);

const FUSED: BinaryOp[] = ['add', 'sub', 'mul'];
const COMPARISONS: BinaryOp[] = ['min', 'max'];

/**
 * Binary nodes of `ops`, whose right operand is `operand` or, in one case of
 * six, the left operand itself
 */
function binaryNode(
    ops: BinaryOp[],
    x: fc.Arbitrary<Tree>,
    operand: fc.Arbitrary<Tree>
): fc.Arbitrary<Tree> {
    return fc.record({
        kind: fc.constant('binary' as const),
        op: fc.constantFrom(...ops),
        x,
        y: fc.oneof(
            { arbitrary: operand, weight: 5 },
            { arbitrary: fc.constant('x' as const), weight: 1 }
        )
    });
}

/** Operands: mostly expressions, and constants of `constant` */
function operandOf(
    expr: fc.Arbitrary<Tree>,
    constant: fc.Arbitrary<number>
): fc.Arbitrary<Tree> {
    return fc.oneof(
        { depthSize: 'large', depthIdentifier: 'tree' },
        { arbitrary: expr, weight: 4 },
        {
            arbitrary: fc.record({
                kind: fc.constant('constant' as const),
                value: constant
            }),
            weight: 1
        }
    );
}

/**
 * Trees of one family's operations. Constants are operands only: an
 * expression's left operand is an expression, as a method's receiver is, so
 * the result is never a constant.
 */
function treeOf(
    operations: Operations,
    constants: Constants
): fc.Arbitrary<Tree> {
    // Products, sums and differences are weighted, as the compiler fuses them
    const others = operations.binary.filter(
        op => !FUSED.includes(op) && !COMPARISONS.includes(op)
    );
    const shifts =
        operations.shift.length === 0
            ? []
            : [
                  (x: fc.Arbitrary<Tree>): fc.Arbitrary<Tree> =>
                      fc.record({
                          kind: fc.constant('shift' as const),
                          op: fc.constantFrom(...operations.shift),
                          x,
                          count: shiftCount
                      })
              ];
    const { expr } = fc.letrec<{
        expr: Tree;
        operand: Tree;
        compared: Tree;
    }>(tie => ({
        expr: fc.oneof(
            { maxDepth: 6, depthSize: 'large', depthIdentifier: 'tree' },
            fc.record({
                kind: fc.constant('input' as const),
                index: fc.nat({ max: 2 })
            }),
            {
                arbitrary: fc.record({
                    kind: fc.constant('unary' as const),
                    op: fc.constantFrom(...operations.unary),
                    x: tie('expr')
                }),
                weight: 1
            },
            {
                arbitrary: binaryNode(FUSED, tie('expr'), tie('operand')),
                weight: 3
            },
            {
                arbitrary: fc.oneof(
                    binaryNode(others, tie('expr'), tie('operand')),
                    binaryNode(COMPARISONS, tie('expr'), tie('compared'))
                ),
                weight: 1
            },
            fc.record({
                kind: fc.constant('ternary' as const),
                op: fc.constantFrom(...operations.ternary),
                x: tie('expr'),
                y: tie('operand'),
                z: tie('operand')
            }),
            ...shifts.map(shift => shift(tie('expr')))
        ),
        operand: operandOf(tie('expr'), constants.wrapped),
        compared: operandOf(tie('expr'), constants.compared)
    }));
    // At most 40 leaves, so that the constants and temporaries fit the VM's
    // 64 registers
    return expr.filter(t => leaves(t) <= 40);
}

const FLOAT_TREE = treeOf(FLOAT_OPERATIONS, FLOAT_CONSTANTS);
const INTEGER_TREE = treeOf(INTEGER_OPERATIONS, INTEGER_CONSTANTS);

/**
 * Arrays of `count` inputs of up to `maxLength` elements of `type`, of one
 * length
 */
export function inputArrays(
    count: number,
    maxLength: number,
    type: DType
): fc.Arbitrary<number[][]> {
    const element = elementOf(type);
    return fc.nat({ max: maxLength }).chain(length =>
        fc.array(fc.array(element, { minLength: length, maxLength: length }), {
            minLength: count,
            maxLength: count
        })
    );
}

export const dtype = fc.constantFrom<DType>('f64', 'f32', 'i32');

export const floatType = fc.constantFrom<DType>('f64', 'f32');

/**
 * An element type, an expression of its operations over 1 to 6 inputs, and
 * arrays of up to 300 elements. A program's `run` reads up to 4 inputs one
 * by one, and more in a loop.
 */
export const expressionCase: fc.Arbitrary<ExpressionCase> = fc
    .tuple(dtype, fc.integer({ min: 1, max: 6 }))
    .chain(([type, inputs]) =>
        fc.record({
            dtype: fc.constant(type),
            recipe: fc.record({
                inputs: fc.constant(inputs),
                tree: type === 'i32' ? INTEGER_TREE : FLOAT_TREE
            }),
            arrays: inputArrays(inputs, 300, type)
        })
    );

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
        case 'shift':
            return receiver(t.x, inputs)[t.op](t.count);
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
        case 'shift':
            return leaves(t.x);
        case 'binary':
            return leaves(t.x) + (t.y === 'x' ? 0 : leaves(t.y));
        case 'ternary':
            return leaves(t.x) + leaves(t.y) + leaves(t.z);
    }
}
