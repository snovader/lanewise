// Times what a caller pays before the loops in WebAssembly win: loading an
// instance, creating and freeing arrays, compiling an expression, and a call
// at lengths from 1 to 128 elements, where a JS loop's whole work costs about
// as much as the call.
//
// Run: yarn bench:overhead, with benk's options after it, such as
// --filter 'elements$' for the calls alone.
import { readFile } from 'node:fs/promises';
import { bench, compiledCopy, inTurn, type Group } from 'benk';
import { Lanewise, type Expr, type SimdArray } from 'lanewise';
import { mulAddLoop, EXPRESSION_GROUPS } from './expression-groups.ts';
import {
    freeSets,
    inputSets,
    type InputSets,
    type Operands
} from './inputs.ts';

/** Lengths around where a call's cost equals a JS loop's work */
const CALL_LENGTHS = [1, 4, 8, 12, 16, 20, 24, 32, 48, 64, 100, 128];
const ARRAY_LENGTHS = [16, 1024, 65_536];
const ONE_SHOT_LENGTHS = [16, 64, 256, 1024, 1536, 2048, 3072, 4096, 65_536];
/** The multiplications and additions of the long expression that's compiled */
const POLYNOMIAL_DEGREE = 32;

const WASM = new URL('../dist/lanewise.wasm', import.meta.url);

type F64 = SimdArray<'f64'>;
type Run = (out: F64, a: F64, b: F64, c: F64) => void;
type Loop = (
    out: Float64Array,
    a: Float64Array,
    b: Float64Array,
    c: Float64Array
) => void;

const simd = await Lanewise.load();
/** The arrays and programs that the groups keep, freed after the run */
const kept = new DisposableStack();

/** Horner's rule on `x`, of `POLYNOMIAL_DEGREE` fused multiply-adds */
function polynomial(x: Expr): Expr {
    let result = x;
    for (let k = 0; k < POLYNOMIAL_DEGREE; k++) {
        result = result.mul(x).add(k + 0.5);
    }
    return result;
}

/** Loading an instance: from the file, from its bytes, and from a module */
async function loadGroup(): Promise<Group> {
    const bytes = new Uint8Array(await readFile(WASM));
    const module = await WebAssembly.compile(bytes);

    return {
        name: 'load an instance',
        variants: [
            {
                name: 'from the file',
                async: true,
                run: () => Lanewise.load()
            },
            {
                name: 'from bytes',
                async: true,
                run: () => Lanewise.load({ wasm: bytes })
            },
            {
                name: 'from a module',
                async: true,
                run: () => Lanewise.load({ wasm: module })
            }
        ]
    };
}

/** Compiling an expression and freeing its program */
function compileGroup(): Group {
    return {
        name: 'compile an expression, and free it',
        variants: [
            {
                name: 'a * b + c',
                run: () => {
                    simd.compile((a, b, c) => a.mul(b).add(c)).free();
                }
            },
            {
                name: 'sqrt(a*a + b*b)*c - 1',
                run: () => {
                    simd.compile((a, b, c) =>
                        a.mul(a).add(b.mul(b)).sqrt().mul(c).sub(1)
                    ).free();
                }
            },
            {
                name: 'sum(a * b)',
                run: () => {
                    simd.compile((a, b) => a.mul(b).sum()).free();
                }
            },
            {
                name: `degree ${POLYNOMIAL_DEGREE}`,
                run: () => {
                    simd.compile(polynomial).free();
                }
            }
        ]
    };
}

/** Creating an array of `length` elements, against a Float64Array */
function arrayGroup(length: number): Group {
    const values = new Float64Array(length).fill(1.5);
    const array = kept.use(simd.f64(length));

    return {
        name: `create an array of ${length} elements`,
        variants: [
            {
                name: 'new Float64Array',
                run: compiledCopy(typedArrayOf)(length)
            },
            {
                name: 'f64(), free()',
                run: compiledCopy(createAndFree)(simd, length)
            },
            {
                name: 'f64(), free() of the one before',
                run: compiledCopy(replaceOneBefore)(simd, length)
            },
            {
                name: 'Float64Array slice',
                run: compiledCopy(sliceOf)(values)
            },
            {
                name: 'from(), free()',
                run: compiledCopy(copyAndFree)(simd, values)
            },
            {
                name: 'view()',
                run: compiledCopy(viewOf)(array)
            }
        ]
    };
}

function typedArrayOf(length: number): () => Float64Array {
    return () => new Float64Array(length);
}

function sliceOf(values: Float64Array): () => Float64Array {
    return () => values.slice();
}

function createAndFree(simd: Lanewise, length: number): () => void {
    return () => {
        simd.f64(length).free();
    };
}

/**
 * Creates an array and frees the one that the call before created, so that
 * an array is always live: arrays that are freed together, as
 * `createAndFree()`'s, let their cohort take new ones in their slots, and
 * these make the instance open a cohort every 32 arrays at 16 elements,
 * every 2 at 1,024 and every one at 65,536, and unregister one as its last
 * array is freed.
 */
function replaceOneBefore(simd: Lanewise, length: number): () => void {
    let before = simd.f64(length);
    return () => {
        const array = simd.f64(length);
        before.free();
        before = array;
    };
}

function copyAndFree(simd: Lanewise, values: Float64Array): () => void {
    return () => {
        simd.from(values).free();
    };
}

function viewOf(array: SimdArray<'f64'>): () => Float64Array {
    return () => array.view();
}

/**
 * `a * b + c` from Float64Arrays to a new Float64Array, as a caller whose
 * data lives in JS pays for it: with arrays created for the call, and with
 * arrays that are kept and copied into
 */
function oneShotGroup(length: number): Group {
    const sets = keptSets(length);
    const program = kept.use(simd.compile((a, b, c) => a.mul(b).add(c)));
    const [arrays] = keptSets(length, 1).wasm;
    const run: Run = (out, a, b, c) => {
        program.run(out, a, b, c);
    };

    return {
        name: `a * b + c from and to Float64Arrays, ${length} elements`,
        variants: [
            {
                name: 'JS loop',
                run: compiledCopy(loopToNew)(
                    inTurn(sets.js),
                    compiledCopy(mulAddLoop)
                )
            },
            {
                name: 'from(), run, toArray()',
                run: compiledCopy(runOnCopies)(simd, run, inTurn(sets.js))
            },
            {
                name: 'set(), run, toArray()',
                run: compiledCopy(runOnKept)(run, arrays, inTurn(sets.js))
            }
        ]
    };
}

/** Input sets of `length` elements, freed after the run */
function keptSets(length: number, turns?: number): InputSets {
    const sets = inputSets(simd, length, turns);
    kept.defer(() => {
        freeSets(sets);
    });
    return sets;
}

function loopToNew(
    next: () => Operands<Float64Array>,
    loop: Loop
): () => Float64Array {
    return () => {
        const { a, b, c } = next();
        const out = new Float64Array(a.length);
        loop(out, a, b, c);
        return out;
    };
}

function runOnCopies(
    simd: Lanewise,
    run: Run,
    next: () => Operands<Float64Array>
): () => Float64Array {
    return () => {
        const operands = next();
        const a = simd.from(operands.a);
        const b = simd.from(operands.b);
        const c = simd.from(operands.c);
        const out = simd.f64(a.length);

        run(out, a, b, c);
        const result = out.toArray();

        a.free();
        b.free();
        c.free();
        out.free();
        return result;
    };
}

function runOnKept(
    run: Run,
    arrays: Operands<F64>,
    next: () => Operands<Float64Array>
): () => Float64Array {
    return () => {
        const operands = next();
        arrays.a.set(operands.a);
        arrays.b.set(operands.b);
        arrays.c.set(operands.c);

        run(arrays.out, arrays.a, arrays.b, arrays.c);
        return arrays.out.toArray();
    };
}

const callSets = CALL_LENGTHS.map(length => keptSets(length));
const callGroups = EXPRESSION_GROUPS.flatMap(group =>
    CALL_LENGTHS.map((length, i) => group(simd, callSets[i], length))
);

await bench([
    await loadGroup(),
    compileGroup(),
    ...ARRAY_LENGTHS.map(arrayGroup),
    ...ONE_SHOT_LENGTHS.map(oneShotGroup),
    ...callGroups
]);

kept.dispose();
