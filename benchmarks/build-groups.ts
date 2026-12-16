// The groups of this checkout's build, for benchmarks/compare-builds.ts, which
// imports this module of two checkouts and times each variant of one against
// the other's: the expressions' groups at 1 to 65,536 elements, a compiled
// f32 and i32 program at each length, and steady runs on 32 elements of a
// scratch first grown for 16.
//
// `lanewise` resolves to this checkout's library, and so to its module. The
// groups, the inputs and their calls are this checkout's files too, which V8
// compiles apart from the other checkout's, so that the builds share no call
// site's feedback. The arrays live as long as the process.
import { inTurn, type Group } from '@snovader/benk';
import { Lanewise, type SimdArray } from 'lanewise';
import { EXPRESSION_GROUPS } from './expression-groups.ts';
import {
    checkSame,
    inputSets,
    operandsCall,
    type InputSets,
    type Operands
} from './inputs.ts';

/** From a call's overhead alone to arrays beyond L1, at the narrow width */
const LENGTHS = [1, 16, 256, 4096, 65_536];
/**
 * The first runs' lengths before steady runs on 32 elements: a scratch grown
 * for blocks of 16 elements, and one grown for 32 from the start
 */
const FIRST_RUNS = [16, 32];
/** Scales the inputs' (−4, 4) to most of the int32 range */
const I32_SCALE = 2 ** 28;

const simd = await Lanewise.load();
const sets = LENGTHS.map(length => inputSets(simd, length));

export const groups: Group[] = [
    ...EXPRESSION_GROUPS.flatMap(group =>
        LENGTHS.map((length, i) => group(simd, sets[i], length))
    ),
    ...LENGTHS.map((length, i) => f32Group(sets[i], length)),
    ...LENGTHS.map((length, i) => i32Group(sets[i], length)),
    ...(await Promise.all(FIRST_RUNS.map(first => afterFirstRunGroup(first))))
];

/** `out = sqrt(a * a + b * b) * c - 1` on f32, compiled */
function f32Group(sets: InputSets, length: number): Group {
    const compiled = simd.compile(
        (a, b, c) => a.mul(a).add(b.mul(b)).sqrt().mul(c).sub(1),
        { dtype: 'f32' }
    );
    const js = sets.js.map(set => ({
        a: Float32Array.from(set.a),
        b: Float32Array.from(set.b),
        c: Float32Array.from(set.c),
        out: new Float32Array(length)
    }));
    const wasm = js.map(set => ({
        a: simd.from(set.a),
        b: simd.from(set.b),
        c: simd.from(set.c),
        out: simd.from(set.out)
    }));

    const [first] = js;
    const [arrays] = wasm;
    f32Loop(first.out, first.a, first.b, first.c);
    compiled.run(arrays.out, arrays.a, arrays.b, arrays.c);
    checkSame(arrays.out.view(), first.out, 'compiled f32 program');

    return {
        name: `f32 program, ${length} elements`,
        variants: [
            {
                name: 'compiled',
                run: operandsCall(
                    inTurn<Operands<SimdArray<'f32'>>>(wasm),
                    (out, a, b, c) => {
                        compiled.run(out, a, b, c);
                    }
                )
            }
        ]
    };
}

/** `out = max(((a * b + c) >>> 3) ^ a, b)` on i32, compiled */
function i32Group(sets: InputSets, length: number): Group {
    const compiled = simd.compile(
        (a, b, c) => a.mul(b).add(c).shru(3).xor(a).max(b),
        { dtype: 'i32' }
    );
    const js = sets.js.map(set => ({
        a: scaled(set.a),
        b: scaled(set.b),
        c: scaled(set.c),
        out: new Int32Array(length)
    }));
    const wasm = js.map(set => ({
        a: simd.from(set.a),
        b: simd.from(set.b),
        c: simd.from(set.c),
        out: simd.from(set.out)
    }));

    const [first] = js;
    const [arrays] = wasm;
    i32Loop(first.out, first.a, first.b, first.c);
    compiled.run(arrays.out, arrays.a, arrays.b, arrays.c);
    checkSame(arrays.out.view(), first.out, 'compiled i32 program');

    return {
        name: `i32 program, ${length} elements`,
        variants: [
            {
                name: 'compiled',
                run: operandsCall(
                    inTurn<Operands<SimdArray<'i32'>>>(wasm),
                    (out, a, b, c) => {
                        compiled.run(out, a, b, c);
                    }
                )
            }
        ]
    };
}

/**
 * `out = a * 1.25 + 2.5` on 32 elements, compiled, on an instance of its own,
 * whose scratch the other groups don't grow, after a first run on `first`
 * elements
 */
async function afterFirstRunGroup(first: number): Promise<Group> {
    const own = await Lanewise.load();
    const compiled = own.compile(a => a.mul(1.25).add(2.5));
    using warm = own.f64(first).fill(1);
    compiled.run(warm, warm);
    const { js, wasm } = inputSets(own, 32);

    const [arrays] = wasm;
    compiled.run(arrays.out, arrays.a);
    checkSame(
        arrays.out.view(),
        js[0].a.map(a => a * 1.25 + 2.5),
        'compiled a * 1.25 + 2.5'
    );

    return {
        name: `a * 1.25 + 2.5, 32 elements, after a first run on ${first}`,
        variants: [
            {
                name: 'compiled',
                run: operandsCall(
                    inTurn<Operands<SimdArray<'f64'>>>(wasm),
                    (out, a) => {
                        compiled.run(out, a);
                    }
                )
            }
        ]
    };
}

/** The f32 program in JS, each intermediate rounded as `Math.fround` does */
function f32Loop(
    out: Float32Array,
    a: Float32Array,
    b: Float32Array,
    c: Float32Array
): void {
    const f = Math.fround;
    for (let i = 0; i < out.length; i++) {
        const squares = f(f(a[i] * a[i]) + f(b[i] * b[i]));
        out[i] = f(f(Math.sqrt(squares)) * c[i]) - 1;
    }
}

/** The i32 program in JS, each intermediate wrapped as `| 0` wraps it */
function i32Loop(
    out: Int32Array,
    a: Int32Array,
    b: Int32Array,
    c: Int32Array
): void {
    for (let i = 0; i < out.length; i++) {
        const sum = (Math.imul(a[i], b[i]) + c[i]) | 0;
        out[i] = Math.max((sum >>> 3) ^ a[i], b[i]);
    }
}

function scaled(values: Float64Array): Int32Array {
    return Int32Array.from(values, value => Math.trunc(value * I32_SCALE));
}
