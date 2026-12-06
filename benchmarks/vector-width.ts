// Times compiled `a * b + c` with wide vectors (8 v128 per loop iteration)
// and narrow ones (1), at lengths around the default switch from one to the
// other, at 32 KiB per array: 4,096 f64 elements.
//
// Each length runs twice: on one set of arrays, which stay in L1 while they
// fit, and on four sets in turn, which a call reads from L2 at 2,048 elements
// and more. The VM's arrays are pointers to V8, so one set gives V8 no
// constant to compile the call for.
//
// Run: yarn bench:width, with benk's options after it.
import { bench, inTurn, type Group } from 'benk';
import { PortableSimd, type SimdArray } from 'portable-simd';
import { inputSets, operandsCall, type Operands } from './inputs.ts';

const LENGTHS = [512, 1024, 2048, 4096, 8192, 16_384, 65_536];

/** Wide limits that make every array wide, and every array narrow */
const WIDE = 2 ** 31 - 1;
const NARROW = 0;

const simd = await PortableSimd.load();

type F64 = SimdArray<'f64'>;

function widthGroup(length: number, sets: number): Group {
    const program = simd.compile((a, b, c) => a.mul(b).add(c));
    const run = (out: F64, a: F64, b: F64, c: F64): void => {
        program.run(out, a, b, c);
    };
    const operands = (): (() => Operands<F64>) =>
        inTurn(inputSets(simd, length, sets).wasm);

    // The limit is the instance's, so each variant sets it in its untimed
    // setup, before each loop of calls
    return {
        name: `a * b + c, ${length} elements, ${sets === 1 ? 'one set' : `${sets} sets in turn`}`,
        variants: [
            {
                name: 'wide',
                setup: () => {
                    simd.setWideLimitBytes(WIDE);
                },
                run: operandsCall(operands(), run)
            },
            {
                name: 'narrow',
                setup: () => {
                    simd.setWideLimitBytes(NARROW);
                },
                run: operandsCall(operands(), run)
            }
        ]
    };
}

await bench(
    LENGTHS.flatMap(length => [widthGroup(length, 1), widthGroup(length, 4)])
);
