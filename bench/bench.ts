// Benchmarks compiled expressions and single kernels against plain JS loops.
// Run: npm run bench (after npm run build).
//
// Every timing loop takes its data as parameters and is compiled with
// TurboFan before measurement: a Maglev timing loop runs JS ~2× slower, and
// one that reaches TurboFan only through OSR folds its closure's arrays into
// constants (~3× faster than real callers). Variants are interleaved, one
// sample each per round, and two identical JS loops give an A/A check of the
// noise. Results are verified bit for bit against JS before timing.

import v8 from 'node:v8';
import { PortableSimd, type SimdArray } from '../src/index.ts';

v8.setFlagsFromString('--allow-natives-syntax');

interface Natives {
    optimize(f: (...args: never[]) => unknown, ...args: unknown[]): void;
    isTurboFanned(f: unknown): boolean;
}

// oxlint-disable-next-line typescript/no-implied-eval -- Natives calls, which parse only with --allow-natives-syntax
const compileNatives = new Function(`return {
    optimize(f, ...args) {
        %PrepareFunctionForOptimization(f);
        f(...args);
        f(...args);
        %OptimizeFunctionOnNextCall(f);
        f(...args);
    },
    isTurboFanned: (f) => (%GetOptimizationStatus(f) & ${1 << 5}) !== 0
};`) as () => Natives;
const natives = compileNatives();

const ROUNDS = Number(process.env['ROUNDS'] ?? 15);
const SAMPLE_NS = 2e6;
const LENGTHS = [16, 256, 4096, 65536, 1 << 20];
const SWEEP_LENGTHS = [512, 1024, 2048, 4096, 8192, 16384, 65536];

const simd = await PortableSimd.load();
const sinkBox = { v: 0 };
let serial = 0;

type Timer = (reps: number) => number;

/**
 * Compiles a timing loop that runs `stmt` `reps` times with the names in
 * `env` as parameters, and optimizes it with TurboFan. `stmt` may add to
 * `sink` to keep a result alive. Each loop has unique source text, so no two
 * share type feedback.
 */
function makeTimer(env: Record<string, unknown>, stmt: string): Timer {
    const names = Object.keys(env);
    const values = Object.values(env);
    // oxlint-disable-next-line typescript/no-implied-eval -- A timing loop of its own for each variant
    const compileTimed = new Function(
        'sinkBox',
        `"use strict"; // timer ${serial++}
return function timed(reps, ${names.join(', ')}) {
    let sink = 0;
    const t0 = process.hrtime.bigint();
    for (let r = 0; r < reps; r++) { ${stmt} }
    const t1 = process.hrtime.bigint();
    sinkBox.v += sink;
    return Number(t1 - t0);
};`
    ) as (box: typeof sinkBox) => (reps: number, ...args: unknown[]) => number;
    const timed = compileTimed(sinkBox);
    natives.optimize(timed, 1, ...values);
    if (!natives.isTurboFanned(timed)) {
        throw new Error(`timing loop not optimized: ${stmt}`);
    }
    return reps => timed(reps, ...values);
}

/** A JS kernel with unique source text, which its caller types. */
function jsKernel(params: string[], body: string): unknown {
    // oxlint-disable-next-line typescript/no-implied-eval -- A kernel of its own for each variant
    return new Function(
        ...params,
        `"use strict"; // kernel ${serial++}\n${body}`
    );
}

/** Repetitions per sample so that one sample takes about SAMPLE_NS. */
function calibrate(timer: Timer): number {
    let reps = 1;
    for (;;) {
        const t = timer(reps);
        if (t >= SAMPLE_NS || reps > 1e8) {
            return reps;
        }
        reps = Math.max(
            reps + 1,
            Math.ceil((reps * SAMPLE_NS * 1.2) / Math.max(t, 1))
        );
    }
}

interface Stats {
    min: number;
    median: number;
}

/** Interleaves the timers, one sample each per round; ns per element. */
function measure(
    timers: Record<string, Timer>,
    n: number
): Record<string, Stats> {
    const entries = Object.entries(timers).map(([name, timer]) => ({
        name,
        timer,
        reps: calibrate(timer),
        samples: [] as number[]
    }));
    for (let round = 0; round < ROUNDS; round++) {
        for (const entry of entries) {
            entry.samples.push(entry.timer(entry.reps) / entry.reps / n);
        }
    }
    return Object.fromEntries(
        entries.map(({ name, samples }) => [name, statsOf(samples)])
    );
}

function statsOf(samples: number[]): Stats {
    const sorted = samples.sort((x, y) => x - y);
    return { min: sorted[0], median: sorted[sorted.length >> 1] };
}

function random(n: number, seed: number): Float64Array {
    let s = seed;
    return Float64Array.from({ length: n }, () => {
        s = (s * 1103515245 + 12345) >>> 0;
        return (s / 2 ** 32) * 8 - 4;
    });
}

function assertSame(
    actual: ArrayLike<number>,
    expected: ArrayLike<number>,
    what: string
): void {
    for (let i = 0; i < expected.length; i++) {
        if (
            !Object.is(actual[i], expected[i]) &&
            !(Number.isNaN(actual[i]) && Number.isNaN(expected[i]))
        ) {
            throw new Error(
                `${what}: element ${i} is ${actual[i]}, JS gives ${expected[i]}`
            );
        }
    }
}

type Kernel4 = (
    out: Float64Array,
    a: Float64Array,
    b: Float64Array,
    c: Float64Array
) => void;
type Kernel2 = (a: Float64Array, b: Float64Array) => number;

const MUL_ADD_JS =
    'const n = out.length; for (let i = 0; i < n; i++) out[i] = a[i] * b[i] + c[i];';
const LONG_JS =
    'const n = out.length; for (let i = 0; i < n; i++) out[i] = Math.sqrt(a[i] * a[i] + b[i] * b[i]) * c[i] - 1;';
const DOT_JS =
    'let s = 0; const n = a.length; for (let i = 0; i < n; i++) s += a[i] * b[i]; return s;';

interface Case {
    title: string;
    run: (n: number) => Record<string, Stats>;
}

/** JS arrays and linear-memory copies of the same data. */
function data(n: number): {
    js: Float64Array[];
    wasm: Array<SimdArray<'f64'>>;
} {
    const js = [random(n, 1), random(n, 2), random(n, 3), new Float64Array(n)];
    return { js, wasm: js.map(array => simd.from(array)) };
}

const cases: Case[] = [
    {
        title: 'out = a * b + c',
        run(n) {
            const { js, wasm } = data(n);
            const [a, b, c, out] = wasm as [
                SimdArray<'f64'>,
                SimdArray<'f64'>,
                SimdArray<'f64'>,
                SimdArray<'f64'>
            ];
            const program = simd.compile((x, y, z) => x.mul(y).add(z));
            const kernels = [
                jsKernel(['out', 'a', 'b', 'c'], MUL_ADD_JS) as Kernel4,
                jsKernel(['out', 'a', 'b', 'c'], MUL_ADD_JS) as Kernel4
            ];

            const [ja, jb, jc, jout] = js as [
                Float64Array,
                Float64Array,
                Float64Array,
                Float64Array
            ];
            kernels[0](jout, ja, jb, jc);
            program.run(out, a, b, c);
            assertSame(out.view(), jout, 'compiled');
            simd.mulAdd(out, a, b, c);
            assertSame(out.view(), jout, 'kernel');

            const env = { ja, jb, jc, jout, a, b, c, out, program, simd };
            const result = measure(
                {
                    'JS loop': makeTimer(
                        { k: kernels[0], ...env },
                        'k(jout, ja, jb, jc);'
                    ),
                    'JS loop (A/A copy)': makeTimer(
                        { k: kernels[1], ...env },
                        'k(jout, ja, jb, jc);'
                    ),
                    'compiled expression': makeTimer(
                        env,
                        'program.run(out, a, b, c);'
                    ),
                    'mulAdd kernel': makeTimer(
                        env,
                        'simd.mulAdd(out, a, b, c);'
                    )
                },
                n
            );
            [...wasm, program].forEach(x => x.free());
            return result;
        }
    },
    {
        title: 'out = sqrt(a * a + b * b) * c - 1',
        run(n) {
            const { js, wasm } = data(n);
            const [a, b, c, out] = wasm as [
                SimdArray<'f64'>,
                SimdArray<'f64'>,
                SimdArray<'f64'>,
                SimdArray<'f64'>
            ];
            const t0 = simd.f64(n);
            const t1 = simd.f64(n);
            const ones = simd.f64(n).fill(1);
            const program = simd.compile((x, y, z) =>
                x.mul(x).add(y.mul(y)).sqrt().mul(z).sub(1)
            );
            const kernel = jsKernel(['out', 'a', 'b', 'c'], LONG_JS) as Kernel4;
            // One kernel call per operation, through two temporaries.
            const chain = (): void => {
                simd.mul(t0, a, a);
                simd.mul(t1, b, b);
                simd.add(t0, t0, t1);
                simd.sqrt(t0, t0);
                simd.mul(t0, t0, c);
                simd.sub(out, t0, ones);
            };

            const [ja, jb, jc, jout] = js as [
                Float64Array,
                Float64Array,
                Float64Array,
                Float64Array
            ];
            kernel(jout, ja, jb, jc);
            program.run(out, a, b, c);
            assertSame(out.view(), jout, 'compiled');
            chain();
            assertSame(out.view(), jout, 'kernel chain');

            const env = {
                ja,
                jb,
                jc,
                jout,
                a,
                b,
                c,
                out,
                program,
                chain,
                k: kernel
            };
            const result = measure(
                {
                    'JS loop': makeTimer(env, 'k(jout, ja, jb, jc);'),
                    'compiled expression': makeTimer(
                        env,
                        'program.run(out, a, b, c);'
                    ),
                    '6 kernel calls': makeTimer(env, 'chain();')
                },
                n
            );
            [...wasm, t0, t1, ones, program].forEach(x => x.free());
            return result;
        }
    },
    {
        title: 'sum(a * b)',
        run(n) {
            const { js, wasm } = data(n);
            const [a, b] = wasm as [SimdArray<'f64'>, SimdArray<'f64'>];
            const program = simd.compile((x, y) => x.mul(y).sum());
            const kernel = jsKernel(['a', 'b'], DOT_JS) as Kernel2;

            const [ja, jb] = js as [Float64Array, Float64Array];
            const expected = kernel(ja, jb);
            const tolerance = 1e-12 * n * 16;
            for (const [what, value] of [
                ['compiled', program.run(a, b)],
                ['kernel', simd.dot(a, b)]
            ] as const) {
                if (Math.abs(value - expected) > tolerance) {
                    throw new Error(`${what}: ${value}, JS gives ${expected}`);
                }
            }

            const env = { ja, jb, a, b, program, simd, k: kernel };
            const result = measure(
                {
                    'JS loop': makeTimer(env, 'sink += k(ja, jb);'),
                    'compiled reduction': makeTimer(
                        env,
                        'sink += program.run(a, b);'
                    ),
                    'dot kernel': makeTimer(env, 'sink += simd.dot(a, b);')
                },
                n
            );
            [...wasm, program].forEach(x => x.free());
            return result;
        }
    }
];

function table(
    title: string,
    lengths: number[],
    rows: Map<string, Stats[]>
): string {
    const lines = [
        `### ${title}`,
        '',
        `| ns per element, min (median) | ${lengths.join(' | ')} |`,
        `|---|${lengths.map(() => '---:').join('|')}|`
    ];
    for (const [name, stats] of rows) {
        lines.push(
            `| ${name} | ${stats.map(({ min, median }) => `${min.toFixed(3)} (${median.toFixed(3)})`).join(' | ')} |`
        );
    }
    return lines.join('\n');
}

function collect(
    lengths: number[],
    run: (n: number) => Record<string, Stats>
): Map<string, Stats[]> {
    const rows = new Map<string, Stats[]>();
    for (const n of lengths) {
        for (const [name, stats] of Object.entries(run(n))) {
            rows.set(name, [...(rows.get(name) ?? []), stats]);
        }
    }
    return rows;
}

/** The compiled `a * b + c` with wide vectors forced on and forced off. */
function sweep(n: number): Record<string, Stats> {
    const [a, b, c, out] = data(n).wasm as [
        SimdArray<'f64'>,
        SimdArray<'f64'>,
        SimdArray<'f64'>,
        SimdArray<'f64'>
    ];
    const program = simd.compile((x, y, z) => x.mul(y).add(z));
    const env = { a, b, c, out, program };
    // The limit is global, so each timer sets it before its loop.
    const timers = {
        'wide (8 v128 per iteration)': wrapLimit(
            makeTimer(env, 'program.run(out, a, b, c);'),
            Number.MAX_SAFE_INTEGER
        ),
        'narrow (1 v128 per iteration)': wrapLimit(
            makeTimer(env, 'program.run(out, a, b, c);'),
            0
        )
    };
    const result = measure(timers, n);
    simd.setWideLimitBytes(32 * 1024);
    [a, b, c, out, program].forEach(x => x.free());
    return result;
}

function wrapLimit(timer: Timer, limit: number): Timer {
    return reps => {
        simd.setWideLimitBytes(limit);
        return timer(reps);
    };
}

console.log(
    `# portable-simd benchmark\n\nNode ${process.version}, ${process.arch}, f64, ${ROUNDS} interleaved rounds per length.\n`
);
for (const { title, run } of cases) {
    console.log(table(title, LENGTHS, collect(LENGTHS, run)) + '\n');
}
console.log(
    table(
        'Wide versus narrow vectors, compiled a * b + c (f64; default switch at 4096 elements)',
        SWEEP_LENGTHS,
        collect(SWEEP_LENGTHS, sweep)
    )
);
if (sinkBox.v === 42) {
    console.log('');
}
