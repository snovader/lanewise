// Times what the first use of the library costs in a fresh process: the
// import, loading an instance, the first compile, and the first calls of each
// WebAssembly function that a caller reaches, which V8 compiles lazily on its
// first call. benk's warm rounds can't see this, so each run is a process of
// its own, and the table gives the fastest, median and slowest of the runs.
//
// The second call of each kind separates the compilation from the work.
//
// Run: yarn bench:cold-start [--runs 20] [--wasm path]... With several
// --wasm modules, the processes take them in turn, one module per column.
import { spawnSync } from 'node:child_process';
import { cpus } from 'node:os';
import { resolve } from 'node:path';
import { argv, execArgv, execPath, versions } from 'node:process';
import { pathToFileURL } from 'node:url';
import { parseArgs } from 'node:util';

/** Above the default wide limit of 32 KiB per array, 4,096 f64 elements */
const NARROW_LENGTH = 8192;
const LENGTH = 16;

type Timings = Record<string, number>;

const { values } = parseArgs({
    args: argv.slice(2),
    options: {
        child: { type: 'boolean', default: false },
        runs: { type: 'string', default: '20' },
        wasm: { type: 'string', multiple: true }
    }
});

if (values.child) {
    const timings = await measure(values.wasm?.[0]);
    process.stdout.write(JSON.stringify(timings));
} else {
    report(runCount(values.runs), values.wasm ?? []);
}

/** `--runs` as a count of processes: the table needs one run at least */
function runCount(option: string): number {
    const runs = Number(option);
    if (!Number.isInteger(runs) || runs < 1) {
        throw new RangeError(`--runs takes a positive integer, not ${option}`);
    }
    return runs;
}

/** The steps of one fresh process, in milliseconds each, in order */
async function measure(wasm: string | undefined): Promise<Timings> {
    const timings: Timings = {};
    const time = async <T>(step: string, run: () => T): Promise<Awaited<T>> => {
        const start = performance.now();
        const result = await run();
        timings[step] = performance.now() - start;
        return result;
    };

    const { Lanewise } = await time('import', () => import('lanewise'));
    const simd = await time('Lanewise.load()', () =>
        Lanewise.load(wasm == null ? {} : { wasm })
    );

    const [out, a, b, c] = await time(`4 f64 arrays of ${LENGTH}`, () =>
        [0, 1, 2, 3].map(() => simd.f64(LENGTH).fill(1.5))
    );
    const program = await time('first compile(): f64 a * b + c', () =>
        simd.compile((x, y, z) => x.mul(y).add(z))
    );
    await time('first run', () => program.run(out, a, b, c));
    await time('second run', () => program.run(out, a, b, c));

    const f32 = simd.compile((x, y, z) => x.mul(y).add(z), { dtype: 'f32' });
    const [out32, a32, b32, c32] = [0, 1, 2, 3].map(() => simd.f32(LENGTH));
    await time('first run of an f32 program', () =>
        f32.run(out32, a32, b32, c32)
    );
    await time('second run of the f32 program', () =>
        f32.run(out32, a32, b32, c32)
    );

    const i32 = simd.compile((x, y, z) => x.mul(y).add(z), { dtype: 'i32' });
    const [outI, aI, bI, cI] = [0, 1, 2, 3].map(() => simd.i32(LENGTH));
    await time('first run of an i32 program', () => i32.run(outI, aI, bI, cI));
    await time('second run of the i32 program', () =>
        i32.run(outI, aI, bI, cI)
    );

    const [outN, aN, bN, cN] = [0, 1, 2, 3].map(() =>
        simd.f64(NARROW_LENGTH).fill(1.5)
    );
    await time(`first run on ${NARROW_LENGTH} f64, narrow`, () =>
        program.run(outN, aN, bN, cN)
    );
    await time('second run on them', () => program.run(outN, aN, bN, cN));

    await time('first kernel call: f64 add', () => simd.add(out, a, b));
    await time('second kernel call', () => simd.add(out, a, b));
    return timings;
}

/** Runs `runs` processes per module, in turn, and prints their timings */
function report(runs: number, modules: string[]): void {
    const columns = modules.length === 0 ? [undefined] : modules;
    const results = columns.map((): Timings[] => []);

    for (let run = 0; run < runs; run++) {
        for (const [i, module] of columns.entries()) {
            results[i].push(runChild(module));
        }
    }

    console.log(
        `Node ${versions.node}, V8 ${versions.v8}, ${process.platform} ${process.arch}, ${cpus()[0].model}, with ${execArgv.join(' ')}.`
    );
    console.log(
        `${runs} fresh processes per module, in turn: the fastest, median and slowest, in µs.`
    );
    for (const [i, module] of columns.entries()) {
        console.log(`[${i + 1}] ${module ?? 'dist/lanewise.wasm'}`);
    }
    console.log();
    printTable(results, columns.length);
}

function runChild(module: string | undefined): Timings {
    const wasm =
        module == null ? [] : ['--wasm', pathToFileURL(resolve(module)).href];
    const child = spawnSync(
        execPath,
        [...execArgv, import.meta.filename, '--child', ...wasm],
        { encoding: 'utf8', stdio: ['ignore', 'pipe', 'inherit'] }
    );
    if (child.status !== 0) {
        throw new Error(`a measuring process exited with ${child.status}`);
    }
    return JSON.parse(child.stdout) as Timings;
}

function printTable(results: Timings[][], modules: number): void {
    const steps = Object.keys(results[0][0]);
    const width = Math.max(...steps.map(step => step.length));
    const header = Array.from({ length: modules }, (_, i) =>
        `[${i + 1}] fastest  median  slowest`.padStart(30)
    );
    console.log(`${''.padEnd(width)}${header.join('')}`);

    for (const step of steps) {
        const cells = results.map(runs => {
            const sorted = runs
                .map(run => run[step] * 1000)
                .sort((x, y) => x - y);
            return [sorted[0], medianOf(sorted), sorted.at(-1) ?? 0]
                .map(us => format(us).padStart(8))
                .join('')
                .padStart(30);
        });
        console.log(`${step.padEnd(width)}${cells.join('')}`);
    }
}

function medianOf(sorted: number[]): number {
    const middle = Math.floor(sorted.length / 2);
    return sorted.length % 2 === 1
        ? sorted[middle]
        : (sorted[middle - 1] + sorted[middle]) / 2;
}

function format(us: number): string {
    return us >= 100 ? us.toFixed(0) : us.toPrecision(3);
}
