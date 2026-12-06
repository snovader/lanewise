# portable-simd

Array expressions for Node, evaluated by Rust `std::simd` kernels compiled to
WebAssembly (simd128). Arrays live in WASM linear memory, so kernels read and
write them without copies. Expressions are compiled once into bytecode for a
small vector VM. The VM runs it block by block over the arrays and fuses
multiplies into adds, subtracts and sums.

```ts
import { PortableSimd } from 'portable-simd';

const simd = await PortableSimd.load();

const a = simd.from([1, 2, 3, 4]);
const b = simd.from([5, 6, 7, 8]);
const c = simd.f64(4).fill(0.5);
const out = simd.f64(4);

const hypot = simd.compile((x, y, z) => x.mul(x).add(y.mul(y)).sqrt().mul(z));
hypot.run(out, a, b, c);
out.view(); // Float64Array over linear memory: no copy

const dot = simd.compile((x, y) => x.mul(y).sum());
dot.run(a, b); // 70

simd.mulAdd(out, a, b, c); // single kernels skip the VM's per-call setup
```

## Semantics

- **Bit-identical to JS operations.** Every operation rounds like the same JS
  operation on numbers: `min` and `max` follow `Math.min` and `Math.max` (NaN if
  either operand is NaN, and −0 < +0), `sqrt` follows `Math.sqrt`, and nothing
  uses FMA. `mulAdd(b, c)` is `x * b + c`, rounded twice. For `f32` arrays,
  every intermediate result is rounded as if by `Math.fround`, and so is every
  constant.
- **Sums are accumulated per vector lane.** They are deterministic for a given
  length and element type. They may differ from a sequential JS loop in the last
  bits.
- **Fusion never changes results.** A multiply merges into an add, a subtract or
  a sum only when nothing else uses the product. The fused instruction rounds
  twice, like the original operations.
- **The output may alias an input.** Only the final instruction writes `out`.

## API

`PortableSimd.load({ wasm? })` instantiates the module. `wasm` is the module's
bytes, a `WebAssembly.Module`, a `URL`, or a string. A string is an absolute
URL, such as `file:///…` or `https://…`, or else a file path, which resolves
against the working directory. Each instance has its own linear memory, and
arrays and programs belong to the instance that created them. Passing an array
to another instance, or to its programs, throws a `TypeError`.

Arrays (`SimdArray<'f64' | 'f32'>`):

- `simd.f64(n)` and `simd.f32(n)` allocate zero-filled arrays.
  `simd.from(values, dtype?)` copies values in. Without `dtype`, a
  `Float32Array` gives an `f32` array, and other values an `f64` array. The
  result's type says so, and is `SimdArray` for an `ArrayLike` that may be
  either.
- A length that isn't a non-negative integer throws a `RangeError`, as does an
  array that linear memory can't hold. A wasm32 memory holds at most 4 GiB.
- `view()` returns a typed array over the elements. Get a new view after any
  allocation, because growing the memory detaches old views. `toArray()` copies
  the elements out. `set` and `fill` write elements.
- `free()` or `using` releases an array. A FinalizationRegistry frees arrays
  that are forgotten, but only eventually.

Expressions (`simd.compile(build, { dtype?, inputs?, block? })`):

- `build` runs once, on symbolic inputs. Arity comes from `build.length` unless
  you pass `inputs`.
- Element-wise operations: `add`, `sub`, `mul`, `div`, `min`, `max`, `neg`,
  `abs`, `sqrt`, `mulAdd` and `mulSub`. Operands are expressions or numbers.
- Returning an expression gives an `ElementwiseProgram`, run as
  `run(out, ...inputs)`. Returning `expr.sum()` gives a `ReductionProgram`, run
  as `run(...inputs)`, which returns a number.
- Equal subexpressions are computed once. `listing` shows the bytecode, for
  example `['out = muladd in0, in1, in2']`.
- Programs hold WASM resources: `free()` them or use `using`.
- `block` is the number of elements per block, an integer from 0 to 65,536. The
  VM rounds it up to whole wide vectors. The default, 0, picks one that keeps
  the scratch blocks within 32 KiB. Other values throw a `RangeError`. Results,
  sums included, don't depend on it.

Single kernels: `add`, `sub`, `mul`, `div`, `min`, `max`, `neg`, `abs`, `sqrt`,
`mulAdd`, `mulSub`, `sum` and `dot`.

`setWideLimitBytes(bytes)` sets the array size up to which element-wise kernels
process 8 vectors per loop iteration. Larger arrays use 1 vector per iteration.
The default is 32 KiB. 0 makes every array narrow, and `Infinity` every array
wide. A negative number or NaN throws a `RangeError`.

## Design

- `crates/core` holds the kernels and the VM. Both are generic over the element
  type and the vector width (`Simd<f64, 16>` and `Simd<f64, 2>`, `Simd<f32, 32>`
  and `Simd<f32, 4>`) and are tested natively.
- `crates/wasm` holds the `extern "C"` exports over linear-memory offsets. It
  doesn't use wasm-bindgen.
- `source/` is the TypeScript API, which Node runs directly. `expr.ts` builds a
  hash-consed DAG. `compiler.ts` fuses instructions, orders operands to need
  fewer temporaries (Sethi–Ullman) and allocates registers with temporaries
  released at their last use.
- The VM evaluates a program over blocks: for each block of elements, it runs
  every instruction over the block. A block's temporaries stay in L1 (32 KiB of
  scratch by default), and dispatch costs once per instruction per block.
- Bytecode is validated once, by `vm_compile`. Running a program afterwards
  needs no further validation.

## Commands

The build needs the nightly toolchain in `rust-toolchain.toml` (rustup installs
it). The library runs on Node 24 or newer, and the development tools need
Node 26.

```sh
yarn install
yarn build         # dist/: the bundle, its declarations and portable_simd.wasm
yarn build:wasm    # dist/portable_simd.wasm only
yarn test          # Rust unit tests, then hypotes' tests against a scalar reference
yarn test:dist     # yarn build, then the tests against the bundle
yarn typecheck     # tsrs
yarn lint:check    # oxlint, with type-aware rules through tsrs-lint
yarn format:check  # oxfmt
yarn bench         # benk: expressions against JS loops; benk's options follow
yarn bench:width   # benk: wide against narrow vectors
```

oxlint and oxfmt use the shared configurations of `@snovader/oxc-config`, and
`tsconfig.json` extends `@snovader/tsconfig/node`.

## Performance

Measured with [benk](https://github.com/snovader/benk) on an Apple M2 Pro with
Node 26.13.1, f64, in nanoseconds per element, from the fastest of at least 31
interleaved rounds of 5 ms per variant. Each variant takes 4 sets of arrays in
turn, so that V8 can't compile a call for one constant array, and calls at 4,096
elements and more read their arrays from L2 or memory. Each JS loop has type
feedback of its own and takes its arrays as parameters. benk's A/A copies agreed
within 1%. The tables, with medians and intervals, are in
[results/expressions.txt](results/expressions.txt).

|                                      |   16 |  256 |  4096 | 65536 | 1048576 |
| ------------------------------------ | ---: | ---: | ----: | ----: | ------: |
| `a * b + c`: JS loop                 | 1.46 | 1.25 |  1.22 |  1.28 |    1.26 |
| `a * b + c`: compiled                | 2.14 | 0.33 |  0.38 |  0.30 |    0.39 |
| `a * b + c`: `mulAdd` kernel         | 1.26 | 0.24 |  0.37 |  0.30 |    0.39 |
| `sqrt(a*a + b*b) * c - 1`: JS loop   | 1.76 | 1.55 |  1.51 | 5.17* |    1.56 |
| `sqrt(a*a + b*b) * c - 1`: compiled  | 3.71 | 1.02 |  0.96 |  1.00 |    1.20 |
| `sqrt(a*a + b*b) * c - 1`: 6 kernels | 5.46 | 1.24 |  1.18 |  1.43 |    1.63 |
| `sum(a * b)`: JS loop                | 1.19 | 0.96 | 4.10* | 4.21* |    0.92 |
| `sum(a * b)`: compiled               | 3.23 | 0.31 |  0.21 |  0.19 |    0.26 |
| `sum(a * b)`: `dot` kernel           | 1.12 | 0.19 |  0.21 |  0.19 |    0.26 |

\* The JS loop took about 4× as long as at other lengths, in every round of this
run, as when V8 leaves it in Maglev rather than Turbofan. benk's V8 report shows
that for the groups of 65,536 elements run on their own: the variant's call,
with the loop inlined into it, stays in Maglev with few long calls per round,
however many rounds warm it up. Other runs left other groups there. An
application whose loop runs rarely and long can meet the same, while the
library's times don't depend on V8's tiers.

- **Per-call costs.** A compiled program costs about 34 ns per call, and a
  reduction about 52 ns, where a single kernel costs 18–20 ns and a JS loop of
  16 elements 19–28 ns. At 16 elements a JS loop is faster, and from 256 the
  library is; lengths between weren't measured.
- **Throughput.** From 256 elements, compiled `a * b + c` runs 3.2–4.3× faster
  than JS's Turbofan loop, and sums 3.1–4.9× faster. `sqrt` limits the longer
  expression to 1.3–1.6×.
- **Fused versus chained.** On the longer expression, one compiled program beats
  a chain of kernel calls by 22–43% from 256 elements: temporaries stay in
  L1-sized blocks instead of streaming through full-length arrays.
- **Vector width.** Element-wise kernels use 8 v128 per loop iteration up to 32
  KiB per array and 1 above that. Which is faster depends on where the arrays
  are: on one set of arrays, which stay in L1, wide vectors were 1.33–1.54×
  faster up to 4,096 elements and narrow ones faster from 8,192. On 4 sets in
  turn, narrow ones were faster from 2,048. The default favors arrays in L1, as
  the gain there is larger. The tables are in
  [results/vector-width.txt](results/vector-width.txt). Sums always use 8
  independent accumulators: with 1, the add latency limited them to 0.44 ns per
  element.
- **Detached buffers.** Growing the library's memory detaches its old buffer,
  which in Node 26 makes V8 check typed arrays for detachment in the rest of the
  process. The JS loops above ran with that, as they would in an application
  that uses the library.
- **Not measured.** f32 throughput, other CPUs (x86 V8 lowers some simd128
  operations differently), and browsers.
