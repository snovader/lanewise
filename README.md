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

`PortableSimd.load({ wasm? })` instantiates the module. Each instance has its
own linear memory, and arrays and programs belong to the instance that created
them.

Arrays (`SimdArray<'f64' | 'f32'>`):

- `simd.f64(n)` and `simd.f32(n)` allocate zero-filled arrays.
  `simd.from(values, dtype?)` copies values in.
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

Single kernels: `add`, `sub`, `mul`, `div`, `min`, `max`, `neg`, `abs`, `sqrt`,
`mulAdd`, `mulSub`, `sum` and `dot`.

`setWideLimitBytes(bytes)` sets the array size up to which element-wise kernels
process 8 vectors per loop iteration. Larger arrays use 1 vector per iteration.
The default is 32 KiB.

## Design

- `crates/core` holds the kernels and the VM. Both are generic over the element
  type and the vector width (`Simd<f64, 16>` and `Simd<f64, 2>`, `Simd<f32, 32>`
  and `Simd<f32, 4>`) and are tested natively.
- `crates/wasm` holds the `extern "C"` exports over linear-memory offsets. It
  doesn't use wasm-bindgen.
- `src/` is the TypeScript API, which Node runs directly. `expr.ts` builds a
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
it). The library runs on Node 23.6 or newer, and the development tools need
Node 26.

```sh
yarn install
yarn build         # dist/portable_simd.wasm
yarn test          # Rust unit tests, then the JS tests against a scalar reference
yarn typecheck     # tsrs
yarn lint:check    # oxlint, with type-aware rules through tsrs-lint
yarn format:check  # oxfmt
yarn bench         # Markdown tables on stdout; ROUNDS=n to change the rounds
```

oxlint and oxfmt use the shared configurations of `@snovader/oxc-config`, and
`tsconfig.json` extends `@snovader/tsconfig/node`.

## Performance

Measured on an Apple M2 Pro with Node 26.13.1, f64, in nanoseconds per element,
as the minimum of 15 interleaved rounds. The JS loops are TurboFan-compiled and
get their arrays as parameters, as real callers would. Two identical copies of
the JS loop agree within 2%. The full tables, with medians, are in
[results/bench.md](results/bench.md).

|                                           |   16 |  256 | 4096 | 65536 | 1048576 |
| ----------------------------------------- | ---: | ---: | ---: | ----: | ------: |
| `a * b + c`: JS loop                      | 1.20 | 1.07 | 1.05 |  1.04 |    1.05 |
| `a * b + c`: compiled                     | 2.05 | 0.29 | 0.20 |  0.29 |    0.38 |
| `a * b + c`: `mulAdd` kernel              | 1.32 | 0.23 | 0.19 |  0.28 |    0.38 |
| `sqrt(a*a + b*b) * c - 1`: JS loop        | 1.42 | 1.28 | 1.25 |  1.24 |    1.27 |
| `sqrt(a*a + b*b) * c - 1`: compiled       | 3.01 | 0.98 | 0.97 |  1.00 |    1.18 |
| `sqrt(a*a + b*b) * c - 1`: 6 kernel calls | 5.29 | 1.15 | 1.22 |  1.42 |    1.64 |
| `sum(a * b)`: JS loop                     | 0.77 | 0.83 | 0.88 |  0.88 |    0.89 |
| `sum(a * b)`: compiled                    | 2.74 | 0.30 | 0.13 |  0.19 |    0.22 |
| `sum(a * b)`: `dot` kernel                | 1.18 | 0.14 | 0.11 |  0.18 |    0.21 |

- **Per-call costs.** A compiled program costs about 30 ns per call, of which
  about 17 ns is inside WASM, where the VM sets up its scratch. A single kernel
  costs about 20 ns. At 16 elements a JS loop is still faster. Going by these
  costs, the crossover is around 30 elements, but that wasn't measured directly.
- **Throughput.** From 256 elements, `a * b + c` runs 2.8–5× faster than JS
  (2.8× for arrays that only fit in DRAM), and sums run 2.8–7× faster. `sqrt`
  limits the hypotenuse to 1.3×.
- **Fused versus chained.** On the longer expression, one compiled program beats
  a chain of kernel calls by 17–42% from 256 elements: temporaries stay in
  L1-sized blocks instead of streaming through full-length arrays.
- **Vector width.** Element-wise kernels use 8 v128 per loop iteration up to 32
  KiB per array (4096 f64) and 1 above that. The sweep in results/bench.md puts
  the crossover between 4096 and 8192 elements. Reductions always use 8
  independent accumulators: with 1, the add latency limited sums above the
  switch to 0.44 ns per element.
- **Not measured.** f32 throughput, other CPUs (x86 V8 lowers some simd128
  operations differently), and browsers.
