# lanewise

Array expressions for Node, evaluated by Rust `std::simd` kernels compiled to
WebAssembly (simd128). Arrays live in WASM linear memory, so kernels read and
write them without copies. Expressions are compiled once into bytecode for a
small vector VM. The VM runs it block by block over the arrays and fuses
multiplies into adds, subtracts and sums.

```ts
import { Lanewise } from 'lanewise';

const simd = await Lanewise.load();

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

const pixels = simd.from(new Int32Array([0x11223344, -1])); // an i32 array
const alpha = simd.compile(p => p.shru(24).mul(3).add(1), { dtype: 'i32' });
alpha.run(simd.i32(2), pixels); // wraps like (Math.imul(p >>> 24, 3) + 1) | 0
```

## Semantics

- **Element-wise results match JS under `Object.is`.** This distinguishes −0
  from +0 and treats all NaNs as equal. The bit pattern of a NaN result is
  unspecified. Like `Math.min` and `Math.max`, `min` and `max` return NaN if
  either operand is NaN and order −0 before +0. `sqrt` follows `Math.sqrt`.
  Nothing uses FMA. `mulAdd(b, c)` is `x * b + c`, rounded twice. For `f32`
  arrays, every intermediate result and constant is rounded as if by
  `Math.fround`.
- **`i32` wraps.** Every operation gives what the JS expression gives on int32
  values: `add` is `(a + b) | 0`, `sub` `(a - b) | 0`, `mul` `Math.imul(a, b)`,
  `neg` `-a | 0` and `abs` `Math.abs(a) | 0`, so the minimum negates to itself.
  `min` and `max` are `Math.min` and `Math.max`, and `mulAdd(b, c)` is
  `(Math.imul(x, b) + c) | 0`. A constant from 2^31 to 2^32 − 1 wraps, as `| 0`
  wraps it, which gives what JS gives for every operation but `min` and `max`,
  so those two reject it. The bitwise operations are JS's `&`, `|`, `^` and `~`,
  and the shifts `<<`, `>>` and `(a >>> n) | 0`, with the count masked to 0–31
  as JS masks it.
- **Each operation belongs to its types.** `div` and `sqrt` are for `f64` and
  `f32` only, and the bitwise operations and shifts for `i32` only. Any other
  use throws a `TypeError`.
- **Float sums are accumulated per vector lane.** They are deterministic for a
  given length and element type. They may differ from a sequential JS loop in
  the last bits. An `i32` sum wraps, as `s = (s + a[i]) | 0` does, and wrapping
  addition doesn't depend on the order, so it equals the sequential loop's. A
  sum is returned as a number either way.
- **Fusion never changes results.** A multiply merges into an add, a subtract or
  a sum only when nothing else uses the product. The fused instruction rounds
  twice, or for `i32` wraps twice, like the original operations.
- **The output may alias an input.** Only the final instruction writes `out`.

## API

`Lanewise.load()` instantiates the package's module. The library imports it in
its source phase, with `import source`: the runtime loads it with the library,
or an application's bundler does, and every instance shares the compiled module.
The library uses no API of Node's own. Each instance has its own linear memory,
and arrays and programs belong to the instance that created them. Passing an
array to another instance, or to its programs, throws a `TypeError`.

Arrays (`SimdArray<'f64' | 'f32' | 'i32'>`):

- `simd.f64(n)`, `simd.f32(n)` and `simd.i32(n)` allocate zero-filled arrays.
  `simd.from(values, dtype?)` copies values in. Without `dtype`, a
  `Float32Array` gives an `f32` array, an `Int32Array` an `i32` array, and other
  values an `f64` array. The result's type says so, and is `SimdArray` for an
  `ArrayLike` that may be either. `from` writes each element once, without
  zeroing the array first. An `ArrayLike` whose `length` changes between reads,
  or whose elements grow the instance's memory as they're read, as a getter that
  allocates an array does, leaves the elements beyond what was copied
  unspecified. A view of the instance's own memory, such as another array's
  `view()` or a subarray of one, is copied whole, though allocating the copy may
  grow the memory. It's copied as `set()` copies it without a grow, by its own
  offset and length: a `byteOffset` or `length` property of a subclass or the
  instance isn't read for this. If copying throws, as an element's getter may,
  `from` frees the new array at once and throws the error.
- A length that isn't a non-negative integer throws a `RangeError`, as does an
  array that linear memory can't hold. A wasm32 memory holds at most 4 GiB.
- An allocation that needs more memory grows it by half its size, up to 64 MiB,
  or by less near its limit, so that many allocations take few grows. The memory
  can hold that much beyond the arrays, and never shrinks: a freed array's
  memory serves later allocations.
- `view()` returns a typed array over the elements. Get a new view after any
  allocation, because growing the memory detaches old views. `toArray()` copies
  the elements out. `set` and `fill` write elements, converted as the typed
  array converts them: an `i32` array truncates and wraps, as `| 0` does.
- `free()` or `using` releases an array. A FinalizationRegistry frees arrays
  that are forgotten, but only eventually: after a garbage collection, once the
  event loop turns, and so never during a synchronous loop. Arrays created one
  after another share a registration, up to 32 arrays or 16 KiB, so a forgotten
  array is freed only once those created beside it are freed or forgotten too.
  An array that's kept keeps up to 16 KiB of the forgotten arrays beside it from
  being freed, for as long as it's kept. An array of more than 8 KiB has a
  registration of its own.

Expressions (`simd.compile(build, { dtype?, inputs?, block? })`):

- `build` runs once, on symbolic inputs. Arity comes from `build.length` unless
  you pass `inputs`.
- Element-wise operations of every type: `add`, `sub`, `mul`, `min`, `max`,
  `neg`, `abs`, `mulAdd` and `mulSub`. Of `f64` and `f32`: `div` and `sqrt`. Of
  `i32`: `and`, `or`, `xor`, `not`, and `shl(n)`, `shr(n)` and `shru(n)`, whose
  count `n` is a number. Building an operation of another type throws a
  `TypeError`.
- Operands are expressions or numbers. A number is rounded to a float type. In
  an `i32` program, it must be an integer from −2^31 to 2^32 − 1, wrapped as
  `| 0` wraps it, so that a mask such as `0xff000000` works. For `min` and
  `max`, it must be from −2^31 to 2^31 − 1: JS compares a number before it
  wraps, so `Math.max(x, 0x80000000) | 0` is −2^31, not `x`. Another number
  throws a `RangeError`.
- Returning an expression gives an `ElementwiseProgram`, run as
  `run(out, ...inputs)`. Returning `expr.sum()` gives a `ReductionProgram`, run
  as `run(...inputs)`, which returns a number.
- Equal subexpressions are computed once. `listing` shows the bytecode, for
  example `['out = muladd in0, in1, in2']`. A shift lists its count as its
  second operand, as in `out = shl in0, 3`.
- Programs hold WASM resources: `free()` them or use `using`. `run` is the
  program's own function, which needs no `this`: `const { run } = program`
  works, and keeps the program's resources while it's reachable.
- `block` is the largest number of elements per block, an integer from 0 to
  65,536. The default, 0, picks one that keeps the scratch blocks within 32 KiB.
  Other values throw a `RangeError`. The VM cuts a block longer than the arrays
  to their length, and rounds it up to whole wide vectors, of 16 `f64` elements
  or 32 `f32` or `i32`, so that a run's scratch blocks take at most a wide
  vector more than its arrays: with a block of 65,536, a run on 16 `f64`
  elements takes 16 per constant and temporary, not 65,536, and one on 17
  takes 32. Results, sums included, don't depend on the block.
- Scratch blocks are the instance's, one buffer for each element type, which
  every program's runs share, and which doesn't shrink, so a short run after a
  long one allocates nothing. A run whose blocks take more than 32 KiB, and that
  the buffer doesn't hold, takes smaller ones that it does, whole wide vectors
  of half its block at least, rather than grow it, since a buffer grown beside
  an array is moved, and holds both copies a while. Otherwise the buffer grows
  to twice its size, but no further than the program's blocks at their full
  size. If the memory can't grow, the run takes the largest blocks that the
  buffer holds or can grow to hold, down to a wide vector.

Single kernels: `add`, `sub`, `mul`, `min`, `max`, `neg`, `abs`, `mulAdd`,
`mulSub`, `sum` and `dot` for every type, `div` and `sqrt` for the floats, and
`and`, `or`, `xor`, `not`, `shl`, `shr` and `shru` for `i32`. A shift takes its
count after the arrays, as in `simd.shl(out, a, 3)`. A kernel of another type
throws a `TypeError`.

`setWideLimitBytes(bytes)` sets the array size up to which element-wise kernels
process 8 vectors per loop iteration. Larger arrays use 1 vector per iteration.
The default is 32 KiB. 0 makes every array narrow, and `Infinity` every array
wide. A negative number or NaN throws a `RangeError`.

## Design

- `crates/core` holds the kernels and the VM. Both are generic over the element
  type and the vector width (`Simd<f64, 16>` and `Simd<f64, 2>`, `Simd<f32, 32>`
  and `Simd<f32, 4>`, `Simd<i32, 32>` and `Simd<i32, 4>`) and are tested
  natively. The `Vector` trait has the operations of every type, `FloatVector`
  adds the floats' and `IntVector` the integers'.
- `crates/wasm` holds the `extern "C"` exports over linear-memory offsets. It
  doesn't use wasm-bindgen. Its allocator, talc, gets pages of linear memory
  according to the growth policy in `crates/core/src/memory.rs`.
- `source/` is the TypeScript API, which Node runs directly. `expr.ts` builds a
  hash-consed DAG. `compiler.ts` fuses instructions, orders operands to need
  fewer temporaries (Sethi–Ullman) and allocates registers with temporaries
  released at their last use.
- The VM evaluates a program over blocks: for each block of elements, it runs
  every instruction over the block. A block's temporaries stay in L1 (32 KiB of
  scratch by default), and dispatch costs once per instruction per block.
- Bytecode names its element type, and is validated once, by `vm_compile`: its
  registers, that each opcode is of the type's family, each shift's count, and
  that an `i32` program's constants are exact. One `vm_run` runs a program of
  any type, through a function of its own for each element type and width.
  Running needs no further validation.

## Commands

The build needs the nightly toolchain in `rust-toolchain.toml` (rustup installs
it). The library runs on Node 24.12 or newer, which loads WebAssembly by a
source phase import, and the development tools need Node 26.

```sh
yarn install
yarn build         # dist/: the bundle, its declarations and lanewise.wasm
yarn build:wasm    # dist/lanewise.wasm only
yarn test          # Rust unit tests, then hypotes' tests against a scalar reference
yarn test:dist     # yarn build, then the tests against the bundle
yarn typecheck     # tsrs
yarn lint:check    # oxlint, with type-aware rules through tsrs-lint
yarn format:check  # oxfmt
yarn bench         # benk: expressions against JS loops; benk's options follow
yarn bench:allocation # benk: first allocations, on fresh instances, against Float64Arrays
yarn bench:overhead # benk: loading, arrays, compiling, and calls on short arrays
yarn bench:width   # benk: wide against narrow vectors
yarn bench:cold-start # first calls, each in fresh processes; --runs, --checkout
yarn bench:builds  # benk: two checkouts' steady calls in one process; --base, --head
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
| `a * b + c`: JS loop                 | 1.46 | 1.27 |  1.22 | 5.13* |    1.26 |
| `a * b + c`: compiled                | 1.72 | 0.28 |  0.38 |  0.33 |    0.55 |
| `a * b + c`: `mulAdd` kernel         | 1.06 | 0.23 |  0.37 |  0.29 |    0.39 |
| `sqrt(a*a + b*b) * c - 1`: JS loop   | 1.77 | 1.55 |  1.50 | 5.23* |    1.55 |
| `sqrt(a*a + b*b) * c - 1`: compiled  | 2.94 | 0.97 |  0.96 |  1.00 |    1.20 |
| `sqrt(a*a + b*b) * c - 1`: 6 kernels | 4.97 | 1.15 |  1.18 |  1.44 |    1.63 |
| `sum(a * b)`: JS loop                | 1.19 | 0.96 | 4.05* | 4.15* |    0.92 |
| `sum(a * b)`: compiled               | 1.95 | 0.25 |  0.21 |  0.19 |    0.26 |
| `sum(a * b)`: `dot` kernel           | 1.14 | 0.19 |  0.20 |  0.19 |    0.26 |

\* The JS loop took about 4× as long as at other lengths, in every round of this
run, as when V8 leaves it in Maglev rather than Turbofan. benk's V8 report shows
that for the groups of 65,536 elements run on their own: the variant's call,
with the loop inlined into it, stays in Maglev with few long calls per round,
however many rounds warm it up. Other runs left other groups there. An
application whose loop runs rarely and long can meet the same, while the
library's times don't depend on V8's tiers.

- **Per-call costs.** At one element, a compiled program's call takes 28–38 ns,
  and a reduction's 31 ns, where a kernel's takes 13–17 ns and a JS loop's 5–8
  ns. A compiled `a * b + c` beats its JS loop from 24 elements, and the longer
  expression and `sum(a * b)` from between 32 and 48. The calls on 1 to 128
  elements are in [results/overhead.txt](results/overhead.txt). They predate the
  split of the VM by element type and width, which made a compiled `a * b + c`
  2–4% slower, a reduction 6% slower at one element and up to 2% at more, and
  left the longer expression within 3%, by the comparison of both builds in one
  process in [results/vm-split-calls.txt](results/vm-split-calls.txt).
- **Arrays.** Creating and freeing an `f64` array of 16 elements took 38–43 ns,
  against 136 ns for a `new Float64Array(16)`, and `from()` and `free()` 63–74
  ns. One registration with the FinalizationRegistry per array made them 131 and
  160 ns. `a * b + c` from and to Float64Arrays, with its four arrays created
  and freed in each call, took 487–569 ns at 16 elements, where it took 938–959,
  against 196–214 ns for the JS loop and 254–288 ns with arrays that are kept
  and filled with `set()`. Copying in and out then limited it. It took
  1.25–1.30× the JS loop's time from 1,024 to 2,048 elements, 1.4–1.5× at 3,072
  and 4,096, against the JS loop's fastest rounds, and 0.22× at 65,536. Arrays
  of more than 8 KiB, which are registered alone, took 0.97–1.02× the time they
  took. Both builds in [results/array-cohorts.txt](results/array-cohorts.txt)
  used dlmalloc.
- **Allocator.** Switching from dlmalloc to talc cut the WASM module from 93,065
  to 87,409 bytes (6.1%), or from 13,611 to 11,962 bytes with Brotli (12.1%). On
  the same M2 Pro with Node 24.24.0 and 26.15.0, the time from import through
  the first result of `a * b + c` fell by 3.2–3.5%. Creating and freeing one
  `f64(16)` took about 4 ns longer. Replacing arrays of 1–256 elements with 256
  arrays live took 23–25% less time. With a mix of array sizes, either allocator
  could hold more memory. The comparisons are in
  [results/talc.txt](results/talc.txt).
- **Throughput.** From 256 elements, compiled `a * b + c` runs 2.3–4.5× faster
  than JS's Turbofan loop, and sums 3.5–3.8× faster. `sqrt` limits the longer
  expression to 1.3–1.6×.
- **Fused versus chained.** On the longer expression, one compiled program beats
  a chain of kernel calls by 19–44% from 256 elements: temporaries stay in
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
- **First calls.** V8 compiles each WebAssembly function on its first call. In a
  fresh process, the first run of a compiled program took 0.33 ms, most of it
  compiling the VM's code for its element type and width. Each other element
  type or width costs 0.23–0.31 ms on its first run, and the first call of a
  kernel 0.14 ms. Before the VM was split by type and width, a first run took
  1.7 ms. Loading an instance takes about 0.9 ms and the first `compile()` 0.8
  ms. The medians of 20 processes are in
  [results/cold-start.txt](results/cold-start.txt).
- **First allocations.** With dlmalloc, filling a fresh instance with 512 MiB of
  arrays that are kept took 220 ms in arrays of 1 KiB and 65 ms in arrays of 64
  KiB, where growing the memory by each request took 2.66 s and 514 ms: in V8 on
  macOS, each grow costs more after many earlier ones. Linux and Windows weren't
  measured. Arrays of 1 MiB grew it in steps large enough already, and took
  51–56 ms either way. Against `new Float64Array`, arrays of 1 KiB took 0.8× as
  long in fills of 128 and 512 MiB, and the same within noise in a fill of 16
  MiB. Larger ones took 2.4–8× as long, as their zeroing writes every page,
  where a Float64Array's pages stay untouched until written. The memory held up
  to 55% more than the arrays after a fill of 16 or 128 MiB, and 13% after 512
  MiB; on macOS, pages that weren't written take no physical memory. The tables
  are in [results/allocation.txt](results/allocation.txt).
- **Copying in.** `from` doesn't zero an array before it copies into it. On
  memory that a freed array released, that made it take 0.67–0.75× as long from
  1,024 elements, and at 16 elements the difference was within noise. On the
  fresh pages of new instances, filling one with 256 arrays of 8,192 elements
  took 0.90× as long. Both builds were timed in 3 processes, in
  [results/from-uninit.txt](results/from-uninit.txt).
- **Detached buffers.** Growing the library's memory detaches its old buffer,
  which in Node 26 makes V8 check typed arrays for detachment in the rest of the
  process. The JS loops above ran with that, as they would in an application
  that uses the library.
- **Not measured.** f32 and i32 throughput, other CPUs (x86 V8 lowers some
  simd128 operations differently), and browsers.
