# Code and design guidelines

These repository guidelines apply when designing, implementing, reviewing, and
refactoring code. Use judgment about tradeoffs; existing code is evidence of
intent, not a requirement to preserve every detail.

## Responsibilities and architecture

- Give each function, class, and module a clear scope of responsibility. For
  example, in Rust, `vector.rs` gives the vector types JS's semantics,
  `kernels.rs` loops over arrays, `ops.rs` chooses the vector width, `vm.rs`
  validates and runs bytecode, and `memory.rs` decides how linear memory grows;
  `crates/wasm` only exports them over linear-memory offsets. In TypeScript,
  `expr.ts` builds the expression graph, `compiler.ts` lowers it to bytecode,
  `program.ts` runs bytecode, `array.ts` owns an allocation, `cohort.ts` frees
  those of forgotten arrays, `heap.ts` owns the instance's memory, and
  `index.ts` is the API.
- Search for existing implementations and related abstractions before adding
  code. Always consider reusability and where behavior belongs. Keep a helper
  local when its responsibility is local; share it when it has a coherent role
  across callers.
- Use classes for encapsulated state, identity, lifecycle, or meaningful
  behavior. Use functions for stateless operations.
- A private method that doesn't use `this` is a stateless operation: write it as
  an unexported function in the class's module, below the class.
- Introduce interfaces at meaningful boundaries or useful substitution points,
  as `Element` and `Vector` are for the element types and widths. A hypothetical
  future implementation alone needs stronger justification.
- A stable domain-facing API can justify a thin delegating wrapper, provided its
  purpose is clear. Do not remove such a wrapper merely because it delegates.

## Functions and readability

- Prefer small, focused functions with intentional names. A single caller does
  not prevent extraction: naming a meaningful operation or clarifying its scope
  is sufficient. Avoid arbitrary function-length limits.
- Use whitespace deliberately to separate logical sections within a function,
  such as preparation, computation, side effects, and the result. Keep closely
  related statements together.
- Avoid chained calls with large inline function bodies. Extract substantial
  callbacks into named functions so the overall operation stays easy to follow.
- Use domain terminology consistently: an expression, a program, its bytecode
  and listing, a block, a register, a temporary, an accumulator, wide and narrow
  vectors. Comments should explain non-obvious constraints, algorithms, units,
  external behavior, or implementation tradeoffs. Document public contracts
  where callers need that information.

## Idioms

The shared lint configuration allows each of these, so that the code says what
it means rather than what a rule asks for. The linter doesn't choose between
them: the author does.

- Check for a missing value with `== null` or `!= null`, which match both null
  and undefined. Compare strictly only where the two mean different things.
- Write a default for a nullable value as `a ?? b`. Use `a || b` only where ''
  or 0 is meant to be replaced too, and then say so.
- Index an array where the index is known to be in range. Use `.at()` where it
  may not be, and handle the undefined.
- Fix what the linter reports rather than suppressing it. Where the rewrite that
  a rule asks for reads worse, keep the code, with a disable directive that
  gives the reason. A directive that no longer suppresses anything is itself an
  error.

## Semantics

- Element-wise results must match the same JS operations under `Object.is`.
  Every bit matters, including the sign of zero, except that all NaNs compare
  alike. `min` and `max` follow `Math.min` and `Math.max`, `sqrt` follows
  `Math.sqrt`, and nothing uses FMA. `mulAdd` rounds twice. For `f32`, every
  intermediate and every constant is rounded as `Math.fround` rounds it. For
  `i32`, every result wraps as `| 0` wraps it, and products are `Math.imul`'s.
- Operations belong to families of element types: `div` and `sqrt` to the
  floats, the bitwise operations and shifts to the integers. `Expr`, the kernels
  and `vm_compile` each reject the other family's.
- The compiler's transformations never change results. Fusion merges a multiply
  only into an instruction that rounds, or wraps, twice as the originals did,
  and only when nothing else uses the product. Only the final instruction writes
  `out`, so an output may alias an input.
- Sums accumulate per lane, in wide vectors at either width, and the VM's blocks
  are whole wide vectors, so a sum depends only on the length and the element
  type. Keep it so: a sum that changes with the wide limit or the block size is
  a bug, which `test/reductions.test.ts` checks.
- The bytecode's format and opcodes are shared by `source/opcodes.ts` and
  `crates/core/src/vm.rs`, as are the status codes and their messages. Change
  them together, and bump `VERSION` and `VM_VERSION` with a change of format.
- `vm_compile` validates a program once: its element type, every register and
  accumulator, that no instruction writes a constant, that each opcode is of the
  type's family, each shift's count, and that an integer program's constants are
  exact. Running it validates nothing more.

## Encapsulation and API design

- Prefer private fields and method-style accessors, especially when access
  performs computation, validation, caching, or other logic.
- Use `readonly` on class fields that aren't reassigned, and in the types of
  exported constants, which importers share. Leave it off interface and type
  members, parameters, return types, and a class field's type:
  `snovader/no-readonly-types` reports it there.
- Arrays and programs own WASM resources. Each frees them with `free()` and
  `Symbol.dispose`, and a FinalizationRegistry frees them if they're forgotten.
  A new resource follows the same pattern. Arrays share registrations in
  cohorts, by `source/cohort.ts`: a registration and its `unregister()` cost
  about 100 ns, more than twice the rest of creating and freeing a short array.
  A registration without a token, never unregistered, only moves that cost to
  the finalizer, and holds its memory until the event loop turns. A cohort of
  one costs more than a registration, and a new WeakRef 300 ns in a synchronous
  loop, as `results/array-cohorts.txt` says: arrays that can't share are
  registered alone, and the open cohort is let go by a microtask.
- A view of linear memory is detached when the memory grows, which any
  allocation may do. Code that keeps a view checks it before use, as `Heap` and
  `SimdArray.view()` do. Don't read `memory.buffer` on every call: V8's getter
  costs about 10 ns, more than a short kernel.
- Decide failure behavior explicitly for each API. Arrays of another length
  throw a `RangeError`, of another element type a `TypeError`, and use after
  `free()` an `Error`. An operation of another family of element types throws a
  `TypeError`, and an `i32` constant out of range a `RangeError`: out of −2^31
  to 2^32 − 1, or for `min` and `max`, which compare it before it wraps, out of
  −2^31 to 2^31 − 1. Document and test the choice.
- Don't recheck at runtime what documented usage or the types already guarantee.
  Enforce correctness at the boundary that owns it: the TypeScript API checks
  what callers pass, and `vm_compile` checks bytecode.

## Rust and WebAssembly

- The crates build on the nightly in `rust-toolchain.toml`, for `std::simd`.
  Kernels are generic over `Element` and `Vector`, or `FloatVector` and
  `IntVector` for a family's own operations, and `ops.rs` instantiates them at
  both widths: `Simd<f64, 16>` and `Simd<f64, 2>`, `Simd<f32, 32>` and
  `Simd<f32, 4>`, `Simd<i32, 32>` and `Simd<i32, 4>`. The VM reaches a family's
  instructions through `VmElement`.
- For floats, `vector.rs` uses `float_minimum_maximum` lane by lane. LLVM
  vectorizes those calls in the release build. When changing the nightly or
  optimization level, check for `f32x4.min`, `f32x4.max`, `f64x2.min` and
  `f64x2.max` as in `results/float-min-max.txt`.
- `crates/core` is tested natively, with `cargo test`, and compiles to
  `wasm32-unknown-unknown` with `simd128`. `crates/wasm` exports `extern "C"`
  functions over linear-memory offsets, without wasm-bindgen, and keeps no logic
  of its own beyond the scratch buffers and the global allocator. The allocator
  is talc with 256 free lists. Its `Source` grows memory by the policy of
  `memory.rs` and extends the last heap when the new pages follow it. The policy
  is tested natively and the allocator through `test/memory.test.ts`.
  `results/talc.txt` compares the module size, timings and memory use with
  different numbers of free lists.
- The release profile's panics are `immediate-abort`: a panic traps without a
  message, which nothing in JS could read, and the module has no formatting
  code. The std that the toolchain ships formats a panic's message whatever the
  profile says, so `scripts/build-wasm.ts` builds std too, with
  `-Z build-std=std,panic_abort`, from the toolchain's `rust-src`. A release
  build of the wasm crate without that flag fails, since the shipped `core` has
  another panic strategy. The profile strips the module's custom sections too,
  among them the functions' names. `results/module-size.txt` has the module's
  size before and after, 142,282 and 129,162 bytes, and what its code is for.
  `Program::run_with` was larger on the built std, and no faster or slower in
  steady calls, by `results/immediate-abort-calls.txt`: with a trap in place of
  a panic's call, the compiler emitted the fill of the constants' blocks twice,
  around the bounds check of `Registers::set`. Without the check each copy is
  smaller than it was before, the module is 126,233 bytes, and a first run takes
  as long as before, by `results/unchecked-registers.txt`. Of the steady calls,
  six compiled programs on 1 and 16 elements take 0.90× to 0.97× the time of
  before, and the rest the same, by `results/unchecked-registers-calls.txt`.
- V8 compiles a WebAssembly function lazily, and whole, on its first call, so
  what's inlined into an export is compiled on its first call even if the call
  doesn't run it. `Program::run_with` is `#[inline(never)]`, one function per
  element type and width, for that: `results/cold-start.txt` has a first run
  before and after. Splitting the kernels' loops out too made first calls faster
  still but steady calls slower, by the figures in pull request 6's description,
  whose runs aren't in `results/`. Check a change of what's inlined on both
  counts, each with both builds. `yarn bench:cold-start` takes each build's
  checkout with `--checkout`. For the steady calls, `yarn bench:builds` times
  both builds in one process with benk's `compareBuilds()`. It takes each
  checkout's `benchmarks/build-groups.ts` with `--base` and `--head`, which
  makes the groups from that checkout's library, with its own copies of the
  groups and the inputs, so that the builds share no call site's feedback. Its
  JS loops are the controls. Base and its A/A copy run one function, which V8
  optimizes sooner than head's, so the script warms up for 40 rounds of 5 ms:
  with benk's 10, two JS loops took 3.3× and 4.1× as long in head, whichever
  build was head, by `results/unchecked-registers-calls.txt`.
- Linear memory grows by half its size, up to 64 MiB, and by less when the
  memory can't take that, down to the request. In V8 a grow sets the access of
  every page from the memory's start, and on macOS that costs more with each
  earlier grow that pages were written between, not with the memory's size.
  Growing by each request made a fill of 512 MiB in arrays of 64 KiB take 514
  ms, where the policy takes 65 ms. What matters is the count of grows, which
  the policy keeps under 80 up to 4 GiB; the step bounds the memory held beyond
  the arrays. `yarn bench:allocation` times first allocations and gives the
  memory that they leave, in `results/allocation.txt`. Change the policy only
  with a new measurement.
- Each `unsafe` block has a `SAFETY` comment that says which invariant makes it
  sound.
- For element-wise operations, wide vectors (8 v128 per loop iteration) are
  faster on arrays in L1, and narrow ones (1) on arrays in L2 and beyond.
  Whether a call's arrays are in L1 depends on what ran before it, not only on
  their size, and the switch can only see the size. The default, 32 KiB per
  array, is where wide vectors stop winning on arrays in L1, as measured on an
  Apple M2 Pro by `yarn bench:width`, which times both cases. Change it only
  with a new measurement, and record it in `results/`.

## CPU, memory, and measurement

- Design for CPU and memory efficiency from the outset. Avoid unnecessary
  copies, allocations, loops, conversions, and repeated computation. A call's
  overhead in JS counts as much as its loop in WebAssembly: at 16 elements, a
  compiled program's call costs more than a JS loop's whole work.
- Keep a call's path in JS small, as V8 compiles it. V8 inlines about 920 bytes
  of bytecode into an optimized function, and what doesn't fit stays a call:
  throw from functions of their own, take a view of memory once per call, and
  give each count of arguments a function of its own, as `program.ts` does for
  `run`. A rest array costs nothing while it's only read at constant indices;
  passing it on, or a loop's variable index, allocates it on every call. Check a
  change with the heap column of `yarn bench:overhead`, and with
  `--trace-turbo-inlining`.
- Benchmarks run on benk, but for `benchmarks/cold-start.ts`. benk interleaves
  and rotates the variants and adds an A/A copy. Each JS loop is a
  `compiledCopy()`, with type feedback of its own, and takes its arrays as
  parameters. Each variant takes its inputs in turn with `inTurn()`, so that V8
  doesn't compile a call for one constant array. Check that every variant
  computes the same result before it's timed, as the benchmarks do.
- A variant's `run` is compiled for its group, by `operandsCall()` and
  `pairCall()` of `benchmarks/inputs.ts`. Closures of one function share their
  call sites' feedback, so groups that call a different function from the same
  arrow function leave each other's calls in a lower tier: the JS loops ran 4×
  slower at 4,096 elements, in every round, until each group's `run` was
  compiled apart.
- Growing a `WebAssembly.Memory` whose `buffer` was read detaches it, which in
  Node 26 switches off V8's `ArrayBufferDetaching` protector for the rest of the
  process, and slows typed-array code. Any process that grows the library's
  memory has it off, so the benchmarks' JS loops run as an application's would.
  Say so where a comparison with JS depends on it.
- For performance changes, compare actual behavior before and after. Report the
  workload, results, machine, Node version, and limitations; distinguish
  measured results from expectations. Interleave variants in one process rather
  than comparing runs, since other processes' load moves medians.

## Refactoring and language evolution

- Before undertaking a broader refactor discovered during a task, propose it to
  the user. Show concrete evidence of the problem, the proposed design, affected
  scope, benefits, and costs. Wait for a decision before implementing that
  broader change. Routine local structuring within the agreed task can proceed.
- Consider current language and platform capabilities. A built-in may replace
  custom code or a dependency when supported by the project's target runtimes
  and compatible with the required behavior.

## Tests

- Test the public API, not the implementation. Assert what a caller can observe:
  results, listings, and errors raised. The tests import the library by its
  package name, `lanewise`.
- Write tests with hypotes, which has Vitest's `describe`, `it` and `expect` on
  Node's test runner. Compare arrays of numbers with `expectSameElements`, of
  `test/expectations.ts`, which compares with Object.is: `toStrictEqual` doesn't
  tell −0 from 0. Compare single numbers with `toBe`.
- Prefer property tests, with `it.prop` of `hypotes/fast-check`. The reference
  is `ScalarExpr`, of `test/reference.ts`, which applies JS's own operations to
  each element, to an `i32` constant as it is, unwrapped. The arbitraries, of
  `test/arbitraries.ts`, draw element types, expression trees of each type's
  operations, arrays with −0, NaN, infinities and subnormals or with the int32
  extremes, the integer constants that each operation takes, shift counts, block
  sizes and wide limits.
- Check that a property test fails against code that loses the property. A wrong
  fusion of `a - b * c`, float sums at the narrow width, an arithmetic `shru`, a
  saturating `i32` `abs`, and an `i32` `max` that wraps its constant before it
  compares all fail the properties. A generator whose cases rarely reach a
  pattern tests nothing: sample it with `fc.sample` and count.
- Restore the instance's wide limit after a test that changes it, with
  `afterEach`.
- `cargo test` covers the kernels and the VM natively, at both widths, against
  scalar references.
- Use meaningful test names and keep grouping shallow. Run the relevant code and
  checks, and state anything that could not be run.

## Package and runtime

- Node runs the TypeScript source as it is, by stripping its types, so use only
  erasable syntax, and import relative modules with their `.ts` extensions.
- The tests and benchmarks run with
  `node --no-strip-types --import @snovader/node-hooks/register`, whose hook
  strips the types with oxc, since Node's own stripping of a large module
  detaches an ArrayBuffer in Node 26.
- Name TypeScript files in kebab-case, as `vector-width.ts`. oxlint checks the
  files' names.
- `yarn build` bundles `source/index.ts` into `dist/index.js` with rolldown,
  writes `dist/lanewise.wasm` with `scripts/build-wasm.ts`, and the declarations
  with `tsrs -p tsconfig.dist.json`: TypeScript 7.0's `tsc` doesn't parse
  `import source`. `yarn build:wasm` rebuilds only the WASM module.
- `source/heap.ts` imports the module beside the bundle in its source phase,
  with `import source`, so importing the library needs `dist/lanewise.wasm`, as
  the tests and benchmarks do. The import is static, for an application's
  bundler to find, and external in rolldown's bundle, which keeps its specifier
  as written: `../dist/lanewise.wasm` is the same file from `dist/index.js` as
  from `source/heap.ts`. Bundled, rolldown would compile a hashed copy of it
  synchronously. Node parses the syntax and loads `.wasm` without a flag in
  24.12, the oldest that was tried, and not in 22. The module is compiled during
  the import rather than in `Lanewise.load()`, and the two together take as long
  as before, by `results/source-import.txt`.
- `Lanewise.load()` takes no module of a caller's. Nothing needed one but the
  benchmarks that compared builds, which compare checkouts now. Add an option
  when someone asks for it. So the bundle imports nothing of Node's, and
  rolldown's platform is `neutral`.
- The package's `exports` name the TypeScript source, which Node doesn't strip
  in `node_modules`, so the published package's `publishConfig` names the bundle
  and its declarations. The `lanewise-dist` condition resolves the package to
  the bundle in this repository too: `yarn test:dist` builds it and runs the
  tests against it.
- Pack and publish with Yarn, whose `publishConfig` replaces the `exports`:
  `prepack` builds the package and refuses npm.
- The library has no JS runtime dependencies. Adding one needs strong
  justification. The WebAssembly module pins the `talc` crate. When updating it,
  check `pages_for` and `ArrayBinning` in `crates/wasm/src/allocator.rs` against
  talc's chunk layout, including the trailing word, and the space needed for the
  first heap's free lists.

## Documentation

- `README.md` is for the library's users: what it is, its semantics, its API,
  the commands, and its performance. This file is for those who change it. Keep
  each fact in one of them.
- Say why, not only what. Write short sentences, one idea in each.
- State only what was checked. A measurement names its machine, its version of
  Node, and the runs that it's from, and its output goes in `results/`.
- A change to the API changes the README in the same change.
- oxfmt wraps Markdown's prose at 80 columns and aligns its tables, but leaves
  fenced code as it's written.

## Formatting

- Follow the formatter and compiler configurations. oxfmt sets four-space
  indentation, single quotes, semicolons, no trailing commas, and contextual
  line widths. rustfmt wraps Rust at 120 columns. Intentional whitespace and
  readable structure still require judgment after automatic formatting.
- The TypeScript configurations extend the shared ones of `@snovader/tsconfig`
  and `@snovader/oxc-config`, from the repository `snovader/tooling`. This
  repository's own files keep only what's particular to it: the paths that the
  tools ignore, the WebWorker lib for WebAssembly's types, which @types/node
  leaves out, the shared rules for tests on hypotes, and the ban on imports of
  parent directories. Change a setting that suits any project in the shared
  package instead.
- `@snovader/oxc-config` loads only on Node 26 or later, so the format and lint
  checks need Node 26.

## Repository commands

- Run the checks from the repository's root: `yarn format:check`,
  `yarn lint:check`, `yarn typecheck`, and `yarn test`, which runs
  `cargo test -p lanewise-core` and then the hypotes tests. Rebuild with
  `yarn build` or `yarn build:wasm` first after changing Rust. Run
  `yarn test:dist` after changing the build or the package's exports.
- For Rust, run `cargo fmt --all -- --check`,
  `cargo clippy -p lanewise-core --all-targets -- -D warnings`, and, for the
  WebAssembly crate,
  `cargo clippy -p lanewise-wasm --target wasm32-unknown-unknown -- -D warnings`.
  `.cargo/config.toml` turns on simd128 for wasm32, unless `RUSTFLAGS` is set,
  even to nothing: the wasm crate then refuses to compile.
- CI runs these checks: `.github/workflows/ci.yml` runs the Node checks, the
  Rust checks, and the tests on Ubuntu, macOS and Windows, on Node 24 and 26.
  Its `Checks` job passes when every other job passed, and the main branch's
  ruleset requires it.
- Dependabot updates the actions and the npm packages daily, as
  `.github/dependabot.yml` says, and `.github/workflows/dependabot.yml` approves
  its pull requests and turns on auto-merge.
- `.github/workflows/release.yml` publishes the package to npm when a release is
  published on GitHub, whose tag names the version in `package.json`, as
  `v1.2.3`. It runs CI on the tag first, and publishes from the `npm`
  environment with npm's trusted publishing.
- `yarn bench`, `yarn bench:overhead` and `yarn bench:width` run the benchmarks,
  with benk's options after them, such as `--sample-ms 5` or `--filter`.
  `yarn bench:cold-start` isn't on benk, whose warm rounds can't time a first
  call: it runs fresh processes, and takes only `--runs` and `--checkout`.
  `yarn bench:builds` takes two checkouts' `benchmarks/build-groups.ts` with
  `--base` and `--head`, and benk's options.
- `yarn typecheck` checks the types with `tsrs --fast`, a Rust port of
  TypeScript 7 in beta, and oxlint runs its type-aware rules through tsrs's
  `tsrs-lint`.
- Yarn installs a version of a package only a day after it's published.
  `.yarnrc.yml` exempts `hypotes` and `@snovader/*`, the owner's own packages,
  with `npmPreapprovedPackages`. benk is one of them, `@snovader/benk`.
