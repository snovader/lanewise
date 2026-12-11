// Times the steady calls of two builds of the library against each other in
// one process, with benk's compareBuilds(): each variant of base, of head, and
// of base's A/A copy is a group, whose rounds interleave the three.
//
// A build is a checkout of this repository, built with `yarn build:wasm`, with
// its dependencies installed. It's named by its benchmarks/build-groups.ts,
// which makes the groups from that checkout's library and module, with that
// checkout's copies of the groups and the inputs. A checkout from before that
// file takes a copy of it.
//
// Run: yarn bench:builds --base ../main/benchmarks/build-groups.ts
// --head benchmarks/build-groups.ts --processes 4, with benk's other options
// after them, such as --rounds or --filter.
import { argv } from 'node:process';
import { compareBuilds, type Group } from '@snovader/benk';

/**
 * 40 warm-up rounds of 5 ms, where benk's defaults are 10 of 1 ms. Base and
 * its A/A copy run one function, which V8 optimized sooner than head's, which
 * runs alone: with 10 rounds of 5 ms, and with 40 of 2 ms, the JS loops at
 * 4,096 elements took 3.3× and 4.1× as long in head as in base, whichever
 * build was head, and with a copy of base as head. With these, they took
 * 1.00×, as results/unchecked-registers-calls.txt says. An option on the
 * command line replaces its default here.
 */
const DEFAULTS = ['--sample-ms', '5', '--warmup-rounds', '40'];

/** A checkout's benchmarks/build-groups.ts */
interface Build {
    groups: Group[];
}

await compareBuilds((build: Build) => build.groups, {
    args: [...DEFAULTS, ...argv.slice(2)]
});
