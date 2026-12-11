// Times compiled expressions and single kernels against JS loops over
// Float64Arrays, at lengths from 16 elements to 8 MiB per array.
//
// Run: yarn bench, with benk's options after it, such as --sample-ms 5.
import { bench } from '@snovader/benk';
import { Lanewise } from 'lanewise';
import { EXPRESSION_GROUPS } from './expression-groups.ts';
import { freeSets, inputSets } from './inputs.ts';

const LENGTHS = [16, 256, 4096, 65_536, 1_048_576];

const simd = await Lanewise.load();

const sets = LENGTHS.map(length => inputSets(simd, length));
const groups = EXPRESSION_GROUPS.flatMap(group =>
    LENGTHS.map((length, i) => group(simd, sets[i], length))
);

await bench(groups);

for (const set of sets) {
    freeSets(set);
}
