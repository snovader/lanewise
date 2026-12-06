import oxlint from '@snovader/oxc-config/oxlint';
import hypotes from '@snovader/oxc-config/oxlint/hypotes';
import { defineConfig } from 'oxlint';

export default defineConfig({
    // The tests run on hypotes, whose rules see what they declare and expect
    extends: [oxlint, hypotes],
    ignorePatterns: ['.yarn', 'dist', 'target'],
    rules: {
        // The tests and benchmarks import the library by the name that
        // package.json's `exports` give it, `portable-simd`, rather than by
        // `../source/index.ts`
        'import/no-relative-parent-imports': 'error'
    }
});
