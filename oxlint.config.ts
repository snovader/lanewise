import oxlint from '@snovader/oxc-config/oxlint';
import { defineConfig } from 'oxlint';

export default defineConfig({
    extends: [oxlint],
    ignorePatterns: ['.yarn', 'dist', 'target'],
    overrides: [
        {
            // node:test's `describe` and `test` return promises, which its
            // runner awaits
            files: ['test/**/*.test.ts'],
            rules: { 'typescript/no-floating-promises': 'off' }
        }
    ]
});
