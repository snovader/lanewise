import oxfmt from '@snovader/oxc-config/oxfmt';
import { defineConfig } from 'oxfmt';

export default defineConfig({
    ...oxfmt,
    ignorePatterns: [
        '.yarn',
        'dist',
        'target',
        // Yarn writes these in a format of its own
        '**/package.json'
    ],
    // This package by the name that it exports, after other packages
    sortImports: { ...oxfmt.sortImports, internalPattern: ['portable-simd'] }
});
