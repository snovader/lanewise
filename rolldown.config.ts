import { join } from 'node:path';
import { defineConfig } from 'rolldown';

/**
 * Bundles the package's entry point into `dist/index.js`, as it's published.
 * The package has no dependencies, so the bundle imports only the package's
 * own WASM module, `./lanewise.wasm`, by a source phase import.
 * `scripts/build-wasm.ts` writes the module beside it, and tsrs the
 * declarations, with `tsconfig.dist.json`.
 */
export default defineConfig({
    input: { index: join(import.meta.dirname, 'source/index.ts') },
    // The bundle uses no runtime's own modules or globals
    platform: 'neutral',
    // The import of the WASM module stays in the bundle, for the runtime to
    // load. Bundled, it would be compiled synchronously from a copy under a
    // hashed name. rolldown keeps an external specifier as it's written, and
    // `../dist/lanewise.wasm` names the same file from `dist/` as from `source/`
    external: [/\.wasm$/],
    output: {
        dir: join(import.meta.dirname, 'dist'),
        format: 'esm',
        // Empties it first, as `rm -rf dist` would, which Yarn's shell runs
        // from the system, and Windows doesn't have
        cleanDir: true
    }
});
