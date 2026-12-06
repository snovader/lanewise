import { relative } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'hypotes';
import { PortableSimd, type WasmSource } from 'portable-simd';

/** The module that `yarn build` writes */
const MODULE = new URL('../dist/portable_simd.wasm', import.meta.url);

async function sumWith(wasm: WasmSource): Promise<number> {
    const simd = await PortableSimd.load({ wasm });
    using a = simd.from([1, 2, 3]);
    return simd.sum(a);
}

describe('load', () => {
    it('reads the module from a URL, a URL string or a file path', async () => {
        const path = fileURLToPath(MODULE);

        expect(await sumWith(MODULE)).toBe(6);
        expect(await sumWith(MODULE.href)).toBe(6);
        expect(await sumWith(path)).toBe(6);
        // Relative paths resolve against the working directory, as fs's do
        expect(await sumWith(relative(process.cwd(), path))).toBe(6);
    });
});
