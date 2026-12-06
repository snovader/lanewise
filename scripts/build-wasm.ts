// Builds dist/portable_simd.wasm from crates/wasm, for wasm32 with simd128,
// which .cargo/config.toml turns on. A script rather than a shell command, as
// Yarn's shell runs `mkdir` and `cp` from the system, and Windows has neither.
import { spawnSync } from 'node:child_process';
import { copyFile, mkdir } from 'node:fs/promises';
import { join } from 'node:path';

const root = join(import.meta.dirname, '..');
const target = 'wasm32-unknown-unknown';

const cargo = spawnSync(
    'cargo',
    ['build', '--release', '-p', 'portable-simd-wasm', '--target', target],
    { cwd: root, stdio: 'inherit' }
);

if (cargo.error != null) {
    throw cargo.error;
}
if (cargo.status === 0) {
    const dist = join(root, 'dist');
    await mkdir(dist, { recursive: true });
    await copyFile(
        join(root, 'target', target, 'release', 'portable_simd.wasm'),
        join(dist, 'portable_simd.wasm')
    );
} else {
    process.exitCode = cargo.status ?? 1;
}
