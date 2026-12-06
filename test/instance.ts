// The instance that a test file's tests share. node:test runs each test file
// in a process of its own, so each file loads the module once.
import { PortableSimd } from 'portable-simd';

export const simd = await PortableSimd.load();

/** The default of `setWideLimitBytes()`, which tests that change it restore */
export const DEFAULT_WIDE_LIMIT = 32 * 1024;

/** Limits that make every array narrow, the default, and every array wide */
export const WIDE_LIMITS = [0, DEFAULT_WIDE_LIMIT, Number.POSITIVE_INFINITY];
