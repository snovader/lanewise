// The safety net that frees arrays forgotten without free(), registered with
// a FinalizationRegistry in cohorts of consecutive arrays.

import type { Heap } from './heap.ts';

/** The most arrays in one cohort */
const CAPACITY = 32;

/**
 * A cohort takes no more arrays once its arrays hold this many bytes, so that
 * a forgotten array keeps at most about this much memory of other forgotten
 * arrays from being freed. An array of more bytes has a cohort of its own:
 * its allocation costs more than a registration then.
 */
const MAX_BYTES = 64 * 1024;

/**
 * The allocations of a cohort's arrays, which the registry holds and frees
 * once the cohort is unreachable. A slot's pointer is 0 unless an array that
 * hasn't been freed holds it: `alloc` never returns 0.
 */
class Slots {
    readonly heap: Heap;
    readonly pointers: number[] = new Array<number>(CAPACITY).fill(0);
    readonly bytes: number[] = new Array<number>(CAPACITY).fill(0);

    constructor(heap: Heap) {
        this.heap = heap;
    }
}

const registry = new FinalizationRegistry<Slots>(release);

/**
 * Arrays created one after another, which share one registration: a
 * registration and its `unregister()` cost about 100 ns, six times what
 * `alloc` and `dealloc` cost. Each array holds its cohort, so the cohort is
 * unreachable once every array of it that wasn't freed is unreachable, and
 * the registry then frees those arrays. An array that's freed lets go of it.
 *
 * Once all its arrays are freed, the open cohort takes new ones in their
 * slots, and a closed one unregisters, so that arrays that are freed cost the
 * registry nothing in the end.
 */
export class Cohort {
    readonly #slots: Slots;
    /** Slots taken since the cohort was last empty */
    #count = 0;
    /** Arrays not freed yet */
    #live = 0;
    /** Bytes of the arrays in the taken slots */
    #bytes = 0;
    #open = true;

    constructor(heap: Heap) {
        this.#slots = new Slots(heap);
        registry.register(this, this.#slots, this.#slots);
    }

    /** Whether an array of `bytes` may join; an empty cohort takes any. */
    admits(bytes: number): boolean {
        return (
            this.#count === 0 ||
            (this.#count < CAPACITY && this.#bytes + bytes <= MAX_BYTES)
        );
    }

    /** Takes the next slot for an allocation, and returns its index. */
    add(pointer: number, bytes: number): number {
        const slot = this.#count;
        this.#slots.pointers[slot] = pointer;
        this.#slots.bytes[slot] = bytes;
        this.#count = slot + 1;
        this.#live++;
        this.#bytes += bytes;
        return slot;
    }

    /** Frees the allocation in `slot`, which must not have been freed. */
    free(slot: number): void {
        const slots = this.#slots;
        slots.heap.free(slots.pointers[slot], slots.bytes[slot]);
        slots.pointers[slot] = 0;
        this.#live--;
        if (this.#live === 0) {
            this.#empty();
        }
    }

    /** Takes no more arrays: the instance has opened another cohort. */
    close(): void {
        this.#open = false;
    }

    /**
     * Every slot's pointer is 0 again, so the open cohort can take its slots
     * anew, and a closed one, which takes no more, needs no registration.
     */
    #empty(): void {
        if (this.#open) {
            this.#count = 0;
            this.#bytes = 0;
        } else {
            registry.unregister(this.#slots);
        }
    }
}

/**
 * The cohorts of one instance's arrays. The open cohort is held weakly, so
 * that the arrays forgotten in it are freed even if no array is created
 * after them.
 */
export class Cohorts {
    readonly heap: Heap;
    #open: WeakRef<Cohort> | null = null;

    constructor(heap: Heap) {
        this.heap = heap;
    }

    /** The cohort for a new array of `bytes`, which it must then add. */
    cohortFor(bytes: number): Cohort {
        const cohort = this.#open?.deref();
        if (cohort !== undefined && cohort.admits(bytes)) {
            return cohort;
        }
        return this.#replace(cohort);
    }

    #replace(previous: Cohort | undefined): Cohort {
        previous?.close();
        const cohort = new Cohort(this.heap);
        this.#open = new WeakRef(cohort);
        return cohort;
    }
}

function release({ heap, pointers, bytes }: Slots): void {
    for (let slot = 0; slot < CAPACITY; slot++) {
        if (pointers[slot] !== 0) {
            heap.free(pointers[slot], bytes[slot]);
        }
    }
}
