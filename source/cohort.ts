// The safety net that frees arrays forgotten without free(), registered with
// a FinalizationRegistry in cohorts of consecutive arrays.

import type { Heap } from './heap.ts';

/** The most arrays in one cohort */
const CAPACITY = 32;

/**
 * A cohort takes no more arrays once its arrays hold this many bytes. An
 * array that isn't freed holds its cohort, so while it's kept, it keeps at
 * most this many bytes of the forgotten arrays beside it from being freed.
 */
const MAX_BYTES = 16 * 1024;

/**
 * An array of more bytes is registered alone. Two of them can't share a
 * cohort, and a cohort of one costs more than a registration.
 */
const MAX_SHARED_BYTES = MAX_BYTES / 2;

/**
 * What frees an array's allocation if the array is forgotten: a cohort it
 * shares, or a registration of its own.
 */
export interface Registration {
    /** Takes a slot for an allocation, and returns its index. */
    add(pointer: number, bytes: number): number;
    /** Frees the allocation in `slot`, which must not have been freed. */
    free(slot: number): void;
}

/**
 * The allocations of a cohort's arrays, which the registry holds and frees
 * once the cohort is unreachable. A slot's pointer is 0 unless an array that
 * hasn't been freed holds it: `alloc` never returns 0. The arrays grow as
 * slots are taken: two filled arrays of 32 took 150 ns for each cohort, more
 * than a registration.
 */
class Slots {
    readonly heap: Heap;
    readonly pointers: number[] = [];
    readonly bytes: number[] = [];

    constructor(heap: Heap) {
        this.heap = heap;
    }
}

const cohorts = new FinalizationRegistry<Slots>(releaseSlots);
const lones = new FinalizationRegistry<Lone>(releaseLone);

/**
 * Arrays created one after another, which share one registration: a
 * registration and its `unregister()` cost about 100 ns, more than twice the
 * rest of creating and freeing a short array. Each array holds its cohort, so
 * the cohort is unreachable once every array of it that wasn't freed is
 * unreachable, and the registry then frees those arrays. An array that's
 * freed lets go of it.
 *
 * Once all its arrays are freed, the open cohort takes new ones in their
 * slots, and a closed one unregisters, so that arrays that are freed cost the
 * registry nothing in the end.
 */
class Cohort implements Registration {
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
        cohorts.register(this, this.#slots, this.#slots);
    }

    /** Whether an array of `bytes` may join; an empty cohort takes any. */
    admits(bytes: number): boolean {
        return (
            this.#count === 0 ||
            (this.#count < CAPACITY && this.#bytes + bytes <= MAX_BYTES)
        );
    }

    add(pointer: number, bytes: number): number {
        const slot = this.#count;
        this.#slots.pointers[slot] = pointer;
        this.#slots.bytes[slot] = bytes;
        this.#count = slot + 1;
        this.#live++;
        this.#bytes += bytes;
        return slot;
    }

    free(slot: number): void {
        const slots = this.#slots;
        slots.heap.free(slots.pointers[slot], slots.bytes[slot]);
        slots.pointers[slot] = 0;
        this.#live--;
        if (this.#live === 0) {
            this.#empty();
        }
    }

    /**
     * Takes no more arrays: the instance has opened another cohort, or the
     * job that opened this one has ended.
     */
    close(): void {
        this.#open = false;
        if (this.#live === 0) {
            cohorts.unregister(this.#slots);
        }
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
            cohorts.unregister(this.#slots);
        }
    }
}

/**
 * The registration of an array of more than `MAX_SHARED_BYTES`, which has one
 * of its own, and which the registry holds and frees once the array is
 * unreachable.
 */
class Lone implements Registration {
    readonly #heap: Heap;
    #pointer = 0;
    #bytes = 0;

    constructor(heap: Heap, array: object) {
        this.#heap = heap;
        lones.register(array, this, this);
    }

    add(pointer: number, bytes: number): number {
        this.#pointer = pointer;
        this.#bytes = bytes;
        return 0;
    }

    free(): void {
        lones.unregister(this);
        this.release();
    }

    release(): void {
        this.#heap.free(this.#pointer, this.#bytes);
    }
}

/**
 * The registrations of one instance's arrays. The open cohort is held until
 * the job that opened it ends, when a microtask closes it, so that the arrays
 * forgotten in it are freed even if no array is created after them. A WeakRef
 * would keep it as long, as V8 keeps a WeakRef's target until the job ends,
 * but a new WeakRef took 300 ns in a synchronous loop.
 */
export class Cohorts {
    readonly heap: Heap;
    #open: Cohort | null = null;
    readonly #endJob = (): void => {
        this.#open?.close();
        this.#open = null;
    };

    constructor(heap: Heap) {
        this.heap = heap;
    }

    /**
     * The registration for a new array of `bytes`, which must then add its
     * allocation to it.
     */
    registrationFor(array: object, bytes: number): Registration {
        if (bytes > MAX_SHARED_BYTES) {
            return new Lone(this.heap, array);
        }
        const cohort = this.#open;
        if (cohort != null && cohort.admits(bytes)) {
            return cohort;
        }
        return this.#replace(cohort);
    }

    #replace(previous: Cohort | null): Cohort {
        if (previous == null) {
            queueMicrotask(this.#endJob);
        } else {
            previous.close();
        }
        const cohort = new Cohort(this.heap);
        this.#open = cohort;
        return cohort;
    }
}

function releaseSlots({ heap, pointers, bytes }: Slots): void {
    for (let slot = 0; slot < pointers.length; slot++) {
        if (pointers[slot] !== 0) {
            heap.free(pointers[slot], bytes[slot]);
        }
    }
}

function releaseLone(lone: Lone): void {
    lone.release();
}
