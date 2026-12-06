// Lowers an expression graph to VM bytecode: superinstruction fusion,
// scheduling and register allocation.

import type { Node, OpNode } from './expr.ts';
import { MAX_REGISTERS, Opcode, OPCODE_NAMES, VM_VERSION } from './opcodes.ts';

/** An instruction over graph nodes, before register allocation. */
interface Step {
    opcode: Opcode;
    /** The node this step computes; null for the root reduction. */
    node: Node | null;
    args: Node[];
}

export interface Bytecode {
    code: Uint32Array;
    /** Inputs, then the output for element-wise programs. */
    nArgs: number;
    nAccs: number;
    /** One line per instruction, for inspection and tests. */
    listing: string[];
}

const ELEMENT_OPCODES = {
    neg: Opcode.Neg,
    abs: Opcode.Abs,
    sqrt: Opcode.Sqrt,
    add: Opcode.Add,
    sub: Opcode.Sub,
    mul: Opcode.Mul,
    div: Opcode.Div,
    min: Opcode.Min,
    max: Opcode.Max
} as const;

/**
 * Compiles `root` over `nInputs` input arrays. An element-wise program
 * writes `root` to the array after the inputs; a reduction sums `root` into
 * accumulator 0.
 *
 * Fusion only merges a multiply into an add, subtract or sum when the
 * product has no other use, and the fused instructions round twice like the
 * originals, so it never changes results.
 */
export function compileGraph(
    root: Node,
    nInputs: number,
    reduction: boolean
): Bytecode {
    const uses = countUses(root);
    const steps = schedule(root, reduction, uses);
    return allocate(steps, root, nInputs, reduction);
}

function countUses(root: Node): Map<Node, number> {
    const uses = new Map<Node, number>();
    const visit = (node: Node): void => {
        const seen = uses.has(node);
        uses.set(node, (uses.get(node) ?? 0) + 1);
        if (!seen && node.kind === 'op') {
            node.args.forEach(visit);
        }
    };
    visit(root);
    return uses;
}

/** The single-use product feeding an add, subtract or sum, if any. */
function fusableProduct(node: Node, uses: Map<Node, number>): OpNode | null {
    return node.kind === 'op' && node.op === 'mul' && uses.get(node) === 1
        ? node
        : null;
}

/** Chooses the instruction for an op node, fusing a single-use product. */
function lower(node: OpNode, uses: Map<Node, number>): Step {
    const [x, y] = node.args as [Node, Node];
    if (node.op === 'add') {
        const left = fusableProduct(x, uses);
        if (left !== null) {
            return { opcode: Opcode.MulAdd, node, args: [...left.args, y] };
        }
        const right = fusableProduct(y, uses);
        if (right !== null) {
            return { opcode: Opcode.MulAdd, node, args: [...right.args, x] };
        }
    }
    if (node.op === 'sub') {
        const left = fusableProduct(x, uses);
        if (left !== null) {
            return { opcode: Opcode.MulSub, node, args: [...left.args, y] };
        }
    }
    return { opcode: ELEMENT_OPCODES[node.op], node, args: node.args };
}

/**
 * Lowers and orders the instructions, operands first. Operands that need
 * more registers go first (Sethi–Ullman), which keeps fewer temporaries live;
 * with shared subexpressions this is a heuristic.
 */
function schedule(
    root: Node,
    reduction: boolean,
    uses: Map<Node, number>
): Step[] {
    const steps: Step[] = [];
    const lowered = new Map<Node, Step>();
    const needs = new Map<Node, number>();
    const lowerOnce = (node: OpNode): Step => {
        let step = lowered.get(node);
        if (step === undefined) {
            step = lower(node, uses);
            lowered.set(node, step);
        }
        return step;
    };
    const need = (node: Node): number => {
        if (node.kind !== 'op') {
            return 0;
        }
        let n = needs.get(node);
        if (n === undefined) {
            n = registerNeed(lowerOnce(node).args.map(need));
            needs.set(node, n);
        }
        return n;
    };
    const byNeed = (args: Node[]): Node[] =>
        [...args].sort((x, y) => need(y) - need(x));

    const done = new Set<Node>();
    const visit = (node: Node): void => {
        if (node.kind !== 'op' || done.has(node)) {
            return;
        }
        done.add(node);
        const step = lowerOnce(node);
        byNeed(step.args).forEach(visit);
        steps.push(step);
    };

    if (!reduction) {
        visit(root);
        return steps;
    }
    // The sum is used once, by nothing: count the root's use from the sum.
    const product =
        root.kind === 'op' && root.op === 'mul' && uses.get(root) === 1
            ? root
            : null;
    const final: Step =
        product === null
            ? { opcode: Opcode.Sum, node: null, args: [root] }
            : { opcode: Opcode.Dot, node: null, args: product.args };
    byNeed(final.args).forEach(visit);
    steps.push(final);
    return steps;
}

/** Registers to evaluate operands with these needs, largest first, plus a result. */
function registerNeed(operandNeeds: number[]): number {
    const sorted = operandNeeds.sort((x, y) => y - x);
    return Math.max(1, ...sorted.map((n, i) => n + i));
}

/**
 * Assigns registers: inputs first, then the output, constants, and
 * temporaries. A temporary is released at its last use, so the instruction
 * that consumes it may write the same register: kernels are element-wise.
 */
function allocate(
    steps: Step[],
    root: Node,
    nInputs: number,
    reduction: boolean
): Bytecode {
    const nArgs = reduction ? nInputs : nInputs + 1;
    const output = nInputs;

    const constants = collectConstants(steps, root);
    const lastUse = new Map<Node, number>();
    for (const [i, step] of steps.entries()) {
        for (const arg of step.args) {
            lastUse.set(arg, i);
        }
    }

    const firstTemp = nArgs + constants.size;
    const registers = new Map<Node, number>();
    const free: number[] = [];
    let nTemps = 0;

    const registerOf = (node: Node): number => {
        if (node.kind === 'input') {
            return node.index;
        }
        if (node.kind === 'const') {
            return nArgs + constants.get(node)!;
        }
        return registers.get(node)!;
    };

    const insns: number[][] = [];
    steps.forEach((step, i) => {
        const operands = step.args.map(registerOf);
        for (const arg of new Set(step.args)) {
            if (arg.kind === 'op' && lastUse.get(arg) === i) {
                free.push(registers.get(arg)!);
            }
        }
        let dst: number;
        if (step.node === null) {
            dst = 0;
        } else if (!reduction && step.node === root) {
            dst = output;
        } else {
            dst = free.pop() ?? firstTemp + nTemps++;
            registers.set(step.node, dst);
        }
        insns.push([
            step.opcode,
            dst,
            operands[0] ?? 0,
            operands[1] ?? 0,
            operands[2] ?? 0
        ]);
    });

    // An element-wise result that is an input or a constant needs a copy.
    if (!reduction && root.kind !== 'op') {
        insns.push([Opcode.Mov, output, registerOf(root), 0, 0]);
    }

    if (firstTemp + nTemps > MAX_REGISTERS) {
        throw new RangeError(
            `expression needs ${firstTemp + nTemps} registers; the VM supports ${MAX_REGISTERS}`
        );
    }

    const nAccs = reduction ? 1 : 0;
    const header = [
        VM_VERSION,
        nArgs,
        constants.size,
        nTemps,
        nAccs,
        insns.length
    ];
    const code = new Uint32Array(
        header.length + 2 * constants.size + 5 * insns.length
    );
    code.set(header);
    const bits = new DataView(
        code.buffer,
        header.length * 4,
        8 * constants.size
    );
    [...constants.keys()].forEach((node, k) =>
        bits.setFloat64(
            8 * k,
            node.kind === 'const' ? node.value : Number.NaN,
            true
        )
    );
    code.set(insns.flat(), header.length + 2 * constants.size);

    const listing = insns.map(insn =>
        describe(insn, { nInputs, nArgs, firstTemp, reduction, constants })
    );
    return { code, nArgs, nAccs, listing };
}

function collectConstants(steps: Step[], root: Node): Map<Node, number> {
    const constants = new Map<Node, number>();
    const add = (node: Node): void => {
        if (node.kind === 'const' && !constants.has(node)) {
            constants.set(node, constants.size);
        }
    };
    steps.forEach(step => step.args.forEach(add));
    add(root);
    return constants;
}

interface Names {
    nInputs: number;
    nArgs: number;
    firstTemp: number;
    reduction: boolean;
    constants: Map<Node, number>;
}

function describe([opcode, dst, a, b, c]: number[], names: Names): string {
    const name = OPCODE_NAMES[opcode];
    const arity =
        opcode === Opcode.Mov || opcode <= Opcode.Sqrt || opcode === Opcode.Sum
            ? 1
            : opcode >= Opcode.MulAdd && opcode <= Opcode.MulSub
              ? 3
              : 2;
    const target =
        opcode === Opcode.Sum || opcode === Opcode.Dot
            ? 'acc0'
            : registerName(dst, names);
    const operands = [a, b, c].slice(0, arity).map(r => registerName(r, names));
    return `${target} = ${name} ${operands.join(', ')}`;
}

function registerName(
    register: number,
    { nInputs, nArgs, firstTemp, reduction, constants }: Names
): string {
    if (register < nInputs) {
        return `in${register}`;
    }
    if (!reduction && register === nInputs) {
        return 'out';
    }
    if (register < firstTemp) {
        const node = [...constants.keys()][register - nArgs];
        return node?.kind === 'const'
            ? String(Object.is(node.value, -0) ? '-0' : node.value)
            : '?';
    }
    return `t${register - firstTemp}`;
}
