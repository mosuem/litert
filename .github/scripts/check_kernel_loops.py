#!/usr/bin/env python3
# Copyright (c) 2026, Moritz and litert Dart package contributors.
# Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Checks that the FMA3 kernels of XNNPACK keep their sums in registers.

Usage: check_kernel_loops.py <libLiteRt.so>...

Environment:
  OBJDUMP   objdump-compatible tool (default: objdump)

GCC compiled the inner loops of some FMA3 kernels of XNNPACK, such as
xnn_f32_igemm_minmax_ukernel_5x16__fma3_broadcast_prfm, with one of their
running sums on the stack: each iteration loaded it, updated it and stored it
again. That made yolov8n take about 2x as long on an x64 CPU without AVX-512
as with the official LiteRT libraries, see use_clang.sh. This fails if a
library has such a loop again, for example after a compiler update.

The libraries are stripped, so the kernels are found by their shape instead of
by name. A loop is a backward jump over at most MAX_LOOP_BYTES. It is checked
if it has MIN_FMAS to MAX_FMAS fused multiply-adds on ymm registers, and it
fails if one of them reads a ymm value from a stack slot which the loop also
writes a ymm register to. Loops with more than 16 multiply-adds are left out:
they can have more sums than there are ymm registers, and the official
libraries keep some of those on the stack as well.

For x86-64 ELF libraries only.
"""

import collections
import os
import re
import subprocess
import sys

MAX_LOOP_BYTES = 1024
MIN_FMAS = 10
MAX_FMAS = 16
# A library with the FMA3 kernels has about 20 loops of that size. Far fewer
# means that the disassembly was not understood or that the kernels are gone,
# and then the check would pass without having checked anything.
MIN_CHECKED_LOOPS = 10
# The longest loop looked at, in instructions.
WINDOW = 600

INSTRUCTION = re.compile(r'^\s*([0-9a-f]+):\s+(\S+)\s*(.*)$')
JUMP = re.compile(r'^j[a-z]+$')
JUMP_TARGET = re.compile(r'^(?:0x)?([0-9a-f]+)\b')
YMM_STACK_SLOT = re.compile(r'YMMWORD PTR \[(?:rsp|rbp)(?:[+-]0x[0-9a-f]+)?\]')


def is_ymm_fma(mnemonic: str, operands: str) -> bool:
    return mnemonic.startswith(('vfmadd', 'vfnmadd')) and 'ymm' in operands


def find_loops(path: str) -> tuple[int, dict[int, dict]]:
    """Returns the number of instructions and the multiply-add loops of path.

    The loops are keyed by the address of their first multiply-add, so that of
    two nested loops around the same multiply-adds, the inner one is kept.
    """
    objdump = os.environ.get('OBJDUMP', 'objdump')
    process = subprocess.Popen(
        [objdump, '-d', '--no-show-raw-insn', '-M', 'intel', path],
        stdout=subprocess.PIPE,
        text=True,
        errors='replace',
    )
    assert process.stdout is not None
    window: collections.deque = collections.deque(maxlen=WINDOW)
    loops: dict[int, dict] = {}
    instructions = 0
    for line in process.stdout:
        match = INSTRUCTION.match(line)
        if not match:
            continue
        address = int(match.group(1), 16)
        mnemonic, operands = match.group(2), match.group(3)
        instructions += 1
        window.append((address, mnemonic, operands))
        if not JUMP.match(mnemonic):
            continue
        target_match = JUMP_TARGET.match(operands)
        if not target_match:
            continue
        target = int(target_match.group(1), 16)
        if not (target < address and address - target <= MAX_LOOP_BYTES):
            continue
        body = [i for i in window if target <= i[0] <= address]
        if not body or body[0][0] != target:
            continue
        fmas = [i for i in body if is_ymm_fma(i[1], i[2])]
        if len(fmas) < MIN_FMAS:
            continue
        key = fmas[0][0]
        if key in loops and len(loops[key]['body']) <= len(body):
            continue
        stored = set()
        for _, body_mnemonic, body_operands in body:
            if body_mnemonic.startswith('vmov') and ',' in body_operands:
                destination, source = body_operands.split(',', 1)
                slot = YMM_STACK_SLOT.search(destination)
                if slot and 'ymm' in source:
                    stored.add(slot.group(0))
        on_stack = []
        for fma in fmas:
            slot = YMM_STACK_SLOT.search(fma[2])
            if slot and slot.group(0) in stored:
                on_stack.append(fma)
        loops[key] = {
            'start': target,
            'end': address,
            'body': body,
            'fmas': len(fmas),
            'on_stack': on_stack,
        }
    if process.wait() != 0:
        sys.exit(f'FAIL: {objdump} failed for {path}')
    return instructions, loops


def check(path: str) -> bool:
    instructions, loops = find_loops(path)
    checked = [loop for loop in loops.values() if loop['fmas'] <= MAX_FMAS]
    failed = [loop for loop in checked if loop['on_stack']]
    print(
        f'{path}: {instructions} instructions, {len(loops)} loops with at '
        f'least {MIN_FMAS} ymm multiply-adds, {len(checked)} of them with at '
        f'most {MAX_FMAS}'
    )
    if len(checked) < MIN_CHECKED_LOOPS:
        print(
            f'FAIL: expected at least {MIN_CHECKED_LOOPS} loops to check. Is '
            'this an x86-64 ELF library with the FMA3 kernels of XNNPACK?',
            file=sys.stderr,
        )
        return False
    for loop in sorted(failed, key=lambda loop: loop['start']):
        address, mnemonic, operands = loop['on_stack'][0]
        print(
            f'  loop {loop["start"]:x}-{loop["end"]:x}: '
            f'{len(loop["body"])} instructions, {loop["fmas"]} multiply-adds, '
            f'{len(loop["on_stack"])} on a stack slot which the loop writes, '
            f'for example {address:x}: {mnemonic} {operands}',
            file=sys.stderr,
        )
    if failed:
        print(
            f'FAIL: {len(failed)} inner loops of {path} keep a sum on the '
            'stack (above), which makes these kernels about 2x slower. See '
            '.github/scripts/use_clang.sh.',
            file=sys.stderr,
        )
        return False
    print(f'OK: no inner loop of {path} keeps a sum on the stack')
    return True


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit('Usage: check_kernel_loops.py <libLiteRt.so>...')
    # Checks all libraries before failing, so that the log shows every loop.
    results = [check(path) for path in sys.argv[1:]]
    if not all(results):
        sys.exit(1)


if __name__ == '__main__':
    main()
