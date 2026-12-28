"""Counts the clock cycles that controllers take on a Cortex-M4F, without one.

    pip install unicorn capstone
    rustup target add thumbv7em-none-eabihf
    cargo build --release --target thumbv7em-none-eabihf
    python run.py linear_12_4_20 --steps 100 --rounds 50 --where

It runs the machine code for the chip in an emulator (Unicorn, which is QEMU) and adds up the cycles of each
instruction from the table in ARM's manual of the Cortex-M4. A real chip is a bit slower: its flash memory makes it wait
at higher clock rates, and an interrupt can come in between. The number of instructions is exact.

All scenes are in one program and share code, so a new scene can change how the compiler treats an old one. That makes up
to about 15 % of difference. To compare two versions of a solver, keep the scenes the same.
"""

import argparse
import re
import struct
import subprocess
from collections import Counter
from pathlib import Path

import capstone
import numpy as np
from unicorn import UC_ARCH_ARM, UC_HOOK_BLOCK, UC_HOOK_CODE, UC_MODE_MCLASS, UC_MODE_THUMB, Uc
from unicorn.arm_const import UC_ARM_REG_LR, UC_ARM_REG_R0, UC_ARM_REG_R1, UC_ARM_REG_R2, UC_ARM_REG_SP
from unicorn.arm_const import UC_ARM_REG_C1_C0_2, UC_ARM_REG_FPEXC, UC_CPU_ARM_CORTEX_M4

FLASH, RAM, END = 0x08000000, 0x20000000, 0x08F00000
RAM_SIZE = 16 << 20


def cycles(name, operands):
    """Of one instruction, after table 3-1 and 7-1 of the Technical Reference Manual. Jumps count as taken."""
    count = operands.count(",") + 1 if "{" in operands else 1
    span = re.search(r"\{s(\d+)-s(\d+)\}|\{d(\d+)-d(\d+)\}", operands)
    if span:
        a, b, c, d = span.groups()
        count = int(b) - int(a) + 1 if a else 2 * (int(d) - int(c) + 1)
    if name.startswith(("vdiv", "vsqrt")):
        return 14
    if name.startswith(("vmla", "vmls", "vnmla", "vnmls", "vfma", "vfms", "vfnma", "vfnms")):
        return 3
    if name.startswith(("vldm", "vstm", "vpush", "vpop")):
        return 1 + count
    if name.startswith(("vldr", "vstr")):
        return 3 if ".64" in name or operands.startswith("d") else 2
    if name.startswith(("ldm", "stm", "push", "pop")):
        return 1 + count + (3 if "pc" in operands else 0)
    if name.startswith("ldrd") or name.startswith("strd"):
        return 3
    if name.startswith("ldr"):
        return 2
    if name.startswith("str"):
        return 1
    if name.startswith(("udiv", "sdiv")):
        return 7
    if name.startswith(("bl", "bx")) or name.rstrip(".wn") in ("b",) or name.startswith(("cb", "tb")):
        return 3
    if re.fullmatch(r"b(eq|ne|hs|lo|mi|pl|vs|vc|hi|ls|ge|lt|gt|le)(\.w|\.n)?", name):
        return 2
    return 1


class Program:
    def __init__(self, path):
        data = Path(path).read_bytes()
        assert data[:4] == b"\x7fELF"
        (shoff,), (count, strings) = struct.unpack_from("<I", data, 0x20), struct.unpack_from("<HH", data, 0x30)
        self.parts, self.symbols, tables = [], [], []
        headers = [struct.unpack_from("<10I", data, shoff + 40 * i) for i in range(count)]
        for h in headers:
            if h[2] & 2 and h[1] == 1:
                self.parts.append((h[3], data[h[4] : h[4] + h[5]]))
            if h[1] == 2:
                names = headers[h[6]]
                for at in range(h[4], h[4] + h[5], 16):
                    name, value, size, info = struct.unpack_from("<IIIB", data, at)
                    if info & 15 == 2:
                        begin = names[4] + name
                        text = data[begin : data.index(b"\0", begin)].decode()
                        self.symbols.append((value & ~1, size, text))
        self.symbols.sort()
        self.starts = np.array([s[0] for s in self.symbols])
        self.code = next(p for p in self.parts if p[0] == FLASH)[1]
        self.disassembler = capstone.Cs(capstone.CS_ARCH_ARM, capstone.CS_MODE_THUMB | capstone.CS_MODE_MCLASS)
        self.blocks = {}

    def address(self, name):
        return next(s[0] for s in self.symbols if s[2] == name)

    def function(self, address):
        text = self.symbols[np.searchsorted(self.starts, address, side="right") - 1][2]
        return re.sub(r"::h[0-9a-f]{16}$", "", demangle(text))

    def block(self, address, size):
        """Cycles, instructions and kinds of instructions of a block."""
        if (address, size) not in self.blocks:
            code = self.code[address - FLASH : address - FLASH + size]
            all = [(i.mnemonic, i.op_str) for i in self.disassembler.disasm(code, address)]
            kinds = Counter()
            for name, operands in all:
                kinds[name.split(".")[0]] += cycles(name, operands)
            self.blocks[address, size] = (sum(kinds.values()), len(all), kinds)
        return self.blocks[address, size]


def lines(program, path, results):
    """Cycles by the innermost line of Skeg or of the scene that each instruction comes from."""
    costs = Counter()
    for r in results:
        for (address, size), times in r["blocks"].items():
            code = program.code[address - FLASH : address - FLASH + size]
            for i in program.disassembler.disasm(code, address):
                costs[i.address] += cycles(i.mnemonic, i.op_str) * times
    asked = "\n".join(hex(address) for address in costs)
    command = ["llvm-symbolizer", "--inlines", "--functions=none", f"--obj={path}"]
    told = subprocess.run(command, input=asked, capture_output=True, text=True, check=True).stdout
    by_line = Counter()
    for cost, frames in zip(costs.values(), told.strip().split("\n\n"), strict=True):
        ours = [f for f in frames.splitlines() if re.search(r"/crates/skeg[a-z-]*/|on-chip/src/", f)]
        line = ours[0].rsplit(":", 1)[0].split("/crates/")[-1] if ours else "elsewhere"
        by_line[line] += cost
    return by_line


def demangle(name):
    if not name.startswith("_ZN"):
        return name
    out, at = [], 3
    while at < len(name) and name[at].isdigit():
        length = re.match(r"\d+", name[at:]).group()
        at += len(length)
        out.append(name[at : at + int(length)])
        at += int(length)
    return "::".join(out).replace("$LT$", "<").replace("$GT$", ">").replace("$u20$", " ").replace("..", "::")


def run(program, scene, steps, rounds):
    """One dictionary for each control step: cycles, instructions, passes, late, input, and the count of each block."""
    chip = Uc(UC_ARCH_ARM, UC_MODE_THUMB | UC_MODE_MCLASS)
    chip.ctl_set_cpu_model(UC_CPU_ARM_CORTEX_M4)
    chip.mem_map(FLASH, 16 << 20)
    chip.mem_map(RAM, RAM_SIZE)
    chip.mem_map(0xE000E000, 0x1000)
    chip.mem_write(0xE000ED88, struct.pack("<I", 0xF << 20))
    for address, data in program.parts:
        chip.mem_write(address, data)
    chip.reg_write(UC_ARM_REG_FPEXC, 1 << 30)
    results, blocks = [], Counter()
    is_running = [False]

    # It watches all the time. Unicorn keeps blocks that it has translated, so a hook that comes later misses all code that ran before.
    def count(_, address, size, __):
        if is_running[0]:
            blocks[address, size] += 1

    def begin(*_):
        blocks.clear()
        is_running[0] = True

    def end(*_):
        is_running[0] = False
        total = [0, 0]
        for (address, size), times in blocks.items():
            cost, instructions, _ = program.block(address, size)
            total[0] += cost * times
            total[1] += instructions * times
        passes, late, bits = (chip.reg_read(r) for r in (UC_ARM_REG_R0, UC_ARM_REG_R1, UC_ARM_REG_R2))
        value = struct.unpack("<f", struct.pack("<I", bits))[0]
        results.append(dict(cycles=total[0], instructions=total[1], passes=passes, late=late, input=value,
                            blocks=dict(blocks)))

    def fail(*_):
        chip.emu_stop()
        raise SystemExit(f"{scene} gave up after {len(results)} steps")

    chip.hook_add(UC_HOOK_BLOCK, count)
    for name, action in (("start", begin), ("stop", end), ("failed", fail)):
        at = program.address(name)
        chip.hook_add(UC_HOOK_CODE, action, begin=at, end=at)
    lowest = RAM + RAM_SIZE - 64
    chip.reg_write(UC_ARM_REG_SP, lowest)
    chip.reg_write(UC_ARM_REG_LR, END | 1)
    chip.reg_write(UC_ARM_REG_R0, steps)
    chip.reg_write(UC_ARM_REG_R1, rounds)
    chip.emu_start(program.address(scene) | 1, END)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    here = Path(__file__).parent
    parser.add_argument("scenes", nargs="+")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--rounds", type=int, default=50)
    parser.add_argument("--clock", type=float, default=168.0, help="in MHz")
    parser.add_argument("--where", action="store_true", help="also show which functions and instructions take the time")
    parser.add_argument("--lines", action="store_true", help="also show which lines do (needs llvm-symbolizer)")
    parser.add_argument("--program", default=here / "target/thumbv7em-none-eabihf/release/on-chip")
    options = parser.parse_args()
    program = Program(options.program)
    print(f"{'at ' + format(options.clock, 'g') + ' MHz':<18} median ms  99 % ms  most ms  cycles/pass  late  median passes")
    for scene in options.scenes:
        results = run(program, scene, options.steps, options.rounds)
        all = np.array([r["cycles"] for r in results])
        passes = np.array([r["passes"] for r in results])
        ms = all / options.clock / 1e3
        late = sum(r["late"] for r in results)
        print(f"{scene:<18} {np.median(ms):9.3f} {np.percentile(ms, 99):8.3f} {ms.max():8.3f} "
              f"{all.sum() / passes.sum():12.0f} {late:5} {np.median(passes):8.0f}")
        if options.where:
            by_function, by_kind = Counter(), Counter()
            for r in results:
                for (address, size), times in r["blocks"].items():
                    cost, _, kinds = program.block(address, size)
                    by_function[program.function(address)] += cost * times
                    for kind, value in kinds.items():
                        by_kind[kind] += value * times
            for table in (by_function, by_kind):
                print("  " + "\n  ".join(f"{100 * v / all.sum():5.1f} %  {k[:110]}" for k, v in table.most_common(12)))
                print()
        if options.lines:
            table = lines(program, options.program, results).most_common(40)
            print("  " + "\n  ".join(f"{100 * v / all.sum():5.1f} %  {k}" for k, v in table) + "\n")


if __name__ == "__main__":
    main()
