#!/usr/bin/env python3
"""Object-code scan of AArch64 functions for constant-time hazards.

Usage: ct_scan.py BINARY SYMBOL_REGEX [SYMBOL_REGEX ...] [--objdump CMD]

For every function whose demangled name matches one of the regular expressions, the script
disassembles the function and reports
  - conditional branches (b.<cond>, cbz, cbnz, tbz, tbnz),
  - indirect branches and calls (br, blr) and direct calls (bl),
  - divisions (udiv, sdiv), whose latency depends on the operands on many cores,
  - memory accesses whose address uses a register offset ([xN, xM] forms), the only
    addressing mode that can carry a data-dependent index.
A function with none of these has a straight-line instruction trace and fixed addresses
relative to its pointer arguments and to constant tables. Exit status is 1 if any matched
function has a finding, or if a regular expression matches no function.
"""
import re
import subprocess
import sys

COND = re.compile(r"^(b\.\w+|cbz|cbnz|tbz|tbnz)$")
INDIRECT = re.compile(r"^(br|blr|braa|brab|blraa|blrab)$")
DIV = re.compile(r"^(udiv|sdiv)$")
REG_OFFSET = re.compile(r"\[\s*(x\d+|sp)\s*,\s*[xw]\d+")


def main() -> int:
    args = sys.argv[1:]
    objdump = "objdump"
    if "--objdump" in args:
        i = args.index("--objdump")
        objdump = args[i + 1]
        del args[i : i + 2]
    if len(args) < 2:
        print(__doc__)
        return 2
    binary, patterns = args[0], [re.compile(p) for p in args[1:]]
    text = subprocess.run(
        [objdump, "-d", "--no-show-raw-insn", "-C", binary], capture_output=True, text=True, check=True
    ).stdout
    header = re.compile(r"^[0-9a-f]+ <(.*)>:$")
    functions = {}
    name = None
    for line in text.splitlines():
        m = header.match(line)
        if m:
            name = m.group(1)
            functions[name] = []
        elif name is not None and line.startswith(" "):
            parts = line.split("\t")
            if len(parts) >= 2:
                functions[name].append((parts[1].strip(), "\t".join(parts[2:]).strip()))
    status = 0
    for pat in patterns:
        matched = [n for n in functions if pat.search(n)]
        if not matched:
            print(f"NO MATCH for /{pat.pattern}/")
            status = 1
        for n in matched:
            insns = functions[n]
            findings = []
            for op, operands in insns:
                kind = None
                if COND.match(op):
                    kind = "conditional branch"
                elif INDIRECT.match(op):
                    kind = "indirect branch"
                elif op == "bl":
                    kind = "call"
                elif DIV.match(op):
                    kind = "division"
                elif REG_OFFSET.search(operands):
                    kind = "register-offset address"
                if kind:
                    findings.append(f"    {kind}: {op} {operands}")
            mults = sum(1 for op, _ in insns if op in ("mul", "umulh", "smulh", "umull", "smull", "madd", "msub", "umaddl"))
            print(f"{n}: {len(insns)} instructions, {mults} multiplies, {len(findings)} findings")
            for f in findings:
                print(f)
            if findings:
                status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())
