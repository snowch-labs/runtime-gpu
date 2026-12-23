"""Split an LLVM IR module into self-contained snippets, one per symbol.

The browser compiler appends the snippets a kernel needs to the kernel's own
IR text, so the snippets carry no attribute groups, metadata or module-level
lines, and every symbol and named type except the __nv_* entry points and LLVM
intrinsics gets a prefix that cannot clash with Numba's names.
"""
import json
import re
import sys

SYMBOL = re.compile(r'@("(?:[^"\\]|\\.)*"|[-\w.$]+)')
TYPE = re.compile(r'%("(?:[^"\\]|\\.)*"|[-\w.$]+)')
PREFIX = "__lab_libm."


def bare(name):
    return name[1:-1] if name.startswith('"') else name


def public(name):
    return name.startswith("__nv_") or name.startswith("llvm.")


def rename(text, types):
    def sub(match):
        name = bare(match[1])
        return "@" + match[1] if public(name) else f'@"{PREFIX}{name}"'

    def sub_type(match):
        name = bare(match[1])
        return f'%"{PREFIX}{name}"' if name in types else match[0]
    return TYPE.sub(sub_type, SYMBOL.sub(sub, text))


def clean(text):
    # Lifetime markers changed signature across LLVM releases; drop them.
    text = re.sub(r"\n *call void @llvm\.lifetime\.(start|end)\.p0\([^\n]*", "", text)
    text = re.sub(r" #\d+", "", text)                     # attribute groups
    text = re.sub(r", ![-\w.]+ !\d+", "", text)          # metadata attachments
    text = re.sub(r" ![-\w.]+ !\d+", "", text)
    return text


def main(source, target):
    lines = open(source).read().splitlines()
    symbols, declares, types = {}, {}, {}
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("define "):
            j = i
            while lines[j] != "}":
                j += 1
            text = "\n".join(lines[i:j + 1])
            name = bare(SYMBOL.search(line.split("(")[0] + "(")[1])
            if name.startswith("__nv_"):
                text = text.replace("define ", "define internal ", 1).replace(
                    "define internal dso_local ", "define internal ", 1)
            symbols[name] = text
            i = j + 1
            continue
        if line.startswith("%") and " = type " in line:
            types[bare(TYPE.match(line)[1])] = line
        elif line.startswith("declare "):
            declares[bare(SYMBOL.search(line)[1])] = re.sub(r" #\d+$", "", line)
        elif line.startswith("@"):
            symbols[bare(SYMBOL.match(line)[1])] = line
        i += 1
    unresolved = {
        bare(m) for text in symbols.values() for m in SYMBOL.findall(text)
    } - symbols.keys() - declares.keys()
    if unresolved:
        sys.exit(f"unresolved symbols: {sorted(unresolved)}")
    out = {}
    for name, text in types.items():
        refs = sorted({bare(m) for m in TYPE.findall(text.split("=", 1)[1])} & types.keys())
        out["%" + PREFIX + name] = {
            "ir": rename(text, types),
            "uses": ["%" + PREFIX + r for r in refs if r != name],
            "declares": [],
        }
    for name, text in symbols.items():
        refs = sorted({bare(m) for m in SYMBOL.findall(text)} - {name})
        used_types = sorted({bare(m) for m in TYPE.findall(text)} & types.keys())
        key = name if public(name) else PREFIX + name
        out[key] = {
            "ir": rename(clean(text), types),
            "uses": [r if public(r) else PREFIX + r for r in refs if r in symbols]
            + ["%" + PREFIX + t for t in used_types],
            "declares": [declares[r] for r in refs if r in declares],
        }
    json.dump(out, open(target, "w"), indent=0, sort_keys=True)
    print(f"{sum(k.startswith('__nv_') for k in out)} entry points, {len(out)} symbols")


main(*sys.argv[1:])
