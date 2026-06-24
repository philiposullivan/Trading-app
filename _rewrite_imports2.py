"""Handle comma-separated multi-imports that the first pass missed."""
import re
import pathlib

pkg = pathlib.Path("qtrading")
mods = {p.stem for p in pkg.glob("*.py")}
mod_alt = "|".join(map(re.escape, sorted(mods, key=len, reverse=True)))

# Match `import <mod>( as <alias>)?(, <mod>( as <alias>)?)*` where ALL mods are local.
# Each clause: (modname)(?:\s+as\s+(\w+))?
clause = rf"({mod_alt})(?:\s+as\s+(\w+))?"
multi = re.compile(rf"^(\s*)import\s+{clause}(?:\s*,\s*{clause})+\s*$")
# finditer over the clause pattern to extract (modname, alias) pairs per line
clause_re = re.compile(clause)

changed = 0
for f in sorted(pkg.glob("*.py")):
    src = f.read_text(encoding="utf-8")
    out = []
    fchanged = False
    for line in src.split("\n"):
        m = multi.match(line)
        if m:
            indent = m.group(1)
            names = []
            for cm in clause_re.finditer(line):
                modname = cm.group(1)
                alias = cm.group(2)
                if alias:
                    names.append(f"{modname} as {alias}")
                else:
                    names.append(modname)
            new = f"{indent}from qtrading import " + ", ".join(names)
            fchanged = True
            changed += 1
            out.append(new)
            continue
        out.append(line)
    if fchanged:
        f.write_text("\n".join(out), encoding="utf-8")
        print(f"fixed multi-imports in {f.name}")
print(f"total multi-import lines fixed: {changed}")

# final check
left = []
for f in pkg.glob("*.py"):
    for i, line in enumerate(f.read_text(encoding="utf-8").split("\n"), 1):
        s = line.strip()
        if s.startswith("#"):
            continue
        m = re.match(r"import\s+(\w+)", s)
        if m and m.group(1) in mods:
            left.append(f"{f.name}:{i}: {line}")
        m2 = re.match(r"from\s+(\w+)\s+import", s)
        if m2 and m2.group(1) in mods:
            left.append(f"{f.name}:{i}: {line}")
print("leftover bare local imports:", len(left))
for l in left:
    print("  ", l)
