"""One-shot import rewriter: convert bare local imports to `from qtrading import ...`."""
import re
import pathlib

pkg = pathlib.Path("qtrading")
mods = {p.stem for p in pkg.glob("*.py")}
print("package modules:", len(mods))

# Sort by length desc so longer names match before shorter prefixes
mod_alt = "|".join(map(re.escape, sorted(mods, key=len, reverse=True)))
p_plain = re.compile(r"^(\s*)import\s+(" + mod_alt + r")\s*$")
p_alias = re.compile(r"^(\s*)import\s+(" + mod_alt + r")\s+as\s+(\w+)\s*$")
p_from = re.compile(r"^(\s*)from\s+(" + mod_alt + r")\s+import\s+(.+)$")

changed_files = 0
total_changes = 0
for f in sorted(pkg.glob("*.py")):
    src = f.read_text(encoding="utf-8")
    out_lines = []
    file_changed = False
    for line in src.split("\n"):
        new = line
        m = p_alias.match(line)
        if m:
            new = f"{m.group(1)}from qtrading import {m.group(2)} as {m.group(3)}"
        else:
            m = p_from.match(line)
            if m:
                new = f"{m.group(1)}from qtrading.{m.group(2)} import {m.group(3)}"
            else:
                m = p_plain.match(line)
                if m:
                    new = f"{m.group(1)}from qtrading import {m.group(2)}"
        if new != line:
            file_changed = True
            total_changes += 1
        out_lines.append(new)
    if file_changed:
        f.write_text("\n".join(out_lines), encoding="utf-8")
        changed_files += 1
print(f"changed {changed_files} files, {total_changes} import lines rewritten")

# sanity: any leftover bare local imports?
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
for l in left[:20]:
    print("  ", l)
