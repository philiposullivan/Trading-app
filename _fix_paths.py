"""Fix Path(__file__).resolve().parent references to use config.PROJECT_ROOT."""
import re
import pathlib

pkg = pathlib.Path("qtrading")
TARGET = "config.PROJECT_ROOT"

# files that need to import config (those that define ROOT / use a parent-based path)
fixed = []
for f in sorted(pkg.glob("*.py")):
    src = f.read_text(encoding="utf-8")
    if "Path(__file__).resolve().parent" not in src:
        continue
    out = src
    has_config_import = bool(re.search(r"^from qtrading import config\b", src, re.M)) or bool(re.search(r"^from qtrading import .*config\b", src, re.M))
    # Replace the parent reference everywhere.
    new = out.replace("Path(__file__).resolve().parent", TARGET)
    # If config not imported, add an import near the top (after first import block).
    if new != src and not has_config_import:
        # insert `from qtrading import config` after the first `import` or `from` line that isn't a __future__
        lines = new.split("\n")
        insert_at = 0
        for i, line in enumerate(lines):
            if line.startswith("from __future__"):
                continue
            if line.startswith("import ") or line.startswith("from ") or line.startswith("#!") :
                insert_at = i + 1
                # keep scanning past consecutive import lines
                continue
            if line.strip() == "" :
                continue
            break
        # find end of leading imports (allow comments and blanks between)
        insert_at = 0
        seen_import = False
        for i, line in enumerate(lines):
            s = line.strip()
            if s.startswith("import ") or s.startswith("from "):
                seen_import = True
                insert_at = i + 1
                continue
            if seen_import and s == "":
                continue
            if seen_import and (s.startswith("#")):
                continue
            break
        lines.insert(insert_at, "from qtrading import config")
        new = "\n".join(lines)
    if new != src:
        f.write_text(new, encoding="utf-8")
        fixed.append(f.name)

print("fixed files:", len(fixed))
for x in fixed:
    print("  ", x)
