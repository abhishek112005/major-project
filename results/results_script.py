from itertools import islice
from pathlib import Path

root = Path(r"C:\Abhishek\major-project\results")
output = root / "RESULTS_FOR_PAPER.md"
out = []

for f in sorted(root.rglob("*")):
    if not f.is_file() or f == output:
        continue
    name, ext = f.relative_to(root).as_posix(), f.suffix.lower()
    if ext == ".csv":
        with f.open(encoding="utf-8-sig", errors="replace") as fh:
            lines = list(islice(fh, 32))
        note = " (first 30 rows only)" if len(lines) > 31 else ""
        out.append(f"## {name}{note}\n{''.join(lines[:31])}")
    elif ext in (".json", ".md", ".txt", ".log"):
        text = f.read_text(encoding="utf-8", errors="replace")
        note = " (cut at 4000 characters)" if len(text) > 4000 else ""
        out.append(f"## {name}{note}\n{text[:4000]}")
    else:
        out.append(f"## {name} (not included)")

output.write_text("\n\n".join(out), encoding="utf-8")
print(f"{len(out)} files listed, about {sum(map(len, out)) // 4} tokens")
print("Saved to", output)