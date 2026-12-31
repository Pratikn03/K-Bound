#!/usr/bin/env python3
"""Compare the numbers in the table files of the paper with the generated tables in this repository.

Run from the repository root (takes a few seconds):
    python3 paper/check_tables.py

paper/tables/ holds the table files of the revised supplement as they are in the paper source. Captions,
notes and layout were edited by hand there, so the files are not byte-identical to generated ones. This
script therefore compares numbers: for each table file of the paper it looks for a generated .tex table in
the result folders (first one of the same name, then any other) and counts how many numbers of the paper
table occur in it. It writes paper/TABLE_CHECK.md and changes nothing else. No result is recomputed.
"""
import argparse
import collections
import re
from pathlib import Path

PAPER = Path("paper/tables")
SEARCH = [Path("experiments/kbound"), Path("docs/research/kbound")]
NUM = re.compile(r"(?<![A-Za-z])\d[\d,]*\.?\d*")


def numbers(path):
    text = path.read_text(encoding="utf-8", errors="ignore")
    text = re.sub(r"\\(rev|del)\{", "{", text)
    out = []
    for line in text.split("\n"):
        if "&" in line and "\\\\" in line:
            line = re.sub(r"\\(multicolumn|multirow)\{\d+\}", "", line)
            line = re.sub(r"\\cmidrule\([^)]*\)\{[^}]*\}|\\addlinespace\[[^\]]*\]", "", line)
            out += [x.replace(",", "").rstrip(".") for x in NUM.findall(line)]
    return collections.Counter(out)


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    generated = [p for root in SEARCH for p in sorted(root.rglob("*.tex"))]
    counts = {p: numbers(p) for p in generated}
    by_name = collections.defaultdict(list)
    # results_reading_1 is an earlier reading of the CIFAR-100-C run; the paper uses results_reading_2.
    generated.sort(key=lambda p: "results_reading_1" in p.parts)
    for p in generated:
        by_name[p.name].append(p)
    rows = []
    for f in sorted(PAPER.rglob("*.tex")):
        want = numbers(f)
        total = sum(want.values())
        best = (-1, None)
        for group in (by_name.get(f.name, []), generated):
            for cand in group:
                have = counts[cand]
                found = sum(min(v, have.get(k, 0)) for k, v in want.items())
                if found > best[0]:
                    best = (found, cand)
            if best[0] == total:
                break
        if best[0] != total:
            # no generated table holds all numbers: report the generated table of the same name, if there is one
            same = [(sum(min(v, counts[c].get(k, 0)) for k, v in want.items()), c) for c in by_name.get(f.name, [])]
            best = max(same, key=lambda x: x[0]) if same else (0, None)
        rows.append((str(f.relative_to(PAPER)), total, best[0], best[1]))
    full = [r for r in rows if r[1] == r[2]]
    lines = ["# Check of the paper's table files against the generated tables", "",
             "Written by `paper/check_tables.py`. A table counts as reproduced when every number of its body",
             "occurs in one generated table of this repository.", "",
             f"- Table files of the paper: {len(rows)}",
             f"- Every number found in one generated table: {len(full)}",
             f"- Not reproduced by a generated table file: {len(rows) - len(full)}. These tables were typed from result",
             "  files, or their layout was changed by hand; `paper/TABLE_MAP.md` names the result file for each.", "",
             "| Paper table file | Numbers | Found | Best generated table |", "|---|---|---|---|"]
    for name, total, found, cand in rows:
        where = f"`{cand.as_posix()}`" if cand else "no generated table file; see `paper/TABLE_MAP.md`"
        lines.append(f"| `{name}` | {total} | {found} | {where} |")
    Path("paper/TABLE_CHECK.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(full)} of {len(rows)} table files: every number found in a generated table")
    for name, total, found, cand in rows:
        if total != found:
            print(f"  not reproduced by a table file: {name}: {found} of {total} | {cand}")


if __name__ == "__main__":
    main()
