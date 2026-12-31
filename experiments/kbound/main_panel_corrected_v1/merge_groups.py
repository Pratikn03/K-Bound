#!/usr/bin/env python3
"""Merge groups/*/OLD_VS_NEW.json into OLD_VS_NEW.json and OLD_VS_NEW.md and check them against INVENTORY.json.
Run from the repository root: python3.11 experiments/kbound/main_panel_corrected_v1/merge_groups.py
Nothing is recomputed here except the headline block, which is read from the result files named in it."""
import json, re, hashlib
from collections import Counter, defaultdict
from pathlib import Path
P = Path("experiments/kbound/main_panel_corrected_v1")
F15 = Path("experiments/kbound/rerun_cifar10c_15types/colab_results")
GROUPS = ["core", "rules", "transfer", "unseen_types", "r1_tables", "controls"]
J = lambda p: json.loads(Path(p).read_text())
inv = J(P / "INVENTORY.json")["rows"]
G = {g: J(P / f"groups/{g}/OLD_VS_NEW.json") for g in GROUPS}
SUPP = Path("KBound_Revision_R1_Final/_work_backup/paper_work")
rows = []


def show(v):
    if v is None: return None
    if isinstance(v, list): return ", ".join(show(x) for x in v)
    return str(v)


HOLD = {"yes": "yes", "yes, with the new number": "yes", "partly": "partly", "no": "no", "no, wording": "no"}


def add(group, ids, file, quote, item, printed, reproduced, corrected, is_number, repro, changed, holds, reason="", status="final", table=None, line=None, proposal=""):
    rows.append(dict(group=group, ids=ids, file=file, line=line, table=table, quote=quote, item=item, printed=show(printed), from_saved_records=show(reproduced), corrected=show(corrected),
                     is_number=bool(is_number), reproduces=repro, changed=bool(changed), holds=HOLD[holds], status=status, reason=reason or "", proposed_words=proposal))


grab = lambda s: re.findall(r"I\d{3}", s or "")
LINE = {r["id"]: r["line"] for r in inv}
for r in G["core"]["rows"]:
    num = r["printed"] is not None
    add("core", grab(r["id"]), r["file"], r["quote"], r["item"], r["printed"], r["reproduced"], r["corrected"], num, (r["printed"] == r["reproduced"]) if num else None,
        num and r["printed"] != r["corrected"], r["sentence_holds"], r["reason"], line=r["line"])
for r in G["rules"]["sentences"]:
    num = r["printed"] != "statement"
    add("rules", r["inventory_ids"], r["file"], r["quote"], r["quantity"], r["printed"], r["reproduced_from_saved_records"], r["corrected"], num, r["reproduces"], r["changed"] and num,
        r["sentence_holds"], r["reason"], line=r["line"])
for name, t in G["rules"]["tables"].items():
    block = ""
    for r in t["rows"]:
        if len(r["printed"]) == 1:
            k = [re.findall(r"(\d+) without benefit", r[c][0]) for c in ("printed", "reproduced", "corrected")]
            if k[0]: add("rules", t["inventory_ids"], f"supp/{name}", r["printed"][0], "cells without benefit", *[x[0] for x in k], True, k[0] == k[1], k[0] != k[2], "yes", table=t["table"])
            continue
        if not re.search(r"\d", " ".join(r["printed"][1:])) or r["row"] in ("Rule",) or r["printed"] == r["corrected"] == r["reproduced"] and "interval" in " ".join(r["printed"]): continue
        for n, (a, b, c) in enumerate(zip(r["printed"], r["reproduced"], r["corrected"])):
            if n and re.search(r"\d", a + c): add("rules", t["inventory_ids"], f"supp/{name}", " & ".join(r["printed"]), f"{r['block']}, {r['row']}, column {n + 1}", a, b, c, True, a == b, a != c, "yes", table=t["table"])
for r in G["transfer"]["rows"]:
    num = r["printed"] is not None
    add("transfer", grab(r["id"]), r["file"], r["quote"], r["item"], r["printed"], r["reproduced"], r["corrected"], num, r["parity"], r["changed"] and num, r["sentence_holds"], r["reason"], line=r["line"])
for r in G["unseen_types"]["sentences"]:
    ids = [i for i in r["ids"] if i != "extra"]
    n = len(r["printed"]) if r["printed"] != ["not printed"] else 0
    for k in range(max(n, 1)):
        num = k < n
        add("unseen_types", ids, r["file"], r["quote"], f"number {k + 1} of {n} in the sentence" if num else "statement", r["printed"][k] if num else None, r["reproduced"][k] if num else None,
            r["corrected"][k] if num else None, num, (r["printed"][k] == r["reproduced"][k]) if num else None, num and r["printed"][k] != r["corrected"][k], r["holds"], r["reason"] if k == 0 else "",
            line=LINE.get(ids[0]) if ids else None, proposal=r["proposal"] if k == 0 else "")
for r in G["unseen_types"]["table_cells"]:
    add("unseen_types", [r["id"]], r["file"], r["quote"], f"{r['block']} {r['row']}, column {r['column']}".strip(), r["printed"], r["reproduced"], r["corrected"], True, r["printed"] == r["reproduced"],
        r["printed"] != r["corrected"], "yes", table=r["table"], line=r["line"])
for r in G["r1_tables"]["rows"]:
    num = r["kind"] != "statement" and r["item"] != "statement or design"
    m = re.match(r"Table (S\d+)", r["item"])
    if num and not re.search(r"\d", str(r["printed"]) + str(r["corrected"])): num = False
    add("r1_tables", grab(r["id"]), r["file"], r["quote"], r["item"], r["printed"], r["reproduced"], r["corrected"], num, r["parity"] if num else None, r["changed"] and num, r["sentence_holds"], r["reason"],
        table=m.group(1) if m and r["kind"] == "table cell" else None, line=r["line"])
for r in G["controls"]["rows"]:
    num = r["parity"] is not None
    m = re.match(r"Table (S\d+)", r["what"])
    add("controls", grab(r["id"]), r["file"], r["quote"], r["what"], r["printed"], r["reproduced_old"], r["corrected"], num, r["parity"], bool(r["changed"]) and num, r["still_holds"], r["reason"],
        status="held: value of a diagnosis run, needs a decision" if r.get("held") else "final", table=m.group(1) if m else None, line=r["line"])

# ---------------------------------------------------------------- coverage
have = defaultdict(set)
for r in rows:
    for i in r["ids"]: have[i].add(r["group"])
for g in GROUPS:
    for r in G[g].get("also_changed", []):
        for i in r.get("ids", []): have[i].add(g + " (note)")
reasons = dict(G["rules"]["rows_without_result"])
reasons.update(I419="design of the controls, no result", I421="design of the controls, no result", I422="design of the controls, no result", I423="caption, design only", I457="caption, design only",
               I420="the value belongs to group r1_tables, row I309: 1.1 becomes 1.2 points")
no_row = {i: reasons[i] for i in (r["id"] for r in inv) if i not in have and i in reasons}
missing = [r["id"] for r in inv if r["id"] not in have and r["id"] not in reasons]
assert not missing, missing
unknown = sorted({i for r in rows for i in r["ids"]} - {r["id"] for r in inv})
assert not unknown, unknown

# the same place reported by two groups with different corrected values
clash = []
seen = defaultdict(dict)
for r in rows:
    if r["is_number"]: seen[(r["file"], r["printed"], tuple(r["ids"]), r["item"])][r["group"]] = r["corrected"]

counts = {}
for part, test in (("main text", lambda r: r["file"].startswith("mainsrc")), ("supplement", lambda r: r["file"].startswith("supp"))):
    n = [r for r in rows if r["is_number"] and test(r)]
    st = [r for r in rows if test(r)]
    sent = {(r["file"], r["quote"], tuple(r["ids"])) for r in st if r["holds"] in ("no", "partly")}
    counts[part] = dict(numbers=len(n), changed=sum(r["changed"] for r in n), unchanged=sum(not r["changed"] for r in n), not_reproduced=sum(r["reproduces"] is False for r in n),
                        held=sum(r["status"] != "final" for r in n), inventory_rows_no_longer_true=len({i for s in sent for i in s[2]}),
                        rows_where_a_statement_fails=len(sent))
    counts[part]["in_tables"] = sum(r["table"] is not None or "&" in r["quote"] for r in n)

# ---------------------------------------------------------------- headline
canon = J(P / "groups/core/side/values_new.json")
old = J(P / "groups/core/side/values_old.json")
s12 = J(F15 / "analysis/s12_interval_value_by_type.json")["panels"]
s7 = J(F15 / "analysis/s7_unseen_type_designs.json")["panels"]
s7old = J(P / "groups/unseen_types/tree_old/experiments/kbound/revision_r5_paper_support/results/s7_unseen_type_designs.json")["panels"]


def main_head(v):
    return dict(regret=dict(kga=v["kga"], always_adapt=v["adapt"], always_freeze=v["freeze"]), adapt=v["A"], freeze=v["F"], abstain=v["U"], wrong_adapt=v["fa"], wrong_freeze=v["ff"], inclusion=v["inc"],
                cells_without_benefit=v["nonpos"])


def grid_head(p, d):
    x = p["designs"][d]
    return dict(regret_pp=x["regret_pp"], adapt=x["adapt"], freeze=x["freeze"], abstain=x["abstain"], wrong_adapt=x["false_adapt"], wrong_freeze=x["false_freeze"], inclusion_pct=x["inclusion_pct"])


C = ["tent", "eata", "sar"]
NAME = dict(tent="Tent", eata="EATA", sar="SAR")
head = dict(main_panel={c: dict(printed=main_head(old[c]), corrected=main_head(canon[c])) for c in C}, grid15={})
for c in C:
    e = {}
    for tag, S in (("printed", s7old), ("corrected", s7)):
        p = S[f"P2/{c}"]
        cmp_ = p["comparators"]
        e[tag] = dict(always_adapt_regret_pp=cmp_["always_adapt"]["regret_pp"], always_freeze_regret_pp=cmp_["always_freeze"]["regret_pp"], cells_without_benefit=p["n_nonbeneficial"],
                      random_cells=grid_head(p, "D1"), radius_from_seen_types=grid_head(p, "D2"), radius_from_held_out_types=grid_head(p, "D3"),
                      point_rule_type_held_out=p["designs"]["D3"]["point_rule"])
    head["grid15"][c] = e
adapt = sum(head["grid15"][c]["corrected"]["radius_from_seen_types"]["adapt"] for c in C)
wrong = sum(head["grid15"][c]["corrected"]["radius_from_seen_types"]["wrong_adapt"] for c in C)
assert (adapt, wrong) == (2602, 3)
harm = {f"{p}/{c}": {k: dict(harm_pp=s12[f"{p}/{c}"]["rules"][k]["harm_pp"], missed_benefit_pp=s12[f"{p}/{c}"]["rules"][k]["missed_benefit_pp"]) for k in ("kga_usual", "kga_heldout_type", "always_adapt", "point_rule")}
        for p in ("P2",) for c in C}

# different corrected values for the same printed value on the same line
by = defaultdict(lambda: defaultdict(set))
for r in rows:
    if r["is_number"] and r["line"] and r["table"] is None and "&" not in r["quote"]: by[(r["file"], r["line"], r["printed"])][r["corrected"]].add((r["group"], tuple(r["ids"])))
clash = [dict(file=k[0], line=k[1], printed=k[2], corrected={a: sorted({x[0] for x in b}) for a, b in v.items()}) for k, v in by.items() if len(v) > 1 and len({x[0] for b in v.values() for x in b}) > 1]

rows.sort(key=lambda r: (not r["file"].startswith("mainsrc"), r["file"], r["line"] or 10 ** 6, r["ids"], ))
src = {f"groups/{g}/OLD_VS_NEW.json": hashlib.sha256((P / f"groups/{g}/OLD_VS_NEW.json").read_bytes()).hexdigest() for g in GROUPS}
OUT = dict(note="Merged by merge_groups.py. printed = present source; from_saved_records = same scripts on the saved records; corrected = same scripts on the recomputed records. is_number false: a statement or a constant of the design.",
           inputs_sha256=src, counts=counts, headline=head, harm_and_missed_benefit_15_types=harm, inventory_rows=len(inv), inventory_rows_without_result_row=no_row, inventory_rows_missing=missing, different_values_between_groups=clash,
           not_in_the_paper_anymore_note="Rows that also count ImageNet-C or another removed panel hold the CIFAR-10-C part or the present mixed value; see the notes of the groups.", rows=rows)
(P / "OLD_VS_NEW.json").write_text(json.dumps(OUT, indent=1, ensure_ascii=False) + "\n")

L = []
w = L.append
w("# CIFAR-10-C panels: every paper number, printed against corrected\n")
w("Merged on 28 December 2026 by `merge_groups.py` from the six files `groups/*/OLD_VS_NEW.json`; machine-readable copy: `OLD_VS_NEW.json`. Main panel = 6 corruption types, 2,160 cells per adapter. 15-type grid = 1,350 cells per adapter. Both are retrospective, with one source checkpoint.\n")
w("- *Printed*: the present source. *Saved records*: the same scripts run again on the saved records. *Corrected*: the same scripts on the recomputed records. No number mixes old and recomputed cells.")
w("- The change of a row whose saved-records value differs from the printed one also contains an effect of the library or the platform.\n")
w("## 1. Counts\n")
w("| | Main text | Supplement |\n|---|---|---|")
for k, t in (("numbers", "Numbers compared (text, table cells, plotted curves)"), ("in_tables", "of these in tables"), ("changed", "changed"), ("unchanged", "unchanged"),
             ("not_reproduced", "printed value not reproduced from the saved records"), ("held", "held: from a diagnosis run, needs a decision (Table S55)"),
             ("rows_where_a_statement_fails", "places where a statement no longer holds as worded"), ("inventory_rows_no_longer_true", "inventory rows of these places")):
    w(f"| {t} | {counts['main text'][k]:,} | {counts['supplement'][k]:,} |")
w("")
w("One entry is one number, one range or one triple, as the group reported it; the groups cut sentences in different ways, so the counts describe the files and not the length of the paper.\n")
nr = [r for r in rows if r["reproduces"] is False]
w(f"The {len(nr)} values that are not reproduced: " + "; ".join(f"{k} {v}" for k, v in Counter(r["group"] for r in nr).items()) + ". `r1_tables` and `rules`: the printed value equals the stored result file (made on Linux), the rerun on this machine differs slightly. `core`: four plotted points of Figure 5 (0.00001) and two values of Section S2.9.\n")
w("## 2. Headline values: main panel\n")
w("Current rule, scikit-learn 1.8.0. Regret on the proportion scale. Printed / corrected.\n")
w("| | " + " | ".join(NAME[c] for c in C) + " |\n|---|---|---|---|")
m = head["main_panel"]
f4 = lambda x: f"{x:.4f}"
for t, k in (("Regret of KGA", "kga"), ("Regret of always adapt", "always_adapt"), ("Regret of always freeze", "always_freeze")):
    w(f"| {t} | " + " | ".join(f"{f4(m[c]['printed']['regret'][k])} / {f4(m[c]['corrected']['regret'][k])}" for c in C) + " |")
trip = lambda x: f"{x['adapt']:,}/{x['freeze']:,}/{x['abstain']:,}"
w("| ADAPT/FREEZE/ABSTAIN | " + " | ".join(f"{trip(m[c]['printed'])}; {trip(m[c]['corrected'])}" for c in C) + " |")
for t, k in (("Wrong ADAPT", "wrong_adapt"), ("Wrong FREEZE", "wrong_freeze"), ("Cells without benefit", "cells_without_benefit")): w(f"| {t} | " + " | ".join(f"{m[c]['printed'][k]} / {m[c]['corrected'][k]}" for c in C) + " |")
w("| Interval inclusion (nominal 0.90) | " + " | ".join(f"{f4(m[c]['printed']['inclusion'])} / {f4(m[c]['corrected']['inclusion'])}" for c in C) + " |")
w("| Share of the attainable gain kept, corrected: KGA / always adapt | " + " | ".join(f"{100 * (1 - m[c]['corrected']['regret']['kga'] / m[c]['corrected']['regret']['always_freeze']):.1f}% / {100 * (1 - m[c]['corrected']['regret']['always_adapt'] / m[c]['corrected']['regret']['always_freeze']):.1f}%" for c in C) + " |")
w("\nNo order between KGA and a fixed policy changes. KGA now makes one wrong FREEZE for Tent.\n")
w("## 3. Headline values: 15-type grid\n")
w("scikit-learn 1.9.0; points. The scored type is absent from fitting, except in the rows \"random cells\". Printed / corrected.\n")
w("| | " + " | ".join(NAME[c] for c in C) + " |\n|---|---|---|---|")
g = head["grid15"]
two = lambda f: " | ".join(f"{f(g[c]['printed'])}{'; ' if '/' in str(f(g[c]['printed'])) else ' / '}{f(g[c]['corrected'])}" for c in C)
w(f"| Regret of always adapt | {two(lambda x: format(x['always_adapt_regret_pp'], '.3f'))} |")
w(f"| Regret of always freeze | {two(lambda x: format(x['always_freeze_regret_pp'], '.3f'))} |")
w(f"| Cells without benefit | {two(lambda x: x['cells_without_benefit'])} |")
for k, t in (("random_cells", "random cells"), ("radius_from_seen_types", "radius from seen types"), ("radius_from_held_out_types", "radius from held-out types")):
    w(f"| KGA, {t}: regret | {two(lambda x: format(x[k]['regret_pp'], '.3f'))} |")
    w(f"| KGA, {t}: ADAPT/FREEZE/ABSTAIN | {two(lambda x: trip(x[k]))} |")
    w(f"| KGA, {t}: wrong ADAPT | {two(lambda x: x[k]['wrong_adapt'])} |")
    w(f"| KGA, {t}: inclusion (%) | {two(lambda x: format(x[k]['inclusion_pct'], '.1f'))} |")
w(f"| Point rule, type held out: regret | {two(lambda x: format(x['point_rule_type_held_out']['regret_pp'], '.3f'))} |")
w(f"| Point rule, type held out: wrong ADAPT | {two(lambda x: x['point_rule_type_held_out']['false_adapt'])} |")
w("\n- With the recomputed records SAR helps in 1,286 of 1,350 cells. Always adapt has lower regret than KGA for SAR with each of the three radii. For EATA it is lower than KGA with both held-out-type designs, and higher than KGA with random cells (0.283 against 0.254). KGA has lower regret than always adapt for Tent.")
w(f"- With the radius from seen types KGA made {wrong} wrong ADAPT decisions in {adapt:,}, all for EATA; with the radius from held-out types none.")
w("- The point rule has lower regret than KGA for all three adapters and makes 52, 35 and 48 wrong ADAPT decisions.")
w("- The printed advantage of KGA over both fixed policies for SAR is withdrawn.\n")
w("## 4. Coverage of the inventory\n")
w(f"All {len(inv)} rows of `INVENTORY.json` are accounted for: {len(inv) - len(no_row)} have a result row, {len(no_row)} have none for the reason given here.\n")
w("| Inventory row | Reason |\n|---|---|")
for i, t in no_row.items(): w(f"| {i} | {t} |")
w("")
w("## 5. The same printed value with different corrected values in two groups\n")
if clash:
    w("| Place | Printed | Corrected, by group |\n|---|---|---|")
    for c_ in clash: w(f"| {c_['file']}:{c_['line']} | {c_['printed']} | " + "; ".join(f"{a} ({', '.join(b)})" for a, b in c_["corrected"].items()) + " |")
else: w("None: no line has one printed value for which two groups give different corrected values.")
w("")
w("## 6. Statements that no longer hold as worded\n")
w("The new wording is in the packets `packets/main_panel.md` and `packets/fifteen.md`.\n")
w("| Place | Rows | Locating quotation | Why |\n|---|---|---|---|")
esc = lambda s: str(s).replace("|", "\\|").replace("\n", " ")
done = set()
for r in rows:
    k = (r["file"], r["quote"], tuple(r["ids"]))
    if r["holds"] != "yes" and k not in done:
        done.add(k)
        why = r["reason"] or next((x["reason"] for x in rows if (x["file"], x["quote"], tuple(x["ids"])) == k and x["reason"]), "")
        w(f"| {r['file']}{':' + str(r['line']) if r['line'] else ''} | {', '.join(r['ids'])} | `{esc(r['quote'][:150])}` | {esc(why)} |")
w("")
w("## 7. All rows, by paper file and place\n")
w("Bold: changed. `*`: the saved records do not give the printed value. S: statement or design constant without a number.\n")
cur = None
for r in rows:
    if r["file"] != cur:
        cur = r["file"]
        w(f"\n### {cur}\n\n| Line | Rows | Table | Item | Locating quotation | Printed | Saved records | Corrected | Holds |\n|---|---|---|---|---|---|---|---|---|")
    if r["is_number"]:
        a, b, c_ = esc(r["printed"]), esc(r["from_saved_records"]) + ("*" if r["reproduces"] is False else ""), esc(r["corrected"])
        if r["changed"]: c_ = f"**{c_}**"
        if r["status"] != "final": c_ += " (held)"
    else: a, b, c_ = "S", "", esc(r["corrected"] or "")[:160]
    q = "" if r["table"] else f"`{esc(r['quote'][:110])}`"
    w(f"| {r['line'] or ''} | {', '.join(r['ids'])} | {r['table'] or ''} | {esc(r['item'])} | {q} | {a} | {b} | {c_} | {r['holds']} |")
(P / "OLD_VS_NEW.md").write_text("\n".join(L) + "\n")
print(json.dumps(counts)); print("rows", len(rows), "clash", clash)
