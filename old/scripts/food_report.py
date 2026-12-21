"""Compare complete predictions on identical rows, without running any model."""
import argparse
import csv
from collections import Counter
from food_common import ROLES, RUNS, ROOT, run_data, dump, report


def load_csv(path, field="index", prefix=""):
    out = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            idx = r[field]
            if idx in out:
                raise ValueError(f"Duplicate {idx} in {path}")
            out[idx] = {k: r[prefix+k] for k in ROLES}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="lex")
    p.add_argument("--split", default="valid", choices=["valid","test"])
    a = p.parse_args()
    folder = RUNS/a.run/a.split
    ref, rows = run_data(a.split, folder)
    with (ROOT/f"data/incidents_{a.split}.csv").open(encoding="utf-8-sig", newline="") as f:
        positions = {r[""]: str(i) for i, r in enumerate(csv.DictReader(f))}
    ref_freq = {k: Counter(r[k] for r in ref) for k in ROLES}
    methods = {}
    if a.split == "valid":
        team = ROOT/"solutions/qwen_rerank/results/lex50/predictions.csv"
        if team.exists():
            for prefix in ("top1_", "swift_"):
                baseline = load_csv(team, "row_id", prefix)
                methods["team_"+prefix[:-1]] = {r["uid"]: baseline[positions[r[""]]] for r in rows}
    for path in sorted(folder.rglob("predictions.csv")):
        pred = load_csv(path)
        if set(pred) != {r[""] for r in rows}:
            raise ValueError(f"Wrong indices in {path}")
        methods[str(path.parent.relative_to(folder))] = {r["uid"]:pred[r[""]] for r in rows}
    if not folder.exists() or not methods:
        p.error("Run preview or rank first")
    # Compare products on exactly the same hazard-correct subset for each hazard source.
    if "." in methods and "swift_full" in methods:
        sources = {"cat": methods["."], "swift": methods["swift_full"]}
        for product, hazard in (("cat", "swift"), ("swift", "cat")):
            name = f"{product}_product_{hazard}_hazard"
            mixed = {uid: {"product": pred["product"], "hazard": sources[hazard][uid]["hazard"]}
                     for uid, pred in sources[product].items()}
            methods[name] = mixed
            with (folder / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["index", *ROLES])
                for r in rows:
                    writer.writerow([r[""], *(mixed[r["uid"]][k] for k in ROLES)])
    summary = {}
    print("rows", len(rows), " ST2   hazard F1  product F1|hazard  method")
    for name, preds in methods.items():
        m = report(rows, preds)
        print(f"{m['st2']:.4f}   {m['hazard_f1']:.4f}     {m['product_f1']:.4f}             {name}")
        for k in ROLES:
            for band, matches in (("oos", lambda x:x==0), ("rare",lambda x:1<=x<=5),
                                  ("mid",lambda x:6<=x<=20), ("common",lambda x:x>20)):
                pairs = [(r[k], preds[r["uid"]][k]) for r in rows]
                tp = sum(t == y and matches(ref_freq[k][t]) for t,y in pairs)
                gold = sum(matches(ref_freq[k][t]) for t,y in pairs)
                n = sum(matches(ref_freq[k][y]) for t,y in pairs)
                m[k+"_"+band] = dict(correct=tp, gold=gold, predicted=n,
                                     precision=tp/n if n else None, recall=tp/gold if gold else None)
        summary[name] = m
    dump(folder/"comparison.json", summary)
    with (folder/"compare.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["uid","title","role","gold","frequency", *methods])
        for r in rows:
            for k in ROLES:
                w.writerow([r["uid"],r["title"],k,r[k],ref_freq[k][r[k]],
                            *(values[r["uid"]][k] for values in methods.values())])


if __name__ == "__main__":
    main()
