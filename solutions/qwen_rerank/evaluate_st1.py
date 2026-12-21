"""Project saved ST2 predictions to train categories and score on filtered valid or full test."""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from pipeline import score
from rerank import load_jobs, load_predictions
from retrieval import DATA, ROLES, digest

HERE = Path(__file__).resolve().parent


def variants(frame):
    for col in frame:
        if col == "hazard" or col.endswith("_hazard"):
            prefix = col.removesuffix("hazard")
            yield prefix.rstrip("_") or "raw", frame[[prefix + r for r in ROLES]].set_axis(ROLES, axis=1)
    if "swift_product" in frame and "top1_product" in frame:
        for role in ROLES:
            yield role + "_only", pd.DataFrame({
                r: frame[("swift_" if r == role else "top1_") + r] for r in ROLES
            })


def test_frame(run):
    meta = json.loads((run / "plan.json").read_text())
    for split in ("train", "test"):
        if meta["sha256"][split] != digest(DATA / f"incidents_{split}.csv"):
            raise ValueError(f"{split} data mismatch in {run}")
    jobs = load_jobs(run)
    answers = load_predictions(run, jobs)
    return pd.DataFrame.from_records([
        {"row_id": job["id"],
         **{"top1_" + r: job[r][0] for r in ROLES},
         **{"swift_" + r: job[r][answers[job["id"]][r]] for r in ROLES}}
        for job in jobs if job["id"] in answers
    ], index="row_id")


def evaluate(local=False, test=False, partial=False):
    train = pd.read_csv(DATA / "incidents_train.csv", keep_default_na=False)
    split = "test" if test else "valid"
    data = pd.read_csv(DATA / f"incidents_{split}.csv", keep_default_na=False)
    if not test:
        keys = set(zip(train.title, train.text))
        data = data.loc[[(t, x) not in keys for t, x in zip(data.title, data.text)]]
    categories = {r: r + "-category" for r in ROLES}
    gold = data[list(categories.values())].set_axis(ROLES, axis=1)
    mapping = {r: train.groupby(r)[cat].agg(lambda s: s.mode().iat[0])
               for r, cat in categories.items()}

    runs = HERE / "artifacts/runs"
    if partial:
        frames = {name: test_frame(runs / name) for name in ("test_lex50", "test_lex50_bm25_3")}
        ids = frames["test_lex50"].index.intersection(frames["test_lex50_bm25_3"].index)
        data, gold = data.loc[ids], gold.loc[ids]
        frames = {name: frame.loc[ids] for name, frame in frames.items()}
    else:
        paths = {p.parent.name: p for p in sorted((HERE / "results").glob("*/predictions.csv"))}
        if local or (test and not any(name.startswith("test_") for name in paths)):
            for path in sorted(runs.glob("*/predictions.csv")):
                paths.setdefault(path.parent.name, path)
        frames = {}
        for name, path in paths.items():
            if name.startswith("test_") != test:
                continue
            if test and name.startswith("test_lex") and path.parent.parent == runs:
                frames[name] = test_frame(path.parent)
            else:
                frames[name] = pd.read_csv(path, index_col="row_id", keep_default_na=False)
    for run, frame in frames.items():
        if not frame.index.sort_values().equals(data.index.sort_values()):
            raise ValueError(f"Unexpected {split} IDs in {run}")
        for name, pred in variants(frame.loc[data.index]):
            projected = pd.DataFrame({r: pred[r].map(mapping[r]) for r in ROLES})
            if projected.isna().any().any():
                raise ValueError(f"Unknown train label in {run}, {name}")
            metrics = score(gold, projected)
            if test:
                metrics["st2_exact"] = score(data, pred)["st2"]
            yield dict(run=run, variant=name, n=len(pred),
                       st1=metrics.pop("st2"), **metrics, other_count=int(pred.hazard.eq("other").sum()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", action="store_true", help="Include additional local runs")
    parser.add_argument("--test", action="store_true", help="Score complete test runs")
    parser.add_argument("--partial", action="store_true", help="Compare Swift runs on shared test IDs")
    args = parser.parse_args()
    report = pd.DataFrame(evaluate(args.local, args.test or args.partial, args.partial))
    report.sort_values("st1", ascending=False, kind="stable").to_csv(
        sys.stdout, index=False, float_format="%.6f")
