"""Build independent reranking jobs and evaluate complete runs offline."""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

from retrieval import DATA, ROLES, add_examples, dense, digest, prepare, read_split
from rerank import infer, load_jobs, load_predictions

ROOT = Path(__file__).resolve().parent / "artifacts"


def rank(scores, k):
    return np.argsort(-scores, axis=1, kind="stable")[:, :k]


def plan(args):
    cache = args.cache
    meta = json.loads((cache / "meta.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (cache / "inputs.jsonl").read_text(encoding="utf-8").splitlines()]
    with np.load(cache / "scores.npz") as scores:
        product = scores["names"] + scores["neighbors"]
        hazard = scores["margins"]
    if args.dense_weight:
        with np.load(cache / "dense.npz") as features:
            product += args.dense_weight * (features["names"] + features["neighbors"])
            meta["dense_model"] = str(features["model"])
    indices = {"product": rank(product, args.products), "hazard": rank(hazard, args.hazards)}
    jobs = []
    for i, (row_id, row) in enumerate(zip(meta["row_ids"], rows, strict=True)):
        job = {"id": row_id, "title": row["title"],
               "excerpt": " ".join(row["text"].split())[:args.chars]}
        for role in ROLES:
            job[role] = [meta[role][j] for j in indices[role][i]]
        jobs.append(job)
        if args.limit and len(jobs) >= args.limit:
            break

    if args.bm25_shots:
        if digest(DATA / "incidents_train.csv") != meta["sha256"]["train"]:
            raise ValueError("Train changed since prepare")
        train = read_split("train", gold=True)
        meta["bm25_shots"] = args.bm25_shots
        meta["example_row_ids"] = add_examples(jobs, train, args.bm25_shots, args.chars)

    args.run.mkdir(parents=True, exist_ok=False)
    path = args.run / "jobs.jsonl"
    path.write_text("".join(json.dumps(j, ensure_ascii=False) + "\n" for j in jobs), encoding="utf-8")
    meta.update(cache=cache.name, jobs_sha256=digest(path), dense_weight=args.dense_weight,
                products=args.products, hazards=args.hazards, chars=args.chars, limit=args.limit)
    (args.run / "plan.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    print(f"{args.run}: {len(jobs)} incidents. No inference requested.")


def recall(jobs, gold, role, inventory):
    hits = [y in job[role] for job, y in zip(jobs, gold, strict=True)]
    known = sum(y in inventory for y in gold)
    return {"k": len(jobs[0][role]), "known": known, "hits": sum(hits),
            "recall": sum(hits) / len(jobs), "recall_known": sum(hits) / known if known else None}


def score(gold, predictions):
    correct = gold.hazard == predictions.hazard
    h = float(f1_score(gold.hazard, predictions.hazard, average="macro"))
    p = float(f1_score(gold.loc[correct, "product"], predictions.loc[correct, "product"],
                       average="macro")) if correct.any() else 0.0
    return {"st2": (h + p) / 2, "hazard_f1": h, "product_f1_conditional": p,
            "hazard_correct": int(correct.sum()),
            "product_f1_all": float(f1_score(gold["product"], predictions["product"], average="macro"))}


def evaluate(args):
    jobs = load_jobs(args.run)
    meta = json.loads((args.run / "plan.json").read_text(encoding="utf-8"))
    split = meta["split"]
    if digest(DATA / f"incidents_{split}.csv") != meta["sha256"][split]:
        raise ValueError("Evaluation CSV changed since prepare")
    ids = [job["id"] for job in jobs]
    gold = read_split(split, gold=True).loc[ids, list(ROLES)]
    first = gold.copy()
    report = {"split": split, "n": len(ids), "excluded": meta["excluded"], "retrieval": {}}
    for role in ROLES:
        first[role] = [job[role][0] for job in jobs]
        report["retrieval"][role] = recall(jobs, gold[role], role, set(meta[role]))
    report["top1"] = score(gold, first)
    stem = "retrieval"
    if not args.retrieval_only:
        results = load_predictions(args.run, jobs)
        if len(results) != len(jobs):
            raise ValueError(f"Only {len(results)}/{len(jobs)} predictions. Resume infer first.")
        predicted = first.copy()
        for role in ROLES:
            predicted[role] = [job[role][results[job["id"]][role]] for job in jobs]
        report["reranked"] = score(gold, predicted)
        report["product_only"] = score(gold, first.assign(product=predicted["product"]))
        report["hazard_only"] = score(gold, first.assign(hazard=predicted.hazard))
        predicted.to_csv(args.run / "predictions.csv", index_label="row_id")
        stem = "metrics"
    summary = json.dumps(report, indent=2)
    (args.run / f"{stem}.json").write_text(summary + "\n", encoding="utf-8")
    print(summary)


def positive(value):
    n = int(value)
    if n < 1:
        raise ValueError("Expected positive integer")
    return n


def name(value):
    if not value or Path(value).name != value or value == "..":
        raise ValueError("Use a single directory name")
    return value


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    commands = {key: sub.add_parser(key) for key in ("prepare", "dense", "plan", "infer", "evaluate")}
    for key in ("prepare", "dense", "plan"):
        commands[key].add_argument("--cache", type=name, default="valid")
    for key in ("plan", "infer", "evaluate"):
        commands[key].add_argument("--run", required=True, type=name)
    prep = commands["prepare"]
    prep.add_argument("--split", choices=("valid", "test"), default="valid")
    prep.add_argument("--keep-overlap", action="store_true")
    commands["dense"].add_argument("--model", default="BAAI/bge-base-en-v1.5")
    build = commands["plan"]
    build.add_argument("--products", type=positive, default=50)
    build.add_argument("--hazards", type=positive, default=10)
    build.add_argument("--chars", type=positive, default=1400)
    build.add_argument("--limit", type=positive)
    build.add_argument("--dense-weight", type=float, default=0.0)
    build.add_argument("--bm25-shots", type=positive, help="Add nearest labeled train examples per record")
    llm = commands["infer"]
    llm.add_argument("--base-url", required=True, help="Local OpenAI-compatible base URL ending in /v1")
    llm.add_argument("--model", required=True)
    llm.add_argument("--api", choices=("chat", "completions"), default="chat")
    llm.add_argument("--template", type=Path, help="Raw completions template with {prompt}")
    llm.add_argument("--extra", type=json.loads, default={}, help="Backend-specific JSON fields")
    llm.add_argument("--context", type=positive, default=65536)
    llm.add_argument("--batch-size", type=positive, default=12)
    llm.add_argument("--max-tokens", type=positive, help="Generation budget including reasoning")
    llm.add_argument("--parallel", type=int, choices=range(1, 5), default=1)
    llm.add_argument("--max-batches", type=positive, help="Process only the first N pending batches")
    llm.add_argument("--timeout", type=positive, default=600)
    llm.add_argument("--dry-run", action="store_true")
    commands["evaluate"].add_argument("--retrieval-only", action="store_true")
    args = parser.parse_args()
    if hasattr(args, "cache"):
        args.cache = ROOT / "cache" / args.cache
    if hasattr(args, "run"):
        args.run = ROOT / "runs" / args.run
    if args.command == "prepare":
        prepare(args.cache, args.split, args.keep_overlap)
    elif args.command == "dense":
        dense(args.cache, args.model)
    elif args.command == "plan":
        plan(args)
    elif args.command == "infer":
        infer(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
