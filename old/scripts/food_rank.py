"""OOF retrieval, per-label features, CatBoost ranking and diagnostics for ST2."""
import argparse
import os
import time
import warnings
from collections import Counter
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import bm25s
import numpy as np
from catboost import CatBoostRanker, Pool
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from threadpoolctl import threadpool_limits

from food_common import (ROLES, RUNS, data, dump, fingerprint, folds, log, passage,
                         read, save_predictions)
from retrieve_products import clean


def bm(docs, queries):
    engine = bm25s.BM25()
    engine.index([x.split() for x in docs], show_progress=False)
    return np.array([engine.get_scores(list(dict.fromkeys(x.split()))) for x in queries])


def char(train, query, names):
    v = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, dtype=np.float32)
    docs = v.fit_transform(train)
    q = v.transform(query)
    return (q @ docs.T).toarray(), (q @ v.transform(names).T).toarray()


def hazard_lr(ref, query):
    tf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    full = lambda rows: [r["title"] + "\n" + r["text"] for r in rows]
    model = OneVsRestClassifier(LogisticRegression(solver="liblinear", class_weight="balanced",
                                                   max_iter=400, random_state=42))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The solver 'liblinear' was deprecated", category=FutureWarning)
        model.fit(tf.fit_transform(full(ref)), [r["hazard"] for r in ref])
    scores = model.decision_function(tf.transform(full(query)))
    if scores.ndim == 1:
        scores = np.column_stack([-scores, scores])
    return model.classes_, scores


def generate(ref, queries, role, dense=None, adapted=None, lr_result=None):
    names, groups, counts = np.unique([r[role] for r in ref], return_inverse=True, return_counts=True)
    t, q = [[clean(r["title"]) for r in rows] for rows in (ref, queries)]
    d, b = [[clean(passage(r)) for r in rows] for rows in (ref, queries)]
    labels = [clean(n) for n in names]
    title, name = char(t, q, labels)
    doc_channels = dict(title=title, bm_title=bm(t, q), bm_body=bm(d, b))
    channels = dict(name=name, bm_label=bm(labels, q))
    if role == "hazard":
        classes, lr = hazard_lr(ref, queries) if lr_result is None else lr_result
        assert np.array_equal(classes, names)
        channels["lr"] = lr
    if dense is not None:
        vectors = lambda rows: np.stack([dense[r["uid"]] for r in rows])
        qry = vectors(queries)
        doc_channels["dense"] = qry @ vectors(ref).T
        channels["dense_label"] = qry @ np.stack([dense[role + ":" + n] for n in names]).T
    if adapted:
        for key, scores in adapted.items():
            channels[key] = scores
    # Keep document maxima and support among the nearest neighbors separately.
    support = {}
    evidence = np.zeros_like(title)
    for key, scores in doc_channels.items():
        high = np.full((len(names), len(queries)), -np.inf, np.float32)
        np.maximum.at(high, groups, scores.T)
        channels[key] = high.T
        near = np.argsort(-scores, axis=1)[:, :30]
        support[key] = np.array([np.bincount(groups[idx], minlength=len(names)) for idx in near])
        evidence += scores / np.maximum(scores.max(axis=1, keepdims=True), 1e-6)
    channels["lex"] = name + channels["title"]
    lookup = [np.flatnonzero(groups == j) for j in range(len(names))]
    ranks = {}
    for k, x in channels.items():
        order = np.argsort(-x, axis=1, kind="stable")
        ranks[k] = np.argsort(order, axis=1) + 1
        if k != "lr" and not k.startswith("tuned"):
            ranks[k][x <= 0] = len(names) + 1
    # Multiple checkpoints share one vote in RRF but have individual features in CatBoost.
    rrf = sum(1 / (10 + r) / (len(adapted) if k.startswith("tuned") else 1)
              for k, r in ranks.items())
    for i, row in enumerate(queries):
        top = 50 if role == "product" else 15
        keep = (ranks["lex"][i] <= top) | (rrf[i].argsort().argsort() >= len(names)-top)
        for k in ranks:
            keep |= ranks[k][i] <= (15 if k == "lr" else 8)
        ix = np.flatnonzero(keep)
        features = {"log_count": np.log1p(counts[ix]), "rrf": rrf[i, ix]}
        for k, x in channels.items():
            features[k] = x[i, ix]
            features[k + "_rank"] = ranks[k][i, ix]
            features[k + "_gap"] = x[i].max() - x[i, ix]
        for k, x in support.items():
            features[k + "_votes"] = x[i, ix]
        if adapted and len(adapted) > 1:
            values = list(adapted.values())
            features["tuned_delta"] = values[-1][i, ix] - values[0][i, ix]
        words = set(q[i].split())
        features["coverage"] = [len(words.intersection(labels[j].split())) /
                                max(1, len(set(labels[j].split()))) for j in ix]
        features["in_body"] = [int(" " + labels[j] + " " in " " + b[i] + " ") for j in ix]
        features["length"] = [len(labels[j]) for j in ix]
        best = [int(lookup[j][evidence[i, lookup[j]].argmax()]) for j in ix]
        matrix = np.column_stack(list(features.values())).astype("f")
        raw = matrix[:, list(features).index("rrf")].copy()
        if role == "hazard":
            raw += 2 / (1 + matrix[:, list(features).index("lr_rank")])
        yield dict(uid=row["uid"], labels=names[ix].tolist(), examples=[ref[j]["uid"] for j in best],
                   features=matrix, cols=list(features), raw=raw)


def fit(groups, gold, role, out, iterations):
    # No injected positive for missing labels. No contribution from constant-target groups.
    xs, ys, gids = [], [], []
    for i, g in enumerate(groups):
        target = gold[g["uid"]][role]
        if target in g["labels"] and len(g["labels"]) > 1:
            xs.append(g["features"])
            ys.extend(int(label == target) for label in g["labels"])
            gids.extend([i] * len(g["labels"]))
    print(role, "OOF groups with positive", len(xs), "/", len(groups), flush=True)
    pool = Pool(np.concatenate(xs), ys, group_id=gids, feature_names=groups[0]["cols"])
    model = CatBoostRanker(loss_function="QuerySoftMax", iterations=iterations, depth=6, learning_rate=.11,
                          random_seed=42, thread_count=6, allow_writing_files=False, verbose=50)
    model.fit(pool)
    model.save_model(str(out / (role + ".cbm")))
    return model


def make_jobs(groups, rows, gold, models, out, tag):
    jobs = {r["uid"]: dict(uid=r["uid"], notice=r["title"] + "\n" + " ".join(r["text"].split()),
                            examples=[], example_ids=[]) for r in rows}
    for role in ROLES:
        for g in groups[role]:
            job = jobs[g["uid"]]
            scores = models[role].predict(g["features"]) if models else g["raw"]
            order = np.argsort(-scores)
            job[role] = [g["labels"][j] for j in order[:50 if role == "product" else 15]]
            if role == "product":
                for j in order[:5]:
                    r = gold[g["examples"][j]]
                    job["examples"].append([passage(r)[:180], r["product"], r["hazard"]])
                    job["example_ids"].append(r["uid"])
            job[role + "_scores"] = [round(float(scores[j]), 6) for j in order[:len(job[role])]]
    with (out / (tag + ".jsonl")).open("w", encoding="utf8") as f:
        for job in jobs.values():
            log(f, job)
    return jobs


def save_groups(path, gs):
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, cols=gs[0]["cols"], x=np.concatenate([g["features"] for g in gs]),
                        sizes=[len(g["labels"]) for g in gs],
                        labels=[v for g in gs for v in g["labels"]],
                        examples=[v for g in gs for v in g["examples"]])
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["valid", "test"], default="valid")
    p.add_argument("--run", default="lex")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--iterations", type=int, default=180)
    p.add_argument("--dense", type=Path)
    p.add_argument("--tuned", type=Path, help="Giga cross-fitted score directory")
    p.add_argument("--tuned-epoch", type=float, action="append",
                   help="Repeat to stack Giga checkpoints. Same epochs for every fold and eval.")
    p.add_argument("--preview", action="store_true", help="Evaluate raw retrieval on holdout alone")
    args = p.parse_args()
    if args.tuned_epoch and (not args.tuned or any(e <= 0 or not (2*e).is_integer() for e in args.tuned_epoch)):
        p.error("--tuned-epoch requires --tuned and a positive multiple of 0.5")
    if args.tuned_epoch:
        args.tuned_epoch = sorted(set(args.tuned_epoch))
    out = RUNS / args.run / args.split
    out.mkdir(parents=True, exist_ok=True)
    ref, query = data(args.split)
    sig = fingerprint([ref, query, args.folds])
    cfg = dict(signature=sig, args={k: str(v) for k, v in vars(args).items() if k != "preview"})
    if args.tuned_epoch is None:
        cfg["args"].pop("tuned_epoch")
    if (out / "config.json").exists() and read(out / "config.json") != cfg:
        p.error("Use a new --run name for different settings")
    dump(out / "config.json", cfg)
    gold = {r["uid"]: r for r in ref}
    dense = None
    if args.dense:
        v = np.load(args.dense)
        if v["signature"].item() != fingerprint([ref, query]):
            raise ValueError("Wrong embedding cache")
        dense = dict(zip(v["uids"].tolist(), v["vectors"]))
    oof, final = ({k: [] for k in ROLES} for _ in range(2))
    start = time.monotonic()
    # Measure retrieval on the held-out split before waiting for OOF.
    for fold, tr, va in reversed(list(folds(ref, query, args.folds))):
        if args.preview and fold != "eval":
            continue
        print(fold, len(tr), len(va), round(time.monotonic()-start, 1), "s", flush=True)
        dump(out / (fold + ".json"), [r["uid"] for r in va])
        for role in ROLES:
            tuned = None
            if args.tuned and role == "product":
                tuned = {}
                names = sorted({r[role] for r in tr})
                for epoch in args.tuned_epoch or [None]:
                    source = args.tuned / fold
                    key = "tuned"
                    if epoch is not None:
                        source = source / f"epoch-{epoch:.1f}"
                        key = f"tuned_{epoch:.1f}"
                    with np.load(source / "scores.npz") as scores:
                        if (scores["signature"].item() != sig or scores["names"].tolist() != names
                                or scores["uids"].tolist() != [r["uid"] for r in va]):
                            raise ValueError(f"Giga fold mismatch: {source}")
                        tuned[key] = scores["scores"]
            path = out / f"{fold}_{role}.npz"
            if path.exists() and not args.tuned:
                with np.load(path) as cache:
                    cols = cache["cols"].tolist()
                    x, sizes = cache["x"], cache["sizes"]
                    labels, examples = cache["labels"].tolist(), cache["examples"].tolist()
                gs = []
                offset = 0
                for row, size in zip(va, sizes, strict=True):
                    sl = slice(offset, offset + size)
                    raw = x[sl, cols.index("rrf")].copy()
                    if role == "hazard":
                        raw += 2 / (1 + x[sl, cols.index("lr_rank")])
                    gs.append(dict(uid=row["uid"], labels=labels[sl], examples=examples[sl],
                                   features=x[sl], cols=cols, raw=raw))
                    offset += size
                print("cached", path, flush=True)
            else:
                gs = list(generate(tr, va, role, dense, tuned))
                save_groups(path, gs)
            (final if fold == "eval" else oof)[role].extend(gs)
        if fold == "eval" and (args.preview or args.split == "valid"):
            preview = out / "preview"
            preview.mkdir(exist_ok=True)
            raw_jobs = make_jobs(final, query, gold, None, preview, "jobs")
            evaluate(query, ref, raw_jobs, preview)
    if args.preview:
        return
    make_jobs(oof, ref, gold, None, out, "oof")
    models = {k: fit(oof[k], gold, k, out, args.iterations) for k in ROLES}
    jobs = make_jobs(final, query, gold, models, out, "jobs")
    evaluate(query, ref, jobs, out)


def evaluate(query, ref, jobs, out):
    diagnostics = {}
    for role in ROLES:
        freq = Counter(r[role] for r in ref)
        for band, check in {"all": lambda n: True, "oos": lambda n: n == 0,
                            "rare": lambda n: 0 < n <= 5, "known": bool}.items():
            subset = [r for r in query if check(freq[r[role]])]
            stats = {"n": len(subset)}
            for k in [1, 5, 10, 15 if role == "hazard" else 50]:
                stats[f"hits@{k}"] = sum(r[role] in jobs[r["uid"]][role][:k] for r in subset)
            diagnostics[role + "_" + band] = stats
            print(role, band, stats)
    dump(out / "recall.json", diagnostics)
    save_predictions(out, query, {uid: {k: j[k][0] for k in ROLES} for uid, j in jobs.items()})


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()

