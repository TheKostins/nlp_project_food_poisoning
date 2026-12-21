"""Fit calibration and mixing on train OOF only. Apply unchanged to unseen splits."""
import csv
import json

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax, logsumexp
from sklearn.metrics import classification_report, confusion_matrix

from st1_common import KEYS, N, dump, f1, indices, metrics, read, save, targets


def collect(out, parts, nq, step, key, test, lexical="lr"):
    held, query = [], []
    for fold in range(N):
        folder = out / f"fold{fold}"
        if step:
            path = folder / f"epoch-{step/2:.1f}" / ("test.npz" if test else "logits.npz")
        elif lexical == "svr" and key in ("h", "p"):
            path = folder / ("svr_test.npz" if test else "svr.npz")
        else:
            path = folder / ("cpu_test.npz" if test else "cpu.npz")
        _, expected = indices(parts, fold, nq, test)
        with np.load(path) as cache:
            if not np.array_equal(cache["ix"], expected):
                raise ValueError(f"Misaligned predictions in {path}")
            values = cache[key]
        if not test:
            held.append((expected[:-nq], values[:-nq]))
        query.append(values[-nq:])
    oof = None
    if held:
        oof = np.empty((len(parts), values.shape[1]), dtype=values.dtype)
        for ix, z in held:
            oof[ix] = z
    return oof, np.stack(query)


def temperature(z, y, method="lr"):
    # A class absent from a particular training fold cannot calibrate that fold.
    target = z[np.arange(len(y)), y]
    ok = target > -1e3
    def nll(t):
        return float((logsumexp(z[ok]/t, axis=1) - target[ok]/t).mean())
    return float(minimize_scalar(nll, bounds=(.03 if method == "svr" else .15, 6.), method="bounded").x)


def tune(x, y, mask):
    # One simplex per task. Prefer a balanced mix if F1 ties.
    best = None
    for g in range(11):
        for l in range(11-g):
            w = np.array([g, l, 10-g-l]) / 10.
            pred = mix(x, w).argmax(1)
            score = f1(y[mask], pred[mask])
            key = (score, -float(w @ w))
            if best is None or key > best[0]:
                best = key, w.tolist()
    return best[1]


def mix(x, weights):
    return sum(p*w for p, w in zip(x, weights, strict=True))


def combine(out, parts, nq, y, step, test, recipe=None, lexical="lr"):
    params = dict(step=step, heads={})
    if lexical == "svr":
        params["lexical"] = lexical
    evals = {k: [] for k in ("giga", lexical, "retrieval", "ensemble")}
    oof, arrays = [], {}
    mask = np.ones(len(parts), dtype=bool)
    for j, key in enumerate(("h", "p")):
        train_probs, eval_probs, temps = [], [], []
        for i, (s, field, name) in enumerate(((step, key, "giga"), (0, key, lexical),
                                               (0, key+"_votes", "retrieval"))):
            z, q = collect(out, parts, nq, s, field, test, lexical)
            if i < 2:
                t = recipe["heads"][key]["temperature"][i] if test else temperature(z, y[:, j], name)
                temps.append(t)
                q = softmax(q/t, axis=2)
                if not test:
                    z = softmax(z/t, axis=1)
            if not test:
                train_probs.append(z)
                arrays[f"oof_{key}_{name}"] = z
            prob = q.mean(0)
            eval_probs.append(prob)
            evals[name].append(prob)
            arrays[f"{key}_{name}"] = prob
        if test:
            weights = recipe["heads"][key]["weights"]
        else:
            weights = tune(train_probs, y[:, j], mask)
            pred = mix(train_probs, weights)
            oof.append(pred)
            arrays[f"oof_{key}_ensemble"] = pred
            if j == 0:
                mask = pred.argmax(1) == y[:, j]
        params["heads"][key] = dict(temperature=temps, weights=weights)
        evals["ensemble"].append(mix(eval_probs, weights))
        arrays[f"{key}_ensemble"] = evals["ensemble"][-1]
    if not test:
        params["oof"] = metrics(y, oof)
    return params, evals, arrays


def routing_summary(truth, train_y, evals):
    result = {}
    for j, key in enumerate(KEYS):
        p = evals["ensemble"][j]
        top = np.argsort(-p, axis=1)[:, :2]
        freq = np.bincount(train_y[:, j], minlength=p.shape[1])
        wrong = top[:, 0] != truth[:, j]
        a, b = np.take_along_axis(p, top, axis=1).T
        lexical = "svr" if "svr" in evals else "lr"
        masks = dict(disagree=evals["giga"][j].argmax(1) != evals[lexical][j].argmax(1),
                     close=a-b < .15, rare=(freq[top] <= 25).any(1))
        masks["any"] = np.logical_or.reduce(list(masks.values()))
        masks["remaining"] = ~masks["any"]
        result[key] = {name: dict(n=int(m.sum()), errors=int((m & wrong).sum()),
                                  correct=int((m & ~wrong).sum()),
                                  second_correct=int((m & (top[:, 1] == truth[:, j])).sum()))
                       for name, m in masks.items()}
    return result


def write_report(folder, query, names, evals, arrays, train_y):
    folder.mkdir(exist_ok=True)
    truth = targets(query, names)
    summary = {k: metrics(truth, probs) for k, probs in evals.items()}
    for method, stats in summary.items():
        print(method, {k: round(v, 5) for k, v in stats.items()}, flush=True)
    dump(folder/"metrics.json", summary)
    if "giga" in evals and ("lr" in evals or "svr" in evals):
        routing = routing_summary(truth, train_y, evals)
        dump(folder/"routing.json", routing)
        print("Potential review by field (all rows)", {k: v["any"] for k, v in routing.items()})
    save(folder/"probabilities.npz", uids=[r["uid"] for r in query], **arrays)
    pred = [p.argmax(1) for p in evals["ensemble"]]
    details = {}
    for j, key in enumerate(KEYS):
        mask = pred[0] == truth[:, 0] if j else np.ones(len(query), dtype=bool)
        y, p = truth[mask, j], pred[j][mask]
        labels = list(range(len(names[j])))
        details[key] = dict(labels=names[j], matrix=confusion_matrix(y, p, labels=labels).tolist(),
                            scores=classification_report(y, p, labels=labels, target_names=names[j],
                                                         output_dict=True, zero_division=0))
    dump(folder/"classes.json", details)
    with (folder/"predictions.csv").open("w", newline="", encoding="utf-8-sig") as f, \
            (folder/"decisions.jsonl").open("w", encoding="utf8") as log:
        writer = csv.writer(f)
        writer.writerow(["index", *KEYS])
        for i, row in enumerate(query):
            writer.writerow([row[""], *(names[j][p[i]] for j, p in enumerate(pred))])
            example = {"uid": row["uid"], "title": row["title"]}
            for j, key in enumerate(KEYS):
                field = {"gold": row[key]}
                for model, probs in evals.items():
                    a = probs[j][i]
                    top = np.argsort(-a)[:3]
                    field[model] = dict(top=[[names[j][v], float(a[v])] for v in top],
                                        margin=float(a[top[0]]-a[top[1]]))
                example[key] = field
            print(json.dumps(example, ensure_ascii=False), file=log)


def report(out, train, query, names, cfg, test, lexical="lr", dest=None):
    if dest is None:
        dest = out / "svr" if lexical == "svr" else out
    y = targets(train, names)
    parts = np.array(cfg["parts"])
    if test:
        recipe = read(dest/"blend.json")
        _, evals, arrays = combine(out, parts, len(query), y, recipe["step"], True, recipe, lexical)
    else:
        candidates = []
        for step in range(1, 2*cfg["epochs"]+1):
            result = combine(out, parts, len(query), y, step, False, lexical=lexical)
            print("OOF", step/2, result[0]["oof"], flush=True)
            candidates.append(result)
        recipe, evals, arrays = max(candidates, key=lambda v: v[0]["oof"]["st1"])
        truth = targets(query, names)
        history = []
        print("epoch   Giga OOF   blend OOF   Giga valid   blend valid")
        for params, preds, data in candidates:
            scores = dict(epoch=params["step"]/2,
                          giga_oof=metrics(y, [data["oof_h_giga"], data["oof_p_giga"]]),
                          blend_oof=params["oof"], giga_valid=metrics(truth, preds["giga"]),
                          blend_valid=metrics(truth, preds["ensemble"]))
            history.append(scores)
            print(f'{scores["epoch"]:5.1f}   {scores["giga_oof"]["st1"]:.5f}    '
                  f'{scores["blend_oof"]["st1"]:.5f}     {scores["giga_valid"]["st1"]:.5f}      '
                  f'{scores["blend_valid"]["st1"]:.5f}')
        dump(dest/"epoch_metrics.json", history)
        dump(dest/"epochs.json", [v[0] for v in candidates])
        dump(dest/"blend.json", recipe)
    print("Chosen epoch", recipe["step"]/2, f"weights [Giga, {lexical}, retrieval]", recipe["heads"])
    write_report(dest / ("test" if test else "valid"), query, names, evals, arrays, y)
