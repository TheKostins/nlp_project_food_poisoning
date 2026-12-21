"""CPU-only ST1 selection from full-document LoRA logits. Never reads test."""
import argparse
import csv
import itertools
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax

from st1_common import ROOT, KEYS, N, dataset, dump, read, fingerprint, targets, metrics, f1, save
from st1_blend import temperature, write_report
from st1_f1 import bias_search


def load_bank(src, cfg, parts, nq):
    banks = []
    for j, role in enumerate(("hazard", "product")):
        k = len(cfg["names"][j])
        z = np.empty((2*cfg["epochs"], len(parts), k), dtype=np.float32)
        q = np.empty((len(z), N, nq, k), dtype=np.float32)
        for f in range(N):
            ix = np.flatnonzero(parts == f)
            expected = np.r_[ix, len(parts)+np.arange(nq)]
            for e in range(len(z)):
                file = src/f"fold{f}"/role/f"epoch-{(e+1)/2:.1f}"/"logits.npz"
                with np.load(file) as data:
                    a = data["logits"]
                    if (not np.array_equal(data["ix"], expected) or a.shape != (len(expected), k)
                            or not np.isfinite(a).all() or (a.max(1) < -1000).any()):
                        raise ValueError(f"Invalid logits or row order in {file}")
                    z[e, ix], q[e, f] = a[:len(ix)], a[len(ix):]
        banks.append((z, q))
    return banks


def mix(stack, weights):
    return np.einsum("i,i...->...", weights, stack)


def likelihood_weights(p, y):
    """Convex log-loss fit with moderate rare-class weighting and L2 shrinkage."""
    gold = p[:, np.arange(len(y)), y].astype(float)
    freq = np.bincount(y)[y]
    importance = freq.astype(float)**(-.35)
    importance *= (gold.max(0) > 0)
    importance /= importance.sum()

    def cost(w):
        prob = np.maximum(mix(gold, w), 1e-12)
        loss = -importance @ np.log(prob) + .015*(w @ w)
        grad = -(gold @ (importance/prob)) + .03*w
        return loss, grad

    result = minimize(cost, np.full(len(p), 1/len(p)), method="SLSQP", jac=True,
                      bounds=[(0, 1)]*len(p), constraints=dict(type="eq", fun=lambda w: w.sum()-1))
    if not result.success:
        raise RuntimeError(result.message)
    w = np.maximum(result.x, 0)
    return w/w.sum()


def macro_weights(p, y):
    # Search all contiguous windows, then add individual checkpoints conservatively.
    unit = np.eye(len(p))
    def score(w):
        return f1(y, mix(p, w).argmax(1)) - .003*(w @ w)
    w = max((unit[i:k].mean(0) for i in range(len(p)) for k in range(i+1, len(p)+1)), key=score)
    for _ in range(3):
        w = max([w]+[(1-a)*w+a*u for a in (.1, .25, .5) for u in unit], key=score)
    return w


def offsets(p, bias):
    return softmax(np.log(np.maximum(p, 1e-30))+bias, axis=-1)


def pool(z, w, mode):
    if mode == "prob":
        return mix(softmax(z, axis=-1), w)
    return softmax(mix(z, w), axis=-1)


def fit(z, y, ix):
    """Fit on the supplied OOF rows only. Each row has one held-out base model."""
    temps = np.array([temperature(a[ix], y[ix]) for a in z])
    a = z[:, ix]/temps[:, None, None]
    p = softmax(a, axis=-1)
    late = np.arange(len(z)) >= len(z)//2
    schemes = dict(late=late/late.sum(), nll=likelihood_weights(p, y[ix]),
                   macro=macro_weights(p, y[ix]))
    recipes = {}
    for key, w in schemes.items():
        for mode in ("prob", "logit"):
            base = pool(a, w, mode)
            b = bias_search(base, y[ix])
            for strength in (0., .5, 1.):
                name = f"{key}_{mode}_{strength:g}"
                recipes[name] = dict(weights=w.tolist(), mode=mode, bias=(strength*b).tolist(),
                                     temperature=temps.tolist())
    return recipes


def apply(z, recipe, folds=None):
    t = np.asarray(recipe["temperature"]).reshape((-1,)+(1,)*(z.ndim-1))
    p = pool(z/t, recipe["weights"], recipe["mode"])
    if folds is not None:
        if recipe["mode"] == "prob":
            p = mix(p, folds)
        else:
            # A class missing from one training fold must not veto the other folds.
            known = z[0] > -1000
            logp = np.log(np.maximum(p, 1e-30))
            mass = mix(known.astype(float), folds)
            avg = mix(logp*known, folds)/np.maximum(mass, 1e-12)
            p = softmax(np.where(mass > 0, avg, -1e4), axis=-1)
    return offsets(p, recipe["bias"])


def product_gate(banks, y):
    # Fixed anchor avoids changing the product fitting set between selection and refit.
    h = banks[0][0]
    return softmax(h[len(h)//2:], axis=-1).mean(0).argmax(1) == y[:, 0]


def crossfit(banks, y, parts):
    # Only the second level is cross-fitted. No refitting of the Giga models.
    predictions = [{}, {}]
    configs = {}
    gate = product_gate(banks, y)
    for f in range(N):
        train, held = np.flatnonzero(parts != f), np.flatnonzero(parts == f)
        configs[str(f)] = {}
        for j, (z, _) in enumerate(banks):
            idx = train[gate[train]] if j else train
            recipes = fit(z, y[:, j], idx)
            configs[str(f)][KEYS[j]] = recipes
            for name, recipe in recipes.items():
                if name not in predictions[j]:
                    predictions[j][name] = np.empty(z.shape[1:])
                predictions[j][name][held] = apply(z[:, held], recipe)
        print("Meta fold", f, "held", len(held), flush=True)
    return predictions, configs


def rank_pairs(cv, y, parts):
    rows = []
    for h, p in itertools.product(*cv):
        scores = [cv[0][h], cv[1][p]]
        m = metrics(y, scores)
        by_fold = [metrics(y[parts == f], [a[parts == f] for a in scores])["st1"] for f in range(N)]
        # Pooled macro F1 is primary. Fold mean reduces sensitivity to one split.
        value = .75*m["st1"]+.25*np.mean(by_fold)
        rows.append(dict(h=h, p=p, selection_score=float(value), **m,
                         **{f"fold{i}": v for i, v in enumerate(by_fold)}))
    return sorted(rows, key=lambda r: -r["selection_score"])


def reliability(p, y, parts, mask):
    # Different held-out subsets, so shrink towards equal weights. Diagnostic only.
    scores = []
    for f in range(N):
        ix = mask & (parts == f)
        scores.append(f1(y[ix], p[ix].argmax(1)))
    return .5/N + .5*softmax(np.array(scores)/.05)


def table(file, rows):
    with file.open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def audit(out, banks, valid, truth, names, methods):
    overlap = []
    for j, (_, q) in enumerate(banks):
        pred = {(f, (e+1)/2): q[e, f].argmax(1) for e in range(len(q)) for f in range(N)}
        for a, b in itertools.combinations(pred, 2):
            pa, pb = pred[a], pred[b]
            ea, eb = pa != truth[:, j], pb != truth[:, j]
            overlap.append(dict(field=KEYS[j], fold_a=a[0], epoch_a=a[1], fold_b=b[0], epoch_b=b[1],
                                disagree=int((pa != pb).sum()), both_wrong=int((ea & eb).sum()),
                                only_a_wrong=int((ea & ~eb).sum()), only_b_wrong=int((eb & ~ea).sum()),
                                error_jaccard=float((ea & eb).sum()/max(1,(ea | eb).sum()))))
    table(out/"overlap.csv", overlap)
    before, after = [np.column_stack([p.argmax(1) for p in methods[k]]) for k in ("original","ensemble")]
    changes = []
    for i, row in enumerate(valid):
        record = dict(uid=row["uid"], title=row["title"], product_scored_before=int(before[i,0]==truth[i,0]),
                      product_scored_after=int(after[i,0]==truth[i,0]))
        for j, field in enumerate(("hazard","product")):
            a, b, gold = before[i,j], after[i,j], truth[i,j]
            record[field+"_gold"] = names[j][gold]
            record[field+"_old"] = names[j][a]
            record[field+"_new"] = names[j][b]
            record[field+"_change"] = ("same" if a == b else "fixed" if b == gold
                                       else "spoiled" if a == gold else "changed_wrong")
        changes.append(record)
    table(out/"changes.csv", changes)


def report_valid(src, out, banks, valid, truth, names, y, heads, recipes, equal):
    baseline = read(src/"selection.json")
    def epoch(j, step, fold=None):
        z = banks[j][1][step-1]
        p = softmax(z/baseline["temperatures"][str(step)][j], axis=-1)
        return p.mean(0) if fold is None else p[fold]

    ref = [epoch(j, round(2*baseline[f"{role}_epoch"])) for j, role in enumerate(("hazard","product"))]
    if abs(metrics(truth, ref)["st1"]-baseline["valid"]["st1"]) > 1e-6:
        raise ValueError("Original ensemble cannot be reproduced")
    methods = {"original": ref, "ensemble": [], "without_bias": [], "reliability": []}
    checkpoint_rows, categories, comparisons = [], [], []
    for j, (_, q) in enumerate(banks):
        key = KEYS[j]
        head = heads[key]
        methods["ensemble"].append(apply(q, head, equal))
        methods["without_bias"].append(apply(q, dict(head, bias=0), equal))
        methods["reliability"].append(apply(q, head, head["diagnostic_folds"]))
        for f in range(N):
            methods.setdefault(f"fold{f}", []).append(apply(q[:, f], head))
    for i in range(1, len(banks[0][0])+1):
        for f in [*range(N), None]:
            ps = [epoch(j, i, f) for j in range(2)]
            checkpoint_rows.append(dict(epoch=i/2, fold="mean" if f is None else f, **metrics(truth, ps)))
    table(out/"checkpoints.csv", checkpoint_rows)
    for j, (_, q) in enumerate(banks):
        for name, recipe in recipes[j].items():
            pair = methods["ensemble"].copy()
            pair[j] = apply(q, recipe, equal)
            comparisons.append(dict(field=KEYS[j], variant=name, **metrics(truth, pair)))
    table(out/"valid_variants.csv", comparisons)
    for label, pair in methods.items():
        for j, key in enumerate(KEYS):
            mask = pair[0].argmax(1) == truth[:, 0] if j else np.ones(len(truth), bool)
            gold, pred = truth[mask, j], pair[j][mask].argmax(1)
            for c, category in enumerate(names[j]):
                tp = int(((gold == c) & (pred == c)).sum())
                n, m = int((gold == c).sum()), int((pred == c).sum())
                categories.append(dict(method=label, field=key, category=category, support=n,
                                       predicted=m, tp=tp, fp=m-tp, fn=n-tp,
                                       f1=2*tp/(n+m) if n+m else ""))
    table(out/"categories.csv", categories)
    audit(out, banks, valid, truth, names, methods)
    arrays = {f"{label}_{j}": a for label, pair in methods.items() for j,a in enumerate(pair)}
    arrays.update(h=methods["ensemble"][0], p=methods["ensemble"][1])
    write_report(out/"valid", valid, names, methods, arrays, y)
    print("Complete", out, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="full_v1")
    args = parser.parse_args()
    src = ROOT/"runs/st1"/args.run
    cfg = read(src/"config.json")
    train, valid, names = dataset()
    parts = np.asarray(cfg["parts"])
    if (cfg["signature"] != fingerprint([train, valid]) or cfg["names"] != names
            or cfg["uids"] != [r["uid"] for r in train] or len(parts) != len(train)
            or set(parts) != set(range(N))):
        raise ValueError("Dataset or fold mismatch")
    out = src/"ensemble"/str(time.time_ns())
    banks = load_bank(src, cfg, parts, len(valid))
    out.mkdir(parents=True)
    print("Output", out, flush=True)
    y = targets(train, names)
    cv, configs = crossfit(banks, y, parts)
    ranking = rank_pairs(cv, y, parts)
    table(out/"candidates.csv", ranking)
    dump(out/"crossfit.json", configs)
    winner = ranking[0]
    print("Selected on cross-fitted OOF", winner, flush=True)
    selected = [winner["h"], winner["p"]]
    cross = [cv[j][key] for j, key in enumerate(selected)]
    equal = np.full(N, 1/N)
    heads, oof, recipes = {}, [], []
    for j, (z, _) in enumerate(banks):
        mask = product_gate(banks, y) if j else np.ones(len(y), bool)
        fits = fit(z, y[:, j], np.flatnonzero(mask))
        recipes.append(fits)
        recipe = fits[selected[j]]
        w = reliability(cross[j], y[:, j], parts, mask)
        heads[KEYS[j]] = dict(name=selected[j], **recipe, folds=equal.tolist(),
                              diagnostic_folds=w.tolist())
        print(KEYS[j], selected[j], "epoch weights", np.round(recipe["weights"], 3),
              "diagnostic fold weights", np.round(w, 3), flush=True)
        oof.append(apply(z, recipe))
    plan = dict(signature=cfg["signature"], names=names, heads=heads,
                epochs=[(i+1)/2 for i in range(len(banks[0][0]))],
                crossfit=metrics(y, cross), refit=metrics(y, oof))
    dump(out/"recipe.json", plan)
    dump(out/"all_recipes.json", dict(zip(KEYS, recipes)))
    save(out/"oof.npz", parts=parts, uids=cfg["uids"], h=cross[0], p=cross[1],
         refit_h=oof[0], refit_p=oof[1])

    # Only now evaluate the frozen recipe and diagnostics on valid.
    truth = targets(valid, names)
    report_valid(src, out, banks, valid, truth, names, y, heads, recipes, equal)


if __name__ == "__main__":
    main()
