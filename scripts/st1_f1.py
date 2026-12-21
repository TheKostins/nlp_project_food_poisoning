"""ST1 postprocessing from cached fold predictions. Never fit to valid/test labels."""
import csv
import itertools
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.special import softmax

from sklearn.metrics import classification_report, confusion_matrix

from st1_common import KEYS, N, dump, f1, fingerprint, read, save, targets
from st1_blend import collect, temperature

MODES = ("plain", "half_bias", "bias", "expected")


def sources(out, parts, nq, steps, key, lexical, test=False):
    return {name: collect(out, parts, nq, step, field, test, lexical)
            for name, step, field in [(f"epoch-{s/2:.1f}", s, key) for s in steps]
            + [(lexical, 0, key), ("retrieval", 0, key+"_votes")]}


def weighted(bank, weights):
    return sum(w * bank[k] for k, w in weights.items() if w > 0)


def blend_search(bank, y, lexical):
    """Search contiguous checkpoint windows, then refine by greedy convex additions."""
    epochs = [k for k in bank if k.startswith("epoch-")]
    best = (-1., None)
    def consider(p, w):
        nonlocal best
        score = f1(y, p.argmax(1))
        if score > best[0]:
            best = score, w

    for start in range(len(epochs)):
        total = np.zeros_like(bank[epochs[start]])
        for stop in range(start, min(start+4, len(epochs))):
            total += bank[epochs[stop]]
            width = stop-start+1
            for l, r in itertools.product(range(4), repeat=2):
                g = 5-l-r
                if g < 1:
                    continue
                score = total * (g/width) + l*bank[lexical] + r*bank["retrieval"]
                w = {k: g/(5*width) for k in epochs[start:stop+1]}
                w.update({lexical: l/5, "retrieval": r/5})
                consider(score, w)
    for _ in range(4):
        old, w = best
        current = weighted(bank, w)
        for name, p in bank.items():
            for alpha in (.05, .1, .2, .35, .5):
                new = {k: v*(1-alpha) for k, v in w.items()}
                new[name] = new.get(name, 0.) + alpha
                consider((1-alpha)*current + alpha*p, new)
        if best[0] <= old:
            break
    return {k: w for k, w in best[1].items() if w > 0}


def bias_search(prob, truth):
    """Optimize class log offsets on exact macro F1 with shrinkage for scarce classes."""
    z = np.log(np.maximum(prob, 1e-12))
    counts = np.bincount(truth, minlength=z.shape[1])
    penalty = .00045 * (1 + 10/(counts+1))
    bound = np.minimum(1.6, .4 + np.sqrt(counts)/4)
    rng = np.random.default_rng(42)
    best = (-np.inf, None)
    for strength in (0., .12, -.06):
        prior = np.log(counts+1.)
        b = np.clip(strength*(prior.mean()-prior), -bound, bound)
        b[counts == 0] = 0
        for turn in range(4):
            moved = False
            for c in rng.permutation(len(counts)):
                if counts[c] == 0:
                    continue
                scores = z + b
                scores[:, c] = -np.inf
                other = scores.argmax(1)
                switch = scores[np.arange(len(z)), other] - z[:, c]
                # Only rows near an actual argmax change matter. Include boundaries and zero.
                cut = np.unique(switch[np.abs(switch) < bound[c]])
                if not len(cut):
                    continue
                edges = np.r_[-bound[c], cut, bound[c]]
                grid = (edges[1:] + edges[:-1]) / 2
                if len(grid) > 96:
                    grid = grid[np.linspace(0, len(grid)-1, 96, dtype=int)]
                local = b[c] + np.arange(-6, 7)*(.08 if turn < 2 else .025)
                grid = np.unique(np.clip(np.r_[grid, 0., local], -bound[c], bound[c]))
                # np.argmax breaks ties by the smaller index.
                def objective(v):
                    hit = (switch < v) | ((switch == v) & (c < other))
                    return f1(truth, np.where(hit, c, other)) - penalty[c]*v*v
                choice = max(grid, key=objective)
                if objective(choice) > objective(b[c]) + 1e-10:
                    moved = True
                    b[c] = choice
            if not moved:
                break
        score = f1(truth, (z+b).argmax(1)) - penalty @ (b*b)
        if score > best[0]:
            best = score, b.copy()
    return best[1]


def expected_labels(p):
    """Greedy single-row moves for sum of ratios of expected counts, no labels or quotas."""
    pred = p.argmax(1)
    n, k = p.shape
    mass = p.sum(0)
    count = np.bincount(pred, minlength=k).astype(float)
    tp = np.bincount(pred, weights=p[np.arange(n), pred], minlength=k)
    # One pseudo-example per class limits unstable gains when predicted mass is tiny.
    for _ in range(5):
        changed = 0
        for i in np.argsort(p.max(1), kind="stable"):
            a = pred[i]
            d = mass + count + 1.
            add = (tp + p[i])/(d+1) - tp/d
            remove = (tp[a]-p[i, a])/(d[a]-1) - tp[a]/d[a]
            add[a] = -np.inf
            b = int(add.argmax())
            if add[b] + remove <= 1e-10:
                continue
            pred[i] = b
            count[a] -= 1
            count[b] += 1
            tp[a] -= p[i, a]
            tp[b] += p[i, b]
            changed += 1
        if not changed:
            break
    return pred


def variants(p, bias):
    logp = np.log(np.maximum(p, 1e-12))
    return dict(plain=p.argmax(1), half_bias=(logp+.5*bias).argmax(1),
                bias=(logp+bias).argmax(1), expected=expected_labels(p))


def fit_head(raw, train_idx, held, truth, mask, lexical):
    bank, temps = {}, {}
    for k, (z, _) in raw.items():
        if k == "retrieval":
            bank[k] = z
        else:
            t = temperature(z[train_idx], truth[train_idx], k)
            temps[k] = t
            bank[k] = softmax(z.astype(float)/t, axis=1)
    idx = train_idx[mask]
    weights = blend_search({k: p[idx] for k, p in bank.items()}, truth[idx], lexical)
    prob = weighted(bank, weights)
    b = bias_search(prob[idx], truth[idx])
    params = dict(weights=weights, temperature=temps, bias=b.tolist())
    return params, prob[train_idx].argmax(1), variants(prob[held], b)


def pair_score(y, h, p):
    ok = h == y[:, 0]
    hf, pf = f1(y[:, 0], h), f1(y[ok, 1], p[ok])
    return dict(st1=(hf+pf)/2, hazard_f1=hf, product_f1=pf, hazard_correct=int(ok.sum()))


def fit(raw, parts, y, lexical, dest):
    # Cross-fit the postprocessor on existing OOF scores. Base models are not retrained.
    cv = [{m: np.empty(len(y), dtype=int) for m in MODES} for _ in range(2)]
    fold_params = []
    for f in range(N):
        tr, held = np.flatnonzero(parts != f), np.flatnonzero(parts == f)
        print("F1 calibration, holding out fold", f, flush=True)
        mask = np.ones(len(tr), dtype=bool)
        params = []
        for j in range(2):
            recipe, pred, decisions = fit_head(raw[j], tr, held, y[:, j], mask, lexical)
            params.append(recipe)
            for name, values in decisions.items():
                cv[j][name][held] = values
            if j == 0:
                mask = pred == y[tr, 0]
        fold_params.append(params)
    scores = []
    for h, p in itertools.product(MODES, repeat=2):
        a, b = cv[0][h], cv[1][p]
        row = dict(h=h, p=p, **pair_score(y, a, b))
        row["fold_st1"] = [pair_score(y[parts == f], a[parts == f], b[parts == f])["st1"]
                           for f in range(N)]
        scores.append(row)
    scores.sort(key=lambda r: -r["st1"])
    dump(dest/"cv.json", dict(combinations=scores, folds=fold_params))
    save(dest/"cv_predictions.npz", parts=parts,
         **{key+"_"+m: values for key, group in zip(("h", "p"), cv) for m, values in group.items()})
    for r in scores:
        print(f'OOF CV {r["h"]:>10} {r["p"]:>10} ST1 {r["st1"]:.5f} '
              f'H {r["hazard_f1"]:.5f} P {r["product_f1"]:.5f}')
    chosen = scores[0]
    print("Refitting on all OOF", flush=True)
    result = []
    idx = np.arange(len(y))
    mask = np.ones(len(y), dtype=bool)
    for j, key in enumerate(("h", "p")):
        params, pred, _ = fit_head(raw[j], idx, idx, y[:, j], mask, lexical)
        params["mode"] = chosen[key]
        if j == 0:
            mask = pred == y[:, 0]
        result.append(params)
    return result


def evaluate(dest, query, names, raw, params, test):
    folder = dest / ("test" if test else "valid")
    folder.mkdir(exist_ok=True)
    predictions, arrays = [], {}
    for key, head, model in zip(("h", "p"), raw, params):
        bank = {}
        for k, w in model["weights"].items():
            x = head[k][1]
            if k != "retrieval":
                x = softmax(x.astype(float)/model["temperature"][k], axis=2)
            bank[k] = x.mean(0)
        prob = weighted(bank, model["weights"])
        bias = np.array(model["bias"])
        outputs = variants(prob, bias)
        predictions.append(outputs)
        arrays[key+"_prob"] = prob
        arrays[key+"_biased"] = softmax(np.log(np.maximum(prob, 1e-12))+bias, axis=1)
        for mode, values in outputs.items():
            arrays[key+"_"+mode] = values
        print(key, model["mode"], "weights", model["weights"], flush=True)
    selected = [d[m["mode"]] for d, m in zip(predictions, params)]
    save(folder/"scores.npz", uids=[r["uid"] for r in query], **arrays)
    with (folder/"predictions.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["index", *KEYS])
        for i, row in enumerate(query):
            writer.writerow([row[""], *(names[j][a[i]] for j, a in enumerate(selected))])
    y = targets(query, names)
    scores = {}
    for m in (("plain",) if test else MODES):
        scores[m] = pair_score(y, predictions[0][m], predictions[1][m])
    scores["selected"] = pair_score(y, *selected)
    if not test:
        scores["hazard_only"] = pair_score(y, selected[0], predictions[1]["plain"])
        scores["product_only"] = pair_score(y, predictions[0]["plain"], selected[1])
    for m, values in scores.items():
        print(folder.name, m, values, flush=True)
    dump(folder/"metrics.json", scores)
    diagnostics = {}
    with (folder/"changes.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["uid", "field", "before", "after", "gold", "p_before", "p_after", "title"])
        for j, key in enumerate(KEYS):
            new, old = selected[j], predictions[j]["plain"]
            mask = selected[0] == y[:, 0] if j else np.ones(len(y), dtype=bool)
            labels = list(range(len(names[j])))
            prob = arrays[("h", "p")[j]+"_prob"]
            for i in np.flatnonzero(old != new):
                writer.writerow([query[i]["uid"], key, names[j][old[i]], names[j][new[i]],
                                 query[i][key], prob[i, old[i]], prob[i, new[i]], query[i]["title"]])
            diagnostics[key] = dict(labels=names[j], fixed_all=int(((old != y[:, j]) & (new == y[:, j])).sum()),
                spoiled_all=int(((old == y[:, j]) & (new != y[:, j])).sum()),
                matrix=confusion_matrix(y[mask, j], new[mask], labels=labels).tolist(),
                classes=classification_report(y[mask, j], new[mask], labels=labels, target_names=names[j],
                                              output_dict=True, zero_division=0))
            print(key, "fixed", diagnostics[key]["fixed_all"], "spoiled", diagnostics[key]["spoiled_all"])
    dump(folder/"classes.json", diagnostics)


def run(out, train, query, names, cfg, args):
    test = args.stage == "f1test"
    parts = np.array(cfg["parts"])
    lexical = args.lexical
    dest = out / f"f1-{args.epochs}-{lexical}"
    recipe_path = dest/"recipe.json"
    steps = list(range(1, 2*args.epochs+1))
    signature = fingerprint(cfg)
    if test:
        if not recipe_path.exists():
            raise SystemExit("Run f1 first with the same -Run, -Epochs and -Lexical")
        recipe = read(recipe_path)
        if recipe["signature"] != signature:
            raise ValueError("Data or fold assignment changed")
        params = recipe["heads"]
        steps = sorted({int(2*float(k[6:])) for m in params for k in m["weights"] if k.startswith("epoch-")})
        base = read(out/"test.json")
        if base["query"] != fingerprint([[r["uid"], r["title"], r["text"]] for r in query]):
            raise ValueError("Cached test rows changed")
        for f in range(N):
            folder = out/f"fold{f}"
            if not (folder/"cpu_test.npz").exists():
                raise FileNotFoundError(folder/"cpu_test.npz")
            for s in steps:
                path = folder/f"epoch-{s/2:.1f}"/"state.pt"
                if not path.exists():
                    raise FileNotFoundError(path)
        if lexical == "svr":
            import st1_svr
            st1_svr.run(out, train, query, parts, names, True)
        if any(not (out/f"fold{f}"/f"epoch-{s/2:.1f}"/"test.npz").exists()
               for f in range(N) for s in steps):
            print("GPU inference only, selected steps", steps, flush=True)
            dump(dest/"steps.json", steps)
            subprocess.run([str(args.gpu_python), "-B", "-u", str(Path(__file__).with_name("st1_gpu.py")),
                            str(out), "f1test", str(args.batch), str(dest)], check=True)
    raw = [sources(out, parts, len(query), steps, k, lexical, test) for k in ("h", "p")]
    if not test:
        params = fit(raw, parts, targets(train, names), lexical, dest)
        dump(recipe_path, dict(signature=signature, lexical=lexical, names=names, heads=params))
    evaluate(dest, query, names, raw, params, test)
