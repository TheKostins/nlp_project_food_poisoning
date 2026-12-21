"""CatBoost ST1 rankers, one query per document, one candidate per category."""
import itertools
import subprocess
import sys
from pathlib import Path

import numpy as np
from catboost import CatBoostRanker, Pool
from scipy.special import softmax

from st1_common import N, dump, read, fingerprint, targets, metrics, save
from st1_blend import collect, temperature, write_report

THREADS = 6


def load_scores(out, parts, nq, steps, test):
    banks = []
    for key in ("h", "p"):
        bank = {}
        for name, step, field in ([(f"g{s}", s, key) for s in steps] +
                                  [("lr", 0, key), ("svr", 0, key),
                                   ("retrieval", 0, key+"_votes"), ("nearest", 0, key+"_rank")]):
            z, q = collect(out, parts, nq, step, field, test, name)
            # Keep one prediction per fold for the query split. This matches the
            # single-fold feature distribution seen on each OOF training row.
            values = q.reshape(-1, q.shape[-1])
            if not test:
                values = np.concatenate([z, values])
            if not np.isfinite(values).all():
                raise ValueError(f"Invalid scores {key} {name}")
            bank[name] = values.astype(np.float32)
        banks.append(bank)
    return banks


def entropy(p):
    return -(p*np.log(np.maximum(p, 1e-12))).sum(1, keepdims=True)


def features(banks, j, y, parts, nq, test):
    bank = banks[j]
    shape = bank["lr"].shape
    features = {}
    groups = []

    def add(group, **cols):
        for label, values in cols.items():
            features[group+"_"+label] = np.broadcast_to(values, shape)
            groups.append(group)

    def describe(group, p):
        top = np.partition(p, -2, axis=1)[:, -2:]
        rank = np.argsort(np.argsort(-p, axis=1, kind="stable"), axis=1)+1
        add(group, prob=p, rank=rank, gap=top[:, 1:]-p, entropy=entropy(p),
            margin=top[:, 1:]-top[:, :1])

    epochs = [k for k in bank if k.startswith("g")]
    trail = np.stack([softmax(bank[k], axis=1) for k in epochs])
    for k, p in zip(epochs, trail):
        describe(k, p)
    mean = trail.mean(0)
    describe("trajectory", mean)
    add("trajectory", std=trail.std(0), maximum=trail.max(0), minimum=trail.min(0),
        delta=trail[-1]-trail[0], late_delta=trail[-1]-trail[len(epochs)//2-1],
        variation=np.abs(np.diff(trail, axis=0)).mean(0),
        win_fraction=(trail == trail.max(2, keepdims=True)).mean(0))
    # Fixed scales only. No calibration on in-fold labels before fitting the stacker.
    for source in ("lr", "svr", "retrieval"):
        p = bank[source] if source == "retrieval" else softmax(bank[source], axis=1)
        describe(source, p)
        add(source, diff=p-mean, agrees=(p.argmax(1) == mean.argmax(1))[:, None])
        if source != "retrieval":
            add(source, raw=bank[source])
    add("retrieval", position=bank["nearest"])

    # Estimate joint category support using only each base model's reference split.
    opposite = np.mean([softmax(banks[1-j][k], axis=1) for k in epochs], axis=0)
    source_fold = np.repeat(np.arange(N), nq)
    if not test:
        source_fold = np.r_[parts, source_fold]
    prior = np.empty(shape, np.float32)
    conditional = np.empty(shape, np.float32)
    for f in range(N):
        tr = y[parts != f]
        counts = np.zeros((shape[1], opposite.shape[1]))
        np.add.at(counts, (tr[:, j], tr[:, 1-j]), 1)
        freq = counts.sum(1)/len(tr)
        mask = source_fold == f
        prior[mask] = freq
        conditional[mask] = opposite[mask] @ ((counts+10*freq[:, None])/(counts.sum(0)+10)).T
    add("prior", frequency=prior)
    add("cross", conditional=conditional, lift=conditional/np.maximum(prior, 1e-6),
        opposite_conf=opposite.max(1, keepdims=True), opposite_entropy=entropy(opposite))
    matrix = np.stack(list(features.values()), axis=-1).astype(np.float32, copy=False)
    return matrix, list(features), np.array(groups)


def fit(x, y, names):
    n, k, d = x.shape
    label = (np.arange(k)[None, :] == y[:, None]).astype(np.float32)
    pool = Pool(x.reshape(-1, d), label.ravel(), group_id=np.repeat(np.arange(n), k),
                feature_names=names, thread_count=THREADS)
    model = CatBoostRanker(loss_function="QuerySoftMax", iterations=160, depth=5,
                           learning_rate=.08, l2_leaf_reg=6., random_seed=42,
                           thread_count=THREADS, allow_writing_files=False, verbose=80)
    model.fit(pool)
    return model


def predict(model, x):
    return model.predict(x.reshape(-1, x.shape[-1]), thread_count=THREADS).reshape(x.shape[:2])


def compare(bank, y):
    result = {}
    for a, b in itertools.combinations([k for k in bank if k != "nearest"], 2):
        x, z = [bank[k][:len(y)].argmax(1) for k in (a, b)]
        result[a+" vs "+b] = dict(disagree=int((x != z).sum()),
            only_first_correct=int(((x == y) & (z != y)).sum()),
            only_second_correct=int(((z == y) & (x != y)).sum()),
            both_wrong=int(((z != y) & (x != y)).sum()))
    return result


def fit_oof(dest, key, x, y, parts, names, groups):
    n, k, _ = x.shape
    logits = np.empty((n, k))
    blocks = {"lr": groups == "lr", "svr": groups == "svr",
              "lr_and_svr": np.isin(groups, ["lr", "svr"]),
              "retrieval": groups == "retrieval", "cross": groups == "cross",
              "trajectory": groups == "trajectory",
              "giga_early": np.isin(groups, ["g1", "g2", "g3", "g4"]),
              "giga_late": np.isin(groups, [g for g in groups if g.startswith("g") and int(g[1:]) > 4])}
    shuffled = {name: np.empty((3, n, k)) for name, cols in blocks.items() if cols.any()}
    rng = np.random.default_rng(42)
    for f in range(N):
        held = parts == f
        print("CatBoost", key, "held-out fold", f, flush=True)
        model = fit(x[~held], y[~held], names)
        model.save_model(str(dest/f"{key}_fold{f}.cbm"))
        val = x[held]
        logits[held] = predict(model, val)
        temp = val.copy()
        permutations = [rng.permutation(len(val)) for _ in range(3)]
        for name, buf in shuffled.items():
            cols = blocks[name]
            for repeat in range(len(buf)):
                # Preserve all class rows for a document as a unit.
                temp[:, :, cols] = val[:, :, cols][permutations[repeat]]
                buf[repeat, held] = predict(model, temp)
            temp[:, :, cols] = val[:, :, cols]
    return logits, shuffled


def adjustment(logits, y, fit_mask):
    # One global prior correction per head, clipped to +/- 0.4 per logit.
    from st1_common import f1
    t = temperature(logits, y)
    freq = np.bincount(y, minlength=logits.shape[1])/len(y)
    rarity = -np.log(np.maximum(freq, 1/len(y)))
    rarity -= rarity.mean()
    best = (-np.inf, None)
    for strength in (0., .025, -.025, .05, -.05, .10, -.10, .15):
        shift = np.clip(strength*rarity, -.4, .4)
        pred = (logits/t + shift).argmax(1)
        score = f1(y[fit_mask], pred[fit_mask]) - .015*abs(strength)
        if score > best[0]:
            best = score, dict(temperature=t, strength=strength, shift=shift.tolist())
    return best[1]


def probability(z, cfg, corrected=True):
    return softmax(z/cfg["temperature"] + (np.array(cfg["shift"]) if corrected else 0.), axis=-1)


def diagnostics(dest, y, parts, logits, shuffled, agreement):
    base = metrics(y, logits)
    impacts = {}
    for j, key in enumerate(("h", "p")):
        impacts[key] = {}
        for name, repeats in shuffled[j].items():
            scores = []
            for values in repeats:
                pair = list(logits)
                pair[j] = values
                scores.append(base["st1"] - metrics(y, pair)["st1"])
            impacts[key][name] = dict(mean_st1_drop=float(np.mean(scores)), drops=scores)
        print(key, "permutation drop in ST1", {k: round(v["mean_st1_drop"], 5)
                                                for k, v in impacts[key].items()})
    calibrated = [np.empty_like(a) for a in logits]
    for f in range(N):
        mask = parts != f
        correct = np.ones(mask.sum(), bool)
        for j in range(2):
            cfg = adjustment(logits[j][mask], y[mask, j], correct)
            calibrated[j][~mask] = probability(logits[j][~mask], cfg)
            if not j:
                correct = probability(logits[j][mask], cfg).argmax(1) == y[mask, j]
    adjusted = metrics(y, calibrated)
    print("Stack OOF", base, flush=True)
    print("Stack OOF with prior adjustment", adjusted, flush=True)
    dump(dest/"diagnostics.json", dict(oof=base, prior_oof=adjusted, permutation=impacts,
                                       disagreement=agreement))
    save(dest/"oof.npz", h=logits[0], p=logits[1], h_adjusted=calibrated[0],
         p_adjusted=calibrated[1], parts=parts)
    return adjusted["st1"] > base["st1"] + .002


def prepare_test(out, dest, train, query, parts, names, args, steps):
    import st1_svr
    if read(out/"test.json")["query"] != fingerprint([[r["uid"], r["title"], r["text"]] for r in query]):
        raise ValueError("Wrong cached test order")
    st1_svr.run(out, train, query, parts, names, True)
    if any(not (out/f"fold{f}"/f"epoch-{s/2:.1f}"/"test.npz").exists()
           for f in range(N) for s in steps):
        dump(dest/"steps.json", steps)
        print("GPU inference for missing test logits only", flush=True)
        subprocess.run([str(args.gpu_python), "-B", "-u", str(Path(__file__).with_name("st1_gpu.py")),
                        str(out), "f1test", str(args.batch), str(dest)], check=True)


def run(out, train, query, names, cfg, args):
    test = args.stage == "stacktest"
    steps = list(range(1, 2*args.epochs+1))
    dest = out / f"stack-{args.epochs}"
    dest.mkdir(parents=True, exist_ok=True)
    parts = np.array(cfg["parts"])
    y = targets(train, names)
    nq = len(query)
    n = 0 if test else len(train)
    if test:
        recipe = read(dest/"recipe.json")
        if recipe["signature"] != fingerprint(cfg) or recipe["steps"] != steps:
            raise ValueError("Wrong stack configuration")
        prepare_test(out, dest, train, query, parts, names, args, steps)
    banks = load_scores(out, parts, nq, steps, test)
    logits, shuffled, agreement = [], [], {}
    raw = []
    for j, key in enumerate(("h", "p")):
        x, columns, groups = features(banks, j, y, parts, nq, test)
        model_path = dest/f"{key}.cbm"
        if test:
            model = CatBoostRanker()
            model.load_model(str(model_path))
            if model.feature_names_ != columns:
                raise ValueError("Stack feature order changed")
        else:
            agreement[key] = compare(banks[j], y[:, j])
            print(key, "LogReg vs SVR", agreement[key]["lr vs svr"])
            print(key, n*x.shape[1], "candidate rows,", len(columns), "features", flush=True)
            z, perm = fit_oof(dest, key, x[:n], y[:, j], parts, columns, groups)
            logits.append(z)
            shuffled.append(perm)
            print("CatBoost", key, "full OOF fit", flush=True)
            model = fit(x[:n], y[:, j], columns)
            model.save_model(str(model_path))
        raw.append(predict(model, x[n:]).reshape(N, nq, -1))
        del x
    if not test:
        use_prior = diagnostics(dest, y, parts, logits, shuffled, agreement)
        adjustments = []
        mask = np.ones(len(y), bool)
        for j in range(2):
            adj = adjustment(logits[j], y[:, j], mask)
            adjustments.append(adj)
            if not j:
                mask = probability(logits[j], adj, use_prior).argmax(1) == y[:, j]
        recipe = dict(signature=fingerprint(cfg), steps=steps, heads=adjustments, use_prior=use_prior)
    evals = {k: [] for k in ("giga", "lr", "svr", "catboost", "prior", "ensemble")}
    arrays = {}
    for j, key in enumerate(("h", "p")):
        adj = recipe["heads"][j]
        for name, field in (("giga", f"g{min(6, len(steps))}"), ("lr", "lr"), ("svr", "svr")):
            z = banks[j][field]
            if not test:
                adj[name] = temperature(z[:n], y[:, j], name)
            evals[name].append(softmax(z[n:].reshape(N, nq, -1)/adj[name], axis=2).mean(0))
        arrays[key+"_ranker_logits"] = raw[j]
        evals["catboost"].append(probability(raw[j], adj, False).mean(0))
        evals["prior"].append(probability(raw[j], adj).mean(0))
        evals["ensemble"].append(evals["prior" if recipe["use_prior"] else "catboost"][-1])
        for method, values in evals.items():
            arrays[key+"_"+method] = values[-1]
    if not test:
        dump(dest/"recipe.json", recipe)
    print("Selected prior correction:", recipe["use_prior"], flush=True)
    write_report(dest/("test" if test else "valid"), query, names, evals, arrays, y)
