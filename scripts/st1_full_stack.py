"""Train two CPU rankers on aligned OOF scores. No in-sample training metrics."""
import argparse
import csv
import re
import time
from collections import Counter

import numpy as np
from scipy.special import softmax

from st1_common import ROOT, N, dataset, read, dump, fingerprint, targets, metrics
from st1_stack import load_scores, features, fit, predict
from st1_ensemble import load_bank, table, audit
from st1_blend import write_report


def normalized(row):
    return " ".join(row["text"].casefold().split()) or row["title"].casefold().strip()


def check_data(src, old, train, valid, names):
    cfg = read(src/"config.json")
    previous = read(old/"config.json")
    rows = train+valid
    if any(cfg[key] != previous[key] for key in ("signature", "names", "parts", "uids")):
        raise ValueError("Full and short models do not share a split")
    if (cfg["signature"] != fingerprint([train, valid]) or cfg["names"] != names
            or cfg["uids"] != [r["uid"] for r in train]):
        raise ValueError("Data or label order changed")
    parts = np.asarray(cfg["parts"])
    if len(parts) != len(train) or set(parts) != set(range(N)):
        raise ValueError("Invalid folds")
    seen = {normalized(r): r["uid"] for r in train}
    dup = {r["uid"]: seen[normalized(r)] for r in valid if normalized(r) in seen}
    val_keys = {normalized(v) for v in valid}
    details = []
    for f in range(N):
        fold = src/f"fold{f}"
        extra = read(fold/"augmented.json")
        ref = np.flatnonzero(parts != f)
        held = np.flatnonzero(parts == f)
        forbidden = {normalized(train[i]) for i in held}
        if any(normalized(train[i]) in forbidden for i in ref):
            raise ValueError("Duplicate text in two training folds")
        if any(not 0 <= r["parent"] < len(train) or parts[r["parent"]] == f
               or normalized(r) in forbidden for r in extra):
            raise ValueError("Augmentation leakage")
        for r in extra:
            if normalized(r) in val_keys:
                raise ValueError("Augmentation duplicates validation")
        expected = sorted(ref.tolist()+list(range(len(rows),len(rows)+len(extra))))
        for task in ("hazard","product"):
            info = read(fold/task/"training.json")
            if info["uid"] != [r["uid"] for r in rows+extra]:
                raise ValueError("Training index mismatch")
            order = info["order"]
            if len(order) != 2*cfg["epochs"] or any(
                    sorted(order[i]+order[i+1]) != expected for i in range(0,len(order),2)):
                raise ValueError("Unexpected training documents")
        with np.load(old/f"fold{f}"/"cpu.npz") as cache:
            if not np.isin(cache["neighbors"], ref).all():
                raise ValueError("Retrieval returned non-reference rows")
        details.append(dict(fold=f, held=len(held), train=len(ref), augmented=len(extra)))
    return cfg, parts, dict(folds=details, duplicates=dup)


def input_banks(src, old, cfg, parts, nq):
    short = load_scores(old, parts, nq, range(1,9), False)
    raw = load_bank(src, cfg, parts, nq)
    full = []
    for j,(z,q) in enumerate(raw):
        bank = {k:v for k,v in short[j].items() if not k.startswith("g")}
        for i in range(len(z)):
            bank[f"g{i+1}"] = np.vstack([z[i],q[i].reshape(-1,q.shape[-1])])
        full.append(bank)
    return short, full, raw


def document_features(records):
    coverage = {}
    for split in sorted({r["uid"].split(":")[0] for r in records}):
        path = ROOT/f"runs/st1/coverage/1024-128/{split}.csv"
        with path.open(encoding="utf-8-sig") as fp:
            coverage.update({r["uid"]:r for r in csv.DictReader(fp)})
    return np.array([[int(coverage[r["uid"]][k]) for k in ("tokens","windows","old_omitted")]
                     + [len(r["title"]),len(r["text"].splitlines())] for r in records],dtype=np.float32)


def matrix(short, full, j, y, parts, nq, records, sizes, labels, test=False):
    x, names, _ = features(full,j,y,parts,nq,test)
    cols = {}
    def trajectory(bank):
        return np.stack([softmax(v,axis=1) for k,v in bank[j].items() if k.startswith("g")])
    a, b = trajectory(full), trajectory(short)
    late, old = a[-4:].mean(0), b[-4:].mean(0)
    for i,p in enumerate(b,1):
        cols[f"short_{i}"] = p
    cols.update(short_mean=b.mean(0), short_std=b.std(0), short_delta=b[-1]-b[0],
                short_wins=(b==b.max(2,keepdims=True)).mean(0), short_late=old, full_late=late,
                full_short_gap=late-old, joint_mean=(late+old)/2, joint_min=np.minimum(late,old))
    for key,p in (("short",old),("full",late)):
        cols[key+"_late_gap"] = p.max(1,keepdims=True)-p
        cols[key+"_late_rank"] = np.argsort(np.argsort(-p,axis=1),axis=1)
    for k,z in enumerate(sizes.T):
        cols[f"doc_{k}"] = z[:,None]
    words = [set(re.findall(r"[a-z]{4,}",s.lower()))-{"other","food","product","products","with"}
             for s in labels]
    for field in ("title","text"):
        matches = []
        for r in records:
            tokens = Counter(re.findall(r"[a-z]{4,}",r[field].lower()))
            matches.append([sum(tokens[w] for w in group | {v.removesuffix("s") for v in group})
                            for group in words])
        cols["mentions_"+field] = np.log1p(matches)
    out = np.empty((*x.shape[:2],len(names)+len(cols)),np.float32)
    out[:,:,:len(names)] = x
    for i,v in enumerate(cols.values(),len(names)):
        out[:,:,i] = v
    if not np.isfinite(out).all():
        raise ValueError("Invalid stack features")
    return out, names+list(cols), late, old


def corrected(p, counts, strength):
    rarity = -np.log(counts+1.)
    shift = np.clip(strength*(rarity-rarity.mean()),-.55,.55)
    return softmax(np.log(np.maximum(p,1e-30))+shift,axis=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run",default="full_v1")
    args = parser.parse_args()
    src, old = ROOT/"runs/st1"/args.run, ROOT/"runs/st1/main"
    train, valid, names = dataset()
    cfg, parts, checks = check_data(src, old, train, valid, names)
    n, nq = len(train), len(valid)
    short, full, raw = input_banks(src, old, cfg, parts, nq)
    dest = src/"stack"/str(time.time_ns())
    dest.mkdir(parents=True)
    print(dest,checks,flush=True)
    dump(dest/"audit.json",checks)
    y = targets(train,names)
    records = train+valid*N
    sizes = document_features(records)
    recipe = dict(signature=cfg["signature"], names=names, heads={}, primary="catboost",
                  full_epochs=cfg["epochs"],short_epochs=4)
    outputs = {}
    arrays = {}
    for j,key in enumerate(("h","p")):
        x,columns,late,previous = matrix(short,full,j,y,parts,nq,records,sizes,names[j])
        print(key,x.shape,"fit documents",n,flush=True)
        model = fit(x[:n],y[:,j],columns)
        model.save_model(str(dest/f"{key}.cbm"))
        z = predict(model,x[n:]).reshape(N,nq,-1)
        weights = model.get_feature_importance(type="PredictionValuesChange")
        recipe["heads"][key] = dict(columns=columns,importance=dict(zip(columns,weights.tolist())),
                                    counts=np.bincount(y[:,j],minlength=len(names[j])).tolist())
        arrays[key+"_raw"] = z
        cb = softmax(z,axis=2)
        g = late[n:].reshape(N,nq,-1)
        s = previous[n:].reshape(N,nq,-1)
        arrays[key+"_full"],arrays[key+"_short"] = g,s
        c,l,o = cb.mean(0),g.mean(0),s.mean(0)
        methods = dict(catboost=c, full=l, short=o, blend=(c+l)/2,
                       both_giga=(l+o)/2, triple=(2*c+l+o)/4,
                       hybrid=c if j else l, reverse=l if j else c,
                       logit=softmax(z.mean(0),axis=1))
        for strength in (.05,.1,.2):
            methods[f"prior_{strength}"] = corrected(c,np.bincount(y[:,j],minlength=c.shape[1]),strength)
        for f in range(N):
            methods[f"cat_fold{f}"] = cb[f]
        for name,p in methods.items():
            outputs.setdefault(name,[]).append(p)
        del x
    dump(dest/"recipe.json",recipe)
    # Evaluation starts after both rankers and all predictions have been frozen.
    truth = targets(valid,names)
    clean = np.array([r["uid"] not in checks["duplicates"] for r in valid])
    with np.load(src/"valid/probabilities.npz") as data:
        if not np.array_equal(data["uids"],[r["uid"] for r in valid]):
            raise ValueError("Wrong reference order")
        outputs["original"] = [data["h"],data["p"]]
    outputs["ensemble"] = outputs[recipe["primary"]]
    clean_scores = {k:metrics(truth[clean],[a[clean] for a in pair]) for k,pair in outputs.items()}
    dump(dest/"clean.json",clean_scores)
    for k, pair in outputs.items():
        arrays[k+"_h"],arrays[k+"_p"] = pair
    arrays.update(h=outputs["ensemble"][0],p=outputs["ensemble"][1],clean=clean)
    write_report(dest/"valid",valid,names,outputs,arrays,y)
    audit(dest,raw,valid,truth,names,outputs)
    table(dest/"compare.csv",[dict(method=k,**metrics(truth,p),clean_st1=clean_scores[k]["st1"])
                              for k,p in outputs.items()])
    print("Complete",dest,flush=True)


if __name__ == "__main__":
    main()
