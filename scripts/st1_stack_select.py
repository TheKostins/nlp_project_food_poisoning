"""Exploratory tuning on clean validation only. Fixed rankers, no test access."""
import argparse
import itertools
from pathlib import Path

import numpy as np
from scipy.special import softmax
from sklearn.model_selection import GroupKFold

from st1_common import dataset, metrics, targets, read, dump, fingerprint, save, f1
from st1_full_stack import corrected, normalized
from st1_ensemble import table
from st1_blend import write_report


def candidates(cache, key, counts):
    cb = softmax(cache[key+"_raw"],axis=-1)
    full, short = cache[key+"_full"],cache[key+"_short"]
    # No single-fold winners. Include every permutation of each weight pattern.
    folds = [(1,1,1)]
    for w in [(2,1,1),(2,2,1),(1,1,0)]:
        folds.extend(sorted(set(itertools.permutations(w))))
    variants = []
    for weights in folds:
        w = np.array(weights)/sum(weights)
        for model in [(1,0,0),(.5,.25,.25),(0,.5,.5),(0,1,0),(0,0,1)]:
            p = np.einsum("f,fnk->nk",w,model[0]*cb+model[1]*full+model[2]*short)
            for strength in [0.,.1,.2,.3]:
                cfg = dict(folds=w.tolist(), cat_full_short=model, prior=strength)
                variants.append((cfg,corrected(p,np.array(counts),strength)))
    return variants


def select(bank, truth, ix):
    # Match official order. Prefer a stable near-best solution by averaging
    # the top ten recipes rather than committing to one threshold.
    choices = []
    for j, entries in enumerate(bank):
        scores = np.array([f1(truth[ix,j],p[ix].argmax(1)) for _,p in entries])
        top = np.argsort(-scores,kind="stable")[:10]
        w = softmax(scores[top]/.005)
        p = sum(weight*entries[i][1] for weight,i in zip(w,top))
        choices.append((p,[dict(weight=float(weight),**entries[i][0]) for i,weight in zip(top,w)]))
        if j == 0:
            ix = ix[p[ix].argmax(1)==truth[ix,0]]
    return [a for a,_ in choices],[b for _,b in choices]


def replay(cache, stack, recipe):
    """Apply frozen weights to per-fold ranker logits and Giga probabilities."""
    pairs = []
    for key in ("h","p"):
        cb = softmax(cache[key+"_raw"],axis=-1)
        full,short = cache[key+"_full"],cache[key+"_short"]
        counts = np.asarray(stack["heads"][key]["counts"])
        result = np.zeros_like(cb[0],dtype=float)
        for item in recipe[key]:
            a,b,c = item["cat_full_short"]
            p = np.einsum("f,fnk->nk",item["folds"],a*cb+b*full+c*short)
            result += item["weight"]*corrected(p,counts,item["prior"])
        pairs.append(result)
    return pairs


def stability(bank, truth, clean, groups, dest):
    # Vary group allocation without changing the recipe search or looking at test.
    _, ids = np.unique(groups,return_inverse=True)
    rows = []
    for seed in range(10):
        split = np.random.default_rng(seed).permutation(ids.max()+1)[ids] % 5
        pred = [np.empty((len(clean),entries[0][1].shape[1])) for entries in bank]
        for f in range(5):
            p,_ = select(bank,truth,clean[split!=f])
            for j in range(2):
                pred[j][split==f] = p[j][clean[split==f]]
        rows.append(dict(seed=seed, **metrics(truth[clean],pred)))
    table(dest/"stability.csv",rows)
    values = np.array([r["st1"] for r in rows])
    print("Repeated 5-fold ST1 mean, min, max",values.mean(),values.min(),values.max())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stack",type=Path)
    a = parser.parse_args()
    src = a.stack
    cfg = read(src/"recipe.json")
    train, valid, names = dataset()
    if cfg["signature"] != fingerprint([train,valid]):
        raise ValueError("Dataset mismatch")
    y = targets(valid,names)
    with np.load(src/"valid/probabilities.npz") as z:
        if not np.array_equal(z["uids"],[x["uid"] for x in valid]):
            raise ValueError("Validation row mismatch")
        clean = np.flatnonzero(z["clean"])
        bank = [candidates(z,k,cfg["heads"][k]["counts"]) for k in ("h","p")]
        ref = {name:[z[f"{name}_{k}"] for k in ("h","p")]
               for name in ("original","catboost","both_giga","triple","prior_0.2")}
    groups = np.array([normalized(r) for r in valid])[clean]
    dest = src/"selection"
    dest.mkdir(exist_ok=True)
    predicted = [np.empty((len(clean),len(v))) for v in names]
    folds = np.full(len(clean),-1)
    history = []
    for f,(tr,va) in enumerate(GroupKFold(n_splits=5).split(clean,groups=groups)):
        scores,recipe = select(bank,y,clean[tr])
        for j in range(2):
            predicted[j][va] = scores[j][clean[va]]
        folds[va] = f
        history.append(dict(recipe=recipe,held=va.tolist()))
    assert np.all(folds>=0)
    report = {k:metrics(y[clean],[p[clean] for p in v]) for k,v in ref.items()}
    report["crossfit_valid"] = metrics(y[clean],predicted)
    final,recipe = select(bank,y,clean)
    report["refit_valid"] = metrics(y[clean],[p[clean] for p in final])
    print("Clean valid",report,flush=True)
    dump(dest/"metrics.json",report)
    dump(dest/"recipe.json",dict(h=recipe[0],p=recipe[1],history=history))
    with np.load(src/"valid/probabilities.npz") as cache:
        restored = replay(cache,cfg,read(dest/"recipe.json"))
        for actual,reference in zip(restored,final):
            np.testing.assert_allclose(actual,reference,rtol=1e-6,atol=1e-8)
    save(dest/"cv.npz",ix=clean,folds=folds,h=predicted[0],p=predicted[1])
    # Preserve cross-fitted decisions separately from the deliberately exploratory refit.
    write_report(dest/"cv",[valid[i] for i in clean],names,{"ensemble":predicted},
                 dict(h=predicted[0],p=predicted[1]),targets(train,names))
    write_report(dest/"refit",valid,names,{"ensemble":final},
                 dict(h=final[0],p=final[1]),targets(train,names))
    rows = []
    for j,key in enumerate(("h","p")):
        for name,pair in {**ref,"crossfit_valid":predicted,"refit_valid":final}.items():
            probs = pair if name=="crossfit_valid" else [p[clean] for p in pair]
            mask = probs[0].argmax(1)==y[clean,0] if j else np.ones(len(clean),bool)
            gt,pred = y[clean,j][mask],probs[j][mask].argmax(1)
            for c,label in enumerate(names[j]):
                n,m = int((gt==c).sum()),int((pred==c).sum())
                tp = int(((gt==c)&(pred==c)).sum())
                rows.append(dict(head=key,method=name,category=label,support=n,predicted=m,
                                 tp=tp,f1=2*tp/(n+m) if n+m else ""))
    table(dest/"classes.csv",rows)
    stability(bank,y,clean,groups,dest)


if __name__ == "__main__":
    main()
