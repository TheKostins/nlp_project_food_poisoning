"""Retrospective evaluation only. No competitor outputs enter our models or prompts."""
import csv
from urllib.request import urlopen

import numpy as np
from sklearn.metrics import f1_score

from st1_common import ROOT, KEYS, read, dump, dataset, rows, targets, metrics
from st1_ensemble import table
from st1_test import OUT


ROOT_URL = "https://raw.githubusercontent.com/Zhennor/Semeval-Task9-The-Food-Hazard-Detection-Challenge-2025/main/"
DEST = ROOT/"runs/st1/comparison/anastasia"


def winner(test,names):
    # File order and weights from submit/ensemble.py, not estimated from gold.
    pair = []
    for j,role in enumerate(("hazard","product")):
        models = ["aug1_deberta_512","aug1_deberta_768",
                  "original_deberta_multitask" if j else "aug1_deberta_1280",
                  "aug1_roberta_512","aug2_deberta_512"]
        weights = [.1842,.2632,.1053,.1842,.2632] if j else [.35,.35,.20,.05,.05]
        scores = []
        for model in models:
            file = DEST/f"{role}_{model}.json"
            if not file.exists():
                with urlopen(ROOT_URL+f"results/private/{role}/{model}.json", timeout=45) as resp:
                    data = resp.read()
                tmp = file.with_suffix(".tmp")
                tmp.write_bytes(data)
                tmp.replace(file)
            data = read(file)
            if [str(x["stt"]) for x in data] != [r[""] for r in test]:
                raise ValueError(file)
            p = np.array([[r[role+"_probabilities"][k] for k in names[j]] for r in data])
            scores.append(p/p.sum(1,keepdims=True))
        pair.append(np.average(scores,axis=0,weights=weights))
    return pair


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    _,_,names = dataset()
    test = rows("test")
    y = targets(test,names)
    systems = {"anastasia":winner(test,names)}
    for method in ("base","swift"):
        with (OUT/f"{method}.csv").open(encoding="utf-8-sig",newline="") as fp:
            rec = list(csv.DictReader(fp))
        if [r["index"] for r in rec] != [r[""] for r in test]:
            raise ValueError("Row order mismatch")
        pred = targets(rec,names)
        systems[method] = [np.eye(len(names[j]))[pred[:,j]] for j in range(2)]
    result,details = {},[]
    for method,pair in systems.items():
        result[method] = metrics(y,pair)
        for j,key in enumerate(KEYS):
            mask = pair[0].argmax(1)==y[:,0] if j else np.ones(len(y),bool)
            gold,pred = y[mask,j],pair[j][mask].argmax(1)
            score = f1_score(gold,pred,average="macro")
            np.testing.assert_allclose(score,result[method][("hazard_f1","product_f1")[j]])
            for c,name in enumerate(names[j]):
                n,m = int((gold==c).sum()),int((pred==c).sum())
                tp = int(((gold==c)&(pred==c)).sum())
                details.append(dict(method=method,field=key,label=name,support=n,predicted=m,
                                    tp=tp,fp=m-tp,fn=n-tp,f1=2*tp/(n+m) if n+m else ""))
    print(result)
    dump(DEST/"metrics.json",result)
    table(DEST/"classes.csv",details)
    table(DEST/"hazard_disagreements.csv",[
        dict(uid=r["uid"],title=r["title"],gold=r[KEYS[0]],fine=r["hazard"],
             **{k:names[0][p[0][i].argmax()] for k,p in systems.items()})
        for i,r in enumerate(test) if any(p[0][i].argmax()!=y[i,0] for p in systems.values())])


if __name__=="__main__":
    main()
