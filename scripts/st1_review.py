"""Independent Swift review of rare hazard boundaries. Never modifies test_v1."""
import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from st1_common import ROOT, KEYS, dataset, targets, dump, read, fingerprint, metrics
from st1_full_swift import ask, server
from st1_full_stack import normalized
from st1_test import OUT, digest, export
from st1_ensemble import table


RARE = {"food additives and flavourings","packaging defect","migration"}
FIELDS = ("hazard-category","hazard_evidence","rationale","ambiguous")


def inputs(split,names):
    if split=="test":
        from st1_common import blind_test
        records = blind_test()
        if digest(records)!=read(OUT/"locked.json")["query"]:
            raise ValueError("Test order changed")
        with (ROOT/"data/incidents_test_unlabeled.csv").open(encoding="utf-8-sig",newline="") as f:
            meta = {r[""]:r["country"] for r in csv.DictReader(f)}
        for r in records:
            r["country"] = meta[r[""]]
        with (OUT/"swift.csv").open(encoding="utf-8-sig",newline="") as f:
            saved = list(csv.DictReader(f))
        if [x["index"] for x in saved]!=[r[""] for r in records]:
            raise ValueError("Prediction order changed")
        with np.load(OUT/"probabilities.npz") as data:
            if data["uids"].tolist()!=[r["uid"] for r in records]:
                raise ValueError("Ensemble order changed")
            return records,targets(saved,names),data["h"]
    valid = dataset()[1]
    with np.load(OUT.parent/"selection/cv.npz") as data:
        records = [{k:valid[i][k] for k in ("","uid","title","text","country")} for i in data["ix"]]
        return records,np.column_stack([data[k].argmax(1) for k in ("h","p")]),data["h"]


def plan(records,pred,h,train,labels):
    rules = Path(__file__).with_name("st1_review_prompt.txt").read_text(encoding="utf8")
    rare = [labels.index(k) for k in RARE]
    selected = np.flatnonzero(np.isin(pred[:,0],rare) | np.isin(h.argmax(1),rare)
                              | (h[:,rare].max(1)>=.15))
    text = lambda r: r["title"]+" "+r["title"]+" "+r["text"]
    tf = TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True,dtype=np.float32)
    ref = tf.fit_transform(map(text,train))
    jobs = []
    for i in selected.tolist():
        r = records[i]
        identity = normalized(r)
        sim = (tf.transform([text(r)]) @ ref.T).toarray()[0]
        top = np.argsort(-h[i])[:3].tolist()
        allowed = sorted(set(top+[int(pred[i,0])]))
        examples = []
        for c in allowed:
            candidates = [j for j,x in enumerate(train) if x[KEYS[0]]==labels[c]
                          and normalized(x)!=identity]
            candidates.sort(key=lambda j:sim[j]*(1+.2*(train[j]["country"]==r["country"])),reverse=True)
            for j in candidates[:2]:
                if sim[j]>.025:
                    examples.append({k:train[j][k] for k in ("country","title","hazard",KEYS[0])})
        prompt = rules+"\n"+json.dumps(dict(allowed_categories=labels,train_examples=examples,
                      notice={k:r[k] for k in ("country","title","text")}),ensure_ascii=False)
        jobs.append(dict(i=i,uid=r["uid"],prompt=prompt,candidates=allowed))
    return jobs


def review(job,url,out,labels,records):
    path = out/"responses"/(fingerprint(job)+".json")
    if path.exists() and read(path)["status"]=="ok":
        return read(path)
    row = dict(i=job["i"],status="error",trace=[],change=None)
    try:
        obj = ask(url,job["prompt"],FIELDS,0.,row["trace"])
        r = records[job["i"]]
        c = labels.index(obj[KEYS[0]])
        quote = obj["hazard_evidence"].strip()
        if not obj["ambiguous"] and c in job["candidates"] and len(quote)>=4 and quote in r["title"]+"\n"+r["text"]:
            row["change"] = c
        row.update(status="ok",answer=obj)
    except (ValueError,KeyError,OSError,TypeError) as exc:
        row["error"] = str(exc)
    dump(path,row)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--basalt",type=Path,default=Path("C:/Basalt/basalt-v0.9.0-windows-x64"))
    parser.add_argument("--prepare",action="store_true")
    args = parser.parse_args()
    train,valid,names = dataset()
    root = OUT.parent/"swift_review_v2"
    tasks = {}
    for split in ("valid","test"):
        records,pred,h = inputs(split,names)
        jobs = plan(records,pred,h,train,names[0])
        dump(root/split/"queue.json",jobs)
        print(split,len(jobs),"reviews",flush=True)
        tasks[split] = records,pred,jobs
    if args.prepare:
        return
    with server(args.basalt,root) as url, ThreadPoolExecutor(max_workers=12) as executor:
        for split,(records,pred,jobs) in tasks.items():
            out = root/split
            new = pred.copy()
            errors = 0
            for row in executor.map(lambda job:review(job,url,out,names[0],records),jobs):
                errors += row["status"]!="ok"
                if row["change"] is not None:
                    new[row["i"],0] = row["change"]
            export(out/"predictions.csv",records,names,new)
            dump(out/"status.json",dict(errors=errors,changed=int((new!=pred).sum())))
            print(split,"errors",errors,"changed",int((new!=pred).sum()),flush=True)
    # The scoring step has no influence on routing, prompts or decisions.
    from st1_common import rows
    for split,(records,pred,jobs) in tasks.items():
        out = root/split
        gold = {r["uid"]:r for r in (valid if split=="valid" else rows("test"))}
        y = targets([gold[r["uid"]] for r in records],names)
        with (out/"predictions.csv").open(encoding="utf-8-sig",newline="") as f:
            new = targets(list(csv.DictReader(f)),names)
        result = {k:metrics(y,[np.eye(len(names[j]))[p[:,j]] for j in range(2)])
                  for k,p in (("previous",pred),("review",new))}
        dump(out/"metrics.json",result)
        print(split,result)
        changes = []
        for job in jobs:
            i = job["i"]
            changes.append(dict(uid=job["uid"],title=records[i]["title"],gold=names[0][y[i,0]],
                                previous=names[0][pred[i,0]],review=names[0][new[i,0]]))
        if changes:
            table(out/"changes.csv",changes)


if __name__=="__main__":
    main()
