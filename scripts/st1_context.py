"""Swift review with both taxonomies, source-specific evidence and frozen base scores."""
import argparse
import csv
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from st1_common import KEYS, ROOT, dataset, dump, fingerprint, read, rows, targets, metrics
from st1_test import OUT, export
from st1_review import inputs, RARE
from st1_full_stack import normalized
from st1_full_swift import ask, server
from st1_ensemble import table

DEST = OUT.parent/"swift_context_v3"
RULES = Path(__file__).with_suffix(".txt").read_text(encoding="utf8")
FIELDS = (*KEYS,"hazard_evidence","product_evidence","hazard_reason","product_reason",
          "hazard_confidence","product_confidence")
META = ("country","year","month","day","title","text")
CUES = [r"sulphur dioxide|sulfur dioxide",r"illegal dye|rhodamine|sudan (?:i|1)",
        r"jelly|jellies",r"konjac|carrageenan",r"choking",r"packaging fault",
        r"reason for recall / advisory:\s*chemical",r"unapproved establishment",
        r"undeclared ingredient",r"foreign matter",r"migration",r"processing fault"]


def verified(quote,record):
    # Preserve word order even if Swift condensed multiple excerpts.
    clean = lambda x:" ".join(x.casefold().split())
    text = clean(record["title"]+" "+record["text"])
    pieces = [clean(s) for s in re.split(r"\.{3,}|…",quote) if clean(s)]
    if not pieces or any(len(s)<4 for s in pieces):
        return False
    start = 0
    for s in pieces:
        pos = text.find(s,start)
        if pos < 0:
            return False
        start = pos+len(s)
    return True


def context(train,names):
    taxonomy = {}
    for j,k in enumerate(KEYS):
        taxonomy[k] = {}
        for name in names[j]:
            freq = Counter(r[k.split("-")[0]] for r in train if r[k]==name)
            taxonomy[k][name] = dict(n=sum(freq.values()),examples=[x for x,_ in freq.most_common(6)])
    samples = {}
    for pattern in CUES:
        match = re.compile(pattern,re.I)
        samples[pattern] = [r for r in train if match.search(r["title"]+" "+r["text"])]
    return taxonomy,samples


def plan(split,train,valid,names,info):
    records,prev,h = inputs(split,names)
    path = OUT/"probabilities.npz" if split=="test" else OUT.parent/"selection/cv.npz"
    with np.load(path) as z:
        probs = [h,z["p"]]
    if split=="test":
        with (ROOT/"data/incidents_test_unlabeled.csv").open(encoding="utf-8-sig",newline="") as f:
            meta = {"test:"+r[""]:r for r in csv.DictReader(f)}
    else:
        meta = {r["uid"]:r for r in valid}
    for r in records:
        r.update({k:meta[r["uid"]][k] for k in META})
    taxonomy,samples = info
    ranks = [np.argsort(-p,axis=1) for p in probs]
    margins = [np.take_along_axis(p,ix[:,:2],axis=1) for p,ix in zip(probs,ranks)]
    review = np.stack([m[:,0]-m[:,1]<.25 for m in margins],axis=1)
    rare = [names[0].index(k) for k in RARE]
    focus = np.isin(prev[:,0],rare)|np.isin(h.argmax(1),rare)|(h[:,rare].max(1)>=.15)
    review[:,0] |= focus
    text = lambda r:r["title"]+" "+r["title"]+" "+r["text"]
    tf = TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True,dtype=np.float32)
    ref = tf.fit_transform(map(text,train))
    keys = [normalized(t) for t in train]
    country = np.array([t["country"] for t in train])
    jobs = []
    for i in np.flatnonzero(review.any(1)).tolist():
        r = records[i]
        local = r["country"]
        title_body = text(r)
        stats = {}
        for pattern,examples in samples.items():
            if re.search(pattern,title_body,re.I):
                stats[pattern] = dict(all_train=Counter(t[KEYS[0]] for t in examples),
                                      same_country=Counter(t[KEYS[0]] for t in examples if t["country"]==local))
        sim = (tf.transform([title_body])@ref.T).toarray()[0]*(1+.25*(country==local))
        order = np.argsort(-sim)
        identity = normalized(r)
        nearest = [n for n in order if sim[n]>.025 and keys[n]!=identity]
        selected = nearest[:3]
        for j,k in enumerate(KEYS):
            if review[i,j]:
                for c in ranks[j][i,:3]:
                    idx = next((n for n in nearest if train[n][k]==names[j][c]),None)
                    if idx is not None and idx not in selected:
                        selected.append(idx)
        ex = [{k:train[n][k] for k in ("country","year","title","hazard","product",*KEYS)}
              for n in selected]
        scores = {k:{names[j][c]:round(float(probs[j][i,c]),4) for c in ranks[j][i,:4]}
                  for j,k in enumerate(KEYS)}
        body = dict(taxonomy=taxonomy,train_cues=stats,similar_train=ex,
                    model_suggestions=scores,target={k:r[k] for k in META})
        jobs.append(dict(i=i,uid=r["uid"],focus=bool(focus[i]),review=review[i].tolist(),
                         prompt=RULES+"\n"+json.dumps(body,ensure_ascii=False,separators=(",",":"))))
    jobs.sort(key=lambda job:not job["focus"])
    dump(DEST/split/"queue.json",jobs)
    print(split,len(jobs),"rare",int(focus.sum()),"max chars",max(len(j["prompt"]) for j in jobs),flush=True)
    return records,prev,probs,jobs


def query(url,job,path,names):
    if path.exists() and read(path)["status"]=="ok":
        return read(path)
    row = dict(i=job["i"],trace=read(path)["trace"] if path.exists() else [],status="error")
    try:
        enums = dict(zip(KEYS,names))
        enums.update({field:["high","medium","low"] for field in FIELDS[-2:]})
        obj = ask(url,job["prompt"],FIELDS,0.,row["trace"],enums=enums)
        for j,k in enumerate(KEYS):
            if obj[k] not in names[j]:
                raise ValueError("Invalid label")
        row.update(answer=obj,status="ok")
    except (ValueError,KeyError,OSError,TypeError) as exc:
        row["error"] = str(exc)
    dump(path,row)
    return row


def cache_path(split,job):
    return DEST/split/"responses"/(fingerprint(job)+".json")


def decide(split,task,names):
    records,prev,probs,jobs = task
    result = {k:prev.copy() for k in ("previous","rare","hazard","both","conservative")}
    audit = []
    for job in jobs:
        i = job["i"]
        row = read(cache_path(split,job))
        if row["status"]!="ok":
            continue
        obj = row["answer"]
        for j,k in enumerate(KEYS):
            if not job["review"][j]:
                continue
            c = names[j].index(obj[k])
            conf = obj[FIELDS[6+j]].lower().strip()
            match = verified(obj[FIELDS[2+j]],records[i])
            supported = match and conf=="high"
            if supported:
                result["both"][i,j] = c
                if j==0:
                    result["hazard"][i,j] = c
                    if job["focus"]:
                        result["rare"][i,j] = c
                if probs[j][i,c]>=.1 and (j or obj[k] not in RARE or probs[j][i,c]>=.5):
                    result["conservative"][i,j] = c
            audit.append(dict(uid=job["uid"],field=k,previous=names[j][prev[i,j]],proposed=obj[k],
                              confidence=conf,quote_ok=match,evidence=obj[FIELDS[2+j]],reason=obj[FIELDS[4+j]]))
    for k,p in result.items():
        export(DEST/split/f"{k}.csv",records,names,p)
    if audit:
        table(DEST/split/"decisions.csv",audit)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare",action="store_true")
    parser.add_argument("--basalt",type=Path,default=Path("C:/Basalt/basalt-v0.9.0-windows-x64"))
    args = parser.parse_args()
    train,valid,names = dataset()
    info = context(train,names)
    tasks = {s:plan(s,train,valid,names,info) for s in ("valid","test")}
    if args.prepare:
        return
    pending = []
    for split,(_,_,_,jobs) in tasks.items():
        for job in jobs:
            path = cache_path(split,job)
            if not path.exists() or read(path)["status"]!="ok":
                pending.append((job,path))
    if pending:
        with server(args.basalt,DEST) as url,ThreadPoolExecutor(max_workers=12) as pool:
            fs = [pool.submit(query,url,job,path,names) for job,path in pending]
            errors = 0
            for i,f in enumerate(as_completed(fs),1):
                errors += f.result()["status"]!="ok"
                if i%20==0 or i==len(fs):
                    print(i,len(fs),"errors",errors,flush=True)
    outputs = {s:decide(s,t,names) for s,t in tasks.items()}
    for s,methods in outputs.items():
        gold = {r["uid"]:r for r in (valid if s=="valid" else rows("test"))}
        y = targets([gold[r["uid"]] for r in tasks[s][0]],names)
        report = {}
        before = methods["previous"]==y
        for k,p in methods.items():
            m = metrics(y,[np.eye(len(names[j]))[p[:,j]] for j in range(2)])
            m.update(fixed=(~before&(p==y)).sum(0).tolist(),spoiled=(before&(p!=y)).sum(0).tolist())
            report[k] = m
            print(s,k,round(m["st1"],6),m["fixed"],m["spoiled"])
        dump(DEST/s/"metrics.json",report)


if __name__=="__main__":
    main()
