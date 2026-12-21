"""Frozen ST1 inference. Read gold only in score(), after predicting both versions."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import contextlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from catboost import CatBoostRanker

from st1_common import ROOT, KEYS, N, blind_test, rows, dataset, read, dump, save, fingerprint, targets, metrics
from st1_full_stack import document_features, matrix, normalized
from st1_stack import load_scores, predict
from st1_stack_select import replay
from st1_full_swift import ask, server, TEMPLATE
from st1_ensemble import table

SRC = ROOT/"runs/st1/full_v1"
OLD = ROOT/"runs/st1/main"
STACK = SRC/"stack/1797771582141074900"
OUT = STACK/"test_v1"
STEPS = list(range(1,9))
POLICY = dict(margin=.25, cap=150, top=3)


def digest(query):
    return fingerprint([[r["uid"],r["title"],r["text"]] for r in query])


def freeze(train,valid,names,query):
    cfg = read(SRC/"config.json")
    other = read(OLD/"config.json")
    if (cfg["signature"]!=fingerprint([train,valid]) or cfg["names"]!=names or
            any(cfg[k]!=other[k] for k in ("signature","parts","names","uids"))):
        raise ValueError("Source data changed")
    sig = digest(query)
    if sig!=read(OLD/"test.json")["query"]:
        raise ValueError("Wrong query for lexical cache")
    stack = read(STACK/"recipe.json")
    if stack["signature"]!=cfg["signature"] or stack["names"]!=names:
        raise ValueError("Wrong rankers")
    recipes = read(STACK/"selection/recipe.json")
    lock = dict(query=sig,config=cfg,short=other,stack=stack,selection={k:recipes[k] for k in ("h","p")},
                prompt=TEMPLATE.read_text(encoding="utf8"),policy=POLICY,
                rankers={k:hashlib.sha256((STACK/f"{k}.cbm").read_bytes()).hexdigest() for k in ("h","p")})
    stamps = {}
    for f in range(N):
        for i in STEPS:
            ck = f"epoch-{i/2:.1f}"
            paths = [OLD/f"fold{f}"/ck/"state.pt"] + [
                SRC/f"fold{f}"/role/ck/"model.pt" for role in ("hazard","product")]
            for path in paths:
                stat = path.stat()
                stamps[str(path.relative_to(ROOT))] = [stat.st_size,stat.st_mtime_ns]
    lock["checkpoints"] = stamps
    dest = OUT/"locked.json"
    if dest.exists() and read(dest)!=lock:
        raise ValueError("Frozen recipe or inputs changed. Keep the previous run intact.")
    if not dest.exists():
        dump(dest,lock)
    dump(OUT/"steps.json",STEPS)
    print("Frozen recipe",fingerprint(lock),"documents",len(query),flush=True)
    return lock


def prepare(lock,train,query,names):
    import st1_svr
    parts = np.asarray(lock["config"]["parts"])
    st1_svr.run(OLD,train,query,parts,names,True)
    ix = len(train)+np.arange(len(query))
    for f in range(N):
        base = OLD/f"fold{f}"
        for path in (base/"cpu_test.npz",base/"svr_test.npz"):
            with np.load(path) as data:
                if not np.array_equal(data["ix"],ix):
                    raise ValueError(path)
                if "neighbors" in data and not np.isin(data["neighbors"],np.flatnonzero(parts!=f)).all():
                    raise ValueError("Wrong retrieval fold")
    document_features(query)


def gpu(python):
    env = dict(os.environ, ST1_BLIND_TEST="1", HF_HUB_OFFLINE="1", PYTHONUTF8="1",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",UNSLOTH_DISABLE_STATISTICS="1",
               UNSLOTH_LORA_BASE_INT8="0",TOKENIZERS_PARALLELISM="false")
    jobs = [(sum(not (OLD/f"fold{f}"/f"epoch-{i/2:.1f}"/"test.npz").exists()
                 for f in range(N) for i in STEPS),
             ["st1_gpu.py",OLD,"f1test","16",OUT]),
            (sum(not (OUT/f"full-{f}-{j}-{i}.npz").exists()
                 for f in range(N) for j in range(2) for i in STEPS),
             ["st1_test_gpu.py",SRC,OUT])]
    for remaining,(script,*args) in jobs:
        print(script,"pending",remaining,flush=True)
        if remaining:
            with subprocess.Popen([python,"-B","-u",ROOT/"scripts"/script,*args],env=env,cwd=ROOT,
                                  stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,
                                  encoding="utf8",errors="replace") as proc:
                try:
                    for line in proc.stdout:
                        print(line,end="",flush=True)
                    if proc.wait():
                        raise RuntimeError(f"{script} failed with exit {proc.returncode}")
                except BaseException:
                    if proc.poll() is None:
                        proc.terminate()
                    raise


def infer(lock,train,query,names):
    parts = np.asarray(lock["config"]["parts"])
    short = load_scores(OLD,parts,len(query),STEPS,True)
    full = []
    for j in range(2):
        bank = {k:v for k,v in short[j].items() if not k.startswith("g")}
        for i in STEPS:
            values = []
            for f in range(N):
                path = OUT/f"full-{f}-{j}-{i}.npz"
                with np.load(path) as cache:
                    z = cache["logits"]
                    if (cache["query"].item()!=lock["query"] or not np.isfinite(z).all()
                            or z.shape!=(len(query),len(names[j]))):
                        raise ValueError(path)
                    values.append(z)
            bank[f"g{i}"] = np.vstack(values)
        full.append(bank)
    return combine(lock,train,query,names,short,full)


def combine(lock,train,query,names,short,full):
    parts = np.asarray(lock["config"]["parts"])
    records = query*N
    sizes = document_features(records)
    cache = {}
    for j,k in enumerate(("h","p")):
        x,columns,a,b = matrix(short,full,j,targets(train,names),parts,len(query),
                               records,sizes,names[j],test=True)
        model = CatBoostRanker()
        model.load_model(str(STACK/f"{k}.cbm"))
        if model.feature_names_!=columns or columns!=lock["stack"]["heads"][k]["columns"]:
            raise ValueError("Ranker column order changed")
        for suffix,arr in (("raw",predict(model,x)),("full",a),("short",b)):
            cache[k+"_"+suffix] = arr.reshape(N,len(query),-1)
    pair = replay(cache,lock["stack"],lock["selection"])
    if any(not np.isfinite(p).all() or not np.allclose(p.sum(1),1) for p in pair):
        raise ValueError("Nonfinite or unnormalised scores")
    return pair,cache


def export(path,query,names,pred):
    table(path,[dict(index=r[""],**{key:names[j][pred[i,j]] for j,key in enumerate(KEYS)})
                for i,r in enumerate(query)])


def queue(pair,cache):
    review = {}
    for j,k in enumerate(("h","p")):
        p = pair[j]
        top = np.argsort(-p,axis=1)[:,:3]
        gap = np.diff(-np.take_along_axis(p,top[:,:2],axis=1),axis=1).ravel()
        votes = np.vstack([cache[k+"_"+v].argmax(2) for v in ("raw","full","short")])
        support = (votes==top[:,0]).mean(0)
        for i in np.flatnonzero((gap<POLICY["margin"]) | (support<.5)):
            review.setdefault(int(i),{})[j] = dict(top=top[i].tolist(),gap=float(gap[i]),support=float(support[i]))
    priority = lambda i:min(x["gap"]+.2*x["support"] for x in review[i].values())
    return [(i,review[i]) for i in sorted(review,key=priority)[:POLICY["cap"]]]


def swift(root,lock,train,query,names,base,jobs):
    fields = (*KEYS,"hazard_evidence","product_evidence","ambiguous")
    template = lock["prompt"].replace("{{HAZARD_CATEGORIES_JSON}}",json.dumps(names[0])).replace(
        "{{PRODUCT_CATEGORIES_JSON}}",json.dumps(names[1]))
    neighbors = []
    for f in range(N):
        with np.load(OLD/f"fold{f}"/"cpu_test.npz") as cache:
            neighbors.append(cache["neighbors"])
    def one(job):
        i,review = job
        r = query[i]
        examples = []
        pool = list(dict.fromkeys(np.stack([arr[i] for arr in neighbors],axis=1).ravel().tolist()))
        for j,info in review.items():
            for label in info["top"][:2]:
                for idx in pool:
                    t = train[idx]
                    if t[KEYS[j]]==names[j][label] and normalized(t)!=normalized(r):
                        ex = {k:t[k] for k in ("title",*KEYS)}
                        if ex not in examples:
                            examples.append(ex)
                        break
        notice = {k:r[k] for k in ("title","text")}
        prompt = template.replace("{{TRAIN_EXAMPLES_JSON}}",json.dumps(examples,ensure_ascii=False)).replace(
            "{{NOTICE_JSON}}",json.dumps(notice,ensure_ascii=False))
        tag = fingerprint([prompt,review,base[i].tolist()])
        path = OUT/"swift"/f"{i}-{tag[:12]}.json"
        if path.exists() and read(path)["status"]=="ok":
            return read(path)
        row = dict(i=i,uid=r["uid"],trace=[],status="error",updates={})
        try:
            answer = ask(url,prompt,fields,0.,row["trace"])
            row["answer"] = answer
            if any(answer[key] not in names[j] for j,key in enumerate(KEYS)):
                raise ValueError("Invalid Swift category")
            for j,info in review.items():
                c = names[j].index(answer[KEYS[j]])
                quote = answer[fields[j+2]].strip()
                if (not answer["ambiguous"] and c in info["top"][1:POLICY["top"]]
                        and len(quote)>=4 and quote in r["title"]+"\n"+r["text"]):
                    row["updates"][str(j)] = c
            row["status"] = "ok"
        except (ValueError,OSError,KeyError,TypeError) as exc:
            row["error"] = str(exc)
        dump(path,row)
        return row
    new = base.copy()
    errors = 0
    if jobs:
        with server(root,OUT) as url, ThreadPoolExecutor(max_workers=16) as executor:
            for n,row in enumerate(executor.map(one,jobs),1):
                if row["status"]=="ok":
                    for j,c in row["updates"].items():
                        new[row["i"],int(j)] = c
                else:
                    errors += 1
                if n%10==0 or n==len(jobs):
                    print("Swift",n,"/",len(jobs),"errors",errors,flush=True)
    dump(OUT/"review_stats.json",dict(requests=len(jobs),errors=errors,changed=(new!=base).sum(0).tolist()))
    return new


def score(query,names,variants):
    gold = rows("test")
    if digest(gold)!=digest(query):
        raise ValueError("Gold test rows differ from prediction order")
    y = targets(gold,names)
    result = {}
    for key,pred in variants.items():
        m = metrics(y,[np.eye(len(names[j]))[pred[:,j]] for j in range(2)])
        if key!="base":
            before = variants["base"]==y
            m.update(fixed=(~before & (pred==y)).sum(0).tolist(),spoiled=(before & (pred!=y)).sum(0).tolist())
        print(key,m,flush=True)
        result[key] = m
    dump(OUT/"metrics.json",result)


def launch():
    p = argparse.ArgumentParser()
    p.add_argument("--gpu",type=Path)
    p.add_argument("--basalt",type=Path)
    p.add_argument("--prepare",action="store_true")
    p.add_argument("--no-swift",action="store_true")
    a = p.parse_args()
    train,valid,names = dataset()
    query = blind_test()
    lock = freeze(train,valid,names,query)
    prepare(lock,train,query,names)
    if a.prepare:
        return
    gpu(a.gpu)
    pair,cache = infer(lock,train,query,names)
    base = np.column_stack([p.argmax(1) for p in pair])
    save(OUT/"probabilities.npz",uids=[r["uid"] for r in query],h=pair[0],p=pair[1],**cache)
    export(OUT/"base.csv",query,names,base)
    jobs = queue(pair,cache)
    dump(OUT/"queue.json",jobs)
    print("Base saved, Swift queue",len(jobs),flush=True)
    variants = dict(base=base)
    if not a.no_swift:
        variants["swift"] = swift(a.basalt,lock,train,query,names,base,jobs)
        export(OUT/"swift.csv",query,names,variants["swift"])
    score(query,names,variants)
    print("Complete",OUT)


def main():
    import ctypes
    import msvcrt
    from st1_full import Tee
    OUT.mkdir(exist_ok=True)
    with (OUT/"active.lock").open("a+b") as lock, (OUT/"run.log").open("a",encoding="utf8") as log:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        power = ctypes.windll.kernel32.SetThreadExecutionState
        power.argtypes = [ctypes.c_uint]
        power.restype = ctypes.c_uint
        with contextlib.redirect_stdout(Tee(sys.stdout,log)):
            power(0x80000001)
            try:
                launch()
            except BaseException:
                import traceback
                traceback.print_exc(file=log)
                raise
            finally:
                power(0x80000000)


if __name__=="__main__":
    main()
