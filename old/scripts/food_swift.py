"""Open ST2 generation, optional prior LLM proposals, replayable logs and voting."""
import argparse
import json
import os
import time
from pathlib import Path
from urllib.error import HTTPError

from food_common import ROLES, RUNS, run_data, dump, fingerprint, lines, log, messages, passage, read, save_predictions
from llm_baseline_predict import classify_concurrently, request

SCHEMA = dict(type="object", properties={k: dict(type="string") for k in ROLES},
              required=list(ROLES), additionalProperties=False)


def source(folder, jobs):
    items = lines(folder / "responses.jsonl")
    index = {x["uid"]: x["answer"] for x in items if not x.get("retrieval_fallback")}
    if any(x["uid"] not in jobs for x in items) or len(items) != len(jobs):
        raise ValueError(f"Missing or incompatible rows in {folder}")
    return index


def expand_examples(root, jobs, ref):
    """Reuse the best supporting document per label from the eval retrieval cache."""
    import numpy as np
    docs = {r["uid"]: r for r in ref}
    uids = read(root / "eval.json")
    if uids != list(jobs):
        raise ValueError("Evaluation cache and jobs differ")
    seen = {uid: set() for uid in jobs}
    for job in jobs.values():
        job["examples"], job["example_ids"] = [], []
    for role, limit in (("product", 10), ("hazard", 5)):
        with np.load(root / f"eval_{role}.npz") as cache:
            labels, ids = cache["labels"].tolist(), cache["examples"].tolist()
            sizes = cache["sizes"].tolist()
        start = 0
        for uid, size in zip(uids, sizes, strict=True):
            stop = start + size
            lookup = dict(zip(labels[start:stop], ids[start:stop], strict=True))
            start = stop
            job = jobs[uid]
            count = 0
            for name in job[role]:
                row = docs[lookup[name]]
                excerpt = passage(row)[:300]
                key = " ".join(excerpt.casefold().split())
                if key in seen[uid]:
                    continue
                seen[uid].add(key)
                job["examples"].append([excerpt, row["product"], row["hazard"]])
                job["example_ids"].append(row["uid"])
                count += 1
                if count == limit:
                    break


def payload(job, proposals, a):
    chat = messages(job, a.independent, expanded=a.expanded)
    if proposals:
        chat[1]["content"] = ("Independent model suggestions (may be wrong): " +
                              json.dumps(proposals, ensure_ascii=False) + "\n" + chat[1]["content"])
    return dict(model=a.model, messages=chat, stream=False, temperature=0, max_tokens=a.max_tokens,
                reasoning_effort=a.effort, response_format=dict(type="json_schema", json_schema=dict(
                    name="food", strict=True, schema=SCHEMA)))


def infer(args, body):
    trace = []
    for i in range(3):
        try:
            response = request(args, "/v1/chat/completions", body)
            trace.append(response)
            choice = response["choices"][0]
            if choice.get("finish_reason") == "length":
                raise ValueError("truncated")
            obj = json.loads(choice["message"]["content"])
            if not isinstance(obj, dict) or not all(isinstance(obj.get(k), str) and obj[k].strip() for k in ROLES):
                raise ValueError("invalid labels")
            return dict(answer={k: obj[k].strip() for k in ROLES}, trace=trace)
        except HTTPError as exc:
            trace.append(exc.read(600).decode(errors="replace"))
            if 400 <= exc.code < 500 and exc.code != 429:
                break
        except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
            trace.append(str(exc))
        if i < 2:
            time.sleep(2 ** i)
    return dict(error=str(trace[-1]), trace=trace)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="lex")
    parser.add_argument("--split", choices=["valid", "test"], default="valid")
    parser.add_argument("--tag", default="swift")
    parser.add_argument("--proposal", type=Path, action="append", default=[],
                        help="Previous folder with responses.jsonl. Repeat for multiple LLMs.")
    parser.add_argument("--independent", action="store_true")
    parser.add_argument("--giga-scores", type=Path, help="Optional scores.npz from a single Giga eval adapter")
    parser.add_argument("--preview", action="store_true", help="Use holdout retrieval before CatBoost is ready")
    parser.add_argument("--vote", action="store_true", help="Offline majority of proposals and CatBoost")
    parser.add_argument("--model", default="swift")
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--effort", default="low")
    parser.add_argument("--expanded", action="store_true", help="Full notice, all ranked labels and up to 15 examples")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--dry-run", action="store_true")
    a = parser.parse_args()
    if a.expanded and (a.vote or a.independent):
        parser.error("--expanded requires guided inference")
    if a.independent and (a.proposal or a.vote or a.giga_scores):
        parser.error("Independent mode cannot read other predictions")
    if a.vote and not a.proposal:
        parser.error("Provide --proposal folders for voting")
    if a.batch_size < 1:
        parser.error("Expected positive batch size")
    a.api_key = os.getenv("BASALT_API_KEY")
    a.base_url = a.base_url.rstrip("/").removesuffix("/v1")
    root = RUNS / a.run / a.split
    if a.preview:
        root = root / "preview"
    out = root / a.tag
    jobs = {j["uid"]: j for j in lines(root / "jobs.jsonl")}
    ref, rows = run_data(a.split, root.parent if a.preview else root)
    if set(jobs) != {r["uid"] for r in rows}:
        parser.error("Wrong jobs")
    if a.expanded:
        expand_examples(root.parent if a.preview else root, jobs, ref)
    other = [source(f, jobs) for f in a.proposal]
    if a.giga_scores:
        import numpy as np
        if a.vote:
            parser.error("Use --giga-scores for suggestions before voting")
        with np.load(a.giga_scores) as v:
            if v["uids"].tolist() != list(jobs) or v["names"].tolist() != sorted({r["product"] for r in ref}):
                parser.error("Incompatible Giga evaluation scores")
            top = np.argsort(-v["scores"], axis=1)[:, :8]
            labels = v["names"]
            other.append({uid: {"product_candidates_from_giga": labels[ix].tolist()}
                          for uid, ix in zip(jobs, top, strict=True)})

    def one(uid):
        job = jobs[uid]
        suggestions = [model[uid] for model in other if uid in model]
        if a.vote:
            answer = {}
            for k in ROLES:
                # Preserve a novel answer on ties by prioritizing the first LLM.
                votes = [s[k] for s in suggestions] + [job[k][0]]
                answer[k] = max(votes, key=votes.count)
            return dict(uid=uid, answer=answer, suggestions=suggestions)
        body = payload(job, suggestions, a)
        if a.dry_run:
            return body
        start = time.monotonic()
        return dict(uid=uid, request=body, **infer(a, body), seconds=time.monotonic()-start)

    if a.dry_run:
        print(json.dumps(one(next(iter(jobs))), ensure_ascii=False, indent=2))
        return
    config = dict(model=a.model, effort=a.effort, independent=a.independent, vote=a.vote,
                  expanded=a.expanded, max_tokens=a.max_tokens,
                  prompt=fingerprint(messages(next(iter(jobs.values())), a.independent, expanded=a.expanded)),
                  proposals=fingerprint(other), jobs=fingerprint(jobs), url=a.base_url,
                  script=fingerprint(Path(__file__).read_text(encoding="utf-8-sig")))
    if out.exists() and (not (out/"config.json").exists() or read(out/"config.json") != config):
        parser.error("Changed setup. Specify another --tag.")
    dump(out/"config.json", config)
    path = out/"responses.jsonl"
    done = {x["uid"]: x["answer"] for x in lines(path)} if path.exists() else {}
    pending = [uid for uid in jobs if uid not in done]
    print(len(done), "cached,", len(pending), "pending", flush=True)
    if pending and not a.vote:
        if not request(a, "/health").get("loaded"):
            parser.error("Basalt not ready")
        if a.model not in [m["id"] for m in request(a, "/v1/models")["data"]]:
            parser.error("Wrong Basalt alias")
    with path.open("a", encoding="utf8") as f, (out/"errors.jsonl").open("a", encoding="utf8") as errors:
        for i, item in enumerate(classify_concurrently(one, pending, a.batch_size), 1):
            if "answer" in item:
                done[item["uid"]] = item["answer"]
                log(f, item)
            else:
                print(item["uid"], item["error"][:160], flush=True)
                log(errors, item)
            if i % 10 == 0:
                print(len(done), "/", len(rows), flush=True)
    if len(done) != len(rows):
        raise SystemExit("Incomplete. Check errors.jsonl and rerun with the same arguments.")
    save_predictions(out, rows, done)
    if not a.independent:
        audit = {}
        for k in ROLES:
            stats = dict(fixed=0, spoiled=0, outside=0, outside_correct=0, gold_missing=0,
                         recoverable=0, recovered=0, oos=0, oos_correct=0)
            known = {r[k] for r in ref}
            for r in rows:
                uid = r["uid"]
                candidates = jobs[uid][k] if a.expanded else jobs[uid][k][:30 if k == "product" else 12]
                guess = done[uid][k]
                recoverable = r[k] in candidates[1:]
                stats["recoverable"] += int(recoverable)
                stats["recovered"] += int(recoverable and guess == r[k])
                stats["oos"] += int(r[k] not in known)
                stats["oos_correct"] += int(r[k] not in known and guess == r[k])
                stats["fixed"] += int(candidates[0] != r[k] == guess)
                stats["spoiled"] += int(candidates[0] == r[k] != guess)
                stats["outside"] += int(guess not in candidates)
                stats["outside_correct"] += int(guess not in candidates and guess == r[k])
                stats["gold_missing"] += int(r[k] not in candidates)
            audit[k] = stats
        dump(out / "audit.json", audit)
        print(audit)


if __name__ == "__main__":
    main()
