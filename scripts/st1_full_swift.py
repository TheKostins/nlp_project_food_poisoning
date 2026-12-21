"""Optional, fold-local Swift augmentation. Only the child server started here is stopped."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket
import subprocess
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from st1_common import KEYS, N, dump, read

TEMPLATE = Path(__file__).with_name("st1_annotation_prompt.txt")
STYLES = ("a concise official recall bulletin", "a retailer's customer notice",
          "a news report starting with product details", "a safety alert starting with the reason")


def request(url, path, body=None):
    headers = {"Content-Type": "application/json"}
    if os.getenv("BASALT_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["BASALT_API_KEY"]
    data = None if body is None else json.dumps(body).encode()
    with urlopen(Request(url+path, data=data, headers=headers), timeout=360 if body else 4) as r:
        return json.load(r)


@contextmanager
def server(root, out):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    cmd = [str(root/"bin/basalt.exe"), "serve", str(root/"models/Swift-Qwen4-35B-A3B-NVFP4.basalt"),
           "--alias", "swift", "--host", "127.0.0.1", "--port", str(port), "--kv", "int8",
           "--ple-io", "direct", "--max-context", "24576", "--max-running", "16",
           "--vram-reserve-mib", "768"]
    with (out/"basalt.log").open("ab") as log:
        proc = subprocess.Popen(cmd, cwd=root, stdout=log, stderr=subprocess.STDOUT,
                                creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            deadline = time.monotonic()+300
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"Basalt exited: see {out/'basalt.log'}")
                try:
                    if request(url, "/health").get("loaded"):
                        break
                except (OSError, ValueError):
                    pass
                time.sleep(2)
            else:
                raise TimeoutError("Basalt startup timed out")
            yield url
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=60)


def ask(url, prompt, fields, temperature, trace, enums=None):
    props = {k: {"type": "boolean" if k == "ambiguous" else "string"} for k in fields}
    for key,choices in (enums or {}).items():
        props[key]["enum"] = choices
    schema = dict(type="object", properties=props, required=list(props), additionalProperties=False)
    body = dict(model="swift", temperature=temperature, reasoning_effort="medium", max_tokens=1536,
                stream=False, messages=[dict(role="user", content=prompt)],
                response_format=dict(type="json_schema", json_schema=dict(name="notice", strict=True, schema=schema)))
    entry = dict(request=body, attempts=[])
    trace.append(entry)
    for attempt in range(2):
        try:
            resp = request(url, "/v1/chat/completions", body)
            entry["attempts"].append(resp)
            choice = resp["choices"][0]
            if choice.get("finish_reason") == "length":
                raise ValueError("Incomplete generation")
            obj = json.loads(choice["message"]["content"])
            if not all(isinstance(obj[k], bool if k == "ambiguous" else str) for k in fields):
                raise ValueError("Wrong response types")
            return obj
        except HTTPError as exc:
            entry["attempts"].append(exc.read().decode(errors="replace"))
            if 400 <= exc.code < 500 and exc.code != 429:
                break
        except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
            entry["attempts"].append(str(exc))
        time.sleep(1+attempt)
    raise ValueError("Request failed or malformed response")


def jobs(train, parts, fold):
    tr = [i for i, f in enumerate(parts) if f != fold]
    freq = [Counter(train[i][k] for i in tr) for k in KEYS]
    rare = [set(sorted(c, key=lambda v: (c[v], v))[:limit]) for c, limit in zip(freq, (4, 9))]
    tasks = []
    for i in tr:
        counts = [c[train[i][k]] for k, c, allowed in zip(KEYS, freq, rare) if train[i][k] in allowed]
        if counts:
            for variant in range(min(4, max(1, 24//min(counts)))):
                tasks.append((variant, min(counts), i))
    return [(i, v) for v, _, i in sorted(tasks)[:300]]


def augment(out, train, names, parts, basalt, enabled):
    pending = []
    for f in range(N):
        folder = out/f"fold{f}"
        folder.mkdir(exist_ok=True)
        if not (folder/"augmented.json").exists():
            if enabled:
                pending.append(f)
            else:
                dump(folder/"augmented.json", [])
    if not pending:
        return
    template = TEMPLATE.read_text(encoding="utf8")
    rules = template.split("Return JSON only")[0]
    judge = template.replace("{{HAZARD_CATEGORIES_JSON}}", json.dumps(names[0])).replace(
        "{{PRODUCT_CATEGORIES_JSON}}", json.dumps(names[1])).replace("{{TRAIN_EXAMPLES_JSON}}", "[]")
    print("Starting local Swift for rare-class augmentation", flush=True)
    with server(basalt, out) as url:
        for f in pending:
            folder = out/f"fold{f}"
            plan = jobs(train, parts, f)
            dump(folder/"generation_plan.json", plan)
            def one(job):
                i, variant = job
                path = folder/"swift"/f"{i}-{variant}.json"
                if path.exists() and read(path)["status"] != "error":
                    return read(path)
                src = train[i]
                trace = []
                result = dict(parent=i, variant=variant, trace=trace, status="rejected")
                try:
                    prompt = (rules + "\nTraining data augmentation. Rewrite the source as " + STYLES[variant] +
                        ". Preserve both supplied labels, actual product, substance, reason, allergen status, "
                        "material and facts. Change wording and sentence order. Do not introduce new details, "
                        "explanations or taxonomy labels. Return JSON with title and text only. Full source:\n" +
                        json.dumps({k: src[k] for k in ("title", "text", "hazard", "product", *KEYS)}, ensure_ascii=False))
                    item = ask(url, prompt, ["title", "text"], .65, trace)
                    body = item["title"]+"\n"+item["text"]
                    if not item["title"].strip() or len(item["text"].split()) < 12:
                        result["reason"] = "empty_or_short"
                    elif " ".join(src["text"].lower().split()) == " ".join(item["text"].lower().split()):
                        result["reason"] = "copy"
                    else:
                        verify = judge.replace("{{NOTICE_JSON}}", json.dumps(item, ensure_ascii=False))
                        fields = [*KEYS, "hazard_evidence", "product_evidence", "ambiguous"]
                        answer = ask(url, verify, fields, 0., trace)
                        if answer["ambiguous"] or any(answer[k] != src[k] for k in KEYS):
                            result["reason"] = "label_or_ambiguity"
                        elif any(not answer[k].strip() or answer[k] not in body for k in fields[2:4]):
                            result["reason"] = "unverified_evidence"
                        else:
                            result.update(status="ok", row=dict(item, uid=f"aug:{f}:{i}:{variant}",
                                          parent=i, **{k: src[k] for k in KEYS}))
                except ValueError as e:
                    result.update(status="error", reason=str(e))
                dump(path, result)
                return result

            accepted, seen, errors = [], set(), 0
            with ThreadPoolExecutor(max_workers=12) as pool:
                for n, result in enumerate(pool.map(one, plan), 1):
                    errors += int(result["status"] == "error")
                    if result["status"] == "ok":
                        r = result["row"]
                        norm = " ".join(r["text"].casefold().split())
                        if norm not in seen:
                            accepted.append(r)
                            seen.add(norm)
                    if n % 20 == 0 or n == len(plan):
                        print("Swift fold", f, n, "/", len(plan), "accepted", len(accepted), "errors", errors, flush=True)
            if not accepted or errors > len(plan)*.2:
                raise RuntimeError(f"Check {folder/'swift'}: too many failures or no accepted examples")
            dump(folder/"augmented.json", accepted)
    print("Swift stopped. Releasing VRAM.", flush=True)
    time.sleep(4)
