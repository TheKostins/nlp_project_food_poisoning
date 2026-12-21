"""Read-only Windows preflight. No model weights, labels, CUDA or training."""
import argparse
import csv
import hashlib
import os
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from st1_common import ROOT, REV, dump, read


def windows(n, width, overlap):
    if not 0 <= overlap < width:
        raise ValueError("Expected 0 <= overlap < width")
    start = 0
    while start < n:
        end = min(start + width, n)
        yield start, end
        if end == n:
            return
        start = end - overlap


def full_input(tok, title, text, limit, overlap):
    # Tokenize once before scheduling windows. Offsets refer to this exact sequence.
    ids = tok(title + "\n" + text, truncation=False, padding=False,
              add_special_tokens=False, verbose=False)["input_ids"]
    if not ids:
        raise ValueError("Empty incident")
    spans = list(windows(len(ids), limit, overlap))
    end = 0
    for lo, hi in spans:
        if not (0 <= lo <= end < hi <= len(ids) and hi-lo <= limit):
            raise ValueError(f"Gap or invalid window {lo}:{hi} after {end}")
        end = hi
    if end != len(ids):
        raise ValueError("Uncovered suffix")
    return ids, spans


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--window", type=int, default=1024)
    p.add_argument("--overlap", type=int, default=128)
    a = p.parse_args()
    hub = Path(os.environ.get("HF_HUB_CACHE", Path.home()/".cache/huggingface/hub"))
    local = hub/"models--ai-sage--Giga-Embeddings-instruct-3B-0826"/"snapshots"/REV
    cap = read(local/"config.json")["max_position_embeddings"]
    if not 0 <= a.overlap < a.window <= cap:
        p.error(f"Expected 0 <= overlap < window <= {cap}")
    tok = AutoTokenizer.from_pretrained(str(local), trust_remote_code=True, local_files_only=True)
    out = ROOT/"runs"/"st1"/"coverage"/f"{a.window}-{a.overlap}"
    out.mkdir(parents=True, exist_ok=True)
    report = dict(revision=REV, max_positions=cap, window=a.window, overlap=a.overlap)
    for split in ("train", "valid", "test"):
        lengths, old, counts = [], [], []
        with (ROOT/f"data/incidents_{split}.csv").open(encoding="utf-8-sig", newline="") as src, \
                (out/f"{split}.csv").open("w", encoding="utf-8-sig", newline="") as dst:
            writer = csv.writer(dst)
            writer.writerow(["uid", "sha256", "tokens", "old_tokens", "old_omitted", "windows", "covered"])
            for r in csv.DictReader(src):
                title, text = r["title"], r["text"]
                ids, spans = full_input(tok, title, text, a.window, a.overlap)
                before = title + "\n" + " ".join(text.split())
                m = len(tok(before, truncation=False, verbose=False)["input_ids"])
                old.append(m)
                lengths.append(len(ids))
                counts.append(len(spans))
                digest = hashlib.sha256((title+"\n"+text).encode()).hexdigest()
                writer.writerow([split+":"+r[""], digest, len(ids), m, max(0, m-256),
                                 len(spans), spans[-1][1]])
        sizes = np.array(lengths)
        missed = np.maximum(np.array(old)-256, 0)
        report[split] = dict(rows=len(old), old_cut_rows=int((missed > 0).sum()),
                             old_missing_tokens=int(missed.sum()),
                             old_missing_share=float(missed.sum()/sum(old)),
                             p50_p90_p95_p99_max=np.percentile(sizes, [50,90,95,99,100]).tolist(),
                             over_model_limit=int((sizes > cap).sum()), windows=sum(counts),
                             max_windows=max(counts), uncovered_tokens=0)
        print(split, report[split], flush=True)
    dump(out/"summary.json", report)


if __name__ == "__main__":
    main()
