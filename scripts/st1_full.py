"""Unattended full-document training, one Windows process per fold and target."""
import argparse
import contextlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
from scipy.special import softmax
from st1_common import ROOT, REV, N, dataset, targets, fingerprint, dump, read, metrics, f1, save
from st1_blend import temperature, write_report
from st1_full_swift import augment, TEMPLATE

ROLES = ("hazard", "product")


class Tee:
    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, text):
        self.log.write(text)
        self.log.flush()
        self.stream.write(text)
        return len(text)

    def flush(self):
        self.stream.flush()
        self.log.flush()


def worker(args, out, fold, role):
    cmd = [str(args.gpu), "-B", "-u", str(Path(__file__).with_name("st1_full_gpu.py")),
           str(out), str(fold), str(role)]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf8", errors="replace") as proc:
        try:
            for line in proc.stdout:
                print(line, end="", flush=True)
            if proc.wait():
                raise RuntimeError(f"GPU failed for fold {fold} {ROLES[role]} (exit {proc.returncode})")
        except BaseException:
            if proc.poll() is None:
                proc.terminate()
            raise


def report(out, cfg, train, valid, names):
    from sklearn.metrics import classification_report
    y = targets(train, names)
    truth = targets(valid, names)
    parts = np.array(cfg["parts"])
    bank, calibration, history = {}, {}, []
    for step in range(1, 2*cfg["epochs"]+1):
        oof, query, temps = [], [], []
        for j, role in enumerate(ROLES):
            z = np.empty((len(train), len(names[j])), dtype=np.float32)
            q = []
            for fold in range(N):
                held = np.flatnonzero(parts == fold)
                path = out/f"fold{fold}"/role/f"epoch-{step/2:.1f}"/"logits.npz"
                with np.load(path) as v:
                    if not np.array_equal(v["ix"], np.r_[held, len(train)+np.arange(len(valid))]):
                        raise ValueError(f"Wrong row order {path}")
                    scores = v["logits"]
                z[held] = scores[:len(held)]
                q.append(scores[len(held):])
            t = temperature(z, y[:, j])
            temps.append(t)
            oof.append(softmax(z/t, axis=1))
            query.append(softmax(np.stack(q)/t, axis=2).mean(0))
        bank[step] = (oof, query)
        calibration[str(step)] = temps
        history.append(dict(epoch=step/2, oof=metrics(y, oof), valid=metrics(truth, query)))
        print("Epoch", step/2, history[-1], flush=True)
    # Separate head selection. Fix hazard first to determine the product scoring subset.
    h = max(bank, key=lambda s: f1(y[:, 0], bank[s][0][0].argmax(1)))
    ok = bank[h][0][0].argmax(1) == y[:, 0]
    p = max(bank, key=lambda s: f1(y[ok, 1], bank[s][0][1][ok].argmax(1)))
    oof = [bank[h][0][0], bank[p][0][1]]
    pred = [bank[h][1][0], bank[p][1][1]]
    dump(out/"epochs.json", history)
    dump(out/"selection.json", dict(hazard_epoch=h/2, product_epoch=p/2,
         temperatures=calibration, oof=metrics(y, oof), valid=metrics(truth, pred)))
    print("Selected on OOF", "hazard", h/2, "product", p/2, flush=True)
    save(out/"oof.npz", uids=cfg["uids"], h=oof[0], p=oof[1], parts=parts)
    details = {}
    for j, role in enumerate(ROLES):
        mask = ok if j else np.ones(len(train), dtype=bool)
        details[role] = classification_report(y[mask, j], oof[j][mask].argmax(1),
            labels=list(range(len(names[j]))), target_names=names[j], output_dict=True, zero_division=0)
    dump(out/"oof_classes.json", details)
    write_report(out/"valid", valid, names, {"ensemble": pred}, {"h":pred[0], "p":pred[1]}, y)


def launch(a, out):
    train, valid, names = dataset()
    old = read(ROOT/"runs/st1/main/config.json")
    signature = fingerprint([train, valid])
    if old["signature"] != signature or old["uids"] != [r["uid"] for r in train]:
        raise ValueError("Existing fold assignments do not match the dataset")
    parts = old["parts"]
    if set(parts) != set(range(N)) or len(parts) != len(train):
        raise ValueError("Invalid fold assignments")
    cfg = dict(version=1, signature=signature, names=names, uids=old["uids"], parts=parts,
               revision=REV, epochs=a.epochs, rank=a.rank, window=1024, overlap=128,
               warmup=.1, focal_gamma=1.5, smoothing=.01, batch=16, lora_lr=3e-5,
               head_lr=2e-4, dropout=.05, swift=not a.no_swift,
               rules=fingerprint(TEMPLATE.read_text(encoding="utf8")))
    if (out/"config.json").exists() and read(out/"config.json") != cfg:
        raise ValueError("Settings changed. Use another -Run to preserve the existing experiment.")
    dump(out/"config.json", cfg)
    audit = ROOT/"runs/st1/coverage/1024-128"
    for split in ("train", "valid"):
        if not (audit/f"{split}.csv").is_file():
            raise FileNotFoundError(f"Run st1_coverage.py first: {audit}")
    snapshot = out/"sources"/str(time.time_ns())
    snapshot.mkdir(parents=True)
    for file in Path(__file__).parent.glob("st1*"):
        if file.is_file():
            shutil.copy2(file, snapshot/file.name)
    todo = []
    remaining = 0
    for fold in range(N):
        for j, role in enumerate(ROLES):
            folder = out/f"fold{fold}"/role
            missing = 0
            for s in range(1, 2*a.epochs+1):
                ck = folder/f"epoch-{s/2:.1f}"
                if not (ck/"state.pt").exists():
                    missing += 1
                elif not all((ck/name).is_file() for name in ("model.pt","logits.npz","metrics.json",
                                                             "adapter/adapter_config.json")):
                    raise RuntimeError(f"Checkpoint files missing: {ck}")
            remaining += missing
            if missing or not (folder/"done.json").exists():
                todo.append((fold, j))
    free = shutil.disk_usage(out).free/2**30
    estimate = remaining*(.92*a.rank/32+.009)
    print(f"Free {free:.1f} GiB, estimated additional checkpoints {estimate:.1f} GiB ({remaining} remaining)")
    if remaining and free < estimate+1:
        raise OSError("Insufficient space for all checkpoints. Free disk space and rerun.")
    if todo:
        if not a.no_swift:
            for name in ("bin/basalt.exe", "models/Swift-Qwen4-35B-A3B-NVFP4.basalt"):
                if not (a.basalt/name).exists():
                    raise FileNotFoundError(a.basalt/name)
        augment(out, train, names, parts, a.basalt, not a.no_swift)
    for fold, j in todo:
        print(f"GPU fold {fold}, {ROLES[j]}", flush=True)
        worker(a, out, fold, j)
    report(out, cfg, train, valid, names)
    print("Complete", out/"selection.json", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--gpu", type=Path, required=True)
    p.add_argument("--basalt", type=Path, required=True)
    p.add_argument("--rank", type=int, required=True)
    p.add_argument("--epochs", type=int, required=True)
    p.add_argument("--no-swift", action="store_true")
    a = p.parse_args()
    if os.name != "nt" or Path(a.run).name != a.run or a.run in ("", ".", ".."):
        p.error("Use Windows and a simple run name")
    out = ROOT/"runs/st1"/a.run
    out.mkdir(parents=True, exist_ok=True)
    import ctypes
    import msvcrt
    with (out/"active.lock").open("a+b") as lock, (out/"run.log").open("a", encoding="utf8") as log:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        with contextlib.redirect_stdout(Tee(sys.stdout, log)):
            # Keep Windows awake on AC during this process, restore normal behavior on exit.
            power = ctypes.windll.kernel32.SetThreadExecutionState
            power.argtypes = [ctypes.c_uint]
            power.restype = ctypes.c_uint
            if not power(0x80000001):
                print("Warning: Windows sleep prevention unavailable")
            try:
                launch(a, out)
            except BaseException:
                import traceback
                traceback.print_exc(file=log)
                raise
            finally:
                power(0x80000000)


if __name__ == "__main__":
    main()
