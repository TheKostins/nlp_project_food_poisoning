"""Apply the existing train-only tuned_mix pipeline to test in two Windows environments."""
import argparse
import json
from pathlib import Path

from food_common import ROLES, RUNS, data, dump, fingerprint, passage, read


def gpu(args, source, out, ref, query, epochs, signature):
    import food_giga as giga
    if args.backend == "unsloth":
        import unsloth
    import torch
    import numpy as np
    giga.torch, giga.np = torch, np
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 9 * 2**30:
        raise SystemExit("Stop Basalt before inference. Need CUDA and free VRAM.")
    texts = [passage(r) for r in query]
    names = sorted({r["product"] for r in ref})
    with np.load(source / "dense.npz") as cache:
        dense = dict(zip(cache["uids"].tolist(), cache["vectors"], strict=True))
    bank = np.stack([dense["product:" + name] for name in names])
    state_sig = fingerprint([signature, "eval", [r["uid"] for r in ref], giga.REV])
    model, tok = giga.load(args, False)
    print("Frozen Giga: test only", flush=True)
    vectors = giga.encode(model, tok, texts, args)
    scores = {}
    for epoch in epochs:
        path = source / "eval" / f"epoch-{epoch:.1f}" / "state.pt"
        print("Loading", path, flush=True)
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if state["signature"] != state_sig or state["step"] != epoch:
            raise ValueError(f"Wrong training data or epoch in {path}")
        if not scores:
            # Recreate the exact wrapper used by training, then replace every LoRA weight.
            del model, tok
            giga.gc.collect()
            torch.cuda.empty_cache()
            model, tok = giga.load(args, True)
            params = {k: v for k, v in model.named_parameters() if v.requires_grad}
            model.requires_grad_(False)
        if not params or params.keys() != state["weights"].keys():
            raise ValueError(f"LoRA parameters differ from {path}")
        with torch.no_grad():
            for key, param in params.items():
                param.copy_(state["weights"][key])
        del state
        scores[f"tuned_{epoch:.1f}"] = giga.encode(model, tok, texts, args) @ bank.T
    tmp = out / "test_vectors.tmp.npz"
    np.savez(tmp, vectors=vectors, names=names, uids=[r["uid"] for r in query], **scores)
    tmp.replace(out / "test_vectors.npz")


def rank(source, trained, out, ref, query, epochs):
    import food_rank as ranker
    import numpy as np
    uids = [r["uid"] for r in query]
    with np.load(source / "dense.npz") as cache:
        dense = dict(zip(cache["uids"].tolist(), cache["vectors"], strict=True))
    with np.load(out / "test_vectors.npz") as v:
        if v["uids"].tolist() != uids or v["names"].tolist() != sorted({r["product"] for r in ref}):
            raise ValueError("Wrong test rows or product vocabulary")
        dense.update(zip(uids, v["vectors"], strict=True))
        tuned = {f"tuned_{e:.1f}": v[f"tuned_{e:.1f}"] for e in epochs}
    dump(out / "eval.json", uids)
    groups, models = {}, {}
    with ranker.threadpool_limits(limits=1):
        for role in ROLES:
            model = ranker.CatBoostRanker()
            model.load_model(str(trained / f"{role}.cbm"))
            print("Loaded CatBoost", role, flush=True)
            lr = None
            if role == "hazard":
                path = out / "hazard_lr.npz"
                if not path.exists():
                    print("Rebuilding missing hazard LR feature on train only", flush=True)
                    classes, scores = ranker.hazard_lr(ref, query)
                    tmp = path.with_suffix(".tmp.npz")
                    np.savez(tmp, classes=classes.astype(str), scores=scores)
                    tmp.replace(path)
                with np.load(path) as v:
                    lr = v["classes"], v["scores"]
            gs = list(ranker.generate(ref, query, role, dense, tuned if role == "product" else None, lr))
            if gs[0]["cols"] != model.feature_names_:
                raise ValueError(f"{role} feature order differs from trained CatBoost")
            ranker.save_groups(out / f"eval_{role}.npz", gs)
            models[role], groups[role] = model, gs
        jobs = ranker.make_jobs(groups, query, {r["uid"]: r for r in ref}, models, out, "jobs")
        ranker.evaluate(query, ref, jobs, out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["gpu", "rank"])
    p.add_argument("--run", default="tuned_mix")
    p.add_argument("--giga-run", default="giga")
    a = p.parse_args()
    source = RUNS / a.giga_run / "valid"
    trained = RUNS / a.run / "valid"
    out = RUNS / a.run / "test"
    cfg = read(trained / "config.json")
    args = argparse.Namespace(**read(source / "train.json"))
    ref, valid = data("valid")
    _, query = data("test", train_only=True)
    signature = fingerprint([ref, valid, args.folds])
    if cfg["signature"] != signature or Path(cfg["args"]["tuned"]).resolve() != source.resolve():
        p.error("Incompatible train data or Giga source")
    epochs = json.loads(cfg["args"]["tuned_epoch"])
    artifacts = [source / "dense.npz", *(trained / f"{k}.cbm" for k in ROLES),
                 *(source / "eval" / f"epoch-{e:.1f}" / "state.pt" for e in epochs)]
    config = dict(reference="train", source=cfg, giga=vars(args),
                  test=fingerprint([[r["uid"], passage(r), r["text"]] for r in query]),
                  files={str(path): path.stat().st_mtime_ns for path in artifacts})
    out.mkdir(parents=True, exist_ok=True)
    if (out / "config.json").exists() and read(out / "config.json") != config:
        p.error(f"Different run already exists at {out}. Refusing to mix predictions.")
    dump(out / "config.json", config)
    if a.stage == "gpu":
        if (out / "test_vectors.npz").exists():
            print("Reusing test vectors", flush=True)
            return
        import numpy as np
        from food_giga import REV
        with np.load(source / "dense.npz") as v:
            if (v["signature"].item() != fingerprint([ref, valid]) or
                    v["revision"].item() != REV or v["length"].item() != args.length):
                p.error("Incompatible frozen cache")
        gpu(args, source, out, ref, query, epochs, signature)
    else:
        rank(source, trained, out, ref, query, epochs)


if __name__ == "__main__":
    main()
