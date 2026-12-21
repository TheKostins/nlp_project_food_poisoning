"""Windows GPU: frozen Giga cache and cross-fitted product LoRA scores."""
import argparse
import gc
import os
import shutil
import time
from pathlib import Path
from food_common import RUNS, data, dump, fingerprint, folds, log, passage, read, snapshot

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("UNSLOTH_DISABLE_STATISTICS", "1")
os.environ.setdefault("UNSLOTH_LORA_BASE_INT8", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

MODEL = "ai-sage/Giga-Embeddings-instruct-3B-0826"
REV = "b71168088212f0a13688514e4fc288a86106c4e4"


def load(args, tune):
    if tune and args.backend == "unsloth":
        from unsloth import FastSentenceTransformer
    from transformers import AutoModel, AutoTokenizer
    local = snapshot(MODEL, REV)
    common = dict(trust_remote_code=True)
    tok = AutoTokenizer.from_pretrained(local, **common)
    adapter = dict(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0., bias="none",
                   target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    if tune and args.backend == "unsloth":
        st = FastSentenceTransformer.from_pretrained(
            model_name=local, max_seq_length=args.length, load_in_4bit=False, load_in_16bit=True,
            use_gradient_checkpointing=False, use_exact_model_name=True, dtype=torch.bfloat16, **common)
        st = FastSentenceTransformer.get_peft_model(st, random_state=42, use_gradient_checkpointing=False,
                                                    **adapter)
        model = st[0].auto_model
    else:
        model = AutoModel.from_pretrained(local, dtype=torch.bfloat16, attn_implementation="sdpa",
                                          **common).cuda()
        if tune:
            from peft import LoraConfig, get_peft_model
            model = get_peft_model(model, LoraConfig(**adapter))
    base = model.get_base_model() if tune else model
    if base.config.is_causal or any(layer.self_attn.is_causal for layer in base.layers):
        raise RuntimeError("Expected bidirectional Giga")
    if tune:
        model.print_trainable_parameters()
    return model, tok


def vector(model, tok, texts, length):
    x = tok(texts, padding=True, truncation=True, max_length=length, return_tensors="pt").to("cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        # Giga's bidirectional forward sets use_cache=False itself before expanding **kwargs.
        h = model(input_ids=x.input_ids, attention_mask=x.attention_mask).last_hidden_state
        return torch.nn.functional.normalize((h.float() * x.attention_mask.unsqueeze(-1)).sum(1), dim=1)


def encode(model, tok, texts, args):
    model.eval()
    chunks = []
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    with torch.no_grad():
        for i in range(0, len(order), args.batch):
            x = [texts[j] for j in order[i:i+args.batch]]
            chunks.append(vector(model, tok, x, args.length).cpu())
            if i % (args.batch * 40) == 0:
                print("encode", i, "/", len(order), flush=True)
    return torch.cat(chunks).numpy()[np.argsort(order)]


def save_state(ckpt, model, opt, totals, step, signature):
    # Write the completion marker last, after validation and all other files.
    state = dict(step=step, signature=signature, totals=totals,
                 weights={k: v.detach().cpu() for k, v in model.named_parameters() if v.requires_grad},
                 optimizer=opt.state_dict(), cpu_rng=torch.get_rng_state(), gpu_rng=torch.cuda.get_rng_state())
    torch.save(state, ckpt / "state.tmp")
    (ckpt / "state.tmp").replace(ckpt / "state.pt")


def restore_state(folder, model, opt, signature):
    complete = [p for p in folder.glob("epoch-*/state.pt") if (p.parent/"scores.npz").exists()]
    if not complete:
        return 0, None
    path = max(complete, key=lambda p: float(p.parent.name.split("-")[1]))
    state = torch.load(path, map_location="cpu", weights_only=True)
    params = {k: v for k, v in model.named_parameters() if v.requires_grad}
    if state["signature"] != signature or params.keys() != state["weights"].keys():
        raise ValueError(f"Incompatible checkpoint {path}")
    with torch.no_grad():
        for key, param in params.items():
            param.copy_(state["weights"][key])
    opt.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["cpu_rng"])
    torch.cuda.set_rng_state(state["gpu_rng"])
    print("Continuing from", path, flush=True)
    return state["step"], state["totals"]


def train(args, ref, query, dense, signature, folder, fold):
    torch.manual_seed(42)
    model, tok = load(args, True)
    names = sorted({r["product"] for r in ref})
    ids = {k: i for i, k in enumerate(names)}
    # Every other label is a negative, including lexical and semantic near matches.
    bank = torch.tensor(np.stack([dense["product:"+k] for k in names]), device="cuda")
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr)
    state_sig = fingerprint([signature, fold, [r["uid"] for r in ref], REV])
    resumed, totals = restore_state(folder, model, opt, state_sig)
    rng = np.random.default_rng(42)
    begin = time.monotonic()
    gold = np.array([ids.get(r["product"], -1) for r in query])
    processed = 0
    for epoch in range(args.epochs):
        for half, indices in enumerate(np.array_split(rng.permutation(len(ref)), 2), 1):
            step = epoch + half / 2
            ckpt = folder / f"epoch-{step:.1f}"
            if step <= resumed:
                continue
            if half == 1:
                totals = dict(n=0, loss=0., confidence=0., correct=0)
            model.train()
            window = dict(n=0, loss=0., confidence=0., correct=0)
            if ckpt.exists():
                # Older runs saved adapters without AdamW. Keep their files and
                # replay from the last complete training state (or fold start).
                backup = folder / f"interrupted-{step:.1f}-{time.time_ns()}"
                ckpt.rename(backup)
                print("Preserved incomplete checkpoint:", backup, flush=True)
            ckpt.mkdir(parents=True, exist_ok=True)
            with (ckpt/"train.jsonl").open("w", encoding="utf8") as f:
                for i in range(0, len(indices), args.batch):
                    rows = [ref[j] for j in indices[i:i+args.batch]]
                    targets = torch.tensor([ids[r["product"]] for r in rows], device="cuda")
                    opt.zero_grad(set_to_none=True)
                    scores = vector(model, tok, [passage(r) for r in rows], args.length) @ bank.T / args.temp
                    loss = torch.nn.functional.cross_entropy(scores, targets, label_smoothing=args.smoothing,
                                                            reduction="mean")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
                    opt.step()
                    n = len(rows)
                    processed += n
                    conf, predicted = scores.detach().softmax(1).max(1)
                    batch_loss, confidence, correct = loss.item(), conf.mean().item(), (predicted == targets).sum().item()
                    for acc in (totals, window):
                        acc["n"] += n
                        acc["loss"] += batch_loss * n
                        acc["confidence"] += confidence * n
                        acc["correct"] += correct
                    elapsed = time.monotonic()-begin
                    seen = totals["n"]
                    record = dict(fold=fold, epoch=round(epoch+seen/len(ref), 5), seen=seen,
                                  batch_n=n, batch_loss=batch_loss, batch_confidence=confidence,
                                  window_n=window["n"], window_loss=window["loss"]/window["n"],
                                  window_accuracy=window["correct"]/window["n"],
                                  window_confidence=window["confidence"]/window["n"],
                                  epoch_loss=totals["loss"]/seen, epoch_accuracy=totals["correct"]/seen,
                                  epoch_confidence=totals["confidence"]/seen,
                                  samples_s=round(processed/elapsed, 2), seconds=round(elapsed, 1),
                                  fold_train_eta_s=round(((args.epochs-epoch)*len(ref)-seen)*elapsed/processed))
                    log(f, record)
                    if (i//args.batch + 1) % 25 == 0 or i+n == len(indices):
                        print({k: round(v, 4) if isinstance(v, float) else v for k,v in record.items()}, flush=True)
                        window = dict(n=0, loss=0., confidence=0., correct=0)
            model.save_pretrained(ckpt)
            tok.save_pretrained(ckpt)
            raw = encode(model, tok, [passage(r) for r in query], args) @ bank.cpu().numpy().T
            prob = torch.from_numpy(raw / args.temp).softmax(1).numpy()
            top = np.argsort(-prob, axis=1)
            match = top[:, 0] == gold
            conf = prob.max(1)
            stats = dict(epoch=step, confidence=float(conf.mean()),
                         entropy=float(-(prob*np.log(np.maximum(prob, 1e-30))).sum(1).mean()), margin=float(
                (conf - prob[np.arange(len(query)), top[:, 1]]).mean()))
            if fold != "eval" or args.split != "test":
                known = gold >= 0
                stats["val_known_n"] = int(known.sum())
                if known.any():
                    logits = torch.from_numpy(raw[known] / args.temp)
                    targets = torch.tensor(gold[known], dtype=torch.long)
                    stats["val_loss_known"] = torch.nn.functional.cross_entropy(
                        logits, targets, label_smoothing=args.smoothing).item()
                    stats["val_nll_known"] = torch.nn.functional.cross_entropy(logits, targets).item()
                for k in (1, 5, 10, 50):
                    stats[f"recall@{k}"] = float((top[:, :k] == gold[:, None]).any(1).mean())
                for key, mask in (("correct", match), ("wrong", ~match)):
                    stats[key + "_confidence"] = float(conf[mask].mean()) if mask.any() else None
                from collections import Counter
                freq = Counter(r["product"] for r in ref)
                count = np.array([freq[r["product"]] for r in query])
                for key, mask in (("oos", count == 0), ("rare", (count > 0) & (count <= 5)),
                                  ("common", count > 20)):
                    if mask.any():
                        stats[key] = dict(n=int(mask.sum()), accuracy=float(match[mask].mean()),
                                          confidence=float(conf[mask].mean()))
            print(fold, stats, flush=True)
            dump(ckpt / "metrics.json", stats)
            np.savez_compressed(ckpt / "scores.npz", signature=signature, names=names,
                                uids=[r["uid"] for r in query], scores=raw, confidence=conf)
            save_state(ckpt, model, opt, totals, step, state_sig)
    # Fixed endpoint in every fold. Do not select a checkpoint on its own OOF targets.
    (folder / "scores.tmp").write_bytes((ckpt / "scores.npz").read_bytes())
    (folder / "scores.tmp").replace(folder / "scores.npz")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["cache", "train"])
    p.add_argument("--split", default="valid", choices=["valid", "test"])
    p.add_argument("--backend", default="unsloth", choices=["unsloth", "peft"])
    p.add_argument("--rank", type=int, choices=range(1, 33), default=16)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--fold", help="fold0 .. fold4 or eval; default all")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--length", type=int, default=128)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--temp", type=float, default=.04)
    p.add_argument("--smoothing", type=float, default=.05)
    p.add_argument("--run", default="giga")
    p.add_argument("--cache-from", help="Reuse frozen dense.npz from another run of the same split")
    args = p.parse_args()
    if min(args.epochs, args.batch, args.length, args.temp) <= 0:
        p.error("Positive epochs, batch, length and temperature required")
    global torch, np
    if args.mode == "train" and args.backend == "unsloth":
        import unsloth
    import torch
    import numpy as np
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 9 * 2**30:
        raise SystemExit("Need CUDA and free VRAM. Stop Basalt before this stage.")
    torch.manual_seed(42)
    ref, query = data(args.split)
    folder = RUNS / args.run / args.split
    folder.mkdir(exist_ok=True, parents=True)
    cache = folder / "dense.npz"
    sig = fingerprint([ref, query])
    if args.cache_from and not cache.exists():
        source = RUNS / args.cache_from / args.split / "dense.npz"
        with np.load(source) as frozen:
            if (frozen["signature"].item() != sig or frozen["length"].item() != args.length
                    or frozen["revision"].item() != REV):
                p.error("Frozen cache signature, length or model revision mismatch")
        shutil.copyfile(source, folder / "dense.tmp.npz")
        (folder / "dense.tmp.npz").replace(cache)
    if not cache.exists():
        texts = {r["uid"]: passage(r) for r in ref + query}
        for role in ("product", "hazard"):
            texts.update({role + ":" + r[role]: r[role] for r in ref})
        model, tok = load(args, False)
        vectors = encode(model, tok, list(texts.values()), args)
        np.savez(folder/"dense.tmp.npz", uids=list(texts), vectors=vectors, signature=sig,
                 revision=REV, length=args.length)
        (folder/"dense.tmp.npz").replace(cache)
        del model, tok
        gc.collect()
        torch.cuda.empty_cache()
    v = np.load(cache)
    if v["signature"].item() != sig or v["length"].item() != args.length or v["revision"].item() != REV:
        p.error("Incompatible cache. Specify another --run")
    print("Cache", cache, flush=True)
    if args.mode == "cache":
        return
    dense = dict(zip(v["uids"].tolist(), v["vectors"]))
    config = {k: val for k, val in vars(args).items() if k not in ("fold", "cache_from")}
    if (folder/"train.json").exists() and read(folder/"train.json") != config:
        p.error("Specify another --run for different training settings")
    dump(folder/"train.json", config)
    if args.fold and args.fold not in ["eval", *(f"fold{i}" for i in range(args.folds))]:
        p.error("Unknown fold")
    for fold, tr, va in folds(ref, query, args.folds):
        if args.fold and args.fold != fold:
            continue
        directory = folder / fold
        if (directory/"scores.npz").exists():
            print(fold, "already complete, skipping", flush=True)
            continue
        print(fold, "training", len(tr), "rows", flush=True)
        if any(directory.glob("epoch-*/adapter_config.json")) and not any(directory.glob("epoch-*/state.pt")):
            print(fold, "no optimizer state, replaying this fold from scratch", flush=True)
        train(args, tr, va, dense, fingerprint([ref, query, args.folds]), folder/fold, fold)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

