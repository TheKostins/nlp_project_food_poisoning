"""Isolated GPU worker for one task and one fold, with bounded activation memory."""
import csv
import gc
import hashlib
import importlib.util
import json
import math
import os
import random
import sys
import time
from pathlib import Path

from unsloth import FastSentenceTransformer
import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from transformers import AutoTokenizer

from st1_common import ROOT, KEYS, REV, dataset, dump, f1, read, save, fingerprint
from st1_coverage import full_input


def encode_documents(local, records, cfg, folder):
    tok = AutoTokenizer.from_pretrained(str(local), trust_remote_code=True, local_files_only=True)
    tok.save_pretrained(folder/"tokenizer")
    audit = {}
    for split in sorted({r["uid"].split(":")[0] for r in records if not r["uid"].startswith("aug:")}):
        with (ROOT/"runs/st1/coverage/1024-128"/f"{split}.csv").open(encoding="utf-8-sig") as f:
            audit.update({r["uid"]: r for r in csv.DictReader(f)})
    docs = []
    total = 0
    for r in records:
        ids, spans = full_input(tok, r["title"], r["text"], cfg["window"], cfg["overlap"])
        if not r["uid"].startswith("aug:"):
            ref = audit[r["uid"]]
            digest = hashlib.sha256((r["title"]+"\n"+r["text"]).encode()).hexdigest()
            if (digest != ref["sha256"] or len(ids) != int(ref["tokens"])
                    or len(spans) != int(ref["windows"]) or spans[-1][1] != len(ids)):
                raise ValueError(f"Coverage mismatch {r['uid']}")
        seq = torch.tensor(ids, dtype=torch.long)
        docs.append([seq[a:b] for a, b in spans])
        total += len(ids)
    report = dict(documents=len(docs), tokens=total, windows=sum(map(len, docs)),
                  longest=max(map(len, docs)), missing_tokens=0)
    dump(folder/"coverage.json", report)
    print("Coverage", report)
    return docs, tok.pad_token_id or 0


class DocumentHead(nn.Module):
    def __init__(self, dim, classes):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.attn = nn.Sequential(nn.Linear(dim, 96), nn.Tanh(), nn.Linear(96, 1))
        self.output = nn.Sequential(nn.Dropout(.1), nn.Linear(dim, classes))

    def forward(self, h, sizes):
        h = self.norm(h)
        if len(h) == len(sizes):
            return self.output(h)
        if not self.training:
            # Score all windows once. Bound the padded gather for very long documents.
            scores = self.attn(h).flatten()
            pooled = []
            offset = 0
            for pos in range(0, len(sizes), 128):
                block = sizes[pos:pos+128]
                lengths = torch.as_tensor(block, device=h.device)[:, None]
                starts = lengths.cumsum(0) - lengths + offset
                col = torch.arange(max(block), device=h.device)[None, :]
                invalid = col >= lengths
                idx = (starts + col).masked_fill(invalid, 0)
                weights = scores[idx].masked_fill(invalid, -torch.inf).softmax(1)
                pooled.append((h[idx] * weights[..., None]).sum(1))
                offset += sum(block)
            return self.output(torch.cat(pooled))
        pooled = []
        for doc in h.split(sizes):
            weights = self.attn(doc).softmax(dim=0)
            pooled.append((doc*weights).sum(0))
        return self.output(torch.stack(pooled))


def load(local, cfg, classes):
    st = FastSentenceTransformer.from_pretrained(
        model_name=str(local), max_seq_length=cfg["window"], load_in_4bit=False,
        load_in_16bit=True, use_gradient_checkpointing=False, use_exact_model_name=True,
        dtype=torch.bfloat16, trust_remote_code=True)
    st = FastSentenceTransformer.get_peft_model(
        st, random_state=42, use_gradient_checkpointing=False, r=cfg["rank"],
        lora_alpha=2*cfg["rank"], lora_dropout=.05, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = st[0].auto_model
    base = model.get_base_model()
    if base.config.is_causal or any(x.self_attn.is_causal for x in base.layers):
        raise ValueError("Expected bidirectional Giga")
    return model, DocumentHead(base.config.hidden_size, classes).float().cuda()


def packs(ix, lengths, budget):
    group, longest = [], 0
    for i in sorted(ix, key=lambda n: lengths[n]):
        length = lengths[i]
        if group and (len(group)+1)*max(length, longest) > budget:
            yield group
            group, longest = [], 0
        group.append(i)
        longest = max(length, longest)
    if group:
        yield group


def bucket_order(ids, lengths, seed):
    # Pack similar lengths across the half, then shuffle whole microbatches.
    # Mixing short and long packs keeps a single optimizer step from seeing only long reports.
    rng = np.random.default_rng(seed)
    groups = list(packs(ids, lengths, 1024))
    rng.shuffle(groups)
    order = [i for group in groups for i in group]
    if sorted(order) != sorted(ids):
        raise ValueError("Bucketing changed the training set")
    return order


def packing_stats(ids, docs, lens, budget):
    calls = padded = 0
    for pos in range(0, len(ids), 16):
        for group in packs(ids[pos:pos+16], lens, budget):
            lengths = [len(c) for i in group for c in docs[i]]
            for batch in packs(range(len(lengths)), lengths, budget):
                padded += len(batch)*max(lengths[i] for i in batch)
                calls += 1
    real = sum(lens[i] for i in ids)
    return dict(forward_batches=calls, tokens=real, padded_tokens=padded,
                padding_pct=round(100*(1-real/padded), 2))


def attention_info(model, folder):
    config = model.get_base_model().config
    info = dict(implementation=getattr(config, "_attn_implementation", None),
                gpu=torch.cuda.get_device_name(), torch=str(torch.__version__))
    try:
        from torch.nn.attention import SDPBackend
        info["flash_attn_package"] = importlib.util.find_spec("flash_attn") is not None
        info["flash_compiled"] = torch.backends.cuda.is_flash_attention_available()
        heads = config.num_attention_heads
        dim = getattr(config, "head_dim", None) or config.hidden_size//heads
        for padded in (False, True):
            # Model-shaped dispatch probe only. Unsloth may patch actual layer execution.
            kv = heads if padded else config.num_key_value_heads
            def tensor(n):
                return torch.empty((1, 1024, n, dim), device="cuda", dtype=torch.bfloat16,
                                   requires_grad=True).transpose(1, 2)
            mask = torch.ones((1, 1, 1, 1024), device="cuda", dtype=torch.bool) if padded else None
            choice = torch._fused_sdp_choice(tensor(heads), tensor(kv), tensor(kv),
                                             attn_mask=mask, is_causal=False, enable_gqa=kv != heads)
            info["padded" if padded else "unpadded"] = str(SDPBackend(choice))
    except Exception as exc:
        info["probe_error"] = str(exc)
    print("Attention dispatch probe", info)
    dump(folder/"attention.json", info)


def window_vectors(model, chunks, pad, recompute):
    lens = [len(c) for c in chunks]
    if min(lens) == max(lens):
        ids = torch.stack(chunks) if len(chunks) > 1 else chunks[0][None, :]
        mask = None
    else:
        ids = nn.utils.rnn.pad_sequence(chunks, batch_first=True, padding_value=pad)
        mask = (torch.arange(ids.size(1))[None, :] < torch.tensor(lens)[:, None]).long().cuda()

    def window_pool(x, dummy):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = model(input_ids=x, attention_mask=mask).last_hidden_state
        if mask is None:
            return h.mean(1, dtype=torch.float32) + dummy*0
        return (h.float()*mask.unsqueeze(-1)).sum(1)/mask.sum(1, keepdim=True) + dummy*0

    if recompute:
        dummy = torch.zeros((), device="cuda", requires_grad=True)
        return checkpoint(window_pool, ids.cuda(), dummy, use_reentrant=True, preserve_rng_state=True)
    return window_pool(ids.cuda(), 0)


def forward(model, head, docs, group, pad, budget):
    chunks = [chunk for i in group for chunk in docs[i]]
    lens = [len(chunk) for chunk in chunks]
    if len(chunks)*max(lens) <= budget:
        return head(window_vectors(model, chunks, pad, False), [len(docs[i]) for i in group])

    result, order = [], []
    for batch in packs(range(len(chunks)), lens, budget):
        pooled = window_vectors(model, [chunks[i] for i in batch], pad, torch.is_grad_enabled())
        order.extend(batch)
        result.append(pooled)
    h = torch.cat(result)[torch.as_tensor(np.argsort(order), device="cuda")]
    return head(h, [len(docs[i]) for i in group])


def focal(z, y, known):
    lp = z.masked_fill(~known, -1e4).log_softmax(1)
    gold = lp.gather(1, y[:, None]).squeeze(1)
    ce = -.99*gold - .01*(lp*known).sum(1)/known.sum()
    return (1-gold.exp()).clamp_min(0).pow(1.5)*ce


def factor(step, total):
    warm = max(1, math.ceil(total*.1))
    if step <= warm:
        return step/warm
    return .1 + .9*(1+math.cos(math.pi*(step-warm)/max(1,total-warm)))/2


def enable_low_memory(model, stride=1):
    # Partial checkpointing can be extended on OOM without wrapping a layer twice.
    for layer in model.get_base_model().layers[::stride]:
        if getattr(layer, "_st1_recompute", False):
            continue
        def wrapped(*args, _original=layer.forward, **kwargs):
            if not torch.is_grad_enabled():
                return _original(*args, **kwargs)
            return checkpoint(_original, *args, use_reentrant=False, preserve_rng_state=True, **kwargs)
        layer.forward = wrapped
        layer._st1_recompute = True


def set_memory_budget(fraction):
    if not 0 < fraction <= 1:
        raise ValueError("Expected GPU memory fraction in (0, 1]")
    torch.cuda.set_per_process_memory_fraction(fraction)
    print("CUDA allocator limit", fraction, round(torch.cuda.get_device_properties(0).total_memory*fraction/2**30, 2), "GiB")


def train_batch(model, head, docs, lens, pad, ix, y, weights, known, opt, budget):
    opt.zero_grad(set_to_none=True)
    denom = weights[y[ix]].sum()
    stats = torch.zeros(3, device="cuda")
    for group in packs(ix, lens, budget):
        target = y[group]
        z = forward(model, head, docs, group, pad, budget)
        loss = (focal(z, target, known)*weights[target]).sum()/denom
        loss.backward()
        stats[0] += loss.detach()
        conf, pred = z.detach().softmax(1).max(1)
        stats[1] += (pred == target).sum()
        stats[2] += conf.sum()
    torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]],
                                   1., error_if_nonfinite=True)
    return stats.cpu().numpy()


@torch.no_grad()
def predict(model, head, docs, pad, ix, known, budget):
    model.eval()
    head.eval()
    begin = time.monotonic()
    sizes = [len(docs[i]) for i in ix]
    chunks = [c for i in ix for c in docs[i]]
    lengths = list(map(len, chunks))
    pending = list(packs(range(len(chunks)), lengths, budget))
    vectors, order = [], []
    padded = 0
    while pending:
        batch = pending.pop()
        try:
            h = window_vectors(model, [chunks[i] for i in batch], pad, False)
        except torch.cuda.OutOfMemoryError:
            if len(batch) == 1 or budget <= 1024:
                raise
            h = None
        if h is None:
            gc.collect()
            torch.cuda.empty_cache()
            budget = max(1024, budget//2)
            rest = batch + [i for g in pending for i in g]
            pending = list(packs(rest, lengths, budget))
            print("Validation OOM, retrying remaining windows with budget", budget)
            continue
        padded += max(lengths[i] for i in batch)*len(batch)
        vectors.append(h)
        order.extend(batch)
    if sorted(order) != list(range(len(chunks))):
        raise RuntimeError("Validation window count changed")
    restored = torch.cat(vectors)[torch.as_tensor(np.argsort(order), device="cuda")]
    result = head(restored, sizes).masked_fill(~known, -1e4).cpu().numpy()
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite logits")
    stats = dict(seconds=round(time.monotonic()-begin, 2), budget=budget, calls=len(vectors),
                 windows=len(chunks), padding_fraction=1-sum(lengths)/padded)
    print("Validation", stats)
    return result, stats


def atomic_torch(value, path):
    tmp = path.with_suffix(".tmp")
    torch.save(value, tmp)
    tmp.replace(path)


def main():
    out, fold, role = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    cfg = read(out/"config.json")
    folder = out/f"fold{fold}"/("hazard", "product")[role]
    folder.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).read_bytes()
    version = hashlib.sha256(source).hexdigest()[:16]
    (folder/f"worker-{version}.py").write_bytes(source)
    train, valid, names = dataset()
    parts = np.array(cfg["parts"])
    extra = read(out/f"fold{fold}"/"augmented.json")
    if any(parts[r["parent"]] == fold for r in extra):
        raise ValueError("Out-of-fold source in augmentation")
    records = train + valid + extra
    ref = np.flatnonzero(parts != fold).tolist()
    tr = ref + list(range(len(train)+len(valid), len(records)))
    held = np.flatnonzero(parts == fold).tolist()
    ix = held + list(range(len(train), len(train)+len(valid)))
    hub = Path(os.environ.get("HF_HUB_CACHE", Path.home()/".cache/huggingface/hub"))
    local = hub / "models--ai-sage--Giga-Embeddings-instruct-3B-0826" / "snapshots" / REV
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 9*2**30:
        raise SystemExit("Need CUDA and free VRAM. Close any other Basalt instance.")
    fraction = float(os.environ.get("ST1_GPU_FRACTION", "0.84"))
    set_memory_budget(fraction)
    seed = 42 + 2*fold + role
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    docs, pad = encode_documents(local, records, cfg, folder)
    lens = [sum(map(len, d)) for d in docs]
    labels = names[role]
    y = torch.tensor([labels.index(r[KEYS[role]]) for r in records], device="cuda")
    counts = torch.bincount(y[tr], minlength=len(labels))
    known = counts > 0
    w = counts.float().clamp_min(1).rsqrt()
    weights = (w/((w*counts).sum()/counts.sum())).clamp_max(4)
    model, head = load(local, cfg, len(labels))
    attention_info(model, folder)
    params = {k: p for k, p in model.named_parameters() if p.requires_grad}
    if not params:
        raise ValueError("Missing LoRA parameters")
    opt = torch.optim.AdamW([dict(params=list(params.values()), lr=3e-5),
                            dict(params=head.parameters(), lr=2e-4)], weight_decay=.01)
    halves = [a.tolist() for epoch in range(cfg["epochs"])
              for a in np.array_split(np.random.default_rng(42+fold*100+epoch).permutation(tr), 2)]
    total = sum(math.ceil(len(a)/16) for a in halves)
    signature = fingerprint([cfg, fold, role, extra, halves])
    # The legacy signature identifies the random split before bucketing.
    original = halves
    halves = [bucket_order(ids, lens, seed*1000+i) for i, ids in enumerate(original)]
    eval_budget = 4096
    start, step, budget, low_memory = 0, 0, 1024, False
    complete = sorted(folder.glob("epoch-*/state.pt"), key=lambda p: float(p.parent.name[6:]))
    if complete:
        resume = complete[-1]
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state["signature"] != signature or state["total"] != total:
            raise ValueError(f"Training configuration changed: {resume}")
        start, step, budget = state["half"], state["step"], state["budget"]
        if any(sorted(state["order"][i]) != sorted(original[i]) for i in range(start)):
            raise ValueError("Previously trained half-epoch membership changed")
        halves[:start] = state["order"][:start]
        eval_budget = state.get("eval_budget", eval_budget)
        low_memory = state["low_memory"]
        if low_memory:
            enable_low_memory(model)
        previous = folder/f"epoch-{start/2:.1f}"
        saved = torch.load(previous/"model.pt", map_location="cpu", weights_only=True)
        if saved["lora"].keys() != params.keys() or not (previous/"logits.npz").exists():
            raise ValueError("Incomplete or incompatible resume state")
        with torch.no_grad():
            for k, p in params.items():
                p.copy_(saved["lora"][k])
        head.load_state_dict(saved["head"])
        opt.load_state_dict(state["opt"])
        torch.set_rng_state(state["cpu"])
        torch.cuda.set_rng_state(state["gpu"])
        random.setstate(state["python_rng"])
        algo, keys, pos, has_gauss, cached = state["numpy_rng"]
        np.random.set_state((algo, np.array(keys, dtype=np.uint32), pos, has_gauss, cached))
        del state, saved
        print("Resuming", folder, start/2)

    dump(folder/"training.json", dict(signature=signature, counts=counts.tolist(),
        weights=weights.tolist(), order=halves, uid=[r["uid"] for r in records],
        bucketed_from_half=start+1, eval_budget=eval_budget, gpu_fraction=fraction,
        torch=str(torch.__version__), cuda=str(torch.version.cuda), gpu=torch.cuda.get_device_name()))
    print("Length bucketing enabled. Train budget", budget, "validation budget", eval_budget)
    for half in range(start+1, len(halves)+1):
        ck = folder/f"epoch-{half/2:.1f}"
        if ck.exists():
            ck.rename(folder/f"interrupted-{half/2:.1f}-{time.time_ns()}")
        ck.mkdir()
        ids = halves[half-1]
        packing = dict(worker=version, gpu_fraction=fraction, original=packing_stats(original[half-1], docs, lens, budget),
                       bucketed=packing_stats(ids, docs, lens, budget))
        dump(ck/"packing.json", packing)
        print("Training packs", packing)
        model.train()
        head.train()
        acc = np.zeros(3)
        window = np.zeros(3)
        nw = nt = 0
        torch.cuda.reset_peak_memory_stats()
        retries = torch.cuda.memory_stats()["num_alloc_retries"]
        begin = window_begin = time.monotonic()
        with (ck/"train.jsonl").open("w", encoding="utf8") as log:
            for pos in range(0, len(ids), 16):
                batch = ids[pos:pos+16]
                mult = factor(step+1, total)
                for g, lr in zip(opt.param_groups, (3e-5, 2e-4)):
                    g["lr"] = mult*lr
                rng = torch.get_rng_state(), torch.cuda.get_rng_state()
                try:
                    values = train_batch(model, head, docs, lens, pad, batch, y, weights, known, opt, budget)
                except torch.cuda.OutOfMemoryError:
                    if low_memory:
                        raise
                    opt.zero_grad(set_to_none=True)
                    values = None
                if values is None:
                    gc.collect()
                    torch.cuda.empty_cache()
                    print("CUDA OOM: retrying the entire batch with decoder checkpointing")
                    enable_low_memory(model)
                    low_memory = True
                    torch.set_rng_state(rng[0])
                    torch.cuda.set_rng_state(rng[1])
                    values = train_batch(model, head, docs, lens, pad, batch, y, weights, known, opt, budget)
                opt.step()
                step += 1
                seen = pos+len(batch)
                values[0] *= len(batch)
                acc += values
                window += values
                nw += len(batch)
                nt += sum(lens[i] for i in batch)
                now = time.monotonic()
                row = dict(fold=fold, role=KEYS[role], epoch=round((half-1+seen/len(ids))/2, 4),
                           step=step, total_steps=total, lr=mult*3e-5, head_lr=mult*2e-4,
                           n=seen, window_n=nw, batch_loss=float(values[0]/len(batch)),
                           window_loss=float(window[0]/nw), half_loss=float(acc[0]/seen),
                           accuracy=float(window[1]/nw), confidence=float(window[2]/nw),
                           docs_per_sec=round(nw/max(now-window_begin, 1e-6), 3),
                           window_tokens=nt, tokens_per_sec=round(nt/max(now-window_begin, 1e-6)),
                           seconds=round(now-begin, 1))
                report = nw >= 192 or seen == len(ids) or pos == 0
                if report:
                    alloc = torch.cuda.memory_stats()["num_alloc_retries"]
                    row.update(peak_gib=round(torch.cuda.max_memory_allocated()/2**30, 2),
                               reserved_gib=round(torch.cuda.max_memory_reserved()/2**30, 2),
                               alloc_retries=alloc-retries, low_memory=low_memory)
                    retries = alloc
                    torch.cuda.reset_peak_memory_stats()
                print(json.dumps(row), file=log, flush=True)
                if report:
                    print({k: round(v,6) if isinstance(v,float) else v for k,v in row.items()})
                    window.fill(0)
                    nw = nt = 0
                    window_begin = now
        opt.zero_grad(set_to_none=True)
        z, eval_stats = predict(model, head, docs, pad, ix, known, eval_budget)
        eval_budget = eval_stats["budget"]
        truth = y[held].cpu().numpy()
        prob = torch.from_numpy(z[:len(held)]).softmax(1).numpy()
        pred, conf = prob.argmax(1), prob.max(1)
        wrong = pred != truth
        stats = dict(fold=fold, role=KEYS[role], epoch=half/2, f1=f1(truth,pred), validation=eval_stats,
                     accuracy=float((~wrong).mean()), confidence=float(conf.mean()),
                     wrong_confidence=float(conf[wrong].mean()) if wrong.any() else None)
        print("Held out", stats)
        dump(ck/"metrics.json", stats)
        model.save_pretrained(ck/"adapter", safe_serialization=True)
        atomic_torch(dict(lora={k:p.detach().cpu() for k,p in params.items()},
                          head=head.state_dict(), labels=labels, known=known.cpu()), ck/"model.pt")
        save(ck/"logits.npz", ix=ix, logits=z)
        algo, keys, pos, has_gauss, cached = np.random.get_state()
        # Per-checkpoint optimizer and RNG state is written last as a commit marker.
        atomic_torch(dict(opt=opt.state_dict(), half=half, step=step, total=total, budget=budget,
                          signature=signature, order=halves, config=cfg, python_rng=random.getstate(),
                          low_memory=low_memory, eval_budget=eval_budget,
                          numpy_rng=(algo, keys.tolist(), pos, has_gauss, cached),
                          cpu=torch.get_rng_state(), gpu=torch.cuda.get_rng_state()), ck/"state.pt")
    dump(folder/"done.json", dict(steps=total, epochs=cfg["epochs"]))


if __name__ == "__main__":
    main()
