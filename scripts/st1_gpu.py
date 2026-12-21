"""Giga multi-task training. Invoked only by the Windows ST1 driver."""
import gc
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("UNSLOTH_DISABLE_STATISTICS", "1")
os.environ.setdefault("UNSLOTH_LORA_BASE_INT8", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
from unsloth import FastSentenceTransformer
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
import numpy as np

from st1_common import REV, N, dataset, rows, targets, indices, metrics, read, dump, save


def load(local, cfg, sizes):
    st = FastSentenceTransformer.from_pretrained(
        model_name=str(local), max_seq_length=cfg["length"], load_in_4bit=False,
        load_in_16bit=True, use_gradient_checkpointing=False, use_exact_model_name=True,
        dtype=torch.bfloat16, trust_remote_code=True)
    st = FastSentenceTransformer.get_peft_model(
        st, random_state=42, use_gradient_checkpointing=False, r=cfg["rank"],
        lora_alpha=2 * cfg["rank"], lora_dropout=0., bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = st[0].auto_model
    base = model.get_base_model()
    if base.config.is_causal or any(x.self_attn.is_causal for x in base.layers):
        raise ValueError("Expected bidirectional Giga")
    dim = base.config.hidden_size
    heads = torch.nn.ModuleList([torch.nn.Sequential(torch.nn.LayerNorm(dim), torch.nn.Dropout(.1),
                                                       torch.nn.Linear(dim, n)) for n in sizes]).cuda()
    return model, heads


def tokenize(tok, records, limit):
    result = []
    for i in range(0, len(records), 128):
        docs = [r["title"] + "\n" + " ".join(r["text"].split()) for r in records[i:i+128]]
        for ids in tok(docs, truncation=False, verbose=False)["input_ids"]:
            if len(ids) > limit:
                tail = limit // 4
                ids = ids[:limit-tail] + ids[-tail:]
            result.append(torch.tensor(ids, dtype=torch.long))
    return result


def forward(model, heads, tokens, pad, ix, masks):
    seq = [tokens[i] for i in ix]
    x = torch.nn.utils.rnn.pad_sequence(seq, batch_first=True, padding_value=pad).cuda()
    mask = (torch.arange(x.shape[1])[None, :] < torch.tensor([len(s) for s in seq])[:, None]).long().cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = model(input_ids=x, attention_mask=mask).last_hidden_state
    pooled = (h.float() * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
    return [head(pooled).masked_fill(~known, -1e4) for head, known in zip(heads, masks)]


@torch.no_grad()
def predict(model, heads, tokens, pad, ix, masks, batch):
    model.eval()
    heads.eval()
    order = np.argsort([len(tokens[i]) for i in ix])
    chunks = [[], []]
    for i in range(0, len(ix), batch):
        logits = forward(model, heads, tokens, pad, ix[order[i:i+batch]], masks)
        for buf, z in zip(chunks, logits):
            buf.append(z.cpu())
    return [torch.cat(buf).numpy()[np.argsort(order)] for buf in chunks]


def restore(path, params, heads, opt=None):
    print("Restoring", path, flush=True)
    state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    if params.keys() != state["lora"].keys():
        raise ValueError(f"Incompatible checkpoint {path}")
    with torch.no_grad():
        for k, p in params.items():
            p.copy_(state["lora"][k])
    heads.load_state_dict(state["heads"])
    if opt is not None:
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])


def train_half(model, heads, tokens, pad, tr, y, masks, weights, opt, cfg, ck, fold, step):
    model.train()
    heads.train()
    rng = np.random.default_rng(42 + fold * 100 + (step-1)//2)
    ids = np.array_split(rng.permutation(tr), 2)[(step-1) % 2]
    start = time.monotonic()
    total = np.zeros(5)
    window = np.zeros(5)
    nw = 0
    with (ck / "train.jsonl").open("w", encoding="utf8") as log:
        for pos in range(0, len(ids), 16):
            ix = ids[pos:pos+16]
            labels = y[torch.as_tensor(ix, device="cuda")]
            w = [v[labels[:, j]] for j, v in enumerate(weights)]
            denom = [v.sum() for v in w]
            opt.zero_grad(set_to_none=True)
            stats = torch.zeros(5, device="cuda")
            for offset in range(0, len(ix), cfg["batch"]):
                sl = slice(offset, offset+cfg["batch"])
                logits = forward(model, heads, tokens, pad, ix[sl], masks)
                loss = 0.
                for j, z in enumerate(logits):
                    target = labels[sl, j]
                    # Smooth only over supported classes. Missing classes never enter the normalizer.
                    lp = z.log_softmax(1)
                    ce = -.97 * lp.gather(1, target[:, None]).squeeze(1) - .03 * (lp * masks[j]).sum(1) / masks[j].sum()
                    loss = loss + (ce * w[j][sl]).sum() / denom[j]
                    conf, pred = z.detach().softmax(1).max(1)
                    stats[1+2*j] += conf.sum()
                    stats[2+2*j] += (pred == target).sum()
                loss.backward()
                stats[0] += loss.detach() * len(ix)
            torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]],
                                           1., error_if_nonfinite=True)
            opt.step()
            a = stats.cpu().numpy()
            total += a
            window += a
            nw += len(ix)
            seen = pos + len(ix)
            record = dict(fold=fold, epoch=round((step-1+seen/len(ids))/2, 4), seen=seen,
                          batch_n=len(ix), batch_loss=float(a[0]/len(ix)), window_n=nw,
                          window_loss=float(window[0]/nw), half_loss=float(total[0]/seen),
                          h_conf=float(window[1]/nw), h_acc=float(window[2]/nw),
                          p_conf=float(window[3]/nw), p_acc=float(window[4]/nw),
                          seconds=round(time.monotonic()-start, 1))
            print(json.dumps(record), file=log, flush=True)
            if nw >= 192 or seen == len(ids):
                print("GPU", {k: round(v, 4) for k, v in record.items()}, flush=True)
                window.fill(0)
                nw = 0


def run_fold(out, cfg, local, tokens, pad, y, sizes, parts, nq, fold, test):
    folder = out / f"fold{fold}"
    folder.mkdir(exist_ok=True)
    tr, ix = indices(parts, fold, nq, test)
    if sys.argv[2] == "f1test":
        steps = read(Path(sys.argv[4]) / "steps.json")
    elif test:
        steps = [read(Path(sys.argv[4]) / "blend.json")["step"]]
    else:
        steps = list(range(cfg.get("first_step", 1), cfg["epochs"]*2+1))
    def ckpt(step):
        return folder / f"epoch-{step/2:.1f}"
    filename = "test.npz" if test else "logits.npz"
    if all((ckpt(s)/filename).exists() for s in steps):
        print("GPU cached", fold, flush=True)
        return
    torch.manual_seed(42 + fold)
    model, heads = load(local, cfg, sizes)
    params = {k: p for k, p in model.named_parameters() if p.requires_grad}
    if not params:
        raise ValueError("No trainable LoRA weights")
    counts = [torch.bincount(y[torch.as_tensor(tr, device="cuda"), j], minlength=n) for j, n in enumerate(sizes)]
    masks = [c > 0 for c in counts]
    weights = []
    for c in counts:
        v = c.float().clamp_min(1).rsqrt()
        weights.append((v / ((v*c).sum()/c.sum())).clamp_max(4.))
    opt = None if test else torch.optim.AdamW([dict(params=list(params.values()), lr=5e-5),
                                               dict(params=heads.parameters(), lr=3e-4)])
    last = None
    for s in steps:
        ck = ckpt(s)
        if (ck / filename).exists():
            continue
        state = ck / "state.pt"
        if state.exists():
            restore(state, params, heads, opt)
        elif test:
            raise FileNotFoundError(state)
        else:
            if s > 1 and last != s-1:
                restore(ckpt(s-1) / "state.pt", params, heads, opt)
            print("Training fold", fold, "epoch", (s-1)/2, "->", s/2, flush=True)
            ck.mkdir(exist_ok=True)
            train_half(model, heads, tokens, pad, tr, y, masks, weights, opt, cfg, ck, fold, s)
            model.save_pretrained(ck)
            torch.save(dict(lora={k: p.detach().cpu() for k, p in params.items()}, heads=heads.state_dict(),
                            optimizer=opt.state_dict(), cpu_rng=torch.get_rng_state(),
                            cuda_rng=torch.cuda.get_rng_state()), ck / "state.tmp")
            (ck / "state.tmp").replace(state)
        last = s
        z = predict(model, heads, tokens, pad, ix, masks, cfg["batch"])
        if not all(np.isfinite(a).all() for a in z):
            raise ValueError("Nonfinite logits")
        if not test:
            held = ix[:-nq]
            truth = y.cpu().numpy()[held]
            stats = metrics(truth, [a[:-nq] for a in z])
            for j, a in enumerate(z):
                logits = torch.from_numpy(a[:-nq])
                conf, pred = logits.softmax(1).max(1)
                ok = pred == torch.from_numpy(truth[:, j])
                stats[("hazard", "product")[j]] = dict(confidence=conf.mean().item(),
                    wrong_confidence=conf[~ok].mean().item() if (~ok).any() else None)
            dump(ck / "metrics.json", stats)
            print("GPU held-out", fold, s/2, stats, flush=True)
        save(ck / filename, ix=ix, h=z[0], p=z[1])


def main():
    out = Path(sys.argv[1])
    test = sys.argv[2] in ("test", "f1test")
    cfg = read(out / "config.json")
    if sys.argv[2] == "extend":
        extended = read(Path(sys.argv[4]) / "config.json")
        if dict(extended, epochs=cfg["epochs"]) != cfg or extended["epochs"] <= cfg["epochs"]:
            raise ValueError("Extension must preserve the original training configuration")
        cfg = dict(extended, first_step=2*cfg["epochs"]+1)
    cfg["batch"] = int(sys.argv[3])
    train, valid, names = dataset()
    if test and os.environ.get("ST1_BLIND_TEST") == "1":
        from st1_common import blind_test
        query = blind_test()
    else:
        query = rows("test") if test else valid
    parts = np.array(cfg["parts"])
    hub = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))
    local = hub / "models--ai-sage--Giga-Embeddings-instruct-3B-0826" / "snapshots" / REV
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 9 * 2**30:
        raise SystemExit("Stop Basalt first. Need free GPU memory.")
    tok = AutoTokenizer.from_pretrained(str(local), trust_remote_code=True)
    tokens = tokenize(tok, train + query, cfg["length"])
    y = torch.tensor(targets(train, names), device="cuda")
    for fold in range(N):
        run_fold(out, cfg, local, tokens, tok.pad_token_id or 0, y, list(map(len, names)),
                 parts, len(query), fold, test)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
