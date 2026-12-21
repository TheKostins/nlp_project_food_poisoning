"""Small isolated training benchmark. Never writes into the training run."""
import argparse
import os
import time
from pathlib import Path

for k, v in dict(HF_HUB_OFFLINE="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
                 UNSLOTH_DISABLE_STATISTICS="1", UNSLOTH_LORA_BASE_INT8="0",
                 TOKENIZERS_PARALLELISM="false").items():
    os.environ[k] = v

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sdpa", action="store_true")
    p.add_argument("--eager", action="store_true")
    p.add_argument("--mask", action="store_true")
    p.add_argument("--trim", action="store_true")
    p.add_argument("--fraction", type=float, default=1.)
    p.add_argument("--eval", action="store_true")
    p.add_argument("--stride", type=int, default=0)
    p.add_argument("--budget", type=int, default=1024)
    p.add_argument("--steps", type=int, choices=range(2, 13), default=4)
    args = p.parse_args()
    if args.eager:
        os.environ["UNSLOTH_COMPILE_DISABLE"] = "1"
    import st1_full_gpu as g
    torch = g.torch
    g.set_memory_budget(args.fraction)
    torch.manual_seed(42)
    src = g.ROOT/"runs/st1/full_v1"
    dest = g.ROOT/"runs/st1/speed"/str(time.time_ns())
    dest.mkdir(parents=True)
    cfg = g.read(src/"config.json")
    train, valid, names = g.dataset()
    records = train + valid + g.read(src/"fold0/augmented.json")
    order = g.read(src/"fold0/hazard/training.json")["order"][1][:16*args.steps]
    assert all(i >= len(train)+len(valid) or (i<len(train) and cfg["parts"][i]!=0) for i in order)
    selected = [records[i] for i in order]
    local = Path.home()/".cache/huggingface/hub/models--ai-sage--Giga-Embeddings-instruct-3B-0826/snapshots"/g.REV
    docs, pad = g.encode_documents(local, selected, cfg, dest)
    lens = [sum(map(len, d)) for d in docs]
    model, head = g.load(local, cfg, len(names[0]))
    base = model.get_base_model()
    if args.sdpa:
        base.config._attn_implementation = "sdpa"
    if args.stride:
        g.enable_low_memory(model, args.stride)
    if args.mask:
        def masked(model, chunks, pad, recompute):
            ids = torch.nn.utils.rnn.pad_sequence(chunks, batch_first=True, padding_value=pad)
            lens = torch.tensor(list(map(len, chunks)))
            mask = (torch.arange(ids.size(1))[None,:] < lens[:,None]).long()
            def pool(x,m,dummy):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    h = model(input_ids=x, attention_mask=m).last_hidden_state
                return (h.float()*m.unsqueeze(-1)).sum(1)/m.sum(1,keepdim=True)+dummy*0
            a = ids.cuda(), mask.cuda(), torch.zeros((), device="cuda", requires_grad=True)
            return g.checkpoint(pool,*a,use_reentrant=True) if recompute else pool(*a)
        g.window_vectors = masked
    params = {k:v for k,v in model.named_parameters() if v.requires_grad}
    opt = torch.optim.AdamW([dict(params=list(params.values()),lr=3e-5),
                             dict(params=head.parameters(),lr=2e-4)],weight_decay=.01)
    ck = src/"fold0/hazard/epoch-0.5"
    state = torch.load(ck/"state.pt",map_location="cpu",weights_only=True)
    saved = torch.load(ck/"model.pt",map_location="cpu",weights_only=True)
    with torch.no_grad():
        for k,v in params.items():
            v.copy_(saved["lora"][k])
    head.load_state_dict(saved["head"])
    opt.load_state_dict(state["opt"])
    torch.set_rng_state(state["cpu"])
    torch.cuda.set_rng_state(state["gpu"])
    y = torch.tensor([names[0].index(r[g.KEYS[0]]) for r in selected],device="cuda")
    w = torch.tensor(g.read(src/"fold0/hazard/training.json")["weights"],device="cuda")
    known = saved["known"].cuda()
    model.train()
    head.train()
    print("BENCH",args,base.config._attn_implementation, "low_memory",state["low_memory"], dest)
    rows = []
    for j in range(args.steps):
        batch = list(range(j*16,j*16+16))
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        vals = g.train_batch(model,head,docs,lens,pad,batch,y,w,known,opt,args.budget)
        opt.step()
        torch.cuda.synchronize()
        sec = time.perf_counter()-t
        nt = sum(lens[i] for i in batch)
        row = dict(step=j,tokens=nt,sec=round(sec,3),tps=round(nt/sec),loss=float(vals[0]),
                   peak=round(torch.cuda.max_memory_allocated()/2**30,2),
                   reserved=round(torch.cuda.max_memory_reserved()/2**30,2),
                   retries=torch.cuda.memory_stats()["num_alloc_retries"])
        print("STEP", row)
        if args.trim and j == 0:
            opt.zero_grad(set_to_none=True)
            g.gc.collect()
            torch.cuda.empty_cache()
        rows.append(row)
        g.dump(dest/"timing.json",dict(args=vars(args),order=order,rows=rows))
    print("RESULT",round(sum(r["tokens"] for r in rows[1:])/sum(r["sec"] for r in rows[1:])))
    if args.eval:
        opt.zero_grad(set_to_none=True)
        ix = list(range(len(docs)))
        z, stats = g.predict(model,head,docs,pad,ix,known,4096)
        ref, _ = g.predict(model,head,docs,pad,ix,known,1024)
        stats["same_top1"] = int((z.argmax(1)==ref.argmax(1)).sum())
        stats["max_delta"] = float(abs(z-ref).max())
        print("EVAL",stats)
        g.dump(dest/"eval.json",stats)

if __name__ == "__main__":
    main()
