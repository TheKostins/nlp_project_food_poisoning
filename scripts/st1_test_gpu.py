"""One Giga backbone, swap the complete LoRA and document head per checkpoint."""
import os
import sys
from pathlib import Path

import st1_full_gpu as g
from st1_common import blind_test, read, save, N, REV


def main():
    torch = g.torch
    src, out = map(Path,sys.argv[1:3])
    cfg = read(src/"config.json")
    query = blind_test()
    signature = read(out/"locked.json")["query"]
    if g.fingerprint([[r["uid"],r["title"],r["text"]] for r in query]) != signature:
        raise ValueError("Test data changed")
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 9*2**30:
        raise RuntimeError("Close Basalt and free GPU memory first")
    g.set_memory_budget(.84)
    hub = Path(os.environ.get("HF_HUB_CACHE",Path.home()/".cache/huggingface/hub"))
    local = hub/"models--ai-sage--Giga-Embeddings-instruct-3B-0826"/"snapshots"/REV
    docs,pad = g.encode_documents(local,query,cfg,out)
    labels = cfg["names"]
    model,h = g.load(local,cfg,len(labels[0]))
    heads = [h,g.DocumentHead(model.get_base_model().config.hidden_size,len(labels[1])).float().cuda()]
    params = {k:p for k,p in model.named_parameters() if p.requires_grad}
    budget = 4096
    ix = g.np.arange(len(query))
    for f in range(N):
        for j,role in enumerate(("hazard","product")):
            for step in range(1,2*cfg["epochs"]+1):
                ck = src/f"fold{f}"/role/f"epoch-{step/2:.1f}"/"model.pt"
                target = out/f"full-{f}-{j}-{step}.npz"
                if target.exists():
                    continue
                print("Full test",ck,flush=True)
                state = torch.load(ck,map_location="cpu",weights_only=True,mmap=True)
                if not params or params.keys()!=state["lora"].keys() or state["labels"]!=labels[j]:
                    raise ValueError(f"Invalid checkpoint {ck}")
                with torch.no_grad():
                    for k,p in params.items():
                        p.copy_(state["lora"][k])
                heads[j].load_state_dict(state["head"])
                known = state["known"].cuda()
                del state
                z,stats = g.predict(model,heads[j],docs,pad,ix,known,budget)
                budget = stats["budget"]
                save(target,query=signature,logits=z)


if __name__ == "__main__":
    main()
