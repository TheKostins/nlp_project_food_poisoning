"""Qwen3.5-9B QLoRA with answer-only loss, OOF candidates and open label generation."""
import argparse
import json
import os
import random
import time
from pathlib import Path

from food_common import ROLES, data, dump, fingerprint, lines, log, messages, read, save_predictions, snapshot

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
MODEL = "Qwen/Qwen3.5-9B"
REV = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"


def encode_prompt(tok, job, independent=False):
    text = tok.apply_chat_template(messages(job, independent, compact=True), tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    return tok.encode(text, add_special_tokens=False)


def example(tok, job, row, rng):
    job = dict(job)
    independent = rng.random() < .2
    for role in ROLES:
        candidates = list(job[role][:12])
        if rng.random() < .18:
            candidates = [x for x in candidates if x != row[role]]
            job["examples"] = []
        if rng.random() < .4:
            rng.shuffle(candidates)
        job[role] = candidates
    prompt = encode_prompt(tok, job, independent)
    answer = json.dumps({k: row[k] for k in ROLES}, ensure_ascii=False, separators=(",", ":"))
    return prompt, tok.encode(answer, add_special_tokens=False) + [tok.eos_token_id]


def loss_for(model, tok, job, row, rng):
    prompt, answer = example(tok, job, row, rng)
    ids = torch.tensor([prompt + answer[:-1]], device="cuda")
    target = torch.tensor(answer, device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(input_ids=ids, use_cache=False, logits_to_keep=len(answer)).logits[0].float()
        loss = torch.nn.functional.cross_entropy(logits, target)
    return loss, logits.detach().softmax(-1).amax(-1).mean().item()


def parse(text):
    obj, _ = json.JSONDecoder().raw_decode(text[text.index("{"):])
    if not isinstance(obj, dict) or any(not isinstance(obj.get(k), str) or not obj[k].strip() for k in ROLES):
        raise ValueError("Missing product/hazard")
    return {k: obj[k].strip() for k in ROLES}


def predict(model, tok, jobs, rows, out, independent):
    out.mkdir(parents=True, exist_ok=True)
    model.eval()
    pred = {}
    with (out/"responses.jsonl").open("w", encoding="utf8") as f, torch.inference_mode():
        for i, job in enumerate(jobs):
            ids = torch.tensor([encode_prompt(tok, job, independent)], device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                result = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                                        max_new_tokens=96, do_sample=False, use_cache=True,
                                        return_dict_in_generate=True, output_scores=True,
                                        pad_token_id=tok.eos_token_id)
            tokens = result.sequences[0, ids.shape[1]:]
            text = tok.decode(tokens, skip_special_tokens=True)
            conf = [float(s.float().softmax(-1).max()) for s in result.scores]
            try:
                obj = parse(text)
                fallback = False
            except (ValueError, TypeError):
                obj = {k: job[k][0] for k in ROLES}
                fallback = True
            pred[job["uid"]] = obj
            log(f, dict(uid=job["uid"], raw=text, answer=obj, retrieval_fallback=fallback,
                        token_confidence=conf, input_ids=ids[0].tolist()))
            del result
            if i % 20 == 0:
                print("predicted", i+1, "/", len(jobs), text[:140], flush=True)
    save_predictions(out, rows, pred)


def train(model, tok, jobs, ref, val, query, args, folder):
    gold = {r["uid"]: r for r in ref}
    if set(gold) != {j["uid"] for j in jobs} or len(jobs) != len(gold):
        raise ValueError("OOF rows do not match training split")
    if any(j["uid"] in j["example_ids"] for j in jobs):
        raise ValueError("Self-retrieval")
    rng = random.Random(42)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr)
    begin = time.monotonic()
    for epoch in range(args.epochs):
        rng.shuffle(jobs)
        mid = (len(jobs)+1)//2
        for half, part in enumerate((jobs[:mid], jobs[mid:]), 1):
            ckpt = folder / f"epoch-{epoch + half/2:.1f}"
            ckpt.mkdir(parents=True, exist_ok=False)
            model.train()
            with (ckpt / "train.jsonl").open("w", encoding="utf8") as f:
                for start in range(0, len(part), args.accum):
                    batch = part[start:start+args.accum]
                    opt.zero_grad(set_to_none=True)
                    losses, confidence = [], []
                    for job in batch:
                        loss, conf = loss_for(model, tok, job, gold[job["uid"]], rng)
                        (loss / len(batch)).backward()
                        losses.append(loss.item())
                        confidence.append(conf)
                    torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
                    opt.step()
                    record = dict(epoch=epoch + half/2, seen=start+len(batch), loss=sum(losses)/len(batch),
                                  token_confidence=sum(confidence)/len(batch), seconds=round(time.monotonic()-begin, 1))
                    log(f, record)
                    if start % (args.accum * 5) == 0:
                        print(record, flush=True)
            model.save_pretrained(ckpt)
            tok.save_pretrained(ckpt)
            print("saved", ckpt, flush=True)
            # No repeated test evaluation during training.
            if args.split == "valid":
                predict(model, tok, val, query, ckpt/"valid", False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["train", "predict"])
    p.add_argument("--split", default="valid", choices=["valid", "test"])
    p.add_argument("--run", default="lex")
    p.add_argument("--tag", default="qwen")
    p.add_argument("--adapter", type=Path)
    p.add_argument("--independent", action="store_true")
    p.add_argument("--rank", type=int, default=16, choices=range(1, 33))
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=8e-5)
    args = p.parse_args()
    if args.mode == "train" and (args.independent or args.adapter):
        p.error("--independent and --adapter are inference options")
    if min(args.epochs, args.accum, args.lr) <= 0:
        p.error("Positive epochs, accum and lr required")
    from food_common import RUNS
    run = RUNS / args.run / args.split
    jobs = lines(run/"jobs.jsonl")
    ref, query = data(args.split)
    if [j["uid"] for j in jobs] != [r["uid"] for r in query]:
        p.error("Wrong evaluation jobs")
    out = run / args.tag
    if out.exists():
        p.error("Use a fresh --tag to preserve existing checkpoints")
    global torch
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoTokenizer, BitsAndBytesConfig, Qwen3_5ForConditionalGeneration
    torch.manual_seed(42)
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 10 * 2**30:
        p.error("Stop Basalt and use the Windows CUDA interpreter")
    local = snapshot(MODEL, REV)
    tok = AutoTokenizer.from_pretrained(local)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        local, dtype=torch.bfloat16, device_map={"": 0}, quantization_config=quant, attn_implementation="sdpa")
    if args.mode == "train":
        # Keep the large frozen vocabulary projection and embeddings in BF16 on a 16 GB card.
        model.requires_grad_(False)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        targets = [k for k, _ in model.named_modules() if "language_model.layers." in k and
                   k.endswith((".q_proj", ".k_proj", ".v_proj", ".o_proj", ".gate_proj", ".up_proj", ".down_proj"))]
        if not targets:
            raise RuntimeError("Qwen language projections not found")
        model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=args.rank*2,
                               target_modules=targets, task_type="CAUSAL_LM", lora_dropout=0.0))
        model.print_trainable_parameters()
    elif args.adapter:
        model = PeftModel.from_pretrained(model, str(args.adapter))
    dump(out/"config.json", dict(args={k: str(v) for k, v in vars(args).items()}, jobs=fingerprint(jobs), rev=REV))
    if args.mode == "train":
        train(model, tok, lines(run/"oof.jsonl"), ref, jobs, query, args, out)
    else:
        predict(model, tok, jobs, query, out, args.independent)


if __name__ == "__main__":
    main()
