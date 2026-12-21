"""Fit listwise scorers using only NumPy and PyTorch. Input from listwise_data.py."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SEEDS = (42, 43, 44)
MODES = ("list", "list_bm25", "cnn", "cnn_bm25")


class TextCNN(nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.embed = nn.Embedding(vocab, 24, padding_idx=0)
        self.conv = nn.ModuleList(nn.Conv1d(24, 16, k) for k in (1, 2, 3))
        self.proj = nn.Sequential(nn.Dropout(0.2), nn.Linear(48, 24), nn.LayerNorm(24))

    def forward(self, docs, labels, ids):
        text = self.embed(docs).transpose(1, 2)
        pooled = [F.gelu(conv(text).amax(dim=-1)) for conv in self.conv]
        doc = self.proj(torch.cat(pooled, dim=-1))
        names = self.embed(labels).sum(dim=1) / labels.ne(0).sum(dim=1, keepdim=True).clamp_min(1)
        return doc[:, None] * names[ids]


class Ranker(nn.Module):
    def __init__(self, width, vocab, cnn):
        super().__init__()
        self.text = TextCNN(vocab) if cnn else None
        self.local = nn.Sequential(nn.Linear(width + (24 if cnn else 0), 64), nn.GELU(),
                                   nn.Dropout(0.1), nn.Linear(64, 32), nn.GELU())
        self.attention = nn.Linear(32, 1)
        self.score = nn.Sequential(nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, x, docs, labels, ids):
        if self.text is not None:
            x = torch.cat([x, self.text(docs, labels, ids)], dim=-1)
        h = self.local(x)
        context = (self.attention(h).softmax(dim=1) * h).sum(dim=1, keepdim=True)
        return self.score(torch.cat([h, h - context], dim=2)).squeeze(-1)


def fit(data, mode, seed, device, epochs=12):
    torch.manual_seed(seed)
    y = data["y"]
    n = len(y)
    train = np.flatnonzero(y.any(axis=1))
    targets = torch.tensor(y.argmax(axis=1), device=device)
    x = data["x"]
    if mode.endswith("_bm25"):
        x = np.concatenate([x, data["bm"]], axis=2)
    # Compress long tails of similarity votes. Fit scaling on OOF features only.
    scale = np.maximum(x[:n].std(axis=(0, 1)), 1e-6)
    x = torch.tensor(np.arcsinh(x / scale), device=device)
    docs, labels, ids = [torch.tensor(data[key], dtype=torch.long, device=device)
                         for key in ("docs", "labels", "ids")]
    net = Ranker(x.shape[-1], int(data["vocab"]), mode.startswith("cnn")).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.0003)
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        net.train()
        for idx in torch.tensor(rng.permutation(train), device=device).split(128):
            optimizer.zero_grad(set_to_none=True)
            logits = net(x[idx], docs[idx], labels, ids[idx])
            loss = F.cross_entropy(logits, targets[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            optimizer.step()
        schedule.step()
    net.eval()
    with torch.no_grad():
        pred = torch.cat([net(x[i], docs[i], labels, ids[i])
                          for i in torch.arange(n, len(x), device=device).split(128)])
    result = pred.cpu().numpy()
    if not np.isfinite(result).all():
        raise ValueError(f"Nonfinite scores for {mode}, seed {seed}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path(__file__).parent / "artifacts/runs/listwise_v1")
    parser.add_argument("--device", default="cpu", choices=("cpu", "mps", "cuda"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    for role in ("product", "hazard"):
        with np.load(args.run / f"{role}.npz") as cache:
            data = dict(cache)
        for mode in MODES:
            path = args.run / f"{mode}_{role}.npz"
            if path.exists():
                raise FileExistsError(path)
            scores = []
            for seed in SEEDS:
                start = time.perf_counter()
                scores.append(fit(data, mode, seed, args.device))
                print(role, mode, seed, round(time.perf_counter()-start, 2), "s", flush=True)
            np.savez_compressed(path, logits=np.stack(scores), seeds=SEEDS, device=args.device)


if __name__ == "__main__":
    main()
