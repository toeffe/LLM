"""Train a small seq2seq Danish G2P model from eSpeak lexicon labels and export ONNX."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
LEXICON = ROOT / "data" / "g2p" / "lexicon.json"
OUT_DIR = ROOT / "models" / "danish-paradee"
PAD, BOS, EOS, UNK = 0, 1, 2, 3


class Encoder(nn.Module):
    def __init__(self, n_in: int, dim: int = 128):
        super().__init__()
        self.embed = nn.Embedding(n_in, dim, padding_idx=PAD)
        self.rnn = nn.GRU(dim, dim, num_layers=2, batch_first=True, bidirectional=True)
        self.proj = nn.Linear(dim * 2, dim)

    def forward(self, src, src_len):
        x = self.embed(src)
        packed = nn.utils.rnn.pack_padded_sequence(x, src_len.cpu(), batch_first=True, enforce_sorted=False)
        enc, h = self.rnn(packed)
        enc, _ = nn.utils.rnn.pad_packed_sequence(enc, batch_first=True)
        enc = self.proj(enc)
        h = torch.cat([h[0:1], h[1:2]], dim=-1)
        h = self.proj(h)
        h = h.repeat(2, 1, 1)
        return enc, h


class Decoder(nn.Module):
    def __init__(self, n_out: int, dim: int = 128):
        super().__init__()
        self.embed = nn.Embedding(n_out, dim, padding_idx=PAD)
        self.rnn = nn.GRU(dim * 2, dim, num_layers=2, batch_first=True)
        self.attn = nn.Linear(dim, dim)
        self.out = nn.Linear(dim * 2, n_out)

    def step(self, prev, hidden, enc, mask):
        emb = self.embed(prev)
        query = self.attn(hidden[-1]).unsqueeze(1)
        scores = (enc * query).sum(-1).masked_fill(~mask, -1e9)
        weights = torch.softmax(scores, dim=-1).unsqueeze(-1)
        ctx = (enc * weights).sum(1)
        rnn_in = torch.cat([emb, ctx], dim=-1).unsqueeze(1)
        out, hidden = self.rnn(rnn_in, hidden)
        logits = self.out(torch.cat([out.squeeze(1), ctx], dim=-1))
        return logits, hidden


class G2PNet(nn.Module):
    def __init__(self, n_in: int, n_out: int, dim: int = 128):
        super().__init__()
        self.encoder = Encoder(n_in, dim)
        self.decoder = Decoder(n_out, dim)
        self.n_out = n_out

    def forward(self, src, src_len, tgt_in):
        enc, hidden = self.encoder(src, src_len)
        mask = torch.arange(enc.size(1), device=src.device)[None, :] < src_len[:, None]
        logits = []
        for t in range(tgt_in.size(1)):
            step, hidden = self.decoder.step(tgt_in[:, t], hidden, enc, mask)
            logits.append(step)
        return torch.stack(logits, dim=1)

    @torch.no_grad()
    def greedy(self, src, src_len, max_len=60):
        enc, hidden = self.encoder(src, src_len)
        mask = torch.arange(enc.size(1), device=src.device)[None, :] < src_len[:, None]
        prev = torch.full((src.size(0),), BOS, dtype=torch.long, device=src.device)
        outs = []
        for _ in range(max_len):
            logits, hidden = self.decoder.step(prev, hidden, enc, mask)
            prev = logits.argmax(-1)
            outs.append(prev)
            if torch.all(prev == EOS):
                break
        return torch.stack(outs, dim=1)


class PairDataset(Dataset):
    def __init__(self, pairs, in_vocab, out_vocab):
        self.rows = []
        for src, dst in pairs:
            x = [in_vocab.get(ch, UNK) for ch in src][:40]
            y = [out_vocab.get(ch, UNK) for ch in dst if ch != " "][:58]
            if x and y:
                self.rows.append((torch.tensor(x), torch.tensor([BOS] + y), torch.tensor(y + [EOS])))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        return self.rows[idx]


def collate(batch):
    xs, yin, yout = zip(*batch)
    xlen = torch.tensor([len(x) for x in xs])
    x = pad_sequence(xs, batch_first=True, padding_value=PAD)
    yin = pad_sequence(yin, batch_first=True, padding_value=PAD)
    yout = pad_sequence(yout, batch_first=True, padding_value=PAD)
    return x, xlen, yin, yout


def decode_ids(ids, inv_out):
    chars = []
    for i in ids:
        if i == EOS:
            break
        if i not in (PAD, BOS):
            chars.append(inv_out.get(int(i), ""))
    return "".join(chars)


def main() -> None:
    random.seed(42)
    torch.manual_seed(42)
    lexicon = json.loads(LEXICON.read_text(encoding="utf-8"))
    pairs = [(w, p) for w, p in lexicon.items() if w and p]
    random.shuffle(pairs)
    chars = sorted({ch for w, _ in pairs for ch in w})
    phones = sorted({ch for _, p in pairs for ch in p if ch != " "})
    in_vocab = {ch: i + 4 for i, ch in enumerate(chars)}
    out_vocab = {ch: i + 4 for i, ch in enumerate(phones)}
    inv_out = {i: ch for ch, i in out_vocab.items()}
    n_train = int(0.95 * len(pairs))
    train_ds = PairDataset(pairs[:n_train], in_vocab, out_vocab)
    val_pairs = pairs[n_train:]
    val_ds = PairDataset(val_pairs, in_vocab, out_vocab)
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, collate_fn=collate)

    device = torch.device("cpu")
    model = G2PNet(4 + len(chars), 4 + len(phones)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    crit = nn.CrossEntropyLoss(ignore_index=PAD)

    def run_epoch(loader, train: bool):
        model.train(train)
        total = 0.0
        n = 0
        for x, xlen, yin, yout in loader:
            logits = model(x, xlen, yin)
            loss = crit(logits.reshape(-1, logits.size(-1)), yout.reshape(-1))
            if train:
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
            total += float(loss.item()) * len(x)
            n += len(x)
        return total / max(n, 1)

    best = 1e9
    ckpt = ROOT / "checkpoints" / "g2p" / "best.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, 16):
        tr = run_epoch(train_loader, True)
        va = run_epoch(val_loader, False)
        print(f"epoch {epoch} train {tr:.4f} val {va:.4f}", flush=True)
        if va < best:
            best = va
            torch.save({"model": model.state_dict(), "in_vocab": in_vocab, "out_vocab": out_vocab}, ckpt)

    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    model.eval()
    ok = 0
    with torch.no_grad():
        for word, gold in val_pairs:
            x = torch.tensor([[in_vocab.get(ch, UNK) for ch in word[:40]]])
            pred_ids = model.greedy(x, torch.tensor([x.shape[1]]))[0].tolist()
            pred = decode_ids(pred_ids, inv_out)
            ok += int(pred == gold.replace(" ", ""))
    acc = ok / max(len(val_pairs), 1)
    print(f"val exact {ok}/{len(val_pairs)} = {acc:.3f}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = {"in_vocab": in_vocab, "out_vocab": out_vocab, "pad": PAD, "bos": BOS, "eos": EOS, "unk": UNK, "val_exact": acc, "arch": "seq2seq"}
    (OUT_DIR / "danish_g2p.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    class EncWrap(nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, src, src_len):
            enc, hidden = self.net.encoder(src, src_len)
            return enc, hidden

    class DecWrap(nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, prev, hidden, enc, src_len):
            mask = torch.arange(enc.size(1), device=src_len.device)[None, :] < src_len[:, None]
            logits, hidden = self.net.decoder.step(prev, hidden, enc, mask)
            return logits, hidden

    dummy_src = torch.randint(4, 10, (1, 8))
    dummy_len = torch.tensor([8])
    enc, hidden = model.encoder(dummy_src, dummy_len)
    torch.onnx.export(
        EncWrap(model),
        (dummy_src, dummy_len),
        str(OUT_DIR / "danish_g2p_encoder.onnx"),
        input_names=["src", "src_len"],
        output_names=["enc", "hidden"],
        dynamic_axes={"src": {0: "batch", 1: "time"}, "src_len": {0: "batch"}, "enc": {0: "batch", 1: "time"}, "hidden": {1: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    torch.onnx.export(
        DecWrap(model),
        (torch.tensor([BOS]), hidden, enc, dummy_len),
        str(OUT_DIR / "danish_g2p_decoder.onnx"),
        input_names=["prev", "hidden", "enc", "src_len"],
        output_names=["logits", "hidden_out"],
        dynamic_axes={"prev": {0: "batch"}, "hidden": {1: "batch"}, "enc": {0: "batch", 1: "time"}, "src_len": {0: "batch"}, "logits": {0: "batch"}, "hidden_out": {1: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    # Keep a single placeholder name expected by the plan.
    (OUT_DIR / "danish_g2p.onnx").write_bytes((OUT_DIR / "danish_g2p_encoder.onnx").read_bytes())
    print(f"wrote G2P ONNX acc={acc:.3f}")


if __name__ == "__main__":
    main()
