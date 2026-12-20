"""Listwise fine-tuning. One softmax over NONE and all buyer offers in a chat."""

import argparse
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from tokenizers import BertWordPieceTokenizer, Tokenizer
from torch import nn
from transformers import BertModel

from shared import NONE, OUT, VERTICALS, evaluate, expanded, folds, save, split_data


# Готовим токены диалогов и варианты цен для модели.
def prepare(rows, tiny, *, max_tokens=112, neighbor_tokens=12, neighbor_chars=120):
    tok = (
        Tokenizer.from_file("model/tokenizer.json")
        if tiny
        else BertWordPieceTokenizer(
            "bert_base/vocab.txt", lowercase=False, strip_accents=False
        )
    )

    # Кодируем текст токенизатором выбранной модели.
    def enc(text):
        return tok.encode(text, add_special_tokens=False).ids

    cls, sep, mark = (tok.token_to_id(t) for t in ("[CLS]", "[SEP]", "[MASK]"))
    roles = [enc(w) for w in ("покупатель", "продавец")]
    prefix = {
        v: [cls] + enc(w) + [sep]
        for v, w in zip(VERTICALS, ["товары", "авто", "недвижимость", "услуги"])
    }
    samples = {}
    index = 0
    for row, (v, gold, ms, _) in enumerate(rows):
        opts = defaultdict(list)
        for i, a, b, _ in expanded(ms):
            opts[i].append((a, b, index))
            index += 1
        if not opts:
            continue
        tokens = []
        positions = []
        for i, m in enumerate(ms):
            if not any(j in opts for j in (i - 1, i, i + 1)):
                continue
            text = m["text"]
            tokens += roles[int(m["side"])]
            if i not in opts:
                tokens += enc(text[:neighbor_chars])[:neighbor_tokens] + [sep]
                continue
            end = 0
            for a, b, ix in opts[i]:
                if a >= end:
                    tokens += enc(text[end:a])
                positions.append((len(tokens), text[a:b], ix))
                tokens += [mark] + enc(text[a:b])[:10]
                end = max(end, b)
            tokens += enc(text[end:]) + [sep]
        # Retain candidate markers and the closest context if the dialogue is long.
        limit = max_tokens - len(prefix[v])
        if len(tokens) > limit:
            keep = set()
            for dist in range(limit):
                for pos, _, _ in reversed(positions):
                    for j in (pos + dist, pos - dist):
                        if 0 <= j < len(tokens):
                            keep.add(j)
                        if len(keep) == limit:
                            break
                    if len(keep) == limit:
                        break
                if len(keep) == limit:
                    break
            remap = {j: k for k, j in enumerate(sorted(keep))}
            positions = [
                (remap[pos], s, ix) for pos, s, ix in positions if pos in remap
            ]
            tokens = [tokens[j] for j in remap]
        loc = [0] + [len(prefix[v]) + j for j, s, ix in positions]
        strings = [NONE] + [s for j, s, ix in positions]
        valid = [int(s == gold) for s in strings]
        samples[row] = (
            prefix[v] + tokens,
            loc,
            strings,
            valid,
            [ix for j, s, ix in positions],
        )
    return samples, index


# Обучаем модель диалога и получаем оценки кандидатов.
def fit(
    data,
    indices,
    eval_ids,
    n_candidates,
    tiny,
    epochs,
    tag,
    checkpoint=None,
    *,
    seed=719,
    sample_weights=None,
):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    torch.set_num_threads(6)
    d = (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    bert = BertModel.from_pretrained(
        "model" if tiny else "bert_base", add_pooling_layer=False
    )
    start = 0 if tiny else 6
    bert.embeddings.requires_grad_(False)
    bert.encoder.layer[:start].requires_grad_(False)
    bert.to(d)
    head = nn.Sequential(nn.Dropout(0.15), nn.Linear(bert.config.hidden_size, 1)).to(d)
    if checkpoint is not None:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if start != state["start"]:
            raise ValueError("Wrong RuBERT variant for checkpoint")
        bert.encoder.layer[start:].load_state_dict(state["encoder"])
        head.load_state_dict(state["head"])
        epochs = 0
    lr = [9e-5 if tiny else 3e-5, 0.0007]
    opt = torch.optim.AdamW(
        [
            {"params": bert.encoder.layer[start:].parameters()},
            {"params": head.parameters()},
        ],
        foreach=False,
    )
    train = [i for i in indices if i in data and any(data[i][3])]
    test = [i for i in eval_ids if i in data]

    # Группируем диалоги близкой длины в пакеты.
    def batches(ids):
        order = sorted(ids, key=lambda i: len(data[i][0]) // 8)
        return [order[k : k + 48] for k in range(0, len(ids), 48)]

    # Вычисляем оценки цен для пакета диалогов.
    def forward(batch):
        width = 8 * ((max(len(data[i][0]) for i in batch) + 7) // 8)
        n = max(len(data[i][1]) for i in batch)

        # Дополняем поля пакета до одинаковой длины.
        def pad(field, length, value):
            return torch.tensor(
                [
                    data[i][field] + [value] * (length - len(data[i][field]))
                    for i in batch
                ],
                device=d,
            )

        x = pad(0, width, 0)
        pos = pad(1, n, -1)
        with torch.autocast(
            d, dtype=torch.bfloat16, enabled=not tiny and d in ("cuda", "mps")
        ):
            h = bert(x, attention_mask=x.ne(0).long()).last_hidden_state
            z = head(h).squeeze(-1).float().gather(1, pos.clamp_min(0))
        return z.masked_fill(pos < 0, -1e4), pad(3, n, 0)

    if epochs:
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            opt, lr, total_steps=epochs * len(batches(train)), pct_start=0.1
        )
    elapsed = time.time()
    print(tag, d, len(train), len(test), flush=True)
    for epoch in range(epochs):
        bert.train()
        bert.embeddings.eval()
        bert.encoder.layer[:start].eval()
        head.train()
        rng.shuffle(train)
        groups = batches(train)
        rng.shuffle(groups)
        for k, batch in enumerate(groups):
            opt.zero_grad(set_to_none=True)
            z, gold = forward(batch)
            losses = z.logsumexp(1) - z.masked_fill(gold == 0, -1e4).logsumexp(1)
            if sample_weights is not None:
                weights = torch.tensor(
                    sample_weights[batch], device=d, dtype=losses.dtype
                )
                losses = losses * weights
            loss = losses.mean()
            loss.backward()
            nn.utils.clip_grad_norm_(bert.encoder.layer[start:].parameters(), 1)
            opt.step()
            scheduler.step()
            if k % 60 == 0:
                print(
                    epoch,
                    k,
                    len(groups),
                    round(loss.item(), 4),
                    round(time.time() - elapsed),
                    flush=True,
                )
    bert.eval()
    head.eval()
    preds = {}
    scores = np.zeros(n_candidates)
    with torch.inference_mode():
        for batch in batches(test):
            prob = forward(batch)[0].softmax(1).cpu().numpy()
            for i, p in zip(batch, prob):
                _, _, strings, _, ids = data[i]
                scores[ids] = p[1 : 1 + len(ids)]
                sums = defaultdict(float)
                for s, val in zip(strings[1:], p[1:]):
                    sums[s] += val
                top = max(sums, key=sums.get)
                preds[i] = top if sums[top] >= 0.4 else NONE
    if checkpoint is None and tag.endswith("full"):
        Path("runtime_models").mkdir(exist_ok=True)
        torch.save(
            {
                "encoder": bert.encoder.layer[start:].state_dict(),
                "head": head.state_dict(),
                "start": start,
            },
            Path("runtime_models") / f"{tag}.pt",
        )
    return [preds.get(i, NONE) for i in eval_ids], scores


# Запускаем обучение модели диалога и сохраняем её оценки.
def main(tiny):
    tr, v, t = split_data()
    name = "dialogue_tiny" if tiny else "dialogue_base"
    data, n = prepare(tr + v + t, tiny)
    cut = sum(1 for _, _, ms, _ in tr for _ in expanded(ms))
    train, hold = folds(tr)[0]
    epochs = 4 if tiny else 2
    pred, scores = fit(data, train, hold, n, tiny, epochs, name + "_hold")
    check = evaluate([tr[i] for i in hold], pred)
    print(check, flush=True)
    np.save(OUT / f"{name}_hold.npy", scores[:cut])
    pred, scores = fit(
        data,
        list(range(len(tr))),
        list(range(len(tr), len(tr + v + t))),
        n,
        tiny,
        epochs,
        name + "_full",
    )
    np.save(OUT / f"{name}.npy", scores[cut:])
    save(name, v, t, pred, {"holdout": check, "epochs": epochs})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tiny", action="store_true")
    main(parser.parse_args().tiny)
