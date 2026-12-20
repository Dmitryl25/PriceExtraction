"""Joint extractive QA over buyer spans and a no-answer option."""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from tokenizers import BertWordPieceTokenizer, Tokenizer
from torch import nn
from transformers import BertModel

from shared import NONE, OUT, VERTICALS, evaluate, expanded, folds, save, split_data

LIMIT = 136
MAX_SPAN = 12


# Готовим диалоги и целевые границы цены для обучения.
def prepare(rows, tiny):
    tokenizer = (
        Tokenizer.from_file("model/tokenizer.json")
        if tiny
        else BertWordPieceTokenizer(
            "bert_base/vocab.txt", lowercase=False, strip_accents=False
        )
    )
    cls, sep = (tokenizer.token_to_id(t) for t in ("[CLS]", "[SEP]"))

    # Кодируем сообщение и сохраняем смещения токенов.
    def encode(s):
        return tokenizer.encode(s, add_special_tokens=False)

    roles = [encode(word).ids for word in ("покупатель", "продавец")]
    verticals = dict(
        zip(VERTICALS, ("товары", "авто", "недвижимость", "услуги"), strict=True)
    )
    data = {}
    for i, (vertical, target, messages, _) in enumerate(rows):
        focus = {}
        for j, a, b, _ in expanded(messages):
            focus.setdefault(j, []).append((a, b))
        if not focus:
            continue
        tokens = [cls, *encode(verticals[vertical]).ids, sep]
        offsets = [None] * len(tokens)
        priority = [0] * len(tokens)
        for j, message in enumerate(messages):
            if all(k not in focus for k in (j - 1, j, j + 1)):
                continue
            text = message["text"]
            packet = encode(text)
            tokens.extend(roles[int(message["side"])])
            offsets.extend([None] * len(roles[int(message["side"])]))
            priority.extend([45] * len(roles[int(message["side"])]))
            if message["side"]:
                local = list(range(min(20, len(packet.ids))))
            else:
                local = range(len(packet.ids))
            for k in local:
                a, b = packet.offsets[k]
                tokens.append(packet.ids[k])
                offsets.append((j, k, a, b) if j in focus else None)
                priority.append(
                    min(
                        (max(lo - b, a - hi, 0) for lo, hi in focus.get(j, [])),
                        default=40,
                    )
                )
            tokens.append(sep)
            offsets.append(None)
            priority.append(44)
        if len(tokens) > LIMIT:
            keep = sorted(sorted(range(len(tokens)), key=priority.__getitem__)[:LIMIT])
            tokens = [tokens[k] for k in keep]
            offsets = [offsets[k] for k in keep]
        valid = [(0, 0)]
        gold = [(0, 0)] if target == NONE else []
        for a, record in enumerate(offsets):
            if record is None:
                continue
            j, pos, start, _ = record
            text = messages[j]["text"]
            for d, end_record in enumerate(offsets[a : a + MAX_SPAN]):
                if end_record is None or end_record[:2] != (j, pos + d):
                    break
                end = end_record[3]
                if not any(start <= hi and end >= lo for lo, hi in focus[j]):
                    continue
                valid.append((a, d))
                if target and text[start:end] == target:
                    gold.append((a, d))
        data[i] = tokens, offsets, valid, gold
    return data


# Обучаем модель границ и оцениваем варианты ответов.
def fit(
    rows,
    data,
    train_ids,
    test_ids,
    tiny,
    epochs,
    checkpoint=None,
    *,
    load_checkpoint=None,
):
    torch.manual_seed(1617)
    torch.set_num_threads(6)
    rng = random.Random(1617)
    device = (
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
    bert.to(device)
    head = nn.Linear(bert.config.hidden_size, 2).to(device)
    lengths = nn.Parameter(torch.zeros(MAX_SPAN, device=device))
    if load_checkpoint is not None:
        state = torch.load(load_checkpoint, map_location=device, weights_only=True)
        bert.encoder.layer[start:].load_state_dict(state["encoder"])
        head.load_state_dict(state["head"])
        lengths.data.copy_(state["lengths"])
        epochs = 0
    lr = [9e-5 if tiny else 4e-5, 0.0007]
    optimizer = torch.optim.AdamW(
        [
            {"params": bert.encoder.layer[start:].parameters()},
            {"params": [*head.parameters(), lengths]},
        ],
        foreach=False,
    )

    # Формируем пакеты примеров близкой длины.
    def batches(ids):
        order = sorted(ids, key=lambda i: len(data[i][0]) // 8)
        return [order[k : k + 48] for k in range(0, len(order), 48)]

    # Вычисляем оценки начала и конца ответа для пакета.
    def forward(batch, training):
        width = 8 * ((max(len(data[i][0]) for i in batch) + 7) // 8)
        x = np.zeros((len(batch), width), dtype=np.int64)
        valid = np.zeros((len(batch), width, MAX_SPAN), dtype=bool)
        gold = np.zeros_like(valid) if training else None
        for k, i in enumerate(batch):
            tokens, _, allowed, correct = data[i]
            x[k, : len(tokens)] = tokens
            a, d = zip(*allowed)
            valid[k, a, d] = True
            if training:
                a, d = zip(*correct)
                gold[k, a, d] = True
        x = torch.from_numpy(x).to(device)
        with torch.autocast(
            device, dtype=torch.bfloat16, enabled=not tiny and device in ("mps", "cuda")
        ):
            output = head(
                bert(x, attention_mask=x.ne(0).long()).last_hidden_state
            ).float()
        positions = torch.arange(width, device=device)[:, None] + torch.arange(
            MAX_SPAN, device=device
        )
        scores = (
            output[:, :, :1] + output[:, positions.clamp_max(width - 1), 1] + lengths
        )
        scores = scores.masked_fill(~torch.from_numpy(valid).to(device), -1e4).flatten(
            1
        )
        if not training:
            return scores
        return scores, torch.from_numpy(gold).to(device).flatten(1)

    train = [i for i in train_ids if i in data and data[i][3]]
    test = [i for i in test_ids if i in data]
    if epochs:
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, lr, total_steps=epochs * len(batches(train)), pct_start=0.1
        )
    started = time.monotonic()
    print(device, len(train), len(test), flush=True)
    bert.train()
    bert.embeddings.eval()
    bert.encoder.layer[:start].eval()
    for epoch in range(epochs):
        rng.shuffle(train)
        groups = batches(train)
        rng.shuffle(groups)
        for step, batch in enumerate(groups):
            optimizer.zero_grad(set_to_none=True)
            scores, mask = forward(batch, True)
            loss = (
                scores.logsumexp(1) - scores.masked_fill(~mask, -1e4).logsumexp(1)
            ).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(bert.encoder.layer[start:].parameters(), 1)
            optimizer.step()
            scheduler.step()
            if step % 80 == 0:
                print(
                    epoch,
                    step,
                    len(groups),
                    round(loss.item(), 3),
                    round(time.monotonic() - started),
                    flush=True,
                )
    if checkpoint:
        torch.save(
            {
                "encoder": bert.encoder.layer[start:].state_dict(),
                "head": head.state_dict(),
                "lengths": lengths.detach(),
            },
            checkpoint,
        )
    bert.eval()
    out = {}
    with torch.inference_mode():
        for batch in batches(test):
            prob = forward(batch, False).softmax(1)
            values, keys = prob.topk(16, dim=1)
            for i, probs, indices in zip(
                batch, values.cpu().tolist(), keys.cpu().tolist(), strict=True
            ):
                offsets = data[i][1]
                dist = {}
                for p, k in zip(probs, indices, strict=True):
                    if p < 1e-8:
                        break
                    a, d = divmod(k, MAX_SPAN)
                    if a == 0:
                        s = NONE
                    else:
                        j, _, start, _ = offsets[a]
                        end = offsets[a + d][3]
                        s = rows[i][2][j]["text"][start:end]
                    dist[s] = dist.get(s, 0) + p
                out[i] = dist
    return out


# Выбираем лучший фрагмент ответа по оценкам модели.
def predict(scores, ids):
    result = []
    for i in ids:
        options = scores.get(i, {})
        best = max(options, key=options.get, default=NONE)
        result.append(best if options.get(best, 0) >= 0.4 else NONE)
    return result


# Обучаем модель границ и сохраняем оценки и веса.
def main(tiny):
    tr, val, test = split_data()
    rows = tr + val + test
    name = "span_tiny" if tiny else "span_base"
    data = prepare(rows, tiny)
    fit_ids, hold = folds(tr)[0]
    epochs = 4 if tiny else 3
    held = fit(rows, data, fit_ids, hold, tiny, epochs)
    check = evaluate([tr[i] for i in hold], predict(held, hold))
    print("holdout", check["macro"], flush=True)
    (OUT / f"{name}_hold.json").write_text(
        json.dumps({int(i): v for i, v in held.items()}, ensure_ascii=False)
    )
    prediction_ids = range(len(tr), len(rows))
    Path("runtime_models").mkdir(exist_ok=True)
    scores = fit(
        rows,
        data,
        range(len(tr)),
        prediction_ids,
        tiny,
        epochs,
        Path("runtime_models") / f"{name}.pt",
    )
    (OUT / f"{name}_scores.json").write_text(
        json.dumps({i - len(tr): v for i, v in scores.items()}, ensure_ascii=False)
    )
    save(name, val, test, predict(scores, prediction_ids), {"holdout": check})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tiny", action="store_true")
    main(parser.parse_args().tiny)
