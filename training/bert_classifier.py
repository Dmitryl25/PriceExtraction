"""Refine plausible candidates with ai-forever/ruBert-base and dialogue context."""

import random
import time

import numpy as np
import torch
from tokenizers import BertWordPieceTokenizer
from transformers import BertModel

from shared import OUT, expanded, features, report_scores, split_data


# Готовим признаки и токены кандидатов для классификатора BERT.
def dataset(rows):
    tok = BertWordPieceTokenizer(
        "bert_base/vocab.txt", lowercase=False, strip_accents=False
    )

    # Кодируем текст с помощью токенизатора.
    def enc(s):
        return tok.encode(s, add_special_tokens=False).ids

    out = []
    for cat, target, ms, _ in rows:
        prefix = (
            [101]
            + enc(
                {
                    "Services": "услуги",
                    "Realty": "недвижимость",
                    "Goods": "товары",
                    "Transport": "авто",
                }[cat]
            )
            + [102]
        )
        for i, a, b, _ in expanded(ms):
            text = ms[i]["text"]

            # Кодируем роль и положение реплики в диалоге.
            def turn(j, ms=ms):
                if not 0 <= j < len(ms):
                    return []
                return enc(
                    ("продавец " if ms[j]["side"] else "покупатель ")
                    + ms[j]["text"][:75]
                )[:11]

            left = prefix + turn(i - 1) + [102] + enc(text[max(0, a - 110) : a])[-17:]
            right = enc(text[b : b + 110])[:17] + [102] + turn(i + 1) + [102]
            out.append(
                (
                    left + [103] + enc(text[a:b])[:9] + [103] + right,
                    len(left),
                    int(text[a:b] == target),
                )
            )
    return out


# Дообучаем классификатор BERT и оцениваем выбранные кандидаты.
def train(samples, fit, test, *, checkpoint=None, save_checkpoint=None):
    torch.manual_seed(132)
    rng = random.Random(132)
    device = (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    bert = BertModel.from_pretrained(
        "bert_base", add_pooling_layer=False, attn_implementation="sdpa"
    )
    bert.embeddings.requires_grad_(False)
    bert.encoder.layer[:6].requires_grad_(False)
    head = torch.nn.Sequential(torch.nn.Dropout(0.15), torch.nn.Linear(768, 2)).to(
        device
    )
    bert.to(device)
    if checkpoint is not None:
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        bert.encoder.layer[6:].load_state_dict(state["encoder"])
        head.load_state_dict(state["head"])
    opt = torch.optim.AdamW(
        [
            {"params": bert.encoder.layer[6:].parameters(), "lr": 3e-5},
            {"params": head.parameters(), "lr": 0.0005},
        ],
        foreach=False,
    )

    # Разбиваем индексы примеров на пакеты.
    def chunks(ids):
        groups = sorted(ids, key=lambda i: len(samples[i][0]) // 8)
        return [groups[i : i + 48] for i in range(0, len(ids), 48)]

    # Получаем оценки BERT и классификатора для пакета.
    def forward(ix):
        w = ((max(len(samples[i][0]) for i in ix) + 7) // 8) * 8
        batch = torch.tensor(
            [samples[i][0] + [0] * (w - len(samples[i][0])) for i in ix], device=device
        )
        pos = torch.tensor([samples[i][1] for i in ix], device=device)
        with torch.autocast(
            device, dtype=torch.bfloat16, enabled=device in ("mps", "cuda")
        ):
            h = bert(batch, attention_mask=batch.ne(0).long()).last_hidden_state
            z = head(h[torch.arange(len(ix), device=device), pos])
        return z.float()

    if checkpoint is None:
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, [3e-5, 0.0005], total_steps=2 * len(chunks(fit)), pct_start=0.1
        )
    start = time.time()
    print(device, len(fit), len(test), flush=True)
    for epoch in range(2 if checkpoint is None else 0):
        rng.shuffle(fit)
        batches = chunks(fit)
        rng.shuffle(batches)
        for k, ix in enumerate(batches):
            opt.zero_grad(set_to_none=True)
            logits = forward(ix)
            loss = torch.nn.functional.cross_entropy(
                logits, torch.tensor([samples[i][2] for i in ix], device=device)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(bert.encoder.layer[6:].parameters(), 1)
            opt.step()
            sched.step()
            if k % 30 == 0:
                print(
                    epoch,
                    k,
                    len(batches),
                    loss.item(),
                    round(time.time() - start),
                    flush=True,
                )
    if save_checkpoint is not None:
        torch.save(
            {"encoder": bert.encoder.layer[6:].state_dict(), "head": head.state_dict()},
            save_checkpoint,
        )
    head.eval()
    bert.eval()
    p = np.zeros(len(samples))
    with torch.inference_mode():
        for ix in chunks(test):
            p[ix] = forward(ix).softmax(-1)[:, 1].cpu().numpy()
    return p


if __name__ == "__main__":
    tr, v, t = split_data()
    oof = np.load(OUT / "classic_oof.npy")
    x = np.column_stack([np.load(OUT / "lr.npy"), np.load(OUT / "cat.npy")])
    data = dataset(tr + v + t)
    assert len(data) == len(oof) + len(x)
    fit = np.where(oof.max(1) > 0.035)[0].tolist()
    test = (np.where(x.max(1) > 0.035)[0] + len(oof)).tolist()
    p = train(data, fit, test)[len(oof) :]
    np.save(OUT / "base.npy", p)
    b = features(v + t, expanded)
    report_scores("bert_classifier", v, t, b, p, 0.45)
    report_scores("bert_blend", v, t, b, 0.5 * p + 0.35 * x[:, 1] + 0.15 * x[:, 0], 0.4)
