"""Fine-tune a compact RuBERT. Offsets always refer to a single original buyer message."""

import random
import time

import numpy as np
import torch
from tokenizers import Tokenizer
from torch import nn
from transformers import BertModel

from shared import OUT, save, split_data


# Преобразуем диалоги и кандидатов в примеры для нейросети.
def prepare(rows, qa, build_samples):
    tok = Tokenizer.from_file("model/tokenizer.json")

    # Токенизируем текст и ограничиваем длину результата.
    def enc(text):
        return tok.encode(text, add_special_tokens=False)

    samples = []
    for idx, (v, target, ms, _) in enumerate(rows):
        prefix = (
            [2]
            + enc(
                {
                    "Goods": "товар",
                    "Transport": "авто",
                    "Realty": "недвижимость",
                    "Services": "услуги",
                }[v]
                + (" максимальная цена покупателя?" if qa else "")
            ).ids
            + [3]
        )

        # Кодируем соседние реплики и роли участников.
        def context(i, ms=ms):
            return enc(
                " ".join(
                    ("продавец " if m["side"] else "покупатель ") + m["text"][-85:]
                    for m in ms[max(0, i - 2) : i]
                )
            ).ids[-16:]

        samples.extend(build_samples(ms, target, idx, prefix, enc, context))
    return samples


class Reader(nn.Module):
    # Создаём BERT и выходной слой для выбранной задачи.
    def __init__(self, qa):
        super().__init__()
        self.qa = qa
        self.bert = BertModel.from_pretrained("model", add_pooling_layer=False)
        self.bert.embeddings.requires_grad_(False)
        self.head = nn.Sequential(nn.Dropout(0.15), nn.Linear(312, 2))

    # Получаем оценки модели для переданного пакета.
    def forward(self, x):
        h = self.bert(x, attention_mask=(x != 0).long()).last_hidden_state
        if self.qa:
            return self.head(h).masked_fill((x == 0).unsqueeze(-1), -1e4)
        return self.head(h[:, 0])


# Обучаем модель на заданных примерах и оцениваем отложенные.
def train_predict(
    samples,
    train_idx,
    eval_idx,
    qa,
    epochs=2,
    seed=42,
    *,
    checkpoint=None,
    save_checkpoint=None,
):
    torch.manual_seed(seed)
    torch.set_num_threads(6)
    rng = random.Random(seed)
    device = (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    model = Reader(qa).to(device)
    if checkpoint is not None:
        model.load_state_dict(
            torch.load(checkpoint, map_location=device, weights_only=True)
        )
        epochs = 0
    opt = torch.optim.AdamW(
        [
            {"params": model.bert.encoder.parameters(), "lr": 7e-5},
            {"params": model.head.parameters(), "lr": 8e-4},
        ],
        foreach=False,
    )
    size = 64

    # Группируем примеры близкой длины в пакеты.
    def batches(indices):
        order = sorted(indices, key=lambda x: len(samples[x][0]) // 16)
        return [order[k : k + size] for k in range(0, len(order), size)]

    # Дополняем токены пакета и формируем тензоры.
    def make(batch):
        width = ((max(len(samples[j][0]) for j in batch) + 15) // 16) * 16
        return torch.tensor(
            [samples[j][0] + [0] * (width - len(samples[j][0])) for j in batch],
            device=device,
        )

    print(
        "Device", device, "train", len(train_idx), "predict", len(eval_idx), flush=True
    )
    if epochs:
        total = epochs * ((len(train_idx) + size - 1) // size)
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, [7e-5, 8e-4], total_steps=total, pct_start=0.1
        )
    for epoch in range(epochs):
        start = time.time()
        rng.shuffle(train_idx)
        chunks = batches(train_idx)
        rng.shuffle(chunks)
        losses = []
        for step, batch in enumerate(chunks):
            opt.zero_grad(set_to_none=True)
            out = model(make(batch))
            y = torch.tensor([samples[j][1] for j in batch], device=device)
            loss = nn.functional.cross_entropy(out, y if qa else y[:, 0])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            losses.append(loss.detach())
            if step % 100 == 0 or step == len(chunks) - 1:
                print(
                    epoch,
                    step,
                    round(torch.stack(losses).mean().item(), 4),
                    round(time.time() - start, 1),
                    flush=True,
                )
    if save_checkpoint is not None:
        torch.save(model.state_dict(), save_checkpoint)
    model.eval()
    preds = {}
    with torch.inference_mode():
        for batch in batches(eval_idx):
            logits = model(make(batch)).cpu().numpy()
            for j, z in zip(batch, logits):
                _, _, idx, raw, meta = samples[j]
                if qa:
                    offset, offs = meta
                    z = z[offset : offset + len(offs)] - z[0]
                    if not len(z):
                        continue
                    mat = z[:, 0, None] + z[None, :, 1]
                    ii, jj = np.indices(mat.shape)
                    mat[(jj < ii) | (jj - ii >= 12)] = -np.inf
                    a, b = np.unravel_index(mat.argmax(), mat.shape)
                    raw = raw[offs[a][0] : offs[b][1]].strip()
                    score = mat[a, b]
                else:
                    score = z[1] - z[0]
                if raw:
                    preds[idx, raw] = max(preds.get((idx, raw), -100.0), float(score))
    return preds


# Обучаем модель, оцениваем val и test и сохраняем прогнозы.
def run(qa, build_samples):
    tr, v, t = split_data()
    samples = prepare(tr + v + t, qa, build_samples)
    fit = [j for j, s in enumerate(samples) if s[2] < len(tr)]
    test = [j for j, s in enumerate(samples) if s[2] >= len(tr)]
    scores = train_predict(samples, fit, test, qa)
    name = "question_answering" if qa else "cross_encoder"
    import json

    (OUT / f"{name}_scores.json").write_text(
        json.dumps(
            [[i - len(tr), s, p] for (i, s), p in scores.items()], ensure_ascii=False
        )
    )
    best = [(0.0, "NONE")] * (len(v) + len(t))
    for (i, s), p in scores.items():
        best[i - len(tr)] = max(best[i - len(tr)], (p, s))
    save(name, v, t, [s for p, s in best], {"epochs": 2, "threshold_logit": 0})
