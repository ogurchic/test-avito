"""Обучение RuBERT на репликах с отмеченной суммой."""
import math
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

MODEL = Path(__file__).resolve().parent / ".models" / "rubert-tiny2"
BATCH = 64
EPOCHS = 4


def encode(tokenizer, rows, device):
    texts = [
        f"{r.vertical} [SEP] {r.focus} [SEP] до: {r.prev} [SEP] ответ: {r.reply} [SEP] {r.neighbors}"
        for r in rows.itertuples()
    ]
    tokenized = tokenizer(texts, padding="max_length", max_length=96, truncation=True, return_tensors="pt")
    return tokenized.input_ids.to(device), tokenized.attention_mask.to(device)


def neural_scores(train, sample, seed=41):
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    source = MODEL if MODEL.exists() else "cointegrated/rubert-tiny2"
    revision = "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae"
    tokenizer = AutoTokenizer.from_pretrained(source, revision=revision)
    model = AutoModelForSequenceClassification.from_pretrained(
        source, revision=revision, use_safetensors=True
    ).to(device)
    model.bert.embeddings.word_embeddings.requires_grad_(False)
    inputs, masks = encode(tokenizer, train, device)
    labels = torch.tensor(train.label.to_numpy(), device=device, dtype=torch.long)
    val_ids, val_masks = encode(tokenizer, sample, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-5, fused=device == "cuda")
    steps = math.ceil(len(train) / BATCH) * EPOCHS
    schedule = get_linear_schedule_with_warmup(optimizer, steps // 12, steps)
    print("Training on", device, len(train), flush=True)
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    scores = []
    for epoch in range(EPOCHS):
        model.train()
        for idx in torch.randperm(len(train), device=device).split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=use_bf16):
                loss = model(inputs[idx], attention_mask=masks[idx], labels=labels[idx]).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
        print(f"Epoch {epoch + 1}/{EPOCHS}", flush=True)
        # Пропускаем первую эпоху и усредняем три последующие оценки.
        if epoch == 0:
            continue
        model.eval()
        with torch.no_grad():
            logits = [model(ids, attention_mask=mask).logits
                      for ids, mask in zip(val_ids.split(BATCH), val_masks.split(BATCH))]
        scores.append(torch.cat(logits).softmax(dim=1)[:, 1].cpu().numpy())
    return np.mean(scores, axis=0)
