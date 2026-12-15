import time
from typing import Dict, List

import torch
from torch.utils.data import DataLoader

from ..config import BenchmarkConfig
from ..data_loader import build_seq_samples
from ..evaluator import evaluate_predictions, save_metrics
from .seq_common import (
    SemanticSeqDataset,
    build_semantic_t5,
    make_semantic_collate,
    predict_semantic_beams,
)


def train_and_eval_tiger(
    dataset: dict,
    item_to_codes: Dict[int, List[int]],
    cfg: BenchmarkConfig,
) -> dict:
    """Train and evaluate TIGER (RQ-VAE Semantic ID + T5 seq2seq CE + Trie beam search)."""
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    model, tokenizer, item_to_token_ids, catalog_trie = build_semantic_t5(cfg, item_to_codes, device)

    train_samples = build_seq_samples(
        dataset,
        split="train",
        max_seq_len=cfg.max_seq_len,
        max_windows_per_user=cfg.max_windows_per_user,
    )
    test_samples = build_seq_samples(dataset, split="test", max_seq_len=cfg.max_seq_len)

    collate_fn = make_semantic_collate(tokenizer)
    train_loader = DataLoader(
        SemanticSeqDataset(train_samples, item_to_codes, item_to_token_ids, tokenizer),
        batch_size=cfg.seq_batch_size,
        shuffle=True,
        collate_fn=collate_fn,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.seq_lr, weight_decay=1e-2)
    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())
    epochs = cfg.effective_epochs(cfg.tiger_epochs)

    t0 = time.perf_counter()
    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for batch in train_loader:
            opt.zero_grad()
            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                out = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                    labels=batch["labels"].to(device),
                )
                loss = out.loss
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total_loss += float(loss.item())
        avg_loss = total_loss / max(1, len(train_loader))
        print(f"[TIGER] Epoch {epoch + 1}/{epochs} - loss: {avg_loss:.4f}")
    train_sec = time.perf_counter() - t0

    predictions, infer_sec = predict_semantic_beams(
        model=model,
        tokenizer=tokenizer,
        catalog_trie=catalog_trie,
        eval_samples=test_samples,
        item_to_codes=item_to_codes,
        item_to_token_ids=item_to_token_ids,
        cfg=cfg,
        device=device,
    )

    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
    metrics = evaluate_predictions(
        model_name="TIGER",
        predictions=predictions,
        dataset=dataset,
        split="test",
        train_time_sec=train_sec,
        infer_time_sec=infer_sec,
        peak_vram_mb=peak_mb,
        extra_meta={
            "backbone": cfg.seq_backbone,
            "epochs": epochs,
            "codebook_levels": cfg.rqvae_levels + 1,
            "loss": "standard_lml_ce",
        },
    )
    save_metrics(metrics, cfg.dataset_output_dir())
    return metrics
