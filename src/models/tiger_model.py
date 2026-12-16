import gc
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
    dataloader_kwargs,
    effective_seq_batch_sizes,
    effective_seq_lr,
    make_amp_helpers,
    make_cosine_warmup_scheduler,
    make_semantic_collate,
    predict_semantic_beams,
    wrap_multi_gpu,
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
    dp_model = wrap_multi_gpu(model, device)

    train_samples = build_seq_samples(
        dataset,
        split="train",
        max_seq_len=cfg.max_seq_len,
        max_windows_per_user=cfg.max_windows_per_user,
    )
    test_samples = build_seq_samples(dataset, split="test", max_seq_len=cfg.max_seq_len)

    collate_fn = make_semantic_collate(tokenizer)
    train_bs, _ = effective_seq_batch_sizes(cfg, device)
    train_loader = DataLoader(
        SemanticSeqDataset(train_samples, item_to_codes, item_to_token_ids, tokenizer),
        batch_size=train_bs,
        shuffle=True,
        drop_last=len(train_samples) >= train_bs,
        collate_fn=collate_fn,
        **dataloader_kwargs(device),
    )

    epochs = cfg.effective_epochs(cfg.tiger_epochs)
    lr = effective_seq_lr(cfg.seq_lr, train_bs, cfg.seq_batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = make_cosine_warmup_scheduler(opt, total_steps=epochs * max(1, len(train_loader)))
    scaler, autocast_fn = make_amp_helpers(device)

    t0 = time.perf_counter()
    dp_model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for batch in train_loader:
            opt.zero_grad(set_to_none=True)
            with autocast_fn():
                out = dp_model(
                    input_ids=batch["input_ids"].to(device, non_blocking=True),
                    attention_mask=batch["attention_mask"].to(device, non_blocking=True),
                    labels=batch["labels"].to(device, non_blocking=True),
                    use_cache=False,
                    return_dict=False,
                )
                loss = out[0].mean()
            if not torch.isfinite(loss):
                sched.step()
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            total_loss += float(loss.item())
        avg_loss = total_loss / max(1, len(train_loader))
        print(f"[TIGER] Epoch {epoch + 1}/{epochs} - loss: {avg_loss:.4f}")
    train_sec = time.perf_counter() - t0
    del opt, sched, train_loader
    gc.collect()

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
