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
    effective_sem_batch_sizes,
    effective_seq_lr,
    eval_semantic_val_loss,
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
    """Train and evaluate TIGER (RQ-VAE Semantic ID + Compact T5 seq2seq CE + Trie beam search)."""
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    model, tokenizer, item_to_token_ids, catalog_trie = build_semantic_t5(cfg, item_to_codes, device)
    dp_model = wrap_multi_gpu(model, device)
    code_len = len(next(iter(item_to_token_ids.values())))

    train_samples = build_seq_samples(
        dataset,
        split="train",
        max_seq_len=cfg.max_seq_len,
        max_windows_per_user=cfg.max_windows_per_user,
    )
    val_samples = build_seq_samples(dataset, split="val", max_seq_len=cfg.max_seq_len)
    test_samples = build_seq_samples(dataset, split="test", max_seq_len=cfg.max_seq_len)

    collate_fn = make_semantic_collate(tokenizer)
    train_bs, _ = effective_sem_batch_sizes(cfg, device)
    dl_kw = dataloader_kwargs(device)
    train_loader = DataLoader(
        SemanticSeqDataset(train_samples, item_to_codes, item_to_token_ids, tokenizer),
        batch_size=train_bs,
        shuffle=True,
        drop_last=len(train_samples) >= train_bs,
        collate_fn=collate_fn,
        **dl_kw,
    )
    val_loader = DataLoader(
        SemanticSeqDataset(val_samples, item_to_codes, item_to_token_ids, tokenizer),
        batch_size=512,
        shuffle=False,
        collate_fn=collate_fn,
        **dl_kw,
    )

    epochs = cfg.effective_epochs(cfg.tiger_epochs)
    lr = effective_seq_lr(cfg.sem_lr, train_bs, cfg.sem_batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = make_cosine_warmup_scheduler(opt, total_steps=epochs * max(1, len(train_loader)))
    scaler, autocast_fn = make_amp_helpers(device)

    best_val = float("inf")
    best_state = None
    best_epoch = 0
    bad_checks = 0
    val_every = 1 if cfg.smoke_test else max(1, cfg.sem_val_every)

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
        ep = epoch + 1
        if ep % val_every == 0 or ep == epochs:
            val_loss = eval_semantic_val_loss(model, val_loader, device, code_len)
            marker = ""
            if val_loss < best_val - 1e-4:
                best_val = val_loss
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                bad_checks = 0
                marker = " *"
            else:
                bad_checks += 1
            print(f"[TIGER] Epoch {ep}/{epochs} - train: {avg_loss:.4f} - val_nll: {val_loss:.4f}{marker}")
            if not cfg.smoke_test and bad_checks >= cfg.sem_patience:
                print(f"[TIGER] Early stopping at epoch {ep} (best epoch {best_epoch}, val_nll={best_val:.4f})")
                break
        elif ep == 1 or ep % 10 == 0:
            print(f"[TIGER] Epoch {ep}/{epochs} - train: {avg_loss:.4f}")

    train_sec = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
        del best_state
    del opt, sched, train_loader, val_loader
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
            "backbone": f"compact-t5-{cfg.sem_num_layers}x{cfg.sem_d_model}",
            "epochs_ran": ep,
            "best_epoch": best_epoch,
            "best_val_nll": round(best_val, 4),
            "codebook_levels": cfg.rqvae_levels + 1,
            "loss": "standard_lml_ce",
        },
    )
    save_metrics(metrics, cfg.dataset_output_dir())
    return metrics
