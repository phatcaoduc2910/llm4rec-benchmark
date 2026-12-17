import gc
import math
import time
from typing import Dict, List, Tuple

import torch
from torch.utils.data import DataLoader

from ..config import BenchmarkConfig
from ..data_loader import build_seq_samples
from ..evaluator import evaluate_predictions, save_metrics
from .seq_common import (
    SemanticSeqDataset,
    build_semantic_t5,
    build_trie_mask_tensors,
    dataloader_kwargs,
    effective_sem_batch_sizes,
    effective_seq_lr,
    make_amp_helpers,
    make_cosine_warmup_scheduler,
    make_semantic_collate,
    predict_semantic_beams,
    unwrap_model,
    wrap_multi_gpu,
)


def masked_softmax_loss_step(
    logits: torch.Tensor,
    target_items: torch.Tensor,
    sem_ids_tensor: torch.Tensor,
    item_valid_masks: torch.Tensor,
    item_target_local: torch.Tensor,
    item_step_active: torch.Tensor,
    taus: List[float],
    code_len: int,
) -> Tuple[torch.Tensor, List[float]]:
    """Vectorized GPU MSL over valid catalog prefixes only, returning loss and mean probs per level."""
    sem_logits = logits[:, :code_len, :].index_select(dim=-1, index=sem_ids_tensor)
    steps = sem_logits.shape[1]
    device = logits.device

    mask = item_valid_masks[target_items]
    target_local = item_target_local[target_items]
    active = item_step_active[target_items].float()

    tau_vec = torch.tensor(taus[:steps], dtype=sem_logits.dtype, device=device).view(1, steps, 1)
    scaled = (sem_logits / tau_vec).masked_fill(~mask, -1e9)
    log_probs = torch.log_softmax(scaled, dim=-1)

    gathered = log_probs.gather(dim=-1, index=target_local.unsqueeze(-1)).squeeze(-1)
    loss = -(gathered * active).sum() / active.sum().clamp_min(1.0)

    with torch.no_grad():
        probs = gathered.exp() * active
        counts = active.sum(dim=0).clamp_min(1.0)
        level_probs = (probs.sum(dim=0) / counts).tolist()
    return loss, level_probs


@torch.no_grad()
def _eval_msl_val_loss(
    model,
    val_loader: DataLoader,
    sem_ids_tensor: torch.Tensor,
    item_valid_masks: torch.Tensor,
    item_target_local: torch.Tensor,
    item_step_active: torch.Tensor,
    code_len: int,
    device: torch.device,
) -> float:
    """Validation Masked Softmax Loss at tau=1.0 (matches inference temperature)."""
    base = unwrap_model(model)
    was_training = base.training
    base.eval()
    unit_taus = [1.0] * code_len
    total = 0.0
    n_b = 0
    for batch in val_loader:
        out = base(
            input_ids=batch["input_ids"].to(device, non_blocking=True),
            attention_mask=batch["attention_mask"].to(device, non_blocking=True),
            labels=batch["labels"].to(device, non_blocking=True),
            use_cache=False,
            return_dict=False,
        )
        loss, _ = masked_softmax_loss_step(
            logits=out[1].float(),
            target_items=batch["target_item"].to(device, non_blocking=True),
            sem_ids_tensor=sem_ids_tensor,
            item_valid_masks=item_valid_masks,
            item_target_local=item_target_local,
            item_step_active=item_step_active,
            taus=unit_taus,
            code_len=code_len,
        )
        total += float(loss.item())
        n_b += 1
    if was_training:
        base.train()
    return total / max(1, n_b)


def update_ats_temperatures(
    taus: List[float],
    level_probs: List[float],
    avg_branching: List[float],
    cfg: BenchmarkConfig,
) -> List[float]:
    """Adaptive Temperature Strategy (ATS) updated per epoch on non-trivial branching levels."""
    updated: List[float] = []
    for tau, p_val, branch in zip(taus, level_probs, avg_branching):
        if p_val <= 0.0 or branch <= 1.2:
            updated.append(1.0)
            continue
        delta = p_val - cfg.msl_target_prob
        next_tau = tau * math.exp(cfg.msl_ats_lr * delta)
        next_tau = max(cfg.msl_tau_min, min(cfg.msl_tau_max, next_tau))
        updated.append(next_tau)
    return updated


def train_and_eval_msl(
    dataset: dict,
    item_to_codes: Dict[int, List[int]],
    cfg: BenchmarkConfig,
) -> dict:
    """Train and evaluate MSL (Masked Softmax Loss + Adaptive Temperature Strategy on Compact T5)."""
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    model, tokenizer, item_to_token_ids, catalog_trie = build_semantic_t5(cfg, item_to_codes, device)
    dp_model = wrap_multi_gpu(model, device)
    code_len = len(next(iter(item_to_token_ids.values())))
    num_items = int(dataset["num_items"])

    sem_token_ids = sorted(
        {tid for seq in item_to_token_ids.values() for tid in seq} | {tokenizer.eos_token_id}
    )
    sem_ids_tensor = torch.tensor(sem_token_ids, dtype=torch.long, device=device)
    item_valid_masks, item_target_local, item_step_active, avg_branching = build_trie_mask_tensors(
        trie=catalog_trie,
        item_to_token_ids=item_to_token_ids,
        num_items=num_items,
        sem_token_ids=sem_token_ids,
        code_len=code_len,
        device=device,
    )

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

    epochs = cfg.effective_epochs(cfg.msl_epochs)
    lr = effective_seq_lr(cfg.sem_lr, train_bs, cfg.sem_batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = make_cosine_warmup_scheduler(opt, total_steps=epochs * max(1, len(train_loader)))
    scaler, autocast_fn = make_amp_helpers(device)
    taus = [cfg.msl_init_tau for _ in range(code_len)]

    best_val = float("inf")
    best_state = None
    best_epoch = 0
    bad_checks = 0
    val_every = 1 if cfg.smoke_test else max(1, cfg.sem_val_every)

    t0 = time.perf_counter()
    dp_model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        prob_accum = [0.0] * code_len
        n_steps = 0
        for batch in train_loader:
            opt.zero_grad(set_to_none=True)
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            target_items = batch["target_item"].to(device, non_blocking=True)

            with autocast_fn():
                out = dp_model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                    use_cache=False,
                    return_dict=False,
                )
                loss, level_probs = masked_softmax_loss_step(
                    logits=out[1].float(),
                    target_items=target_items,
                    sem_ids_tensor=sem_ids_tensor,
                    item_valid_masks=item_valid_masks,
                    item_target_local=item_target_local,
                    item_step_active=item_step_active,
                    taus=taus,
                    code_len=code_len,
                )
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
            for t_i, p_val in enumerate(level_probs):
                prob_accum[t_i] += p_val
            n_steps += 1

        mean_probs = [p / max(1, n_steps) for p in prob_accum]
        taus = update_ats_temperatures(taus, mean_probs, avg_branching, cfg)
        avg_loss = total_loss / max(1, n_steps)
        tau_str = ", ".join(f"{t:.2f}" for t in taus)
        ep = epoch + 1
        if ep % val_every == 0 or ep == epochs:
            val_loss = _eval_msl_val_loss(
                model, val_loader, sem_ids_tensor, item_valid_masks, item_target_local, item_step_active, code_len, device
            )
            marker = ""
            if val_loss < best_val - 1e-4:
                best_val = val_loss
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                bad_checks = 0
                marker = " *"
            else:
                bad_checks += 1
            print(f"[MSL] Epoch {ep}/{epochs} - train: {avg_loss:.4f} - val_msl: {val_loss:.4f} - taus: [{tau_str}]{marker}")
            if not cfg.smoke_test and bad_checks >= cfg.sem_patience:
                print(f"[MSL] Early stopping at epoch {ep} (best epoch {best_epoch}, val_msl={best_val:.4f})")
                break
        elif ep == 1 or ep % 10 == 0:
            print(f"[MSL] Epoch {ep}/{epochs} - train: {avg_loss:.4f} - taus: [{tau_str}]")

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
        model_name="MSL",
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
            "best_val_msl": round(best_val, 4),
            "final_ats_taus": [round(t, 4) for t in taus],
            "target_prob_eta": cfg.msl_target_prob,
        },
    )
    save_metrics(metrics, cfg.dataset_output_dir())
    return metrics
