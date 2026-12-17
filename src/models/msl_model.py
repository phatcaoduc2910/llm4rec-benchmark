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


def compute_official_ats_tau(
    sem_logits: torch.Tensor,
    mask: torch.Tensor,
    target_local: torch.Tensor,
    prev_tau: float,
    first_valid_num: int,
    cfg: BenchmarkConfig,
) -> float:
    """Closed-form ATS temperature from Wang et al. (SIGIR 2025, arXiv:2504.04178)."""
    with torch.no_grad():
        step0_logits = sem_logits[:, 0, :]
        step0_mask = mask[:, 0, :]
        step0_tgt = target_local[:, 0]
        pos_logits = step0_logits.gather(dim=-1, index=step0_tgt.unsqueeze(-1)).squeeze(-1)
        neg_logits = step0_logits[step0_mask]
        if pos_logits.numel() < 2 or neg_logits.numel() < 2:
            return prev_tau

        diff_mu = float(pos_logits.mean().item() - neg_logits.mean().item())
        neg_var = float(neg_logits.var().item())
        c_val = math.log(max(2.0, first_valid_num * cfg.msl_ats_eta))
        disc = max(0.0, diff_mu * diff_mu - 2.0 * c_val * neg_var)
        raw_tau = (diff_mu + math.sqrt(disc)) / max(1e-6, 2.0 * c_val)
        clamped = max(cfg.msl_tau_min, min(cfg.msl_tau_max, raw_tau))
        return prev_tau * (1.0 - cfg.msl_ats_alpha) + clamped * cfg.msl_ats_alpha


def masked_softmax_loss_step(
    logits: torch.Tensor,
    target_items: torch.Tensor,
    sem_ids_tensor: torch.Tensor,
    item_valid_masks: torch.Tensor,
    item_target_local: torch.Tensor,
    item_step_active: torch.Tensor,
    tau: float,
    code_len: int,
    exclude_single_child: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized GPU MSL masking invalid tokens before log_softmax (SIGIR 2025)."""
    sem_logits = logits[:, :code_len, :].index_select(dim=-1, index=sem_ids_tensor)
    mask = item_valid_masks[target_items]
    target_local = item_target_local[target_items]
    active = item_step_active[target_items]
    if exclude_single_child:
        active = active & (mask.sum(dim=-1) > 1)
    active_f = active.float()

    scaled = (sem_logits / tau).masked_fill(~mask, float("-inf"))
    log_probs = torch.log_softmax(scaled, dim=-1)
    gathered = log_probs.gather(dim=-1, index=target_local.unsqueeze(-1)).squeeze(-1)
    # Multiply by tau per official MSL (arXiv:2504.04178) to preserve gradient scale when tau > 1
    loss = tau * (-(gathered * active_f).sum() / active_f.sum().clamp_min(1.0))
    return loss, sem_logits, mask, target_local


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
    """Validation Masked Softmax NLL at tau=1.0 over all semantic code positions."""
    base = unwrap_model(model)
    was_training = base.training
    base.eval()
    total_nll = 0.0
    total_steps = 0.0
    for batch in val_loader:
        out = base(
            input_ids=batch["input_ids"].to(device, non_blocking=True),
            attention_mask=batch["attention_mask"].to(device, non_blocking=True),
            labels=batch["labels"].to(device, non_blocking=True),
            use_cache=False,
            return_dict=False,
        )
        sem_logits = out[1][:, :code_len, :].float().index_select(dim=-1, index=sem_ids_tensor)
        target_items = batch["target_item"].to(device, non_blocking=True)
        mask = item_valid_masks[target_items]
        target_local = item_target_local[target_items]
        active_f = item_step_active[target_items].float()
        log_probs = torch.log_softmax(sem_logits.masked_fill(~mask, float("-inf")), dim=-1)
        gathered = log_probs.gather(dim=-1, index=target_local.unsqueeze(-1)).squeeze(-1)
        total_nll += float((-(gathered * active_f).sum()).item())
        total_steps += float(active_f.sum().item())
    if was_training:
        base.train()
    return total_nll / max(1.0, total_steps)


def train_and_eval_msl(
    dataset: dict,
    item_to_codes: Dict[int, List[int]],
    cfg: BenchmarkConfig,
) -> dict:
    """Train and evaluate MSL (Masked Softmax Loss + Customized CBS on Compact T5, SIGIR 2025)."""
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
    item_valid_masks, item_target_local, item_step_active, _ = build_trie_mask_tensors(
        trie=catalog_trie,
        item_to_token_ids=item_to_token_ids,
        num_items=num_items,
        sem_token_ids=sem_token_ids,
        code_len=code_len,
        device=device,
    )
    first_valid_num = len(catalog_trie.allowed_next(()))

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
    tau = cfg.msl_tau_min if cfg.msl_use_ats else cfg.msl_init_tau

    best_val = float("inf")
    best_state = None
    best_epoch = 0
    bad_checks = 0
    val_every = 1 if cfg.smoke_test else max(1, cfg.sem_val_every)

    t0 = time.perf_counter()
    dp_model.train()
    for epoch in range(epochs):
        total_loss = 0.0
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
                loss, sem_logits, mask, target_local = masked_softmax_loss_step(
                    logits=out[1].float(),
                    target_items=target_items,
                    sem_ids_tensor=sem_ids_tensor,
                    item_valid_masks=item_valid_masks,
                    item_target_local=item_target_local,
                    item_step_active=item_step_active,
                    tau=tau,
                    code_len=code_len,
                    exclude_single_child=True,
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
            n_steps += 1

            if cfg.msl_use_ats and epoch >= 1:
                tau = compute_official_ats_tau(
                    sem_logits, mask, target_local, tau, first_valid_num, cfg
                )

        avg_loss = total_loss / max(1, n_steps)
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
            print(f"[MSL] Epoch {ep}/{epochs} - train: {avg_loss:.4f} - val_msl: {val_loss:.4f} - tau: {tau:.2f}{marker}")
            if not cfg.smoke_test and bad_checks >= cfg.sem_patience:
                print(f"[MSL] Early stopping at epoch {ep} (best epoch {best_epoch}, val_msl={best_val:.4f})")
                break
        elif ep == 1 or ep % 10 == 0:
            print(f"[MSL] Epoch {ep}/{epochs} - train: {avg_loss:.4f} - tau: {tau:.2f}")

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
            "msl_use_ats": cfg.msl_use_ats,
            "final_tau": round(tau, 4),
            "customized_cbs": True,
        },
    )
    save_metrics(metrics, cfg.dataset_output_dir())
    return metrics
