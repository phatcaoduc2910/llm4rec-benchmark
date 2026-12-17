import gc
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ..config import BenchmarkConfig
from ..data_loader import build_seq_samples
from ..evaluator import evaluate_predictions, save_metrics
from ..rqvae import PrefixTrie
from .seq_common import (
    SemanticSeqDataset,
    build_semantic_t5,
    build_trie_mask_tensors,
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


class CFlowerWrapper(nn.Module):
    """Wraps Compact T5 policy backbone with a learned state log-flow head log F_theta(s_t)."""

    def __init__(self, base_model):
        super().__init__()
        self.base_model = base_model
        d_model = base_model.config.d_model
        self.log_flow_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, labels: torch.Tensor):
        out = self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
        dec_hidden = out.decoder_hidden_states[-1]
        log_flows = self.log_flow_head(dec_hidden).squeeze(-1)
        return out.logits, log_flows


def _build_train_dag_trie(
    train_samples: List[Tuple[int, List[int], int]],
    item_to_token_ids: Dict[int, List[int]],
    eos_token_id: int,
) -> PrefixTrie:
    """Construct the dataset-induced token-prefix DAG strictly from observed training targets."""
    observed_items = {target for _, _, target in train_samples}
    obs_map = {iid: item_to_token_ids[iid] for iid in observed_items if iid in item_to_token_ids}
    return PrefixTrie.from_item_token_seqs(obs_map, eos_token_id=eos_token_id)


def _compute_log_rewards(
    item_pop: List[int],
    num_items: int,
    gamma: float,
    pos_reward: float,
) -> torch.Tensor:
    """Popularity-debiased positive terminal log-reward: pos_reward - gamma * centered_log_pop."""
    pops = torch.tensor(item_pop[: num_items + 1], dtype=torch.float32)
    raw = -gamma * torch.log(pops + 1.0)
    mean_val = raw[1:].mean()
    raw[1:] = pos_reward + (raw[1:] - mean_val)
    raw[0] = 0.0
    return raw


def conservative_subtb_loss(
    logits: torch.Tensor,
    log_flows: torch.Tensor,
    labels: torch.Tensor,
    target_items: torch.Tensor,
    log_rewards: torch.Tensor,
    sem_ids_tensor: torch.Tensor,
    dag_valid_masks: torch.Tensor,
    dag_target_local: torch.Tensor,
    dag_step_active: torch.Tensor,
    code_len: int,
    alpha_cons: float,
    subtb_lambda: float,
    gfn_weight: float,
    include_sft: bool = True,
) -> Tuple[torch.Tensor, float, float]:
    """SFT-anchored Conservative SubTB objective on the dataset-induced prefix DAG."""
    logits_f = logits[:, :code_len, :].float()
    flows_f = log_flows[:, :code_len].float()
    bsz, steps, _ = logits_f.shape
    device = logits.device

    # Full forward policy log-probabilities for conservative out-of-DAG leakage penalty
    log_pf_all = F.log_softmax(logits_f, dim=-1)
    log_pf_sem = log_pf_all.index_select(dim=-1, index=sem_ids_tensor)
    sup_mask = dag_valid_masks[target_items]
    active = dag_step_active[target_items].float()
    log_sup_mass = torch.logsumexp(log_pf_sem.masked_fill(~sup_mask, -1e9), dim=-1)
    cons_loss = (-log_sup_mass * active).sum() / active.sum().clamp_min(1.0)

    # DAG-supported forward log-probabilities for SubTB flow matching
    sem_logits = logits_f.index_select(dim=-1, index=sem_ids_tensor)
    masked_log_pf = F.log_softmax(sem_logits.masked_fill(~sup_mask, -1e9), dim=-1)
    tgt_local = dag_target_local[target_items]
    step_log_pf = masked_log_pf.gather(dim=-1, index=tgt_local.unsqueeze(-1)).squeeze(-1) * active

    full_flows = torch.cat([flows_f, log_rewards.unsqueeze(-1)], dim=-1)

    subtb_num = torch.tensor(0.0, device=device)
    subtb_den = 0.0
    for i in range(steps):
        cum_log_pf = torch.zeros(bsz, device=device)
        for j in range(i + 1, steps + 1):
            cum_log_pf = cum_log_pf + step_log_pf[:, j - 1]
            residual = full_flows[:, i] + cum_log_pf - full_flows[:, j]
            w = subtb_lambda ** (j - i)
            subtb_num = subtb_num + w * F.huber_loss(residual, torch.zeros_like(residual), delta=5.0)
            subtb_den += w
    subtb_loss = subtb_num / max(1e-6, subtb_den)

    gfn_term = gfn_weight * (subtb_loss + alpha_cons * cons_loss)
    if include_sft:
        # Following Flower (SIGIR 2025) SFT-GFN weighting: keep full-vocab SFT dominant while GFN shapes flow
        sft_loss = F.cross_entropy(
            logits.float().reshape(-1, logits.shape[-1]),
            labels.reshape(-1),
            ignore_index=-100,
        )
        total = sft_loss + gfn_term
    else:
        total = gfn_term
    return total, float(subtb_loss.item()), float(cons_loss.item())


@torch.no_grad()
def _sample_dag_on_policy_targets(
    logits: torch.Tensor,
    sem_ids_tensor: torch.Tensor,
    global_to_local: Dict[int, int],
    train_dag_trie: PrefixTrie,
    code_len: int,
    eos_token_id: int,
    rng: np.random.Generator,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample DAG-constrained on-policy trajectories with a single GPU-to-CPU transfer."""
    bsz = logits.shape[0]
    device = logits.device
    sem_np = (
        logits[:, :code_len, :]
        .index_select(dim=-1, index=sem_ids_tensor)
        .float()
        .cpu()
        .numpy()
    )

    seqs_np = np.full((bsz, code_len + 1), eos_token_id, dtype=np.int64)
    items_np = np.zeros(bsz, dtype=np.int64)

    for b in range(bsz):
        prefix: Tuple[int, ...] = ()
        for t in range(code_len):
            allowed = train_dag_trie.allowed_next(prefix)
            if not allowed:
                break
            if len(allowed) == 1:
                choice = allowed[0]
            else:
                local_idx = [global_to_local[tok] for tok in allowed]
                scores = sem_np[b, t, local_idx]
                scores = scores - np.max(scores)
                probs = np.exp(scores)
                probs /= probs.sum()
                choice = allowed[int(rng.choice(len(allowed), p=probs))]
            seqs_np[b, t] = choice
            prefix = prefix + (choice,)
        iid = train_dag_trie.lookup_item(prefix)
        items_np[b] = iid if iid is not None else 0

    return (
        torch.from_numpy(seqs_np).to(device, non_blocking=True),
        torch.from_numpy(items_np).to(device, non_blocking=True),
    )


def train_and_eval_cflower(
    dataset: dict,
    item_to_codes: Dict[int, List[int]],
    cfg: BenchmarkConfig,
) -> dict:
    """Train and evaluate CFlower (Offline Conservative GFlowNet on Compact T5 + dataset DAG)."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    base_model, tokenizer, item_to_token_ids, catalog_trie = build_semantic_t5(
        cfg, item_to_codes, device
    )
    code_len = len(next(iter(item_to_token_ids.values())))
    num_items = int(dataset["num_items"])
    wrapper = CFlowerWrapper(base_model).to(device)
    dp_wrapper = wrap_multi_gpu(wrapper, device)

    train_samples = build_seq_samples(
        dataset,
        split="train",
        max_seq_len=cfg.max_seq_len,
        max_windows_per_user=cfg.max_windows_per_user,
    )
    val_samples = build_seq_samples(dataset, split="val", max_seq_len=cfg.max_seq_len)
    test_samples = build_seq_samples(dataset, split="test", max_seq_len=cfg.max_seq_len)

    train_dag_trie = _build_train_dag_trie(train_samples, item_to_token_ids, tokenizer.eos_token_id)
    sem_token_ids = sorted(
        {tid for seq in item_to_token_ids.values() for tid in seq} | {tokenizer.eos_token_id}
    )
    global_to_local = {tid: idx for idx, tid in enumerate(sem_token_ids)}
    sem_ids_tensor = torch.tensor(sem_token_ids, dtype=torch.long, device=device)
    dag_valid_masks, dag_target_local, dag_step_active, _ = build_trie_mask_tensors(
        trie=train_dag_trie,
        item_to_token_ids=item_to_token_ids,
        num_items=num_items,
        sem_token_ids=sem_token_ids,
        code_len=code_len,
        device=device,
    )
    log_reward_table = _compute_log_rewards(
        dataset["item_pop"], num_items, cfg.cflower_pop_gamma, cfg.cflower_pos_reward
    ).to(device)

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

    epochs = cfg.effective_epochs(cfg.cflower_epochs)
    lr = effective_seq_lr(cfg.sem_lr, train_bs, cfg.sem_batch_size)
    opt = torch.optim.AdamW(wrapper.parameters(), lr=lr, weight_decay=1e-2)
    sched = make_cosine_warmup_scheduler(opt, total_steps=epochs * max(1, len(train_loader)))
    scaler, autocast_fn = make_amp_helpers(device)

    best_val = float("inf")
    best_state = None
    best_epoch = 0
    bad_checks = 0
    val_every = 1 if cfg.smoke_test else max(1, cfg.sem_val_every)
    # Ramp GFN weight over the first 10 epochs so SFT establishes clean Semantic ID embeddings first
    gfn_warmup_epochs = 1 if cfg.smoke_test else 10

    t0 = time.perf_counter()
    dp_wrapper.train()
    for epoch in range(epochs):
        total_loss = 0.0
        total_subtb = 0.0
        total_cons = 0.0
        eff_gfn_w = cfg.cflower_gfn_weight * min(1.0, float(epoch + 1) / float(gfn_warmup_epochs))
        for step_idx, batch in enumerate(train_loader):
            opt.zero_grad(set_to_none=True)
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            target_items = batch["target_item"].to(device, non_blocking=True)

            with autocast_fn():
                logits, log_flows = dp_wrapper(input_ids, attention_mask, labels)
                log_r = log_reward_table[target_items]
                loss_off, s_val, c_val = conservative_subtb_loss(
                    logits=logits,
                    log_flows=log_flows,
                    labels=labels,
                    target_items=target_items,
                    log_rewards=log_r,
                    sem_ids_tensor=sem_ids_tensor,
                    dag_valid_masks=dag_valid_masks,
                    dag_target_local=dag_target_local,
                    dag_step_active=dag_step_active,
                    code_len=code_len,
                    alpha_cons=cfg.cflower_alpha_cons,
                    subtb_lambda=cfg.cflower_subtb_lambda,
                    gfn_weight=eff_gfn_w,
                    include_sft=True,
                )

            if not torch.isfinite(loss_off):
                sched.step()
                continue

            logits_det = logits.detach() if (step_idx % 4 == 3 and eff_gfn_w > 0.0) else None
            step_loss_val = float(loss_off.item())
            scaler.scale(loss_off).backward()
            del logits, log_flows, loss_off

            # Every 4th step, accumulate gradients from a DAG-constrained on-policy rollout
            if logits_det is not None:
                on_labels, on_items = _sample_dag_on_policy_targets(
                    logits_det,
                    sem_ids_tensor,
                    global_to_local,
                    train_dag_trie,
                    code_len,
                    tokenizer.eos_token_id,
                    rng,
                )
                del logits_det
                valid_on = on_items > 0
                min_on = max(1, torch.cuda.device_count()) if device.type == "cuda" else 1
                if int(valid_on.sum().item()) >= min_on:
                    with autocast_fn():
                        on_logits, on_flows = dp_wrapper(
                            input_ids[valid_on], attention_mask[valid_on], on_labels[valid_on]
                        )
                        is_match = on_items[valid_on] == target_items[valid_on]
                        on_r = torch.where(
                            is_match,
                            log_reward_table[on_items[valid_on]],
                            torch.full_like(log_reward_table[on_items[valid_on]], cfg.cflower_neg_reward),
                        )
                        loss_on, _, _ = conservative_subtb_loss(
                            logits=on_logits,
                            log_flows=on_flows,
                            labels=on_labels[valid_on],
                            target_items=on_items[valid_on],
                            log_rewards=on_r,
                            sem_ids_tensor=sem_ids_tensor,
                            dag_valid_masks=dag_valid_masks,
                            dag_target_local=dag_target_local,
                            dag_step_active=dag_step_active,
                            code_len=code_len,
                            alpha_cons=cfg.cflower_alpha_cons,
                            subtb_lambda=cfg.cflower_subtb_lambda,
                            gfn_weight=0.25 * eff_gfn_w,
                            include_sft=False,
                        )
                    if torch.isfinite(loss_on):
                        step_loss_val += float(loss_on.item())
                        scaler.scale(loss_on).backward()
                    del on_logits, on_flows, loss_on

            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(wrapper.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()

            total_loss += step_loss_val
            total_subtb += s_val
            total_cons += c_val

        n_b = max(1, len(train_loader))
        ep = epoch + 1
        if ep % val_every == 0 or ep == epochs:
            val_loss = eval_semantic_val_loss(wrapper.base_model, val_loader, device, code_len)
            marker = ""
            if val_loss < best_val - 1e-4:
                best_val = val_loss
                best_epoch = ep
                best_state = {k: v.detach().cpu().clone() for k, v in wrapper.base_model.state_dict().items()}
                bad_checks = 0
                marker = " *"
            else:
                bad_checks += 1
            print(
                f"[CFlower] Epoch {ep}/{epochs} - train: {total_loss / n_b:.4f} "
                f"(SubTB: {total_subtb / n_b:.4f}, Cons: {total_cons / n_b:.4f}) - val_nll: {val_loss:.4f}{marker}"
            )
            if not cfg.smoke_test and bad_checks >= cfg.sem_patience:
                print(f"[CFlower] Early stopping at epoch {ep} (best epoch {best_epoch}, val_nll={best_val:.4f})")
                break
        elif ep == 1 or ep % 10 == 0:
            print(
                f"[CFlower] Epoch {ep}/{epochs} - train: {total_loss / n_b:.4f} "
                f"(SubTB: {total_subtb / n_b:.4f}, Cons: {total_cons / n_b:.4f})"
            )

    train_sec = time.perf_counter() - t0
    if best_state is not None:
        wrapper.base_model.load_state_dict(best_state)
        del best_state
    del opt, sched, train_loader, val_loader
    gc.collect()

    predictions, infer_sec = predict_semantic_beams(
        model=wrapper.base_model,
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
        model_name="CFlower",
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
            "gfn_weight": cfg.cflower_gfn_weight,
            "alpha_cons": cfg.cflower_alpha_cons,
            "pop_gamma": cfg.cflower_pop_gamma,
            "subtb_lambda": cfg.cflower_subtb_lambda,
            "customized_cbs": True,
        },
    )
    save_metrics(metrics, cfg.dataset_output_dir())
    return metrics
