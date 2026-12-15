import math
import time
from typing import Dict, List, Tuple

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
    make_semantic_collate,
    predict_semantic_beams,
)


class CFlowerWrapper(nn.Module):
    """Wraps a T5 policy backbone with a learned state log-flow head log F_theta(s_t)."""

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


def _compute_log_rewards(item_pop: List[int], num_items: int, gamma: float) -> torch.Tensor:
    """Popularity-debiased terminal log-reward log R(y) = -gamma * log(pop(y) + 1) centered."""
    pops = torch.tensor(item_pop[: num_items + 1], dtype=torch.float32)
    raw = -gamma * torch.log(pops + 1.0)
    # Center over valid items 1..num_items so log-flow targets stay numerically well-scaled
    mean_val = raw[1:].mean()
    raw[1:] = raw[1:] - mean_val
    raw[0] = 0.0
    return raw


def _precompute_dag_support(
    train_dag_trie: PrefixTrie, device: torch.device
) -> Dict[Tuple[int, ...], torch.Tensor]:
    """Cache supported token-ID tensors per prefix on GPU to avoid per-step transfers."""
    cache: Dict[Tuple[int, ...], torch.Tensor] = {}

    def dfs(node: dict, prefix: Tuple[int, ...]) -> None:
        if not node:
            return
        cache[prefix] = torch.tensor(list(node.keys()), dtype=torch.long, device=device)
        for tok, child in node.items():
            if child:
                dfs(child, prefix + (tok,))

    dfs(train_dag_trie.root, ())
    return cache


def conservative_subtb_loss(
    logits: torch.Tensor,
    log_flows: torch.Tensor,
    labels: torch.Tensor,
    log_rewards: torch.Tensor,
    dag_support_cache: Dict[Tuple[int, ...], torch.Tensor],
    code_len: int,
    alpha_cons: float,
    subtb_lambda: float,
    anchor_weight: float,
) -> Tuple[torch.Tensor, float, float]:
    """Conservative SubTB loss on the dataset-induced prefix DAG.

    Combines:
      1. Sub-Trajectory Balance (SubTB) along supported semantic-ID trajectories (P_B = 1 on prefix tree).
      2. Conservative forward mass leakage penalty: penalizes probability mass placed on
         transitions (s_t -> a) outside the dataset-supported prefix DAG.
      3. Light DAG-constrained NLL anchor to keep early gradient variance bounded.
    """
    logits_f = logits[:, :code_len, :].float()
    flows_f = log_flows[:, :code_len].float()
    bsz, steps, _ = logits_f.shape
    device = logits.device

    log_pf_all = F.log_softmax(logits_f, dim=-1)
    tgt_ids = labels[:, :code_len].clamp_min(0)
    step_log_pf = log_pf_all.gather(dim=-1, index=tgt_ids.unsqueeze(-1)).squeeze(-1)

    # Full state log-flow sequence: [log F(s_0), ..., log F(s_{T-1}), log R(s_T)]
    full_flows = torch.cat([flows_f, log_rewards.unsqueeze(-1)], dim=-1)

    # SubTB across all sub-trajectories (i, j) with 0 <= i < j <= code_len
    subtb_num = torch.tensor(0.0, device=device)
    subtb_den = 0.0
    for i in range(steps):
        cum_log_pf = torch.zeros(bsz, device=device)
        for j in range(i + 1, steps + 1):
            cum_log_pf = cum_log_pf + step_log_pf[:, j - 1]
            # Prefix tree has unique parent per state so log P_B(s_{t-1} | s_t) = 0
            residual = full_flows[:, i] + cum_log_pf - full_flows[:, j]
            w = subtb_lambda ** (j - i)
            subtb_num = subtb_num + w * F.huber_loss(residual, torch.zeros_like(residual), delta=5.0)
            subtb_den += w
    subtb_loss = subtb_num / max(1e-6, subtb_den)

    # Conservative penalty against forward mass leakage outside dataset-supported DAG transitions
    labels_cpu = tgt_ids.detach().cpu().tolist()
    cons_terms: List[torch.Tensor] = []
    for b_idx, seq in enumerate(labels_cpu):
        prefix: Tuple[int, ...] = ()
        for t in range(steps):
            sup_idx = dag_support_cache.get(prefix)
            if sup_idx is not None:
                # -log P_F(supported | s_t) = -logsumexp_{a in S_t} log P_F(a | s_t)
                log_sup_mass = torch.logsumexp(log_pf_all[b_idx, t, sup_idx], dim=-1)
                cons_terms.append(-log_sup_mass)
            prefix = prefix + (seq[t],)

    cons_loss = torch.stack(cons_terms).mean() if cons_terms else torch.tensor(0.0, device=device)
    anchor_loss = -step_log_pf.mean()

    total = subtb_loss + alpha_cons * cons_loss + anchor_weight * anchor_loss
    return total, float(subtb_loss.item()), float(cons_loss.item())


@torch.no_grad()
def _sample_dag_on_policy_targets(
    logits: torch.Tensor,
    train_dag_trie: PrefixTrie,
    code_len: int,
    eos_token_id: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample one dataset-constrained on-policy trajectory per prompt strictly inside train_dag_trie."""
    bsz = logits.shape[0]
    device = logits.device
    sampled_seqs = torch.full((bsz, code_len + 1), eos_token_id, dtype=torch.long, device=device)
    sampled_items = torch.zeros(bsz, dtype=torch.long, device=device)

    for b in range(bsz):
        prefix: Tuple[int, ...] = ()
        for t in range(code_len):
            allowed = train_dag_trie.allowed_next(prefix)
            if not allowed:
                break
            idx = torch.tensor(allowed, dtype=torch.long, device=device)
            probs = F.softmax(logits[b, t, idx].float(), dim=-1)
            choice = allowed[int(torch.multinomial(probs, 1).item())]
            sampled_seqs[b, t] = choice
            prefix = prefix + (choice,)
        iid = train_dag_trie.lookup_item(prefix)
        sampled_items[b] = iid if iid is not None else 0
    return sampled_seqs, sampled_items


def train_and_eval_cflower(
    dataset: dict,
    item_to_codes: Dict[int, List[int]],
    cfg: BenchmarkConfig,
) -> dict:
    """Train and evaluate CFlower (Offline Conservative GFlowNet on dataset-induced DAG)."""
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    base_model, tokenizer, item_to_token_ids, catalog_trie = build_semantic_t5(
        cfg, item_to_codes, device
    )
    code_len = len(next(iter(item_to_token_ids.values())))
    wrapper = CFlowerWrapper(base_model).to(device)

    train_samples = build_seq_samples(
        dataset,
        split="train",
        max_seq_len=cfg.max_seq_len,
        max_windows_per_user=cfg.max_windows_per_user,
    )
    test_samples = build_seq_samples(dataset, split="test", max_seq_len=cfg.max_seq_len)

    train_dag_trie = _build_train_dag_trie(train_samples, item_to_token_ids, tokenizer.eos_token_id)
    dag_support_cache = _precompute_dag_support(train_dag_trie, device)
    log_reward_table = _compute_log_rewards(
        dataset["item_pop"], int(dataset["num_items"]), cfg.cflower_pop_gamma
    ).to(device)

    collate_fn = make_semantic_collate(tokenizer)
    train_loader = DataLoader(
        SemanticSeqDataset(train_samples, item_to_codes, item_to_token_ids, tokenizer),
        batch_size=cfg.seq_batch_size,
        shuffle=True,
        collate_fn=collate_fn,
    )

    opt = torch.optim.AdamW(wrapper.parameters(), lr=cfg.seq_lr, weight_decay=1e-2)
    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())
    epochs = cfg.effective_epochs(cfg.cflower_epochs)

    t0 = time.perf_counter()
    wrapper.train()
    for epoch in range(epochs):
        total_loss = 0.0
        total_subtb = 0.0
        total_cons = 0.0
        for step_idx, batch in enumerate(train_loader):
            opt.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            target_items = batch["target_item"].to(device)

            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                logits, log_flows = wrapper(input_ids, attention_mask, labels)
                log_r = log_reward_table[target_items]
                loss_off, s_val, c_val = conservative_subtb_loss(
                    logits=logits,
                    log_flows=log_flows,
                    labels=labels,
                    log_rewards=log_r,
                    dag_support_cache=dag_support_cache,
                    code_len=code_len,
                    alpha_cons=cfg.cflower_alpha_cons,
                    subtb_lambda=cfg.cflower_subtb_lambda,
                    anchor_weight=cfg.cflower_anchor_weight,
                )

                # Every 2nd step, add a DAG-constrained on-policy rollout for flow consistency
                if step_idx % 2 == 1:
                    on_labels, on_items = _sample_dag_on_policy_targets(
                        logits.detach(), train_dag_trie, code_len, tokenizer.eos_token_id
                    )
                    valid_on = on_items > 0
                    if valid_on.any():
                        on_logits, on_flows = wrapper(
                            input_ids[valid_on], attention_mask[valid_on], on_labels[valid_on]
                        )
                        # Lower reward for sampled trajectories that do not match the observed positive
                        match_bonus = (on_items[valid_on] == target_items[valid_on]).float() * 1.5 - 1.0
                        on_r = log_reward_table[on_items[valid_on]] + match_bonus
                        loss_on, _, _ = conservative_subtb_loss(
                            logits=on_logits,
                            log_flows=on_flows,
                            labels=on_labels[valid_on],
                            log_rewards=on_r,
                            dag_support_cache=dag_support_cache,
                            code_len=code_len,
                            alpha_cons=cfg.cflower_alpha_cons,
                            subtb_lambda=cfg.cflower_subtb_lambda,
                            anchor_weight=0.0,
                        )
                        loss = loss_off + 0.25 * loss_on
                    else:
                        loss = loss_off
                else:
                    loss = loss_off

            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(wrapper.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

            total_loss += float(loss.item())
            total_subtb += s_val
            total_cons += c_val

        n_b = max(1, len(train_loader))
        print(
            f"[CFlower] Epoch {epoch + 1}/{epochs} - loss: {total_loss / n_b:.4f} "
            f"(SubTB: {total_subtb / n_b:.4f}, Cons: {total_cons / n_b:.4f})"
        )
    train_sec = time.perf_counter() - t0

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
            "backbone": cfg.seq_backbone,
            "epochs": epochs,
            "alpha_cons": cfg.cflower_alpha_cons,
            "pop_gamma": cfg.cflower_pop_gamma,
            "subtb_lambda": cfg.cflower_subtb_lambda,
        },
    )
    save_metrics(metrics, cfg.dataset_output_dir())
    return metrics
