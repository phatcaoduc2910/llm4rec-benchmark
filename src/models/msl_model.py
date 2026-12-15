import math
import time
from typing import Dict, List, Tuple

import torch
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


def _precompute_valid_masks(
    catalog_trie: PrefixTrie,
    sem_token_ids: List[int],
) -> Tuple[Dict[int, int], Dict[Tuple[int, ...], List[int]]]:
    """Map global token IDs into the compact semantic-vocab subspace for fast masking."""
    global_to_local = {tid: idx for idx, tid in enumerate(sem_token_ids)}
    prefix_local_valid: Dict[Tuple[int, ...], List[int]] = {}

    def dfs(node: dict, prefix: Tuple[int, ...]) -> None:
        if not node:
            return
        valid_local = [global_to_local[t] for t in node.keys() if t in global_to_local]
        if valid_local:
            prefix_local_valid[prefix] = valid_local
        for tok, child in node.items():
            if child:
                dfs(child, prefix + (tok,))

    dfs(catalog_trie.root, ())
    return global_to_local, prefix_local_valid


def masked_softmax_loss_step(
    logits: torch.Tensor,
    labels: torch.Tensor,
    sem_ids_tensor: torch.Tensor,
    global_to_local: Dict[int, int],
    prefix_local_valid: Dict[Tuple[int, ...], List[int]],
    taus: List[float],
    code_len: int,
) -> Tuple[torch.Tensor, List[float]]:
    """Compute MSL over valid catalog prefixes only, returning loss and mean valid probs per level."""
    # Slice logits to the semantic token subspace (every valid catalog token belongs to this set)
    sem_logits = logits[:, :code_len, :].index_select(dim=-1, index=sem_ids_tensor)
    bsz, steps, sub_v = sem_logits.shape
    device = logits.device

    mask = torch.zeros((bsz, steps, sub_v), dtype=torch.bool, device=device)
    target_local = torch.zeros((bsz, steps), dtype=torch.long, device=device)
    valid_step = torch.zeros((bsz, steps), dtype=torch.bool, device=device)

    labels_cpu = labels[:, :code_len].detach().cpu().tolist()
    for b_idx, seq in enumerate(labels_cpu):
        prefix: Tuple[int, ...] = ()
        for t in range(steps):
            tgt = seq[t]
            if tgt < 0 or tgt not in global_to_local:
                break
            valid_locs = prefix_local_valid.get(prefix)
            if not valid_locs:
                break
            mask[b_idx, t, valid_locs] = True
            target_local[b_idx, t] = global_to_local[tgt]
            valid_step[b_idx, t] = True
            prefix = prefix + (tgt,)

    tau_vec = torch.tensor(taus[:steps], dtype=sem_logits.dtype, device=device).view(1, steps, 1)
    scaled = sem_logits / tau_vec
    scaled = scaled.masked_fill(~mask, -1e9)
    log_probs = torch.log_softmax(scaled, dim=-1)

    gathered = log_probs.gather(dim=-1, index=target_local.unsqueeze(-1)).squeeze(-1)
    active = valid_step.float()
    loss = -(gathered * active).sum() / active.sum().clamp_min(1.0)

    # Track average target probability per decoding level for Adaptive Temperature Strategy (ATS)
    level_probs: List[float] = []
    with torch.no_grad():
        probs = gathered.exp()
        for t in range(steps):
            cnt = active[:, t].sum().item()
            if cnt > 0:
                level_probs.append(float((probs[:, t] * active[:, t]).sum().item() / cnt))
            else:
                level_probs.append(0.0)
    return loss, level_probs


def update_ats_temperatures(
    taus: List[float],
    level_probs: List[float],
    cfg: BenchmarkConfig,
) -> List[float]:
    """Adaptive Temperature Strategy (ATS): steer E[P_tau(y^+ | Z_valid)] toward target eta."""
    updated: List[float] = []
    for tau, p_val in zip(taus, level_probs):
        if p_val <= 0.0:
            updated.append(tau)
            continue
        # If target prob exceeds eta (risk of vanishing gradient), raise tau; else lower tau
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
    """Train and evaluate MSL (Masked Softmax Loss + Adaptive Temperature Strategy)."""
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    model, tokenizer, item_to_token_ids, catalog_trie = build_semantic_t5(cfg, item_to_codes, device)
    code_len = len(next(iter(item_to_token_ids.values())))

    sem_token_ids = sorted(
        {tid for seq in item_to_token_ids.values() for tid in seq} | {tokenizer.eos_token_id}
    )
    sem_ids_tensor = torch.tensor(sem_token_ids, dtype=torch.long, device=device)
    global_to_local, prefix_local_valid = _precompute_valid_masks(catalog_trie, sem_token_ids)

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
    epochs = cfg.effective_epochs(cfg.msl_epochs)
    taus = [cfg.msl_init_tau for _ in range(code_len)]

    t0 = time.perf_counter()
    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for batch in train_loader:
            opt.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss, level_probs = masked_softmax_loss_step(
                    logits=out.logits.float(),
                    labels=labels,
                    sem_ids_tensor=sem_ids_tensor,
                    global_to_local=global_to_local,
                    prefix_local_valid=prefix_local_valid,
                    taus=taus,
                    code_len=code_len,
                )
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            taus = update_ats_temperatures(taus, level_probs, cfg)
            total_loss += float(loss.item())

        avg_loss = total_loss / max(1, len(train_loader))
        tau_str = ", ".join(f"{t:.2f}" for t in taus)
        print(f"[MSL] Epoch {epoch + 1}/{epochs} - loss: {avg_loss:.4f} - ATS taus: [{tau_str}]")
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
        model_name="MSL",
        predictions=predictions,
        dataset=dataset,
        split="test",
        train_time_sec=train_sec,
        infer_time_sec=infer_sec,
        peak_vram_mb=peak_mb,
        extra_meta={
            "backbone": cfg.seq_backbone,
            "epochs": epochs,
            "final_ats_taus": [round(t, 4) for t in taus],
            "target_prob_eta": cfg.msl_target_prob,
        },
    )
    save_metrics(metrics, cfg.dataset_output_dir())
    return metrics
