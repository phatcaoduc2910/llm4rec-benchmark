import math
import os
import time
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, T5ForConditionalGeneration

from ..config import BenchmarkConfig
from ..rqvae import PrefixTrie, collect_semantic_vocab, semantic_id_to_tokens


def make_amp_helpers(device: torch.device):
    """Return modern autocast context factory and GradScaler; prefers native BF16 on Ampere/Ada GPUs."""
    use_cuda = device.type == "cuda"
    if use_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    use_bf16 = bool(use_cuda and hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported())
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_scaler = bool(use_cuda and not use_bf16)

    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
        autocast_fn = lambda: torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)
        autocast_fn = lambda: torch.cuda.amp.autocast(dtype=amp_dtype, enabled=use_cuda)
    return scaler, autocast_fn


def dataloader_kwargs(device: torch.device) -> dict:
    """Safe DataLoader worker settings across Windows (spawn) and Linux (fork)."""
    use_cuda = device.type == "cuda"
    num_workers = 0 if os.name == "nt" else (2 if use_cuda else 0)
    return {"num_workers": num_workers, "pin_memory": use_cuda}


def effective_seq_batch_sizes(cfg: BenchmarkConfig, device: torch.device) -> Tuple[int, int]:
    """Scale batch sizes safely for 12GB single GPUs (e.g. RTX 4070) vs multi-GPU rigs."""
    train_bs = cfg.seq_batch_size
    eval_bs = cfg.seq_eval_batch_size
    if device.type == "cuda" and torch.cuda.device_count() == 1:
        total_gb = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
        if total_gb < 15.0:
            train_bs = min(train_bs, 128)
            eval_bs = min(eval_bs, 64)
    return train_bs, eval_bs


def wrap_multi_gpu(model: nn.Module, device: torch.device) -> nn.Module:
    """Use DataParallel across all visible GPUs (e.g. Kaggle 2x T4) when available."""
    if device.type == "cuda" and torch.cuda.device_count() > 1:
        return nn.DataParallel(model)
    return model


def unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, nn.DataParallel) else model


def make_cosine_warmup_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_ratio: float = 0.05,
    min_lr_ratio: float = 0.05,
) -> torch.optim.lr_scheduler.LambdaLR:
    warmup_steps = max(1, int(total_steps * warmup_ratio))
    total_steps = max(warmup_steps + 1, total_steps)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def format_semantic_history(
    user_id: int,
    history: Sequence[int],
    item_to_codes: Dict[int, List[int]],
) -> str:
    item_strs = [" ".join(semantic_id_to_tokens(item_to_codes[i])) for i in history if i in item_to_codes]
    return f"User {user_id} history: " + " ; ".join(item_strs)


def format_semantic_target(item_id: int, item_to_codes: Dict[int, List[int]]) -> str:
    return " ".join(semantic_id_to_tokens(item_to_codes[item_id]))


def build_semantic_t5(
    cfg: BenchmarkConfig,
    item_to_codes: Dict[int, List[int]],
    device: torch.device,
):
    tokenizer = AutoTokenizer.from_pretrained(cfg.seq_backbone)
    sem_vocab = collect_semantic_vocab(item_to_codes)
    tokenizer.add_tokens(sem_vocab)

    model = T5ForConditionalGeneration.from_pretrained(cfg.seq_backbone)
    model.resize_token_embeddings(len(tokenizer))
    model.to(device)

    item_to_token_ids: Dict[int, List[int]] = {}
    for iid, codes in item_to_codes.items():
        toks = semantic_id_to_tokens(codes)
        item_to_token_ids[iid] = tokenizer.convert_tokens_to_ids(toks)

    catalog_trie = PrefixTrie.from_item_token_seqs(
        item_to_token_ids,
        eos_token_id=tokenizer.eos_token_id,
    )
    return model, tokenizer, item_to_token_ids, catalog_trie


class SemanticSeqDataset(Dataset):
    """Pre-tokenizes semantic histories once so epochs spend zero CPU time re-tokenizing."""

    def __init__(
        self,
        samples: Sequence[Tuple[int, List[int], int]],
        item_to_codes: Dict[int, List[int]],
        item_to_token_ids: Dict[int, List[int]],
        tokenizer,
        max_input_len: int = 128,
    ):
        self.user_ids: List[int] = []
        self.target_items: List[int] = []
        self.tgt_ids: List[List[int]] = []
        self.input_ids: List[List[int]] = []

        # Direct token-ID assembly avoids running SentencePiece on every item token
        prefix_toks = tokenizer.encode("User", add_special_tokens=False)
        hist_toks = tokenizer.encode("history:", add_special_tokens=False)
        sep_toks = tokenizer.encode(";", add_special_tokens=False)
        eos_id = tokenizer.eos_token_id

        uid_cache: Dict[int, List[int]] = {}
        for uid, hist, target in samples:
            u_toks = uid_cache.get(uid)
            if u_toks is None:
                u_toks = tokenizer.encode(str(uid), add_special_tokens=False)
                uid_cache[uid] = u_toks
            seq_ids: List[int] = prefix_toks + u_toks + hist_toks
            for idx, item in enumerate(hist):
                toks = item_to_token_ids.get(item)
                if toks is None:
                    continue
                if idx > 0:
                    seq_ids.extend(sep_toks)
                seq_ids.extend(toks)
            if len(seq_ids) > max_input_len - 1:
                seq_ids = seq_ids[-(max_input_len - 1) :]
            seq_ids.append(eos_id)

            self.user_ids.append(uid)
            self.target_items.append(target)
            self.input_ids.append(seq_ids)
            self.tgt_ids.append(item_to_token_ids[target] + [eos_id])

    def __len__(self) -> int:
        return len(self.user_ids)

    def __getitem__(self, idx: int) -> dict:
        return {
            "user_id": self.user_ids[idx],
            "target_item": self.target_items[idx],
            "input_ids": self.input_ids[idx],
            "tgt_ids": self.tgt_ids[idx],
        }


def make_semantic_collate(tokenizer, max_input_len: int = 128):
    pad_id = tokenizer.pad_token_id

    def collate(batch: List[dict]) -> dict:
        bsz = len(batch)
        max_in = min(max_input_len, max(len(b["input_ids"]) for b in batch))
        max_t = max(len(b["tgt_ids"]) for b in batch)

        input_ids = torch.full((bsz, max_in), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_in), dtype=torch.long)
        labels = torch.full((bsz, max_t), -100, dtype=torch.long)

        for i, b in enumerate(batch):
            inp = b["input_ids"][:max_in]
            n_in = len(inp)
            input_ids[i, :n_in] = torch.tensor(inp, dtype=torch.long)
            attention_mask[i, :n_in] = 1
            tgt = b["tgt_ids"]
            labels[i, : len(tgt)] = torch.tensor(tgt, dtype=torch.long)

        return {
            "user_id": [b["user_id"] for b in batch],
            "target_item": torch.tensor([b["target_item"] for b in batch], dtype=torch.long),
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    return collate


def build_trie_mask_tensors(
    trie: PrefixTrie,
    item_to_token_ids: Dict[int, List[int]],
    num_items: int,
    sem_token_ids: List[int],
    code_len: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[float]]:
    """Precompute dense GPU mask tables per item for zero-loop vectorized MSL and CFlower losses."""
    global_to_local = {tid: idx for idx, tid in enumerate(sem_token_ids)}
    sub_v = len(sem_token_ids)

    # Precompute allowed local indices per prefix once on CPU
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

    dfs(trie.root, ())

    valid_masks = torch.zeros((num_items + 1, code_len, sub_v), dtype=torch.bool)
    target_local = torch.zeros((num_items + 1, code_len), dtype=torch.long)
    step_active = torch.zeros((num_items + 1, code_len), dtype=torch.bool)
    branch_sums = [0.0] * code_len
    branch_cnts = [0] * code_len

    for iid, seq in item_to_token_ids.items():
        if iid < 1 or iid > num_items:
            continue
        prefix: Tuple[int, ...] = ()
        for t in range(min(code_len, len(seq))):
            tok = seq[t]
            valid_locs = prefix_local_valid.get(prefix)
            if not valid_locs or tok not in global_to_local:
                break
            valid_masks[iid, t, valid_locs] = True
            target_local[iid, t] = global_to_local[tok]
            step_active[iid, t] = True
            branch_sums[t] += len(valid_locs)
            branch_cnts[t] += 1
            prefix = prefix + (tok,)

    avg_branching = [
        (branch_sums[t] / branch_cnts[t]) if branch_cnts[t] > 0 else 1.0 for t in range(code_len)
    ]
    return (
        valid_masks.to(device),
        target_local.to(device),
        step_active.to(device),
        avg_branching,
    )


@torch.no_grad()
def predict_semantic_beams(
    model: T5ForConditionalGeneration,
    tokenizer,
    catalog_trie: PrefixTrie,
    eval_samples: Sequence[Tuple[int, List[int], int]],
    item_to_codes: Dict[int, List[int]],
    item_to_token_ids: Dict[int, List[int]],
    cfg: BenchmarkConfig,
    device: torch.device,
) -> Tuple[Dict[int, List[int]], float]:
    """Run Trie-constrained beam search shared identically across TIGER, MSL, and CFlower."""
    base = unwrap_model(model)
    base.eval()
    code_len = len(next(iter(item_to_token_ids.values())))
    start_id = base.config.decoder_start_token_id
    _, autocast_fn = make_amp_helpers(device)

    def prefix_allowed_tokens_fn(batch_id: int, input_ids: torch.Tensor) -> List[int]:
        generated = input_ids.tolist()
        if generated and generated[0] == start_id:
            generated = generated[1:]
        if len(generated) >= code_len:
            return [tokenizer.eos_token_id]
        allowed = catalog_trie.allowed_next(generated)
        return allowed if allowed else [tokenizer.eos_token_id]

    _, eval_bs = effective_seq_batch_sizes(cfg, device)
    ds = SemanticSeqDataset(eval_samples, item_to_codes, item_to_token_ids, tokenizer)
    loader = DataLoader(
        ds,
        batch_size=eval_bs,
        shuffle=False,
        collate_fn=make_semantic_collate(tokenizer),
        **dataloader_kwargs(device),
    )

    predictions: Dict[int, List[int]] = {}
    t0 = time.perf_counter()
    num_beams = cfg.seq_num_beams

    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        with autocast_fn():
            out = base.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=code_len + 1,
                num_beams=num_beams,
                num_return_sequences=num_beams,
                prefix_allowed_tokens_fn=prefix_allowed_tokens_fn,
                early_stopping=True,
            )
        out = out.view(len(batch["user_id"]), num_beams, -1).cpu().tolist()
        for uid, beams in zip(batch["user_id"], out):
            ranked: List[int] = []
            for seq in beams:
                toks = [t for t in seq if t not in (start_id, tokenizer.pad_token_id, tokenizer.eos_token_id)]
                iid = catalog_trie.lookup_item(toks[:code_len])
                if iid is not None:
                    ranked.append(iid)
            predictions[int(uid)] = ranked

    infer_sec = time.perf_counter() - t0
    return predictions, infer_sec
