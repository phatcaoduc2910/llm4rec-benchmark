import gc
import math
import os
import time
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import LogitsProcessor, LogitsProcessorList, T5Config, T5ForConditionalGeneration

from ..config import BenchmarkConfig
from ..rqvae import PrefixTrie, collect_semantic_vocab, semantic_id_to_tokens


def make_amp_helpers(device: torch.device):
    """Enable TF32 on CUDA while keeping T5 activations in FP32 to avoid FP16/BF16 divergence."""
    use_cuda = device.type == "cuda"
    if use_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        autocast_fn = lambda: torch.amp.autocast("cuda", enabled=False)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=False)
        autocast_fn = lambda: torch.cuda.amp.autocast(enabled=False)
    return scaler, autocast_fn


def dataloader_kwargs(device: torch.device) -> dict:
    """Safe DataLoader worker settings across Windows (spawn) and Linux (fork)."""
    use_cuda = device.type == "cuda"
    num_workers = 0 if os.name == "nt" else (2 if use_cuda else 0)
    return {"num_workers": num_workers, "pin_memory": use_cuda}


def effective_seq_batch_sizes(cfg: BenchmarkConfig, device: torch.device) -> Tuple[int, int]:
    """Scale batch sizes by GPU VRAM for pretrained T5-small (P5)."""
    train_bs = cfg.seq_batch_size
    eval_bs = cfg.seq_eval_batch_size
    if device.type == "cuda" and torch.cuda.device_count() == 1:
        total_gb = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
        if total_gb < 20.0:
            train_bs = min(train_bs, 128)
            eval_bs = min(eval_bs, 32)
        elif total_gb < 30.0:
            eval_bs = min(eval_bs, 64)
    return train_bs, eval_bs


def effective_sem_batch_sizes(cfg: BenchmarkConfig, device: torch.device) -> Tuple[int, int]:
    """Batch sizes for Compact T5 (~9.6M params, ~2.8k vocab), fits easily even on 12GB GPUs."""
    train_bs = cfg.sem_batch_size
    eval_bs = cfg.sem_eval_batch_size
    if device.type == "cuda" and torch.cuda.device_count() == 1:
        total_gb = torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
        if total_gb < 15.0:
            eval_bs = min(eval_bs, 64)
    return train_bs, eval_bs


def effective_seq_lr(base_lr: float, train_bs: int, ref_bs: int) -> float:
    """Scale learning rate down linearly when single-GPU VRAM caps batch size below ref_bs."""
    if ref_bs > 0 and train_bs < ref_bs:
        return base_lr * (float(train_bs) / float(ref_bs))
    return base_lr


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


class SemanticTokenizer:
    """Compact vocabulary for TIGER/MSL/CFlower: <pad>, <eos>, Semantic IDs, and hashed user IDs."""

    def __init__(self, sem_vocab: Sequence[str], num_user_bins: int = 2000) -> None:
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.num_user_bins = max(1, int(num_user_bins))

        self.token_to_id: Dict[str, int] = {"<pad>": 0, "<eos>": 1}
        idx = 2
        for tok in sem_vocab:
            self.token_to_id[tok] = idx
            idx += 1
        self.sem_token_start = 2
        self.sem_token_end = idx
        self.user_token_offset = idx
        raw_vocab = idx + self.num_user_bins
        # Pad vocab size to a multiple of 64 for clean Tensor Core GEMM alignment
        self.vocab_size = ((raw_vocab + 63) // 64) * 64

    def __len__(self) -> int:
        return self.vocab_size

    def convert_tokens_to_ids(self, tokens: Sequence[str]) -> List[int]:
        return [self.token_to_id[t] for t in tokens]

    def user_token_id(self, user_id: int) -> int:
        return self.user_token_offset + (int(user_id) % self.num_user_bins)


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
    """Build paper-faithful Compact T5 from scratch with a clean Semantic-ID + hashed-user vocab."""
    sem_vocab = collect_semantic_vocab(item_to_codes)
    tokenizer = SemanticTokenizer(sem_vocab, num_user_bins=cfg.sem_num_user_bins)

    t5_cfg = T5Config(
        vocab_size=tokenizer.vocab_size,
        d_model=cfg.sem_d_model,
        d_kv=cfg.sem_d_kv,
        d_ff=cfg.sem_d_ff,
        num_layers=cfg.sem_num_layers,
        num_decoder_layers=cfg.sem_num_layers,
        num_heads=cfg.sem_num_heads,
        dropout_rate=cfg.sem_dropout,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        decoder_start_token_id=tokenizer.pad_token_id,
        tie_word_embeddings=True,
    )
    model = T5ForConditionalGeneration(t5_cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(
        f"[CompactT5] layers={cfg.sem_num_layers}+{cfg.sem_num_layers}, "
        f"d_model={cfg.sem_d_model}, d_ff={cfg.sem_d_ff}, vocab={tokenizer.vocab_size}, "
        f"params={n_params:.2f}M"
    )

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
    """Packs [user_hash_token, item1_codes..., itemK_codes..., eos] per TIGER Sec. 3.2."""

    def __init__(
        self,
        samples: Sequence[Tuple[int, List[int], int]],
        item_to_codes: Dict[int, List[int]],
        item_to_token_ids: Dict[int, List[int]],
        tokenizer: SemanticTokenizer,
        max_input_len: int = 84,
    ):
        self.user_ids: List[int] = []
        self.target_items: List[int] = []
        self.tgt_ids: List[List[int]] = []
        self.input_ids: List[List[int]] = []

        eos_id = tokenizer.eos_token_id
        for uid, hist, target in samples:
            u_tok = tokenizer.user_token_id(uid)
            hist_toks: List[int] = []
            for item in hist:
                toks = item_to_token_ids.get(item)
                if toks is not None:
                    hist_toks.extend(toks)
            # Keep the most recent item tokens if sequence exceeds max_input_len - 2
            budget = max_input_len - 2
            if len(hist_toks) > budget:
                hist_toks = hist_toks[-budget:]
            seq_ids = [u_tok] + hist_toks + [eos_id]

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


class SemanticCollator:
    def __init__(self, pad_id: int, max_input_len: int = 84, fixed_length: bool = False):
        self.pad_id = pad_id
        self.max_input_len = max_input_len
        self.fixed_length = fixed_length

    def __call__(self, batch: List[dict]) -> dict:
        bsz = len(batch)
        if self.fixed_length:
            max_in = self.max_input_len
        else:
            raw_max = min(self.max_input_len, max(len(b["input_ids"]) for b in batch))
            max_in = min(self.max_input_len, ((raw_max + 15) // 16) * 16)
        max_t = max(len(b["tgt_ids"]) for b in batch)

        input_ids = torch.full((bsz, max_in), self.pad_id, dtype=torch.long)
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


def make_semantic_collate(tokenizer, max_input_len: int = 84, fixed_length: bool = False):
    return SemanticCollator(tokenizer.pad_token_id, max_input_len=max_input_len, fixed_length=fixed_length)


@torch.no_grad()
def eval_semantic_val_loss(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    code_len: int,
) -> float:
    """Fast validation NLL over the semantic code positions for early stopping (zero test leakage)."""
    base = unwrap_model(model)
    was_training = base.training
    base.eval()
    total_nll = 0.0
    total_toks = 0
    for batch in val_loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        out = base(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            use_cache=False,
            return_dict=False,
        )
        logits = out[1][:, :code_len, :].float()
        targets = labels[:, :code_len]
        loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            targets.reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )
        n_valid = int((targets != -100).sum().item())
        total_nll += float(loss.item())
        total_toks += n_valid
    if was_training:
        base.train()
    return total_nll / max(1, total_toks)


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


class TrieConstrainedLogitsProcessor(LogitsProcessor):
    """Batched Trie logits processor using one GPU-to-CPU sync per decode step."""

    def __init__(self, trie: PrefixTrie, start_id: int, eos_id: int, code_len: int):
        self.start_id = start_id
        self.eos_id = eos_id
        self.code_len = code_len
        self._allowed: Dict[Tuple[int, ...], List[int]] = {}

        def _collect(node: dict, prefix: Tuple[int, ...]) -> None:
            if not node:
                return
            self._allowed[prefix] = list(node.keys())
            for tok, child in node.items():
                if child:
                    _collect(child, prefix + (tok,))

        _collect(trie.root, ())
        self._root_tensor: Optional[torch.Tensor] = None

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        seq_len = input_ids.shape[1]
        mask = torch.full_like(scores, float("-inf"))
        if seq_len == 1 and int(input_ids[0, 0].item()) == self.start_id:
            if self._root_tensor is None or self._root_tensor.device != scores.device:
                root_toks = self._allowed.get((), [self.eos_id])
                self._root_tensor = torch.tensor(root_toks, dtype=torch.long, device=scores.device)
            mask.index_copy_(1, self._root_tensor, scores.index_select(1, self._root_tensor))
            # Renormalize after masking so invalid-token logits never dilute beam scores (MSL Customized CBS)
            return F.log_softmax(mask, dim=-1)
        if seq_len >= self.code_len + 1:
            mask[:, self.eos_id] = 0.0
            return mask

        rows = input_ids.cpu().tolist()
        eos_only = [self.eos_id]
        row_idx: List[int] = []
        col_idx: List[int] = []
        for idx, seq in enumerate(rows):
            gen = seq[1:] if (seq and seq[0] == self.start_id) else seq
            allowed = eos_only if len(gen) >= self.code_len else self._allowed.get(tuple(gen), eos_only)
            row_idx.extend([idx] * len(allowed))
            col_idx.extend(allowed)

        if row_idx:
            r_t = torch.tensor(row_idx, dtype=torch.long, device=scores.device)
            c_t = torch.tensor(col_idx, dtype=torch.long, device=scores.device)
            mask[r_t, c_t] = scores[r_t, c_t]
        return F.log_softmax(mask, dim=-1)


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
    trie_processor = LogitsProcessorList(
        [TrieConstrainedLogitsProcessor(catalog_trie, start_id, tokenizer.eos_token_id, code_len)]
    )

    _, eval_bs = effective_sem_batch_sizes(cfg, device)
    ds = SemanticSeqDataset(eval_samples, item_to_codes, item_to_token_ids, tokenizer)
    loader = DataLoader(
        ds,
        batch_size=eval_bs,
        shuffle=False,
        collate_fn=make_semantic_collate(tokenizer, fixed_length=True),
        **dataloader_kwargs(device),
    )

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    predictions: Dict[int, List[int]] = {}
    t0 = time.perf_counter()
    num_beams = cfg.seq_num_beams
    total_batches = max(1, len(loader))
    log_every = max(1, total_batches // 4)

    for b_idx, batch in enumerate(loader, start=1):
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        with autocast_fn():
            out = base.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=code_len + 1,
                num_beams=num_beams,
                num_return_sequences=num_beams,
                logits_processor=trie_processor,
                early_stopping=True,
            )
        beams_cpu = out.view(len(batch["user_id"]), num_beams, -1).cpu().tolist()
        del out, input_ids, attention_mask
        for uid, beams in zip(batch["user_id"], beams_cpu):
            ranked: List[int] = []
            for seq in beams:
                toks = [t for t in seq if t not in (start_id, tokenizer.pad_token_id, tokenizer.eos_token_id)]
                iid = catalog_trie.lookup_item(toks[:code_len])
                if iid is not None:
                    ranked.append(iid)
            predictions[int(uid)] = ranked
        if b_idx % log_every == 0 or b_idx == total_batches:
            elapsed = time.perf_counter() - t0
            print(f"[Infer] {b_idx}/{total_batches} batches ({elapsed:.1f}s)")

    infer_sec = time.perf_counter() - t0
    return predictions, infer_sec
