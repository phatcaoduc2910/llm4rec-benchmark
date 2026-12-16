import gc
import random
import re
import time
from typing import Dict, List, Sequence, Tuple

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, T5ForConditionalGeneration

from ..config import BenchmarkConfig
from ..data_loader import build_seq_samples
from ..evaluator import evaluate_predictions, save_metrics
from ..rqvae import PrefixTrie
from .seq_common import (
    dataloader_kwargs,
    effective_seq_batch_sizes,
    make_amp_helpers,
    make_cosine_warmup_scheduler,
    unwrap_model,
    wrap_multi_gpu,
)


P5_TEMPLATES = [
    "User {u} has interacted with {hist}. Predict the next item:",
    "Given purchase history {hist} of user {u}, recommend the next item:",
    "User {u} previously chose {hist}. Which item comes next?",
    "Sequential recommendation for user {u} with history {hist}:",
    "Based on user {u} sequence {hist}, output the next item ID:",
]


class P5SeqDataset(Dataset):
    """Pre-tokenizes P5 prompt sequences once so training runs at full GPU speed."""

    def __init__(
        self,
        samples: Sequence[Tuple[int, List[int], int]],
        tokenizer,
        is_train: bool = True,
        max_input_len: int = 128,
    ):
        self.user_ids: List[int] = []
        self.input_ids: List[List[int]] = []
        self.tgt_ids: List[List[int]] = []

        src_texts: List[str] = []
        tgt_texts: List[str] = []
        for idx, (uid, hist, target) in enumerate(samples):
            hist_str = ", ".join(f"item_{i}" for i in hist)
            tmpl = P5_TEMPLATES[idx % len(P5_TEMPLATES)] if is_train else P5_TEMPLATES[0]
            self.user_ids.append(uid)
            src_texts.append(tmpl.format(u=uid, hist=hist_str))
            tgt_texts.append(f"item_{target}")

        chunk = 4096
        for start in range(0, len(src_texts), chunk):
            enc = tokenizer(
                src_texts[start : start + chunk],
                truncation=True,
                max_length=max_input_len,
            )
            tgt = tokenizer(
                tgt_texts[start : start + chunk],
                truncation=True,
                max_length=16,
            )
            self.input_ids.extend(enc["input_ids"])
            self.tgt_ids.extend(tgt["input_ids"])

    def __len__(self) -> int:
        return len(self.user_ids)

    def __getitem__(self, idx: int) -> dict:
        return {
            "user_id": self.user_ids[idx],
            "input_ids": self.input_ids[idx],
            "tgt_ids": self.tgt_ids[idx],
        }


class P5Collator:
    def __init__(self, pad_id: int, max_input_len: int = 128, fixed_length: bool = False):
        self.pad_id = pad_id
        self.max_input_len = max_input_len
        self.fixed_length = fixed_length

    def __call__(self, batch: List[dict]) -> dict:
        bsz = len(batch)
        if self.fixed_length:
            max_in = self.max_input_len
        else:
            raw_max = min(self.max_input_len, max(len(b["input_ids"]) for b in batch))
            max_in = min(self.max_input_len, ((raw_max + 31) // 32) * 32)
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
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


def _make_p5_collate(tokenizer, max_input_len: int = 128, fixed_length: bool = False):
    return P5Collator(tokenizer.pad_token_id, max_input_len=max_input_len, fixed_length=fixed_length)


def _parse_p5_item(text: str) -> int:
    m = re.search(r"item_(\d+)", text)
    if m:
        return int(m.group(1))
    m2 = re.search(r"\b(\d+)\b", text)
    return int(m2.group(1)) if m2 else -1


def train_and_eval_p5(dataset: dict, cfg: BenchmarkConfig, constrained_decode: bool = False) -> dict:
    """Train and evaluate P5 (multi-prompt text-to-text T5) on the shared split."""
    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    tokenizer = AutoTokenizer.from_pretrained(cfg.seq_backbone)
    model = T5ForConditionalGeneration.from_pretrained(cfg.seq_backbone).to(device)
    dp_model = wrap_multi_gpu(model, device)

    train_samples = build_seq_samples(
        dataset,
        split="train",
        max_seq_len=cfg.max_seq_len,
        max_windows_per_user=cfg.max_windows_per_user,
    )
    test_samples = build_seq_samples(dataset, split="test", max_seq_len=cfg.max_seq_len)

    train_collate_fn = _make_p5_collate(tokenizer, fixed_length=False)
    eval_collate_fn = _make_p5_collate(tokenizer, fixed_length=True)
    train_bs, eval_bs = effective_seq_batch_sizes(cfg, device)
    dl_kw = dataloader_kwargs(device)
    train_loader = DataLoader(
        P5SeqDataset(train_samples, tokenizer, is_train=True),
        batch_size=train_bs,
        shuffle=True,
        drop_last=len(train_samples) >= train_bs,
        collate_fn=train_collate_fn,
        **dl_kw,
    )
    test_loader = DataLoader(
        P5SeqDataset(test_samples, tokenizer, is_train=False),
        batch_size=eval_bs,
        shuffle=False,
        collate_fn=eval_collate_fn,
        **dl_kw,
    )

    epochs = cfg.effective_epochs(cfg.p5_epochs)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.p5_lr, weight_decay=1e-2)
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
        print(f"[P5] Epoch {epoch + 1}/{epochs} - loss: {avg_loss:.4f}")
    train_sec = time.perf_counter() - t0
    del opt, sched, train_loader
    gc.collect()

    base = unwrap_model(dp_model)
    prefix_fn = None
    if constrained_decode:
        item_seqs = {}
        for iid in range(1, int(dataset["num_items"]) + 1):
            toks = tokenizer.encode(f"item_{iid}", add_special_tokens=False)
            item_seqs[iid] = toks
        trie = PrefixTrie.from_item_token_seqs(item_seqs, eos_token_id=tokenizer.eos_token_id)
        start_id = base.config.decoder_start_token_id

        def prefix_fn(batch_id: int, input_ids: torch.Tensor) -> List[int]:
            gen = input_ids.tolist()
            if gen and gen[0] == start_id:
                gen = gen[1:]
            allowed = trie.allowed_next(gen)
            return allowed if allowed else [tokenizer.eos_token_id]

    base.eval()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    predictions: Dict[int, List[int]] = {}
    total_beams = 0
    invalid_beams = 0
    num_items = int(dataset["num_items"])

    t_inf = time.perf_counter()
    total_batches = max(1, len(test_loader))
    log_every = max(1, total_batches // 4)
    with torch.no_grad():
        for b_idx, batch in enumerate(test_loader, start=1):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            with autocast_fn():
                out = base.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=10,
                    num_beams=cfg.seq_num_beams,
                    num_return_sequences=cfg.seq_num_beams,
                    prefix_allowed_tokens_fn=prefix_fn,
                    early_stopping=True,
                )
            decoded = tokenizer.batch_decode(out.cpu(), skip_special_tokens=True)
            del out, input_ids, attention_mask
            for idx, uid in enumerate(batch["user_id"]):
                chunk = decoded[idx * cfg.seq_num_beams : (idx + 1) * cfg.seq_num_beams]
                ranked: List[int] = []
                for text in chunk:
                    total_beams += 1
                    iid = _parse_p5_item(text)
                    if 1 <= iid <= num_items:
                        ranked.append(iid)
                    else:
                        invalid_beams += 1
                predictions[int(uid)] = ranked
            if b_idx % log_every == 0 or b_idx == total_batches:
                elapsed = time.perf_counter() - t_inf
                print(f"[P5 Infer] {b_idx}/{total_batches} batches ({elapsed:.1f}s)")
    infer_sec = time.perf_counter() - t_inf

    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
    metrics = evaluate_predictions(
        model_name="P5",
        predictions=predictions,
        dataset=dataset,
        split="test",
        train_time_sec=train_sec,
        infer_time_sec=infer_sec,
        peak_vram_mb=peak_mb,
        extra_meta={
            "backbone": cfg.seq_backbone,
            "epochs": epochs,
            "constrained_decode": constrained_decode,
            "invalid_beam_rate": round(invalid_beams / max(1, total_beams), 6),
        },
    )
    save_metrics(metrics, cfg.dataset_output_dir())
    return metrics
