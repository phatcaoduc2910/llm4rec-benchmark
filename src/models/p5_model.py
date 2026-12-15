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


P5_TEMPLATES = [
    "User {u} has interacted with {hist}. Predict the next item:",
    "Given purchase history {hist} of user {u}, recommend the next item:",
    "User {u} previously chose {hist}. Which item comes next?",
    "Sequential recommendation for user {u} with history {hist}:",
    "Based on user {u} sequence {hist}, output the next item ID:",
]


class P5SeqDataset(Dataset):
    def __init__(
        self,
        samples: Sequence[Tuple[int, List[int], int]],
        is_train: bool = True,
    ):
        self.samples = list(samples)
        self.is_train = is_train

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        uid, hist, target = self.samples[idx]
        hist_str = ", ".join(f"item_{i}" for i in hist)
        tmpl = random.choice(P5_TEMPLATES) if self.is_train else P5_TEMPLATES[0]
        return {
            "user_id": uid,
            "src_text": tmpl.format(u=uid, hist=hist_str),
            "tgt_text": f"item_{target}",
        }


def _make_p5_collate(tokenizer, max_input_len: int = 160):
    def collate(batch: List[dict]) -> dict:
        enc = tokenizer(
            [b["src_text"] for b in batch],
            padding=True,
            truncation=True,
            max_length=max_input_len,
            return_tensors="pt",
        )
        tgt = tokenizer(
            [b["tgt_text"] for b in batch],
            padding=True,
            truncation=True,
            max_length=16,
            return_tensors="pt",
        )
        labels = tgt["input_ids"]
        labels[labels == tokenizer.pad_token_id] = -100
        return {
            "user_id": [b["user_id"] for b in batch],
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "labels": labels,
        }

    return collate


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

    train_samples = build_seq_samples(
        dataset,
        split="train",
        max_seq_len=cfg.max_seq_len,
        max_windows_per_user=cfg.max_windows_per_user,
    )
    test_samples = build_seq_samples(dataset, split="test", max_seq_len=cfg.max_seq_len)

    collate_fn = _make_p5_collate(tokenizer)
    train_loader = DataLoader(
        P5SeqDataset(train_samples, is_train=True),
        batch_size=cfg.seq_batch_size,
        shuffle=True,
        collate_fn=collate_fn,
    )
    test_loader = DataLoader(
        P5SeqDataset(test_samples, is_train=False),
        batch_size=cfg.seq_eval_batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.seq_lr, weight_decay=1e-2)
    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())
    epochs = cfg.effective_epochs(cfg.p5_epochs)

    t0 = time.perf_counter()
    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for batch in train_loader:
            opt.zero_grad()
            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                out = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                    labels=batch["labels"].to(device),
                )
                loss = out.loss
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total_loss += float(loss.item())
        avg_loss = total_loss / max(1, len(train_loader))
        print(f"[P5] Epoch {epoch + 1}/{epochs} - loss: {avg_loss:.4f}")
    train_sec = time.perf_counter() - t0

    prefix_fn = None
    if constrained_decode:
        item_seqs = {}
        for iid in range(1, int(dataset["num_items"]) + 1):
            toks = tokenizer.encode(f"item_{iid}", add_special_tokens=False)
            item_seqs[iid] = toks
        trie = PrefixTrie.from_item_token_seqs(item_seqs, eos_token_id=tokenizer.eos_token_id)
        start_id = model.config.decoder_start_token_id

        def prefix_fn(batch_id: int, input_ids: torch.Tensor) -> List[int]:
            gen = input_ids.tolist()
            if gen and gen[0] == start_id:
                gen = gen[1:]
            allowed = trie.allowed_next(gen)
            return allowed if allowed else [tokenizer.eos_token_id]

    model.eval()
    predictions: Dict[int, List[int]] = {}
    total_beams = 0
    invalid_beams = 0
    num_items = int(dataset["num_items"])

    t_inf = time.perf_counter()
    with torch.no_grad():
        for batch in test_loader:
            out = model.generate(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                max_new_tokens=10,
                num_beams=cfg.seq_num_beams,
                num_return_sequences=cfg.seq_num_beams,
                prefix_allowed_tokens_fn=prefix_fn,
                early_stopping=True,
            )
            decoded = tokenizer.batch_decode(out, skip_special_tokens=True)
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
