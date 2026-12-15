import time
from typing import Dict, List, Sequence, Tuple

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, T5ForConditionalGeneration

from ..config import BenchmarkConfig
from ..rqvae import PrefixTrie, collect_semantic_vocab, semantic_id_to_tokens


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
    def __init__(
        self,
        samples: Sequence[Tuple[int, List[int], int]],
        item_to_codes: Dict[int, List[int]],
        item_to_token_ids: Dict[int, List[int]],
        tokenizer,
        max_input_len: int = 160,
    ):
        self.samples = list(samples)
        self.item_to_codes = item_to_codes
        self.item_to_token_ids = item_to_token_ids
        self.tokenizer = tokenizer
        self.max_input_len = max_input_len

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        uid, hist, target = self.samples[idx]
        src_text = format_semantic_history(uid, hist, self.item_to_codes)
        tgt_ids = self.item_to_token_ids[target] + [self.tokenizer.eos_token_id]
        return {
            "user_id": uid,
            "target_item": target,
            "src_text": src_text,
            "tgt_ids": tgt_ids,
        }


def make_semantic_collate(tokenizer, max_input_len: int = 160):
    def collate(batch: List[dict]) -> dict:
        enc = tokenizer(
            [b["src_text"] for b in batch],
            padding=True,
            truncation=True,
            max_length=max_input_len,
            return_tensors="pt",
        )
        max_t = max(len(b["tgt_ids"]) for b in batch)
        labels = torch.full((len(batch), max_t), -100, dtype=torch.long)
        for i, b in enumerate(batch):
            seq = b["tgt_ids"]
            labels[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        return {
            "user_id": [b["user_id"] for b in batch],
            "target_item": torch.tensor([b["target_item"] for b in batch], dtype=torch.long),
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "labels": labels,
        }

    return collate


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
    model.eval()
    code_len = len(next(iter(item_to_token_ids.values())))
    start_id = model.config.decoder_start_token_id

    def prefix_allowed_tokens_fn(batch_id: int, input_ids: torch.Tensor) -> List[int]:
        # input_ids starts with decoder_start_token_id
        generated = input_ids.tolist()
        if generated and generated[0] == start_id:
            generated = generated[1:]
        if len(generated) >= code_len:
            return [tokenizer.eos_token_id]
        allowed = catalog_trie.allowed_next(generated)
        return allowed if allowed else [tokenizer.eos_token_id]

    ds = SemanticSeqDataset(eval_samples, item_to_codes, item_to_token_ids, tokenizer)
    loader = DataLoader(
        ds,
        batch_size=cfg.seq_eval_batch_size,
        shuffle=False,
        collate_fn=make_semantic_collate(tokenizer),
    )

    predictions: Dict[int, List[int]] = {}
    t0 = time.perf_counter()
    num_beams = cfg.seq_num_beams

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        out = model.generate(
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
