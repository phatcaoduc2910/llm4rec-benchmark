import json
import random
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import BenchmarkConfig
from ..evaluator import evaluate_predictions, save_metrics


def _build_norm_adj(num_users: int, num_items: int, train_seqs: Dict[str, List[int]]) -> torch.Tensor:
    """Normalized bipartite adjacency matrix D^{-1/2} A D^{-1/2} for LightGCN."""
    rows, cols = [], []
    for uid_str, items in train_seqs.items():
        u = int(uid_str)
        for iid in items:
            # 0-based item index inside graph
            i_idx = num_users + (int(iid) - 1)
            rows.append(u)
            cols.append(i_idx)
            rows.append(i_idx)
            cols.append(u)

    n_nodes = num_users + num_items
    vals = np.ones(len(rows), dtype=np.float32)
    adj = sp.coo_matrix((vals, (rows, cols)), shape=(n_nodes, n_nodes), dtype=np.float32)
    deg = np.array(adj.sum(axis=1)).flatten()
    d_inv_sqrt = np.power(np.maximum(deg, 1e-8), -0.5)
    d_mat = sp.diags(d_inv_sqrt)
    norm_adj = (d_mat @ adj @ d_mat).tocoo()

    indices = torch.from_numpy(np.vstack([norm_adj.row, norm_adj.col]).astype(np.int64))
    values = torch.from_numpy(norm_adj.data.astype(np.float32))
    return torch.sparse_coo_tensor(indices, values, size=(n_nodes, n_nodes)).coalesce()


class BaseLightGCN(nn.Module):
    def __init__(self, num_users: int, num_items: int, dim: int = 64, layers: int = 2):
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.layers = layers
        self.user_emb = nn.Embedding(num_users, dim)
        self.item_emb = nn.Embedding(num_items, dim)
        nn.init.xavier_uniform_(self.user_emb.weight)
        nn.init.xavier_uniform_(self.item_emb.weight)

    def propagate(self, adj: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        ego = torch.cat([self.user_emb.weight, self.item_emb.weight], dim=0)
        all_layers = [ego]
        cur = ego
        for _ in range(self.layers):
            cur = torch.sparse.mm(adj, cur)
            all_layers.append(cur)
        final = torch.stack(all_layers, dim=0).mean(dim=0)
        return final[: self.num_users], final[self.num_users :]


def _train_base_candidates(
    dataset: dict,
    cfg: BenchmarkConfig,
    device: torch.device,
) -> Dict[int, List[int]]:
    """Train a lightweight LightGCN to build per-user candidate item pools (LLMRec Sec. 3.1)."""
    num_users = int(dataset["num_users"])
    num_items = int(dataset["num_items"])
    train_seqs = dataset["train_seqs"]
    adj = _build_norm_adj(num_users, num_items, train_seqs).to(device)

    pairs = [(int(u), int(i) - 1) for u, seq in train_seqs.items() for i in seq]
    user_seen = {int(u): {int(i) - 1 for i in seq} for u, seq in train_seqs.items()}

    model = BaseLightGCN(num_users, num_items, dim=cfg.llmrec_embed_dim, layers=cfg.llmrec_gcn_layers).to(
        device
    )
    opt = torch.optim.Adam(model.parameters(), lr=cfg.llmrec_lr)
    epochs = 4 if cfg.smoke_test else 20

    model.train()
    for _ in range(epochs):
        random.shuffle(pairs)
        for start in range(0, len(pairs), cfg.llmrec_batch_size):
            chunk = pairs[start : start + cfg.llmrec_batch_size]
            us = torch.tensor([x[0] for x in chunk], dtype=torch.long, device=device)
            pos = torch.tensor([x[1] for x in chunk], dtype=torch.long, device=device)
            neg = torch.randint(0, num_items, (len(chunk),), device=device)

            opt.zero_grad()
            u_e, i_e = model.propagate(adj)
            p_sc = (u_e[us] * i_e[pos]).sum(dim=-1)
            n_sc = (u_e[us] * i_e[neg]).sum(dim=-1)
            loss = -F.logsigmoid(p_sc - n_sc).mean() + 1e-4 * (
                model.user_emb(us).pow(2).mean() + model.item_emb(pos).pow(2).mean()
            )
            loss.backward()
            opt.step()

    model.eval()
    candidates: Dict[int, List[int]] = {}
    k = min(cfg.llmrec_candidate_k, num_items)
    with torch.no_grad():
        u_e, i_e = model.propagate(adj)
        for start in range(0, num_users, 512):
            end = min(num_users, start + 512)
            scores = u_e[start:end] @ i_e.t()
            for offset, u in enumerate(range(start, end)):
                seen = user_seen[u]
                if seen:
                    scores[offset, list(seen)] = -1e9
            topk = torch.topk(scores, k=k, dim=-1).indices.cpu().tolist()
            for offset, u in enumerate(range(start, end)):
                candidates[u] = [i + 1 for i in topk[offset]]
    return candidates


def _batched_llm_generate(
    llm,
    tokenizer,
    prompts: List[str],
    batch_size: int = 16,
    max_new_tokens: int = 48,
    label: str = "LLM",
) -> List[str]:
    outputs: List[str] = []
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    total = len(prompts)
    total_batches = max(1, (total + batch_size - 1) // batch_size)
    log_every = max(1, total_batches // 5)
    t0 = time.perf_counter()

    for b_idx, start in enumerate(range(0, total, batch_size), start=1):
        batch_prompts = prompts[start : start + batch_size]
        enc = tokenizer(
            batch_prompts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        ).to(llm.device)
        with torch.no_grad():
            gen = llm.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        prompt_len = enc["input_ids"].shape[1]
        texts = tokenizer.batch_decode(gen[:, prompt_len:].cpu(), skip_special_tokens=True)
        del gen, enc
        outputs.extend(t.strip() for t in texts)
        if b_idx % log_every == 0 or b_idx == total_batches:
            print(f"[LLMRec:{label}] {b_idx}/{total_batches} batches ({time.perf_counter() - t0:.1f}s)")
    return outputs


def _parse_pos_neg_pair(text: str, candidates: List[int]) -> Tuple[int, int]:
    nums = [int(x) for x in re.findall(r"\b(\d+)\b", text)]
    cand_set = set(candidates)
    valid = [n for n in nums if n in cand_set]
    if len(valid) >= 2 and valid[0] != valid[1]:
        return valid[0], valid[1]
    if len(valid) == 1:
        other = next((c for c in candidates if c != valid[0]), candidates[-1])
        return valid[0], other
    return candidates[0], candidates[-1]


def generate_llmrec_augmentations(
    dataset: dict,
    item_embeddings: np.ndarray,
    cfg: BenchmarkConfig,
    use_open_llm: bool = True,
) -> Tuple[List[Tuple[int, int, int]], np.ndarray, np.ndarray]:
    """Generate and cache LLMRec's 3 augmentations (BPR edges, item attributes, user profiles)."""
    art_dir = cfg.dataset_artifact_dir() / "llmrec_aug"
    art_dir.mkdir(parents=True, exist_ok=True)
    triples_path = art_dir / "aug_bpr_triples.json"
    item_aug_path = art_dir / "aug_item_emb.npy"
    user_aug_path = art_dir / "aug_user_emb.npy"

    if triples_path.exists() and item_aug_path.exists() and user_aug_path.exists():
        triples = [tuple(x) for x in json.loads(triples_path.read_text(encoding="utf-8"))]
        return triples, np.load(item_aug_path), np.load(user_aug_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    candidates = _train_base_candidates(dataset, cfg, device)
    num_users = int(dataset["num_users"])
    num_items = int(dataset["num_items"])
    item_texts = dataset["item_texts"]
    train_seqs = dataset["train_seqs"]

    # Fast deterministic fallback for CPU smoke tests when open LLM is disabled
    if not use_open_llm:
        triples: List[Tuple[int, int, int]] = []
        aug_user_emb = np.zeros((num_users, item_embeddings.shape[1]), dtype=np.float32)
        for u in range(num_users):
            hist = train_seqs[str(u)]
            if hist:
                prof = item_embeddings[hist].mean(axis=0)
                norm = np.linalg.norm(prof) + 1e-8
                aug_user_emb[u] = prof / norm
            cands = candidates[u]
            if len(cands) >= 2:
                sims = item_embeddings[cands] @ aug_user_emb[u]
                pos_i = cands[int(np.argmax(sims))]
                neg_i = cands[int(np.argmin(sims))]
                if pos_i != neg_i:
                    triples.append((u, pos_i, neg_i))
        aug_item_emb = item_embeddings.copy()
        triples_path.write_text(json.dumps(triples), encoding="utf-8")
        np.save(item_aug_path, aug_item_emb)
        np.save(user_aug_path, aug_user_emb)
        return triples, aug_item_emb, aug_user_emb

    from sentence_transformers import SentenceTransformer
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(cfg.llmrec_llm_model)
    total_gb = (
        torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        if torch.cuda.is_available()
        else 0.0
    )
    use_bf16_large = bool(
        torch.cuda.is_available()
        and total_gb >= 20.0
        and hasattr(torch.cuda, "is_bf16_supported")
        and torch.cuda.is_bf16_supported()
    )
    if total_gb >= 35.0:
        aug_bs = max(cfg.llmrec_aug_batch_size, 128)
    elif total_gb >= 20.0:
        aug_bs = max(cfg.llmrec_aug_batch_size, 64)
    else:
        aug_bs = cfg.llmrec_aug_batch_size

    load_kwargs = {"device_map": "auto"}
    if use_bf16_large:
        load_kwargs["torch_dtype"] = torch.bfloat16
    elif cfg.llmrec_use_4bit and torch.cuda.is_available():
        from transformers import BitsAndBytesConfig

        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )
    else:
        load_kwargs["torch_dtype"] = torch.float16 if torch.cuda.is_available() else torch.float32

    llm = AutoModelForCausalLM.from_pretrained(cfg.llmrec_llm_model, **load_kwargs)
    llm.eval()

    # 1) Candidate-pool BPR edge sampling (Eq. 3) + 2) User profiling (Eq. 4)
    edge_prompts: List[str] = []
    profile_prompts: List[str] = []
    for u in range(num_users):
        hist_ids = train_seqs[str(u)][-8:]
        hist_desc = "; ".join(item_texts[str(i)]["title"][:60] for i in hist_ids)
        cand_desc = "; ".join(f"{c}: {item_texts[str(c)]['title'][:50]}" for c in candidates[u])
        edge_prompts.append(
            f"User history: {hist_desc}.\n"
            f"Candidates: {cand_desc}.\n"
            "Pick ONE candidate ID the user is most likely to like and ONE least likely. "
            "Reply strictly as: POS=<id> NEG=<id>"
        )
        profile_prompts.append(
            f"User interacted with: {hist_desc}.\n"
            "Summarize this user's stable taste, preferred genres/brands, and style in 1 short sentence:"
        )

    edge_resps = _batched_llm_generate(
        llm, tok, edge_prompts, batch_size=aug_bs, max_new_tokens=24, label="edges"
    )
    triples = []
    for u, resp in enumerate(edge_resps):
        pos_i, neg_i = _parse_pos_neg_pair(resp, candidates[u])
        if pos_i != neg_i:
            triples.append((u, pos_i, neg_i))

    user_profiles = _batched_llm_generate(
        llm, tok, profile_prompts, batch_size=aug_bs, max_new_tokens=48, label="profiles"
    )

    # 3) Item attribute enhancement (Eq. 4)
    item_prompts = [
        f"Item: {item_texts[str(i)]['text'][:200]}.\n"
        "List key semantic attributes (category, style, target audience) in 1 concise sentence:"
        for i in range(1, num_items + 1)
    ]
    item_attrs = _batched_llm_generate(
        llm, tok, item_prompts, batch_size=aug_bs, max_new_tokens=48, label="items"
    )

    del llm
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Encode LLM-generated texts into one unified semantic embedding space
    sbert = SentenceTransformer(cfg.sbert_model, device="cuda" if torch.cuda.is_available() else "cpu")
    aug_user_emb = sbert.encode(
        user_profiles, batch_size=256, normalize_embeddings=True, convert_to_numpy=True
    ).astype(np.float32)
    aug_item_raw = sbert.encode(
        item_attrs, batch_size=256, normalize_embeddings=True, convert_to_numpy=True
    ).astype(np.float32)
    aug_item_emb = np.zeros((num_items + 1, aug_item_raw.shape[1]), dtype=np.float32)
    aug_item_emb[1:] = aug_item_raw

    triples_path.write_text(json.dumps(triples), encoding="utf-8")
    np.save(item_aug_path, aug_item_emb)
    np.save(user_aug_path, aug_user_emb)
    return triples, aug_item_emb, aug_user_emb


class LLMRecNet(nn.Module):
    """LightGCN + augmented semantic projection + collaborative context injection + MAE."""

    def __init__(
        self,
        num_users: int,
        num_items: int,
        raw_item_dim: int,
        aug_item_dim: int,
        aug_user_dim: int,
        embed_dim: int = 64,
        gcn_layers: int = 2,
    ):
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.gcn_layers = gcn_layers
        self.user_emb = nn.Embedding(num_users, embed_dim)
        self.item_emb = nn.Embedding(num_items, embed_dim)
        nn.init.xavier_uniform_(self.user_emb.weight)
        nn.init.xavier_uniform_(self.item_emb.weight)

        self.raw_item_proj = nn.Sequential(nn.Dropout(0.1), nn.Linear(raw_item_dim, embed_dim))
        self.aug_item_proj = nn.Sequential(nn.Dropout(0.1), nn.Linear(aug_item_dim, embed_dim))
        self.aug_user_proj = nn.Sequential(nn.Dropout(0.1), nn.Linear(aug_user_dim, embed_dim))

        # MAE decoder reconstructing original augmented semantic features (Eq. 8)
        self.mae_item_dec = nn.Linear(embed_dim, aug_item_dim)
        self.mae_user_dec = nn.Linear(embed_dim, aug_user_dim)

    def _lightgcn(self, adj: torch.Tensor, u0: torch.Tensor, i0: torch.Tensor):
        ego = torch.cat([u0, i0], dim=0)
        outs = [ego]
        cur = ego
        for _ in range(self.gcn_layers):
            cur = torch.sparse.mm(adj, cur)
            outs.append(cur)
        final = torch.stack(outs, dim=0).mean(dim=0)
        return final[: self.num_users], final[self.num_users :]

    def forward_embeddings(
        self,
        adj: torch.Tensor,
        raw_item_feat: torch.Tensor,
        aug_item_feat: torch.Tensor,
        aug_user_feat: torch.Tensor,
        mae_mask_ratio: float = 0.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Step 1: Collaborative propagation on ID embeddings
        u_id, i_id = self._lightgcn(adj, self.user_emb.weight, self.item_emb.weight)

        # Step 2: Optional random node feature masking for MAE robustification (Eq. 8)
        mae_loss = torch.tensor(0.0, device=u_id.device)
        if mae_mask_ratio > 0.0 and self.training:
            i_mask = torch.rand(self.num_items, 1, device=u_id.device) < mae_mask_ratio
            u_mask = torch.rand(self.num_users, 1, device=u_id.device) < mae_mask_ratio
            masked_i = aug_item_feat.masked_fill(i_mask, 0.0)
            masked_u = aug_user_feat.masked_fill(u_mask, 0.0)
        else:
            i_mask = None
            u_mask = None
            masked_i = aug_item_feat
            masked_u = aug_user_feat

        # Step 3: Semantic projection + collaborative context injection via graph propagation
        i_sem = F.normalize(self.raw_item_proj(raw_item_feat) + self.aug_item_proj(masked_i), dim=-1)
        u_sem = F.normalize(self.aug_user_proj(masked_u), dim=-1)
        u_ctx, i_ctx = self._lightgcn(adj, u_sem, i_sem)

        if i_mask is not None and i_mask.any():
            i_rec = self.mae_item_dec(i_ctx[i_mask.squeeze(-1)])
            i_tgt = aug_item_feat[i_mask.squeeze(-1)]
            mae_i = (1.0 - F.cosine_similarity(i_rec, i_tgt, dim=-1)).mean()
        else:
            mae_i = torch.tensor(0.0, device=u_id.device)

        if u_mask is not None and u_mask.any():
            u_rec = self.mae_user_dec(u_ctx[u_mask.squeeze(-1)])
            u_tgt = aug_user_feat[u_mask.squeeze(-1)]
            mae_u = (1.0 - F.cosine_similarity(u_rec, u_tgt, dim=-1)).mean()
        else:
            mae_u = torch.tensor(0.0, device=u_id.device)

        mae_loss = mae_i + mae_u
        h_u = u_id + 0.5 * u_ctx
        h_i = i_id + 0.5 * i_ctx
        return h_u, h_i, mae_loss


def pruned_bpr_loss(
    pos_scores: torch.Tensor,
    neg_scores: torch.Tensor,
    prune_ratio: float,
) -> torch.Tensor:
    """BPR Noise Pruning (LLMRec Eq. 7 / main.py): drop noisy fraction w4 before averaging."""
    per_sample_logsig = F.logsigmoid(pos_scores - neg_scores)
    if prune_ratio <= 0.0 or per_sample_logsig.numel() < 4:
        return -per_sample_logsig.mean()
    keep = max(1, int(per_sample_logsig.numel() * (1.0 - prune_ratio)))
    # Follow HKUDS/LLMRec prune_loss: sort logsigmoid ascending and retain first (1 - w4)
    sorted_vals, _ = torch.sort(per_sample_logsig, descending=False)
    return -sorted_vals[:keep].mean()


def train_and_eval_llmrec(
    dataset: dict,
    item_embeddings: np.ndarray,
    cfg: BenchmarkConfig,
    use_open_llm: bool = True,
) -> dict:
    """End-to-end LLMRec pipeline evaluated on the exact same leave-one-out split."""
    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    aug_triples, aug_item_emb, aug_user_emb = generate_llmrec_augmentations(
        dataset, item_embeddings, cfg, use_open_llm=use_open_llm
    )

    num_users = int(dataset["num_users"])
    num_items = int(dataset["num_items"])
    train_seqs = dataset["train_seqs"]
    val_targets = dataset["val_targets"]

    adj = _build_norm_adj(num_users, num_items, train_seqs).to(device)
    raw_i_t = torch.from_numpy(item_embeddings[1:].astype(np.float32)).to(device)
    aug_i_t = torch.from_numpy(aug_item_emb[1:].astype(np.float32)).to(device)
    aug_u_t = torch.from_numpy(aug_user_emb.astype(np.float32)).to(device)

    train_pairs = [(int(u), int(i) - 1) for u, seq in train_seqs.items() for i in seq]
    aug_pairs_0 = [(u, p - 1, n - 1) for (u, p, n) in aug_triples if 1 <= p <= num_items and 1 <= n <= num_items]

    model = LLMRecNet(
        num_users=num_users,
        num_items=num_items,
        raw_item_dim=raw_i_t.shape[1],
        aug_item_dim=aug_i_t.shape[1],
        aug_user_dim=aug_u_t.shape[1],
        embed_dim=cfg.llmrec_embed_dim,
        gcn_layers=cfg.llmrec_gcn_layers,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.llmrec_lr, weight_decay=1e-4)
    epochs = cfg.effective_epochs(cfg.llmrec_epochs)

    model.train()
    for epoch in range(epochs):
        random.shuffle(train_pairs)
        total_loss = 0.0
        n_steps = 0
        for start in range(0, len(train_pairs), cfg.llmrec_batch_size):
            chunk = train_pairs[start : start + cfg.llmrec_batch_size]
            us = torch.tensor([x[0] for x in chunk], dtype=torch.long, device=device)
            pos = torch.tensor([x[1] for x in chunk], dtype=torch.long, device=device)
            neg = torch.randint(0, num_items, (len(chunk),), device=device)

            opt.zero_grad()
            h_u, h_i, mae_loss = model.forward_embeddings(
                adj, raw_i_t, aug_i_t, aug_u_t, mae_mask_ratio=cfg.llmrec_mae_mask_ratio
            )
            pos_sc = (h_u[us] * h_i[pos]).sum(dim=-1)
            neg_sc = (h_u[us] * h_i[neg]).sum(dim=-1)
            bpr_orig = pruned_bpr_loss(pos_sc, neg_sc, prune_ratio=cfg.llmrec_prune_ratio)

            if aug_pairs_0:
                aug_sample = random.sample(aug_pairs_0, k=min(len(aug_pairs_0), len(chunk)))
                au = torch.tensor([x[0] for x in aug_sample], dtype=torch.long, device=device)
                ap = torch.tensor([x[1] for x in aug_sample], dtype=torch.long, device=device)
                an = torch.tensor([x[2] for x in aug_sample], dtype=torch.long, device=device)
                bpr_aug = pruned_bpr_loss(
                    (h_u[au] * h_i[ap]).sum(dim=-1),
                    (h_u[au] * h_i[an]).sum(dim=-1),
                    prune_ratio=cfg.llmrec_prune_ratio,
                )
            else:
                bpr_aug = torch.tensor(0.0, device=device)

            reg = (
                model.user_emb(us).pow(2).mean()
                + model.item_emb(pos).pow(2).mean()
                + model.item_emb(neg).pow(2).mean()
            )
            loss = (
                bpr_orig
                + cfg.llmrec_aug_bpr_weight * bpr_aug
                + cfg.llmrec_mae_weight * mae_loss
                + cfg.llmrec_reg_weight * reg
            )
            loss.backward()
            opt.step()
            total_loss += float(loss.item())
            n_steps += 1
        if (epoch + 1) % max(1, epochs // 5) == 0 or epoch == epochs - 1:
            print(f"[LLMRec] Epoch {epoch + 1}/{epochs} - loss: {total_loss / max(1, n_steps):.4f}")
    train_sec = time.perf_counter() - t0

    # Full-catalog top-20 ranking on test split (masking train + val seen items)
    model.eval()
    predictions: Dict[int, List[int]] = {}
    t_inf = time.perf_counter()
    with torch.no_grad():
        h_u, h_i, _ = model.forward_embeddings(adj, raw_i_t, aug_i_t, aug_u_t, mae_mask_ratio=0.0)
        for start in range(0, num_users, 512):
            end = min(num_users, start + 512)
            scores = h_u[start:end] @ h_i.t()
            for offset, u in enumerate(range(start, end)):
                seen = {int(x) - 1 for x in train_seqs[str(u)]}
                seen.add(int(val_targets[str(u)]) - 1)
                scores[offset, list(seen)] = -1e9
            topk = torch.topk(scores, k=min(20, num_items), dim=-1).indices.cpu().tolist()
            for offset, u in enumerate(range(start, end)):
                predictions[u] = [i + 1 for i in topk[offset]]
    infer_sec = time.perf_counter() - t_inf

    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
    metrics = evaluate_predictions(
        model_name="LLMRec",
        predictions=predictions,
        dataset=dataset,
        split="test",
        train_time_sec=train_sec,
        infer_time_sec=infer_sec,
        peak_vram_mb=peak_mb,
        extra_meta={
            "llm_augmentor": cfg.llmrec_llm_model if use_open_llm else "semantic_fallback",
            "aug_bpr_triples": len(aug_pairs_0),
            "prune_ratio": cfg.llmrec_prune_ratio,
            "mae_mask_ratio": cfg.llmrec_mae_mask_ratio,
            "note": "Non-sequential Graph CF trained on the same train split without sequence order.",
        },
    )
    save_metrics(metrics, cfg.dataset_output_dir())
    return metrics
