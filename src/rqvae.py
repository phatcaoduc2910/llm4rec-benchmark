import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from .config import BenchmarkConfig

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset
except ImportError:
    torch = None
    nn = None
    F = None


class PrefixTrie:
    """Valid-sequence prefix trie shared by TIGER inference, MSL loss, and CFlower DAG."""

    def __init__(self, eos_token_id: Optional[int] = None) -> None:
        self.root: dict = {}
        self.eos_token_id = eos_token_id
        self.code_to_item: Dict[Tuple[int, ...], int] = {}

    def insert(self, token_seq: Sequence[int], item_id: Optional[int] = None) -> None:
        node = self.root
        for tok in token_seq:
            tok_int = int(tok)
            if tok_int not in node:
                node[tok_int] = {}
            node = node[tok_int]
        if self.eos_token_id is not None:
            node[self.eos_token_id] = {}
        if item_id is not None:
            self.code_to_item[tuple(int(t) for t in token_seq)] = int(item_id)

    def allowed_next(self, prefix: Sequence[int]) -> List[int]:
        node = self.root
        for tok in prefix:
            tok_int = int(tok)
            if tok_int not in node:
                return [self.eos_token_id] if self.eos_token_id is not None else []
            node = node[tok_int]
        if not node and self.eos_token_id is not None:
            return [self.eos_token_id]
        return list(node.keys())

    def lookup_item(self, token_seq: Sequence[int]) -> Optional[int]:
        return self.code_to_item.get(tuple(int(t) for t in token_seq))

    @classmethod
    def from_item_token_seqs(
        cls,
        item_to_tokens: Dict[int, List[int]],
        eos_token_id: Optional[int] = None,
    ) -> "PrefixTrie":
        trie = cls(eos_token_id=eos_token_id)
        for iid, seq in item_to_tokens.items():
            trie.insert(seq, item_id=iid)
        return trie


def semantic_id_to_tokens(codes: Sequence[int]) -> List[str]:
    prefixes = ["a", "b", "c", "d", "e", "f"]
    return [f"<{prefixes[lvl]}_{int(c)}>" for lvl, c in enumerate(codes)]


def collect_semantic_vocab(item_to_codes: Dict[int, List[int]]) -> List[str]:
    toks: Set[str] = set()
    for codes in item_to_codes.values():
        toks.update(semantic_id_to_tokens(codes))
    return sorted(toks)


def encode_item_texts(dataset: dict, cfg: BenchmarkConfig) -> np.ndarray:
    """Encode item text metadata into L2-normalized dense vectors."""
    art_dir = cfg.dataset_artifact_dir()
    emb_path = art_dir / "item_embeddings.npy"
    if emb_path.exists():
        return np.load(emb_path)

    from sentence_transformers import SentenceTransformer

    num_items = int(dataset["num_items"])
    texts = [dataset["item_texts"][str(i)]["text"] for i in range(1, num_items + 1)]
    device = "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"
    model = SentenceTransformer(cfg.sbert_model, device=device)
    emb = model.encode(
        texts,
        batch_size=256,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)

    # Row 0 is zero padding so row i aligns directly with 1-indexed item_id i
    padded = np.zeros((num_items + 1, emb.shape[1]), dtype=np.float32)
    padded[1:] = emb
    np.save(emb_path, padded)
    return padded


if nn is not None:

    class ResidualQuantizer(nn.Module):
        def __init__(self, num_levels: int, codebook_size: int, latent_dim: int, beta: float = 0.25):
            super().__init__()
            self.num_levels = num_levels
            self.codebook_size = codebook_size
            self.latent_dim = latent_dim
            self.beta = beta
            self.codebooks = nn.ModuleList(
                [nn.Embedding(codebook_size, latent_dim) for _ in range(num_levels)]
            )
            for cb in self.codebooks:
                nn.init.uniform_(cb.weight, -1.0 / codebook_size, 1.0 / codebook_size)

        @torch.no_grad()
        def kmeans_init(self, z: torch.Tensor, iters: int = 15) -> None:
            residual = z.detach().clone()
            for cb in self.codebooks:
                n = residual.shape[0]
                k = min(self.codebook_size, n)
                perm = torch.randperm(n, device=residual.device)[:k]
                centers = residual[perm].clone()
                for _ in range(iters):
                    dists = torch.cdist(residual, centers)
                    assign = dists.argmin(dim=-1)
                    for ci in range(k):
                        mask = assign == ci
                        if mask.any():
                            centers[ci] = residual[mask].mean(dim=0)
                if k < self.codebook_size:
                    pad = residual[torch.randint(0, n, (self.codebook_size - k,), device=residual.device)]
                    centers = torch.cat([centers, pad], dim=0)
                cb.weight.copy_(centers)
                dists = torch.cdist(residual, cb.weight)
                q = cb(dists.argmin(dim=-1))
                residual = residual - q

        def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            residual = z
            quantized_sum = torch.zeros_like(z)
            rq_loss = torch.tensor(0.0, device=z.device)
            codes_all = []

            for cb in self.codebooks:
                # L2 distance to codebook entries
                dists = (
                    residual.pow(2).sum(dim=-1, keepdim=True)
                    + cb.weight.pow(2).sum(dim=-1).unsqueeze(0)
                    - 2.0 * residual @ cb.weight.t()
                )
                idx = dists.argmin(dim=-1)
                q = cb(idx)

                # Standard VQ-VAE codebook + commitment loss
                rq_loss = rq_loss + F.mse_loss(q, residual.detach()) + self.beta * F.mse_loss(
                    residual, q.detach()
                )
                q_st = residual + (q - residual).detach()
                quantized_sum = quantized_sum + q_st
                residual = residual - q.detach()
                codes_all.append(idx)

            codes = torch.stack(codes_all, dim=-1)
            return quantized_sum, rq_loss, codes


    class RQVAE(nn.Module):
        def __init__(
            self,
            input_dim: int,
            latent_dim: int = 32,
            num_levels: int = 3,
            codebook_size: int = 256,
            beta: float = 0.25,
        ):
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Linear(input_dim, 256),
                nn.ReLU(),
                nn.Linear(256, 128),
                nn.ReLU(),
                nn.Linear(128, latent_dim),
            )
            self.quantizer = ResidualQuantizer(num_levels, codebook_size, latent_dim, beta=beta)
            self.decoder = nn.Sequential(
                nn.Linear(latent_dim, 128),
                nn.ReLU(),
                nn.Linear(128, 256),
                nn.ReLU(),
                nn.Linear(256, input_dim),
            )

        def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            z = self.encoder(x)
            z_q, rq_loss, codes = self.quantizer(z)
            recon = self.decoder(z_q)
            recon_loss = F.mse_loss(recon, x)
            return recon, recon_loss + rq_loss, codes


def train_rqvae_and_assign_ids(
    embeddings: np.ndarray,
    cfg: BenchmarkConfig,
) -> Dict[int, List[int]]:
    """Train RQ-VAE on item embeddings and produce collision-free Semantic IDs."""
    if torch is None:
        raise RuntimeError("PyTorch is required to train RQ-VAE.")

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Skip row 0 padding
    x_np = embeddings[1:].astype(np.float32)
    num_items, dim = x_np.shape
    cb_size = min(cfg.rqvae_codebook_size, max(8, num_items // 4))

    model = RQVAE(
        input_dim=dim,
        latent_dim=cfg.rqvae_latent_dim,
        num_levels=cfg.rqvae_levels,
        codebook_size=cb_size,
        beta=cfg.rqvae_beta,
    ).to(device)

    x_tensor = torch.from_numpy(x_np)
    with torch.no_grad():
        sample_idx = torch.randperm(num_items)[: min(num_items, 8192)]
        z_init = model.encoder(x_tensor[sample_idx].to(device))
        model.quantizer.kmeans_init(z_init)

    loader = DataLoader(
        TensorDataset(x_tensor),
        batch_size=min(cfg.rqvae_batch_size, num_items),
        shuffle=True,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.rqvae_lr, weight_decay=1e-4)
    epochs = cfg.effective_epochs(cfg.rqvae_epochs)

    model.train()
    for _ in range(epochs):
        for (bx,) in loader:
            bx = bx.to(device)
            opt.zero_grad()
            _, loss, _ = model(bx)
            loss.backward()
            opt.step()

    model.eval()
    raw_codes: List[Tuple[int, ...]] = []
    with torch.no_grad():
        for start in range(0, num_items, 2048):
            bx = x_tensor[start : start + 2048].to(device)
            _, _, codes = model(bx)
            for row in codes.cpu().tolist():
                raw_codes.append(tuple(int(c) for c in row))

    # Append a 4th disambiguation index when items collide on (c0, c1, c2), matching TIGER Sec. 3.1
    collision_counts: Dict[Tuple[int, ...], int] = defaultdict(int)
    item_to_codes: Dict[int, List[int]] = {}
    for idx, base_tuple in enumerate(raw_codes):
        iid = idx + 1
        disambig = collision_counts[base_tuple]
        collision_counts[base_tuple] += 1
        item_to_codes[iid] = list(base_tuple) + [disambig]

    art_dir = cfg.dataset_artifact_dir()
    out_path = art_dir / "semantic_ids.json"
    out_path.write_text(
        json.dumps({str(k): v for k, v in item_to_codes.items()}, ensure_ascii=False),
        encoding="utf-8",
    )
    lvl_unique = [len({v[lvl] for v in item_to_codes.values()}) for lvl in range(cfg.rqvae_levels + 1)]
    collided = sum(1 for v in item_to_codes.values() if v[-1] > 0)
    print(f"[RQ-VAE] Unique codes per level: {lvl_unique} | Collisions resolved: {collided}/{len(item_to_codes)}")
    return item_to_codes


def load_semantic_ids(cfg: BenchmarkConfig) -> Dict[int, List[int]]:
    path = cfg.dataset_artifact_dir() / "semantic_ids.json"
    if not path.exists():
        raise FileNotFoundError(f"Semantic IDs not found: {path}. Run stage 01 first.")
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {int(k): [int(c) for c in v] for k, v in raw.items()}
