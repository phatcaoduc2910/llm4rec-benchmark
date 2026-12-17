from dataclasses import dataclass, asdict
from pathlib import Path
import json


@dataclass
class BenchmarkConfig:
    dataset: str = "beauty"  # "beauty" or "ml-1m"
    seed: int = 42
    min_user_interactions: int = 5
    min_item_interactions: int = 5
    max_seq_len: int = 20
    max_windows_per_user: int = 20  # caps sliding windows on dense datasets like ml-1m

    # Paths (relative by default so the same code runs locally, on Kaggle, or on Colab)
    data_dir: str = "data"
    artifact_dir: str = "artifacts"
    output_dir: str = "outputs"

    # Shared embedding + RQ-VAE Semantic ID settings (TIGER / MSL / CFlower)
    sbert_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    rqvae_levels: int = 3
    rqvae_codebook_size: int = 256
    rqvae_latent_dim: int = 32
    rqvae_epochs: int = 300
    rqvae_batch_size: int = 1024
    rqvae_lr: float = 1e-3
    rqvae_beta: float = 0.25

    # P5 text-to-text backbone (requires pretrained English T5 for natural-language prompts)
    seq_backbone: str = "t5-small"
    seq_batch_size: int = 256
    seq_eval_batch_size: int = 128
    seq_num_beams: int = 20
    seq_lr: float = 5e-4
    p5_lr: float = 5e-4
    p5_epochs: int = 15

    # Compact T5 backbone shared by Semantic-ID models (TIGER / MSL / CFlower, per TIGER Sec. 4.1)
    sem_d_model: int = 256
    sem_d_kv: int = 64
    sem_d_ff: int = 1024
    sem_num_layers: int = 4
    sem_num_heads: int = 6
    sem_dropout: float = 0.1
    sem_num_user_bins: int = 2000
    sem_batch_size: int = 256
    sem_eval_batch_size: int = 128
    sem_lr: float = 1e-3
    sem_val_every: int = 5
    sem_patience: int = 4
    tiger_epochs: int = 100
    msl_epochs: int = 100
    cflower_epochs: int = 100

    # MSL hyperparameters (Masked Softmax Loss + Customized CBS, SIGIR 2025 arXiv:2504.04178)
    msl_use_ats: bool = False
    msl_init_tau: float = 1.0
    msl_ats_eta: float = 0.25
    msl_ats_alpha: float = 0.1
    msl_tau_min: float = 1.5
    msl_tau_max: float = 5.0

    # CFlower hyperparameters (Conservative Offline GFlowNet, ICML 2026 + Flower SFT-GFN weighting)
    cflower_gfn_weight: float = 0.08
    cflower_alpha_cons: float = 0.25
    cflower_pop_gamma: float = 0.35
    cflower_subtb_lambda: float = 0.9
    cflower_pos_reward: float = 4.0
    cflower_neg_reward: float = -2.0

    # LLMRec hyperparameters (Open LLM augmentation + LightGCN + Pruning + MAE)
    llmrec_llm_model: str = "Qwen/Qwen2.5-3B-Instruct"
    llmrec_use_4bit: bool = True
    llmrec_aug_batch_size: int = 16
    llmrec_candidate_k: int = 10
    llmrec_embed_dim: int = 64
    llmrec_gcn_layers: int = 2
    llmrec_epochs: int = 80
    llmrec_batch_size: int = 2048
    llmrec_lr: float = 1e-3
    llmrec_prune_ratio: float = 0.1
    llmrec_mae_mask_ratio: float = 0.3
    llmrec_aug_bpr_weight: float = 0.3
    llmrec_mae_weight: float = 0.2
    llmrec_reg_weight: float = 1e-4

    # Smoke-test controls (set True for quick CPU/GPU sanity check)
    smoke_test: bool = False
    smoke_max_users: int = 300
    smoke_epochs: int = 2

    def dataset_artifact_dir(self) -> Path:
        p = Path(self.artifact_dir) / self.dataset
        p.mkdir(parents=True, exist_ok=True)
        return p

    def dataset_output_dir(self) -> Path:
        p = Path(self.output_dir) / self.dataset
        p.mkdir(parents=True, exist_ok=True)
        return p

    def raw_data_dir(self) -> Path:
        p = Path(self.data_dir) / self.dataset
        p.mkdir(parents=True, exist_ok=True)
        return p

    def effective_epochs(self, full_epochs: int) -> int:
        return self.smoke_epochs if self.smoke_test else full_epochs

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "BenchmarkConfig":
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(**data)
