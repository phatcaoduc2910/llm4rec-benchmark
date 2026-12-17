import argparse
import gc
import json
from pathlib import Path
import numpy as np

from src.config import BenchmarkConfig
from src.data_loader import build_unified_dataset, load_unified_dataset
from src.rqvae import encode_item_texts, load_semantic_ids, train_rqvae_and_assign_ids
from src.reporting import build_summary_table, export_latex_table, plot_benchmark_charts


def _clear_cuda_cache() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def run_stage(stage: str, cfg: BenchmarkConfig, use_open_llm: bool = True, skip_done: bool = True) -> None:
    out_dir = cfg.dataset_output_dir()
    art_dir = cfg.dataset_artifact_dir()

    if stage in ("prepare", "all"):
        print(f"Preparing dataset '{cfg.dataset}'...")
        dataset = build_unified_dataset(cfg)
        print(
            f"Users: {dataset['num_users']}, Items: {dataset['num_items']}, "
            f"Train edges: {dataset['num_train_edges']}, Sparsity: {dataset['sparsity']:.4%}"
        )
        emb = encode_item_texts(dataset, cfg)
        sem_ids = train_rqvae_and_assign_ids(emb, cfg)
        print(f"Encoded item embeddings {emb.shape} and assigned {len(sem_ids)} Semantic IDs.")

    if stage in ("llmrec", "all"):
        if skip_done and (out_dir / "metrics_llmrec.json").exists():
            print("Skipping LLMRec (metrics_llmrec.json already exists).")
        else:
            from src.models.llmrec_model import train_and_eval_llmrec

            dataset = load_unified_dataset(cfg)
            emb = np.load(art_dir / "item_embeddings.npy")
            res = train_and_eval_llmrec(dataset, emb, cfg, use_open_llm=use_open_llm)
            print("LLMRec:", {k: res[k] for k in ("Recall@10", "NDCG@10", "Recall@20", "Coverage@10")})
            _clear_cuda_cache()

    if stage in ("p5", "seq", "all"):
        if skip_done and (out_dir / "metrics_p5.json").exists():
            print("Skipping P5 (metrics_p5.json already exists).")
        else:
            from src.models.p5_model import train_and_eval_p5

            dataset = load_unified_dataset(cfg)
            res = train_and_eval_p5(dataset, cfg)
            print("P5:", {k: res[k] for k in ("Recall@10", "NDCG@10", "Recall@20", "Coverage@10")})
            _clear_cuda_cache()

    if stage in ("tiger", "semantic", "seq", "all"):
        if skip_done and (out_dir / "metrics_tiger.json").exists():
            print("Skipping TIGER (metrics_tiger.json already exists).")
        else:
            from src.models.tiger_model import train_and_eval_tiger

            dataset = load_unified_dataset(cfg)
            sem_ids = load_semantic_ids(cfg)
            res = train_and_eval_tiger(dataset, sem_ids, cfg)
            print("TIGER:", {k: res[k] for k in ("Recall@10", "NDCG@10", "Recall@20", "Coverage@10")})
            _clear_cuda_cache()

    if stage in ("msl", "semantic", "seq", "all"):
        if skip_done and (out_dir / "metrics_msl.json").exists():
            print("Skipping MSL (metrics_msl.json already exists).")
        else:
            from src.models.msl_model import train_and_eval_msl

            dataset = load_unified_dataset(cfg)
            sem_ids = load_semantic_ids(cfg)
            res = train_and_eval_msl(dataset, sem_ids, cfg)
            print("MSL:", {k: res[k] for k in ("Recall@10", "NDCG@10", "Recall@20", "Coverage@10")})
            _clear_cuda_cache()

    if stage in ("cflower", "semantic", "seq", "all"):
        if skip_done and (out_dir / "metrics_cflower.json").exists():
            print("Skipping CFlower (metrics_cflower.json already exists).")
        else:
            from src.models.cflower_model import train_and_eval_cflower

            dataset = load_unified_dataset(cfg)
            sem_ids = load_semantic_ids(cfg)
            res = train_and_eval_cflower(dataset, sem_ids, cfg)
            print("CFlower:", {k: res[k] for k in ("Recall@10", "NDCG@10", "Recall@20", "Coverage@10")})
            _clear_cuda_cache()

    if stage in ("report", "all"):
        df = build_summary_table(out_dir)
        label = "Amazon Beauty (5-core)" if cfg.dataset == "beauty" else "MovieLens-1M"
        tex_path = export_latex_table(df, out_dir, dataset_label=label)
        charts = plot_benchmark_charts(df, out_dir, dataset_label=label)
        print(df.to_string(index=False))
        print(f"Saved LaTeX table: {tex_path}")
        print(f"Saved charts: {[str(p) for p in charts]}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified End-to-End LLM4Rec Benchmark Runner")
    parser.add_argument("--dataset", choices=["beauty", "ml-1m"], default="beauty")
    parser.add_argument(
        "--stage",
        choices=["prepare", "llmrec", "p5", "tiger", "msl", "cflower", "semantic", "seq", "report", "all"],
        default="all",
    )
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--artifact-dir", default="artifacts")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--no-open-llm", action="store_true", help="Use semantic fallback instead of Qwen2.5-3B for LLMRec")
    parser.add_argument("--force", action="store_true", help="Re-run models even if metrics json already exists")
    args = parser.parse_args()

    cfg = BenchmarkConfig(
        dataset=args.dataset,
        data_dir=args.data_dir,
        artifact_dir=args.artifact_dir,
        output_dir=args.output_dir,
        smoke_test=args.smoke_test,
    )
    run_stage(args.stage, cfg, use_open_llm=not args.no_open_llm, skip_done=not args.force)


if __name__ == "__main__":
    main()
