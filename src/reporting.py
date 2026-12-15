import json
from pathlib import Path
from typing import List

import pandas as pd


MODEL_ORDER = ["P5", "TIGER", "LLMRec", "MSL", "CFlower"]
SUMMARY_COLS = [
    "model",
    "Recall@5",
    "NDCG@5",
    "Recall@10",
    "NDCG@10",
    "Recall@20",
    "NDCG@20",
    "MRR@20",
    "Coverage@10",
    "TailRecall@10",
    "PopBias@10",
    "train_time_sec",
    "infer_ms_per_user",
    "peak_vram_mb",
]


def load_all_metrics(out_dir: Path) -> List[dict]:
    items = []
    for path in sorted(out_dir.glob("metrics_*.json")):
        items.append(json.loads(path.read_text(encoding="utf-8")))
    rank_map = {name: idx for idx, name in enumerate(MODEL_ORDER)}
    items.sort(key=lambda m: rank_map.get(m.get("model", ""), 99))
    return items


def build_summary_table(out_dir: Path) -> pd.DataFrame:
    items = load_all_metrics(out_dir)
    if not items:
        raise FileNotFoundError(f"No metrics_*.json found in {out_dir}")
    rows = [{col: m.get(col) for col in SUMMARY_COLS} for m in items]
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "benchmark_summary.csv", index=False)
    return df


def export_latex_table(df: pd.DataFrame, out_dir: Path, dataset_label: str) -> Path:
    """Export a clean LaTeX booktabs table ready for the report."""
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        rf"\caption{{Kết quả benchmark thống nhất 5 mô hình trên tập {dataset_label} (leave-one-out, full-catalog ranking).}}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lrrrrrrrrr}",
        r"\toprule",
        r"Mô hình & R@10 & N@10 & R@20 & N@20 & MRR@20 & Cov@10 & TailR@10 & Train (s) & Infer (ms/u) \\",
        r"\midrule",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"{r['model']} & {r['Recall@10']:.4f} & {r['NDCG@10']:.4f} & "
            f"{r['Recall@20']:.4f} & {r['NDCG@20']:.4f} & {r['MRR@20']:.4f} & "
            f"{r['Coverage@10']:.4f} & {r['TailRecall@10']:.4f} & "
            f"{r['train_time_sec']:.1f} & {r['infer_ms_per_user']:.2f} \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}}",
            r"\end{table}",
        ]
    )
    out_path = out_dir / "benchmark_table.tex"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def plot_benchmark_charts(df: pd.DataFrame, out_dir: Path, dataset_label: str) -> List[Path]:
    import matplotlib.pyplot as plt

    paths: List[Path] = []
    models = df["model"].tolist()
    x = range(len(models))

    # 1. Accuracy comparison (Recall@10, NDCG@10, Recall@20)
    fig, ax = plt.subplots(figsize=(8.5, 4.5), dpi=160)
    w = 0.25
    ax.bar([i - w for i in x], df["Recall@10"], width=w, label="Recall@10")
    ax.bar(list(x), df["NDCG@10"], width=w, label="NDCG@10")
    ax.bar([i + w for i in x], df["Recall@20"], width=w, label="Recall@20")
    ax.set_xticks(list(x))
    ax.set_xticklabels(models)
    ax.set_ylabel("Score")
    ax.set_title(f"Ranking Accuracy Comparison ({dataset_label})")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend()
    fig.tight_layout()
    p1 = out_dir / "chart_accuracy.png"
    fig.savefig(p1)
    plt.close(fig)
    paths.append(p1)

    # 2. Accuracy vs Diversity trade-off (NDCG@10 vs Coverage@10)
    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=160)
    ax.scatter(df["Coverage@10"], df["NDCG@10"], s=110)
    for _, r in df.iterrows():
        ax.annotate(
            str(r["model"]),
            (r["Coverage@10"], r["NDCG@10"]),
            textcoords="offset points",
            xytext=(7, 5),
            fontsize=9.5,
        )
    ax.set_xlabel("Catalog Coverage@10 (higher = more diverse)")
    ax.set_ylabel("NDCG@10 (higher = more accurate)")
    ax.set_title(f"Accuracy vs Diversity Trade-off ({dataset_label})")
    ax.grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    p2 = out_dir / "chart_tradeoff.png"
    fig.savefig(p2)
    plt.close(fig)
    paths.append(p2)

    # 3. Efficiency comparison (Train time & Inference latency)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=160)
    ax1.bar(models, df["train_time_sec"])
    ax1.set_title("Training Time (s)")
    ax1.set_ylabel("Seconds")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    ax2.bar(models, df["infer_ms_per_user"])
    ax2.set_title("Inference Latency (ms / user)")
    ax2.set_ylabel("ms / user")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    fig.suptitle(f"Computational Cost ({dataset_label})")
    fig.tight_layout()
    p3 = out_dir / "chart_efficiency.png"
    fig.savefig(p3)
    plt.close(fig)
    paths.append(p3)

    return paths
