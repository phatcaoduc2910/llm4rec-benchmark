import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set


def _tail_item_set(item_pop: Sequence[int], num_items: int, tail_ratio: float = 0.8) -> Set[int]:
    """Bottom `tail_ratio` fraction of catalog items by training interaction count."""
    pairs = [(item_pop[i], i) for i in range(1, num_items + 1)]
    pairs.sort(key=lambda x: (x[0], x[1]))
    cutoff = max(1, int(len(pairs) * tail_ratio))
    return {iid for _, iid in pairs[:cutoff]}


def _popularity_percentiles(item_pop: Sequence[int], num_items: int) -> Dict[int, float]:
    """Map item id to [0, 1] popularity percentile (1.0 = most popular item)."""
    pairs = [(item_pop[i], i) for i in range(1, num_items + 1)]
    pairs.sort(key=lambda x: (x[0], x[1]))
    denom = max(1, len(pairs) - 1)
    return {iid: rank / denom for rank, (_, iid) in enumerate(pairs)}


def evaluate_predictions(
    model_name: str,
    predictions: Dict[int, List[int]],
    dataset: dict,
    split: str = "test",
    ks: Sequence[int] = (5, 10, 20),
    train_time_sec: float = 0.0,
    infer_time_sec: float = 0.0,
    peak_vram_mb: float = 0.0,
    extra_meta: Optional[dict] = None,
    max_error_cases: int = 30,
) -> dict:
    """Evaluate top-K ranked item lists under one shared leave-one-out protocol."""
    targets_raw = dataset["test_targets"] if split == "test" else dataset["val_targets"]
    train_seqs = dataset["train_seqs"]
    val_targets = dataset["val_targets"]
    num_items = int(dataset["num_items"])
    item_pop = dataset["item_pop"]
    item_texts = dataset["item_texts"]

    tail_items = _tail_item_set(item_pop, num_items, tail_ratio=0.8)
    pop_pct = _popularity_percentiles(item_pop, num_items)

    recall_sum = {k: 0.0 for k in ks}
    ndcg_sum = {k: 0.0 for k in ks}
    mrr20_sum = 0.0
    tail_hits_10 = 0.0
    tail_total = 0
    rec_items_10: Set[int] = set()
    pop_pct_sum = 0.0
    pop_pct_cnt = 0
    error_cases: List[dict] = []

    evaluated_users = 0
    for uid_str, gt_val in targets_raw.items():
        uid = int(uid_str)
        gt = int(gt_val)
        seen = set(train_seqs[uid_str])
        if split == "test":
            seen.add(int(val_targets[uid_str]))

        raw_preds = predictions.get(uid, [])
        # Filter out invalid IDs, duplicates, and already-seen training items
        clean_preds: List[int] = []
        used: Set[int] = set()
        for iid in raw_preds:
            iid_int = int(iid)
            if iid_int < 1 or iid_int > num_items or iid_int in seen or iid_int in used:
                continue
            used.add(iid_int)
            clean_preds.append(iid_int)
            if len(clean_preds) >= max(ks):
                break

        evaluated_users += 1
        rank = None
        for idx, iid in enumerate(clean_preds):
            if iid == gt:
                rank = idx + 1
                break

        for k in ks:
            if rank is not None and rank <= k:
                recall_sum[k] += 1.0
                ndcg_sum[k] += 1.0 / math.log2(rank + 1)

        if rank is not None and rank <= 20:
            mrr20_sum += 1.0 / rank

        top10 = clean_preds[:10]
        rec_items_10.update(top10)
        for iid in top10:
            pop_pct_sum += pop_pct.get(iid, 0.0)
            pop_pct_cnt += 1

        if gt in tail_items:
            tail_total += 1
            if rank is not None and rank <= 10:
                tail_hits_10 += 1.0

        if (rank is None or rank > 10) and len(error_cases) < max_error_cases:
            gt_info = item_texts.get(str(gt), {})
            top5_titles = [item_texts.get(str(i), {}).get("title", str(i)) for i in clean_preds[:5]]
            error_cases.append(
                {
                    "user_id": uid,
                    "gt_item": gt,
                    "gt_title": gt_info.get("title", str(gt)),
                    "gt_train_pop": int(item_pop[gt]),
                    "gt_is_tail": gt in tail_items,
                    "pred_rank": rank,
                    "top5_items": clean_preds[:5],
                    "top5_titles": top5_titles,
                }
            )

    n = max(1, evaluated_users)
    metrics = {
        "model": model_name,
        "dataset": dataset["dataset"],
        "split": split,
        "evaluated_users": evaluated_users,
        "num_items": num_items,
    }
    for k in ks:
        metrics[f"Recall@{k}"] = round(recall_sum[k] / n, 6)
        metrics[f"NDCG@{k}"] = round(ndcg_sum[k] / n, 6)

    metrics["MRR@20"] = round(mrr20_sum / n, 6)
    metrics["Coverage@10"] = round(len(rec_items_10) / max(1, num_items), 6)
    metrics["TailRecall@10"] = round(tail_hits_10 / max(1, tail_total), 6)
    metrics["PopBias@10"] = round(pop_pct_sum / max(1, pop_pct_cnt), 6)
    metrics["train_time_sec"] = round(float(train_time_sec), 2)
    metrics["infer_time_sec"] = round(float(infer_time_sec), 2)
    metrics["infer_ms_per_user"] = round((float(infer_time_sec) * 1000.0) / n, 3)
    metrics["peak_vram_mb"] = round(float(peak_vram_mb), 1)
    if extra_meta:
        metrics["meta"] = extra_meta
    metrics["error_cases"] = error_cases
    return metrics


def save_metrics(metrics: dict, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = metrics["model"].lower().replace(" ", "_")
    path = out_dir / f"metrics_{slug}.json"
    path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
