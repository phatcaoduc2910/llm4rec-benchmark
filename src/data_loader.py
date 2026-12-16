import ast
import gzip
import json
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .config import BenchmarkConfig


ML1M_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
BEAUTY_REVIEWS_URLS = [
    "https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Beauty_5.json.gz",
    "https://huggingface.co/datasets/cmulgy/beauty/resolve/main/reviews_Beauty_5.json.gz",
]
BEAUTY_META_URLS = [
    "https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/meta_Beauty.json.gz",
    "https://huggingface.co/datasets/cmulgy/beauty/resolve/main/meta_Beauty.json.gz",
]


def _download_if_missing(url: str, dest: Path, timeout: int = 45) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    tmp_dest = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp_dest, "wb") as out:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        tmp_dest.replace(dest)
    except Exception:
        if tmp_dest.exists():
            tmp_dest.unlink()
        raise
    return dest


def _download_with_fallbacks(urls: List[str], dest: Path, timeout: int = 45) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    last_err: Optional[Exception] = None
    for url in urls:
        try:
            return _download_if_missing(url, dest, timeout=timeout)
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Failed to download {dest.name} from all mirrors: {last_err}")


def _parse_json_or_literal(line: str) -> Optional[dict]:
    line = line.strip()
    if not line:
        return None
    try:
        return json.loads(line)
    except json.JSONDecodeError:
        try:
            obj = ast.literal_eval(line)
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None


def _load_raw_ml1m(raw_dir: Path) -> Tuple[List[Tuple[str, str, int]], Dict[str, Dict[str, str]]]:
    ratings_path = raw_dir / "ml-1m" / "ratings.dat"
    movies_path = raw_dir / "ml-1m" / "movies.dat"
    if not ratings_path.exists():
        zip_path = _download_if_missing(ML1M_URL, raw_dir / "ml-1m.zip")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(raw_dir)

    item_meta: Dict[str, Dict[str, str]] = {}
    with open(movies_path, "r", encoding="latin-1") as f:
        for line in f:
            parts = line.strip().split("::")
            if len(parts) >= 3:
                iid, title, genres = parts[0], parts[1], parts[2].replace("|", ", ")
                item_meta[iid] = {
                    "title": title,
                    "categories": genres,
                    "description": f"{title}. Genres: {genres}.",
                }

    interactions: List[Tuple[str, str, int]] = []
    with open(ratings_path, "r", encoding="latin-1") as f:
        for line in f:
            parts = line.strip().split("::")
            if len(parts) >= 4:
                uid, iid, ts = parts[0], parts[1], int(parts[3])
                interactions.append((uid, iid, ts))
    return interactions, item_meta


def _load_raw_beauty(raw_dir: Path) -> Tuple[List[Tuple[str, str, int]], Dict[str, Dict[str, str]]]:
    rev_path = raw_dir / "reviews_Beauty_5.json.gz"
    meta_path = raw_dir / "meta_Beauty.json.gz"
    if not rev_path.exists():
        _download_with_fallbacks(BEAUTY_REVIEWS_URLS, rev_path)
    if not meta_path.exists():
        try:
            _download_with_fallbacks(BEAUTY_META_URLS, meta_path)
        except Exception:
            pass

    interactions: List[Tuple[str, str, int]] = []
    with gzip.open(rev_path, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            row = _parse_json_or_literal(line)
            if not row:
                continue
            uid = str(row.get("reviewerID", "")).strip()
            iid = str(row.get("asin", "")).strip()
            ts = int(row.get("unixReviewTime", 0))
            if uid and iid:
                interactions.append((uid, iid, ts))

    item_meta: Dict[str, Dict[str, str]] = {}
    if meta_path.exists():
        with gzip.open(meta_path, "rt", encoding="utf-8", errors="ignore") as f:
            for line in f:
                row = _parse_json_or_literal(line)
                if not row:
                    continue
                iid = str(row.get("asin", "")).strip()
                if not iid:
                    continue
                title = str(row.get("title", "") or f"Beauty item {iid}").strip()
                brand = str(row.get("brand", "") or "").strip()
                cats = row.get("categories") or []
                flat_cats: List[str] = []
                for c in cats:
                    if isinstance(c, list):
                        flat_cats.extend(str(x) for x in c)
                    else:
                        flat_cats.append(str(c))
                cat_str = ", ".join(dict.fromkeys(flat_cats))[:160]
                desc = str(row.get("description", "") or "").strip()[:240]
                parts = [title]
                if brand:
                    parts.append(f"Brand: {brand}")
                if cat_str:
                    parts.append(f"Category: {cat_str}")
                if desc:
                    parts.append(desc)
                item_meta[iid] = {
                    "title": title,
                    "categories": cat_str,
                    "brand": brand,
                    "description": ". ".join(parts),
                }
    return interactions, item_meta


def _apply_k_core(
    interactions: List[Tuple[str, str, int]], min_u: int, min_i: int
) -> List[Tuple[str, str, int]]:
    # Deduplicate (user, item) keeping earliest interaction timestamp
    earliest: Dict[Tuple[str, str], int] = {}
    for u, i, ts in interactions:
        key = (u, i)
        if key not in earliest or ts < earliest[key]:
            earliest[key] = ts
    cur = [(u, i, ts) for (u, i), ts in earliest.items()]

    while True:
        u_cnt = Counter(u for u, _, _ in cur)
        i_cnt = Counter(i for _, i, _ in cur)
        nxt = [(u, i, ts) for u, i, ts in cur if u_cnt[u] >= min_u and i_cnt[i] >= min_i]
        if len(nxt) == len(cur):
            return nxt
        cur = nxt


def build_unified_dataset(
    cfg: BenchmarkConfig,
    raw_interactions: Optional[List[Tuple[str, str, int]]] = None,
    raw_item_meta: Optional[Dict[str, Dict[str, str]]] = None,
) -> dict:
    """Create one shared leave-one-out split used by all five models."""
    art_dir = cfg.dataset_artifact_dir()
    out_file = art_dir / "dataset.json"

    if raw_interactions is None:
        raw_dir = cfg.raw_data_dir()
        if cfg.dataset == "ml-1m":
            raw_interactions, raw_item_meta = _load_raw_ml1m(raw_dir)
        elif cfg.dataset == "beauty":
            raw_interactions, raw_item_meta = _load_raw_beauty(raw_dir)
        else:
            raise ValueError(f"Unsupported dataset: {cfg.dataset}")
    raw_item_meta = raw_item_meta or {}

    filtered = _apply_k_core(
        raw_interactions,
        min_u=max(3, cfg.min_user_interactions),
        min_i=max(1, cfg.min_item_interactions),
    )

    user_hist_raw: Dict[str, List[Tuple[int, str]]] = defaultdict(list)
    for u, i, ts in filtered:
        user_hist_raw[u].append((ts, i))

    users_sorted = sorted(u for u, seq in user_hist_raw.items() if len(seq) >= 3)
    if cfg.smoke_test and len(users_sorted) > cfg.smoke_max_users:
        users_sorted = users_sorted[: cfg.smoke_max_users]

    # Collect active items from retained users
    active_items = sorted({i for u in users_sorted for _, i in user_hist_raw[u]})
    user2id = {u: idx for idx, u in enumerate(users_sorted)}
    # 1-indexed item IDs so 0 stays free as padding index across all models
    item2id = {i: idx + 1 for idx, i in enumerate(active_items)}

    train_seqs: Dict[int, List[int]] = {}
    val_targets: Dict[int, int] = {}
    test_targets: Dict[int, int] = {}
    item_pop: Counter = Counter()

    for raw_u in users_sorted:
        uid = user2id[raw_u]
        seq_sorted = sorted(user_hist_raw[raw_u], key=lambda x: (x[0], x[1]))
        item_ids = [item2id[raw_i] for _, raw_i in seq_sorted]
        train_part = item_ids[:-2]
        train_seqs[uid] = train_part
        val_targets[uid] = item_ids[-2]
        test_targets[uid] = item_ids[-1]
        item_pop.update(train_part)

    item_texts: Dict[str, Dict[str, str]] = {}
    for raw_i, iid in item2id.items():
        meta = raw_item_meta.get(raw_i, {})
        title = meta.get("title") or f"Item {raw_i}"
        cats = meta.get("categories") or ""
        desc = meta.get("description") or (f"{title}. {cats}".strip(". "))
        item_texts[str(iid)] = {
            "raw_id": raw_i,
            "title": title,
            "categories": cats,
            "text": desc,
        }

    num_users = len(user2id)
    num_items = len(item2id)
    num_train_edges = sum(len(s) for s in train_seqs.values())
    total_interactions = num_train_edges + 2 * num_users
    sparsity = 1.0 - (total_interactions / max(1, num_users * num_items))

    # Popularity counts indexed 1..num_items
    pop_list = [0] * (num_items + 1)
    for iid, cnt in item_pop.items():
        pop_list[iid] = cnt

    payload = {
        "dataset": cfg.dataset,
        "num_users": num_users,
        "num_items": num_items,
        "num_train_edges": num_train_edges,
        "total_interactions": total_interactions,
        "sparsity": round(sparsity, 6),
        "train_seqs": {str(k): v for k, v in train_seqs.items()},
        "val_targets": {str(k): v for k, v in val_targets.items()},
        "test_targets": {str(k): v for k, v in test_targets.items()},
        "item_pop": pop_list,
        "item_texts": item_texts,
    }
    out_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    cfg.save(art_dir / "config.json")
    return payload


def load_unified_dataset(cfg: BenchmarkConfig) -> dict:
    path = cfg.dataset_artifact_dir() / "dataset.json"
    if not path.exists():
        raise FileNotFoundError(f"Prepared dataset not found: {path}. Run stage 01 first.")
    return json.loads(path.read_text(encoding="utf-8"))


def build_seq_samples(
    dataset: dict,
    split: str,
    max_seq_len: int = 20,
    max_windows_per_user: int = 20,
) -> List[Tuple[int, List[int], int]]:
    """Build (user_id, history_items, target_item) pairs for train/val/test."""
    samples: List[Tuple[int, List[int], int]] = []
    train_seqs = dataset["train_seqs"]
    val_targets = dataset["val_targets"]
    test_targets = dataset["test_targets"]

    for uid_str, seq in train_seqs.items():
        uid = int(uid_str)
        if split == "train":
            # Sliding prefix windows; cap to the most recent windows on long sequences
            end_positions = list(range(1, len(seq)))
            if max_windows_per_user > 0 and len(end_positions) > max_windows_per_user:
                end_positions = end_positions[-max_windows_per_user:]
            for end in end_positions:
                hist = seq[max(0, end - max_seq_len) : end]
                samples.append((uid, hist, seq[end]))
        elif split == "val":
            hist = seq[-max_seq_len:]
            samples.append((uid, hist, int(val_targets[uid_str])))
        elif split == "test":
            full_hist = seq + [int(val_targets[uid_str])]
            samples.append((uid, full_hist[-max_seq_len:], int(test_targets[uid_str])))
        else:
            raise ValueError(f"Unknown split: {split}")
    return samples
