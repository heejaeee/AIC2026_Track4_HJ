import json
import numpy as np
from pathlib import Path

# =========================
# Config
# =========================
ALPHA = 0.03

CMP_SCORE_PATH = "output/aic26_full_gallery/cmp_epoch009_best/cmp_scores.npy"
SIGLIP_SCORE_PATH = "output/aic26_full_gallery/siglip2_so400m16_384_ft_ep10_lr1e6/siglip2_scores.npy"

OUTPUT_PATH = "output/aic26_full_gallery/final_predictions_cmp_epoch009_siglip2_so400m16_384_ep10_alpha003_top1000.json"

QUERY_INDEX_PATH = "output/aic26_full_gallery/query_index.txt"
QUERY_TEXT_PATH = "output/aic26_full_gallery/query_text.json"
GALLERY_PATHS_PATH = "output/aic26_full_gallery/gallery_paths.txt"

TOPK = None  # None이면 전체 gallery ranking 저장. 너무 크면 1000 등으로 변경.

# =========================
# Helpers
# =========================
def row_zscore(x, eps=1e-6):
    mean = x.mean(axis=1, keepdims=True)
    std = x.std(axis=1, keepdims=True)
    return (x - mean) / (std + eps)

def read_lines(path):
    with open(path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]

# =========================
# Load scores
# =========================
cmp_scores = np.load(CMP_SCORE_PATH)
siglip_scores = np.load(SIGLIP_SCORE_PATH)

print("CMP scores:", cmp_scores.shape)
print("SigLIP scores:", siglip_scores.shape)

assert cmp_scores.shape == siglip_scores.shape, "Score matrix shape mismatch"

# =========================
# Normalize and ensemble
# =========================
cmp_norm = row_zscore(cmp_scores)
siglip_norm = row_zscore(siglip_scores)

final_scores = (1.0 - ALPHA) * cmp_norm + ALPHA * siglip_norm

# =========================
# Load metadata
# =========================
query_ids = read_lines(QUERY_INDEX_PATH)
gallery_paths = read_lines(GALLERY_PATHS_PATH)

def load_query_text(path):
    """
    Supports:
    1) normal JSON dict/list
    2) JSONL format, one JSON object per line
    """
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read().strip()

    def extract_item(item):
        qid = (
            item.get("query_index")
            or item.get("query_id")
            or item.get("id")
            or item.get("qid")
            or item.get("image_id")
        )
        text = (
            item.get("caption")
            or item.get("text")
            or item.get("query")
            or item.get("description")
            or item.get("sentence")
            or ""
        )
        return qid, text

    # Try normal JSON first
    try:
        obj = json.loads(raw)

        if isinstance(obj, dict):
            qid, text = extract_item(obj)
            if qid is not None:
                return {str(qid): text}
            return obj

        if isinstance(obj, list):
            out = {}
            for item in obj:
                if isinstance(item, dict):
                    qid, text = extract_item(item)
                    if qid is not None:
                        out[str(qid)] = text
            return out

    except json.JSONDecodeError:
        pass

    # Fallback: JSONL
    out = {}
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue

        item = json.loads(line)

        if isinstance(item, dict):
            qid, text = extract_item(item)
            if qid is not None:
                out[str(qid)] = text

    return out


query_text = load_query_text(QUERY_TEXT_PATH)
print("Loaded query texts:", len(query_text))

assert final_scores.shape[0] == len(query_ids), "Number of queries mismatch"
assert final_scores.shape[1] == len(gallery_paths), "Number of gallery images mismatch"

# =========================
# Make predictions
# =========================
predictions = []

for qi, qid in enumerate(query_ids):
    order = np.argsort(-final_scores[qi])

    if TOPK is not None:
        order = order[:TOPK]

    ranked_gallery = [
        {
            "rank": int(rank + 1),
            "gallery_index": int(gidx),
            "gallery_path": gallery_paths[gidx],
            "score": float(final_scores[qi, gidx]),
        }
        for rank, gidx in enumerate(order)
    ]

    qid_str = str(qid)

    predictions.append({
        "query_id": qid_str,
        "query_text": query_text.get(qid_str, ""),
        "alpha": ALPHA,
        "ranking": ranked_gallery,
    })

# =========================
# Save
# =========================
Path(OUTPUT_PATH).parent.mkdir(parents=True, exist_ok=True)

with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    json.dump(predictions, f, indent=2, ensure_ascii=False)

print(f"[SAVE] {OUTPUT_PATH}")