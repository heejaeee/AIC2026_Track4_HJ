import json
import csv
import numpy as np
from pathlib import Path

PAIR_MAP = Path("output/bahaa_pairs_siglip2_eval/pair_map.json")
SCORES = Path("output/bahaa_pairs_siglip2_eval/siglip2_so400m384_scores/siglip2_scores.npy")

OUT_CSV = Path("output/bahaa_pairs_siglip2_eval/siglip2_pair_ranking_results.csv")
OUT_JSON = Path("output/bahaa_pairs_siglip2_eval/siglip2_pair_ranking_summary.json")

with open(PAIR_MAP, "r", encoding="utf-8") as f:
    pair_map = json.load(f)

scores = np.load(SCORES)

print("scores:", scores.shape)
print("pairs :", len(pair_map))

rows = []
correct = 0

for i, item in enumerate(pair_map):
    pred_idx = item["pred_gallery_index"]
    gt_idx = item["gt_gallery_index"]

    pred_score = float(scores[i, pred_idx])
    gt_score = float(scores[i, gt_idx])

    # If GT score is higher, SigLIP2 ranks GT above CMP's wrong R1 prediction.
    gt_wins = gt_score > pred_score

    if gt_wins:
        correct += 1

    rows.append({
        "pair_idx": i,
        "query_row": item["query_row"],
        "query_id": item["query_id"],
        "pred_score": pred_score,
        "gt_score": gt_score,
        "margin_gt_minus_pred": gt_score - pred_score,
        "siglip2_choice": "gt_r2" if gt_wins else "pred_r1",
        "is_correct_pairwise": int(gt_wins),
        "pred_path": item["pred_path"],
        "gt_path": item["gt_path"],
    })

acc = correct / len(pair_map) * 100.0 if pair_map else 0.0
margins = np.array([r["margin_gt_minus_pred"] for r in rows], dtype=np.float32)

summary = {
    "num_pairs": len(pair_map),
    "num_gt_wins": correct,
    "pairwise_accuracy_percent": acc,
    "mean_margin_gt_minus_pred": float(margins.mean()) if len(margins) else None,
    "median_margin_gt_minus_pred": float(np.median(margins)) if len(margins) else None,
}

OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

print("[SAVE]", OUT_CSV)
print("[SAVE]", OUT_JSON)
print(json.dumps(summary, indent=2))
