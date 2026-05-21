import argparse
import json
from pathlib import Path

import numpy as np


def row_zscore(x):
    x = x.astype(np.float32)
    return (x - x.mean(axis=1, keepdims=True)) / (x.std(axis=1, keepdims=True) + 1e-6)


def row_minmax(x):
    x = x.astype(np.float32)
    mn = x.min(axis=1, keepdims=True)
    mx = x.max(axis=1, keepdims=True)
    return (x - mn) / (mx - mn + 1e-6)


def normalize(x, mode):
    if mode == "none":
        return x.astype(np.float32)
    if mode == "row_zscore":
        return row_zscore(x)
    if mode == "row_minmax":
        return row_minmax(x)
    raise ValueError(mode)


def compute_metrics(scores, gt_indices):
    ranks = []

    for i, gt in enumerate(gt_indices):
        order = np.argsort(-scores[i])
        rank = np.where(order == gt)[0][0] + 1
        ranks.append(rank)

    ranks = np.asarray(ranks)

    return {
        "R1": float(np.mean(ranks <= 1) * 100),
        "R5": float(np.mean(ranks <= 5) * 100),
        "R10": float(np.mean(ranks <= 10) * 100),
        "mAP": float(np.mean(1.0 / ranks) * 100),
        "mINP": float(np.mean(1.0 / ranks) * 100),
        "mean_rank": float(np.mean(ranks)),
        "median_rank": float(np.median(ranks)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cmp_scores", required=True)
    parser.add_argument("--clip_scores", required=True)
    parser.add_argument("--gt_indices", default="output/aic26_full_gallery/pseudo_gt_textsim/gt_gallery_indices.npy")
    parser.add_argument("--norm", default="row_zscore", choices=["none", "row_zscore", "row_minmax"])
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--end", type=float, default=1.0)
    parser.add_argument("--step", type=float, default=0.01)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cmp_scores = np.load(args.cmp_scores)
    clip_scores = np.load(args.clip_scores)
    gt_indices = np.load(args.gt_indices)

    print("CMP :", cmp_scores.shape)
    print("CLIP:", clip_scores.shape)
    print("GT  :", gt_indices.shape)
    print("norm:", args.norm)

    if cmp_scores.shape != clip_scores.shape:
        raise ValueError(f"shape mismatch: {cmp_scores.shape} vs {clip_scores.shape}")

    cmp_z = normalize(cmp_scores, args.norm)
    clip_z = normalize(clip_scores, args.norm)

    results = []

    alpha = args.start
    while alpha <= args.end + 1e-9:
        scores = alpha * cmp_z + (1.0 - alpha) * clip_z
        m = compute_metrics(scores, gt_indices)

        row = {"alpha": round(alpha, 4), **m}
        results.append(row)

        print(
            f"a={alpha:.2f} | "
            f"R1 {m['R1']:.3f} | "
            f"R5 {m['R5']:.3f} | "
            f"R10 {m['R10']:.3f} | "
            f"mAP {m['mAP']:.3f} | "
            f"mean_rank {m['mean_rank']:.1f}"
        )

        alpha += args.step

    best_r1 = max(results, key=lambda x: x["R1"])
    best_map = max(results, key=lambda x: x["mAP"])

    print("\n========== Best ==========")
    print("Best by R1 :", best_r1)
    print("Best by mAP:", best_map)

    with open(out_dir / "ensemble_grid_results.json", "w") as f:
        json.dump(results, f, indent=2)

    with open(out_dir / "best_results.json", "w") as f:
        json.dump({"best_r1": best_r1, "best_map": best_map}, f, indent=2)

    print("[SAVE]", out_dir / "ensemble_grid_results.json")
    print("[SAVE]", out_dir / "best_results.json")


if __name__ == "__main__":
    main()