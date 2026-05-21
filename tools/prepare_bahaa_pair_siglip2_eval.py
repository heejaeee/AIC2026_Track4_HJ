import json
import re
from pathlib import Path

# Auto-detect Bahaa pair root
roots = list(Path("data/bahaa_pairs").rglob("cmp_r1_pred_vs_gt_r2_pairs_synthetic_sdxl_img2img_queryfirst"))
if not roots:
    raise FileNotFoundError("Could not find Bahaa pair root under data/bahaa_pairs")
PAIR_ROOT = roots[0]

GT_JSON = Path("output/aic26_full_gallery/query_text_with_ground_truth.json")
OUT_DIR = Path("output/bahaa_pairs_siglip2_eval")
OUT_DIR.mkdir(parents=True, exist_ok=True)

print("PAIR_ROOT:", PAIR_ROOT)

def load_caption_map():
    caption_map = {}
    if GT_JSON.exists():
        with open(GT_JSON, "r", encoding="utf-8") as f:
            data = json.load(f)
        for q in data.get("queries", []):
            caption_map[str(q["query_index"])] = q["caption"]
    return caption_map

def parse_metadata_caption(meta_path):
    text = meta_path.read_text(encoding="utf-8", errors="ignore").strip()

    try:
        obj = json.loads(text)
        for key in ["caption", "query", "query_text", "text", "description"]:
            if key in obj and obj[key]:
                return str(obj[key])
    except Exception:
        pass

    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        low = line.lower()
        if low.startswith(("caption:", "query:", "query_text:", "text:", "description:")):
            return line.split(":", 1)[1].strip()

    return text

caption_map = load_caption_map()

query_lines = []
query_jsonl = []
gallery_lines = []
pair_map = []

pair_dirs = sorted([p for p in PAIR_ROOT.iterdir() if p.is_dir() and p.name.startswith("q")])
print("pair dirs:", len(pair_dirs))

for pair_idx, d in enumerate(pair_dirs):
    m = re.match(r"q(\d+)_(.+)", d.name)
    if not m:
        print("[SKIP] bad folder name:", d)
        continue

    query_row = int(m.group(1))
    query_id = m.group(2)

    pred_files = sorted(d.glob("pred_r1__*"))
    gt_files = sorted(d.glob("gt_r2__*"))
    meta_path = d / "query_metadata.txt"

    if len(pred_files) != 1 or len(gt_files) != 1:
        print("[SKIP] expected one pred and one gt:", d, pred_files, gt_files)
        continue

    if query_id in caption_map:
        caption = caption_map[query_id]
    elif meta_path.exists():
        caption = parse_metadata_caption(meta_path)
    else:
        raise FileNotFoundError(f"No caption source for {d}")

    pred_idx = len(gallery_lines)
    gallery_lines.append(str(pred_files[0]))

    gt_idx = len(gallery_lines)
    gallery_lines.append(str(gt_files[0]))

    query_lines.append(query_id)
    query_jsonl.append({
        "query_index": query_id,
        "caption": caption,
        "pair_folder": d.name,
        "query_row": query_row,
    })

    pair_map.append({
        "pair_idx": pair_idx,
        "query_row": query_row,
        "query_id": query_id,
        "pair_folder": str(d),
        "pred_path": str(pred_files[0]),
        "gt_path": str(gt_files[0]),
        "pred_gallery_index": pred_idx,
        "gt_gallery_index": gt_idx,
    })

(OUT_DIR / "query_index.txt").write_text("\n".join(query_lines) + "\n", encoding="utf-8")

with open(OUT_DIR / "query_text.json", "w", encoding="utf-8") as f:
    for obj in query_jsonl:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")

(OUT_DIR / "gallery_paths.txt").write_text("\n".join(gallery_lines) + "\n", encoding="utf-8")

with open(OUT_DIR / "pair_map.json", "w", encoding="utf-8") as f:
    json.dump(pair_map, f, indent=2, ensure_ascii=False)

print("[SAVE]", OUT_DIR / "query_index.txt", len(query_lines))
print("[SAVE]", OUT_DIR / "query_text.json", len(query_jsonl))
print("[SAVE]", OUT_DIR / "gallery_paths.txt", len(gallery_lines))
print("[SAVE]", OUT_DIR / "pair_map.json", len(pair_map))

if pair_map:
    print("sample:", pair_map[0])
