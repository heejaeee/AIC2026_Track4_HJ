import os
import json
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import open_clip


def load_query_texts(query_index_path, query_text_path):
    with open(query_index_path, "r", encoding="utf-8") as f:
        query_names = [line.strip() for line in f if line.strip()]

    query_map = {}

    with open(query_text_path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            obj = json.loads(line)

            qid = (
                obj.get("query_index")
                or obj.get("query_id")
                or obj.get("id")
                or obj.get("name")
                or obj.get("query_name")
            )
            text = (
                obj.get("caption")
                or obj.get("text")
                or obj.get("query")
                or obj.get("description")
                or obj.get("sentence")
            )

            if qid is None or text is None:
                raise KeyError(
                    f"Cannot parse line {line_no}. Keys={list(obj.keys())}, obj={obj}"
                )

            query_map[str(qid)] = str(text)

    query_texts = []
    missing = []

    for q in query_names:
        if q not in query_map:
            missing.append(q)
        else:
            query_texts.append(query_map[q])

    if missing:
        print("[ERROR] missing query names:", len(missing))
        print("first missing:", missing[:10])
        raise KeyError("Some query_index entries are missing from query_text.json")

    return query_names, query_texts


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--query_index", default="output/aic26_full_gallery/query_index.txt")
    parser.add_argument("--query_text", default="output/aic26_full_gallery/query_text.json")
    parser.add_argument("--gallery_paths", default="output/aic26_full_gallery/gallery_paths.txt")
    parser.add_argument("--hf_model", default="hf-hub:timm/ViT-L-16-SigLIP2-256")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--text_batch_size", type=int, default=128)
    parser.add_argument("--output_dir", default="output/aic26_full_gallery/siglip2_vitl16_256")
    parser.add_argument("--checkpoint", default=None, help="Optional fine-tuned SigLIP2 checkpoint")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    query_names, query_texts = load_query_texts(args.query_index, args.query_text)

    with open(args.gallery_paths, "r", encoding="utf-8") as f:
        gallery_paths = [line.strip() for line in f if line.strip()]

    print("========== AIC26 SigLIP2 FULL GALLERY ==========")
    print("device:", device)
    print("physical gpu:", args.gpu)
    print("hf_model:", args.hf_model)
    print("queries:", len(query_texts))
    print("gallery:", len(gallery_paths))
    print("sample query name:", query_names[0])
    print("sample query text:", query_texts[0][:300])
    print("sample gallery:", gallery_paths[0])

    print("\n========== Loading SigLIP2 model ==========")
    model, preprocess = open_clip.create_model_from_pretrained(args.hf_model)
    tokenizer = open_clip.get_tokenizer(args.hf_model)

    if args.checkpoint is not None:
        print("[LOAD] fine-tuned checkpoint:", args.checkpoint)
        ckpt = torch.load(args.checkpoint, map_location="cpu")
        state = ckpt.get("model", ckpt)
        missing, unexpected = model.load_state_dict(state, strict=False)
        print("missing keys:", len(missing))
        print("unexpected keys:", len(unexpected))
        if len(missing) > 0:
            print("first missing:", missing[:10])
        if len(unexpected) > 0:
            print("first unexpected:", unexpected[:10])

    model = model.to(device)
    model.eval()

    image_features = []
    text_features = []

    print("\n========== Encoding gallery images ==========")
    for start in tqdm(range(0, len(gallery_paths), args.batch_size)):
        batch_paths = gallery_paths[start:start + args.batch_size]

        images = []
        for p in batch_paths:
            img = Image.open(p).convert("RGB")
            images.append(preprocess(img))

        images = torch.stack(images, dim=0).to(device, non_blocking=True)

        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
            enabled=(device.type == "cuda"),
        ):
            feats = model.encode_image(images)
            feats = feats / feats.norm(dim=-1, keepdim=True)

        image_features.append(feats.float().cpu())

    image_features = torch.cat(image_features, dim=0)

    print("\n========== Encoding query texts ==========")
    for start in tqdm(range(0, len(query_texts), args.text_batch_size)):
        batch_texts = query_texts[start:start + args.text_batch_size]
        tokens = tokenizer(batch_texts).to(device)

        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
            enabled=(device.type == "cuda"),
        ):
            feats = model.encode_text(tokens)
            feats = feats / feats.norm(dim=-1, keepdim=True)

        text_features.append(feats.float().cpu())

    text_features = torch.cat(text_features, dim=0)

    print("image_features:", tuple(image_features.shape))
    print("text_features :", tuple(text_features.shape))

    print("\n========== Computing score matrix ==========")
    scores = text_features @ image_features.T
    scores = scores.numpy().astype(np.float32)

    np.save(out_dir / "siglip2_scores.npy", scores)

    with open(out_dir / "query_names.json", "w", encoding="utf-8") as f:
        json.dump(query_names, f, indent=2, ensure_ascii=False)

    with open(out_dir / "query_texts.json", "w", encoding="utf-8") as f:
        json.dump(query_texts, f, indent=2, ensure_ascii=False)

    with open(out_dir / "gallery_paths.json", "w", encoding="utf-8") as f:
        json.dump(gallery_paths, f, indent=2, ensure_ascii=False)

    print("[SAVE]", out_dir / "siglip2_scores.npy", scores.shape)
    print("[SAVE]", out_dir / "query_names.json")
    print("[SAVE]", out_dir / "gallery_paths.json")


if __name__ == "__main__":
    main()