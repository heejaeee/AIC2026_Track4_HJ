import os
import json
import argparse
from pathlib import Path
from datetime import datetime

import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import open_clip


def pre_caption(caption, max_words=77):
    caption = caption.lower().replace("\n", " ").strip()
    words = caption.split()
    if len(words) > max_words:
        caption = " ".join(words[:max_words])
    return caption


def read_jsonl_or_json(path):
    items = []
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read().strip()

    try:
        data = json.loads(raw)
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            return list(data.values())
    except json.JSONDecodeError:
        pass

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))

    return items


class AIC26TrainDataset(Dataset):
    def __init__(self, ann_dir, image_root, transform, max_words=77, max_samples=None):
        self.image_root = Path(image_root)
        self.transform = transform
        self.max_words = max_words

        ann_dir = Path(ann_dir)
        ann_files = sorted(
            ann_dir.glob("imgs_*.json"),
            key=lambda p: int(p.stem.split("_")[1])
        )

        self.items = []

        print("annotation files:", len(ann_files))

        for ann_file in ann_files:
            anns = read_jsonl_or_json(ann_file)
            for ann in anns:
                img = ann.get("image")
                cap = ann.get("caption")
                if img is None or cap is None:
                    continue

                self.items.append((img, cap))

                if max_samples is not None and len(self.items) >= max_samples:
                    break

            print(f"loaded {ann_file} total={len(self.items)}")

            if max_samples is not None and len(self.items) >= max_samples:
                break

        print("total train pairs:", len(self.items))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        img_rel, caption = self.items[idx]
        img_path = self.image_root / img_rel

        image = Image.open(img_path).convert("RGB")
        image = self.transform(image)

        caption = pre_caption(caption, self.max_words)

        return image, caption


def siglip_bce_loss(image_features, text_features, model):
    image_features = F.normalize(image_features, dim=-1)
    text_features = F.normalize(text_features, dim=-1)

    logits = image_features @ text_features.T

    if hasattr(model, "logit_scale"):
        logits = logits * model.logit_scale.exp().clamp(max=100)

    if hasattr(model, "logit_bias") and model.logit_bias is not None:
        logits = logits + model.logit_bias

    bsz = logits.shape[0]
    labels = torch.eye(bsz, device=logits.device, dtype=logits.dtype)

    loss = F.binary_cross_entropy_with_logits(logits, labels)
    return loss


def clip_ce_loss(image_features, text_features, model):
    image_features = F.normalize(image_features, dim=-1)
    text_features = F.normalize(text_features, dim=-1)

    logits = image_features @ text_features.T

    if hasattr(model, "logit_scale"):
        logits = logits * model.logit_scale.exp().clamp(max=100)
    else:
        logits = logits * 100.0

    labels = torch.arange(logits.shape[0], device=logits.device)

    loss_i = F.cross_entropy(logits, labels)
    loss_t = F.cross_entropy(logits.T, labels)

    return (loss_i + loss_t) / 2


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--hf_model", default="hf-hub:timm/ViT-L-16-SigLIP2-256")
    parser.add_argument("--ann_dir", default="data/AIC26_Track4/PAB/annotation/train_webp")
    parser.add_argument("--image_root", default="data/AIC26_Track4/PAB")
    parser.add_argument("--output_dir", default="output/siglip2_aic26_ft_vitl16_256_ep1")

    parser.add_argument("--gpu", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--max_words", type=int, default=77)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--loss", choices=["siglip", "clip"], default="siglip")
    parser.add_argument("--save_every_epoch", action="store_true")

    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("========== SigLIP2 AIC26 Training ==========")
    print("device:", device)
    print("physical gpu:", args.gpu)
    print("model:", args.hf_model)
    print("loss:", args.loss)
    print("batch_size:", args.batch_size)
    print("lr:", args.lr)
    print("epochs:", args.epochs)
    print("output_dir:", out_dir)

    print("\n========== Loading model ==========")
    model, preprocess = open_clip.create_model_from_pretrained(args.hf_model)
    tokenizer = open_clip.get_tokenizer(args.hf_model)

    model = model.to(device)
    model.train()

    dataset = AIC26TrainDataset(
        ann_dir=args.ann_dir,
        image_root=args.image_root,
        transform=preprocess,
        max_words=args.max_words,
        max_samples=args.max_samples,
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    scaler = torch.cuda.amp.GradScaler(enabled=False)

    global_step = 0

    for epoch in range(args.epochs):
        model.train()

        pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{args.epochs}")
        running_loss = 0.0

        for step, (images, captions) in enumerate(pbar):
            images = images.to(device, non_blocking=True)
            tokens = tokenizer(list(captions)).to(device)

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
                enabled=(device.type == "cuda"),
            ):
                image_features = model.encode_image(images)
                text_features = model.encode_text(tokens)

                if args.loss == "siglip":
                    loss = siglip_bce_loss(image_features, text_features, model)
                else:
                    loss = clip_ce_loss(image_features, text_features, model)

            loss.backward()
            optimizer.step()

            global_step += 1
            running_loss += loss.item()

            if step % 20 == 0:
                avg = running_loss / max(1, step + 1)
                pbar.set_postfix(loss=f"{loss.item():.4f}", avg=f"{avg:.4f}")

        ckpt = {
            "model": model.state_dict(),
            "hf_model": args.hf_model,
            "epoch": epoch + 1,
            "global_step": global_step,
            "args": vars(args),
            "timestamp": datetime.now().isoformat(),
        }

        ckpt_path = out_dir / f"checkpoint_epoch_{epoch+1:03d}.pt"
        torch.save(ckpt, ckpt_path)
        print("[SAVE]", ckpt_path)

    final_path = out_dir / "checkpoint_last.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "hf_model": args.hf_model,
            "epoch": args.epochs,
            "global_step": global_step,
            "args": vars(args),
            "timestamp": datetime.now().isoformat(),
        },
        final_path,
    )
    print("[SAVE]", final_path)


if __name__ == "__main__":
    main()