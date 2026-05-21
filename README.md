# SigLIP2 PAB/AIC26 Text-to-Image Retrieval

This repository contains SigLIP2 fine-tuning and evaluation code for PAB/AIC26 text-based person retrieval.

The main model used in our best run is:

- Base model: `hf-hub:timm/ViT-SO400M-16-SigLIP2-384`
- Fine-tuning data: PAB/AIC26 image-text training pairs
- Loss: SigLIP contrastive loss
- Fine-tuning: 10 epochs
- Use case: generate query-gallery similarity scores and combine with CMP scores

## Current Best Internal Result

Current best internal evaluation uses:

- CMP epoch 9 full-gallery score
- Fine-tuned SigLIP2 SO400M-384 epoch 10 score
- Row-wise z-score normalization
- Score-level ensemble

Important: in `eval_aic26_ensemble_grid.py`, `alpha` is the CMP weight:

```python
final_score = alpha * CMP_score + (1 - alpha) * SigLIP2_score
