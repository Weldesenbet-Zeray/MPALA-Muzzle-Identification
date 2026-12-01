# MPALA: Muzzle Pattern Analysis & Livestock Authentication

**DSA4050A Deep Learning for Computer Vision · Term Project · USIU-Africa**
Lecturer: Dr. Edward Ombui · Team: **Weldesenbet Zeray** & **Samuel Abraha**

This project identifies individual cattle from a smartphone photo of the muzzle. The pipeline runs YOLO to find the muzzle, enhances it with CLAHE and an unsharp mask, and fine-tunes ImageNet backbones with weighted cross-entropy and triplet loss. Matching uses 128-d embeddings. A cow's muzzle bead and ridge pattern is as unique as a fingerprint, so this is a non-invasive alternative to ear tags and branding.

![Automatic muzzle ROI on unseen test animals](figures/yolo_roi_samples.png)

## Headline results (72 test animals never seen in training, fully automatic pipeline)

| Metric | Value |
| --- | --- |
| Rank-1 identification (95 % CI over animals) | **0.962** [0.944, 0.975] |
| Rank-5 / mAP | 0.986 / 0.624 |
| YOLO muzzle detector, mAP50 on unseen animals | 0.963 |
| Automatic ROI: detection rate / mean IoU with annotation | 99.7 % / 0.80 |
| Known-herd (closed-set) balanced accuracy | 0.887 |
| Cross-burst rank-1 (same-session near-duplicates excluded) | 0.307 |
| Rank-1 at 25 % JPEG quality (photo ≈ 3× smaller) | 0.959 |
| Latency per muzzle: T4 GPU / 2-core CPU | 9.6 ms / 198 ms |
| t-SNE silhouette (final vs CE baseline) | 0.212 vs 0.130 |

The full 8-model ablation is in [`results/ablation_table.csv`](results/ablation_table.csv). The Week 4 results are in [`results/jpeg_robustness.csv`](results/jpeg_robustness.csv) and [`results/latency_cpu_gpu.csv`](results/latency_cpu_gpu.csv).

![Ablation: test rank-1 with 95 % CIs](figures/ablation_rank1_ci.png)

![t-SNE of 128-d embeddings](figures/tsne_embeddings.png)

## Pipeline

```
smartphone photo ─► YOLOv5 muzzle detector ─► 300×300 square ROI ─► CLAHE (LAB L) + unsharp mask
   ─► ResNet50 + BNNeck (CE + batch-hard triplet) ─► 128-d L2-normalised embedding ─► cosine match vs enrolled herd
```

| Stage | What is done |
| --- | --- |
| Week 1: Data hygiene | Started from 4,994 photos and curated 4,360 photos of 241 animals (unannotated, ID-conflicting, duplicate and blurred photos removed). The split is a strict 70 / 30 **by `animal_id`**, with zero ID, MD5 and near-duplicate overlap verified. |
| Week 2: Preprocessing & ROI | `MuzzlePreprocessor` (CLAHE + unsharp), a YOLOv5 ROI detector, and 300×300 crops. Baselines are VGG16_BN and ResNet50. |
| Week 3: Imbalance & embeddings | WCE weight vector, heavy farm-condition augmentation, FaceNet triplet loss (128-d), and the BNNeck final model, all compared in an equal-budget ablation. |
| Week 4: Robustness | JPEG 100 / 50 / 25 % through the whole pipeline, CPU vs GPU latency, t-SNE, verification (EER), error analysis, and a live demo. |

## Repository layout

| Path | Contents |
| --- | --- |
| [`notebooks/MPALA_Clean_Pipeline.ipynb`](notebooks/MPALA_Clean_Pipeline.ipynb) | End-to-end notebook (Weeks 1–4 + live demo), with outputs |
| [`notebooks/MPALA_Live_Demo.ipynb`](notebooks/MPALA_Live_Demo.ipynb) | Live demo: identify an uploaded muzzle photo, or enrol a new cow from 1–3 photos, using the trained models on Drive |
| [`src/mpala_preprocess.py`](src/mpala_preprocess.py) | Memory-safe decoding, square ROI crop, CLAHE, unsharp mask, quality metrics |
| [`src/mpala_split.py`](src/mpala_split.py) | Stratified `animal_id` splitter, known-herd holdout, leakage verifier |
| [`src/mpala_data.py`](src/mpala_data.py) | `CattleMuzzleDataset` (per-animal folders), `ArrayDataset`, P×K sampler |
| [`src/mpala_models.py`](src/mpala_models.py) | VGG16_BN / ResNet50 backbones; CE, triplet and BNNeck heads; WCE weights; batch-hard triplet loss |
| [`src/mpala_eval.py`](src/mpala_eval.py) | Open-set retrieval, cross-burst, k-shot enrolment, verification (EER), bootstrap CIs |
| [`results/`](results) | Ablation table, YOLO scores, curation funnel, split summary, JPEG robustness, CPU/GPU latency |
| [`figures/`](figures) | EDA, preprocessing, YOLO, training curves, ablation, JPEG, latency, t-SNE, ROC, Grad-CAM, demo |

## Reproducing

1. Open the notebook in Google Colab and choose **Runtime → Change runtime type → T4 GPU**.
2. Add a Colab secret named `ROBOFLOW_API_KEY` with notebook access. The data comes from the Roboflow project `mpala-cow-muzzle-dataset / muzzle-annotation-0fzpo`, version 2.
3. Choose **Runtime → Run all**. A full run takes about 3.5 h with peak RAM of about 5 GB, which fits the 12 GB free tier. Every stage caches to Google Drive (`MyDrive/MPALA_clean/`) and resumes after a disconnect. Set `QUICK = True` for a 15-minute dry run.

The seed is fixed at 42. Model weights and data are not stored in this repository.

## Team and task division

| Module | Student A: Weldesenbet Zeray | Student B: Samuel Abraha |
| --- | --- | --- |
| Week 1 | Field protocol, metadata/ID parsing, curation & EDA | `animal_id` splitter, leakage proof, PyTorch Dataset |
| Week 2 | CLAHE + unsharp module and evaluation | YOLO ROI detector, 300×300 crops, VGG16_BN / ResNet50 baselines |
| Week 3 | WCE weight vector and WCE runs | Heavy augmentation, triplet / FaceNet, final model |
| Week 4 | JPEG compression experiments, error analysis | CPU / GPU latency, t-SNE, verification, demo |

## Key references

Kumar et al. (2018), *Measurement* 116 · Schroff et al. (2015), FaceNet · Hermans et al. (2017), batch-hard triplet loss · Luo et al. (2019), BNNeck strong baseline · Zuiderveld (1994), CLAHE · He et al. (2016), ResNet · Ultralytics YOLO.
