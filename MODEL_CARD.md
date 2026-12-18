# EcoVision AI — Model Card

## Model Details
- **Model Name:** EcoVision AI Waste Classifier (`exp_02_resnet18_class_weighted`)
- **Architecture:** `ResNet18` (`torchvision.models.resnet18`, `ResNet18_Weights.DEFAULT`) with a 6-class head (`Dropout(p=0.2)` + `Linear(512, 6)`)
- **Framework:** PyTorch `2.16.0+cpu`, Torchvision `0.29.2+cpu`
- **Target Classes (6):** `0: cardboard`, `1: glass`, `2: metal`, `3: paper`, `4: plastic`, `5: trash`
- **Input Dimensions:** `224 × 224 × 3` (RGB)
- **Normalization:** ImageNet `mean = [0.485, 0.456, 0.406]`, `std = [0.229, 0.224, 0.225]`

---

## Training Data & Split Strategy
- **Dataset:** TrashNet (`2,527` original `512 × 384` JPEG images).
- **Deduplication:** `3` cross-class exact duplicate files (`metal91.jpg`, `glass176.jpg`, `plastic332.jpg`) were excluded from manifests (original raw files preserved untouched), yielding `2,524` unique images.
- **Stratified Split (`seed=42`):**
  - Training (`70%`): `1,766` images
  - Validation (`15%`): `379` images
  - Test (`15%`, untouched until Phase 7): `379` images

---

## Training Configuration
- **Optimizer:** `AdamW` (`lr=1e-4`, `weight_decay=1e-4`)
- **Scheduler:** `ReduceLROnPlateau` (`mode="max"`, `factor=0.5`, `patience=2`, monitoring validation macro F1)
- **Loss Function:** `CrossEntropyLoss` with inverse-frequency class weights computed exclusively from `train.csv`
- **Batch Size / Workers / Seed:** `16` / `0` / `42` on CPU (`11th Gen Intel Core i5-1155G7`)
- **Epochs / Selection:** Max `15` epochs (`early_stopping_patience=5`); best checkpoint selected at **Epoch 14** (`val_macro_f1 = 0.9103`, `val_accuracy = 91.29%`)

---

## Held-Out Test Set Evaluation (`379` Images)

| Overall Metric | Value |
|---|---:|
| Test Accuracy | `92.88%` (`352 / 379`) |
| Macro Precision | `93.33%` |
| Macro Recall | `92.68%` |
| Macro F1 | `92.83%` |
| Weighted F1 | `92.93%` |

### Per-Class Test Metrics
| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| `cardboard` | `100.00%` | `93.33%` | `96.55%` | 60 |
| `glass` | `93.06%` | `89.33%` | `91.16%` | 75 |
| `metal` | `82.19%` | `98.36%` | `89.55%` | 61 |
| `paper` | `95.51%` | `95.51%` | `95.51%` | 89 |
| `plastic` | `94.20%` | `89.04%` | `91.55%` | 73 |
| `trash` | `95.00%` | `90.48%` | `92.68%` | 21 |

### Confusion Matrix Interpretation
Out of `379` test samples, `27` were misclassified. The primary confusion occurs among reflective or transparent materials: `glass` → `metal` (6), `plastic` → `glass` (4), and `plastic` → `metal` (3), which lowers `metal` precision (`82.19%`) despite `98.36%` recall.

---

## Intended Use & Limitations
- **Intended Use:** Educational, portfolio demonstration, and assisted single-item waste sorting prototypes.
- **Limitations:** Trained on clean-background studio images; performance on cluttered multi-item scenes, poor lighting, motion blur, or non-TrashNet waste categories is not guaranteed. Not certified for industrial sorting automation without domain-specific retraining and live-camera validation.
