# EcoVision AI — Experiment Log

All experiments are run strictly on `train.csv` and `val.csv` (`test.csv` remains completely untouched until Phase 7 final evaluation).

---

## Experiment 1: `exp_01_resnet18_baseline`

- **Phase:** Phase 5 (Baseline Model Training)
- **Architecture:** `resnet18` (ImageNet pretrained `ResNet18_Weights.DEFAULT`, 6-class head)
- **Device & Loader:** CPU (`11th Gen Intel Core i5-1155G7`), `batch_size=16`, `num_workers=0`, `seed=42`
- **Optimizer & Scheduler:** `AdamW` (`lr=1e-4`, `weight_decay=1e-4`), `ReduceLROnPlateau` (mode=`max`, factor=`0.5`, patience=`2`)
- **Loss:** Standard `CrossEntropyLoss` (no class weights)
- **Epochs:** `15 / 15` (early stopping patience=`5`, not triggered)
- **Training Duration:** `3341.61s` (~`55m 42s`)
- **Artifacts:**
  - Config: [config.json](experiments/exp_01_resnet18_baseline/config.json)
  - History: [history.json](experiments/exp_01_resnet18_baseline/history.json) / [history.csv](experiments/exp_01_resnet18_baseline/history.csv)
  - Summary: [summary.json](experiments/exp_01_resnet18_baseline/summary.json)
  - Best Checkpoint: `experiments/exp_01_resnet18_baseline/checkpoints/best_model.pth`
  - Last Checkpoint: `experiments/exp_01_resnet18_baseline/checkpoints/last_model.pth`

### Best Validation Results (Epoch 15)
| Metric | Value |
|---|---:|
| Validation Loss | `0.2624` |
| Validation Accuracy | `91.29%` (`0.9129`) |
| Validation Macro Precision | `90.24%` (`0.9024`) |
| Validation Macro Recall | `90.31%` (`0.9031`) |
| **Validation Macro F1** | **`90.21%` (`0.9021`)** |

### Per-Class Validation F1 (Epoch 15)
| Class | Validation F1 |
|---|---:|
| `cardboard` | `0.9402` |
| `paper` | `0.9399` |
| `glass` | `0.9262` |
| `metal` | `0.8976` |
| `plastic` | `0.8794` |
| `trash` | `0.8293` |

### Observations
- Reducing the learning rate from `1e-4` to `5e-5` at Epoch 11 via `ReduceLROnPlateau` produced a clear jump in validation macro F1 (`0.8605` → `0.8932` → `0.9021`).
- `trash` has the lowest validation F1 (`0.8293`), which aligns with its small representation (96 train / 20 val samples) and motivates Experiment 2 with training-split class weights.

---

## Experiment 2: `exp_02_resnet18_class_weighted`

- **Phase:** Phase 6 (Class-Weighted Transfer Learning)
- **Architecture:** `resnet18` (ImageNet pretrained `ResNet18_Weights.DEFAULT`, 6-class head)
- **Device & Loader:** CPU (`11th Gen Intel Core i5-1155G7`), `batch_size=16`, `num_workers=0`, `seed=42`
- **Optimizer & Scheduler:** `AdamW` (`lr=1e-4`, `weight_decay=1e-4`), `ReduceLROnPlateau` (mode=`max`, factor=`0.5`, patience=`2`)
- **Loss:** `CrossEntropyLoss` with balanced class weights computed exclusively from `train.csv`
- **Epochs:** `15 / 15` (early stopping patience=`5`, not triggered)
- **Training Duration:** `4356.85s` (~`1h 12m 37s`)
- **Artifacts:**
  - Config: [config.json](experiments/exp_02_resnet18_class_weighted/config.json)
  - History: [history.json](experiments/exp_02_resnet18_class_weighted/history.json) / [history.csv](experiments/exp_02_resnet18_class_weighted/history.csv)
  - Summary: [summary.json](experiments/exp_02_resnet18_class_weighted/summary.json)
  - Best Checkpoint: `experiments/exp_02_resnet18_class_weighted/checkpoints/best_model.pth`
  - Last Checkpoint: `experiments/exp_02_resnet18_class_weighted/checkpoints/last_model.pth`

### Best Validation Results (Epoch 14)
| Metric | Value |
|---|---:|
| Validation Loss | `0.3278` |
| Validation Accuracy | `91.29%` (`0.9129`) |
| Validation Macro Precision | `91.62%` (`0.9162`) |
| Validation Macro Recall | `90.55%` (`0.9055`) |
| **Validation Macro F1** | **`91.03%` (`0.9103`)** |
| Validation Weighted F1 | `91.30%` (`0.9130`) |

### Per-Class Validation Precision, Recall & F1 (Epoch 14)
| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| `cardboard` | `0.9500` | `0.9344` | `0.9421` |
| `glass` | `0.9342` | `0.9467` | `0.9404` |
| `metal` | `0.8636` | `0.9194` | `0.8906` |
| `paper` | `0.9318` | `0.9213` | `0.9266` |
| `plastic` | `0.8732` | `0.8611` | `0.8671` |
| `trash` | `0.9444` | `0.8500` | `0.8947` |

---

## Comparison: Experiment 1 vs Experiment 2 (Validation Split)

| Metric | Exp 1 (`baseline`) | Exp 2 (`class_weighted`) | Delta |
|---|---:|---:|---:|
| Best Epoch | `15` | `14` | — |
| Validation Accuracy | `0.9129` | `0.9129` | `0.0000` |
| **Validation Macro F1** | `0.9021` | **`0.9103`** | **`+0.0082`** |
| Validation Weighted F1 | `0.9130` | `0.9130` | `0.0000` |
| `cardboard` F1 | `0.9402` | `0.9421` | `+0.0020` |
| `glass` F1 | `0.9262` | `0.9404` | `+0.0142` |
| `metal` | `0.8976` | `0.8906` | `-0.0070` |
| `paper` F1 | `0.9399` | `0.9266` | `-0.0133` |
| `plastic` F1 | `0.8794` | `0.8671` | `-0.0123` |
| **`trash` F1** | `0.8293` | **`0.8947`** | **`+0.0655`** |

### Key Conclusions
1. **Minority Class (`trash`) Improvement:** `trash` validation F1 improved substantially from `0.8293` to **`0.8947`** (`+0.0655`), driven by precision rising from `0.8095` to `0.9444` while maintaining `0.8500` recall.
2. **Other Classes:** `cardboard` (`+0.0020`) and `glass` (`+0.0142`) also improved; `metal` (`-0.0070`), `paper` (`-0.0133`), and `plastic` (`-0.0123`) saw minor, non-severe trade-offs.
3. **Overall Selection Metric:** Validation Macro F1 improved from `0.9021` to **`0.9103`** (`+0.0082`) with identical overall validation accuracy (`91.29%`) and weighted F1 (`0.9130`).
